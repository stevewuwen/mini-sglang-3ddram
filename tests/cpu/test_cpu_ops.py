from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F

import minisgl.distributed.info as dist_info
from minisgl.core import Batch, Req, SamplingParams
from minisgl.engine.config import EngineConfig
from minisgl.engine.engine import _adjust_config
from minisgl.engine.sample import BatchSamplingArgs, Sampler, sample_impl
from minisgl.kvcache.mha_pool import MHAKVCache
from minisgl.layers.activation import gelu_and_mul, silu_and_mul
from minisgl.layers.embedding import VocabParallelEmbedding
from minisgl.layers.rotary import RotaryEmbedding
from minisgl.server.args import parse_args


def _manual_neox_rope(
    positions: torch.Tensor,
    x: torch.Tensor,
    head_size: int,
    base: float,
) -> torch.Tensor:
    """Independent pure-math NeoX RoPE reference in float64 -> orig dtype."""
    num_tokens = positions.shape[0]
    half = head_size // 2
    x_3d = x.reshape(num_tokens, -1, head_size).to(torch.float64)
    inv_freq = 1.0 / (base ** (torch.arange(0, head_size, 2, dtype=torch.float64) / head_size))
    angles = positions.to(torch.float64).unsqueeze(1) * inv_freq.unsqueeze(0)  # [N, D/2]
    cos = torch.cos(angles).unsqueeze(1)
    sin = torch.sin(angles).unsqueeze(1)
    x1, x2 = x_3d[..., :half], x_3d[..., half:]
    out = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    return out.to(x.dtype).reshape(x.shape)


class TestCPUOps(unittest.TestCase):
    def setUp(self) -> None:
        self._old_tp = dist_info._TP_INFO
        dist_info._TP_INFO = None

    def tearDown(self) -> None:
        dist_info._TP_INFO = self._old_tp

    def test_store_kv_cpu(self):
        dist_info.set_tp_info(rank=0, size=1)
        gen = torch.Generator().manual_seed(11)
        num_kv_heads, head_dim = 4, 64
        kv_dim = num_kv_heads * head_dim
        qo_dim = 8 * head_dim

        for page_size in (1, 16):
            num_pages = 6
            total_slots = num_pages * page_size
            for dtype in (torch.float32, torch.bfloat16):
                pool = MHAKVCache(
                    num_kv_heads=num_kv_heads,
                    num_layers=2,
                    head_dim=head_dim,
                    num_pages=num_pages,
                    page_size=page_size,
                    dtype=dtype,
                    device=torch.device("cpu"),
                )
                pool.k_cache(0).zero_()
                pool.v_cache(0).zero_()

                # Case 1: non-contiguous 2D k, v from qkv.split
                n = 5
                qkv = torch.randn((n, qo_dim + 2 * kv_dim), generator=gen, dtype=dtype)
                _, k_2d, v_2d = qkv.split([qo_dim, kv_dim, kv_dim], dim=-1)
                self.assertFalse(k_2d.is_contiguous())
                self.assertFalse(v_2d.is_contiguous())
                out_loc = torch.randperm(total_slots, generator=gen, dtype=torch.int32)[:n]

                pool.store_kv(k_2d, v_2d, out_loc, layer_id=0)
                k_flat = pool.k_cache(0).view(total_slots, num_kv_heads, head_dim)
                v_flat = pool.v_cache(0).view(total_slots, num_kv_heads, head_dim)
                self.assertTrue(
                    torch.equal(k_flat[out_loc.long()], k_2d.reshape(n, num_kv_heads, head_dim))
                )
                self.assertTrue(
                    torch.equal(v_flat[out_loc.long()], v_2d.reshape(n, num_kv_heads, head_dim))
                )

                # Untouched slots stay zero
                mask = torch.ones(total_slots, dtype=torch.bool)
                mask[out_loc.long()] = False
                self.assertTrue(torch.all(k_flat[mask] == 0))
                self.assertTrue(torch.all(v_flat[mask] == 0))

                # Case 2: 3D k, v input on layer 1
                k_3d = torch.randn((n, num_kv_heads, head_dim), generator=gen, dtype=dtype)
                v_3d = torch.randn((n, num_kv_heads, head_dim), generator=gen, dtype=dtype)
                pool.store_kv(k_3d, v_3d, out_loc, layer_id=1)
                self.assertTrue(
                    torch.equal(pool.k_cache(1).view(total_slots, num_kv_heads, head_dim)[out_loc.long()], k_3d)
                )
                self.assertTrue(
                    torch.equal(pool.v_cache(1).view(total_slots, num_kv_heads, head_dim)[out_loc.long()], v_3d)
                )

    def test_embedding_cpu(self):
        dist_info.set_tp_info(rank=0, size=1)
        gen = torch.Generator().manual_seed(12)
        vocab_size, hidden_size = 256, 64

        for dtype in (torch.float32, torch.bfloat16):
            emb = VocabParallelEmbedding(vocab_size, hidden_size)
            emb.weight = torch.randn((vocab_size, hidden_size), generator=gen, dtype=dtype)
            for idx_dtype in (torch.int32, torch.int64):
                ids = torch.tensor([0, 5, 42, 255, 5], dtype=idx_dtype)
                out = emb.forward(ids)
                ref = F.embedding(ids.long(), emb.weight)
                self.assertEqual(out.dtype, dtype)
                self.assertTrue(torch.equal(out, ref))

    def test_rotary_cpu_non_contiguous_and_formula(self):
        gen = torch.Generator().manual_seed(13)
        head_size = 64
        num_qo_heads, num_kv_heads = 8, 2
        qo_dim = num_qo_heads * head_size
        kv_dim = num_kv_heads * head_size
        base = 10000.0
        rope = RotaryEmbedding(
            head_size=head_size,
            rotary_dim=head_size,
            max_position_embeddings=512,
            base=base,
        )
        positions = torch.tensor([0, 1, 2, 17, 18, 100, 3], dtype=torch.int32)
        n = len(positions)

        for dtype in (torch.float32, torch.bfloat16):
            qkv = torch.randn((n, qo_dim + 2 * kv_dim), generator=gen, dtype=dtype)
            q, k, v = qkv.split([qo_dim, kv_dim, kv_dim], dim=-1)
            self.assertFalse(q.is_contiguous())
            self.assertFalse(k.is_contiguous())

            q_ref = _manual_neox_rope(positions, q.clone(), head_size, base)
            k_ref = _manual_neox_rope(positions, k.clone(), head_size, base)
            v_orig = v.clone()

            q_out, k_out = rope.forward(positions, q, k)
            self.assertIs(q_out, q)
            self.assertIs(k_out, k)

            tol = 1e-5 if dtype == torch.float32 else 1e-2
            self.assertLess((q_out.float() - q_ref.float()).abs().max().item(), tol)
            self.assertLess((k_out.float() - k_ref.float()).abs().max().item(), tol)
            # Underlying qkv buffer must be updated in-place and v must be untouched
            self.assertTrue(torch.equal(qkv[:, :qo_dim], q_out))
            self.assertTrue(torch.equal(qkv[:, qo_dim : qo_dim + kv_dim], k_out))
            self.assertTrue(torch.equal(v, v_orig))

        # Empty input must be a safe no-op
        empty_pos = torch.empty(0, dtype=torch.int32)
        empty_q = torch.empty((0, qo_dim), dtype=torch.float32)
        empty_k = torch.empty((0, kv_dim), dtype=torch.float32)
        rope.forward(empty_pos, empty_q, empty_k)

    def test_rotary_cpu_matches_flashinfer_gpu(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available for FlashInfer comparison")

        gen = torch.Generator().manual_seed(14)
        head_size = 128
        num_qo_heads, num_kv_heads = 4, 2
        qo_dim = num_qo_heads * head_size
        kv_dim = num_kv_heads * head_size
        base = 500000.0
        positions = torch.tensor([0, 5, 19, 128, 3], dtype=torch.int32)
        n = len(positions)

        rope_cpu = RotaryEmbedding(head_size, head_size, 512, base)
        with torch.device("cuda"):
            rope_gpu = RotaryEmbedding(head_size, head_size, 512, base)

        qkv_cpu = torch.randn((n, qo_dim + 2 * kv_dim), generator=gen, dtype=torch.bfloat16)
        qkv_gpu = qkv_cpu.cuda()

        q_c, k_c, _ = qkv_cpu.split([qo_dim, kv_dim, kv_dim], dim=-1)
        q_g, k_g, _ = qkv_gpu.split([qo_dim, kv_dim, kv_dim], dim=-1)

        rope_cpu.forward(positions, q_c, k_c)
        rope_gpu.forward(positions.cuda(), q_g, k_g)

        self.assertLess((q_c.float() - q_g.cpu().float()).abs().max().item(), 1e-2)
        self.assertLess((k_c.float() - k_g.cpu().float()).abs().max().item(), 1e-2)

    def test_silu_and_mul_and_gelu_and_mul_cpu(self):
        gen = torch.Generator().manual_seed(15)
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.randn((11, 128), generator=gen, dtype=dtype)
            gate, up = x.chunk(2, dim=-1)

            # silu_and_mul without out
            y_silu = silu_and_mul(x)
            ref_silu = (gate.float() * torch.sigmoid(gate.float()) * up.float()).to(dtype)
            self.assertEqual(y_silu.dtype, dtype)
            if dtype == torch.float32:
                torch.testing.assert_close(y_silu, ref_silu, rtol=1e-5, atol=1e-6)
            else:
                torch.testing.assert_close(y_silu.float(), ref_silu.float(), rtol=2e-2, atol=1e-2)

            # silu_and_mul with out
            out_buf = torch.empty((11, 64), dtype=dtype)
            ret = silu_and_mul(x, out=out_buf)
            self.assertIs(ret, out_buf)
            self.assertTrue(torch.equal(out_buf, y_silu))

            # gelu_and_mul without out (tanh approximation)
            y_gelu = gelu_and_mul(x)
            g_f = gate.float()
            tanh_arg = math.sqrt(2.0 / math.pi) * (g_f + 0.044715 * g_f.pow(3))
            ref_gelu = (0.5 * g_f * (1.0 + torch.tanh(tanh_arg)) * up.float()).to(dtype)
            self.assertEqual(y_gelu.dtype, dtype)
            if dtype == torch.float32:
                torch.testing.assert_close(y_gelu, ref_gelu, rtol=1e-5, atol=1e-6)
            else:
                torch.testing.assert_close(y_gelu.float(), ref_gelu.float(), rtol=2e-2, atol=1e-2)

            # gelu_and_mul with out
            out_buf2 = torch.empty((11, 64), dtype=dtype)
            ret2 = gelu_and_mul(x, out=out_buf2)
            self.assertIs(ret2, out_buf2)
            self.assertTrue(torch.equal(out_buf2, y_gelu))

    def test_sampler_cpu_greedy_temperature_topk_topp(self):
        torch.manual_seed(1234)
        vocab_size = 16
        sampler = Sampler(device=torch.device("cpu"), vocab_size=vocab_size)

        # 1. Greedy path
        logits = torch.tensor(
            [
                [0.1, 3.5, -1.0, 2.0] + [-5.0] * 12,
                [-1.0, 0.0, 5.2, 1.0] + [-5.0] * 12,
            ],
            dtype=torch.float32,
        )
        greedy_out = sampler.sample(logits, BatchSamplingArgs(temperatures=None))
        self.assertEqual(greedy_out.tolist(), [1, 2])

        # 2. Temperature scaling: near-zero temp -> deterministic argmax; high temp -> diverse
        low_t = torch.tensor([1e-5, 1e-5], dtype=torch.float32)
        for _ in range(20):
            tok = sample_impl(logits, low_t, top_k=None, top_p=None)
            self.assertEqual(tok.tolist(), [1, 2])

        flat_logits = torch.tensor([[2.0, 1.8, 1.5, 1.2] + [-10.0] * 12], dtype=torch.float32)
        high_t = torch.tensor([2.0], dtype=torch.float32)
        seen = {int(sample_impl(flat_logits, high_t, top_k=None, top_p=None).item()) for _ in range(100)}
        self.assertGreaterEqual(len(seen), 3)

        # 3. Per-request top_k: req 0 has top_k=1 (only token 3), req 1 has top_k=3 (only {5, 1, 9})
        logits_k = torch.full((2, vocab_size), -1.0, dtype=torch.float32)
        logits_k[0, 3] = 4.0
        logits_k[0, 7] = 3.5
        logits_k[1, 5] = 3.0
        logits_k[1, 1] = 2.9
        logits_k[1, 9] = 2.8
        logits_k[1, 2] = 2.7  # rank 4, must be filtered out by top_k=3

        temps_k = torch.tensor([1.0, 1.0], dtype=torch.float32)
        top_k_t = torch.tensor([1, 3], dtype=torch.int32)
        seen_0, seen_1 = set(), set()
        for _ in range(200):
            toks = sample_impl(logits_k, temps_k, top_k=top_k_t, top_p=None)
            seen_0.add(int(toks[0].item()))
            seen_1.add(int(toks[1].item()))
        self.assertEqual(seen_0, {3})
        self.assertTrue(seen_1.issubset({5, 1, 9}))
        self.assertGreaterEqual(len(seen_1), 2)

        # 4. Per-request top_p with exact known probabilities
        # probs: [0.55, 0.30, 0.10, 0.05] -> cum: [0.55, 0.85, 0.95, 1.00]
        probs_row = torch.tensor([0.55, 0.30, 0.10, 0.05] + [1e-9] * 12, dtype=torch.float32)
        logits_p = torch.log(probs_row).unsqueeze(0).repeat(2, 1)
        temps_p = torch.tensor([1.0, 1.0], dtype=torch.float32)
        # req 0: top_p=0.50 -> only token 0; req 1: top_p=0.80 -> strictly {0, 1}
        top_p_t = torch.tensor([0.50, 0.80], dtype=torch.float32)
        seen_p0, seen_p1 = set(), set()
        for _ in range(200):
            toks = sample_impl(logits_p, temps_p, top_k=None, top_p=top_p_t)
            seen_p0.add(int(toks[0].item()))
            seen_p1.add(int(toks[1].item()))
        self.assertEqual(seen_p0, {0})
        self.assertTrue(seen_p1.issubset({0, 1}))
        self.assertEqual(seen_p1, {0, 1})

        # 5. Sampler.prepare + Sampler.sample with mixed greedy + top_k + top_p requests
        reqs = [
            Req(
                input_ids=torch.tensor([1, 2], dtype=torch.int32),
                table_idx=0,
                cached_len=0,
                output_len=4,
                uid=0,
                sampling_params=SamplingParams(temperature=0.0),  # greedy in mixed batch
                cache_handle=None,  # type: ignore
            ),
            Req(
                input_ids=torch.tensor([1, 2], dtype=torch.int32),
                table_idx=1,
                cached_len=0,
                output_len=4,
                uid=1,
                sampling_params=SamplingParams(temperature=1.0, top_k=2, top_p=0.9),
                cache_handle=None,  # type: ignore
            ),
        ]
        batch = Batch(reqs=reqs, phase="decode")
        args = sampler.prepare(batch)
        self.assertIsNotNone(args.temperatures)
        self.assertIsNotNone(args.top_k)
        self.assertIsNotNone(args.top_p)
        assert args.temperatures is not None
        self.assertTrue(args.temperatures.is_cpu)
        for _ in range(50):
            toks = sampler.sample(logits_k, args)
            self.assertEqual(int(toks[0].item()), 3)
            self.assertIn(int(toks[1].item()), {5, 1})

    def test_config_and_args_cpu_device(self):
        dist_info.set_tp_info(rank=0, size=1)
        cfg_cpu = EngineConfig(
            model_path="dummy",
            tp_info=dist_info.DistributedInfo(0, 1),
            dtype=torch.float32,
            device="cpu",
            cuda_graph_max_bs=32,
            cuda_graph_bs=[1, 2, 4],
        )
        self.assertEqual(cfg_cpu.resolved_device, "cpu")
        _adjust_config(cfg_cpu)
        self.assertEqual(cfg_cpu.attention_backend, "cpu")
        self.assertEqual(cfg_cpu.cuda_graph_max_bs, 0)
        self.assertEqual(cfg_cpu.cuda_graph_bs, [])

        # tp_size > 1 on CPU must assert
        cfg_bad_tp = EngineConfig(
            model_path="dummy",
            tp_info=dist_info.DistributedInfo(0, 2),
            dtype=torch.float32,
            device="cpu",
        )
        with self.assertRaises(AssertionError):
            _adjust_config(cfg_bad_tp)

        # CLI --device argument parsing
        server_args, _ = parse_args(
            ["--model-path", "dummy", "--dtype", "float32", "--device", "cpu"]
        )
        self.assertEqual(server_args.device, "cpu")
        self.assertEqual(server_args.resolved_device, "cpu")


if __name__ == "__main__":
    unittest.main()
