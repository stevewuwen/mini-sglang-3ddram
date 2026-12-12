from __future__ import annotations

import unittest

import torch

import minisgl.core as core
import minisgl.distributed.info as dist_info
from minisgl.attention import create_attention_backend
from minisgl.attention.cpu import CPUAttentionBackend, CPUMetadata, paged_attention_varlen_torch
from minisgl.core import Batch, Context, Req, SamplingParams
from minisgl.kvcache import create_kvcache_pool
from minisgl.models.config import ModelConfig, RotaryConfig


def reference_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    token_page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Independent explicit fp32 matmul + softmax reference implementation."""
    _, num_qo_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[-2]
    group_size = num_qo_heads // num_kv_heads
    scale = softmax_scale if softmax_scale is not None else head_dim**-0.5

    k_flat = k_cache.reshape(-1, num_kv_heads, head_dim).float()
    v_flat = v_cache.reshape(-1, num_kv_heads, head_dim).float()
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)

    for i in range(int(cache_seqlens.numel())):
        q_start = int(cu_seqlens_q[i].item())
        q_end = int(cu_seqlens_q[i + 1].item())
        q_len = q_end - q_start
        k_len = int(cache_seqlens[i].item())
        if q_len == 0 or k_len == 0:
            continue

        slots = token_page_table[i, :k_len].long()
        qi = q[q_start:q_end].float().transpose(0, 1)  # [H_q, q_len, D]
        ki = k_flat[slots].transpose(0, 1)  # [H_kv, k_len, D]
        vi = v_flat[slots].transpose(0, 1)  # [H_kv, k_len, D]
        if group_size > 1:
            ki = ki.repeat_interleave(group_size, dim=0)
            vi = vi.repeat_interleave(group_size, dim=0)

        scores = torch.matmul(qi, ki.transpose(-2, -1)) * scale
        q_pos = torch.arange(q_len, device=q.device).unsqueeze(1)
        k_pos = torch.arange(k_len, device=q.device).unsqueeze(0)
        causal_mask = k_pos > (q_pos + (k_len - q_len))
        scores = scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        oi = torch.matmul(attn, vi).transpose(0, 1)
        out[q_start:q_end] = oi

    return out


def _make_shuffled_page_table(
    seqlens_k: list[int], page_size: int, total_pages: int, gen: torch.Generator
) -> torch.Tensor:
    max_k = max(seqlens_k) if seqlens_k else 0
    bs = len(seqlens_k)
    perm_pages = torch.randperm(total_pages, generator=gen, dtype=torch.int32)
    page_cursor = 0
    table = torch.zeros((bs, max_k), dtype=torch.int32)
    for i, k_len in enumerate(seqlens_k):
        if k_len == 0:
            continue
        num_needed = (k_len + page_size - 1) // page_size
        pages = perm_pages[page_cursor : page_cursor + num_needed]
        page_cursor += num_needed
        offsets = torch.arange(page_size, dtype=torch.int32)
        slots = (pages.unsqueeze(1) * page_size + offsets.unsqueeze(0)).reshape(-1)
        table[i, :k_len] = slots[:k_len]
    return table


class TestPagedAttentionVarlenTorch(unittest.TestCase):
    def _assert_close(self, actual: torch.Tensor, ref_fp32: torch.Tensor, dtype: torch.dtype):
        self.assertEqual(actual.dtype, dtype)
        self.assertEqual(actual.shape, ref_fp32.shape)
        self.assertTrue(actual.is_contiguous())
        tol = 1e-5 if dtype == torch.float32 else 1e-2
        max_diff = (actual.float() - ref_fp32).abs().max().item() if actual.numel() > 0 else 0.0
        self.assertLess(max_diff, tol, f"max_diff={max_diff} >= tol={tol} for dtype={dtype}")

    def test_pure_prefill_mha_gqa_mqa(self):
        gen = torch.Generator().manual_seed(101)
        seqlens = [5, 1, 9, 4]
        cu_q = torch.tensor([0] + seqlens, dtype=torch.int32).cumsum(0)
        cache_seqlens = torch.tensor(seqlens, dtype=torch.int32)
        total_q = sum(seqlens)
        num_slots = total_q + 16
        head_dim = 64

        for num_qo_heads, num_kv_heads in [(4, 4), (8, 2), (8, 1)]:
            for dtype in (torch.float32, torch.bfloat16):
                q = torch.randn((total_q, num_qo_heads, head_dim), generator=gen, dtype=dtype)
                k_cache = torch.randn((num_slots, num_kv_heads, head_dim), generator=gen, dtype=dtype)
                v_cache = torch.randn((num_slots, num_kv_heads, head_dim), generator=gen, dtype=dtype)
                table = _make_shuffled_page_table(seqlens, page_size=1, total_pages=num_slots, gen=gen)

                out = paged_attention_varlen_torch(q, k_cache, v_cache, table, cache_seqlens, cu_q)
                ref = reference_paged_attention(q, k_cache, v_cache, table, cache_seqlens, cu_q)
                self._assert_close(out, ref, dtype)

    def test_pure_decode(self):
        gen = torch.Generator().manual_seed(102)
        seqlens_k = [1, 7, 15, 33]
        seqlens_q = [1, 1, 1, 1]
        cu_q = torch.tensor([0] + seqlens_q, dtype=torch.int32).cumsum(0)
        cache_seqlens = torch.tensor(seqlens_k, dtype=torch.int32)
        total_q = sum(seqlens_q)
        num_slots = sum(seqlens_k) + 20
        head_dim = 64

        for num_qo_heads, num_kv_heads in [(4, 4), (8, 2)]:
            for dtype in (torch.float32, torch.bfloat16):
                q = torch.randn((total_q, num_qo_heads, head_dim), generator=gen, dtype=dtype)
                k_cache = torch.randn((num_slots, num_kv_heads, head_dim), generator=gen, dtype=dtype)
                v_cache = torch.randn((num_slots, num_kv_heads, head_dim), generator=gen, dtype=dtype)
                table = _make_shuffled_page_table(seqlens_k, page_size=1, total_pages=num_slots, gen=gen)

                out = paged_attention_varlen_torch(q, k_cache, v_cache, table, cache_seqlens, cu_q)
                ref = reference_paged_attention(q, k_cache, v_cache, table, cache_seqlens, cu_q)
                self._assert_close(out, ref, dtype)

    def test_chunked_prefill_and_prefix_cache_hit(self):
        gen = torch.Generator().manual_seed(103)
        # 1 < q_len < k_len exercises bottom-right aligned causal mask
        seqlens_q = [4, 5, 3, 2]
        seqlens_k = [10, 17, 4, 15]
        cu_q = torch.tensor([0] + seqlens_q, dtype=torch.int32).cumsum(0)
        cache_seqlens = torch.tensor(seqlens_k, dtype=torch.int32)
        total_q = sum(seqlens_q)
        num_slots = sum(seqlens_k) + 16
        head_dim = 64

        for dtype in (torch.float32, torch.bfloat16):
            q = torch.randn((total_q, 8, head_dim), generator=gen, dtype=dtype)
            k_cache = torch.randn((num_slots, 2, head_dim), generator=gen, dtype=dtype)
            v_cache = torch.randn((num_slots, 2, head_dim), generator=gen, dtype=dtype)
            table = _make_shuffled_page_table(seqlens_k, page_size=1, total_pages=num_slots, gen=gen)

            out = paged_attention_varlen_torch(q, k_cache, v_cache, table, cache_seqlens, cu_q)
            ref = reference_paged_attention(q, k_cache, v_cache, table, cache_seqlens, cu_q)
            self._assert_close(out, ref, dtype)

    def test_mixed_batch(self):
        gen = torch.Generator().manual_seed(104)
        # Req 0: pure prefill (6/6), Req 1: chunked/prefix-hit (4/11), Req 2: decode (1/15), Req 3: single-token prefill (1/1)
        seqlens_q = [6, 4, 1, 1]
        seqlens_k = [6, 11, 15, 1]
        cu_q = torch.tensor([0] + seqlens_q, dtype=torch.int32).cumsum(0)
        cache_seqlens = torch.tensor(seqlens_k, dtype=torch.int32)
        total_q = sum(seqlens_q)
        num_slots = sum(seqlens_k) + 16
        head_dim = 64

        for dtype in (torch.float32, torch.bfloat16):
            q = torch.randn((total_q, 6, head_dim), generator=gen, dtype=dtype)
            k_cache = torch.randn((num_slots, 2, head_dim), generator=gen, dtype=dtype)
            v_cache = torch.randn((num_slots, 2, head_dim), generator=gen, dtype=dtype)
            table = _make_shuffled_page_table(seqlens_k, page_size=1, total_pages=num_slots, gen=gen)

            out = paged_attention_varlen_torch(q, k_cache, v_cache, table, cache_seqlens, cu_q)
            ref = reference_paged_attention(q, k_cache, v_cache, table, cache_seqlens, cu_q)
            self._assert_close(out, ref, dtype)

    def test_empty_padding_requests(self):
        gen = torch.Generator().manual_seed(105)
        # Include q_len == 0 (with k_len == 0 and k_len > 0) and q_len > 0 with k_len == 0
        seqlens_q = [4, 0, 1, 0, 2]
        seqlens_k = [7, 0, 5, 3, 0]
        cu_q = torch.tensor([0] + seqlens_q, dtype=torch.int32).cumsum(0)
        cache_seqlens = torch.tensor(seqlens_k, dtype=torch.int32)
        total_q = sum(seqlens_q)
        num_slots = 32
        head_dim = 32

        for dtype in (torch.float32, torch.bfloat16):
            q = torch.randn((total_q, 4, head_dim), generator=gen, dtype=dtype)
            k_cache = torch.randn((num_slots, 2, head_dim), generator=gen, dtype=dtype)
            v_cache = torch.randn((num_slots, 2, head_dim), generator=gen, dtype=dtype)
            table = _make_shuffled_page_table(seqlens_k, page_size=1, total_pages=num_slots, gen=gen)

            out = paged_attention_varlen_torch(q, k_cache, v_cache, table, cache_seqlens, cu_q)
            ref = reference_paged_attention(q, k_cache, v_cache, table, cache_seqlens, cu_q)
            self._assert_close(out, ref, dtype)
            # Req 4 has k_len == 0, its output slice [5:7] must be strictly zeros
            self.assertTrue(torch.all(out[5:7] == 0))

        # Completely empty q batch
        empty_q = torch.empty((0, 4, head_dim), dtype=torch.float32)
        k_cache = torch.randn((8, 2, head_dim), dtype=torch.float32)
        v_cache = torch.randn((8, 2, head_dim), dtype=torch.float32)
        out_empty = paged_attention_varlen_torch(
            empty_q,
            k_cache,
            v_cache,
            torch.zeros((2, 0), dtype=torch.int32),
            torch.zeros((2,), dtype=torch.int32),
            torch.zeros((3,), dtype=torch.int32),
        )
        self.assertEqual(out_empty.shape, (0, 4, head_dim))

    def test_non_contiguous_q_from_qkv_split(self):
        gen = torch.Generator().manual_seed(106)
        seqlens_q = [5, 3, 1]
        seqlens_k = [5, 9, 12]
        cu_q = torch.tensor([0] + seqlens_q, dtype=torch.int32).cumsum(0)
        cache_seqlens = torch.tensor(seqlens_k, dtype=torch.int32)
        total_q = sum(seqlens_q)
        num_qo_heads, num_kv_heads, head_dim = 8, 2, 64
        qo_dim = num_qo_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        num_slots = 40

        for dtype in (torch.float32, torch.bfloat16):
            qkv = torch.randn((total_q, qo_dim + 2 * kv_dim), generator=gen, dtype=dtype)
            q_2d, _, _ = qkv.split([qo_dim, kv_dim, kv_dim], dim=-1)
            q = q_2d.view(-1, num_qo_heads, head_dim)
            self.assertFalse(q.is_contiguous())

            k_cache = torch.randn((num_slots, num_kv_heads, head_dim), generator=gen, dtype=dtype)
            v_cache = torch.randn((num_slots, num_kv_heads, head_dim), generator=gen, dtype=dtype)
            table = _make_shuffled_page_table(seqlens_k, page_size=1, total_pages=num_slots, gen=gen)

            out = paged_attention_varlen_torch(q, k_cache, v_cache, table, cache_seqlens, cu_q)
            ref = reference_paged_attention(q, k_cache, v_cache, table, cache_seqlens, cu_q)
            self._assert_close(out, ref, dtype)
            # Downstream AttentionLayer.forward calls `o.view(-1, qo_attn_dim)`
            self.assertEqual(out.view(-1, qo_dim).shape, (total_q, qo_dim))

    def test_paged_4d_kv_cache_page_size_1_and_16_shuffled(self):
        gen = torch.Generator().manual_seed(107)
        # k_len values include non-multiples of 16 (5, 23, 37) and exact multiple (16)
        seqlens_q = [5, 4, 7, 1]
        seqlens_k = [5, 16, 23, 37]
        cu_q = torch.tensor([0] + seqlens_q, dtype=torch.int32).cumsum(0)
        cache_seqlens = torch.tensor(seqlens_k, dtype=torch.int32)
        total_q = sum(seqlens_q)
        num_qo_heads, num_kv_heads, head_dim = 8, 2, 64

        for page_size in (1, 16):
            num_pages = sum((k + page_size - 1) // page_size for k in seqlens_k) + 4
            for dtype in (torch.float32, torch.bfloat16):
                q = torch.randn((total_q, num_qo_heads, head_dim), generator=gen, dtype=dtype)
                k_cache = torch.randn(
                    (num_pages, page_size, num_kv_heads, head_dim), generator=gen, dtype=dtype
                )
                v_cache = torch.randn(
                    (num_pages, page_size, num_kv_heads, head_dim), generator=gen, dtype=dtype
                )
                table = _make_shuffled_page_table(
                    seqlens_k, page_size=page_size, total_pages=num_pages, gen=gen
                )

                out = paged_attention_varlen_torch(q, k_cache, v_cache, table, cache_seqlens, cu_q)
                ref = reference_paged_attention(q, k_cache, v_cache, table, cache_seqlens, cu_q)
                self._assert_close(out, ref, dtype)


class TestCPUAttentionBackend(unittest.TestCase):
    def setUp(self) -> None:
        self._old_ctx = core._GLOBAL_CTX
        self._old_tp = dist_info._TP_INFO
        core._GLOBAL_CTX = None
        dist_info._TP_INFO = None

    def tearDown(self) -> None:
        core._GLOBAL_CTX = self._old_ctx
        dist_info._TP_INFO = self._old_tp

    def test_backend_prefill_then_decode_and_graph_errors(self):
        dist_info.set_tp_info(rank=0, size=1)
        page_size = 16
        num_pages = 8
        model_cfg = ModelConfig(
            num_layers=2,
            num_qo_heads=8,
            num_kv_heads=2,
            head_dim=64,
            hidden_size=512,
            vocab_size=128,
            intermediate_size=1024,
            rms_norm_eps=1e-6,
            rotary_config=RotaryConfig(
                head_dim=64, rotary_dim=64, max_position=256, base=10000.0, scaling=None
            ),
            hidden_act="silu",
            tie_word_embeddings=False,
            num_experts=0,
            num_experts_per_tok=0,
            moe_intermediate_size=0,
            norm_topk_prob=False,
            model_type="llama",
            architectures=["LlamaForCausalLM"],
        )

        ctx = Context(page_size=page_size)
        core.set_global_ctx(ctx)
        ctx.kv_cache = create_kvcache_pool(
            model_config=model_cfg,
            num_pages=num_pages,
            page_size=page_size,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        ctx.page_table = torch.zeros((4, 64), dtype=torch.int32, device="cpu")
        backend = create_attention_backend("cpu", model_cfg)
        self.assertIsInstance(backend, CPUAttentionBackend)

        # Prefill 2 requests with shuffled pages: req0 len=19 (2 pages), req1 len=5 (1 page)
        # Assign physical pages: req0 -> page 5, page 2; req1 -> page 6
        req0_slots = torch.cat(
            [torch.arange(5 * 16, 6 * 16, dtype=torch.int32), torch.arange(2 * 16, 2 * 16 + 3, dtype=torch.int32)]
        )
        req1_slots = torch.arange(6 * 16, 6 * 16 + 5, dtype=torch.int32)
        ctx.page_table[0, :19] = req0_slots
        ctx.page_table[1, :5] = req1_slots

        req0 = Req(
            input_ids=torch.arange(19, dtype=torch.int32),
            table_idx=0,
            cached_len=0,
            output_len=4,
            uid=0,
            sampling_params=SamplingParams(),
            cache_handle=None,  # type: ignore
        )
        req1 = Req(
            input_ids=torch.arange(5, dtype=torch.int32),
            table_idx=1,
            cached_len=0,
            output_len=4,
            uid=1,
            sampling_params=SamplingParams(),
            cache_handle=None,  # type: ignore
        )
        batch = Batch(reqs=[req0, req1], phase="prefill")
        batch.padded_reqs = batch.reqs
        batch.out_loc = torch.cat([req0_slots, req1_slots])
        backend.prepare_metadata(batch)

        self.assertIsInstance(batch.attn_metadata, CPUMetadata)
        self.assertEqual(batch.attn_metadata.get_last_indices(2).tolist(), [18, 23])

        gen = torch.Generator().manual_seed(202)
        qo_dim = 8 * 64
        kv_dim = 2 * 64
        qkv = torch.randn((24, qo_dim + 2 * kv_dim), generator=gen, dtype=torch.float32)
        q, k, v = qkv.split([qo_dim, kv_dim, kv_dim], dim=-1)
        q_3d = q.view(-1, 8, 64)
        out_prefill = backend.forward(q_3d, k, v, layer_id=0, batch=batch)

        ref_prefill = reference_paged_attention(
            q=q_3d,
            k_cache=ctx.kv_cache.k_cache(0),
            v_cache=ctx.kv_cache.v_cache(0),
            token_page_table=batch.attn_metadata.token_page_table,
            cache_seqlens=batch.attn_metadata.cache_seqlens,
            cu_seqlens_q=batch.attn_metadata.cu_seqlens_q,
            softmax_scale=64**-0.5,
        )
        self.assertLess((out_prefill - ref_prefill).abs().max().item(), 1e-5)

        # Simulate decode step: append 1 token to each request
        req0.complete_one()
        req1.complete_one()
        ctx.page_table[0, 19] = 2 * 16 + 3
        ctx.page_table[1, 5] = 6 * 16 + 5
        decode_batch = Batch(reqs=[req0, req1], phase="decode")
        decode_batch.padded_reqs = decode_batch.reqs
        decode_batch.out_loc = torch.tensor([2 * 16 + 3, 6 * 16 + 5], dtype=torch.int32)
        backend.prepare_metadata(decode_batch)

        qkv_d = torch.randn((2, qo_dim + 2 * kv_dim), generator=gen, dtype=torch.float32)
        qd, kd, vd = qkv_d.split([qo_dim, kv_dim, kv_dim], dim=-1)
        qd_3d = qd.view(-1, 8, 64)
        out_decode = backend.forward(qd_3d, kd, vd, layer_id=0, batch=decode_batch)

        ref_decode = reference_paged_attention(
            q=qd_3d,
            k_cache=ctx.kv_cache.k_cache(0),
            v_cache=ctx.kv_cache.v_cache(0),
            token_page_table=decode_batch.attn_metadata.token_page_table,
            cache_seqlens=decode_batch.attn_metadata.cache_seqlens,
            cu_seqlens_q=decode_batch.attn_metadata.cu_seqlens_q,
            softmax_scale=64**-0.5,
        )
        self.assertLess((out_decode - ref_decode).abs().max().item(), 1e-5)

        # Graph methods must raise explicit NotImplementedError
        with self.assertRaisesRegex(NotImplementedError, "CUDA Graph is not supported on CPU"):
            backend.init_capture_graph(64, [1, 2])
        with self.assertRaisesRegex(NotImplementedError, "CUDA Graph is not supported on CPU"):
            backend.prepare_for_capture(decode_batch)
        with self.assertRaisesRegex(NotImplementedError, "CUDA Graph is not supported on CPU"):
            backend.prepare_for_replay(decode_batch)


if __name__ == "__main__":
    unittest.main()
