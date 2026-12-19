"""Phase 2 Zixia FPGA verification suite (Multi-MP-ready 5D KV, Hybrid P/D Attention,
No-L2 Triton Fusion, Phase-Adaptive RMSNorm, trsp1+tied LMHead, and Pinned Sampler).
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

import safetensors.torch
import torch
import torch.nn.functional as F

import minisgl.core as core
import minisgl.distributed.impl as dist_impl
import minisgl.distributed.info as dist_info
from minisgl.attention import create_attention_backend
from minisgl.attention.zixia import ZixiaAttentionBackend, _gather_5d_kv_for_req
from minisgl.core import Batch, Context, Req, SamplingParams
from minisgl.engine.sample import BatchSamplingArgs, Sampler
from minisgl.kernel.triton.zixia_fused import (
    triton_fused_add_rmsnorm,
    triton_fused_rope_and_store_kv_5d,
    triton_silu_and_mul,
)
from minisgl.kvcache import create_kvcache_pool
from minisgl.kvcache.zixia_pool import ZixiaKVCache
from minisgl.layers.activation import silu_and_mul
from minisgl.layers.embedding import ParallelLMHead, VocabParallelEmbedding
from minisgl.layers.linear import LinearReplicated, linear_forward
from minisgl.layers.norm import RMSNormFused
from minisgl.layers.rotary import RotaryEmbedding, set_rope_device
from minisgl.llm import LLM
from minisgl.models.config import ModelConfig, RotaryConfig
from minisgl.models.weight import load_weight
from minisgl.utils import (
    device_synchronize,
    get_device_module,
    get_zixia_weight_layout_flags,
    is_zixia_available,
    prepare_model_weights_for_zixia,
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_zixia_cmodel import _create_tiny_model_with_safetensors, _save_tiny_tokenizer


def _reset_minisgl_globals() -> None:
    core._GLOBAL_CTX = None
    dist_info._TP_INFO = None
    dist_impl.DistributedCommunicator.plugins = [dist_impl.TorchDistributedImpl()]


def _ensure_zixia_device() -> torch.device:
    dev_mod = get_device_module("zixia")
    assert dev_mod is not None and dev_mod.is_available()
    if hasattr(dev_mod, "init"):
        dev_mod.init()
    dev = torch.device("zixia:0")
    dev_mod.set_device(dev)
    if hasattr(dev_mod, "default_stream"):
        dev_mod.set_stream(dev_mod.default_stream(dev))
    return dev


@contextmanager
def _env_override(**kwargs: str | None):
    saved = {k: os.environ.get(k) for k in kwargs}
    try:
        for k, v in kwargs.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, old in saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def _create_tiny_tied_bf16_qwen3(root: str) -> str:
    """Create a tiny Qwen3 checkpoint with tie_word_embeddings=True and bf16 weights."""
    model_dir = Path(root) / "tiny-qwen3-tied-bf16"
    model_dir.mkdir(parents=True, exist_ok=True)
    vocab_size, hidden_size, intermediate_size = 128, 128, 256
    num_layers, num_qo_heads, num_kv_heads, head_dim = 2, 4, 2, 64
    _save_tiny_tokenizer(model_dir, vocab_size=vocab_size)

    config = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_qo_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "hidden_act": "silu",
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
    }
    (model_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    gen = torch.Generator().manual_seed(321)

    def _w(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.15).to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _w(vocab_size, hidden_size),
        "model.norm.weight": torch.ones(hidden_size, dtype=torch.bfloat16),
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones(hidden_size, dtype=torch.bfloat16)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones(
            hidden_size, dtype=torch.bfloat16
        )
        tensors[f"{p}.self_attn.q_proj.weight"] = _w(num_qo_heads * head_dim, hidden_size)
        tensors[f"{p}.self_attn.k_proj.weight"] = _w(num_kv_heads * head_dim, hidden_size)
        tensors[f"{p}.self_attn.v_proj.weight"] = _w(num_kv_heads * head_dim, hidden_size)
        tensors[f"{p}.self_attn.o_proj.weight"] = _w(hidden_size, num_qo_heads * head_dim)
        tensors[f"{p}.self_attn.q_norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.k_norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
        tensors[f"{p}.mlp.gate_proj.weight"] = _w(intermediate_size, hidden_size)
        tensors[f"{p}.mlp.up_proj.weight"] = _w(intermediate_size, hidden_size)
        tensors[f"{p}.mlp.down_proj.weight"] = _w(hidden_size, intermediate_size)

    safetensors.torch.save_file(tensors, str(model_dir / "model.safetensors"))
    return str(model_dir)


@unittest.skipUnless(is_zixia_available(), "Zixia device is not available")
class TestZixiaPhase2(unittest.TestCase):
    def setUp(self) -> None:
        _reset_minisgl_globals()

    def tearDown(self) -> None:
        _reset_minisgl_globals()

    def test_trsp1_linear_and_tied_lm_head_integrity(self):
        dev = _ensure_zixia_device()
        dist_info.set_tp_info(rank=0, size=1)
        torch.manual_seed(11)

        from minisgl.layers.base import BaseOP

        class _MiniModel(BaseOP):
            def __init__(self):
                self.embed = VocabParallelEmbedding(128, 128)
                self.proj = LinearReplicated(128, 256, has_bias=False)
                self.lm_head = ParallelLMHead(
                    128, 128, tie_word_embeddings=True, tied_embedding=self.embed
                )

            def forward(self, x):
                return x

        w_emb = (torch.randn(128, 128, dtype=torch.float16) * 0.1)
        w_proj = (torch.randn(256, 128, dtype=torch.float16) * 0.1)
        m = _MiniModel()
        m.embed.weight = w_emb.to(dev)
        m.proj.weight = w_proj.to(dev)

        converted = prepare_model_weights_for_zixia(m, enable_trsp1=True, enable_pnm=False)
        self.assertEqual(converted, 2)
        self.assertTrue(m.proj._weight_is_trsp1)
        self.assertEqual(get_zixia_weight_layout_flags(m.proj.weight), (True, False))

        # Tied embed_tokens MUST remain untouched row-major for F.embedding!
        self.assertEqual(get_zixia_weight_layout_flags(m.embed.weight), (False, False))
        self.assertIsNotNone(m.lm_head._trsp1_weight)
        self.assertEqual(get_zixia_weight_layout_flags(m.lm_head._trsp1_weight), (True, False))

        ids = torch.tensor([0, 7, 42, 127], dtype=torch.int32)
        emb_out = m.embed.forward(ids.to(dev)).cpu()
        self.assertTrue(torch.equal(emb_out, F.embedding(ids.long(), w_emb)))

        x = torch.randn(4, 128, dtype=torch.float16)
        proj_ref = F.linear(x.float(), w_proj.float())
        proj_out = m.proj.forward(x.to(dev)).cpu().float()
        self.assertLess((proj_out - proj_ref).abs().max().item(), 1e-2)

        # Direct linear_forward without weight_preconverted must ALSO preserve trsp1
        direct_out = linear_forward(x.to(dev), m.proj.weight, None).cpu().float()
        self.assertLess((direct_out - proj_ref).abs().max().item(), 1e-2)

        # Tied ParallelLMHead uses _trsp1_weight and matches F.linear(x, w_emb)
        lm_ref = F.linear(x.float(), w_emb.float())
        lm_out = linear_forward(x.to(dev), m.lm_head._trsp1_weight, None, weight_preconverted=True).cpu().float()
        self.assertLess((lm_out - lm_ref).abs().max().item(), 1e-2)

    def test_phase_adaptive_rmsnorm_and_triton_silu_mul(self):
        dev = _ensure_zixia_device()
        torch.manual_seed(17)

        fnorm = RMSNormFused(256, eps=1e-6)
        w = torch.randn(256, dtype=torch.float16)
        fnorm.weight = w.to(dev)

        # Test both Decode (below threshold -> Triton) and Prefill (above threshold -> native DMA)
        with _env_override(MINISGL_ZIXIA_TRITON_FUSION="1", MINISGL_ZIXIA_ADD_RMSNORM_THRESHOLD="1024"):
            for M in (2, 16):  # 2*256=512 <= 1024 (Triton), 16*256=4096 > 1024 (native DMA)
                x = torch.randn(M, 256, dtype=torch.float16)
                r = torch.randn(M, 256, dtype=torch.float16)
                h_ref = (x.float() + r.float()).to(torch.float16).float()
                y_ref = h_ref * torch.rsqrt((h_ref**2).mean(-1, keepdim=True) + 1e-6) * w.float()
                y_out, r_out = fnorm.forward(x.to(dev), r.to(dev))
                self.assertLess((r_out.cpu().float() - h_ref).abs().max().item(), 5e-3)
                self.assertLess((y_out.cpu().float() - y_ref).abs().max().item(), 5e-3)

        # Direct Triton kernels
        x_t = torch.randn(3, 256, dtype=torch.float16)
        r_t = torch.randn(3, 256, dtype=torch.float16)
        h_ref = (x_t.float() + r_t.float()).to(torch.float16).float()
        y_ref = h_ref * torch.rsqrt((h_ref**2).mean(-1, keepdim=True) + 1e-6) * w.float()
        yt, rt = triton_fused_add_rmsnorm(x_t.to(dev), r_t.to(dev), w.to(dev), 1e-6)
        self.assertLess((rt.cpu().float() - h_ref).abs().max().item(), 5e-3)
        self.assertLess((yt.cpu().float() - y_ref).abs().max().item(), 5e-3)

        gu = torch.randn(5, 512, dtype=torch.float16)
        g_ref, u_ref = gu.chunk(2, dim=-1)
        sm_ref = F.silu(g_ref.float()) * u_ref.float()
        with _env_override(MINISGL_ZIXIA_TRITON_FUSION="1"):
            sm_out = silu_and_mul(gu.to(dev)).cpu().float()
        self.assertLess((sm_out - sm_ref).abs().max().item(), 5e-3)
        sm_direct = triton_silu_and_mul(gu.to(dev)).cpu().float()
        self.assertLess((sm_direct - sm_ref).abs().max().item(), 5e-3)

    def test_multi_mp_5d_kv_triton_rope_scatter_and_gather(self):
        """Verify Multi-MP Head-Sharded 5D KV scatter (with padded stride_mp) & gather math."""
        dev = _ensure_zixia_device()
        dist_info.set_tp_info(rank=0, size=1)
        torch.manual_seed(23)

        T, Hq, Hkv, D = 5, 8, 4, 64
        mp_dim = 2
        head_k_per_mp = Hkv // mp_dim
        num_pages, page_size = 4, 16

        # Simulate 2 MiB-style padded stride_mp on a flat buffer to test arbitrary stride_mp!
        mp_natural_elems = num_pages * page_size * head_k_per_mp * D
        padded_mp_elems = mp_natural_elems + 4096
        k_flat = torch.zeros(mp_dim * padded_mp_elems, dtype=torch.float16, device=dev)
        v_flat = torch.zeros(mp_dim * padded_mp_elems, dtype=torch.float16, device=dev)
        strides = (padded_mp_elems, page_size * head_k_per_mp * D, head_k_per_mp * D, D, 1)
        shape = (mp_dim, num_pages, page_size, head_k_per_mp, D)
        k_cache = k_flat.as_strided(shape, strides)
        v_cache = v_flat.as_strided(shape, strides)

        with torch.device(dev):
            rope = RotaryEmbedding(head_size=D, rotary_dim=D, max_position_embeddings=64, base=10000.0)
        rope_cpu = RotaryEmbedding(head_size=D, rotary_dim=D, max_position_embeddings=64, base=10000.0)

        qkv = torch.randn(T, (Hq + 2 * Hkv) * D, dtype=torch.float16)
        positions = torch.tensor([0, 1, 2, 16, 17], dtype=torch.int32)
        # Span 2 non-contiguous pages: page 2 (slots 32..34) and page 1 (slots 16..17)
        out_loc = torch.tensor([32, 33, 34, 16, 17], dtype=torch.int32)

        q_ref, k_ref, v_ref = qkv.clone().split([Hq * D, Hkv * D, Hkv * D], dim=-1)
        rope_cpu.forward(positions, q_ref, k_ref)
        q_ref = q_ref.view(T, Hq, D).float()
        k_ref = k_ref.view(T, Hkv, D).float()
        v_ref = v_ref.view(T, Hkv, D).float()

        qkv_d = qkv.to(dev)
        q_v, k_v, v_v = qkv_d.split([Hq * D, Hkv * D, Hkv * D], dim=-1)
        q_out, k_out = triton_fused_rope_and_store_kv_5d(
            q=q_v,
            k=k_v,
            v=v_v,
            positions=positions.to(dev),
            cos_sin_cache=rope._cos_sin_cache,
            out_loc=out_loc.to(dev),
            k_cache_5d=k_cache,
            v_cache_5d=v_cache,
            page_size=page_size,
            return_k_rot=True,
        )
        self.assertLess((q_out.cpu().float() - q_ref).abs().max().item(), 2e-3)
        self.assertLess((k_out.cpu().float() - k_ref).abs().max().item(), 2e-3)

        # Verify multi-MP _gather_5d_kv_for_req reconstructs exact K and V across pages [2, 1]!
        page_ids = torch.tensor([2, 1], dtype=torch.long, device=dev)
        k_g = _gather_5d_kv_for_req(k_cache, page_ids, 2 * page_size, Hkv, D).cpu().float()
        v_g = _gather_5d_kv_for_req(v_cache, page_ids, 2 * page_size, Hkv, D).cpu().float()
        # Slots 0,1,2 of gathered correspond to page 2 offsets 0,1,2; slots 16,17 -> page 1 offsets 0,1
        gathered_idx = [0, 1, 2, 16, 17]
        self.assertLess((k_g[gathered_idx] - k_ref).abs().max().item(), 2e-3)
        self.assertLess((v_g[gathered_idx] - v_ref).abs().max().item(), 1e-4)

        # Also verify ZixiaKVCache.store_kv multi-MP fallback (mp_dim=2, use_pnm=False)
        pool2 = ZixiaKVCache(
            num_kv_heads=Hkv,
            num_layers=1,
            head_dim=D,
            num_pages=num_pages,
            page_size=page_size,
            dtype=torch.float16,
            device=dev,
            mp_dim=2,
            use_pnm=False,
        )
        self.assertEqual(tuple(pool2.k_cache(0).shape), (2, num_pages, page_size, 2, D))
        pool2.store_kv(k_out, v_v.reshape(T, Hkv, D), out_loc.to(dev), layer_id=0)
        k_g2 = _gather_5d_kv_for_req(pool2.k_cache(0), page_ids, 2 * page_size, Hkv, D).cpu().float()
        self.assertLess((k_g2[gathered_idx] - k_ref).abs().max().item(), 2e-3)

    def test_zixia_attention_backend_pagesizes_and_pinned_sampler(self):
        dev = _ensure_zixia_device()
        dist_info.set_tp_info(rank=0, size=1)
        torch.manual_seed(29)

        model_cfg = ModelConfig(
            num_layers=1,
            num_qo_heads=16,
            num_kv_heads=8,
            head_dim=128,
            hidden_size=2048,
            vocab_size=256,
            intermediate_size=512,
            rms_norm_eps=1e-6,
            rotary_config=RotaryConfig(
                head_dim=128, rotary_dim=128, max_position=512, base=10000.0, scaling=None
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

        for ps in (16, 64, 256):
            core._GLOBAL_CTX = None
            ctx = Context(page_size=ps)
            core.set_global_ctx(ctx)
            num_pages = 8
            kv_pool = create_kvcache_pool(
                model_config=model_cfg,
                num_pages=num_pages,
                page_size=ps,
                dtype=torch.float16,
                device=dev,
                use_zixia_5d=True,
            )
            self.assertIsInstance(kv_pool, ZixiaKVCache)
            ctx.kv_cache = kv_pool
            ctx.page_table = torch.zeros((4, 512), dtype=torch.int32, device=dev)
            backend = create_attention_backend("zixia", model_cfg)
            self.assertIsInstance(backend, ZixiaAttentionBackend)

            # Populate 2 decode requests spanning page boundaries when ps=16 (Sk=20, 12)
            sk0, sk1 = 20, 12
            p0_slots = torch.arange(0, 2 * ps, dtype=torch.int32)
            p1_slots = torch.arange(3 * ps, 5 * ps, dtype=torch.int32)
            ctx.page_table[0, : 2 * ps] = p0_slots.to(dev)
            ctx.page_table[1, : 2 * ps] = p1_slots.to(dev)

            k0 = torch.randn(sk0, 8, 128, dtype=torch.float16) * 0.2
            v0 = torch.randn(sk0, 8, 128, dtype=torch.float16) * 0.2
            k1 = torch.randn(sk1, 8, 128, dtype=torch.float16) * 0.2
            v1 = torch.randn(sk1, 8, 128, dtype=torch.float16) * 0.2
            kv_pool.store_kv(k0.to(dev), v0.to(dev), p0_slots[:sk0].to(dev), layer_id=0)
            kv_pool.store_kv(k1.to(dev), v1.to(dev), p1_slots[:sk1].to(dev), layer_id=0)

            r0 = Req(torch.zeros(sk0, dtype=torch.int32), 0, sk0 - 1, 1, 0, SamplingParams(), None)  # type: ignore
            r1 = Req(torch.zeros(sk1, dtype=torch.int32), 1, sk1 - 1, 1, 1, SamplingParams(), None)  # type: ignore
            batch = Batch(reqs=[r0, r1], phase="decode")
            batch.padded_reqs = batch.reqs
            batch.out_loc = torch.tensor([int(p0_slots[sk0 - 1]), int(p1_slots[sk1 - 1])], dtype=torch.int32, device=dev)
            backend.prepare_metadata(batch)

            q = torch.randn(2, 16, 128, dtype=torch.float16) * 0.2
            out = backend.forward(
                q.to(dev),
                torch.stack([k0[-1], k1[-1]]).to(dev),
                torch.stack([v0[-1], v1[-1]]).to(dev),
                layer_id=0,
                batch=batch,
                kv_already_stored=True,
            ).cpu().float()

            refs = []
            for qb, kb, vb in ((q[0:1], k0, v0), (q[1:2], k1, v1)):
                kh = kb.transpose(0, 1).unsqueeze(0).repeat_interleave(2, dim=1)
                vh = vb.transpose(0, 1).unsqueeze(0).repeat_interleave(2, dim=1)
                ob = F.scaled_dot_product_attention(
                    qb.unsqueeze(2).float(), kh.float(), vh.float(), scale=128**-0.5
                )
                refs.append(ob.squeeze(0).squeeze(1))
            ref = torch.stack(refs, dim=0)
            self.assertLess((out - ref).abs().max().item(), 5e-3, f"5D decode mismatch for ps={ps}")

        # Verify pinned Sampler (including B=4 x 151936 greedy regression against
        # torch_zixia ac6f6ef multi-row large-vocab argmax reduction corruption!)
        sampler_big = Sampler(dev, vocab_size=151936)
        big_logits = torch.randn(4, 151936, dtype=torch.float16)
        big_ref = torch.argmax(big_logits, dim=-1)
        big_out = sampler_big.sample(big_logits.to(dev), BatchSamplingArgs(temperatures=None)).cpu()
        self.assertTrue(torch.equal(big_out, big_ref))

        sampler = Sampler(dev, vocab_size=256)
        logits = torch.randn(2, 256, dtype=torch.float16)
        sargs = BatchSamplingArgs(
            temperatures=torch.tensor([0.7, 0.7], dtype=torch.float32).to(dev),
            top_k=torch.tensor([32, 32], dtype=torch.int32).to(dev),
            top_p=torch.tensor([0.9, 0.9], dtype=torch.float32).to(dev),
        )
        toks = sampler.sample(logits.to(dev), sargs).cpu()
        self.assertEqual(tuple(toks.shape), (2,))
        self.assertIsNotNone(sampler._zixia_logits_buf)
        device_synchronize(dev)

    def test_e2e_phase2_zixia_backend_tied_qwen3_and_llama_golden_parity(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            # 1. Tied-embedding bf16 Qwen3 (exercises CPU bf16->fp16 cast, tied _trsp1_weight,
            #    QK-Norm non-inplace, Triton 3 fused kernels, 5D ZixiaAttentionBackend,
            #    chunked prefill, and RadixPrefixCache!)
            tied_qwen3_path = _create_tiny_tied_bf16_qwen3(tmp_dir)

            # Verify load_weight casts bf16 -> fp16 on CPU before H2D
            dev = _ensure_zixia_device()
            dist_info.set_tp_info(rank=0, size=1)
            loaded = dict(load_weight(tied_qwen3_path, dev, dtype=torch.float16))
            self.assertTrue(all(v.dtype == torch.float16 and v.device == dev for v in loaded.values()))

            # 2. Untied Llama checkpoint
            llama_path = _create_tiny_model_with_safetensors(
                tmp_dir, arch="LlamaForCausalLM", model_type="llama", seed=456
            )

            # Prompts longer than page_size=8 so RadixPrefixCache caches & hits full pages!
            prompts = [
                "hello world zixia cmodel mini sglang radix cache prefill decode",
                "hello world zixia cmodel mini sglang radix cache qwen llama",
            ]
            greedy_sp = [
                SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True),
                SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True),
            ]

            for label, mpath in (("tied-bf16-qwen3", tied_qwen3_path), ("untied-llama", llama_path)):
                _reset_minisgl_globals()
                set_rope_device(torch.device("cpu"))
                llm_cpu = LLM(
                    model_path=mpath,
                    device="cpu",
                    dtype=torch.float32,
                    attention_backend="torch_native",
                    use_dummy_weight=False,
                    page_size=8,
                    num_page_override=16,
                    max_seq_len_override=64,
                    max_extend_tokens=6,
                )
                try:
                    cpu_out = llm_cpu.generate(prompts, greedy_sp)
                finally:
                    llm_cpu.shutdown()

                _reset_minisgl_globals()
                with _env_override(
                    MINISGL_ZIXIA_TRSP1="1",
                    MINISGL_ZIXIA_TRITON_FUSION="1",
                    MINISGL_ZIXIA_ADD_RMSNORM_THRESHOLD="65536",
                ):
                    llm_zx = LLM(
                        model_path=mpath,
                        device="zixia",
                        dtype=torch.float16,
                        attention_backend="auto",  # auto-selects "zixia"!
                        use_dummy_weight=False,
                        page_size=8,
                        num_page_override=16,
                        max_seq_len_override=64,
                        max_extend_tokens=6,
                    )
                    try:
                        self.assertIsInstance(llm_zx.engine.attn_backend, ZixiaAttentionBackend)
                        self.assertIsInstance(llm_zx.engine.kv_cache, ZixiaKVCache)
                        zx_out = llm_zx.generate(prompts, greedy_sp)
                    finally:
                        llm_zx.shutdown()

                for i, (zo, co) in enumerate(zip(zx_out, cpu_out)):
                    self.assertEqual(
                        zo["token_ids"],
                        co["token_ids"],
                        f"[{label}] prompt {i} mismatch: zixia={zo['token_ids']} vs cpu={co['token_ids']}",
                    )


if __name__ == "__main__":
    unittest.main()
