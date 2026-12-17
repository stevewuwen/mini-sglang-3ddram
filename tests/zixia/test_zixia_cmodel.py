"""Real Zixia CMODEL (zixia:0) L0/L1/L2/L3 verification suite for mini-sglang-3ddram.

Runs directly on Zixia CMODEL (or real Zixia FPGA hardware) to verify:
  - L0: Auto-import of torch_zixia, safe init() + default_stream, free memory query
  - L1: Operator-level numerical parity vs CPU FP32 golden (RMSNorm, RMSNormFused,
        Linear, Embedding, LMHead, RoPE, SiLU+Mul, KV store, PagedAttention, Sampler)
  - L2/L3: End-to-end LlamaForCausalLM and Qwen3ForCausalLM (with QK-Norm & GQA)
        inference with real safetensors weights, Chunked Prefill, RadixPrefixCache,
        multi-request batching, and exact greedy token parity vs CPU FP32 golden.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import safetensors.torch
import torch
import torch.nn.functional as F

import minisgl.core as core
import minisgl.distributed.impl as dist_impl
import minisgl.distributed.info as dist_info
from minisgl.attention import create_attention_backend
from minisgl.attention.cpu import TorchNativeAttentionBackend, paged_attention_varlen_torch
from minisgl.core import Context, SamplingParams
from minisgl.engine.graph import get_free_memory
from minisgl.engine.sample import BatchSamplingArgs, Sampler
from minisgl.kvcache import create_kvcache_pool
from minisgl.layers.activation import silu_and_mul
from minisgl.layers.embedding import VocabParallelEmbedding
from minisgl.layers.linear import LinearReplicated
from minisgl.layers.norm import RMSNorm, RMSNormFused
from minisgl.layers.rotary import RotaryEmbedding, set_rope_device
from minisgl.llm import LLM
from minisgl.models.config import ModelConfig, RotaryConfig
from minisgl.utils import device_synchronize, get_device_module, is_zixia_available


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


def _save_tiny_tokenizer(model_dir: Path, vocab_size: int = 128) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab_words = [
        "<pad>",
        "<bos>",
        "<eos>",
        "<unk>",
        "hello",
        "world",
        "zixia",
        "cmodel",
        "mini",
        "sglang",
        "radix",
        "cache",
        "prefill",
        "decode",
        "qwen",
        "llama",
    ]
    vocab = {w: i for i, w in enumerate(vocab_words)}
    for i in range(len(vocab), vocab_size):
        vocab[f"tok_{i}"] = i

    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    try:
        from transformers import PreTrainedTokenizerFast

        fast_tok = PreTrainedTokenizerFast(
            tokenizer_object=tok,
            bos_token="<bos>",
            eos_token="<eos>",
            unk_token="<unk>",
            pad_token="<pad>",
        )
        fast_tok.save_pretrained(str(model_dir))
    except ImportError:
        tok.save(str(model_dir / "tokenizer.json"))
        tok_cfg = {
            "bos_token": "<bos>",
            "eos_token": "<eos>",
            "unk_token": "<unk>",
            "pad_token": "<pad>",
            "bos_token_id": vocab["<bos>"],
            "eos_token_id": vocab["<eos>"],
            "pad_token_id": vocab["<pad>"],
        }
        (model_dir / "tokenizer_config.json").write_text(
            json.dumps(tok_cfg, indent=2), encoding="utf-8"
        )


def _create_tiny_model_with_safetensors(
    root: str,
    *,
    arch: str = "LlamaForCausalLM",
    model_type: str = "llama",
    num_layers: int = 2,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    num_qo_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    vocab_size: int = 128,
    seed: int = 123,
) -> str:
    """Create a tiny real-safetensors Llama or Qwen3 checkpoint for golden parity tests."""
    model_dir = Path(root) / f"tiny-{model_type}"
    model_dir.mkdir(parents=True, exist_ok=True)
    _save_tiny_tokenizer(model_dir, vocab_size=vocab_size)

    config = {
        "architectures": [arch],
        "model_type": model_type,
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
        "tie_word_embeddings": False,
        "torch_dtype": "float16",
    }
    (model_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Use modest std (0.15) so greedy argmax has clear margins and stays well-conditioned in FP16.
    gen = torch.Generator().manual_seed(seed)
    scale = 0.15

    def _w(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(torch.float16)

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _w(vocab_size, hidden_size),
        "model.norm.weight": torch.ones(hidden_size, dtype=torch.float16),
        "lm_head.weight": _w(vocab_size, hidden_size),
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones(hidden_size, dtype=torch.float16)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones(
            hidden_size, dtype=torch.float16
        )
        tensors[f"{p}.self_attn.q_proj.weight"] = _w(num_qo_heads * head_dim, hidden_size)
        tensors[f"{p}.self_attn.k_proj.weight"] = _w(num_kv_heads * head_dim, hidden_size)
        tensors[f"{p}.self_attn.v_proj.weight"] = _w(num_kv_heads * head_dim, hidden_size)
        tensors[f"{p}.self_attn.o_proj.weight"] = _w(hidden_size, num_qo_heads * head_dim)
        if model_type == "qwen3":
            tensors[f"{p}.self_attn.q_norm.weight"] = torch.ones(head_dim, dtype=torch.float16)
            tensors[f"{p}.self_attn.k_norm.weight"] = torch.ones(head_dim, dtype=torch.float16)
        tensors[f"{p}.mlp.gate_proj.weight"] = _w(intermediate_size, hidden_size)
        tensors[f"{p}.mlp.up_proj.weight"] = _w(intermediate_size, hidden_size)
        tensors[f"{p}.mlp.down_proj.weight"] = _w(hidden_size, intermediate_size)

    safetensors.torch.save_file(tensors, str(model_dir / "model.safetensors"))
    return str(model_dir)


@unittest.skipUnless(is_zixia_available(), "Zixia device / CMODEL is not available")
class TestZixiaCModelOpsAndE2E(unittest.TestCase):
    def setUp(self) -> None:
        _reset_minisgl_globals()

    def tearDown(self) -> None:
        _reset_minisgl_globals()

    def test_l0_device_probe(self):
        dev = _ensure_zixia_device()
        free_mem = get_free_memory(dev)
        self.assertGreater(free_mem, 0)
        x = torch.randn(4, 16, dtype=torch.float16)
        y = (x.to(dev) * 2.0).cpu()
        self.assertTrue(torch.allclose(y, x * 2.0))

    def test_l1_operator_parity_on_zixia(self):
        dev = _ensure_zixia_device()
        torch.manual_seed(7)

        # 1. RMSNorm (2D + 3D non-contiguous QK-Norm inplace)
        norm = RMSNorm(64, eps=1e-6)
        w = torch.randn(64, dtype=torch.float16)
        norm.weight = w.to(dev)
        x2d = torch.randn(5, 64, dtype=torch.float16)
        ref2d = (
            x2d.float() * torch.rsqrt((x2d.float() ** 2).mean(-1, keepdim=True) + 1e-6) * w.float()
        )
        out2d = norm.forward(x2d.to(dev)).cpu().float()
        self.assertLess((out2d - ref2d).abs().max().item(), 5e-3)

        qkv = torch.randn(5, 8 * 64, dtype=torch.float16)
        qkv_d = qkv.to(dev)
        q_view = qkv_d[:, : 4 * 64].view(5, 4, 64)
        norm.forward_inplace(q_view)
        q_ref = qkv[:, : 4 * 64].view(5, 4, 64)
        q_ref_out = (
            q_ref.float()
            * torch.rsqrt((q_ref.float() ** 2).mean(-1, keepdim=True) + 1e-6)
            * w.float()
        )
        self.assertLess(
            (qkv_d[:, : 4 * 64].view(5, 4, 64).cpu().float() - q_ref_out).abs().max().item(), 5e-3
        )

        # 2. RMSNormFused (residual=None & residual!=None)
        fnorm = RMSNormFused(128, eps=1e-6)
        wf = torch.randn(128, dtype=torch.float16)
        fnorm.weight = wf.to(dev)
        xf = torch.randn(4, 128, dtype=torch.float16)
        rf = torch.randn(4, 128, dtype=torch.float16)
        h_ref = xf.float() + rf.float()
        y_ref = h_ref * torch.rsqrt((h_ref**2).mean(-1, keepdim=True) + 1e-6) * wf.float()
        x_d, r_d = xf.to(dev), rf.to(dev)
        x_out, r_out = fnorm.forward(x_d, r_d)
        self.assertLess((r_out.cpu().float() - h_ref).abs().max().item(), 5e-3)
        self.assertLess((x_out.cpu().float() - y_ref).abs().max().item(), 5e-3)

        # 3. Linear (native torch.ops.zixia.linear, decode M=1 and prefill M=5)
        lin = LinearReplicated(128, 256, has_bias=True)
        w_lin = torch.randn(256, 128, dtype=torch.float16) * 0.1
        b_lin = torch.randn(256, dtype=torch.float16) * 0.1
        lin.weight = w_lin.to(dev)
        lin.bias = b_lin.to(dev)
        for m in (1, 5):
            xm = torch.randn(m, 128, dtype=torch.float16)
            ref_m = F.linear(xm.float(), w_lin.float(), b_lin.float())
            out_m = lin.forward(xm.to(dev)).cpu().float()
            self.assertLess((out_m - ref_m).abs().max().item(), 1e-2)

        # 4. VocabParallelEmbedding
        dist_info.set_tp_info(rank=0, size=1)
        emb = VocabParallelEmbedding(128, 64)
        w_emb = torch.randn(128, 64, dtype=torch.float16)
        emb.weight = w_emb.to(dev)
        ids = torch.tensor([0, 5, 127, 3], dtype=torch.int32)
        out_emb = emb.forward(ids.to(dev)).cpu()
        self.assertTrue(torch.equal(out_emb, F.embedding(ids.long(), w_emb)))

        # 5. RotaryEmbedding (built on CPU, transferred to zixia, applied in-place on split views)
        with torch.device(dev):
            rope = RotaryEmbedding(head_size=64, rotary_dim=64, max_position_embeddings=64, base=10000.0)
        self.assertEqual(rope._cos_sin_cache.device, dev)
        rope_cpu = RotaryEmbedding(head_size=64, rotary_dim=64, max_position_embeddings=64, base=10000.0)
        pos = torch.tensor([0, 1, 2, 5, 6], dtype=torch.int32)
        qkv2 = torch.randn(5, (4 + 2 + 2) * 64, dtype=torch.float16)
        q_c, k_c, _ = qkv2.clone().split([256, 128, 128], dim=-1)
        rope_cpu.forward(pos, q_c, k_c)
        qkv2_d = qkv2.to(dev)
        q_z, k_z, _ = qkv2_d.split([256, 128, 128], dim=-1)
        rope.forward(pos.to(dev), q_z, k_z)
        self.assertLess((q_z.cpu().float() - q_c.float()).abs().max().item(), 1e-3)
        self.assertLess((k_z.cpu().float() - k_c.float()).abs().max().item(), 1e-3)

        # 6. silu_and_mul
        gu = torch.randn(4, 256, dtype=torch.float16)
        g_ref, u_ref = gu.chunk(2, dim=-1)
        sm_ref = F.silu(g_ref.float()) * u_ref.float()
        sm_out = silu_and_mul(gu.to(dev)).cpu().float()
        self.assertLess((sm_out - sm_ref).abs().max().item(), 5e-3)

        # 7. MHAKVCache.store_kv + paged_attention_varlen_torch (GQA + prefix/chunked mask + decode)
        model_cfg = ModelConfig(
            num_layers=1,
            num_qo_heads=4,
            num_kv_heads=2,
            head_dim=64,
            hidden_size=256,
            vocab_size=128,
            intermediate_size=512,
            rms_norm_eps=1e-6,
            rotary_config=RotaryConfig(
                head_dim=64, rotary_dim=64, max_position=64, base=10000.0, scaling=None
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
        ctx = Context(page_size=8)
        core.set_global_ctx(ctx)
        kv_pool = create_kvcache_pool(
            model_config=model_cfg, num_pages=4, page_size=8, dtype=torch.float16, device=dev
        )
        ctx.kv_cache = kv_pool
        backend = create_attention_backend("torch_native", model_cfg)
        self.assertIsInstance(backend, TorchNativeAttentionBackend)

        # Populate slots for 2 requests: req0 (prefill q=5, k=5), req1 (chunked/prefix q=3, k=7)
        k_vals = torch.randn(12, 2, 64, dtype=torch.float16)
        v_vals = torch.randn(12, 2, 64, dtype=torch.float16)
        locs = torch.tensor([0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14], dtype=torch.int32)
        kv_pool.store_kv(k_vals.to(dev), v_vals.to(dev), locs.to(dev), layer_id=0)

        # Build CPU reference KV pool
        kv_pool_cpu = create_kvcache_pool(
            model_config=model_cfg,
            num_pages=4,
            page_size=8,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        kv_pool_cpu.store_kv(k_vals.float(), v_vals.float(), locs, layer_id=0)

        q_batch = torch.randn(8, 4, 64, dtype=torch.float16)
        table = torch.tensor(
            [[0, 1, 2, 3, 4, 0, 0], [8, 9, 10, 11, 12, 13, 14]], dtype=torch.int32
        )
        cache_seqlens = torch.tensor([5, 7], dtype=torch.int32)
        cu_q = torch.tensor([0, 5, 8], dtype=torch.int32)

        attn_ref = paged_attention_varlen_torch(
            q_batch.float(),
            kv_pool_cpu.k_cache(0),
            kv_pool_cpu.v_cache(0),
            table,
            cache_seqlens,
            cu_q,
        )
        attn_z = paged_attention_varlen_torch(
            q_batch.to(dev),
            kv_pool.k_cache(0),
            kv_pool.v_cache(0),
            table.to(dev),
            cache_seqlens,
            cu_q,
        ).cpu().float()
        self.assertLess((attn_z - attn_ref).abs().max().item(), 5e-3)

        # 8. Sampler (greedy + top-k/top-p)
        sampler = Sampler(dev, vocab_size=128)
        logits = torch.randn(2, 128, dtype=torch.float16)
        greedy_tok = sampler.sample(logits.to(dev), BatchSamplingArgs(temperatures=None)).cpu()
        self.assertTrue(torch.equal(greedy_tok, torch.argmax(logits, dim=-1)))

        samp_args = BatchSamplingArgs(
            temperatures=torch.tensor([0.8, 0.8], dtype=torch.float32).to(dev),
            top_k=torch.tensor([16, 16], dtype=torch.int32).to(dev),
            top_p=torch.tensor([0.9, 0.9], dtype=torch.float32).to(dev),
        )
        stoch_tok = sampler.sample(logits.to(dev), samp_args).cpu()
        self.assertEqual(tuple(stoch_tok.shape), (2,))
        self.assertTrue(bool(((stoch_tok >= 0) & (stoch_tok < 128)).all()))
        device_synchronize(dev)

    def _run_golden_e2e_parity(self, arch: str, model_type: str):
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = _create_tiny_model_with_safetensors(
                tmp_dir, arch=arch, model_type=model_type
            )
            prompts = [
                "hello world zixia cmodel mini sglang",
                "hello world zixia cmodel radix cache",  # shares prefix!
            ]
            greedy_sp = [
                SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True),
                SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True),
            ]

            # 1. CPU FP32 Golden
            _reset_minisgl_globals()
            set_rope_device(torch.device("cpu"))
            llm_cpu = LLM(
                model_path=model_path,
                device="cpu",
                dtype=torch.float32,
                attention_backend="torch_native",
                use_dummy_weight=False,
                page_size=8,
                num_page_override=16,
                max_seq_len_override=64,
                max_extend_tokens=4,  # exercises chunked prefill + prefix cache
            )
            try:
                cpu_outputs = llm_cpu.generate(prompts, greedy_sp)
            finally:
                llm_cpu.shutdown()

            # 2. Zixia CMODEL FP16
            _reset_minisgl_globals()
            llm_zixia = LLM(
                model_path=model_path,
                device="zixia",
                dtype=torch.float16,
                attention_backend="torch_native",
                use_dummy_weight=False,
                page_size=8,
                num_page_override=16,
                max_seq_len_override=64,
                max_extend_tokens=4,
            )
            try:
                self.assertEqual(llm_zixia.device.type, "zixia")
                self.assertEqual(
                    llm_zixia.engine.attn_backend.__class__.__name__,
                    "TorchNativeAttentionBackend",
                )
                zixia_outputs = llm_zixia.generate(prompts, greedy_sp)

                # Also verify stochastic sampling (temperature + top_k + top_p) on Zixia
                stoch_outputs = llm_zixia.generate(
                    ["hello world zixia prefill decode"],
                    SamplingParams(
                        temperature=0.8, top_k=16, top_p=0.9, max_tokens=2, ignore_eos=True
                    ),
                )
                self.assertEqual(len(stoch_outputs[0]["token_ids"]), 2)
            finally:
                llm_zixia.shutdown()

            self.assertEqual(len(zixia_outputs), len(cpu_outputs))
            for i, (z_out, c_out) in enumerate(zip(zixia_outputs, cpu_outputs)):
                self.assertEqual(
                    z_out["token_ids"],
                    c_out["token_ids"],
                    f"{model_type} prompt {i} token mismatch: zixia={z_out['token_ids']} vs cpu={c_out['token_ids']}",
                )
                self.assertEqual(z_out["text"], c_out["text"])

    def test_l2_e2e_llama_safetensors_golden_parity(self):
        self._run_golden_e2e_parity(arch="LlamaForCausalLM", model_type="llama")

    def test_l2_e2e_qwen3_qknorm_safetensors_golden_parity(self):
        self._run_golden_e2e_parity(arch="Qwen3ForCausalLM", model_type="qwen3")


if __name__ == "__main__":
    unittest.main()
