"""Unit tests for Phase 1 Zixia (PrivateUse1) adaptation in mini-sglang-3ddram.

All tests run purely locally on CPU (using mocked `torch.zixia` where hardware APIs
are dispatched) so they validate the full Phase 1 surface with zero FPGA access.
"""

from __future__ import annotations

import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import safetensors.torch
import torch

import minisgl.core as core
import minisgl.distributed.impl as dist_impl
import minisgl.distributed.info as dist_info
from minisgl.attention import SUPPORTED_ATTENTION_BACKENDS, create_attention_backend
from minisgl.attention.cpu import (
    CPUMetadata,
    TorchNativeAttentionBackend,
    paged_attention_varlen_torch,
)
from minisgl.core import Context, SamplingParams
from minisgl.distributed import DistributedInfo
from minisgl.engine.config import EngineConfig
from minisgl.engine.engine import _adjust_config
from minisgl.engine.graph import get_free_memory
from minisgl.kernel.radix import _fast_compare_key_torch, fast_compare_key
from minisgl.kvcache import create_kvcache_pool
from minisgl.llm import LLM
from minisgl.models.config import ModelConfig, RotaryConfig
from minisgl.models.weight import load_weight
from minisgl.server.args import parse_args
from minisgl.utils import (
    device_empty_cache,
    device_reset_peak_memory_stats,
    device_synchronize,
    get_device_module,
    is_zixia_available,
    should_pin_memory,
)


def _create_tiny_llama_dir(root: str, include_safetensors: bool = False) -> str:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    model_dir = Path(root) / "tiny-llama-zixia"
    model_dir.mkdir(parents=True, exist_ok=True)

    vocab_words = [
        "<pad>",
        "<bos>",
        "<eos>",
        "<unk>",
        "hello",
        "world",
        "zixia",
        "pnm",
        "3d",
        "dram",
        "inference",
        "radix",
        "cache",
    ]
    vocab = {w: i for i, w in enumerate(vocab_words)}
    for i in range(len(vocab), 128):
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

    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": 128,
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "hidden_act": "silu",
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "float16",
    }
    (model_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    if include_safetensors:
        tensors = {
            "model.embed_tokens.weight": torch.randn(128, 256, dtype=torch.float16),
            "model.layers.0.self_attn.q_proj.weight": torch.randn(256, 256, dtype=torch.float16),
            "model.layers.0.self_attn.k_proj.weight": torch.randn(128, 256, dtype=torch.float16),
            "model.layers.0.self_attn.v_proj.weight": torch.randn(128, 256, dtype=torch.float16),
            "model.layers.0.input_layernorm.weight": torch.ones(256, dtype=torch.float16),
        }
        safetensors.torch.save_file(tensors, str(model_dir / "model.safetensors"))

    return str(model_dir)


def _make_fake_zixia_module(available: bool = True, free_bytes: int = 60 * 1024**3):
    calls: list[tuple[str, object]] = []

    def is_available() -> bool:
        return available

    def synchronize(device=None) -> None:
        calls.append(("synchronize", device))

    def empty_cache() -> None:
        calls.append(("empty_cache", None))

    def reset_peak_memory_stats(device=None) -> None:
        calls.append(("reset_peak_memory_stats", device))

    def mem_get_info(device=None):
        calls.append(("mem_get_info", device))
        return (free_bytes, 64 * 1024**3)

    mod = types.SimpleNamespace(
        is_available=is_available,
        synchronize=synchronize,
        empty_cache=empty_cache,
        reset_peak_memory_stats=reset_peak_memory_stats,
        mem_get_info=mem_get_info,
        _calls=calls,
    )
    return mod


def _reset_minisgl_globals() -> None:
    core._GLOBAL_CTX = None
    dist_info._TP_INFO = None
    dist_impl.DistributedCommunicator.plugins = [dist_impl.TorchDistributedImpl()]


class TestZixiaDeviceUtilsAndConfig(unittest.TestCase):
    def test_device_utils_dispatch_with_mocked_zixia(self):
        fake_zixia = _make_fake_zixia_module(available=True, free_bytes=123456789)
        fake_dev = types.SimpleNamespace(type="zixia")

        with mock.patch.object(torch, "zixia", fake_zixia, create=True):
            self.assertTrue(is_zixia_available())
            self.assertIs(get_device_module("zixia"), fake_zixia)
            self.assertIs(get_device_module("zixia:0"), fake_zixia)
            self.assertIs(get_device_module(fake_dev), fake_zixia)
            self.assertIs(get_device_module("cpu"), None)

            device_synchronize(fake_dev)
            device_empty_cache(fake_dev)
            device_reset_peak_memory_stats(fake_dev)
            free_mem = get_free_memory(fake_dev)

        self.assertEqual(free_mem, 123456789)
        self.assertEqual(
            [name for name, _ in fake_zixia._calls],
            ["synchronize", "empty_cache", "reset_peak_memory_stats", "mem_get_info"],
        )
        self.assertFalse(should_pin_memory(torch.device("cpu")))
        self.assertFalse(should_pin_memory(fake_dev))
        self.assertTrue(should_pin_memory(torch.device("cuda:0")))

    def test_resolved_device_priority_and_adjust_config(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = _create_tiny_llama_dir(tmp_dir)
            fake_zixia = _make_fake_zixia_module(available=True)

            # Auto selects zixia when cuda is unavailable and zixia is available
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=False),
                mock.patch.object(torch, "zixia", fake_zixia, create=True),
            ):
                cfg = EngineConfig(
                    model_path=model_path,
                    tp_info=DistributedInfo(0, 1),
                    dtype=torch.float16,
                    device="auto",
                )
                self.assertEqual(cfg.resolved_device, "zixia")
                _adjust_config(cfg)
                self.assertEqual(cfg.device, "zixia")
                self.assertEqual(cfg.attention_backend, "torch_native")
                self.assertFalse(cfg.use_pynccl)
                self.assertEqual(cfg.cuda_graph_max_bs, 0)
                self.assertEqual(cfg.cuda_graph_bs, [])

            # TP > 1 is explicitly rejected in Phase 1
            cfg_tp2 = EngineConfig(
                model_path=model_path,
                tp_info=DistributedInfo(0, 2),
                dtype=torch.float16,
                device="zixia",
            )
            with self.assertRaises(AssertionError):
                _adjust_config(cfg_tp2)

            # Invalid device raises ValueError
            cfg_bad = EngineConfig(
                model_path=model_path,
                tp_info=DistributedInfo(0, 1),
                dtype=torch.float16,
                device="tpu",
            )
            with self.assertRaises(ValueError):
                _ = cfg_bad.resolved_device

    def test_parse_args_zixia_and_transformers_452_dtype_auto(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = _create_tiny_llama_dir(tmp_dir)
            # Simulate transformers 4.52.4 config exposing torch_dtype instead of dtype
            fake_hf_cfg = types.SimpleNamespace(torch_dtype=torch.float16)
            with mock.patch("minisgl.utils.cached_load_hf_config", return_value=fake_hf_cfg):
                server_args, run_shell = parse_args(
                    [
                        "--model",
                        model_path,
                        "--device",
                        "zixia",
                        "--dtype",
                        "auto",
                        "--attention-backend",
                        "torch_native",
                    ]
                )
            self.assertFalse(run_shell)
            self.assertEqual(server_args.device, "zixia")
            self.assertEqual(server_args.dtype, torch.float16)
            self.assertEqual(server_args.attention_backend, "torch_native")


class TestRadixPureTorchFallback(unittest.TestCase):
    def test_pure_torch_matches_cpp_on_all_edge_cases(self):
        cases = [
            ([], []),
            ([], [1, 2, 3]),
            ([1, 2, 3], []),
            ([10, 20, 30], [10, 20, 30]),
            ([10, 20, 30], [10, 20, 30, 40, 50]),
            ([10, 20, 30, 40], [10, 20, 99, 40]),
            ([1, 2, 3], [9, 2, 3]),
            (list(range(2048)), list(range(2048))),
            (list(range(2048)), list(range(1537)) + [999999] + list(range(1538, 2048))),
        ]
        for dtype in (torch.int32, torch.int64):
            for a_list, b_list in cases:
                a = torch.tensor(a_list, dtype=dtype)
                b = torch.tensor(b_list, dtype=dtype)
                ref = _fast_compare_key_torch(a, b)
                with mock.patch.dict(os.environ, {"MINISGL_DISABLE_TVM_FFI": "1"}):
                    fallback_res = fast_compare_key(a, b)
                self.assertEqual(fallback_res, ref)

                # Also verify parity with tvm_ffi C++ extension if available locally
                with mock.patch.dict(os.environ, {"MINISGL_DISABLE_TVM_FFI": "0"}):
                    cpp_res = fast_compare_key(a, b)
                self.assertEqual(cpp_res, ref)

        # Fallback when _load_radix_module returns None (offline container without tvm_ffi)
        with (
            mock.patch.dict(os.environ, {"MINISGL_DISABLE_TVM_FFI": "0"}),
            mock.patch("minisgl.kernel.radix._load_radix_module", return_value=None),
        ):
            a = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
            b = torch.tensor([1, 2, 9, 4], dtype=torch.int32)
            self.assertEqual(fast_compare_key(a, b), 2)

        # Invalid dtype raises ValueError
        with self.assertRaises(ValueError):
            _fast_compare_key_torch(torch.tensor([1.0]), torch.tensor([1.0]))


class TestTorchNativeAttentionAndWeightStaging(unittest.TestCase):
    def setUp(self) -> None:
        _reset_minisgl_globals()

    def tearDown(self) -> None:
        _reset_minisgl_globals()

    def test_torch_native_backend_registration_and_fp16_gqa(self):
        self.assertIn("torch_native", SUPPORTED_ATTENTION_BACKENDS.supported_names())
        dist_info.set_tp_info(rank=0, size=1)
        model_cfg = ModelConfig(
            num_layers=1,
            num_qo_heads=8,
            num_kv_heads=2,
            head_dim=64,
            hidden_size=512,
            vocab_size=128,
            intermediate_size=1024,
            rms_norm_eps=1e-6,
            rotary_config=RotaryConfig(
                head_dim=64, rotary_dim=64, max_position=128, base=10000.0, scaling=None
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
        ctx = Context(page_size=16)
        core.set_global_ctx(ctx)
        ctx.kv_cache = create_kvcache_pool(
            model_config=model_cfg,
            num_pages=4,
            page_size=16,
            dtype=torch.float16,
            device=torch.device("cpu"),
        )
        backend = create_attention_backend("torch_native", model_cfg)
        self.assertIsInstance(backend, TorchNativeAttentionBackend)

        # Check float16 paged attention accuracy vs float32
        gen = torch.Generator().manual_seed(7)
        q_f32 = torch.randn((9, 8, 64), generator=gen, dtype=torch.float32)
        k_f32 = torch.randn((4, 16, 2, 64), generator=gen, dtype=torch.float32)
        v_f32 = torch.randn((4, 16, 2, 64), generator=gen, dtype=torch.float32)
        table = torch.tensor(
            [
                list(range(16, 21)) + [0] * 4,
                list(range(32, 41)),
            ],
            dtype=torch.int32,
        )
        cache_seqlens = torch.tensor([5, 9], dtype=torch.int32)
        cu_q = torch.tensor([0, 5, 9], dtype=torch.int32)

        out_f32 = paged_attention_varlen_torch(q_f32, k_f32, v_f32, table, cache_seqlens, cu_q)
        out_f16 = paged_attention_varlen_torch(
            q_f32.half(), k_f32.half(), v_f32.half(), table, cache_seqlens, cu_q
        )
        self.assertEqual(out_f16.dtype, torch.float16)
        self.assertLess((out_f16.float() - out_f32).abs().max().item(), 5e-3)

        # Verify CPUMetadata.get_last_indices returns indices on token_page_table.device
        meta = CPUMetadata(
            cu_seqlens_q=cu_q,
            cache_seqlens=cache_seqlens,
            token_page_table=table,
        )
        self.assertEqual(meta.get_last_indices(2).tolist(), [4, 8])
        self.assertEqual(meta.get_last_indices(2).device, table.device)

    def test_load_weight_stages_safetensors_on_cpu_for_zixia(self):
        dist_info.set_tp_info(rank=0, size=1)
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = _create_tiny_llama_dir(tmp_dir, include_safetensors=True)
            opened_devices: list[str] = []
            real_safe_open = safetensors.safe_open

            def spy_safe_open(path, framework="pt", device="cpu"):
                opened_devices.append(str(device))
                return real_safe_open(path, framework=framework, device=device)

            # Fake zixia device object; intercept .to(fake_zixia_dev) to keep CPU tensors while recording transfer
            fake_dev = types.SimpleNamespace(type="zixia")
            transferred: list[str] = []
            orig_to = torch.Tensor.to

            def spy_to(self_tensor, *args, **kwargs):
                if args and args[0] is fake_dev:
                    transferred.append(tuple(self_tensor.shape))
                    return self_tensor
                return orig_to(self_tensor, *args, **kwargs)

            with (
                mock.patch("safetensors.safe_open", side_effect=spy_safe_open),
                mock.patch.object(torch.Tensor, "to", spy_to),
            ):
                loaded = dict(load_weight(model_path, fake_dev))  # type: ignore[arg-type]

            self.assertEqual(opened_devices, ["cpu"])
            self.assertIn("model.layers.0.self_attn.qkv_proj.weight", loaded)
            self.assertEqual(
                tuple(loaded["model.layers.0.self_attn.qkv_proj.weight"].shape), (512, 256)
            )
            self.assertEqual(len(transferred), len(loaded))

    def test_e2e_torch_native_fp16_offline_no_tvm_ffi(self):
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            mock.patch.dict(os.environ, {"MINISGL_DISABLE_TVM_FFI": "1"}),
        ):
            model_path = _create_tiny_llama_dir(tmp_dir)
            llm = LLM(
                model_path=model_path,
                device="cpu",
                dtype=torch.float16,
                attention_backend="torch_native",
                use_dummy_weight=True,
                num_page_override=64,
                max_extend_tokens=6,
            )
            try:
                self.assertEqual(
                    llm.engine.attn_backend.__class__.__name__, "TorchNativeAttentionBackend"
                )
                outputs = llm.generate(
                    [
                        "hello world zixia pnm 3d dram inference",
                        "hello world zixia pnm radix cache",
                    ],
                    SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True),
                )
                self.assertEqual(len(outputs), 2)
                for out in outputs:
                    self.assertEqual(len(out["token_ids"]), 4)
            finally:
                llm.shutdown()


if __name__ == "__main__":
    unittest.main()
