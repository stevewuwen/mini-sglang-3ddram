"""CPU 端到端冒烟测试脚本。

说明：
  1. 默认构造一个极小的本地 Llama 模型配置 + 分词器，配合 `use_dummy_weight=True`
     测试完整的 CPU 端到端链路（Engine 初始化 -> 权重加载 -> KV Cache 分配 ->
     Scheduler / Radix Prefix Cache / Chunked Prefill -> Prefill & Decode）。
  2. 在手动补齐 `python/minisgl/layers/norm.py` 之前运行本测试，预期会顺利通过
     Engine/Scheduler/Embedding 等全部前置阶段，并精准停在 `RMSNormFused` 的
     `NotImplementedError("TODO(human): ...")` 处；补齐 `norm.py` 后将直接全绿。
  3. 设置环境变量 `MINISGL_CPU_E2E_MODEL_PATH=/path/to/local/model` 后，还会额外运行
     真实权重模型的 CPU 文本生成测试（支持 Llama / Qwen2 / Qwen3 Dense 模型）。
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

import minisgl.core as core
import minisgl.distributed.impl as dist_impl
import minisgl.distributed.info as dist_info
from minisgl.core import SamplingParams
from minisgl.llm import LLM


def _create_tiny_llama_dir(root: str) -> str:
    """Create a minimal offline Llama config + tokenizer directory for dummy-weight smoke tests."""
    model_dir = Path(root) / "tiny-llama"
    model_dir.mkdir(parents=True, exist_ok=True)

    vocab_words = [
        "<pad>",
        "<bos>",
        "<eos>",
        "<unk>",
        "hello",
        "world",
        "mini",
        "sglang",
        "cpu",
        "inference",
        "prefill",
        "decode",
        "chunked",
        "radix",
        "cache",
        "test",
    ]
    vocab = {w: i for i, w in enumerate(vocab_words)}
    for i in range(len(vocab), 256):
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
        "vocab_size": 256,
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "hidden_act": "silu",
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "float32",
    }
    (model_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return str(model_dir)


def _reset_minisgl_globals() -> None:
    core._GLOBAL_CTX = None
    dist_info._TP_INFO = None
    dist_impl.DistributedCommunicator.plugins = [dist_impl.TorchDistributedImpl()]


class TestCPUEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        _reset_minisgl_globals()

    def tearDown(self) -> None:
        _reset_minisgl_globals()

    def test_cpu_dummy_weight_e2e_prefill_decode_chunked_radix(self):
        cuda_initialized_before = torch.cuda.is_initialized()
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = _create_tiny_llama_dir(tmp_dir)
            llm = LLM(
                model_path=model_path,
                device="cpu",
                dtype=torch.float32,
                use_dummy_weight=True,
                num_page_override=64,
                max_extend_tokens=4,  # force chunked prefill on longer prompts
            )
            try:
                self.assertEqual(llm.device.type, "cpu")
                self.assertEqual(llm.engine.attn_backend.__class__.__name__, "CPUAttentionBackend")
                self.assertEqual(llm.engine.graph_runner.max_graph_bs, 0)
                if not cuda_initialized_before:
                    self.assertFalse(torch.cuda.is_initialized())

                prompts = [
                    "hello world mini sglang cpu inference",
                    "hello world mini sglang prefill decode",  # shares prefix for radix cache
                ]
                sampling_params = [
                    SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True),
                    SamplingParams(
                        temperature=0.8, top_k=16, top_p=0.9, max_tokens=4, ignore_eos=True
                    ),
                ]
                outputs = llm.generate(prompts, sampling_params)
                self.assertEqual(len(outputs), 2)
                for out in outputs:
                    self.assertEqual(len(out["token_ids"]), 4)
                    self.assertIsInstance(out["text"], str)
            finally:
                llm.shutdown()

    def test_cpu_real_model_from_env(self):
        model_path = os.getenv("MINISGL_CPU_E2E_MODEL_PATH")
        if not model_path:
            self.skipTest(
                "Set MINISGL_CPU_E2E_MODEL_PATH=/path/to/local/model to run real-weight CPU generation."
            )

        llm = LLM(
            model_path=model_path,
            device="cpu",
            dtype=torch.bfloat16,
            use_dummy_weight=False,
            num_page_override=256,
        )
        try:
            outputs = llm.generate(
                ["The capital of France is"],
                SamplingParams(temperature=0.0, max_tokens=16),
            )
            self.assertEqual(len(outputs), 1)
            self.assertGreater(len(outputs[0]["token_ids"]), 0)
            print(f"\n[CPU Real Model Output] {outputs[0]['text']!r}")
        finally:
            llm.shutdown()


if __name__ == "__main__":
    unittest.main()
