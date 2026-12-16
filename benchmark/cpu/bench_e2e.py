"""End-to-end CPU inference throughput & per-operator profiling benchmark for mini-sglang.

Supports:
  - Offline reproducible dummy-weight mode (default): realistic small Qwen3-like architecture
    (16 layers, hidden=1024, H_q=16, H_kv=4, head_dim=128, intermediate=2816, vocab=32000).
  - Real local weights mode via `--model-path /path/to/local/model`.
  - At least 2 standard workloads:
      1. `bs1_p256_d32`: single-request latency (TTFT, TPOT, Prefill/Decode tok/s, peak RSS).
      2. `bs4_p512_d32_prefix256`: batched throughput with 256-token shared prefix cache hit
         and long context (512 prompt + 32 decode), making Attention share prominent.
  - Separate `--profile-ops` pass with lightweight `time.perf_counter_ns()` exclusive-time
    hooks breaking down Prefill and Decode time into:
      Embedding / RMSNorm / Linear / RoPE / StoreKV / Attention / Activation / Sampler / Other.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import (  # noqa: E402
    collect_env_metadata,
    configure_cpu_ops,
    configure_threads,
    dtype_name,
    gc_collect_quiet,
    get_peak_rss_mb,
    parse_dtype,
    print_numa_hint,
    save_json,
    summarize_latencies_ms,
)

PROFILE_BUCKETS: Tuple[str, ...] = (
    "Embedding",
    "RMSNorm",
    "Linear",
    "RoPE",
    "StoreKV",
    "Attention",
    "Activation",
    "Sampler",
    "Other",
)

DEFAULT_DUMMY_ARCH: Dict[str, Any] = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "vocab_size": 32000,
    "hidden_size": 1024,
    "intermediate_size": 2816,
    "num_hidden_layers": 16,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "hidden_act": "silu",
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "tie_word_embeddings": True,
}


def _reset_minisgl_globals() -> None:
    import minisgl.core as core
    import minisgl.distributed.impl as dist_impl
    import minisgl.distributed.info as dist_info

    core._GLOBAL_CTX = None
    dist_info._TP_INFO = None
    dist_impl.DistributedCommunicator.plugins = [dist_impl.TorchDistributedImpl()]


def create_dummy_model_dir(root: str, arch: Dict[str, Any], dtype: torch.dtype) -> str:
    """Create a self-contained offline HF model config + tokenizer directory."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    model_dir = Path(root) / "cpu-bench-model"
    model_dir.mkdir(parents=True, exist_ok=True)

    vocab_size = int(arch["vocab_size"])
    vocab: Dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
    for i in range(4, vocab_size):
        vocab[f"t{i}"] = i

    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
        pad_token="<pad>",
    )
    fast_tok.save_pretrained(str(model_dir))

    cfg = dict(arch)
    cfg["torch_dtype"] = dtype_name(dtype)
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return str(model_dir)


def _make_unique_token_ids(
    length: int,
    *,
    vocab_size: int,
    seed: int,
    avoid: set[int],
) -> List[int]:
    """Generate deterministic non-special token IDs so each run controls prefix cache hits."""
    gen = torch.Generator().manual_seed(seed)
    low = min(16, max(vocab_size - 1, 1))
    high = max(vocab_size - 1, low + 1)
    raw = torch.randint(low, high, (length + 16,), generator=gen, dtype=torch.int64).tolist()
    tokens = [int(t) for t in raw if int(t) not in avoid]
    while len(tokens) < length:
        tokens.append(low + (len(tokens) % max(high - low, 1)))
    return tokens[:length]


class StepTimingHook:
    """Minimal-overhead hook around Engine.forward_batch to split Prefill vs Decode latency."""

    def __init__(self, llm: Any) -> None:
        self.llm = llm
        self.records: List[Dict[str, Any]] = []
        self._orig_forward_batch = None

    def __enter__(self) -> "StepTimingHook":
        orig = self.llm.engine.forward_batch
        self._orig_forward_batch = orig

        @functools.wraps(orig)
        def wrapped(batch, args):
            is_prefill = bool(batch.is_prefill)
            bs = int(batch.size)
            extend_tokens = int(sum(r.extend_len for r in batch.reqs))
            cached_tokens = int(sum(r.cached_len for r in batch.reqs))
            t0 = time.perf_counter_ns()
            out = orig(batch, args)
            dt_ns = time.perf_counter_ns() - t0
            self.records.append(
                {
                    "is_prefill": is_prefill,
                    "bs": bs,
                    "extend_tokens": extend_tokens,
                    "cached_tokens": cached_tokens,
                    "dt_ms": dt_ns * 1e-6,
                }
            )
            return out

        self.llm.engine.forward_batch = wrapped
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._orig_forward_batch is not None:
            self.llm.engine.forward_batch = self._orig_forward_batch
            self._orig_forward_batch = None


class CPUOpProfiler:
    """Exclusive-time per-operator profiler using lightweight `time.perf_counter_ns()` hooks.

    Tracks exclusive nanoseconds across nested calls using an explicit call stack so that
    nested operations (e.g. `StoreKV` inside `AttentionBackend.forward`, or sub-ops inside
    `Engine.forward_batch`) are NEVER double-counted.
    """

    def __init__(self, llm: Any) -> None:
        self.llm = llm
        self._patches: List[Tuple[Any, str, Any]] = []
        self._patched_keys: set[Tuple[int, str]] = set()
        self._stack: List[List[Any]] = []  # [bucket, start_ns, child_ns]
        self._active_step_buckets: Dict[str, int] | None = None
        self.prefill_steps: List[Dict[str, float]] = []
        self.decode_steps: List[Dict[str, float]] = []

    def _enter_bucket(self, bucket: str) -> None:
        if self._active_step_buckets is None:
            return
        self._stack.append([bucket, time.perf_counter_ns(), 0])

    def _exit_bucket(self) -> None:
        if self._active_step_buckets is None or not self._stack:
            return
        bucket, start_ns, child_ns = self._stack.pop()
        total_ns = time.perf_counter_ns() - start_ns
        excl_ns = max(0, total_ns - child_ns)
        self._active_step_buckets[bucket] += excl_ns
        if self._stack:
            self._stack[-1][2] += total_ns

    def _patch_method(self, obj: Any, attr: str, bucket: str) -> None:
        key = (id(obj), attr)
        if key in self._patched_keys:
            return
        orig = getattr(obj, attr)
        self._patches.append((obj, attr, orig))
        self._patched_keys.add(key)
        profiler = self

        @functools.wraps(orig)
        def wrapped(*args, **kwargs):
            profiler._enter_bucket(bucket)
            try:
                return orig(*args, **kwargs)
            finally:
                profiler._exit_bucket()

        setattr(obj, attr, wrapped)

    def _walk_and_patch_model(self, model: Any) -> None:
        from minisgl.layers.attention import AttentionLayer
        from minisgl.layers.embedding import ParallelLMHead, VocabParallelEmbedding
        from minisgl.layers.linear import _LinearTPImpl
        from minisgl.layers.norm import RMSNorm, RMSNormFused
        from minisgl.models.utils import GatedMLP

        visited: set[int] = set()

        def visit(obj: Any) -> None:
            oid = id(obj)
            if oid in visited:
                return
            visited.add(oid)

            if isinstance(obj, ParallelLMHead):
                self._patch_method(obj, "forward", "Linear")
                return
            if isinstance(obj, VocabParallelEmbedding):
                self._patch_method(obj, "forward", "Embedding")
                return
            if isinstance(obj, RMSNorm):
                self._patch_method(obj, "forward", "RMSNorm")
                self._patch_method(obj, "forward_inplace", "RMSNorm")
                return
            if isinstance(obj, RMSNormFused):
                self._patch_method(obj, "forward", "RMSNorm")
                return
            if isinstance(obj, _LinearTPImpl):
                self._patch_method(obj, "forward", "Linear")
                return
            if isinstance(obj, AttentionLayer):
                if getattr(obj, "q_norm", None) is not None:
                    visit(obj.q_norm)
                if getattr(obj, "k_norm", None) is not None:
                    visit(obj.k_norm)
                if getattr(obj, "rotary", None) is not None:
                    self._patch_method(obj.rotary, "forward", "RoPE")
                return
            if isinstance(obj, GatedMLP):
                self._patch_method(obj, "act_fn", "Activation")

            if hasattr(obj, "op_list") and isinstance(obj.op_list, list):
                for item in obj.op_list:
                    visit(item)
            if hasattr(obj, "__dict__"):
                for name, val in vars(obj).items():
                    if name.startswith("_") or val is None:
                        continue
                    if isinstance(val, (int, float, str, bool, torch.Tensor)):
                        continue
                    if isinstance(val, (list, tuple)):
                        for item in val:
                            if hasattr(item, "__dict__"):
                                visit(item)
                    elif hasattr(val, "__dict__"):
                        visit(val)

        visit(model)

    def __enter__(self) -> "CPUOpProfiler":
        engine = self.llm.engine
        self._walk_and_patch_model(engine.model)
        self._patch_method(engine.kv_cache, "store_kv", "StoreKV")
        self._patch_method(engine.attn_backend, "forward", "Attention")
        self._patch_method(engine.sampler, "sample", "Sampler")

        orig_fb = engine.forward_batch
        self._patches.append((engine, "forward_batch", orig_fb))
        profiler = self

        @functools.wraps(orig_fb)
        def wrapped_forward_batch(batch, args):
            is_prefill = bool(batch.is_prefill)
            step_buckets = {b: 0 for b in PROFILE_BUCKETS}
            profiler._active_step_buckets = step_buckets
            profiler._stack = []
            profiler._enter_bucket("Other")
            try:
                return orig_fb(batch, args)
            finally:
                profiler._exit_bucket()
                profiler._active_step_buckets = None
                step_ms = {b: step_buckets[b] * 1e-6 for b in PROFILE_BUCKETS}
                step_ms["total_ms"] = sum(step_ms[b] for b in PROFILE_BUCKETS)
                if is_prefill:
                    profiler.prefill_steps.append(step_ms)
                else:
                    profiler.decode_steps.append(step_ms)

        engine.forward_batch = wrapped_forward_batch
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for obj, attr, orig in reversed(self._patches):
            setattr(obj, attr, orig)
        self._patches.clear()
        self._patched_keys.clear()
        self._stack.clear()
        self._active_step_buckets = None

    @staticmethod
    def _aggregate(steps: List[Dict[str, float]]) -> Dict[str, Any]:
        if not steps:
            return {
                "num_steps": 0,
                "total_ms": 0.0,
                "avg_step_ms": 0.0,
                "buckets": {
                    b: {"total_ms": 0.0, "avg_ms": 0.0, "pct": 0.0} for b in PROFILE_BUCKETS
                },
            }
        n = len(steps)
        total_ms = sum(s["total_ms"] for s in steps)
        buckets_summary: Dict[str, Dict[str, float]] = {}
        for b in PROFILE_BUCKETS:
            b_total = sum(s[b] for s in steps)
            buckets_summary[b] = {
                "total_ms": b_total,
                "avg_ms": b_total / n,
                "pct": (100.0 * b_total / total_ms) if total_ms > 0.0 else 0.0,
            }
        return {
            "num_steps": n,
            "total_ms": total_ms,
            "avg_step_ms": total_ms / n,
            "buckets": buckets_summary,
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "prefill": self._aggregate(self.prefill_steps),
            "decode": self._aggregate(self.decode_steps),
            "overall": self._aggregate(self.prefill_steps + self.decode_steps),
        }


def _run_one_e2e_trial(
    llm: Any,
    prompts: List[List[int]],
    decode_len: int,
) -> Dict[str, Any]:
    from minisgl.core import SamplingParams

    sp = [SamplingParams(temperature=0.0, max_tokens=decode_len, ignore_eos=True) for _ in prompts]
    with StepTimingHook(llm) as hook:
        t0 = time.perf_counter_ns()
        outputs = llm.generate(prompts, sp)
        wall_ms = (time.perf_counter_ns() - t0) * 1e-6

    prefill_recs = [r for r in hook.records if r["is_prefill"]]
    decode_recs = [r for r in hook.records if not r["is_prefill"]]

    prefill_ttft_ms = sum(r["dt_ms"] for r in prefill_recs)
    prefill_computed_tokens = sum(r["extend_tokens"] for r in prefill_recs)
    prefill_cached_tokens = sum(r["cached_tokens"] for r in prefill_recs)
    total_prompt_tokens = sum(len(p) for p in prompts)
    total_output_tokens = sum(len(o["token_ids"]) for o in outputs)

    decode_step_times_ms = [r["dt_ms"] for r in decode_recs]
    decode_total_ms = sum(decode_step_times_ms)
    decode_tokens = sum(r["bs"] for r in decode_recs)  # decode tokens generated in decode phase
    decode_stats = summarize_latencies_ms(decode_step_times_ms)

    prefill_tok_per_s = (
        prefill_computed_tokens / (prefill_ttft_ms * 1e-3) if prefill_ttft_ms > 0 else 0.0
    )
    decode_tok_per_s = decode_tokens / (decode_total_ms * 1e-3) if decode_total_ms > 0 else 0.0
    total_tok_per_s = (
        (prefill_computed_tokens + total_output_tokens) / (wall_ms * 1e-3) if wall_ms > 0 else 0.0
    )
    output_tok_per_s = total_output_tokens / (wall_ms * 1e-3) if wall_ms > 0 else 0.0

    return {
        "wall_ms": wall_ms,
        "prefill_ttft_ms": prefill_ttft_ms,
        "prefill_tok_per_s": prefill_tok_per_s,
        "prefill_steps": len(prefill_recs),
        "prefill_prompt_tokens": total_prompt_tokens,
        "prefill_computed_tokens": prefill_computed_tokens,
        "prefill_cached_tokens": prefill_cached_tokens,
        "decode_steps": len(decode_recs),
        "decode_total_ms": decode_total_ms,
        "decode_tpot_ms": float(decode_stats["mean_ms"]),
        "decode_tpot_median_ms": float(decode_stats["median_ms"]),
        "decode_tpot_p95_ms": float(decode_stats["p95_ms"]),
        "decode_tok_per_s": decode_tok_per_s,
        "total_output_tokens": total_output_tokens,
        "total_tok_per_s": total_tok_per_s,
        "output_tok_per_s": output_tok_per_s,
        "peak_rss_mb": get_peak_rss_mb(),
    }


def _aggregate_trials(trials: List[Dict[str, Any]]) -> Dict[str, Any]:
    if len(trials) == 1:
        return dict(trials[0])

    numeric_keys = [
        "wall_ms",
        "prefill_ttft_ms",
        "prefill_tok_per_s",
        "decode_total_ms",
        "decode_tpot_ms",
        "decode_tpot_median_ms",
        "decode_tpot_p95_ms",
        "decode_tok_per_s",
        "total_tok_per_s",
        "output_tok_per_s",
    ]
    agg = dict(trials[0])
    for k in numeric_keys:
        vals = sorted(float(t[k]) for t in trials)
        agg[k] = vals[len(vals) // 2]
    agg["peak_rss_mb"] = max(float(t["peak_rss_mb"]) for t in trials)
    agg["repeats"] = len(trials)
    return agg


def _prime_shared_prefix(llm: Any, shared_prefix: List[int], sentinel_id: int) -> None:
    from minisgl.core import SamplingParams

    llm.generate(
        [shared_prefix + [sentinel_id]],
        SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True),
    )


def run_e2e_benchmarks(
    *,
    dtype: torch.dtype,
    model_path: str | None = None,
    use_dummy_weight: bool = True,
    page_size: int = 16,
    num_layers: int = 16,
    repeats: int = 2,
    profile_ops: bool = True,
    bs1_prompt_len: int = 256,
    bs1_decode_len: int = 32,
    bs4_prompt_len: int = 512,
    bs4_prefix_len: int = 256,
    bs4_decode_len: int = 32,
    verbose: bool = True,
) -> Dict[str, Any]:
    from minisgl.core import SamplingParams
    from minisgl.llm import LLM

    _reset_minisgl_globals()

    tmp_ctx = tempfile.TemporaryDirectory() if model_path is None else None
    try:
        if model_path is None:
            assert tmp_ctx is not None
            arch = dict(DEFAULT_DUMMY_ARCH)
            arch["num_hidden_layers"] = num_layers
            resolved_model_path = create_dummy_model_dir(tmp_ctx.name, arch, dtype)
            resolved_dummy = True
            model_desc = (
                f"dummy-{arch['model_type']}-L{arch['num_hidden_layers']}"
                f"-H{arch['hidden_size']}-Q{arch['num_attention_heads']}"
                f"-KV{arch['num_key_value_heads']}-D{arch['head_dim']}"
            )
        else:
            resolved_model_path = model_path
            resolved_dummy = use_dummy_weight
            model_desc = Path(model_path).name

        # Ensure sufficient KV cache pages for bs=4 long-context + prefix cache headroom
        min_tokens = max(4096, 4 * (bs4_prompt_len + bs4_decode_len) * 2)
        num_pages = (min_tokens + page_size - 1) // page_size

        if verbose:
            print(
                f"[bench_e2e] Initializing CPU LLM ({model_desc}, dtype={dtype_name(dtype)}, "
                f"page_size={page_size}, num_pages={num_pages})..."
            )

        llm = LLM(
            model_path=resolved_model_path,
            device="cpu",
            dtype=dtype,
            use_dummy_weight=resolved_dummy,
            page_size=page_size,
            num_page_override=num_pages,
            max_extend_tokens=max(4096, 4 * bs4_prompt_len),
        )
        try:
            vocab_size = int(llm.engine.model.lm_head.num_embeddings)
            avoid = {
                x
                for x in (
                    llm.eos_token_id,
                    getattr(llm.tokenizer, "bos_token_id", None),
                    getattr(llm.tokenizer, "pad_token_id", None),
                )
                if x is not None
            }
            sentinel_id = next(i for i in range(16, vocab_size) if i not in avoid)

            # Warmup pass (distinct tokens so measured runs start clean)
            if verbose:
                print("[bench_e2e] Running warmup pass...")
            warm_prompt = _make_unique_token_ids(
                128, vocab_size=vocab_size, seed=99999, avoid=avoid
            )
            llm.generate(
                [warm_prompt], SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)
            )

            workloads: Dict[str, Any] = {}

            # ---------------- Workload 1: bs=1 latency ----------------
            if verbose:
                print(
                    f"[bench_e2e] Running bs1_p{bs1_prompt_len}_d{bs1_decode_len} "
                    f"(repeats={repeats})..."
                )
            bs1_trials: List[Dict[str, Any]] = []
            for rep in range(repeats):
                p = _make_unique_token_ids(
                    bs1_prompt_len, vocab_size=vocab_size, seed=10000 + rep * 17, avoid=avoid
                )
                bs1_trials.append(_run_one_e2e_trial(llm, [p], bs1_decode_len))
            bs1_summary = _aggregate_trials(bs1_trials)
            bs1_summary["config"] = {
                "batch_size": 1,
                "prompt_len": bs1_prompt_len,
                "prefix_len": 0,
                "decode_len": bs1_decode_len,
            }

            if profile_ops:
                if verbose:
                    print(
                        f"[bench_e2e] Profiling ops for bs1_p{bs1_prompt_len}_d{bs1_decode_len}..."
                    )
                p_prof = _make_unique_token_ids(
                    bs1_prompt_len, vocab_size=vocab_size, seed=19999, avoid=avoid
                )
                with CPUOpProfiler(llm) as prof:
                    llm.generate(
                        [p_prof],
                        SamplingParams(temperature=0.0, max_tokens=bs1_decode_len, ignore_eos=True),
                    )
                bs1_summary["profile_ops"] = prof.summary()

            workloads["bs1_latency"] = bs1_summary

            # ---------------- Workload 2: bs=4 shared prefix + long context ----------------
            # Align prefix_len to page_size so RadixCache matches cleanly
            aligned_prefix = (bs4_prefix_len // page_size) * page_size
            suffix_len = bs4_prompt_len - aligned_prefix
            assert suffix_len > 0, "bs4_prompt_len must exceed aligned bs4_prefix_len"

            if verbose:
                print(
                    f"[bench_e2e] Running bs4_p{bs4_prompt_len}_d{bs4_decode_len}_prefix{aligned_prefix} "
                    f"(repeats={repeats})..."
                )
            bs4_trials: List[Dict[str, Any]] = []
            for rep in range(repeats):
                shared_prefix = _make_unique_token_ids(
                    aligned_prefix, vocab_size=vocab_size, seed=20000 + rep * 101, avoid=avoid
                )
                if aligned_prefix > 0:
                    _prime_shared_prefix(llm, shared_prefix, sentinel_id)
                prompts = [
                    shared_prefix
                    + _make_unique_token_ids(
                        suffix_len,
                        vocab_size=vocab_size,
                        seed=21000 + rep * 101 + i * 13,
                        avoid=avoid,
                    )
                    for i in range(4)
                ]
                bs4_trials.append(_run_one_e2e_trial(llm, prompts, bs4_decode_len))

            bs4_summary = _aggregate_trials(bs4_trials)
            bs4_summary["config"] = {
                "batch_size": 4,
                "prompt_len": bs4_prompt_len,
                "prefix_len": aligned_prefix,
                "decode_len": bs4_decode_len,
            }

            if profile_ops:
                if verbose:
                    print(
                        f"[bench_e2e] Profiling ops for bs4_p{bs4_prompt_len}_d{bs4_decode_len}"
                        f"_prefix{aligned_prefix}..."
                    )
                shared_prof = _make_unique_token_ids(
                    aligned_prefix, vocab_size=vocab_size, seed=29900, avoid=avoid
                )
                if aligned_prefix > 0:
                    _prime_shared_prefix(llm, shared_prof, sentinel_id)
                prompts_prof = [
                    shared_prof
                    + _make_unique_token_ids(
                        suffix_len, vocab_size=vocab_size, seed=29910 + i * 13, avoid=avoid
                    )
                    for i in range(4)
                ]
                sp_prof = [
                    SamplingParams(temperature=0.0, max_tokens=bs4_decode_len, ignore_eos=True)
                    for _ in range(4)
                ]
                with CPUOpProfiler(llm) as prof:
                    llm.generate(prompts_prof, sp_prof)
                bs4_summary["profile_ops"] = prof.summary()

            workloads["bs4_shared_prefix"] = bs4_summary

            model_info = {
                "name": model_desc,
                "dtype": dtype_name(dtype),
                "page_size": page_size,
                "use_dummy_weight": resolved_dummy,
                "model_path": model_path,
            }
            if verbose:
                print_e2e_summary(workloads)
            return {"model": model_info, "workloads": workloads}
        finally:
            llm.shutdown()
            _reset_minisgl_globals()
            gc_collect_quiet()
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def print_e2e_summary(workloads: Dict[str, Any]) -> None:
    print("\n=== End-to-End CPU Inference Summary ===")
    header = (
        f"{'Workload':<20} {'TTFT(ms)':>10} {'Prefill(tok/s)':>15} "
        f"{'TPOT(ms)':>10} {'Decode(tok/s)':>14} {'Total(tok/s)':>13} {'RSS(MiB)':>10}"
    )
    print(header)
    print("-" * len(header))
    for name, w in workloads.items():
        print(
            f"{name:<20} {w['prefill_ttft_ms']:>10.2f} {w['prefill_tok_per_s']:>15.2f} "
            f"{w['decode_tpot_ms']:>10.2f} {w['decode_tok_per_s']:>14.2f} "
            f"{w['total_tok_per_s']:>13.2f} {w['peak_rss_mb']:>10.1f}"
        )

    for name, w in workloads.items():
        prof = w.get("profile_ops")
        if not prof:
            continue
        print(f"\n--- Operator Breakdown ({name}) ---")
        print(
            f"{'Stage':<14} {'Prefill(ms/step)':>17} {'Prefill(%)':>11} "
            f"{'Decode(ms/step)':>16} {'Decode(%)':>10}"
        )
        p_buckets = prof["prefill"]["buckets"]
        d_buckets = prof["decode"]["buckets"]
        for b in PROFILE_BUCKETS:
            print(
                f"{b:<14} {p_buckets[b]['avg_ms']:>17.3f} {p_buckets[b]['pct']:>10.2f}% "
                f"{d_buckets[b]['avg_ms']:>16.3f} {d_buckets[b]['pct']:>9.2f}%"
            )
        print(
            f"{'TOTAL':<14} {prof['prefill']['avg_step_ms']:>17.3f} {'100.00%':>11} "
            f"{prof['decode']['avg_step_ms']:>16.3f} {'100.00%':>10}"
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="mini-sglang CPU end-to-end throughput & op profiler"
    )
    parser.add_argument("--ops", type=str, default=None, help="Override MINISGL_CPU_CPP_OPS")
    parser.add_argument(
        "--dtype", type=str, default="float32", help="Model dtype (float32 / bfloat16)"
    )
    parser.add_argument("--threads", type=int, default=32, help="PyTorch intra-op CPU threads")
    parser.add_argument(
        "--model-path", type=str, default=None, help="Local HF model path (real weights)"
    )
    parser.add_argument(
        "--dummy-weight", action="store_true", help="Force dummy weights even with --model-path"
    )
    parser.add_argument(
        "--num-layers", type=int, default=16, help="Layer count for offline dummy model"
    )
    parser.add_argument("--page-size", type=int, default=16, help="KV cache page size")
    parser.add_argument(
        "--repeats", type=int, default=2, help="Number of measured repeats per workload"
    )
    parser.add_argument(
        "--profile-ops", action="store_true", help="Run separate per-op profiling pass"
    )
    parser.add_argument("--bs1-prompt-len", type=int, default=256)
    parser.add_argument("--bs1-decode-len", type=int, default=32)
    parser.add_argument("--bs4-prompt-len", type=int, default=512)
    parser.add_argument("--bs4-prefix-len", type=int, default=256)
    parser.add_argument("--bs4-decode-len", type=int, default=32)
    parser.add_argument("--output", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    ops_status = configure_cpu_ops(args.ops)
    actual_threads = configure_threads(args.threads)
    env_meta = collect_env_metadata(threads=actual_threads)
    print_numa_hint(actual_threads, env_meta["cpu"])
    print(f"[bench_e2e] threads={actual_threads}, cpu_ops={ops_status}")

    e2e = run_e2e_benchmarks(
        dtype=parse_dtype(args.dtype),
        model_path=args.model_path,
        use_dummy_weight=True if args.model_path is None else args.dummy_weight,
        page_size=args.page_size,
        num_layers=args.num_layers,
        repeats=args.repeats,
        profile_ops=args.profile_ops,
        bs1_prompt_len=args.bs1_prompt_len,
        bs1_decode_len=args.bs1_decode_len,
        bs4_prompt_len=args.bs4_prompt_len,
        bs4_prefix_len=args.bs4_prefix_len,
        bs4_decode_len=args.bs4_decode_len,
        verbose=True,
    )
    if args.output:
        out_path = save_json(args.output, {"metadata": env_meta, "e2e": e2e})
        print(f"[bench_e2e] Saved results to {out_path}")


if __name__ == "__main__":
    main()
