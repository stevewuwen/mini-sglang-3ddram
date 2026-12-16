"""Isolated NUMA-pinned worker for empirical Roofline & thread-scaling measurements.

Invoked as a fresh process under `taskset -c ...` so Linux first-touch page allocation
strictly binds memory to the pinned NUMA node(s) with zero pollution from prior runs.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "benchmark" / "cpu"))

from common import get_peak_rss_mb, percentile  # noqa: E402


def summarize(vals: List[float]) -> Dict[str, float]:
    ordered = sorted(vals)
    n = len(ordered)
    mean = statistics.fmean(ordered)
    std = statistics.stdev(ordered) if n > 1 else 0.0
    ci95 = 1.96 * std / (n**0.5) if n > 1 else 0.0
    cv_pct = (100.0 * std / mean) if mean > 0 else 0.0
    return {
        "n": n,
        "mean": mean,
        "median": percentile(ordered, 50.0),
        "std": std,
        "cv_pct": cv_pct,
        "ci95": ci95,
        "min": ordered[0],
        "p95": percentile(ordered, 95.0),
        "p99": percentile(ordered, 99.0),
        "max": ordered[-1],
    }


def bench_stream_bw(size_mb: int, warmup: int, iters: int) -> Dict[str, Any]:
    """STREAM Triad-like bandwidth (a = b + 3.0 * c) on float32 arrays >> L3 cache.

    Total memory traffic per iteration: 2 reads (b, c) + 1 write-allocate (a read+write = 2x on x86)
    We report both standard STREAM accounting (3 arrays = 3 * size_mb, matches McCalpin STREAM
    standard) and write-allocate adjusted (4 * size_mb) for full transparency.
    """
    n_elems = (size_mb * 1024 * 1024) // 4
    # First-touch allocation happens inside this taskset-pinned process
    b = torch.ones(n_elems, dtype=torch.float32)
    c = torch.full((n_elems,), 2.0, dtype=torch.float32)
    a = torch.empty(n_elems, dtype=torch.float32)

    with torch.inference_mode():
        for _ in range(warmup):
            torch.add(b, c, alpha=3.0, out=a)
        times_ms: List[float] = []
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            torch.add(b, c, alpha=3.0, out=a)
            times_ms.append((time.perf_counter_ns() - t0) * 1e-6)

    stats = summarize(times_ms)
    stream_bytes = 3 * n_elems * 4  # Standard STREAM Triad: 2 reads + 1 write
    bw_stream_gbps = [stream_bytes / (t * 1e-3) / 1e9 for t in times_ms]
    bw_stats = summarize(bw_stream_gbps)
    return {
        "array_mb": size_mb,
        "total_footprint_mb": 3 * size_mb,
        "latency_ms": stats,
        "bandwidth_gbps": bw_stats,
        "write_alloc_adj_median_gbps": bw_stats["median"] * (4.0 / 3.0),
    }


def bench_gemm_peak(dim: int, dtypes: List[str], warmup: int, iters: int) -> Dict[str, Any]:
    """Peak square GEMM compute ceiling via F.linear (exact kernel path used by LLM layers)."""
    import torch.nn.functional as F

    dt_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    results: Dict[str, Any] = {}
    flops = 2.0 * dim * dim * dim
    with torch.inference_mode():
        for name in dtypes:
            dt = dt_map[name]
            a = torch.randn((dim, dim), dtype=dt)
            b = torch.randn((dim, dim), dtype=dt)
            for _ in range(warmup):
                _ = F.linear(a, b)
            times_ms: List[float] = []
            for _ in range(iters):
                t0 = time.perf_counter_ns()
                _ = F.linear(a, b)
                times_ms.append((time.perf_counter_ns() - t0) * 1e-6)
            gflops_list = [flops / (t * 1e-3) / 1e9 for t in times_ms]
            results[name] = {
                "dim": dim,
                "latency_ms": summarize(times_ms),
                "gflops": summarize(gflops_list),
            }
    return results


def bench_llm_scaling(
    model_path: str,
    dtype_str: str,
    prompt_len: int,
    decode_len: int,
    repeats: int,
) -> Dict[str, Any]:
    """Measure real-weight Qwen3-0.6B Prefill & Decode inside a clean NUMA-pinned process."""
    from bench_e2e import StepTimingHook, _make_unique_token_ids, _reset_minisgl_globals
    from minisgl.core import SamplingParams
    from minisgl.llm import LLM

    dt_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    dtype = dt_map[dtype_str]
    _reset_minisgl_globals()

    llm = LLM(
        model_path=model_path,
        device="cpu",
        dtype=dtype,
        attention_backend="torch_native",
        use_dummy_weight=False,
        page_size=16,
        num_page_override=128,
        max_extend_tokens=2048,
    )
    try:
        vocab_size = int(llm.engine.model.lm_head.num_embeddings)
        avoid = {x for x in (llm.eos_token_id,) if x is not None}
        # Warmup
        warm = _make_unique_token_ids(64, vocab_size=vocab_size, seed=7777, avoid=avoid)
        llm.generate([warm], SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True))

        ttft_list: List[float] = []
        tpot_list: List[float] = []
        prefill_tps: List[float] = []
        decode_tps: List[float] = []
        all_decode_steps: List[float] = []

        for rep in range(repeats):
            prompt = _make_unique_token_ids(
                prompt_len, vocab_size=vocab_size, seed=5000 + rep * 31, avoid=avoid
            )
            sp = [SamplingParams(temperature=0.0, max_tokens=decode_len, ignore_eos=True)]
            with StepTimingHook(llm) as hook:
                llm.generate([prompt], sp)
            p_recs = [r for r in hook.records if r["is_prefill"]]
            d_recs = [r for r in hook.records if not r["is_prefill"]]
            ttft = sum(r["dt_ms"] for r in p_recs)
            d_steps = [r["dt_ms"] for r in d_recs]
            d_total = sum(d_steps)
            ttft_list.append(ttft)
            tpot_list.append(statistics.fmean(d_steps) if d_steps else 0.0)
            prefill_tps.append(prompt_len / (ttft * 1e-3))
            decode_tps.append(len(d_steps) / (d_total * 1e-3) if d_total > 0 else 0.0)
            all_decode_steps.extend(d_steps)

        return {
            "threads": int(torch.get_num_threads()),
            "dtype": dtype_str,
            "prompt_len": prompt_len,
            "decode_len": decode_len,
            "ttft_ms": summarize(ttft_list),
            "tpot_ms": summarize(tpot_list),
            "decode_step_ms": summarize(all_decode_steps),
            "prefill_tok_per_s": summarize(prefill_tps),
            "decode_tok_per_s": summarize(decode_tps),
            "peak_rss_mb": get_peak_rss_mb(),
        }
    finally:
        llm.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["roofline", "llm"], required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--size-mb", type=int, default=256)
    parser.add_argument("--gemm-dim", type=int, default=2048)
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--prompt-len", type=int, default=256)
    parser.add_argument("--decode-len", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    affinity = sorted(os.sched_getaffinity(0))

    if args.mode == "roofline":
        out = {
            "threads": int(torch.get_num_threads()),
            "affinity_count": len(affinity),
            "affinity_range": f"{affinity[0]}-{affinity[-1]}" if affinity else "",
            "stream": bench_stream_bw(args.size_mb, warmup=4, iters=15),
            "gemm": bench_gemm_peak(
                args.gemm_dim, ["float32", "bfloat16", "float16"], warmup=3, iters=10
            ),
        }
    else:
        out = bench_llm_scaling(
            model_path=args.model_path,
            dtype_str=args.dtype,
            prompt_len=args.prompt_len,
            decode_len=args.decode_len,
            repeats=args.repeats,
        )
        out["affinity_count"] = len(affinity)
        out["affinity_range"] = f"{affinity[0]}-{affinity[-1]}" if affinity else ""

    print(json.dumps(out))


if __name__ == "__main__":
    main()
