"""Unified entrypoint to run CPU micro-benchmarks + E2E throughput + op profiling,
persist results to benchmark/cpu/results/<tag>.json & history.jsonl, and update RESULTS.md.

Example:
    python benchmark/cpu/run_all.py --tag 00_baseline_torch --threads 32 --dtype float32
    MINISGL_CPU_CPP_OPS=paged_attention python benchmark/cpu/run_all.py --tag 01_cpp_paged_attn --threads 32 --dtype float32
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from bench_e2e import run_e2e_benchmarks  # noqa: E402
from bench_ops import run_ops_benchmarks  # noqa: E402
from common import (  # noqa: E402
    HISTORY_PATH,
    RESULTS_DIR,
    RESULTS_MD_PATH,
    append_jsonl,
    collect_env_metadata,
    configure_cpu_ops,
    configure_threads,
    parse_dtype,
    parse_dtypes,
    print_numa_hint,
    save_json,
)
from compare import generate_results_markdown  # noqa: E402


def _build_history_summary(payload: Dict[str, Any]) -> Dict[str, Any]:
    meta = payload["metadata"]
    summary: Dict[str, Any] = {
        "tag": payload["tag"],
        "timestamp_utc": meta["timestamp_utc"],
        "git_commit": meta["git"]["commit"],
        "threads": meta["torch_num_threads"],
        "enabled_cpp_ops": meta["cpu_ops"]["enabled_cpp_ops"],
        "e2e": {},
        "paged_attention_highlights_ms": {},
    }
    for wname, w in payload.get("e2e", {}).get("workloads", {}).items():
        summary["e2e"][wname] = {
            "prefill_ttft_ms": round(float(w["prefill_ttft_ms"]), 3),
            "prefill_tok_per_s": round(float(w["prefill_tok_per_s"]), 2),
            "decode_tpot_ms": round(float(w["decode_tpot_ms"]), 3),
            "decode_tok_per_s": round(float(w["decode_tok_per_s"]), 2),
            "total_tok_per_s": round(float(w["total_tok_per_s"]), 2),
            "peak_rss_mb": round(float(w["peak_rss_mb"]), 1),
        }
    for rec in payload.get("ops", []):
        if rec["op"] == "paged_attention" and rec.get("page_size") == 16:
            key = f"{rec['dtype']}:{rec['case']}"
            summary["paged_attention_highlights_ms"][key] = round(float(rec["median_ms"]), 4)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run full mini-sglang CPU benchmark suite")
    parser.add_argument("--tag", type=str, required=True, help="Run tag (e.g. 00_baseline_torch)")
    parser.add_argument("--threads", type=int, default=32, help="PyTorch intra-op CPU thread count")
    parser.add_argument("--dtype", type=str, default="float32", help="E2E model dtype (float32/bfloat16)")
    parser.add_argument(
        "--op-dtypes",
        type=str,
        default="float32,bfloat16",
        help="Comma-separated dtypes for single-op micro-benchmarks",
    )
    parser.add_argument("--ops", type=str, default=None, help="Override MINISGL_CPU_CPP_OPS")
    parser.add_argument("--only-ops", type=str, default=None, help="Subset of single-op categories")
    parser.add_argument("--page-size", type=int, default=16, help="KV cache page size for E2E")
    parser.add_argument("--num-layers", type=int, default=16, help="Layer count for dummy E2E model")
    parser.add_argument("--model-path", type=str, default=None, help="Optional real local model path")
    parser.add_argument("--dummy-weight", action="store_true", help="Force dummy weights")
    parser.add_argument("--warmup", type=int, default=5, help="Micro-bench warmup iterations")
    parser.add_argument("--iters", type=int, default=25, help="Micro-bench minimum timed iterations")
    parser.add_argument("--e2e-repeats", type=int, default=2, help="Measured repeats per E2E workload")
    parser.add_argument("--skip-ops", action="store_true", help="Skip single-op micro-benchmarks")
    parser.add_argument("--skip-e2e", action="store_true", help="Skip end-to-end benchmarks")
    parser.add_argument("--no-profile-ops", action="store_true", help="Skip separate --profile-ops pass")
    parser.add_argument("--results-dir", type=str, default=str(RESULTS_DIR))
    args = parser.parse_args(argv)

    ops_status = configure_cpu_ops(args.ops)
    actual_threads = configure_threads(args.threads)
    env_meta = collect_env_metadata(threads=actual_threads)

    print(f"================ mini-sglang CPU Benchmark: {args.tag} ================")
    print(f"CPU:     {env_meta['cpu']['model_name']}")
    print(f"Threads: {actual_threads} (requested={args.threads})")
    print(f"PyTorch: {env_meta['torch_version']}")
    print(f"Git:     {env_meta['git']['commit']} (dirty={env_meta['git']['dirty']})")
    print(f"CPU Ops: {ops_status}")
    print_numa_hint(actual_threads, env_meta["cpu"])

    payload: Dict[str, Any] = {
        "tag": args.tag,
        "metadata": env_meta,
        "ops": [],
        "e2e": {},
    }

    if not args.skip_ops:
        op_dtypes = parse_dtypes(args.op_dtypes)
        only = [x.strip() for x in args.only_ops.split(",") if x.strip()] if args.only_ops else None
        payload["ops"] = run_ops_benchmarks(
            dtypes=op_dtypes,
            only=only,
            page_sizes=(1, 16),
            warmup=args.warmup,
            iters=args.iters,
            verbose=True,
        )

    if not args.skip_e2e:
        payload["e2e"] = run_e2e_benchmarks(
            dtype=parse_dtype(args.dtype),
            model_path=args.model_path,
            use_dummy_weight=True if args.model_path is None else args.dummy_weight,
            page_size=args.page_size,
            num_layers=args.num_layers,
            repeats=args.e2e_repeats,
            profile_ops=not args.no_profile_ops,
            verbose=True,
        )

    results_dir = Path(args.results_dir)
    out_json = save_json(results_dir / f"{args.tag}.json", payload)
    append_jsonl(results_dir / HISTORY_PATH.name, _build_history_summary(payload))
    out_md = generate_results_markdown(results_dir=results_dir, output_path=RESULTS_MD_PATH)

    print(f"\n[run_all] Saved full result:  {out_json}")
    print(f"[run_all] Appended history:   {results_dir / HISTORY_PATH.name}")
    print(f"[run_all] Updated report:     {out_md}")


if __name__ == "__main__":
    main()
