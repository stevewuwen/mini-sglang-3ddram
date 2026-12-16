"""Generate benchmark/cpu/RESULTS.md comparing saved CPU benchmark runs over time."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import (  # noqa: E402
    ALL_CPU_OP_NAMES,
    RESULTS_DIR,
    RESULTS_MD_PATH,
    format_table,
    load_json,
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


def _fmt_speedup(ratio: float | None) -> str:
    if ratio is None or ratio <= 0:
        return "-"
    return f"{ratio:.2f}x"


def _discover_result_files(results_dir: Path, tags: Sequence[str] | None = None) -> List[Path]:
    if tags:
        files: List[Path] = []
        for tag in tags:
            p = results_dir / f"{tag}.json"
            if not p.exists():
                raise FileNotFoundError(f"Result file not found for tag {tag!r}: {p}")
            files.append(p)
        return files

    if not results_dir.exists():
        return []
    files = sorted(results_dir.glob("*.json"))
    # Prefer sorting by filename (e.g. 00_baseline_torch, 01_cpp_paged_attn, ...),
    # which naturally preserves numbered optimization stages.
    return files


def _load_runs(results_dir: Path, tags: Sequence[str] | None = None) -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    for path in _discover_result_files(results_dir, tags):
        data = load_json(path)
        data.setdefault("tag", path.stem)
        runs.append(data)
    return runs


def _choose_baseline(runs: List[Dict[str, Any]], baseline_tag: str | None) -> Dict[str, Any]:
    if baseline_tag:
        for r in runs:
            if r["tag"] == baseline_tag:
                return r
        raise ValueError(f"Baseline tag {baseline_tag!r} not found in loaded runs.")
    for r in runs:
        if r["tag"] == "00_baseline_torch":
            return r
    return runs[0]


def _build_metadata_section(runs: List[Dict[str, Any]]) -> str:
    headers = ["Tag", "Timestamp (UTC)", "Git", "CPU", "Threads", "E2E Dtype", "Enabled C++ Ops"]
    rows: List[List[str]] = []
    for r in runs:
        meta = r.get("metadata", {})
        cpu = meta.get("cpu", {})
        git = meta.get("git", {})
        ops_info = meta.get("cpu_ops", {})
        enabled = ops_info.get("enabled_cpp_ops", [])
        enabled_str = ", ".join(enabled) if enabled else "none (pure PyTorch)"
        e2e_dtype = r.get("e2e", {}).get("model", {}).get("dtype", "-")
        commit = git.get("commit", "unknown")
        if git.get("dirty"):
            commit += "*"
        ts = str(meta.get("timestamp_utc", ""))[:19].replace("T", " ")
        rows.append(
            [
                f"`{r['tag']}`",
                ts,
                f"`{commit}`",
                str(cpu.get("model_name", "unknown")),
                str(meta.get("torch_num_threads", "-")),
                str(e2e_dtype),
                enabled_str,
            ]
        )
    return "## 1. Benchmark Run Registry\n\n" + format_table(headers, rows, ["l", "l", "l", "l", "r", "l", "l"])


def _build_e2e_section(runs: List[Dict[str, Any]], baseline: Dict[str, Any]) -> str:
    workload_names: List[str] = []
    for r in runs:
        for wname in r.get("e2e", {}).get("workloads", {}):
            if wname not in workload_names:
                workload_names.append(wname)

    if not workload_names:
        return "## 2. End-to-End Inference Performance\n\n_No end-to-end results recorded yet._"

    lines = ["## 2. End-to-End Inference Performance\n"]
    base_tag = baseline["tag"]
    base_workloads = baseline.get("e2e", {}).get("workloads", {})

    for wname in workload_names:
        sample_cfg = None
        for r in runs:
            w = r.get("e2e", {}).get("workloads", {}).get(wname)
            if w and "config" in w:
                sample_cfg = w["config"]
                break
        cfg_desc = ""
        if sample_cfg:
            cfg_desc = (
                f" (bs={sample_cfg['batch_size']}, prompt={sample_cfg['prompt_len']}, "
                f"prefix={sample_cfg['prefix_len']}, decode={sample_cfg['decode_len']})"
            )
        lines.append(f"### Workload: `{wname}`{cfg_desc}\n")
        headers = [
            "Tag",
            "TTFT (ms)",
            "Prefill (tok/s)",
            f"Prefill vs `{base_tag}`",
            "TPOT (ms/step)",
            "Decode (tok/s)",
            f"Decode vs `{base_tag}`",
            "Total (tok/s)",
            f"Total vs `{base_tag}`",
            "Peak RSS (MiB)",
        ]
        rows: List[List[str]] = []
        bw = base_workloads.get(wname)
        for r in runs:
            w = r.get("e2e", {}).get("workloads", {}).get(wname)
            if not w:
                continue
            p_sp = (
                w["prefill_tok_per_s"] / bw["prefill_tok_per_s"]
                if bw and bw.get("prefill_tok_per_s", 0) > 0
                else None
            )
            d_sp = (
                w["decode_tok_per_s"] / bw["decode_tok_per_s"]
                if bw and bw.get("decode_tok_per_s", 0) > 0
                else None
            )
            t_sp = (
                w["total_tok_per_s"] / bw["total_tok_per_s"]
                if bw and bw.get("total_tok_per_s", 0) > 0
                else None
            )
            rows.append(
                [
                    f"`{r['tag']}`",
                    f"{w['prefill_ttft_ms']:.2f}",
                    f"{w['prefill_tok_per_s']:.2f}",
                    _fmt_speedup(p_sp),
                    f"{w['decode_tpot_ms']:.2f}",
                    f"{w['decode_tok_per_s']:.2f}",
                    _fmt_speedup(d_sp),
                    f"{w['total_tok_per_s']:.2f}",
                    _fmt_speedup(t_sp),
                    f"{w['peak_rss_mb']:.1f}",
                ]
            )
        lines.append(
            format_table(headers, rows, ["l", "r", "r", "r", "r", "r", "r", "r", "r", "r"])
        )
        lines.append("")

    return "\n".join(lines).rstrip()


def _build_profile_section(runs: List[Dict[str, Any]]) -> str:
    workload_names: List[str] = []
    for r in runs:
        for wname, w in r.get("e2e", {}).get("workloads", {}).items():
            if w.get("profile_ops") and wname not in workload_names:
                workload_names.append(wname)

    if not workload_names:
        return "## 3. Per-Operator Time Breakdown (`--profile-ops`)\n\n_No profiling data recorded yet._"

    lines = ["## 3. Per-Operator Time Breakdown (`--profile-ops`)\n"]
    for wname in workload_names:
        runs_with_prof = [
            r for r in runs if r.get("e2e", {}).get("workloads", {}).get(wname, {}).get("profile_ops")
        ]
        if not runs_with_prof:
            continue
        lines.append(f"### Breakdown: `{wname}`\n")
        for phase in ("prefill", "decode"):
            lines.append(f"#### {phase.capitalize()} Phase (avg ms/step & % share)\n")
            headers = ["Stage"] + [f"`{r['tag']}`" for r in runs_with_prof]
            aligns = ["l"] + ["r"] * len(runs_with_prof)
            rows: List[List[str]] = []
            for bucket in PROFILE_BUCKETS:
                row = [bucket]
                for r in runs_with_prof:
                    p = r["e2e"]["workloads"][wname]["profile_ops"][phase]
                    b = p["buckets"][bucket]
                    row.append(f"{b['avg_ms']:.3f} ms ({b['pct']:.1f}%)")
                rows.append(row)
            total_row = ["**TOTAL**"]
            for r in runs_with_prof:
                p = r["e2e"]["workloads"][wname]["profile_ops"][phase]
                total_row.append(f"**{p['avg_step_ms']:.3f} ms (100.0%)**")
            rows.append(total_row)
            lines.append(format_table(headers, rows, aligns))

            # Identify top custom-op bottleneck in latest run (excluding Linear/Other)
            latest = runs_with_prof[-1]
            latest_buckets = latest["e2e"]["workloads"][wname]["profile_ops"][phase]["buckets"]
            non_linear = [
                (b, latest_buckets[b]["pct"], latest_buckets[b]["avg_ms"])
                for b in PROFILE_BUCKETS
                if b not in ("Linear", "Other")
            ]
            non_linear.sort(key=lambda x: x[1], reverse=True)
            if non_linear:
                top_b, top_pct, top_ms = non_linear[0]
                lines.append(
                    f"\n> Latest (`{latest['tag']}`) top non-Linear {phase} hotspot: "
                    f"**{top_b}** ({top_ms:.3f} ms/step, {top_pct:.1f}%).\n"
                )

    return "\n".join(lines).rstrip()


def _build_ops_section(runs: List[Dict[str, Any]], baseline: Dict[str, Any]) -> str:
    # Index op records by (op, dtype, case) -> {tag: record}
    indexed: Dict[str, Dict[Tuple[str, str], Dict[str, Dict[str, Any]]]] = {}
    case_order: Dict[str, List[Tuple[str, str]]] = {}

    for r in runs:
        tag = r["tag"]
        for rec in r.get("ops", []):
            op = rec["op"]
            key = (rec["dtype"], rec["case"])
            indexed.setdefault(op, {}).setdefault(key, {})[tag] = rec
            order = case_order.setdefault(op, [])
            if key not in order:
                order.append(key)

    if not indexed:
        return "## 4. Single-Operator Micro-Benchmarks\n\n_No micro-benchmark results recorded yet._"

    lines = ["## 4. Single-Operator Micro-Benchmarks\n"]
    base_tag = baseline["tag"]
    run_tags = [r["tag"] for r in runs]
    latest_tag = run_tags[-1]

    ordered_ops = [op for op in ALL_CPU_OP_NAMES if op in indexed] + [
        op for op in indexed if op not in ALL_CPU_OP_NAMES
    ]

    for op in ordered_ops:
        lines.append(f"### Operator: `{op}`\n")
        if len(run_tags) == 1:
            headers = ["Dtype", "Case", "Impl", "Med (ms)", "P95 (ms)", "BW (GB/s)", "GFLOPS"]
            aligns = ["l", "l", "l", "r", "r", "r", "r"]
            rows: List[List[str]] = []
            for dt, case in case_order[op]:
                rec = indexed[op][(dt, case)].get(run_tags[0])
                if not rec:
                    continue
                rows.append(
                    [
                        dt,
                        f"`{case}`",
                        rec.get("impl", "-"),
                        f"{rec['median_ms']:.4f}",
                        f"{rec['p95_ms']:.4f}",
                        f"{rec.get('bandwidth_gbps', 0.0):.2f}",
                        f"{rec.get('gflops', 0.0):.2f}",
                    ]
                )
            lines.append(format_table(headers, rows, aligns))
        else:
            headers = (
                ["Dtype", "Case"]
                + [f"`{t}` med (ms)" for t in run_tags]
                + [f"`{latest_tag}` BW / GFLOPS", f"Speedup (`{base_tag}` → `{latest_tag}`)"]
            )
            aligns = ["l", "l"] + ["r"] * len(run_tags) + ["r", "r"]
            rows = []
            for dt, case in case_order[op]:
                by_tag = indexed[op][(dt, case)]
                base_rec = by_tag.get(base_tag)
                latest_rec = by_tag.get(latest_tag)
                row = [dt, f"`{case}`"]
                for t in run_tags:
                    rec = by_tag.get(t)
                    if rec:
                        row.append(f"{rec['median_ms']:.4f} ({rec.get('impl', '?')})")
                    else:
                        row.append("-")
                if latest_rec:
                    if latest_rec.get("primary_metric") == "gflops":
                        metric_str = f"{latest_rec.get('gflops', 0.0):.2f} GFLOPS"
                    else:
                        metric_str = f"{latest_rec.get('bandwidth_gbps', 0.0):.2f} GB/s"
                else:
                    metric_str = "-"
                speedup = (
                    base_rec["median_ms"] / latest_rec["median_ms"]
                    if base_rec and latest_rec and latest_rec["median_ms"] > 0
                    else None
                )
                row.append(metric_str)
                row.append(_fmt_speedup(speedup))
                rows.append(row)
            lines.append(format_table(headers, rows, aligns))
        lines.append("")

    return "\n".join(lines).rstrip()


def generate_results_markdown(
    *,
    results_dir: Path = RESULTS_DIR,
    output_path: Path = RESULTS_MD_PATH,
    tags: Sequence[str] | None = None,
    baseline_tag: str | None = None,
) -> Path:
    runs = _load_runs(results_dir, tags)
    if not runs:
        content = "# mini-sglang CPU Benchmark Results\n\n_No benchmark results found yet._\n"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")
        return output_path

    baseline = _choose_baseline(runs, baseline_tag)
    sections = [
        "# mini-sglang CPU Benchmark Evolution Report",
        "",
        f"Baseline tag: `{baseline['tag']}` | Total tracked runs: `{len(runs)}`",
        "",
        _build_metadata_section(runs),
        "",
        _build_e2e_section(runs, baseline),
        "",
        _build_profile_section(runs),
        "",
        _build_ops_section(runs, baseline),
        "",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(sections), encoding="utf-8")
    return output_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark/cpu/RESULTS.md from saved JSON results")
    parser.add_argument("--results-dir", type=str, default=str(RESULTS_DIR))
    parser.add_argument("--output", type=str, default=str(RESULTS_MD_PATH))
    parser.add_argument("--tags", nargs="*", default=None, help="Explicit list of tags to compare")
    parser.add_argument("--baseline", type=str, default=None, help="Baseline tag (default: 00_baseline_torch)")
    args = parser.parse_args(argv)

    out = generate_results_markdown(
        results_dir=Path(args.results_dir),
        output_path=Path(args.output),
        tags=args.tags,
        baseline_tag=args.baseline,
    )
    print(f"[compare] Updated {out}")


if __name__ == "__main__":
    main()
