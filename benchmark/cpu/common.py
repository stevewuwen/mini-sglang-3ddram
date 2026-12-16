"""Common utilities for mini-sglang CPU benchmarks.

Provides:
  - Low-jitter timing harness (warmup, median/mean/min/p95/std statistics)
  - Environment, hardware, NUMA, PyTorch, git, and active C++ ops metadata collection
  - Memory bandwidth (GB/s) and compute throughput (GFLOPS) helpers
  - JSON / JSONL persistence helpers
"""

from __future__ import annotations

import gc
import importlib
import json
import math
import os
import platform
import resource
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List

import torch

BENCHMARK_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCHMARK_DIR.parent.parent
RESULTS_DIR = BENCHMARK_DIR / "results"
HISTORY_PATH = RESULTS_DIR / "history.jsonl"
RESULTS_MD_PATH = BENCHMARK_DIR / "RESULTS.md"

ALL_CPU_OP_NAMES = (
    "paged_attention",
    "rmsnorm",
    "fused_add_rmsnorm",
    "rope",
    "silu_and_mul",
    "store_kv",
)

DTYPE_MAP: Dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}

DTYPE_TO_NAME: Dict[torch.dtype, str] = {
    torch.float32: "float32",
    torch.bfloat16: "bfloat16",
}


def parse_dtype(name: str) -> torch.dtype:
    key = name.strip().lower()
    if key not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {name!r}. Supported: {sorted(DTYPE_MAP.keys())}")
    return DTYPE_MAP[key]


def parse_dtypes(spec: str) -> List[torch.dtype]:
    seen: List[torch.dtype] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        dt = parse_dtype(part)
        if dt not in seen:
            seen.append(dt)
    if not seen:
        raise ValueError(f"No valid dtypes in {spec!r}")
    return seen


def dtype_name(dtype: torch.dtype) -> str:
    return DTYPE_TO_NAME.get(dtype, str(dtype).replace("torch.", ""))


def configure_cpu_ops(ops: str | None = None) -> Dict[str, Any]:
    """Optionally override MINISGL_CPU_CPP_OPS and return current CPU C++ op dispatch status."""
    if ops is not None:
        os.environ["MINISGL_CPU_CPP_OPS"] = ops
    return get_cpu_ops_status(reload_config=True)


def get_cpu_ops_status(reload_config: bool = False) -> Dict[str, Any]:
    """Query currently enabled C++ CPU operators (safe before cpu_ops module exists)."""
    env_val = os.environ.get("MINISGL_CPU_CPP_OPS", "auto")
    try:
        mod = importlib.import_module("minisgl.kernel.cpu_ops")
        if reload_config and hasattr(mod, "reload_cpu_ops_config"):
            mod.reload_cpu_ops_config()
        return {
            "env": env_val,
            "extension_available": bool(mod.is_extension_available()),
            "implemented_cpp_ops": sorted(mod.get_implemented_cpu_ops()),
            "enabled_cpp_ops": sorted(mod.get_enabled_cpu_ops()),
        }
    except ImportError:
        return {
            "env": env_val,
            "extension_available": False,
            "implemented_cpp_ops": [],
            "enabled_cpp_ops": [],
        }


def configure_threads(threads: int | None) -> int:
    """Explicitly configure PyTorch intra-op CPU thread count."""
    if threads is not None:
        if threads <= 0:
            raise ValueError(f"threads must be positive, got {threads}")
        torch.set_num_threads(threads)
    return int(torch.get_num_threads())


def _run_cmd_quiet(args: List[str], cwd: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            args,
            cwd=str(cwd) if cwd is not None else None,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip()
    except Exception:
        return ""


def detect_cpu_and_numa_info() -> Dict[str, Any]:
    """Collect CPU model, topology, SIMD flags, and NUMA node information."""
    info: Dict[str, Any] = {
        "architecture": platform.machine(),
        "logical_cpus": os.cpu_count() or 1,
        "model_name": platform.processor() or "unknown",
        "sockets": 1,
        "cores_per_socket": os.cpu_count() or 1,
        "threads_per_core": 1,
        "numa_nodes": 1,
        "numa_node0_cpus": "",
        "simd_features": [],
    }

    lscpu_out = _run_cmd_quiet(["lscpu"])
    flags_str = ""
    if lscpu_out:
        kv: Dict[str, str] = {}
        for line in lscpu_out.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            kv[k.strip()] = v.strip()
        if "Model name" in kv:
            info["model_name"] = kv["Model name"]
        for src_key, dst_key in (
            ("Socket(s)", "sockets"),
            ("Core(s) per socket", "cores_per_socket"),
            ("Thread(s) per core", "threads_per_core"),
            ("NUMA node(s)", "numa_nodes"),
        ):
            if src_key in kv:
                try:
                    info[dst_key] = int(kv[src_key])
                except ValueError:
                    pass
        if "NUMA node0 CPU(s)" in kv:
            info["numa_node0_cpus"] = kv["NUMA node0 CPU(s)"]
        flags_str = kv.get("Flags", "")

    if not flags_str and Path("/proc/cpuinfo").exists():
        try:
            text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
            for line in text.splitlines():
                if line.startswith("model name") and info["model_name"] in ("unknown", ""):
                    info["model_name"] = line.split(":", 1)[1].strip()
                elif line.startswith("flags") or line.startswith("Features"):
                    flags_str = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass

    flag_set = set(flags_str.lower().split())
    interesting = [
        "avx2",
        "fma",
        "avx512f",
        "avx512bw",
        "avx512vl",
        "avx512_vnni",
        "avx512_bf16",
        "amx_bf16",
        "amx_tile",
        "asimd",
        "neon",
        "sve",
    ]
    info["simd_features"] = [f for f in interesting if f in flag_set]
    return info


def print_numa_hint(threads: int, cpu_info: Dict[str, Any] | None = None) -> None:
    """Print single-NUMA-node pinning hint on multi-NUMA machines to reduce jitter."""
    if cpu_info is None:
        cpu_info = detect_cpu_and_numa_info()
    numa_nodes = int(cpu_info.get("numa_nodes", 1))
    if numa_nodes > 1:
        cores_per_socket = int(cpu_info.get("cores_per_socket", threads))
        node0_cpus = cpu_info.get("numa_node0_cpus", "")
        print(
            f"[NUMA Hint] Detected {numa_nodes} NUMA nodes "
            f"({cores_per_socket} physical cores/socket, node0 CPUs: {node0_cpus or '0-...'})."
        )
        print(
            "[NUMA Hint] For lowest cross-socket jitter, consider single-node binding:\n"
            f"            numactl --cpunodebind=0 --membind=0 python benchmark/cpu/run_all.py "
            f"--threads {min(threads, cores_per_socket)} ..."
        )
        if node0_cpus:
            print(f"            (If numactl is unavailable: taskset -c {node0_cpus} ...)")


def get_git_info() -> Dict[str, Any]:
    commit = _run_cmd_quiet(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT) or "unknown"
    branch = _run_cmd_quiet(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT) or "unknown"
    status = _run_cmd_quiet(["git", "status", "--porcelain"], cwd=REPO_ROOT)
    return {
        "commit": commit,
        "branch": branch,
        "dirty": bool(status),
    }


def collect_env_metadata(threads: int | None = None) -> Dict[str, Any]:
    """Collect reproducible environment & runtime metadata for a benchmark run."""
    cpu_info = detect_cpu_and_numa_info()
    git_info = get_git_info()
    cpu_ops = get_cpu_ops_status(reload_config=False)
    now = datetime.now(timezone.utc)
    return {
        "timestamp_utc": now.isoformat(),
        "hostname": socket.gethostname(),
        "os": f"{platform.system()} {platform.release()}",
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
        "requested_threads": threads,
        "git": git_info,
        "cpu": cpu_info,
        "cpu_ops": cpu_ops,
        "env": {
            "MINISGL_CPU_CPP_OPS": os.environ.get("MINISGL_CPU_CPP_OPS", "auto"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "KMP_AFFINITY": os.environ.get("KMP_AFFINITY"),
        },
    }


def get_peak_rss_mb() -> float:
    """Return process peak resident set size (RSS) in MiB."""
    # On Linux, ru_maxrss is in KiB; on macOS it is in bytes.
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(maxrss) / (1024.0 * 1024.0)
    return float(maxrss) / 1024.0


def percentile(sorted_values: List[float], p: float) -> float:
    """Compute percentile p in [0, 100] on a non-empty sorted list."""
    n = len(sorted_values)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_values[0]
    rank = (p / 100.0) * (n - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return sorted_values[lo]
    frac = rank - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def summarize_latencies_ms(times_ms: List[float]) -> Dict[str, float | int]:
    if not times_ms:
        return {
            "median_ms": 0.0,
            "mean_ms": 0.0,
            "min_ms": 0.0,
            "p95_ms": 0.0,
            "std_ms": 0.0,
            "iters": 0,
        }
    ordered = sorted(times_ms)
    return {
        "median_ms": float(percentile(ordered, 50.0)),
        "mean_ms": float(statistics.fmean(ordered)),
        "min_ms": float(ordered[0]),
        "p95_ms": float(percentile(ordered, 95.0)),
        "std_ms": float(statistics.stdev(ordered)) if len(ordered) > 1 else 0.0,
        "iters": len(ordered),
    }


def benchmark_fn(
    fn: Callable[[], Any],
    *,
    warmup: int = 5,
    iters: int = 25,
    min_measure_ms: float = 120.0,
    max_iters: int = 300,
    max_measure_ms: float = 2000.0,
    setup_fn: Callable[[], None] | None = None,
) -> Dict[str, float | int]:
    """Time a CPU callable with warmup and adaptive iteration bounds for low jitter.

    - Runs `warmup` unmeasured iterations first.
    - Runs timed iterations until at least `iters` iterations AND `min_measure_ms`
      have elapsed (up to `max_iters`), while capping slow kernels cleanly if total
      time exceeds `max_measure_ms` (after at least 5 timed iterations).
    """
    if setup_fn is not None:
        setup_fn()

    with torch.inference_mode():
        for _ in range(max(warmup, 1)):
            fn()

        if setup_fn is not None:
            setup_fn()

        times_ms: List[float] = []
        total_ms = 0.0
        min_slow_iters = min(iters, 7)

        while len(times_ms) < max_iters:
            t0 = time.perf_counter_ns()
            fn()
            dt_ms = (time.perf_counter_ns() - t0) * 1e-6
            times_ms.append(dt_ms)
            total_ms += dt_ms

            n = len(times_ms)
            if n >= iters and total_ms >= min_measure_ms:
                break
            if n >= min_slow_iters and total_ms >= max_measure_ms:
                break

    return summarize_latencies_ms(times_ms)


def calc_bandwidth_gbps(total_bytes: int | float, latency_ms: float) -> float:
    """Compute effective memory bandwidth in GB/s (1e9 bytes/sec)."""
    if latency_ms <= 0.0:
        return 0.0
    return float(total_bytes) / (latency_ms * 1e-3) / 1e9


def calc_gflops(total_flops: int | float, latency_ms: float) -> float:
    """Compute effective compute throughput in GFLOPS (1e9 FLOPs/sec)."""
    if latency_ms <= 0.0:
        return 0.0
    return float(total_flops) / (latency_ms * 1e-3) / 1e9


def save_json(path: Path | str, data: Dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def load_json(path: Path | str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def append_jsonl(path: Path | str, record: Dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return p


def load_jsonl(path: Path | str) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    records: List[Dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def gc_collect_quiet() -> None:
    gc.collect()


def format_table(headers: List[str], rows: List[List[str]], alignments: Iterable[str] | None = None) -> str:
    """Format a Markdown table with clean column alignment."""
    aligns = list(alignments) if alignments is not None else ["l"] * len(headers)
    sep_map = {"l": ":---", "r": "---:", "c": ":---:"}
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep_map.get(a, "---") for a in aligns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)
