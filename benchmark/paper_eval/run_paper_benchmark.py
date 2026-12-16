"""Top-conference-grade evaluation harness for mini-sglang-3ddram (Phase 1 Zixia-ready).

Every CUDA engine configuration runs in a clean isolated subprocess (via `--worker-task`)
so that:
  1. `Engine.__init__`'s `assert not torch.cuda.is_initialized()` invariant holds strictly.
  2. Each configuration starts from a pristine CUDA caching allocator, giving exact Peak VRAM
     and Peak RSS with zero cross-run contamination.

Experiments:
  1. correctness   : Golden parity vs HuggingFace Qwen3-0.6B (FP32) across CPU & GPU backends/dtypes.
  2. roofline      : Empirical hardware Roofline calibration (Xeon 6338 NUMA0, 2-NUMA, A40 GPU).
  3. cross_backend : End-to-end comparison across HF, mini-sglang CPU, GPU torch_native (Phase 1
                     semantics), GPU FlashInfer eager (Phase 2), and GPU FlashInfer + CUDA Graph
                     (Phase 3) on real Qwen3-0.6B and 6B-scale Yi-6B architecture.
  4. breakdown     : Exclusive per-operator timing + analytical FLOPs/Bytes/AI/Roofline utilization.
  5. sweeps        : (5a) Batch scaling, (5b) Context length scaling, (5c) Thread & NUMA locality,
                     (5d) Prefix cache & offline Radix fallback ablation + fast_compare_key microbench,
                     (5e) Page size sensitivity.
  6. pnm_model     : Analytical 3D DRAM / Zixia PNM projection & 2MB-alignment fragmentation model.
"""

from __future__ import annotations

import argparse
import csv
import functools
import gc
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent.parent
RESULTS_DIR = EVAL_DIR / "results"
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "benchmark" / "cpu"))

from bench_e2e import (  # noqa: E402
    PROFILE_BUCKETS,
    _make_unique_token_ids,
    _prime_shared_prefix,
    _reset_minisgl_globals,
)
from common import (  # noqa: E402
    detect_cpu_and_numa_info,
    get_git_info,
    get_peak_rss_mb,
    percentile,
    save_json,
)

DTYPE_MAP: Dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def summarize_stats(vals: Sequence[float]) -> Dict[str, float]:
    ordered = sorted(float(v) for v in vals)
    n = len(ordered)
    if n == 0:
        return {
            "n": 0,
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "cv_pct": 0.0,
            "ci95": 0.0,
            "min": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
        }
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


def find_cached_model(pattern: str) -> str:
    hub = Path.home() / ".cache" / "huggingface" / "hub" / pattern / "snapshots"
    snaps = sorted(hub.glob("*"))
    if not snaps:
        raise FileNotFoundError(f"Cached model not found under {hub}")
    return str(snaps[0])


def cleanup_engine(llm: Any | None = None) -> None:
    is_cuda = llm is not None and llm.device.type == "cuda"
    if llm is not None:
        try:
            llm.shutdown()
        except Exception:
            pass
    _reset_minisgl_globals()
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def get_gpu_peak_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    return 0.0


def run_isolated_worker(task: str, params: Dict[str, Any], extra_env: Dict[str, str] | None = None) -> Dict[str, Any]:
    """Run a subtask in a pristine Python subprocess and return its JSON output."""
    with tempfile.TemporaryDirectory() as td:
        in_path = Path(td) / "in.json"
        out_path = Path(td) / "out.json"
        in_path.write_text(json.dumps(params), encoding="utf-8")
        env = dict(os.environ)
        if extra_env:
            env.update(extra_env)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-task",
            task,
            "--worker-in",
            str(in_path),
            "--worker-out",
            str(out_path),
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Worker task {task!r} failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
            )
        return json.loads(out_path.read_text(encoding="utf-8"))


class HardwareStepTimer:
    """Zero-stall hardware timing hook around Engine.forward_batch."""

    def __init__(self, llm: Any) -> None:
        self.llm = llm
        self.is_cuda = llm.device.type == "cuda"
        self.records: List[Dict[str, Any]] = []
        self._orig = None

    def __enter__(self) -> "HardwareStepTimer":
        orig = self.llm.engine.forward_batch
        self._orig = orig
        is_cuda = self.is_cuda
        stream = self.llm.engine.stream

        @functools.wraps(orig)
        def wrapped(batch, args):
            rec: Dict[str, Any] = {
                "is_prefill": bool(batch.is_prefill),
                "bs": int(batch.size),
                "extend_tokens": int(sum(r.extend_len for r in batch.reqs)),
                "cached_tokens": int(sum(r.cached_len for r in batch.reqs)),
            }
            if is_cuda:
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                ev_start.record(stream)
                out = orig(batch, args)
                ev_end.record(stream)
                rec["ev_start"] = ev_start
                rec["ev_end"] = ev_end
            else:
                t0 = time.perf_counter_ns()
                out = orig(batch, args)
                rec["dt_ms"] = (time.perf_counter_ns() - t0) * 1e-6
            self.records.append(rec)
            return out

        self.llm.engine.forward_batch = wrapped
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._orig is not None:
            self.llm.engine.forward_batch = self._orig
            self._orig = None
        if self.is_cuda:
            torch.cuda.synchronize(self.llm.device)
            for rec in self.records:
                rec["dt_ms"] = float(rec["ev_start"].elapsed_time(rec["ev_end"]))
                del rec["ev_start"]
                del rec["ev_end"]


class UnifiedOpProfiler:
    """Exclusive-time per-operator profiler supporting both CPU and CUDA (synchronized)."""

    def __init__(self, llm: Any) -> None:
        self.llm = llm
        self.sync_cuda = llm.device.type == "cuda"
        self._patches: List[Tuple[Any, str, Any]] = []
        self._patched_keys: set[Tuple[int, str]] = set()
        self._stack: List[List[Any]] = []
        self._active_step_buckets: Dict[str, int] | None = None
        self.prefill_steps: List[Dict[str, float]] = []
        self.decode_steps: List[Dict[str, float]] = []

    def _now_ns(self) -> int:
        if self.sync_cuda:
            torch.cuda.synchronize(self.llm.device)
        return time.perf_counter_ns()

    def _enter(self, bucket: str) -> None:
        if self._active_step_buckets is None:
            return
        self._stack.append([bucket, self._now_ns(), 0])

    def _exit(self) -> None:
        if self._active_step_buckets is None or not self._stack:
            return
        now = self._now_ns()
        bucket, start_ns, child_ns = self._stack.pop()
        total_ns = max(0, now - start_ns)
        excl_ns = max(0, total_ns - child_ns)
        self._active_step_buckets[bucket] += excl_ns
        if self._stack:
            self._stack[-1][2] += total_ns

    def _patch(self, obj: Any, attr: str, bucket: str) -> None:
        key = (id(obj), attr)
        if key in self._patched_keys:
            return
        orig = getattr(obj, attr)
        self._patches.append((obj, attr, orig))
        self._patched_keys.add(key)
        prof = self

        @functools.wraps(orig)
        def wrapped(*args, **kwargs):
            prof._enter(bucket)
            try:
                return orig(*args, **kwargs)
            finally:
                prof._exit()

        setattr(obj, attr, wrapped)

    def _walk_model(self, model: Any) -> None:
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
                self._patch(obj, "forward", "Linear")
                return
            if isinstance(obj, VocabParallelEmbedding):
                self._patch(obj, "forward", "Embedding")
                return
            if isinstance(obj, RMSNorm):
                self._patch(obj, "forward", "RMSNorm")
                self._patch(obj, "forward_inplace", "RMSNorm")
                return
            if isinstance(obj, RMSNormFused):
                self._patch(obj, "forward", "RMSNorm")
                return
            if isinstance(obj, _LinearTPImpl):
                self._patch(obj, "forward", "Linear")
                return
            if isinstance(obj, AttentionLayer):
                if getattr(obj, "q_norm", None) is not None:
                    visit(obj.q_norm)
                if getattr(obj, "k_norm", None) is not None:
                    visit(obj.k_norm)
                if getattr(obj, "rotary", None) is not None:
                    self._patch(obj.rotary, "forward", "RoPE")
                return
            if isinstance(obj, GatedMLP):
                self._patch(obj, "act_fn", "Activation")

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

    def __enter__(self) -> "UnifiedOpProfiler":
        engine = self.llm.engine
        self._walk_model(engine.model)
        self._patch(engine.kv_cache, "store_kv", "StoreKV")
        self._patch(engine.attn_backend, "forward", "Attention")
        self._patch(engine.sampler, "sample", "Sampler")

        orig_fb = engine.forward_batch
        self._patches.append((engine, "forward_batch", orig_fb))
        prof = self

        @functools.wraps(orig_fb)
        def wrapped_fb(batch, args):
            is_prefill = bool(batch.is_prefill)
            buckets = {b: 0 for b in PROFILE_BUCKETS}
            prof._active_step_buckets = buckets
            prof._stack = []
            prof._enter("Other")
            try:
                return orig_fb(batch, args)
            finally:
                prof._exit()
                prof._active_step_buckets = None
                step_ms = {b: buckets[b] * 1e-6 for b in PROFILE_BUCKETS}
                step_ms["total_ms"] = sum(step_ms[b] for b in PROFILE_BUCKETS)
                if is_prefill:
                    prof.prefill_steps.append(step_ms)
                else:
                    prof.decode_steps.append(step_ms)

        engine.forward_batch = wrapped_fb
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for obj, attr, orig in reversed(self._patches):
            setattr(obj, attr, orig)
        self._patches.clear()
        self._patched_keys.clear()
        self._stack.clear()
        self._active_step_buckets = None

    @staticmethod
    def _agg(steps: List[Dict[str, float]]) -> Dict[str, Any]:
        if not steps:
            return {"num_steps": 0, "avg_step_ms": 0.0, "buckets": {}}
        n = len(steps)
        tot = sum(s["total_ms"] for s in steps)
        out = {}
        for b in PROFILE_BUCKETS:
            b_tot = sum(s[b] for s in steps)
            out[b] = {
                "avg_ms": b_tot / n,
                "pct": (100.0 * b_tot / tot) if tot > 0 else 0.0,
            }
        return {"num_steps": n, "avg_step_ms": tot / n, "buckets": out}

    def summary(self) -> Dict[str, Any]:
        return {
            "prefill": self._agg(self.prefill_steps),
            "decode": self._agg(self.decode_steps),
        }


def run_minisgl_trials(
    llm: Any,
    prompts_per_trial: List[List[List[int]]],
    decode_len: int,
    *,
    shared_prefix_per_trial: List[List[int] | None] | None = None,
    sentinel_id: int = 42,
) -> Dict[str, Any]:
    from minisgl.core import SamplingParams

    is_cuda = llm.device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(llm.device)

    wall_list: List[float] = []
    ttft_list: List[float] = []
    prefill_tps_list: List[float] = []
    tpot_mean_list: List[float] = []
    decode_step_all: List[float] = []
    decode_tps_list: List[float] = []
    total_tps_list: List[float] = []
    cached_tokens_list: List[int] = []
    computed_tokens_list: List[int] = []

    for idx, prompts in enumerate(prompts_per_trial):
        if shared_prefix_per_trial is not None and shared_prefix_per_trial[idx]:
            _prime_shared_prefix(llm, shared_prefix_per_trial[idx], sentinel_id)
        sp = [SamplingParams(temperature=0.0, max_tokens=decode_len, ignore_eos=True) for _ in prompts]
        if is_cuda:
            torch.cuda.synchronize(llm.device)
        with HardwareStepTimer(llm) as timer:
            t0 = time.perf_counter_ns()
            outputs = llm.generate(prompts, sp)
            if is_cuda:
                torch.cuda.synchronize(llm.device)
            wall_ms = (time.perf_counter_ns() - t0) * 1e-6

        p_recs = [r for r in timer.records if r["is_prefill"]]
        d_recs = [r for r in timer.records if not r["is_prefill"]]
        ttft = sum(r["dt_ms"] for r in p_recs)
        comp_tok = sum(r["extend_tokens"] for r in p_recs)
        cached_tok = sum(r["cached_tokens"] for r in p_recs)
        d_steps = [r["dt_ms"] for r in d_recs]
        d_tot = sum(d_steps)
        d_tok = sum(r["bs"] for r in d_recs)
        out_tok = sum(len(o["token_ids"]) for o in outputs)

        wall_list.append(wall_ms)
        ttft_list.append(ttft)
        prefill_tps_list.append(comp_tok / (ttft * 1e-3) if ttft > 0 else 0.0)
        tpot_mean_list.append(statistics.fmean(d_steps) if d_steps else 0.0)
        decode_step_all.extend(d_steps)
        decode_tps_list.append(d_tok / (d_tot * 1e-3) if d_tot > 0 else 0.0)
        total_tps_list.append((comp_tok + out_tok) / (wall_ms * 1e-3) if wall_ms > 0 else 0.0)
        cached_tokens_list.append(cached_tok)
        computed_tokens_list.append(comp_tok)

    return {
        "wall_ms": summarize_stats(wall_list),
        "ttft_ms": summarize_stats(ttft_list),
        "prefill_tok_per_s": summarize_stats(prefill_tps_list),
        "tpot_ms": summarize_stats(tpot_mean_list),
        "decode_step_ms": summarize_stats(decode_step_all),
        "decode_tok_per_s": summarize_stats(decode_tps_list),
        "total_tok_per_s": summarize_stats(total_tps_list),
        "avg_cached_tokens": statistics.fmean(cached_tokens_list) if cached_tokens_list else 0.0,
        "avg_computed_tokens": statistics.fmean(computed_tokens_list) if computed_tokens_list else 0.0,
        "peak_rss_mb": get_peak_rss_mb(),
        "peak_vram_mb": get_gpu_peak_mb(llm.device),
    }


def make_llm(
    model_path: str,
    *,
    device: str,
    dtype: torch.dtype,
    attention_backend: str,
    use_dummy_weight: bool = False,
    page_size: int = 16,
    num_pages: int = 512,
    cache_type: str = "radix",
    cuda_graph_max_bs: int = 0,
    max_extend_tokens: int = 8192,
) -> Any:
    from minisgl.llm import LLM

    _reset_minisgl_globals()
    kwargs: Dict[str, Any] = dict(
        model_path=model_path,
        device=device,
        dtype=dtype,
        attention_backend=attention_backend,
        use_dummy_weight=use_dummy_weight,
        page_size=page_size,
        num_page_override=num_pages,
        cache_type=cache_type,
        max_extend_tokens=max_extend_tokens,
    )
    if device == "cuda":
        kwargs["cuda_graph_max_bs"] = cuda_graph_max_bs
        if cuda_graph_max_bs == 0:
            kwargs["cuda_graph_bs"] = []
    return LLM(**kwargs)


# ==============================================================================
# Isolated Subprocess Worker Implementations
# ==============================================================================
def worker_correctness_one(p: Dict[str, Any]) -> Dict[str, Any]:
    from minisgl.core import SamplingParams

    torch.set_num_threads(int(p.get("threads", 32)))
    llm = make_llm(
        p["model_path"],
        device=p["device"],
        dtype=DTYPE_MAP[p["dtype"]],
        attention_backend=p["attention_backend"],
        num_pages=256,
        cuda_graph_max_bs=int(p["cuda_graph_max_bs"]),
    )
    try:
        prompt_ids_list: List[List[int]] = p["prompt_ids_list"]
        gen_len = int(p["gen_len"])
        golden_logits = [torch.tensor(v, dtype=torch.float32) for v in p["golden_logits"]]
        golden_tokens: List[List[int]] = p["golden_tokens"]

        max_abs_errs, mean_abs_errs, rel_l2_errs, cos_sims = [], [], [], []
        top1_hits = exact_seq_hits = total_tok_matches = total_tok_count = 0
        orig_sample = llm.engine.sampler.sample
        out_logits_for_peer: List[List[float]] = []

        for p_idx, ids in enumerate(prompt_ids_list):
            captured: List[torch.Tensor] = []

            def spy_sample(logits, args, _orig=orig_sample, _cap=captured):
                if not _cap:
                    _cap.append(logits[0].detach().cpu().float())
                return _orig(logits, args)

            llm.engine.sampler.sample = spy_sample
            try:
                out = llm.generate(
                    [ids], SamplingParams(temperature=0.0, max_tokens=gen_len, ignore_eos=True)
                )[0]
            finally:
                llm.engine.sampler.sample = orig_sample

            got_logits = captured[0]
            if p_idx == 0:
                out_logits_for_peer.append(got_logits[:128].tolist())
            ref_logits = golden_logits[p_idx]
            diff = (got_logits - ref_logits).abs()
            max_abs_errs.append(float(diff.max().item()))
            mean_abs_errs.append(float(diff.mean().item()))
            rel_l2_errs.append(
                float(torch.linalg.norm(got_logits - ref_logits).item())
                / max(float(torch.linalg.norm(ref_logits).item()), 1e-12)
            )
            cs = float(F.cosine_similarity(got_logits.unsqueeze(0), ref_logits.unsqueeze(0)).item())
            cos_sims.append(min(1.0, max(-1.0, cs)))
            if int(got_logits.argmax().item()) == int(ref_logits.argmax().item()):
                top1_hits += 1

            ref_toks = golden_tokens[p_idx]
            got_toks = out["token_ids"][: len(ref_toks)]
            total_tok_matches += sum(1 for a, b in zip(ref_toks, got_toks) if a == b)
            total_tok_count += len(ref_toks)
            if got_toks == ref_toks:
                exact_seq_hits += 1

        return {
            "device": p["device"],
            "dtype": p["dtype"],
            "attention_backend": p["attention_backend"],
            "max_abs_err_mean": statistics.fmean(max_abs_errs),
            "max_abs_err_worst": max(max_abs_errs),
            "mean_abs_err": statistics.fmean(mean_abs_errs),
            "rel_l2_err": statistics.fmean(rel_l2_errs),
            "cosine_sim_min": min(cos_sims),
            "cosine_sim_mean": statistics.fmean(cos_sims),
            "top1_match_pct": 100.0 * top1_hits / len(prompt_ids_list),
            "token_match_pct": 100.0 * total_tok_matches / max(total_tok_count, 1),
            "exact_seq_match_pct": 100.0 * exact_seq_hits / len(prompt_ids_list),
        }
    finally:
        cleanup_engine(llm)


def worker_e2e_multi(p: Dict[str, Any]) -> Dict[str, Any]:
    from minisgl.core import SamplingParams

    torch.set_num_threads(int(p.get("threads", 32)))
    llm = make_llm(
        p["model_path"],
        device=p["device"],
        dtype=DTYPE_MAP[p["dtype"]],
        attention_backend=p["attention_backend"],
        use_dummy_weight=bool(p.get("use_dummy_weight", False)),
        page_size=int(p.get("page_size", 16)),
        num_pages=int(p.get("num_pages", 512)),
        cache_type=p.get("cache_type", "radix"),
        cuda_graph_max_bs=int(p.get("cuda_graph_max_bs", 0)),
        max_extend_tokens=int(p.get("max_extend_tokens", 8192)),
    )
    try:
        vocab_cap = 60000 if p.get("use_dummy_weight", False) else 150000
        warm = _make_unique_token_ids(64, vocab_size=vocab_cap, seed=999, avoid={2, 151645})
        llm.generate([warm], SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True))

        out: Dict[str, Any] = {}
        for case in p["cases"]:
            res = run_minisgl_trials(
                llm,
                case["prompts_per_trial"],
                int(case["decode_len"]),
                shared_prefix_per_trial=case.get("shared_prefix_per_trial"),
            )
            out[case["name"]] = res
        return out
    finally:
        cleanup_engine(llm)


def worker_profile_one(p: Dict[str, Any]) -> Dict[str, Any]:
    from minisgl.core import SamplingParams

    torch.set_num_threads(int(p.get("threads", 32)))
    llm = make_llm(
        p["model_path"],
        device=p["device"],
        dtype=DTYPE_MAP[p["dtype"]],
        attention_backend=p["attention_backend"],
        use_dummy_weight=bool(p.get("use_dummy_weight", False)),
        num_pages=int(p.get("num_pages", 512)),
        cuda_graph_max_bs=0,
    )
    try:
        vocab_cap = 60000 if p.get("use_dummy_weight", False) else 150000
        warm = _make_unique_token_ids(64, vocab_size=vocab_cap, seed=101, avoid={2, 151645})
        llm.generate([warm], SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True))
        bs = int(p["bs"])
        p_len = int(p["prompt_len"])
        d_len = int(p["decode_len"])
        prompts = [
            _make_unique_token_ids(p_len, vocab_size=vocab_cap, seed=6000 + i * 17, avoid={2, 151645})
            for i in range(bs)
        ]
        sp = [SamplingParams(temperature=0.0, max_tokens=d_len, ignore_eos=True) for _ in range(bs)]
        with UnifiedOpProfiler(llm) as prof:
            llm.generate(prompts, sp)
        return prof.summary()
    finally:
        cleanup_engine(llm)


def worker_gpu_roofline(_: Dict[str, Any]) -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {}
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)

    size_mb = 256
    n_elems = (size_mb * 1024 * 1024) // 4
    b = torch.ones(n_elems, dtype=torch.float32, device=dev)
    c = torch.full((n_elems,), 2.0, dtype=torch.float32, device=dev)
    a = torch.empty(n_elems, dtype=torch.float32, device=dev)
    stream_bytes = 3 * n_elems * 4

    with torch.inference_mode():
        for _ in range(5):
            torch.add(b, c, alpha=3.0, out=a)
        torch.cuda.synchronize(dev)
        times_ms: List[float] = []
        for _ in range(25):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            torch.add(b, c, alpha=3.0, out=a)
            e.record()
            torch.cuda.synchronize(dev)
            times_ms.append(float(s.elapsed_time(e)))
    bw_vals = [stream_bytes / (t * 1e-3) / 1e9 for t in times_ms]
    del a, b, c
    torch.cuda.empty_cache()

    dim = 4096
    flops = 2.0 * dim * dim * dim
    gemm_res: Dict[str, Any] = {}
    with torch.inference_mode():
        for name, dt in DTYPE_MAP.items():
            x = torch.randn((dim, dim), dtype=dt, device=dev)
            y = torch.randn((dim, dim), dtype=dt, device=dev)
            for _ in range(5):
                _ = F.linear(x, y)
            torch.cuda.synchronize(dev)
            g_times: List[float] = []
            for _ in range(20):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                _ = F.linear(x, y)
                e.record()
                torch.cuda.synchronize(dev)
                g_times.append(float(s.elapsed_time(e)))
            gf_vals = [flops / (t * 1e-3) / 1e9 for t in g_times]
            gemm_res[name] = {
                "dim": dim,
                "latency_ms": summarize_stats(g_times),
                "gflops": summarize_stats(gf_vals),
            }
            del x, y
            torch.cuda.empty_cache()

    bw_stats = summarize_stats(bw_vals)
    ridge = {
        dt: gemm_res[dt]["gflops"]["median"] / max(bw_stats["median"], 1e-6) for dt in DTYPE_MAP
    }
    return {
        "device_name": props.name,
        "total_memory_gb": props.total_memory / (1024**3),
        "sm_count": props.multi_processor_count,
        "stream": {"array_mb": size_mb, "bandwidth_gbps": bw_stats},
        "gemm": gemm_res,
        "ridge_point_flops_per_byte": ridge,
    }


def worker_hf_e2e(p: Dict[str, Any]) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(int(p.get("threads", 32)))
    dev = torch.device(p["device"])
    dt = DTYPE_MAP[p["dtype"]]
    model = AutoModelForCausalLM.from_pretrained(p["model_path"], dtype=dt).to(dev)
    model.eval()
    vocab_size = int(model.config.vocab_size)
    is_cuda = dev.type == "cuda"
    prompt_len = int(p["prompt_len"])
    decode_len = int(p["decode_len"])
    repeats = int(p["repeats"])

    try:
        w_ids = torch.tensor(
            [_make_unique_token_ids(64, vocab_size=vocab_size, seed=11, avoid={151645})],
            dtype=torch.long,
            device=dev,
        )
        with torch.inference_mode():
            _ = model.generate(w_ids, max_new_tokens=4, min_new_tokens=4, do_sample=False, use_cache=True)
        if is_cuda:
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)

        ttft_list, tpot_list, d_steps_all, prefill_tps, decode_tps, total_tps, wall_list = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        with torch.inference_mode():
            for rep in range(repeats):
                ids = _make_unique_token_ids(
                    prompt_len, vocab_size=vocab_size, seed=3000 + rep * 19, avoid={151645}
                )
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                if is_cuda:
                    torch.cuda.synchronize(dev)
                t_wall0 = time.perf_counter_ns()

                t0 = time.perf_counter_ns()
                out = model(inp, use_cache=True)
                if is_cuda:
                    torch.cuda.synchronize(dev)
                ttft_ms = (time.perf_counter_ns() - t0) * 1e-6
                past = out.past_key_values
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)

                step_ms: List[float] = []
                for _ in range(decode_len - 1):
                    td0 = time.perf_counter_ns()
                    out = model(next_tok, past_key_values=past, use_cache=True)
                    if is_cuda:
                        torch.cuda.synchronize(dev)
                    step_ms.append((time.perf_counter_ns() - td0) * 1e-6)
                    past = out.past_key_values
                    next_tok = out.logits[:, -1:, :].argmax(dim=-1)

                wall_ms = (time.perf_counter_ns() - t_wall0) * 1e-6
                d_tot = sum(step_ms)
                wall_list.append(wall_ms)
                ttft_list.append(ttft_ms)
                tpot_list.append(statistics.fmean(step_ms))
                d_steps_all.extend(step_ms)
                prefill_tps.append(prompt_len / (ttft_ms * 1e-3))
                decode_tps.append(len(step_ms) / (d_tot * 1e-3))
                total_tps.append((prompt_len + decode_len) / (wall_ms * 1e-3))

        return {
            "wall_ms": summarize_stats(wall_list),
            "ttft_ms": summarize_stats(ttft_list),
            "prefill_tok_per_s": summarize_stats(prefill_tps),
            "tpot_ms": summarize_stats(tpot_list),
            "decode_step_ms": summarize_stats(d_steps_all),
            "decode_tok_per_s": summarize_stats(decode_tps),
            "total_tok_per_s": summarize_stats(total_tps),
            "peak_rss_mb": get_peak_rss_mb(),
            "peak_vram_mb": get_gpu_peak_mb(dev),
        }
    finally:
        del model
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()


# ==============================================================================
# Top-Level Experiment Orchestrators
# ==============================================================================
def run_exp1_correctness(qwen_path: str, has_gpu: bool, threads: int) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("\n[Exp 1] Golden Correctness & Numerical Parity (Qwen3-0.6B vs HF FP32)...")
    tokenizer = AutoTokenizer.from_pretrained(qwen_path)
    prompts_text = [
        "The capital of France is",
        "def fibonacci(n: int) -> int:\n    ",
        "In computer architecture, 3D-stacked DRAM near-memory computing improves LLM decoding because",
        "Calculate 17 * 23 step by step:\n17 * 20 = 340\n17 * 3 = 51\nTotal =",
        "大语言模型推理的Decode阶段主要受限于显存带宽，因此",
    ]
    prompt_ids_list = [tokenizer.encode(p) for p in prompts_text]
    gen_len = 24

    hf_model = AutoModelForCausalLM.from_pretrained(qwen_path, dtype=torch.float32)
    hf_model.eval()
    golden_logits: List[List[float]] = []
    golden_tokens: List[List[int]] = []

    with torch.inference_mode():
        for ids in prompt_ids_list:
            inp = torch.tensor([ids], dtype=torch.long)
            out_fwd = hf_model(inp)
            golden_logits.append(out_fwd.logits[0, -1, :].detach().cpu().float().tolist())
            gen_ids = hf_model.generate(
                inp,
                max_new_tokens=gen_len,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            golden_tokens.append(gen_ids[0, len(ids) :].tolist())
    del hf_model
    gc.collect()

    configs = [
        ("cpu_torch_native_fp32", "cpu", "float32", "torch_native", 0),
        ("cpu_torch_native_bf16", "cpu", "bfloat16", "torch_native", 0),
        ("cpu_torch_native_fp16", "cpu", "float16", "torch_native", 0),
    ]
    if has_gpu:
        configs.extend(
            [
                ("cuda_torch_native_fp16", "cuda", "float16", "torch_native", 0),
                ("cuda_torch_native_bf16", "cuda", "bfloat16", "torch_native", 0),
                ("cuda_fi_cudagraph_fp16", "cuda", "float16", "fi", 16),
                ("cuda_fi_cudagraph_bf16", "cuda", "bfloat16", "fi", 16),
            ]
        )

    results: Dict[str, Any] = {"num_prompts": len(prompts_text), "gen_len": gen_len, "configs": {}}
    for label, dev, dt_str, backend, graph_bs in configs:
        print(f"  -> Validating {label}...", flush=True)
        c = run_isolated_worker(
            "correctness_one",
            {
                "model_path": qwen_path,
                "device": dev,
                "dtype": dt_str,
                "attention_backend": backend,
                "cuda_graph_max_bs": graph_bs,
                "prompt_ids_list": prompt_ids_list,
                "gen_len": gen_len,
                "golden_logits": golden_logits,
                "golden_tokens": golden_tokens,
                "threads": threads,
            },
        )
        results["configs"][label] = c
        print(
            f"     cos_sim={c['cosine_sim_mean']:.6f} rel_L2={c['rel_l2_err']:.5f} "
            f"top1={c['top1_match_pct']:.0f}% tok_match={c['token_match_pct']:.1f}% "
            f"exact_seq={c['exact_seq_match_pct']:.0f}%",
            flush=True,
        )
    return results


def _run_numa_worker(cpu_list: str, args: List[str]) -> Dict[str, Any]:
    cmd = ["taskset", "-c", cpu_list, sys.executable, str(EVAL_DIR / "numa_worker.py")] + args
    env = dict(os.environ)
    if "--threads" in args:
        t_val = args[args.index("--threads") + 1]
        env["OMP_NUM_THREADS"] = t_val
        env["MKL_NUM_THREADS"] = t_val
    out = subprocess.check_output(cmd, text=True, env=env)
    return json.loads(out.strip().splitlines()[-1])


def run_exp2_roofline(has_gpu: bool) -> Dict[str, Any]:
    print("\n[Exp 2] Empirical Hardware Roofline Calibration...", flush=True)
    numa0 = _run_numa_worker(
        "0-31", ["--mode", "roofline", "--threads", "32", "--size-mb", "256", "--gemm-dim", "2048"]
    )
    numa0["ridge_point_flops_per_byte"] = {
        dt: numa0["gemm"][dt]["gflops"]["median"] / max(numa0["stream"]["bandwidth_gbps"]["median"], 1e-6)
        for dt in DTYPE_MAP
    }
    print(
        f"  -> CPU NUMA0 (32T): STREAM={numa0['stream']['bandwidth_gbps']['median']:.1f} GB/s | "
        f"GEMM fp32={numa0['gemm']['float32']['gflops']['median']:.1f}, "
        f"bf16={numa0['gemm']['bfloat16']['gflops']['median']:.1f}, "
        f"fp16={numa0['gemm']['float16']['gflops']['median']:.1f} GFLOP/s",
        flush=True,
    )

    numa_both = _run_numa_worker(
        "0-63", ["--mode", "roofline", "--threads", "64", "--size-mb", "256", "--gemm-dim", "2048"]
    )
    numa_both["ridge_point_flops_per_byte"] = {
        dt: numa_both["gemm"][dt]["gflops"]["median"] / max(numa_both["stream"]["bandwidth_gbps"]["median"], 1e-6)
        for dt in DTYPE_MAP
    }
    print(
        f"  -> CPU 2-NUMA (64T): STREAM={numa_both['stream']['bandwidth_gbps']['median']:.1f} GB/s | "
        f"GEMM fp32={numa_both['gemm']['float32']['gflops']['median']:.1f}, "
        f"bf16={numa_both['gemm']['bfloat16']['gflops']['median']:.1f}, "
        f"fp16={numa_both['gemm']['float16']['gflops']['median']:.1f} GFLOP/s",
        flush=True,
    )

    gpu = run_isolated_worker("gpu_roofline", {}) if has_gpu else {}
    if gpu:
        print(
            f"  -> GPU {gpu['device_name']}: STREAM={gpu['stream']['bandwidth_gbps']['median']:.1f} GB/s | "
            f"GEMM fp16={gpu['gemm']['float16']['gflops']['median']/1000:.2f} TFLOP/s, "
            f"bf16={gpu['gemm']['bfloat16']['gflops']['median']/1000:.2f} TFLOP/s, "
            f"ridge(fp16)={gpu['ridge_point_flops_per_byte']['float16']:.1f} FLOP/B",
            flush=True,
        )
    return {"cpu_numa0_32t": numa0, "cpu_2numa_64t": numa_both, "gpu_a40": gpu}


def run_exp3_cross_backend(qwen_path: str, yi_path: str | None, has_gpu: bool, threads: int) -> Dict[str, Any]:
    print("\n[Exp 3] Cross-Backend & Dtype End-to-End Comparison...", flush=True)
    results: Dict[str, Any] = {
        "qwen3_0.6b_bs1_p256_d32": {},
        "qwen3_0.6b_bs4_p256_d32": {},
        "yi_6b_gpu_bs1_p256_d32": {},
    }
    repeats = 5
    p_len, d_len = 256, 32

    prompts_bs1 = [
        [_make_unique_token_ids(p_len, vocab_size=150000, seed=4000 + r * 23, avoid={151645})]
        for r in range(repeats)
    ]
    prompts_bs4 = [
        [
            _make_unique_token_ids(p_len, vocab_size=150000, seed=4500 + r * 100 + i * 7, avoid={151645})
            for i in range(4)
        ]
        for r in range(repeats)
    ]

    # 1. HuggingFace baselines (bs=1)
    for label, dev, dt_str in [
        ("hf_cpu_bf16", "cpu", "bfloat16"),
        ("hf_cpu_fp32", "cpu", "float32"),
        ("hf_cuda_fp16", "cuda:0", "float16"),
        ("hf_cuda_bf16", "cuda:0", "bfloat16"),
    ]:
        if dev.startswith("cuda") and not has_gpu:
            continue
        print(f"  -> {label} (Qwen3-0.6B bs=1)...", flush=True)
        res = run_isolated_worker(
            "hf_e2e",
            {
                "model_path": qwen_path,
                "device": dev,
                "dtype": dt_str,
                "prompt_len": p_len,
                "decode_len": d_len,
                "repeats": repeats,
                "threads": threads,
            },
        )
        results["qwen3_0.6b_bs1_p256_d32"][label] = res
        print(
            f"     TTFT={res['ttft_ms']['median']:.2f}ms ({res['prefill_tok_per_s']['median']:.1f} tok/s) | "
            f"TPOT={res['tpot_ms']['median']:.2f}ms ({res['decode_tok_per_s']['median']:.1f} tok/s)",
            flush=True,
        )

    # 2. mini-sglang across CPU & GPU backends (bs=1 and bs=4)
    msgl_configs = [
        ("minisgl_cpu_torch_native_fp32", "cpu", "float32", "torch_native", 0),
        ("minisgl_cpu_torch_native_bf16", "cpu", "bfloat16", "torch_native", 0),
        ("minisgl_cpu_torch_native_fp16", "cpu", "float16", "torch_native", 0),
    ]
    if has_gpu:
        msgl_configs.extend(
            [
                ("minisgl_cuda_torch_native_nograph_fp16", "cuda", "float16", "torch_native", 0),
                ("minisgl_cuda_torch_native_nograph_bf16", "cuda", "bfloat16", "torch_native", 0),
                ("minisgl_cuda_fi_nograph_fp16", "cuda", "float16", "fi", 0),
                ("minisgl_cuda_fi_nograph_bf16", "cuda", "bfloat16", "fi", 0),
                ("minisgl_cuda_fi_cudagraph_fp16", "cuda", "float16", "fi", 16),
                ("minisgl_cuda_fi_cudagraph_bf16", "cuda", "bfloat16", "fi", 16),
            ]
        )

    for label, dev, dt_str, backend, graph_bs in msgl_configs:
        print(f"  -> {label} (Qwen3-0.6B bs=1 & bs=4)...", flush=True)
        out = run_isolated_worker(
            "e2e_multi",
            {
                "model_path": qwen_path,
                "device": dev,
                "dtype": dt_str,
                "attention_backend": backend,
                "num_pages": 512,
                "cuda_graph_max_bs": graph_bs,
                "threads": threads,
                "cases": [
                    {"name": "bs1", "prompts_per_trial": prompts_bs1, "decode_len": d_len},
                    {"name": "bs4", "prompts_per_trial": prompts_bs4, "decode_len": d_len},
                ],
            },
        )
        r1, r4 = out["bs1"], out["bs4"]
        results["qwen3_0.6b_bs1_p256_d32"][label] = r1
        results["qwen3_0.6b_bs4_p256_d32"][label] = r4
        print(
            f"     bs=1: TTFT={r1['ttft_ms']['median']:.2f}ms TPOT={r1['tpot_ms']['median']:.2f}ms "
            f"({r1['decode_tok_per_s']['median']:.1f} tok/s) | "
            f"bs=4: TTFT={r4['ttft_ms']['median']:.2f}ms TPOT={r4['tpot_ms']['median']:.2f}ms "
            f"({r4['decode_tok_per_s']['median']:.1f} tok/s)",
            flush=True,
        )

    # 3. 6B-scale architecture (Yi-6B-200k dummy weights on A40 GPU)
    if yi_path and has_gpu:
        prompts_yi = [
            [_make_unique_token_ids(p_len, vocab_size=60000, seed=4800 + r * 17, avoid={2})]
            for r in range(repeats)
        ]
        for label, backend, graph_bs in [
            ("yi6b_cuda_torch_native_nograph_fp16", "torch_native", 0),
            ("yi6b_cuda_fi_nograph_fp16", "fi", 0),
            ("yi6b_cuda_fi_cudagraph_fp16", "fi", 16),
        ]:
            print(f"  -> {label} (Yi-6B-200k dummy fp16 bs=1)...", flush=True)
            out = run_isolated_worker(
                "e2e_multi",
                {
                    "model_path": yi_path,
                    "device": "cuda",
                    "dtype": "float16",
                    "attention_backend": backend,
                    "use_dummy_weight": True,
                    "num_pages": 512,
                    "cuda_graph_max_bs": graph_bs,
                    "threads": threads,
                    "cases": [{"name": "bs1", "prompts_per_trial": prompts_yi, "decode_len": d_len}],
                },
            )
            r1 = out["bs1"]
            results["yi_6b_gpu_bs1_p256_d32"][label] = r1
            print(
                f"     TTFT={r1['ttft_ms']['median']:.2f}ms ({r1['prefill_tok_per_s']['median']:.1f} tok/s) | "
                f"TPOT={r1['tpot_ms']['median']:.2f}ms ({r1['decode_tok_per_s']['median']:.1f} tok/s)",
                flush=True,
            )
    return results


def compute_qwen3_06b_analytics(bs: int, seq_len: int, bytes_per_elem: int) -> Dict[str, Any]:
    L, H, H_q, H_kv, D, I, V = 28, 1024, 16, 8, 128, 3072, 151936
    w_layer = H * (H_q + 2 * H_kv) * D + (H_q * D) * H + 3 * H * I
    w_lm_head = V * H
    total_linear_params = L * w_layer + w_lm_head

    n_tok_p = bs * seq_len
    flops_linear_p = 2.0 * (L * w_layer * n_tok_p + w_lm_head * bs)
    flops_attn_p = 2.0 * L * bs * H_q * (seq_len**2) * D
    bytes_linear_p = total_linear_params * bytes_per_elem
    bytes_kv_write_p = 2 * L * n_tok_p * H_kv * D * bytes_per_elem

    ctx_d = seq_len + 16
    flops_linear_d = 2.0 * total_linear_params * bs
    flops_attn_d = 4.0 * L * bs * H_q * ctx_d * D
    bytes_linear_d = total_linear_params * bytes_per_elem
    bytes_kv_read_d = 2 * L * bs * ctx_d * H_kv * D * bytes_per_elem

    return {
        "model": "Qwen3-0.6B",
        "total_linear_params_M": total_linear_params / 1e6,
        "weight_footprint_mb": total_linear_params * bytes_per_elem / (1024**2),
        "prefill": {
            "tokens": n_tok_p,
            "linear_gflops": flops_linear_p / 1e9,
            "attn_gflops": flops_attn_p / 1e9,
            "total_gflops": (flops_linear_p + flops_attn_p) / 1e9,
            "weight_bytes_mb": bytes_linear_p / (1024**2),
            "kv_write_mb": bytes_kv_write_p / (1024**2),
            "linear_ai_flops_per_byte": flops_linear_p / bytes_linear_p,
            "overall_ai_flops_per_byte": (flops_linear_p + flops_attn_p) / (bytes_linear_p + bytes_kv_write_p),
        },
        "decode": {
            "bs": bs,
            "avg_ctx_len": ctx_d,
            "linear_gflops": flops_linear_d / 1e9,
            "attn_gflops": flops_attn_d / 1e9,
            "total_gflops": (flops_linear_d + flops_attn_d) / 1e9,
            "weight_bytes_mb": bytes_linear_d / (1024**2),
            "kv_read_mb": bytes_kv_read_d / (1024**2),
            "linear_ai_flops_per_byte": flops_linear_d / bytes_linear_d,
            "attn_ai_flops_per_byte": flops_attn_d / bytes_kv_read_d,
            "overall_ai_flops_per_byte": (flops_linear_d + flops_attn_d) / (bytes_linear_d + bytes_kv_read_d),
        },
    }


def run_exp4_breakdown(qwen_path: str, yi_path: str | None, has_gpu: bool, threads: int) -> Dict[str, Any]:
    print("\n[Exp 4] Exclusive Operator Breakdown & Roofline Placement...", flush=True)
    results: Dict[str, Any] = {
        "analytics_bs1_p256_fp16": compute_qwen3_06b_analytics(1, 256, 2),
        "analytics_bs4_p512_fp16": compute_qwen3_06b_analytics(4, 512, 2),
        "profiles": {},
    }

    configs = [
        ("cpu_qwen3_torch_native_bf16_bs1_p256", qwen_path, "cpu", "bfloat16", "torch_native", False, 1, 256, 20),
        ("cpu_qwen3_torch_native_fp16_bs1_p256", qwen_path, "cpu", "float16", "torch_native", False, 1, 256, 20),
        ("cpu_qwen3_torch_native_bf16_bs4_p512", qwen_path, "cpu", "bfloat16", "torch_native", False, 4, 512, 12),
    ]
    if has_gpu:
        configs.extend(
            [
                ("cuda_qwen3_torch_native_fp16_bs1_p256", qwen_path, "cuda", "float16", "torch_native", False, 1, 256, 20),
                ("cuda_qwen3_fi_nograph_fp16_bs1_p256", qwen_path, "cuda", "float16", "fi", False, 1, 256, 20),
                ("cuda_qwen3_torch_native_fp16_bs4_p512", qwen_path, "cuda", "float16", "torch_native", False, 4, 512, 20),
                ("cuda_qwen3_fi_nograph_fp16_bs4_p512", qwen_path, "cuda", "float16", "fi", False, 4, 512, 20),
            ]
        )
        if yi_path:
            configs.append(("cuda_yi6b_fi_nograph_fp16_bs1_p256", yi_path, "cuda", "float16", "fi", True, 1, 256, 20))
            configs.append(("cuda_yi6b_fi_nograph_fp16_bs4_p512", yi_path, "cuda", "float16", "fi", True, 4, 512, 20))

    for label, mpath, dev, dt_str, backend, dummy, bs, p_len, d_len in configs:
        print(f"  -> Profiling {label}...", flush=True)
        summary = run_isolated_worker(
            "profile_one",
            {
                "model_path": mpath,
                "device": dev,
                "dtype": dt_str,
                "attention_backend": backend,
                "use_dummy_weight": dummy,
                "bs": bs,
                "prompt_len": p_len,
                "decode_len": d_len,
                "threads": threads,
            },
        )
        results["profiles"][label] = summary
        p_b = summary["prefill"]["buckets"]
        d_b = summary["decode"]["buckets"]
        print(
            f"     Prefill={summary['prefill']['avg_step_ms']:.2f}ms "
            f"(Lin={p_b['Linear']['pct']:.1f}%, Attn={p_b['Attention']['pct']:.1f}%, "
            f"Norm={p_b['RMSNorm']['pct']:.1f}%, RoPE={p_b['RoPE']['pct']:.1f}%) | "
            f"Decode={summary['decode']['avg_step_ms']:.2f}ms "
            f"(Lin={d_b['Linear']['pct']:.1f}%, Attn={d_b['Attention']['pct']:.1f}%, "
            f"Norm={d_b['RMSNorm']['pct']:.1f}%, Other={d_b['Other']['pct']:.1f}%)",
            flush=True,
        )
    return results


def run_exp5_sweeps(qwen_path: str, yi_path: str | None, has_gpu: bool, threads: int) -> Dict[str, Any]:
    from minisgl.kernel.radix import _fast_compare_key_torch, fast_compare_key

    print("\n[Exp 5] Architectural Scaling Sweeps & Ablations...", flush=True)
    out: Dict[str, Any] = {
        "batch_scaling": {},
        "context_scaling": {},
        "numa_thread_scaling": {},
        "prefix_cache_ablation": {},
        "fast_compare_key_microbench": {},
        "page_size_sensitivity": {},
    }

    # --- 5a. Batch Size Scaling ---
    print("  [5a] Batch Size Scaling (bs=1,2,4,8[,16], prompt=256, decode=24)...", flush=True)
    batch_configs = [
        ("cpu_qwen3_bf16_torch_native", qwen_path, "cpu", "bfloat16", "torch_native", False, 0, [1, 2, 4, 8]),
    ]
    if has_gpu:
        batch_configs.append(("cuda_qwen3_fp16_torch_native", qwen_path, "cuda", "float16", "torch_native", False, 0, [1, 2, 4, 8, 16]))
        batch_configs.append(("cuda_qwen3_fp16_fi_cudagraph", qwen_path, "cuda", "float16", "fi", False, 16, [1, 2, 4, 8, 16]))
        if yi_path:
            batch_configs.append(("cuda_yi6b_fp16_fi_cudagraph", yi_path, "cuda", "float16", "fi", True, 16, [1, 2, 4, 8, 16]))

    for label, mpath, dev, dt_str, backend, dummy, graph_bs, bs_list in batch_configs:
        vocab_cap = 60000 if dummy else 150000
        cases = []
        for bs in bs_list:
            trials = [
                [
                    _make_unique_token_ids(256, vocab_size=vocab_cap, seed=7100 + bs * 100 + r * 31 + i, avoid={2, 151645})
                    for i in range(bs)
                ]
                for r in range(3)
            ]
            cases.append({"name": str(bs), "prompts_per_trial": trials, "decode_len": 24})
        res_map = run_isolated_worker(
            "e2e_multi",
            {
                "model_path": mpath,
                "device": dev,
                "dtype": dt_str,
                "attention_backend": backend,
                "use_dummy_weight": dummy,
                "num_pages": 1024,
                "cuda_graph_max_bs": graph_bs,
                "threads": threads,
                "cases": cases,
            },
        )
        out["batch_scaling"][label] = res_map
        for bs in bs_list:
            r = res_map[str(bs)]
            print(
                f"     {label:30s} bs={bs:2d}: TTFT={r['ttft_ms']['median']:6.2f}ms "
                f"TPOT={r['tpot_ms']['median']:5.2f}ms Decode={r['decode_tok_per_s']['median']:7.1f} tok/s",
                flush=True,
            )

    # --- 5b. Context Length Scaling ---
    print("  [5b] Context Length Scaling (bs=1, decode=16)...", flush=True)
    ctx_configs = [
        ("cpu_qwen3_bf16_torch_native", qwen_path, "cpu", "bfloat16", "torch_native", False, 0, [64, 128, 256, 512, 1024, 2048]),
    ]
    if has_gpu:
        ctx_configs.append(("cuda_qwen3_fp16_torch_native", qwen_path, "cuda", "float16", "torch_native", False, 0, [64, 128, 256, 512, 1024, 2048, 4096]))
        ctx_configs.append(("cuda_qwen3_fp16_fi_cudagraph", qwen_path, "cuda", "float16", "fi", False, 8, [64, 128, 256, 512, 1024, 2048, 4096, 8192]))
        if yi_path:
            ctx_configs.append(("cuda_yi6b_fp16_fi_cudagraph", yi_path, "cuda", "float16", "fi", True, 8, [64, 128, 256, 512, 1024, 2048, 4096]))

    for label, mpath, dev, dt_str, backend, dummy, graph_bs, lens in ctx_configs:
        vocab_cap = 60000 if dummy else 150000
        cases = []
        for seq_len in lens:
            trials = [
                [_make_unique_token_ids(seq_len, vocab_size=vocab_cap, seed=8100 + seq_len + r * 37, avoid={2, 151645})]
                for r in range(3)
            ]
            cases.append({"name": str(seq_len), "prompts_per_trial": trials, "decode_len": 16})
        res_map = run_isolated_worker(
            "e2e_multi",
            {
                "model_path": mpath,
                "device": dev,
                "dtype": dt_str,
                "attention_backend": backend,
                "use_dummy_weight": dummy,
                "num_pages": 1024,
                "cuda_graph_max_bs": graph_bs,
                "max_extend_tokens": max(lens) + 128,
                "threads": threads,
                "cases": cases,
            },
        )
        out["context_scaling"][label] = res_map
        for seq_len in lens:
            r = res_map[str(seq_len)]
            print(
                f"     {label:30s} L={seq_len:4d}: TTFT={r['ttft_ms']['median']:7.2f}ms "
                f"TPOT={r['tpot_ms']['median']:5.2f}ms Decode={r['decode_tok_per_s']['median']:6.1f} tok/s",
                flush=True,
            )

    # --- 5c. Thread & NUMA Locality Characterization ---
    print("  [5c] Thread & NUMA Locality Scaling (Qwen3-0.6B bf16, fresh taskset processes)...", flush=True)
    numa_cases = [
        ("numa0_1t", "0-31", 1),
        ("numa0_4t", "0-31", 4),
        ("numa0_8t", "0-31", 8),
        ("numa0_16t", "0-31", 16),
        ("numa0_32t", "0-31", 32),
        ("split2numa_32t", "0-15,32-47", 32),
        ("cross2numa_64t", "0-63", 64),
    ]
    for label, cpulist, thr in numa_cases:
        res = _run_numa_worker(
            cpulist,
            [
                "--mode",
                "llm",
                "--threads",
                str(thr),
                "--model-path",
                qwen_path,
                "--dtype",
                "bfloat16",
                "--prompt-len",
                "256",
                "--decode-len",
                "24",
                "--repeats",
                "3",
            ],
        )
        out["numa_thread_scaling"][label] = res
        print(
            f"     {label:16s} ({cpulist:10s}): TTFT={res['ttft_ms']['median']:7.2f}ms "
            f"TPOT={res['tpot_ms']['median']:5.2f}ms Decode={res['decode_tok_per_s']['median']:5.1f} tok/s",
            flush=True,
        )

    # --- 5d. Prefix Cache & Offline Radix Fallback Ablation ---
    print("  [5d] Prefix Cache & Offline Radix Fallback Ablation (bs=4, prompt=512, decode=16)...", flush=True)
    prefix_ratios = [0.0, 0.25, 0.50, 0.75, 0.90]
    ablation_variants = [
        ("cpu_naive", "cpu", "bfloat16", "torch_native", "naive", "0", 0),
        ("cpu_radix_tvm_ffi", "cpu", "bfloat16", "torch_native", "radix", "0", 0),
        ("cpu_radix_pure_torch", "cpu", "bfloat16", "torch_native", "radix", "1", 0),
    ]
    if has_gpu:
        ablation_variants.extend(
            [
                ("cuda_fi_naive", "cuda", "float16", "fi", "naive", "0", 16),
                ("cuda_fi_radix_pure_torch", "cuda", "float16", "fi", "radix", "1", 16),
            ]
        )

    prefix_cases = []
    for ratio in prefix_ratios:
        prefix_len = (int(512 * ratio) // 16) * 16
        suffix_len = 512 - prefix_len
        trials, prefixes = [], []
        for r in range(3):
            pref = (
                _make_unique_token_ids(
                    prefix_len, vocab_size=150000, seed=9100 + int(ratio * 1000) + r * 53, avoid={151645}
                )
                if prefix_len > 0
                else []
            )
            prefixes.append(pref if prefix_len > 0 else None)
            trials.append(
                [
                    pref
                    + _make_unique_token_ids(
                        suffix_len, vocab_size=150000, seed=9500 + int(ratio * 1000) + r * 53 + i * 11, avoid={151645}
                    )
                    for i in range(4)
                ]
            )
        prefix_cases.append(
            {
                "name": f"{int(round(ratio * 100))}pct",
                "prompts_per_trial": trials,
                "shared_prefix_per_trial": prefixes,
                "decode_len": 16,
            }
        )

    for label, dev, dt_str, backend, ctype, disable_tvm, graph_bs in ablation_variants:
        res_map = run_isolated_worker(
            "e2e_multi",
            {
                "model_path": qwen_path,
                "device": dev,
                "dtype": dt_str,
                "attention_backend": backend,
                "cache_type": ctype,
                "num_pages": 512,
                "cuda_graph_max_bs": graph_bs,
                "threads": threads,
                "cases": prefix_cases,
            },
            extra_env={"MINISGL_DISABLE_TVM_FFI": disable_tvm},
        )
        out["prefix_cache_ablation"][label] = res_map
        for c in prefix_cases:
            r = res_map[c["name"]]
            print(
                f"     {label:24s} hit={c['name']:5s}: "
                f"TTFT={r['ttft_ms']['median']:6.2f}ms cached={r['avg_cached_tokens']:.0f} "
                f"TPOT={r['tpot_ms']['median']:5.2f}ms",
                flush=True,
            )

    # Microbench fast_compare_key: tvm_ffi C++ vs pure-PyTorch fallback
    print("  [5d-micro] fast_compare_key (tvm_ffi C++ vs pure-PyTorch fallback)...", flush=True)
    for length in [64, 256, 1024, 4096, 16384]:
        a = torch.arange(length, dtype=torch.int32)
        b_full = a.clone()
        b_mid = a.clone()
        b_mid[length // 2] = -1
        entry: Dict[str, Any] = {}
        for case_name, b_t in [("full_match", b_full), ("mid_mismatch", b_mid)]:
            os.environ["MINISGL_DISABLE_TVM_FFI"] = "0"
            for _ in range(20):
                _ = fast_compare_key(a, b_t)
            t_cpp = []
            for _ in range(200):
                t0 = time.perf_counter_ns()
                _ = fast_compare_key(a, b_t)
                t_cpp.append((time.perf_counter_ns() - t0) * 1e-3)

            for _ in range(20):
                _ = _fast_compare_key_torch(a, b_t)
            t_py = []
            for _ in range(200):
                t0 = time.perf_counter_ns()
                _ = _fast_compare_key_torch(a, b_t)
                t_py.append((time.perf_counter_ns() - t0) * 1e-3)

            entry[case_name] = {
                "cpp_us": summarize_stats(t_cpp),
                "torch_us": summarize_stats(t_py),
                "ratio_torch_over_cpp": summarize_stats(t_py)["median"] / max(summarize_stats(t_cpp)["median"], 1e-6),
            }
        out["fast_compare_key_microbench"][str(length)] = entry

    # --- 5e. Page Size Sensitivity ---
    print("  [5e] Page Size Sensitivity (page_size = 1, 16, 64, bs=4, p=512, d=16)...", flush=True)
    ps_configs = [("cpu_qwen3_bf16_torch_native", "cpu", "bfloat16", "torch_native", 0)]
    if has_gpu:
        ps_configs.append(("cuda_qwen3_fp16_torch_native", "cuda", "float16", "torch_native", 0))
        ps_configs.append(("cuda_qwen3_fp16_fi_cudagraph", "cuda", "float16", "fi", 16))

    for label, dev, dt_str, backend, graph_bs in ps_configs:
        out["page_size_sensitivity"][label] = {}
        for ps in [1, 16, 64]:
            num_pages = max(4096 // ps, 64)
            trials = [
                [
                    _make_unique_token_ids(512, vocab_size=150000, seed=9600 + ps * 100 + r * 29 + i, avoid={151645})
                    for i in range(4)
                ]
                for r in range(3)
            ]
            res = run_isolated_worker(
                "e2e_multi",
                {
                    "model_path": qwen_path,
                    "device": dev,
                    "dtype": dt_str,
                    "attention_backend": backend,
                    "page_size": ps,
                    "num_pages": num_pages,
                    "cuda_graph_max_bs": graph_bs,
                    "threads": threads,
                    "cases": [{"name": "ps", "prompts_per_trial": trials, "decode_len": 16}],
                },
            )["ps"]
            out["page_size_sensitivity"][label][str(ps)] = res
            print(
                f"     {label:28s} ps={ps:2d}: TTFT={res['ttft_ms']['median']:6.2f}ms "
                f"TPOT={res['tpot_ms']['median']:5.2f}ms Decode={res['decode_tok_per_s']['median']:7.1f} tok/s",
                flush=True,
            )

    return out


def run_exp6_pnm_projection(roofline_data: Dict[str, Any]) -> Dict[str, Any]:
    print("\n[Exp 6] Analytical 3D DRAM / Zixia PNM Projection & Fragmentation Model...", flush=True)
    models = {
        "Qwen3-0.6B": dict(L=28, H=1024, H_q=16, H_kv=8, D=128, I=3072, V=151936),
        "Yi-6B": dict(L=32, H=4096, H_q=32, H_kv=4, D=128, I=11008, V=64000),
        "Llama-3-8B": dict(L=32, H=4096, H_q=32, H_kv=8, D=128, I=14336, V=128256),
        "Qwen3-32B": dict(L=64, H=5120, H_q=64, H_kv=8, D=128, I=25600, V=151936),
    }

    cpu_bw = roofline_data["cpu_numa0_32t"]["stream"]["bandwidth_gbps"]["median"]
    cpu_gf = roofline_data["cpu_numa0_32t"]["gemm"]["bfloat16"]["gflops"]["median"]
    gpu_bw = roofline_data["gpu_a40"]["stream"]["bandwidth_gbps"]["median"] if roofline_data.get("gpu_a40") else 520.0
    gpu_gf = roofline_data["gpu_a40"]["gemm"]["float16"]["gflops"]["median"] if roofline_data.get("gpu_a40") else 100000.0

    platforms = {
        "xeon6338_numa0_measured": {"bw_gbps": cpu_bw, "compute_tflops": cpu_gf / 1000.0, "source": "measured_local"},
        "nvidia_a40_measured": {"bw_gbps": gpu_bw, "compute_tflops": gpu_gf / 1000.0, "source": "measured_local"},
        "h100_sxm_hbm3_spec": {"bw_gbps": 3350.0, "compute_tflops": 989.0, "source": "vendor_spec_fp16"},
        "zixia_asic_target_pnm4": {"bw_gbps": 4096.0, "compute_tflops": 256.0, "source": "projected_4mp_pnm"},
        "3ddram_nmc_8vault_proj": {"bw_gbps": 8192.0, "compute_tflops": 256.0, "source": "projected_3ddram_8v"},
        "3ddram_nmc_16vault_proj": {"bw_gbps": 16384.0, "compute_tflops": 512.0, "source": "projected_3ddram_16v"},
    }

    projections: Dict[str, Any] = {}
    align_2mb = 2 * 1024 * 1024
    for m_name, cfg in models.items():
        w_layer = (
            cfg["H"] * (cfg["H_q"] + 2 * cfg["H_kv"]) * cfg["D"]
            + (cfg["H_q"] * cfg["D"]) * cfg["H"]
            + 3 * cfg["H"] * cfg["I"]
        )
        w_total = cfg["L"] * w_layer + cfg["V"] * cfg["H"]
        w_bytes = w_total * 2
        kv_per_tok_bytes = 2 * cfg["L"] * cfg["H_kv"] * cfg["D"] * 2
        crossover_ctx_bs1 = w_bytes / kv_per_tok_bytes
        crossover_ctx_bs16 = w_bytes / (16 * kv_per_tok_bytes)

        layer_tensors_bytes = [
            cfg["H"] * (cfg["H_q"] + 2 * cfg["H_kv"]) * cfg["D"] * 2,
            (cfg["H_q"] * cfg["D"]) * cfg["H"] * 2,
            cfg["H"] * (2 * cfg["I"]) * 2,
            cfg["I"] * cfg["H"] * 2,
        ]
        frag_by_mp: Dict[str, Any] = {}
        for mp in [1, 2, 4, 8, 16]:
            raw_bytes = sum(layer_tensors_bytes) * cfg["L"]
            alloc_naive_bytes = 0
            for tb in layer_tensors_bytes:
                per_mp = math.ceil(tb / mp)
                aligned_per_mp = math.ceil(per_mp / align_2mb) * align_2mb
                alloc_naive_bytes += aligned_per_mp * mp * cfg["L"]
            per_mp_packed = math.ceil(raw_bytes / mp)
            alloc_slab_bytes = math.ceil(per_mp_packed / align_2mb) * align_2mb * mp
            frag_by_mp[str(mp)] = {
                "raw_mb": raw_bytes / (1024**2),
                "naive_per_tensor_2mb_alloc_mb": alloc_naive_bytes / (1024**2),
                "naive_waste_pct": 100.0 * (alloc_naive_bytes - raw_bytes) / raw_bytes,
                "slab_packed_alloc_mb": alloc_slab_bytes / (1024**2),
                "slab_waste_pct": 100.0 * (alloc_slab_bytes - raw_bytes) / raw_bytes,
            }

        scenarios: Dict[str, Any] = {}
        for sc_name, bs, ctx in [("bs1_ctx2048", 1, 2048), ("bs16_ctx4096", 16, 4096)]:
            flops = 2.0 * w_total * bs + 4.0 * cfg["L"] * bs * cfg["H_q"] * ctx * cfg["D"]
            total_bytes = w_bytes + bs * ctx * kv_per_tok_bytes
            ai = flops / total_bytes
            plat_res = {}
            for p_name, p_spec in platforms.items():
                t_mem_ms = (total_bytes / (p_spec["bw_gbps"] * 1e9)) * 1e3
                t_cmp_ms = (flops / (p_spec["compute_tflops"] * 1e12)) * 1e3
                t_roof_ms = max(t_mem_ms, t_cmp_ms)
                plat_res[p_name] = {
                    "t_mem_ms": t_mem_ms,
                    "t_cmp_ms": t_cmp_ms,
                    "tpot_roofline_ms": t_roof_ms,
                    "decode_tok_per_s": bs / (t_roof_ms * 1e-3),
                    "bound": "memory" if t_mem_ms >= t_cmp_ms else "compute",
                }
            scenarios[sc_name] = {
                "total_gflops": flops / 1e9,
                "weight_mb": w_bytes / (1024**2),
                "kv_mb": (bs * ctx * kv_per_tok_bytes) / (1024**2),
                "kv_traffic_share_pct": 100.0 * (bs * ctx * kv_per_tok_bytes) / total_bytes,
                "ai_flops_per_byte": ai,
                "platforms": plat_res,
            }

        projections[m_name] = {
            "params_M": w_total / 1e6,
            "weight_fp16_mb": w_bytes / (1024**2),
            "kv_per_token_kb": kv_per_tok_bytes / 1024.0,
            "kv_equals_weight_ctx_bs1": crossover_ctx_bs1,
            "kv_equals_weight_ctx_bs16": crossover_ctx_bs16,
            "pnm_2mb_alignment_fragmentation": frag_by_mp,
            "decode_roofline": scenarios,
        }
    return {"platforms": platforms, "models": projections}


def export_csv_tables(all_results: Dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if "cross_backend" in all_results:
        with (out_dir / "cross_backend_e2e.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "workload",
                    "stack",
                    "ttft_med_ms",
                    "ttft_ci95_ms",
                    "prefill_tok_s",
                    "tpot_med_ms",
                    "tpot_p95_ms",
                    "tpot_p99_ms",
                    "decode_tok_s",
                    "total_tok_s",
                    "peak_rss_mb",
                    "peak_vram_mb",
                ]
            )
            for wl, stacks in all_results["cross_backend"].items():
                for st, d in stacks.items():
                    w.writerow(
                        [
                            wl,
                            st,
                            f"{d['ttft_ms']['median']:.3f}",
                            f"{d['ttft_ms']['ci95']:.3f}",
                            f"{d['prefill_tok_per_s']['median']:.2f}",
                            f"{d['tpot_ms']['median']:.3f}",
                            f"{d['decode_step_ms']['p95']:.3f}",
                            f"{d['decode_step_ms']['p99']:.3f}",
                            f"{d['decode_tok_per_s']['median']:.2f}",
                            f"{d['total_tok_per_s']['median']:.2f}",
                            f"{d['peak_rss_mb']:.1f}",
                            f"{d['peak_vram_mb']:.1f}",
                        ]
                    )

    if "sweeps" in all_results:
        sw = all_results["sweeps"]
        with (out_dir / "batch_scaling.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["stack", "bs", "ttft_med_ms", "tpot_med_ms", "tpot_p95_ms", "decode_tok_s", "total_tok_s"])
            for st, bs_map in sw.get("batch_scaling", {}).items():
                for bs, d in bs_map.items():
                    w.writerow(
                        [
                            st,
                            bs,
                            f"{d['ttft_ms']['median']:.3f}",
                            f"{d['tpot_ms']['median']:.3f}",
                            f"{d['decode_step_ms']['p95']:.3f}",
                            f"{d['decode_tok_per_s']['median']:.2f}",
                            f"{d['total_tok_per_s']['median']:.2f}",
                        ]
                    )

        with (out_dir / "context_scaling.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["stack", "prompt_len", "ttft_med_ms", "tpot_med_ms", "prefill_tok_s", "decode_tok_s"])
            for st, len_map in sw.get("context_scaling", {}).items():
                for seq_len, d in len_map.items():
                    w.writerow(
                        [
                            st,
                            seq_len,
                            f"{d['ttft_ms']['median']:.3f}",
                            f"{d['tpot_ms']['median']:.3f}",
                            f"{d['prefill_tok_per_s']['median']:.2f}",
                            f"{d['decode_tok_per_s']['median']:.2f}",
                        ]
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Top-conference-grade evaluation for mini-sglang-3ddram")
    parser.add_argument(
        "--exps",
        type=str,
        default="correctness,roofline,cross_backend,breakdown,sweeps,pnm_model",
    )
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--worker-task", type=str, default=None)
    parser.add_argument("--worker-in", type=str, default=None)
    parser.add_argument("--worker-out", type=str, default=None)
    args = parser.parse_args()

    # Subprocess worker dispatch (pristine CUDA/CPU process per config)
    if args.worker_task is not None:
        params = json.loads(Path(args.worker_in).read_text(encoding="utf-8"))
        handlers = {
            "correctness_one": worker_correctness_one,
            "e2e_multi": worker_e2e_multi,
            "profile_one": worker_profile_one,
            "gpu_roofline": worker_gpu_roofline,
            "hf_e2e": worker_hf_e2e,
        }
        res = handlers[args.worker_task](params)
        Path(args.worker_out).write_text(json.dumps(res), encoding="utf-8")
        return

    torch.set_num_threads(args.threads)
    exps = {e.strip() for e in args.exps.split(",") if e.strip()}

    qwen_path = find_cached_model("models--Qwen--Qwen3-0.6B")
    try:
        yi_path = find_cached_model("models--01-ai--Yi-6B-200k")
    except FileNotFoundError:
        yi_path = None

    # Query GPU presence via nvidia-smi / torch without initializing CUDA in the parent process
    has_gpu = bool(torch.cuda.is_available())
    gpu_name = None
    if has_gpu:
        try:
            gpu_name = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
            ).strip().splitlines()[0]
        except Exception:
            gpu_name = "CUDA GPU"

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "os": f"{platform.system()} {platform.release()}",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "threads": int(torch.get_num_threads()),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "cpu_info": detect_cpu_and_numa_info(),
        "gpu_available": has_gpu,
        "gpu_name": gpu_name,
        "git": get_git_info(),
        "qwen_path": qwen_path,
        "yi_path": yi_path,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_results: Dict[str, Any] = {"metadata": metadata}
    t_start = time.time()

    def _checkpoint() -> None:
        all_results["total_elapsed_s"] = time.time() - t_start
        save_json(RESULTS_DIR / "paper_benchmark_results.json", all_results)

    if "correctness" in exps:
        all_results["correctness"] = run_exp1_correctness(qwen_path, has_gpu, args.threads)
        _checkpoint()
    if "roofline" in exps:
        all_results["roofline"] = run_exp2_roofline(has_gpu)
        _checkpoint()
    if "cross_backend" in exps:
        all_results["cross_backend"] = run_exp3_cross_backend(qwen_path, yi_path, has_gpu, args.threads)
        _checkpoint()
    if "breakdown" in exps:
        all_results["breakdown"] = run_exp4_breakdown(qwen_path, yi_path, has_gpu, args.threads)
        _checkpoint()
    if "sweeps" in exps:
        all_results["sweeps"] = run_exp5_sweeps(qwen_path, yi_path, has_gpu, args.threads)
        _checkpoint()
    if "pnm_model" in exps:
        rf = all_results.get("roofline")
        if not rf:
            rf = run_exp2_roofline(has_gpu)
        all_results["pnm_model"] = run_exp6_pnm_projection(rf)
        _checkpoint()

    all_results["total_elapsed_s"] = time.time() - t_start
    out_json = save_json(RESULTS_DIR / "paper_benchmark_results.json", all_results)
    export_csv_tables(all_results, RESULTS_DIR)
    print(f"\n[DONE] Saved full results to {out_json} in {all_results['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
