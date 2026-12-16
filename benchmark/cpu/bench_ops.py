"""Single-operator micro-benchmarks for all 6 mini-sglang CPU operator families.

Covers:
  1. paged_attention (Decode, Prefill, Chunked Prefill, Prefix Cache Hit, Mixed Batch;
     page_size=1 & 16; GQA H_q=16/H_kv=4/D=128; non-contiguous q from qkv.split; fp32 & bf16)
  2. rmsnorm (2D [1/8/512, 2048] + 3D non-contiguous QK-Norm [512, 16, 128]; fp32 & bf16)
  3. fused_add_rmsnorm ([1/8/512, 2048]; fp32 & bf16)
  4. rope (tokens=1/8/512, H_q=16/H_kv=4/D=128, non-contiguous slices; fp32 & bf16)
  5. silu_and_mul ([1/8/512, 11008]; fp32 & bf16)
  6. store_kv (tokens=1/8/512 writing scattered physical KV slots; fp32 & bf16)

All benchmarks call the live mini-sglang operator entry points so that enabling any
C++ operator via MINISGL_CPU_CPP_OPS (or --ops) automatically benchmarks the new kernel.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch

# Allow direct invocation: `python benchmark/cpu/bench_ops.py`
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import (  # noqa: E402
    ALL_CPU_OP_NAMES,
    benchmark_fn,
    calc_bandwidth_gbps,
    calc_gflops,
    collect_env_metadata,
    configure_cpu_ops,
    configure_threads,
    dtype_name,
    gc_collect_quiet,
    get_cpu_ops_status,
    parse_dtypes,
    print_numa_hint,
    save_json,
)


def _make_shuffled_tables(
    seqlens_k: Sequence[int],
    page_size: int,
    total_pages: int,
    gen: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build matched (page_table, token_page_table) with randomly shuffled physical pages.

    Returns:
      - page_table:       [bs, max_num_pages], int32 (physical page IDs)
      - token_page_table: [bs, max_k], int32         (physical token slot IDs)
    """
    bs = len(seqlens_k)
    max_k = max(seqlens_k) if seqlens_k else 0
    max_pages = (max_k + page_size - 1) // page_size if max_k > 0 else 0
    perm_pages = torch.randperm(total_pages, generator=gen, dtype=torch.int32)

    page_table = torch.zeros((bs, max_pages), dtype=torch.int32)
    token_page_table = torch.zeros((bs, max_k), dtype=torch.int32)
    offsets = torch.arange(page_size, dtype=torch.int32)

    cursor = 0
    for i, k_len in enumerate(seqlens_k):
        if k_len == 0:
            continue
        num_needed = (k_len + page_size - 1) // page_size
        pages = perm_pages[cursor : cursor + num_needed]
        cursor += num_needed
        page_table[i, :num_needed] = pages
        slots = (pages.unsqueeze(1) * page_size + offsets.unsqueeze(0)).reshape(-1)
        token_page_table[i, :k_len] = slots[:k_len]

    return page_table, token_page_table


def _paged_attention_flops_and_bytes(
    seqlens_q: Sequence[int],
    seqlens_k: Sequence[int],
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    itemsize: int,
) -> Tuple[int, int]:
    """Compute algorithmic FLOPs and minimum effective I/O bytes for varlen causal attention."""
    valid_pairs = 0
    total_q = 0
    total_k = 0
    for q_len, k_len in zip(seqlens_q, seqlens_k):
        total_q += q_len
        total_k += k_len
        if q_len == 0 or k_len == 0:
            continue
        # Bottom-right causal mask: q_pos attends to [0 .. (k_len - q_len) + q_pos]
        valid_pairs += q_len * (k_len - q_len) + (q_len * (q_len + 1)) // 2

    # Per valid (q, k) pair and per query head: QK dot (2*D) + attn*V acc (2*D) = 4*D FLOPs
    total_flops = 4 * num_qo_heads * head_dim * valid_pairs
    # Read Q + write O + read K_cache + read V_cache (effective minimum traffic)
    q_and_o_bytes = 2 * total_q * num_qo_heads * head_dim * itemsize
    kv_bytes = 2 * total_k * num_kv_heads * head_dim * itemsize
    return total_flops, q_and_o_bytes + kv_bytes


PAGED_ATTENTION_CASES: List[Tuple[str, str, List[int], List[int]]] = [
    ("decode_bs1_k512", "decode", [1], [512]),
    ("decode_bs1_k2048", "decode", [1], [2048]),
    ("decode_bs8_k512", "decode", [1] * 8, [512] * 8),
    ("decode_bs8_k2048", "decode", [1] * 8, [2048] * 8),
    ("prefill_bs1_q128_k128", "prefill", [128], [128]),
    ("prefill_bs1_q512_k512", "prefill", [512], [512]),
    ("chunked_prefill_q128_k1024", "chunked_prefill", [128], [1024]),
    ("prefix_cache_hit_q64_k2048", "prefix_hit", [64], [2048]),
    ("mixed_batch_p128_c64_d512_d2048", "mixed", [128, 64, 1, 1], [128, 1024, 512, 2048]),
]


def bench_paged_attention(
    dtypes: Sequence[torch.dtype],
    *,
    page_sizes: Sequence[int] = (1, 16),
    warmup: int = 5,
    iters: int = 25,
) -> List[Dict[str, Any]]:
    import minisgl.attention.cpu as attn_cpu

    num_qo_heads, num_kv_heads, head_dim = 16, 4, 128
    qo_dim = num_qo_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    scale = head_dim**-0.5

    has_dispatch = hasattr(attn_cpu, "paged_attention_varlen")
    ops_status = get_cpu_ops_status(reload_config=False)
    impl_label = "cpp" if ("paged_attention" in ops_status["enabled_cpp_ops"] and has_dispatch) else "torch"

    results: List[Dict[str, Any]] = []
    for dtype in dtypes:
        dt_name = dtype_name(dtype)
        itemsize = torch.empty((), dtype=dtype).element_size()
        for page_size in page_sizes:
            for case_name, category, seqlens_q, seqlens_k in PAGED_ATTENTION_CASES:
                gen = torch.Generator().manual_seed(1000 + page_size)
                total_q = sum(seqlens_q)
                needed_pages = sum((k + page_size - 1) // page_size for k in seqlens_k)
                total_pages = needed_pages + 32

                # Construct non-contiguous q from fused qkv.split (matches AttentionLayer)
                qkv = torch.randn((total_q, qo_dim + 2 * kv_dim), generator=gen, dtype=dtype)
                q_2d, _, _ = qkv.split([qo_dim, kv_dim, kv_dim], dim=-1)
                q = q_2d.view(-1, num_qo_heads, head_dim)

                if page_size == 1:
                    k_cache = torch.randn((total_pages, num_kv_heads, head_dim), generator=gen, dtype=dtype)
                    v_cache = torch.randn((total_pages, num_kv_heads, head_dim), generator=gen, dtype=dtype)
                else:
                    k_cache = torch.randn(
                        (total_pages, page_size, num_kv_heads, head_dim), generator=gen, dtype=dtype
                    )
                    v_cache = torch.randn(
                        (total_pages, page_size, num_kv_heads, head_dim), generator=gen, dtype=dtype
                    )

                page_table, token_page_table = _make_shuffled_tables(
                    seqlens_k, page_size=page_size, total_pages=total_pages, gen=gen
                )
                cu_seqlens_q = torch.tensor([0] + list(seqlens_q), dtype=torch.int32).cumsum_(0)
                cache_seqlens = torch.tensor(seqlens_k, dtype=torch.int32)

                if has_dispatch:
                    def _run() -> torch.Tensor:
                        return attn_cpu.paged_attention_varlen(
                            q=q,
                            k_cache=k_cache,
                            v_cache=v_cache,
                            page_table=page_table,
                            token_page_table=token_page_table,
                            cache_seqlens=cache_seqlens,
                            cu_seqlens_q=cu_seqlens_q,
                            softmax_scale=scale,
                        )
                else:
                    def _run() -> torch.Tensor:
                        return attn_cpu.paged_attention_varlen_torch(
                            q=q,
                            k_cache=k_cache,
                            v_cache=v_cache,
                            token_page_table=token_page_table,
                            cache_seqlens=cache_seqlens,
                            cu_seqlens_q=cu_seqlens_q,
                            softmax_scale=scale,
                        )

                stats = benchmark_fn(_run, warmup=warmup, iters=iters)
                total_flops, total_bytes = _paged_attention_flops_and_bytes(
                    seqlens_q, seqlens_k, num_qo_heads, num_kv_heads, head_dim, itemsize
                )
                med_ms = float(stats["median_ms"])
                bw_gbps = calc_bandwidth_gbps(total_bytes, med_ms)
                gflops = calc_gflops(total_flops, med_ms)
                primary_metric = "bandwidth_gbps" if category == "decode" else "gflops"

                full_case = f"{case_name}_ps{page_size}"
                results.append(
                    {
                        "op": "paged_attention",
                        "case": full_case,
                        "category": category,
                        "dtype": dt_name,
                        "impl": impl_label,
                        "page_size": page_size,
                        "shape": {
                            "bs": len(seqlens_q),
                            "seqlens_q": list(seqlens_q),
                            "seqlens_k": list(seqlens_k),
                            "num_qo_heads": num_qo_heads,
                            "num_kv_heads": num_kv_heads,
                            "head_dim": head_dim,
                            "q_is_contiguous": bool(q.is_contiguous()),
                        },
                        "total_bytes": total_bytes,
                        "total_flops": total_flops,
                        "bandwidth_gbps": bw_gbps,
                        "gflops": gflops,
                        "primary_metric": primary_metric,
                        **stats,
                    }
                )
        gc_collect_quiet()

    return results


def bench_rmsnorm(
    dtypes: Sequence[torch.dtype],
    *,
    warmup: int = 5,
    iters: int = 30,
) -> List[Dict[str, Any]]:
    from minisgl.layers.norm import RMSNorm

    ops_status = get_cpu_ops_status(reload_config=False)
    impl_label = "cpp" if "rmsnorm" in ops_status["enabled_cpp_ops"] else "torch"

    results: List[Dict[str, Any]] = []
    for dtype in dtypes:
        dt_name = dtype_name(dtype)
        itemsize = torch.empty((), dtype=dtype).element_size()
        gen = torch.Generator().manual_seed(2001)

        # 2D contiguous cases: [1, 2048], [8, 2048], [512, 2048]
        for n in (1, 8, 512):
            d = 2048
            norm = RMSNorm(d, eps=1e-6)
            norm.weight = torch.randn(d, generator=gen, dtype=dtype)
            x = torch.randn((n, d), generator=gen, dtype=dtype)

            stats = benchmark_fn(lambda: norm.forward(x), warmup=warmup, iters=iters)
            total_bytes = (2 * n * d + d) * itemsize
            med_ms = float(stats["median_ms"])
            results.append(
                {
                    "op": "rmsnorm",
                    "case": f"rmsnorm_2d_{n}x{d}",
                    "category": "2d",
                    "dtype": dt_name,
                    "impl": impl_label,
                    "shape": [n, d],
                    "total_bytes": total_bytes,
                    "bandwidth_gbps": calc_bandwidth_gbps(total_bytes, med_ms),
                    "gflops": calc_gflops(4 * n * d, med_ms),
                    "primary_metric": "bandwidth_gbps",
                    **stats,
                }
            )

        # 3D non-contiguous QK-Norm: [512, 16, 128] sliced from fused qkv
        n, h_q, h_kv, head_dim = 512, 16, 4, 128
        qo_dim, kv_dim = h_q * head_dim, h_kv * head_dim
        norm_qk = RMSNorm(head_dim, eps=1e-6)
        norm_qk.weight = torch.randn(head_dim, generator=gen, dtype=dtype)
        qkv_src = torch.randn((n, qo_dim + 2 * kv_dim), generator=gen, dtype=dtype)
        qkv = qkv_src.clone()
        q_2d, _, _ = qkv.split([qo_dim, kv_dim, kv_dim], dim=-1)
        q_3d = q_2d.view(n, h_q, head_dim)
        assert not q_3d.is_contiguous()

        def _reset_qk() -> None:
            qkv.copy_(qkv_src)

        stats = benchmark_fn(
            lambda: norm_qk.forward_inplace(q_3d),
            warmup=warmup,
            iters=iters,
            setup_fn=_reset_qk,
        )
        total_bytes = (2 * n * h_q * head_dim + head_dim) * itemsize
        med_ms = float(stats["median_ms"])
        results.append(
            {
                "op": "rmsnorm",
                "case": f"rmsnorm_3d_qknorm_{n}x{h_q}x{head_dim}_noncontig",
                "category": "3d_noncontig",
                "dtype": dt_name,
                "impl": impl_label,
                "shape": [n, h_q, head_dim],
                "total_bytes": total_bytes,
                "bandwidth_gbps": calc_bandwidth_gbps(total_bytes, med_ms),
                "gflops": calc_gflops(4 * n * h_q * head_dim, med_ms),
                "primary_metric": "bandwidth_gbps",
                **stats,
            }
        )

    return results


def bench_fused_add_rmsnorm(
    dtypes: Sequence[torch.dtype],
    *,
    warmup: int = 5,
    iters: int = 30,
) -> List[Dict[str, Any]]:
    from minisgl.layers.norm import RMSNormFused

    ops_status = get_cpu_ops_status(reload_config=False)
    impl_label = "cpp" if "fused_add_rmsnorm" in ops_status["enabled_cpp_ops"] else "torch"

    results: List[Dict[str, Any]] = []
    for dtype in dtypes:
        dt_name = dtype_name(dtype)
        itemsize = torch.empty((), dtype=dtype).element_size()
        gen = torch.Generator().manual_seed(2002)

        for n in (1, 8, 512):
            d = 2048
            norm = RMSNormFused(d, eps=1e-6)
            norm.weight = torch.randn(d, generator=gen, dtype=dtype)
            x_src = torch.randn((n, d), generator=gen, dtype=dtype)
            res_src = torch.randn((n, d), generator=gen, dtype=dtype)
            x = x_src.clone()
            residual = res_src.clone()

            def _reset() -> None:
                x.copy_(x_src)
                residual.copy_(res_src)

            stats = benchmark_fn(
                lambda: norm.forward(x, residual),
                warmup=warmup,
                iters=iters,
                setup_fn=_reset,
            )
            # Read x + read residual + read weight + write x + write residual
            total_bytes = (4 * n * d + d) * itemsize
            med_ms = float(stats["median_ms"])
            results.append(
                {
                    "op": "fused_add_rmsnorm",
                    "case": f"fused_add_rmsnorm_{n}x{d}",
                    "category": "fused_2d",
                    "dtype": dt_name,
                    "impl": impl_label,
                    "shape": [n, d],
                    "total_bytes": total_bytes,
                    "bandwidth_gbps": calc_bandwidth_gbps(total_bytes, med_ms),
                    "gflops": calc_gflops(5 * n * d, med_ms),
                    "primary_metric": "bandwidth_gbps",
                    **stats,
                }
            )

    return results


def bench_rope(
    dtypes: Sequence[torch.dtype],
    *,
    warmup: int = 5,
    iters: int = 30,
) -> List[Dict[str, Any]]:
    from minisgl.layers.rotary import RotaryEmbedding

    ops_status = get_cpu_ops_status(reload_config=False)
    impl_label = "cpp" if "rope" in ops_status["enabled_cpp_ops"] else "torch"

    h_q, h_kv, head_dim = 16, 4, 128
    qo_dim, kv_dim = h_q * head_dim, h_kv * head_dim
    rope = RotaryEmbedding(
        head_size=head_dim,
        rotary_dim=head_dim,
        max_position_embeddings=4096,
        base=1000000.0,
    )

    results: List[Dict[str, Any]] = []
    for dtype in dtypes:
        dt_name = dtype_name(dtype)
        itemsize = torch.empty((), dtype=dtype).element_size()
        gen = torch.Generator().manual_seed(2003)

        for n in (1, 8, 512):
            positions = torch.arange(n, dtype=torch.int32)
            qkv_src = torch.randn((n, qo_dim + 2 * kv_dim), generator=gen, dtype=dtype)
            qkv = qkv_src.clone()
            q, k, _ = qkv.split([qo_dim, kv_dim, kv_dim], dim=-1)

            def _reset() -> None:
                qkv.copy_(qkv_src)

            stats = benchmark_fn(
                lambda: rope.forward(positions, q, k),
                warmup=warmup,
                iters=iters,
                setup_fn=_reset,
            )
            # Read & write q and k + read fp32 cos/sin cache
            total_bytes = 2 * n * (qo_dim + kv_dim) * itemsize + n * head_dim * 4
            # 6 FLOPs per rotary pair = 3 FLOPs per element of q and k
            total_flops = 3 * n * (qo_dim + kv_dim)
            med_ms = float(stats["median_ms"])
            results.append(
                {
                    "op": "rope",
                    "case": f"rope_n{n}_hq{h_q}_hkv{h_kv}_d{head_dim}_noncontig",
                    "category": "noncontig",
                    "dtype": dt_name,
                    "impl": impl_label,
                    "shape": [n, h_q, h_kv, head_dim],
                    "total_bytes": total_bytes,
                    "bandwidth_gbps": calc_bandwidth_gbps(total_bytes, med_ms),
                    "gflops": calc_gflops(total_flops, med_ms),
                    "primary_metric": "bandwidth_gbps",
                    **stats,
                }
            )

    return results


def bench_silu_and_mul(
    dtypes: Sequence[torch.dtype],
    *,
    warmup: int = 5,
    iters: int = 30,
) -> List[Dict[str, Any]]:
    from minisgl.layers.activation import silu_and_mul

    ops_status = get_cpu_ops_status(reload_config=False)
    impl_label = "cpp" if "silu_and_mul" in ops_status["enabled_cpp_ops"] else "torch"

    results: List[Dict[str, Any]] = []
    for dtype in dtypes:
        dt_name = dtype_name(dtype)
        itemsize = torch.empty((), dtype=dtype).element_size()
        gen = torch.Generator().manual_seed(2004)

        for n in (1, 8, 512):
            d_in = 11008  # gate+up concatenated [N, 2*5504] -> output [N, 5504]
            x = torch.randn((n, d_in), generator=gen, dtype=dtype)
            stats = benchmark_fn(lambda: silu_and_mul(x), warmup=warmup, iters=iters)
            # Read [N, d_in] + write [N, d_in/2]
            total_bytes = int(1.5 * n * d_in) * itemsize
            total_flops = 5 * n * (d_in // 2)
            med_ms = float(stats["median_ms"])
            results.append(
                {
                    "op": "silu_and_mul",
                    "case": f"silu_and_mul_{n}x{d_in}",
                    "category": "activation",
                    "dtype": dt_name,
                    "impl": impl_label,
                    "shape": [n, d_in],
                    "total_bytes": total_bytes,
                    "bandwidth_gbps": calc_bandwidth_gbps(total_bytes, med_ms),
                    "gflops": calc_gflops(total_flops, med_ms),
                    "primary_metric": "bandwidth_gbps",
                    **stats,
                }
            )

    return results


def bench_store_kv(
    dtypes: Sequence[torch.dtype],
    *,
    warmup: int = 5,
    iters: int = 30,
) -> List[Dict[str, Any]]:
    import minisgl.distributed.info as dist_info
    from minisgl.kvcache.mha_pool import MHAKVCache

    old_tp = dist_info._TP_INFO
    if old_tp is None:
        dist_info.set_tp_info(rank=0, size=1)

    ops_status = get_cpu_ops_status(reload_config=False)
    impl_label = "cpp" if "store_kv" in ops_status["enabled_cpp_ops"] else "torch"

    h_q, h_kv, head_dim = 16, 4, 128
    qo_dim, kv_dim = h_q * head_dim, h_kv * head_dim
    page_size, num_pages = 16, 256
    total_slots = page_size * num_pages

    results: List[Dict[str, Any]] = []
    try:
        for dtype in dtypes:
            dt_name = dtype_name(dtype)
            itemsize = torch.empty((), dtype=dtype).element_size()
            gen = torch.Generator().manual_seed(2005)
            pool = MHAKVCache(
                num_kv_heads=h_kv,
                num_layers=1,
                head_dim=head_dim,
                num_pages=num_pages,
                page_size=page_size,
                dtype=dtype,
                device=torch.device("cpu"),
            )
            pool.k_cache(0).zero_()
            pool.v_cache(0).zero_()

            for n, tag in ((1, "decode_n1"), (8, "decode_n8"), (512, "prefill_n512")):
                qkv = torch.randn((n, qo_dim + 2 * kv_dim), generator=gen, dtype=dtype)
                _, k, v = qkv.split([qo_dim, kv_dim, kv_dim], dim=-1)
                out_loc = torch.randperm(total_slots, generator=gen, dtype=torch.int32)[:n]

                stats = benchmark_fn(
                    lambda: pool.store_kv(k, v, out_loc, layer_id=0),
                    warmup=warmup,
                    iters=iters,
                )
                # Read k,v + write k_cache,v_cache + read out_loc
                total_bytes = 4 * n * kv_dim * itemsize + n * 4
                med_ms = float(stats["median_ms"])
                results.append(
                    {
                        "op": "store_kv",
                        "case": f"store_kv_{tag}_hkv{h_kv}_d{head_dim}",
                        "category": "decode" if n <= 8 else "prefill",
                        "dtype": dt_name,
                        "impl": impl_label,
                        "shape": [n, h_kv, head_dim],
                        "total_bytes": total_bytes,
                        "bandwidth_gbps": calc_bandwidth_gbps(total_bytes, med_ms),
                        "gflops": 0.0,
                        "primary_metric": "bandwidth_gbps",
                        **stats,
                    }
                )
    finally:
        if old_tp is None:
            dist_info._TP_INFO = None

    return results


def run_ops_benchmarks(
    *,
    dtypes: Sequence[torch.dtype],
    only: Sequence[str] | None = None,
    page_sizes: Sequence[int] = (1, 16),
    warmup: int = 5,
    iters: int = 25,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    selected = set(ALL_CPU_OP_NAMES) if not only else set(only)
    unknown = selected - set(ALL_CPU_OP_NAMES)
    if unknown:
        raise ValueError(f"Unknown operator names: {sorted(unknown)}. Valid: {ALL_CPU_OP_NAMES}")

    all_results: List[Dict[str, Any]] = []
    runners = [
        ("paged_attention", lambda: bench_paged_attention(dtypes, page_sizes=page_sizes, warmup=warmup, iters=iters)),
        ("rmsnorm", lambda: bench_rmsnorm(dtypes, warmup=warmup, iters=iters)),
        ("fused_add_rmsnorm", lambda: bench_fused_add_rmsnorm(dtypes, warmup=warmup, iters=iters)),
        ("rope", lambda: bench_rope(dtypes, warmup=warmup, iters=iters)),
        ("silu_and_mul", lambda: bench_silu_and_mul(dtypes, warmup=warmup, iters=iters)),
        ("store_kv", lambda: bench_store_kv(dtypes, warmup=warmup, iters=iters)),
    ]

    for op_name, runner in runners:
        if op_name not in selected:
            continue
        if verbose:
            print(f"[bench_ops] Running {op_name} ({', '.join(dtype_name(d) for d in dtypes)})...")
        res = runner()
        all_results.extend(res)

    if verbose:
        print_ops_summary(all_results)
    return all_results


def print_ops_summary(results: Sequence[Dict[str, Any]]) -> None:
    print("\n=== Single-Operator Micro-Benchmark Summary ===")
    header = (
        f"{'Op':<18} {'Case':<38} {'Dtype':<8} {'Impl':<6} "
        f"{'Med(ms)':>9} {'Mean(ms)':>9} {'P95(ms)':>9} {'BW(GB/s)':>9} {'GFLOPS':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['op']:<18} {r['case']:<38} {r['dtype']:<8} {r['impl']:<6} "
            f"{r['median_ms']:>9.3f} {r['mean_ms']:>9.3f} {r['p95_ms']:>9.3f} "
            f"{r.get('bandwidth_gbps', 0.0):>9.2f} {r.get('gflops', 0.0):>9.2f}"
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="mini-sglang CPU single-operator micro-benchmarks")
    parser.add_argument("--ops", type=str, default=None, help="Override MINISGL_CPU_CPP_OPS (auto/none/comma list)")
    parser.add_argument("--dtypes", type=str, default="float32,bfloat16", help="Comma-separated dtypes")
    parser.add_argument("--only", type=str, default=None, help="Comma-separated subset of op categories")
    parser.add_argument("--page-sizes", type=str, default="1,16", help="Comma-separated page sizes for paged_attention")
    parser.add_argument("--threads", type=int, default=32, help="PyTorch intra-op CPU threads")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations")
    parser.add_argument("--iters", type=int, default=25, help="Minimum timed iterations")
    parser.add_argument("--output", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    ops_status = configure_cpu_ops(args.ops)
    actual_threads = configure_threads(args.threads)
    env_meta = collect_env_metadata(threads=actual_threads)
    print_numa_hint(actual_threads, env_meta["cpu"])
    print(f"[bench_ops] threads={actual_threads}, cpu_ops={ops_status}")

    dtypes = parse_dtypes(args.dtypes)
    only = [x.strip() for x in args.only.split(",") if x.strip()] if args.only else None
    page_sizes = [int(x.strip()) for x in args.page_sizes.split(",") if x.strip()]

    results = run_ops_benchmarks(
        dtypes=dtypes,
        only=only,
        page_sizes=page_sizes,
        warmup=args.warmup,
        iters=args.iters,
        verbose=True,
    )
    if args.output:
        payload = {"metadata": env_meta, "ops": results}
        out_path = save_json(args.output, payload)
        print(f"[bench_ops] Saved results to {out_path}")


if __name__ == "__main__":
    main()
