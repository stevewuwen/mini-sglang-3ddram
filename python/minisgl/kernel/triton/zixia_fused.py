from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_rmsnorm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    y_ptr,
    res_out_ptr,
    sx,
    sr,
    sy,
    sro,
    N: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x = tl.load(x_ptr + row * sx + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(res_ptr + row * sr + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    h_f = x + r
    h_out = h_f.to(tl.float16)
    tl.store(res_out_ptr + row * sro + cols, h_out, mask=mask)

    hf = h_out.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(hf * hf, axis=0) / N + eps)
    y = (hf * rstd * w).to(tl.float16)
    tl.store(y_ptr + row * sy + cols, y, mask=mask)


@triton.jit
def _fused_silu_mul_kernel(
    gu_ptr,
    out_ptr,
    sgu,
    sout,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1)
    offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < D

    g = tl.load(gu_ptr + row * sgu + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + row * sgu + D + offs, mask=mask, other=0.0).to(tl.float32)
    y = (g * tl.sigmoid(g) * u).to(tl.float16)
    tl.store(out_ptr + row * sout + offs, y, mask=mask)


@triton.jit
def _fused_rope_store_kv_5d_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    cs_ptr,
    pos_ptr,
    loc_ptr,
    q_out_ptr,
    k_out_ptr,
    kc_ptr,
    vc_ptr,
    sq_t,
    sq_h,
    sk_t,
    sk_h,
    sv_t,
    sv_h,
    scs,
    sqo_t,
    sqo_h,
    sko_t,
    sko_h,
    skc_mp,
    skc_p,
    skc_off,
    skc_h,
    svc_mp,
    svc_p,
    svc_off,
    svc_h,
    Hq: tl.constexpr,
    Hkv: tl.constexpr,
    HEAD_K_PER_MP: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HD: tl.constexpr,
    WRITE_K_OUT: tl.constexpr,
):
    """Fused NeoX RoPE + direct 5D [mp_dim, num_pages, page_size, head_k_per_mp, D] KV scatter.

    Supports:
      - Separate (q, k, v) pointers with arbitrary row/head strides (zero-copy for both
        split qkv views on Llama and post-QK-Norm contiguous q/k tensors on Qwen3).
      - Both single-MP (mp_dim == 1) and multi-MP Head-Sharded PNM (mp_dim >= 2) with
        arbitrary 2 MiB-aligned `skc_mp` / `svc_mp` strides.
      - Optional `k_out` writeback (`WRITE_K_OUT=True` during prefill so 4D flash_attn
        consumes contiguous rotated K directly; `False` during decode for zero wasted traffic).
    """
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    ho = tl.arange(0, HD)

    if h < Hq:
        pos = tl.load(pos_ptr + t).to(tl.int64)
        src = t * sq_t + h.to(tl.int64) * sq_h
        x1 = tl.load(q_ptr + src + ho).to(tl.float32)
        x2 = tl.load(q_ptr + src + HD + ho).to(tl.float32)
        c = tl.load(cs_ptr + pos * scs + ho).to(tl.float32)
        s = tl.load(cs_ptr + pos * scs + HD + ho).to(tl.float32)
        dst = t * sqo_t + h.to(tl.int64) * sqo_h
        tl.store(q_out_ptr + dst + ho, (x1 * c - x2 * s).to(tl.float16))
        tl.store(q_out_ptr + dst + HD + ho, (x2 * c + x1 * s).to(tl.float16))
    elif h < Hq + Hkv:
        kh = h - Hq
        pos = tl.load(pos_ptr + t).to(tl.int64)
        loc = tl.load(loc_ptr + t).to(tl.int64)
        page_id = loc // PAGE_SIZE
        off = loc % PAGE_SIZE
        mp_id = (kh // HEAD_K_PER_MP).to(tl.int64)
        local_h = (kh % HEAD_K_PER_MP).to(tl.int64)

        src = t * sk_t + kh.to(tl.int64) * sk_h
        x1 = tl.load(k_ptr + src + ho).to(tl.float32)
        x2 = tl.load(k_ptr + src + HD + ho).to(tl.float32)
        c = tl.load(cs_ptr + pos * scs + ho).to(tl.float32)
        s = tl.load(cs_ptr + pos * scs + HD + ho).to(tl.float32)
        r1 = (x1 * c - x2 * s).to(tl.float16)
        r2 = (x2 * c + x1 * s).to(tl.float16)

        dst_k = mp_id * skc_mp + page_id * skc_p + off * skc_off + local_h * skc_h
        tl.store(kc_ptr + dst_k + ho, r1)
        tl.store(kc_ptr + dst_k + HD + ho, r2)

        if WRITE_K_OUT:
            dst_ko = t * sko_t + kh.to(tl.int64) * sko_h
            tl.store(k_out_ptr + dst_ko + ho, r1)
            tl.store(k_out_ptr + dst_ko + HD + ho, r2)
    else:
        vh = h - Hq - Hkv
        loc = tl.load(loc_ptr + t).to(tl.int64)
        page_id = loc // PAGE_SIZE
        off = loc % PAGE_SIZE
        mp_id = (vh // HEAD_K_PER_MP).to(tl.int64)
        local_h = (vh % HEAD_K_PER_MP).to(tl.int64)

        src = t * sv_t + vh.to(tl.int64) * sv_h
        dst_v = mp_id * svc_mp + page_id * svc_p + off * svc_off + local_h * svc_h
        tl.store(vc_ptr + dst_v + ho, tl.load(v_ptr + src + ho))
        tl.store(vc_ptr + dst_v + HD + ho, tl.load(v_ptr + src + HD + ho))


def triton_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """No-L2 fused Add + RMSNorm on Zixia (FP16), returning (normed_h, h) with zero copy_()."""
    assert x.ndim == 2 and residual.shape == x.shape
    M, N = x.shape
    if M == 0:
        return torch.empty_like(x), torch.empty_like(residual)

    x_in = x if x.stride(-1) == 1 else x.contiguous()
    r_in = residual if residual.stride(-1) == 1 else residual.contiguous()
    w_in = weight if weight.is_contiguous() else weight.contiguous()

    y_out = torch.empty((M, N), dtype=x_in.dtype, device=x_in.device)
    r_out = torch.empty((M, N), dtype=r_in.dtype, device=r_in.device)

    block_n = triton.next_power_of_2(N)
    # Zixia warp_size=64; use 2 warps for small N (<=256), 4 warps for larger hidden dims.
    num_warps = 2 if block_n <= 256 else 4

    _fused_add_rmsnorm_kernel[(M,)](
        x_in,
        r_in,
        w_in,
        y_out,
        r_out,
        x_in.stride(0),
        r_in.stride(0),
        y_out.stride(0),
        r_out.stride(0),
        N=N,
        eps=eps,
        BLOCK_N=block_n,
        num_warps=num_warps,
    )
    return y_out, r_out


def triton_silu_and_mul(
    x: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """No-L2 fused SiLU(gate) * up on Zixia (FP16)."""
    orig_shape = x.shape
    two_d = orig_shape[-1]
    assert two_d % 2 == 0
    D = two_d // 2

    x_2d = x.reshape(-1, two_d)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    M = x_2d.shape[0]

    out_shape = (*orig_shape[:-1], D)
    if out is None:
        out = torch.empty(out_shape, dtype=x_2d.dtype, device=x_2d.device)
    out_2d = out.reshape(-1, D)
    assert out_2d.stride(-1) == 1

    if M == 0:
        return out

    block_d = 256 if D >= 256 else triton.next_power_of_2(max(64, D))
    num_warps = 4 if block_d >= 256 else 2
    grid = (M, triton.cdiv(D, block_d))

    _fused_silu_mul_kernel[grid](
        x_2d,
        out_2d,
        x_2d.stride(0),
        out_2d.stride(0),
        D=D,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out


def triton_fused_rope_and_store_kv_5d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    out_loc: torch.Tensor,
    k_cache_5d: torch.Tensor,
    v_cache_5d: torch.Tensor,
    page_size: int,
    *,
    return_k_rot: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused NeoX RoPE on (Q, K) + direct 5D [mp_dim, P, ps, head_k_per_mp, D] KV store.

    Accepts `q` of shape [T, H_q, D] or [T, H_q * D], `k`/`v` of shape [T, H_kv, D] or
    [T, H_kv * D] (contiguous or split views with last stride == 1).
    Returns `(q_rot [T, H_q, D], k_rot_or_k [T, H_kv, D])`.
    """
    mp_dim, _num_pages, cache_ps, head_k_per_mp, head_dim = k_cache_5d.shape
    assert cache_ps == page_size, f"KV cache page_size ({cache_ps}) != page_size ({page_size})"
    num_kv_heads = mp_dim * head_k_per_mp

    q_3d = q.view(-1, q.shape[-1] // head_dim, head_dim) if q.ndim == 2 else q
    k_3d = k.view(-1, num_kv_heads, head_dim) if k.ndim == 2 else k
    v_3d = v.view(-1, num_kv_heads, head_dim) if v.ndim == 2 else v

    if q_3d.stride(-1) != 1:
        q_3d = q_3d.contiguous()
    if k_3d.stride(-1) != 1:
        k_3d = k_3d.contiguous()
    if v_3d.stride(-1) != 1:
        v_3d = v_3d.contiguous()

    num_tokens, num_qo_heads, _ = q_3d.shape
    q_out = torch.empty((num_tokens, num_qo_heads, head_dim), dtype=q_3d.dtype, device=q_3d.device)
    k_out = (
        torch.empty((num_tokens, num_kv_heads, head_dim), dtype=k_3d.dtype, device=k_3d.device)
        if return_k_rot
        else k_3d
    )

    if num_tokens == 0:
        return q_out, k_out

    cs = cos_sin_cache if cos_sin_cache.is_contiguous() else cos_sin_cache.contiguous()
    pos_in = positions if positions.is_contiguous() else positions.contiguous()
    loc_in = out_loc if out_loc.is_contiguous() else out_loc.contiguous()

    half_dim = head_dim // 2
    assert (half_dim & (half_dim - 1)) == 0, f"half_dim ({half_dim}) must be a power of 2"
    num_warps = 2 if half_dim <= 64 else 4

    grid = (num_tokens, num_qo_heads + 2 * num_kv_heads)
    _fused_rope_store_kv_5d_kernel[grid](
        q_3d,
        k_3d,
        v_3d,
        cs,
        pos_in,
        loc_in,
        q_out,
        k_out,
        k_cache_5d,
        v_cache_5d,
        q_3d.stride(0),
        q_3d.stride(1),
        k_3d.stride(0),
        k_3d.stride(1),
        v_3d.stride(0),
        v_3d.stride(1),
        cs.stride(0),
        q_out.stride(0),
        q_out.stride(1),
        k_out.stride(0),
        k_out.stride(1),
        k_cache_5d.stride(0),
        k_cache_5d.stride(1),
        k_cache_5d.stride(2),
        k_cache_5d.stride(3),
        v_cache_5d.stride(0),
        v_cache_5d.stride(1),
        v_cache_5d.stride(2),
        v_cache_5d.stride(3),
        Hq=num_qo_heads,
        Hkv=num_kv_heads,
        HEAD_K_PER_MP=head_k_per_mp,
        PAGE_SIZE=page_size,
        HD=half_dim,
        WRITE_K_OUT=return_k_rot,
        num_warps=num_warps,
    )
    return q_out, k_out


__all__ = [
    "triton_fused_add_rmsnorm",
    "triton_silu_and_mul",
    "triton_fused_rope_and_store_kv_5d",
]
