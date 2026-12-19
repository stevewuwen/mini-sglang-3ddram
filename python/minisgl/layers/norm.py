from __future__ import annotations

import functools
from typing import Tuple

import torch

from .base import BaseOP


@functools.cache
def _get_flashinfer_rmsnorm():
    from flashinfer import rmsnorm

    return rmsnorm


@functools.cache
def _get_flashinfer_fused_add_rmsnorm():
    from flashinfer import fused_add_rmsnorm

    return fused_add_rmsnorm


def _rmsnorm_cpu(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """纯 PyTorch CPU 版 RMSNorm（留给开发者手动实现）。

    数学公式：
        RMS(x) = sqrt(mean(x^2, dim=-1, keepdim=True) + eps)
        y = (x / RMS(x)) * weight
      （等价写法：y = x * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps) * weight）

    输入 / 输出形状说明：
        - `x`: 支持 2D `[N, D]`（如 DecoderLayer 隐状态）和 3D `[N, H, D]`（如 Qwen3 的 QK-Norm，
          且可能是 `qkv.split` 切出来的**非连续视图**）。
        - `weight`: 1D `[D]`，沿最后一维广播相乘。
        - 返回值与 `x` 同 shape、同 dtype。

    `out` 与 in-place 语义：
        - 当 `out is None` 时：分配并返回新张量，不得修改 `x`。
        - 当 `out is not None`（特别是 `out is x`，对应 `RMSNorm.forward_inplace`）时：
          必须将结果原地写回 `out`（例如 `out.copy_(res)`），并返回 `out`。
          注意：对于 Qwen3 QK-Norm，`x` 是 `qkv` 底层大张量的非连续切片，原地 `copy_` 才能
          确保底层 `qkv` 张量被真正更新。

    数值稳定性提示（float32 累加）：
        - 当 `x` 为 `bfloat16` / `float16` 时，直接平方和求均值容易出现精度损失或溢出；
          应先将 `x`（以及 `weight`）转为 `torch.float32` 计算平方均值、`rsqrt` 与缩放乘法，
          最后再 `.to(x.dtype)` 转回原始 dtype。
    """
    x_f = x.float()
    rms_inv = torch.rsqrt((x_f * x_f).mean(dim=-1, keepdim=True) + eps)
    t = (x_f * rms_inv * weight.float()).to(dtype=x.dtype)
    if out is not None:
        out.copy_(t)
        return out
    return t


def _fused_add_rmsnorm_cpu(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    """纯 PyTorch CPU 版 Fused Add + RMSNorm（留给开发者手动实现）。

    数学公式：
        h = residual + x
        residual <- h              （原地更新 residual）
        x <- RMSNorm(h, weight, eps)（原地更新 x）

    输入形状说明：
        - `x`: 形状通常为 `[N, D]`（当前子层输出，如 attention 或 MLP 的输出）。
        - `residual`: 与 `x` 同 shape、同 dtype 的残差流张量。
        - `weight`: 1D `[D]`。

    in-place 语义（非常关键！）：
        - `residual` 必须被**原地**更新为 `residual + x`；
        - `x` 必须被**原地**更新为对更新后的 `residual` 做 RMSNorm 的结果；
        - 函数返回 `None`，外层 `RMSNormFused.forward` 会直接返回 `(x, residual)`。
        - 实现提示：可先在 `float32` 下计算 `h = residual.float() + x.float()`，再原地写回
          `residual.copy_(h.to(residual.dtype))`，并对 `h`（或更新后的 `residual`）执行
          RMSNorm 后原地写回 `x`（也可以直接复用 `_rmsnorm_cpu(..., out=x)`）。

    数值稳定性提示（float32 计算）：
        - 在 `bfloat16` / `float16` 下，建议在 `float32` 中完成加法和 RMSNorm 计算后再转回
          原 dtype 写回，避免低精度累加带来的数值误差。
    """
    h_f = x.float() + residual.float()
    weight = weight.float()
    residual.copy_((h_f).to(residual.dtype))
    x.copy_((h_f * torch.rsqrt((h_f * h_f).mean(dim=-1, keepdim=True) + eps) * weight).to(x.dtype))


def _get_zixia_rmsnorm(x: torch.Tensor):
    if x.device.type == "zixia" and x.dtype in (torch.float16, torch.bfloat16):
        zixia_ops = getattr(torch.ops, "zixia", None)
        if zixia_ops is not None:
            return getattr(zixia_ops, "rms_norm", None)
    return None


def _rmsnorm_zixia(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    zixia_rms = _get_zixia_rmsnorm(x)
    if zixia_rms is None:
        return _rmsnorm_cpu(x, weight, eps, out=out)
    # zxcompute 988fcbbe+ rms_norm handles contiguous & non-contiguous 2D/3D views directly
    # via Async DMA + VIP SRAM, avoiding slow D2D copy_() calls.
    w_in = weight if weight.is_contiguous() else weight.contiguous()
    res = zixia_rms(x, w_in, eps)
    if out is not None:
        out.copy_(res)
        return out
    return res


class RMSNorm(BaseOP):
    def __init__(self, size: int, eps: float) -> None:
        self.eps = eps
        self.weight = torch.empty(size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type == "zixia":
            return _rmsnorm_zixia(x, self.weight, self.eps)
        if not x.is_cuda:
            return _rmsnorm_cpu(x, self.weight, self.eps)
        return _get_flashinfer_rmsnorm()(x, self.weight, self.eps)

    def forward_inplace(self, x: torch.Tensor) -> None:
        if x.device.type == "zixia":
            _rmsnorm_zixia(x, self.weight, self.eps, out=x)
            return
        if not x.is_cuda:
            _rmsnorm_cpu(x, self.weight, self.eps, out=x)
            return
        _get_flashinfer_rmsnorm()(x, self.weight, self.eps, out=x)


class RMSNormFused(BaseOP):
    def __init__(self, size: int, eps: float) -> None:
        self.eps = eps
        self.weight = torch.empty(size)

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.device.type == "zixia" and _get_zixia_rmsnorm(x) is not None:
            if residual is None:
                return _rmsnorm_zixia(x, self.weight, self.eps), x
            # Phase-Adaptive No-L2 Fusion Dispatch (empirical Async-DMA vs CC crossover law):
            # - Small M*N (decode): Triton FusedAddRMSNorm eliminates intermediate DRAM pass
            #   and saves ~1.32x HW cycles / ~3.53x wall time.
            # - Large M*N (prefill): add + native Async-DMA rms_norm preserves VIP SRAM +
            #   Async DMA bandwidth, avoiding ~4.72x cycle degradation from CC-direct Triton.
            from minisgl.utils import (
                get_zixia_topology,
                zixia_add_rmsnorm_threshold,
                zixia_triton_fusion_enabled,
            )

            if (
                x.dtype == torch.float16
                and x.ndim == 2
                and x.shape[1] <= 8192
                and zixia_triton_fusion_enabled()
                and get_zixia_topology().has_triton
                and x.numel() <= zixia_add_rmsnorm_threshold()
            ):
                from minisgl.kernel.triton.zixia_fused import triton_fused_add_rmsnorm

                return triton_fused_add_rmsnorm(x, residual, self.weight, self.eps)

            # Return freshly produced (normed_h, h) without residual.copy_(h) or x.copy_(res),
            # completely eliminating hal.cpp:8302 contiguous D2D copy_() (0.60 MB/s MMIO cliff).
            h = x + residual
            return _rmsnorm_zixia(h, self.weight, self.eps), h

        if not x.is_cuda:
            if residual is None:
                return _rmsnorm_cpu(x, self.weight, self.eps), x
            _fused_add_rmsnorm_cpu(x, residual, self.weight, self.eps)
            return x, residual

        if residual is None:
            return _get_flashinfer_rmsnorm()(x, self.weight, self.eps), x
        _get_flashinfer_fused_add_rmsnorm()(x, residual, self.weight, self.eps)
        return x, residual
