from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def silu_and_mul(x: torch.Tensor, out: torch.Tensor | None = None):
    if not x.is_cuda:
        import torch.nn.functional as F

        gate, up = x.chunk(2, dim=-1)
        res = F.silu(gate) * up
        if out is not None:
            out.copy_(res)
            return out
        return res

    from flashinfer import silu_and_mul

    return silu_and_mul(x, out=out)


def gelu_and_mul(x: torch.Tensor, out: torch.Tensor | None = None):
    if not x.is_cuda:
        import torch.nn.functional as F

        gate, up = x.chunk(2, dim=-1)
        res = F.gelu(gate, approximate="tanh") * up
        if out is not None:
            out.copy_(res)
            return out
        return res

    from flashinfer import gelu_and_mul

    return gelu_and_mul(x, out=out)


__all__ = ["silu_and_mul", "gelu_and_mul"]
