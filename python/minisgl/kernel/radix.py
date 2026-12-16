from __future__ import annotations

import functools
import os
from typing import TYPE_CHECKING

import torch
from minisgl.utils import init_logger

from .utils import load_aot

if TYPE_CHECKING:
    from tvm_ffi import Module

logger = init_logger(__name__)


@functools.cache
def _load_radix_module() -> Module | None:
    try:
        return load_aot("radix", cpp_files=["radix.cpp"])
    except (ImportError, OSError, RuntimeError) as exc:
        logger.warning_rank0(
            f"tvm_ffi radix extension unavailable ({exc}); falling back to pure-PyTorch fast_compare_key."
        )
        return None


def _fast_compare_key_torch(x: torch.Tensor, y: torch.Tensor) -> int:
    if (
        x.ndim != 1
        or y.ndim != 1
        or not x.is_cpu
        or not y.is_cpu
        or x.dtype not in (torch.int32, torch.int64)
        or x.dtype != y.dtype
    ):
        raise ValueError("Both tensors must be 1D CPU int32/int64 tensors with matching dtype.")
    common_len = min(int(x.shape[0]), int(y.shape[0]))
    if common_len == 0:
        return 0
    diff = x[:common_len].ne(y[:common_len])
    if not bool(diff.any()):
        return common_len
    return int(torch.argmax(diff.to(torch.uint8)).item())


def fast_compare_key(x: torch.Tensor, y: torch.Tensor) -> int:
    # compare 2 1-D int cpu tensors for equality
    if os.environ.get("MINISGL_DISABLE_TVM_FFI", "0") == "1":
        return _fast_compare_key_torch(x, y)
    module = _load_radix_module()
    if module is None:
        return _fast_compare_key_torch(x, y)
    return int(module.fast_compare_key(x, y))
