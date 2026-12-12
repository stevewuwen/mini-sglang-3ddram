from __future__ import annotations

import functools
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@contextmanager
def torch_dtype(dtype: torch.dtype):
    import torch  # real import when used

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old_dtype)


def should_pin_memory(device: torch.device) -> bool:
    return device.type == "cuda"


def copy_to_device(src: torch.Tensor, dst: torch.Tensor) -> None:
    if should_pin_memory(dst.device):
        dst.copy_(src.pin_memory(), non_blocking=True)
    else:
        dst.copy_(src)


def nvtx_annotate(name: str, layer_id_field: str | None = None):
    try:
        import torch

        has_nvtx = torch.cuda.is_available() and hasattr(torch.cuda, "nvtx")
        nvtx = torch.cuda.nvtx if has_nvtx else None
    except Exception:
        nvtx = None

    def decorator(fn):
        if nvtx is None:
            return fn

        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            display_name = name
            if layer_id_field and hasattr(self, layer_id_field):
                display_name = name.format(getattr(self, layer_id_field))
            with nvtx.range(display_name):
                return fn(self, *args, **kwargs)

        return wrapper

    return decorator
