from __future__ import annotations

import functools
import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


def _ensure_zixia_imported() -> Any | None:
    import torch

    zixia = getattr(torch, "zixia", None)
    if zixia is not None:
        return zixia

    # On shared CMODEL servers, libvsiGPGPU.so writes temporary .spv/.so files into TMPDIR
    # (defaulting to /tmp). Use a private per-user temp directory when TMPDIR is unset to
    # prevent filename/permission collisions with other users' stale cache files in /tmp.
    if os.environ.get("PLATFORM_TYPE", "").upper() == "CMODEL" and not os.environ.get("TMPDIR"):
        cmodel_tmp = os.path.join(os.path.expanduser("~"), ".cache", "zixia_cmodel_tmp")
        try:
            os.makedirs(cmodel_tmp, exist_ok=True)
            os.environ["TMPDIR"] = cmodel_tmp
        except OSError:
            pass

    try:
        import torch_zixia  # noqa: F401
    except ImportError:
        return None
    return getattr(torch, "zixia", None)


@contextmanager
def torch_dtype(dtype: torch.dtype):
    import torch  # real import when used

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old_dtype)


def is_zixia_available() -> bool:
    zixia = _ensure_zixia_imported()
    return zixia is not None and bool(zixia.is_available())


def get_device_module(device: torch.device | str) -> Any | None:
    import torch

    dev_type = device.split(":")[0] if isinstance(device, str) else device.type
    if dev_type == "cuda":
        return torch.cuda
    if dev_type == "zixia":
        return _ensure_zixia_imported()
    return None


def device_synchronize(device: torch.device) -> None:
    dev_mod = get_device_module(device)
    if dev_mod is not None:
        dev_mod.synchronize(device)


def device_empty_cache(device: torch.device) -> None:
    dev_mod = get_device_module(device)
    if dev_mod is not None and hasattr(dev_mod, "empty_cache"):
        dev_mod.empty_cache()


def device_reset_peak_memory_stats(device: torch.device) -> None:
    dev_mod = get_device_module(device)
    if dev_mod is not None and hasattr(dev_mod, "reset_peak_memory_stats"):
        dev_mod.reset_peak_memory_stats(device)


def should_pin_memory(device: torch.device) -> bool:
    # Phase 1 keeps pinned host staging enabled only on CUDA; Zixia uses safe
    # synchronous copies to avoid PrivateUse1 pin_memory mismatches on USE_CUDA=0 builds.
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
