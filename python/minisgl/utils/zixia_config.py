from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from .logger import init_logger

if TYPE_CHECKING:
    from minisgl.layers.base import BaseOP

logger = init_logger(__name__)

# Hardware PNM per-MP bank alignment requirement in zxcompute (paged_attention.cu:91)
ZIXIA_PNM_ALIGN_BYTES: int = 2 * 1024 * 1024
ZIXIA_SUPPORTED_PAGE_SIZES: tuple[int, ...] = (8, 16, 32, 64, 128, 256)
ZIXIA_DEFAULT_ADD_RMSNORM_THRESHOLD: int = 65536


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def zixia_trsp1_enabled() -> bool:
    """Whether Zixia linear weights should be pre-converted to trsp1 layout."""
    return _parse_bool_env("MINISGL_ZIXIA_TRSP1", True)


def zixia_pnm_enabled(mp_dim: int | None = None) -> bool:
    """Whether Zixia multi-MP PNM weight/KV placement is enabled.

    MINISGL_ZIXIA_PNM:
      - 'auto' (default): enabled iff mp_dim > 1 and pnm_alloc is available.
      - '0'/'false': force disabled.
      - '1'/'true': enabled when mp_dim > 1 (ignored on single-MP hardware).
    """
    if mp_dim is None:
        mp_dim = get_zixia_topology().mp_dim
    if mp_dim <= 1:
        return False
    raw = os.environ.get("MINISGL_ZIXIA_PNM", "auto").strip().lower()
    if raw in ("", "auto"):
        return get_zixia_topology().pnm_supported
    return raw not in ("0", "false", "no", "off") and get_zixia_topology().pnm_supported


def zixia_triton_fusion_enabled() -> bool:
    """Whether No-L2 Triton fused kernels (RoPE+StoreKV, SiLU+Mul, Add+RMSNorm) are enabled."""
    return _parse_bool_env("MINISGL_ZIXIA_TRITON_FUSION", True)


def zixia_add_rmsnorm_threshold() -> int:
    """Element-count (M * N) crossover threshold for Phase-Adaptive FusedAddRMSNorm.

    When M * N <= threshold (decode / small-batch), dispatch to Triton FusedAddRMSNorm.
    When M * N > threshold (prefill / large-batch), dispatch to add + native Async-DMA rms_norm.
    """
    raw = os.environ.get("MINISGL_ZIXIA_ADD_RMSNORM_THRESHOLD", "").strip()
    if not raw:
        return ZIXIA_DEFAULT_ADD_RMSNORM_THRESHOLD
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning_rank0(
            f"Invalid MINISGL_ZIXIA_ADD_RMSNORM_THRESHOLD={raw!r}, "
            f"falling back to {ZIXIA_DEFAULT_ADD_RMSNORM_THRESHOLD}"
        )
        return ZIXIA_DEFAULT_ADD_RMSNORM_THRESHOLD


def zixia_default_page_size() -> int:
    """Default DMA-aware page size on Zixia when EngineConfig.page_size == 1."""
    raw = os.environ.get("MINISGL_ZIXIA_PAGE_SIZE", "").strip()
    if not raw:
        return 64
    try:
        ps = int(raw)
        if ps in ZIXIA_SUPPORTED_PAGE_SIZES:
            return ps
    except ValueError:
        pass
    logger.warning_rank0(
        f"Invalid MINISGL_ZIXIA_PAGE_SIZE={raw!r} (expected one of {ZIXIA_SUPPORTED_PAGE_SIZES}), "
        "falling back to 64"
    )
    return 64


@dataclass(frozen=True)
class ZixiaTopology:
    """Runtime capability & multi-MP topology probe for Zixia accelerators."""

    mp_dim: int
    has_matmul_weight_cvt: bool
    has_weight_layout_flags: bool
    has_pnm_alloc: bool
    has_set_weight_layout: bool
    has_flash_attn: bool
    has_flash_attn_varlen_func: bool
    has_flash_attn_varlen_forward: bool
    has_rms_norm: bool
    has_triton: bool

    @property
    def pnm_supported(self) -> bool:
        return self.mp_dim > 1 and self.has_pnm_alloc


@functools.cache
def get_zixia_topology() -> ZixiaTopology:
    """Probe Zixia hardware topology and registered custom operators once."""
    zixia_ops = getattr(torch.ops, "zixia", None)

    def _has_op(name: str) -> bool:
        return zixia_ops is not None and hasattr(zixia_ops, name)

    mp_dim = 1
    if _has_op("get_mp_dim"):
        try:
            probed = int(zixia_ops.get_mp_dim())
            if probed >= 1:
                mp_dim = probed
        except Exception:
            mp_dim = 1

    has_triton = False
    try:
        import triton  # noqa: F401

        has_triton = True
    except ImportError:
        has_triton = False

    return ZixiaTopology(
        mp_dim=mp_dim,
        has_matmul_weight_cvt=_has_op("matmul_weight_cvt"),
        has_weight_layout_flags=_has_op("weight_layout_flags"),
        has_pnm_alloc=_has_op("pnm_alloc"),
        has_set_weight_layout=_has_op("set_weight_layout"),
        has_flash_attn=_has_op("flash_attn"),
        has_flash_attn_varlen_func=_has_op("flash_attn_varlen_func"),
        has_flash_attn_varlen_forward=_has_op("flash_attn_varlen_forward"),
        has_rms_norm=_has_op("rms_norm"),
        has_triton=has_triton,
    )


def reset_zixia_topology_cache() -> None:
    """Clear cached topology probe (for unit tests / mock multi-MP testing)."""
    get_zixia_topology.cache_clear()


def get_zixia_weight_layout_flags(weight: torch.Tensor) -> tuple[bool, bool]:
    """Query (trsp1, pnm) metadata flags attached to a Zixia weight tensor."""
    if weight.device.type != "zixia":
        return False, False
    zixia_ops = getattr(torch.ops, "zixia", None)
    fn = getattr(zixia_ops, "weight_layout_flags", None) if zixia_ops is not None else None
    if fn is None:
        return False, False
    try:
        flags = fn(weight)
        return bool(flags[0]), bool(flags[1])
    except Exception:
        return False, False


def convert_zixia_linear_weight(
    weight: torch.Tensor,
    *,
    enable_trsp1: bool | None = None,
    enable_pnm: bool | None = None,
) -> tuple[torch.Tensor, bool, bool]:
    """Convert a 2D [N, K] linear weight tensor to Zixia trsp1 / multi-MP pnm layout.

    Returns (converted_weight, applied_trsp1, applied_pnm).
    Preserves the original tensor if unsupported or constraints (K % 16 == 0, N % mp_dim == 0)
    are not met.
    """
    if (
        weight.device.type != "zixia"
        or weight.ndim != 2
        or weight.dtype not in (torch.float16, torch.bfloat16)
    ):
        return weight, False, False

    topo = get_zixia_topology()
    if not topo.has_matmul_weight_cvt:
        return weight, False, False

    want_trsp1 = zixia_trsp1_enabled() if enable_trsp1 is None else enable_trsp1
    want_pnm = zixia_pnm_enabled(topo.mp_dim) if enable_pnm is None else (enable_pnm and topo.pnm_supported)

    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    use_trsp1 = bool(want_trsp1 and in_features % 16 == 0)
    use_pnm = bool(want_pnm and topo.mp_dim > 1 and out_features % topo.mp_dim == 0)
    if not use_trsp1 and not use_pnm:
        return weight, False, False

    # Avoid double-converting an already converted weight tensor.
    already_trsp1, already_pnm = get_zixia_weight_layout_flags(weight)
    if already_trsp1 or already_pnm:
        return weight, already_trsp1, already_pnm

    cvt_fn = torch.ops.zixia.matmul_weight_cvt
    converted = cvt_fn(weight.contiguous(), False, use_trsp1, use_pnm)
    return converted, use_trsp1, use_pnm


def prepare_model_weights_for_zixia(
    model: BaseOP,
    *,
    enable_trsp1: bool | None = None,
    enable_pnm: bool | None = None,
) -> int:
    """Walk a BaseOP model tree and pre-convert linear weights for Zixia TC matmul.

    Important edge case: when ParallelLMHead shares weights with VocabParallelEmbedding
    (`tied_embedding is not None`), we MUST NOT overwrite `embed_tokens.weight` in-place
    because `F.embedding` expects row-major layout; instead we attach a converted shadow
    tensor to `lm_head._trsp1_weight`.
    """
    from minisgl.layers.base import BaseOP as _BaseOP
    from minisgl.layers.base import OPList as _OPList
    from minisgl.layers.embedding import ParallelLMHead
    from minisgl.layers.linear import _LinearTPImpl

    topo = get_zixia_topology()
    want_trsp1 = zixia_trsp1_enabled() if enable_trsp1 is None else enable_trsp1
    want_pnm = zixia_pnm_enabled(topo.mp_dim) if enable_pnm is None else (enable_pnm and topo.pnm_supported)
    if not want_trsp1 and not want_pnm:
        logger.info_rank0(
            f"Zixia weight layout conversion disabled (mp_dim={topo.mp_dim}, trsp1=False, pnm=False)"
        )
        return 0

    converted_count = 0
    tied_lm_converted = 0
    visited: set[int] = set()

    def _visit(op: Any) -> None:
        nonlocal converted_count, tied_lm_converted
        if id(op) in visited:
            return
        visited.add(id(op))

        if isinstance(op, _LinearTPImpl):
            new_w, is_trsp1, is_pnm = convert_zixia_linear_weight(
                op.weight, enable_trsp1=want_trsp1, enable_pnm=want_pnm
            )
            if is_trsp1 or is_pnm:
                op.weight = new_w
                op._weight_is_trsp1 = is_trsp1
                op._weight_is_pnm = is_pnm
                converted_count += 1
            return

        if isinstance(op, ParallelLMHead):
            if op.tied_embedding is not None:
                # Keep embed_tokens.weight untouched in row-major for F.embedding;
                # store a separate converted weight for linear_forward in ParallelLMHead.
                new_w, is_trsp1, is_pnm = convert_zixia_linear_weight(
                    op.tied_embedding.weight, enable_trsp1=want_trsp1, enable_pnm=want_pnm
                )
                if is_trsp1 or is_pnm:
                    op._trsp1_weight = new_w
                    op._weight_is_trsp1 = is_trsp1
                    op._weight_is_pnm = is_pnm
                    converted_count += 1
                    tied_lm_converted += 1
            else:
                new_w, is_trsp1, is_pnm = convert_zixia_linear_weight(
                    op.weight, enable_trsp1=want_trsp1, enable_pnm=want_pnm
                )
                if is_trsp1 or is_pnm:
                    op.weight = new_w
                    op._weight_is_trsp1 = is_trsp1
                    op._weight_is_pnm = is_pnm
                    converted_count += 1
            return

        if isinstance(op, _OPList):
            for child in op.op_list:
                _visit(child)
            return

        if isinstance(op, _BaseOP):
            for name, val in op.__dict__.items():
                if name.startswith("_"):
                    continue
                if isinstance(val, _BaseOP):
                    _visit(val)

    _visit(model)
    logger.info_rank0(
        f"Zixia weight layout prepared: converted={converted_count} "
        f"(tied_lm_head_shadow={tied_lm_converted}, mp_dim={topo.mp_dim}, "
        f"trsp1={want_trsp1}, pnm={want_pnm})"
    )
    return converted_count


__all__ = [
    "ZIXIA_PNM_ALIGN_BYTES",
    "ZIXIA_SUPPORTED_PAGE_SIZES",
    "ZIXIA_DEFAULT_ADD_RMSNORM_THRESHOLD",
    "ZixiaTopology",
    "get_zixia_topology",
    "reset_zixia_topology_cache",
    "zixia_trsp1_enabled",
    "zixia_pnm_enabled",
    "zixia_triton_fusion_enabled",
    "zixia_add_rmsnorm_threshold",
    "zixia_default_page_size",
    "get_zixia_weight_layout_flags",
    "convert_zixia_linear_weight",
    "prepare_model_weights_for_zixia",
]
