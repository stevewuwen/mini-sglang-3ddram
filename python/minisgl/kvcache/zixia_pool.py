from __future__ import annotations

from typing import List

import torch
from minisgl.distributed import get_tp_info
from minisgl.utils import (
    ZIXIA_PNM_ALIGN_BYTES,
    align_ceil,
    div_even,
    get_zixia_topology,
    init_logger,
    zixia_pnm_enabled,
)

from .base import BaseKVCachePool

logger = init_logger(__name__)


def _alloc_zixia_5d_tensor(
    *,
    mp_dim: int,
    num_pages: int,
    page_size: int,
    head_k_per_mp: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
    use_pnm: bool,
) -> torch.Tensor:
    """Allocate a single layer's 5D KV buffer: [mp_dim, num_pages, page_size, head_k_per_mp, head_dim].

    - On single-MP (mp_dim == 1 or use_pnm == False): allocates a contiguous 5D tensor whose
      underlying memory layout is identical to [num_pages, page_size, H_kv, head_dim].
    - On multi-MP with PNM enabled (mp_dim >= 2, use_pnm == True): allocates via
      `torch.ops.zixia.pnm_alloc` with per-MP 2 MiB bank alignment matching
      `zxcompute/src/op/page_attention/paged_attention.cu:88-96`.
    """
    shape = (mp_dim, num_pages, page_size, head_k_per_mp, head_dim)
    if not use_pnm or mp_dim <= 1:
        return torch.empty(shape, device=device, dtype=dtype)

    elem_size = dtype.itemsize
    mp_elems = num_pages * page_size * head_k_per_mp * head_dim
    mp_bytes = mp_elems * elem_size
    aligned_mp_bytes = align_ceil(mp_bytes, ZIXIA_PNM_ALIGN_BYTES)
    aligned_mp_elems = aligned_mp_bytes // elem_size
    total_bytes = mp_dim * aligned_mp_bytes

    raw_bytes = torch.ops.zixia.pnm_alloc(total_bytes, total_bytes, True)
    flat = raw_bytes.view(dtype)
    strides = (
        aligned_mp_elems,
        page_size * head_k_per_mp * head_dim,
        head_k_per_mp * head_dim,
        head_dim,
        1,
    )
    return flat.as_strided(shape, strides)


class ZixiaKVCache(BaseKVCachePool):
    """Multi-MP-ready 5D KV cache pool for Zixia native PagedAttention.

    Per-layer tensor shape:
        [mp_dim, num_pages, page_size, head_k_per_mp, head_dim]

    Each layer's K and V buffers are allocated independently so that `mp_dim` is always
    the outermost physical dimension (required for per-MP 2 MiB bank alignment on
    multi-MP PNM hardware). When `mp_dim == 1`, each buffer degenerates cleanly to the
    exact same contiguous memory layout as 4D `[num_pages, page_size, H_kv, head_dim]`.
    """

    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
        mp_dim: int | None = None,
        use_pnm: bool | None = None,
    ) -> None:
        tp_info = get_tp_info()
        local_kv_heads = div_even(num_kv_heads, tp_info.size, allow_replicate=True)

        topo = get_zixia_topology()
        resolved_mp = topo.mp_dim if mp_dim is None else mp_dim
        if resolved_mp > 1 and local_kv_heads % resolved_mp != 0:
            logger.warning_rank0(
                f"ZixiaKVCache: local_kv_heads ({local_kv_heads}) not divisible by mp_dim "
                f"({resolved_mp}); falling back to mp_dim=1 UMA layout."
            )
            resolved_mp = 1

        resolved_pnm = (
            zixia_pnm_enabled(resolved_mp) if use_pnm is None else (use_pnm and resolved_mp > 1)
        )
        head_k_per_mp = local_kv_heads // resolved_mp

        self._device = device
        self._dtype = dtype
        self._num_layers = num_layers
        self._num_pages = num_pages
        self._page_size = page_size
        self._local_kv_heads = local_kv_heads
        self._head_dim = head_dim
        self._mp_dim = resolved_mp
        self._head_k_per_mp = head_k_per_mp
        self._use_pnm = resolved_pnm
        self._num_slots = num_pages * page_size

        self._k_caches: List[torch.Tensor] = []
        self._v_caches: List[torch.Tensor] = []
        for _ in range(num_layers):
            self._k_caches.append(
                _alloc_zixia_5d_tensor(
                    mp_dim=resolved_mp,
                    num_pages=num_pages,
                    page_size=page_size,
                    head_k_per_mp=head_k_per_mp,
                    head_dim=head_dim,
                    dtype=dtype,
                    device=device,
                    use_pnm=resolved_pnm,
                )
            )
            self._v_caches.append(
                _alloc_zixia_5d_tensor(
                    mp_dim=resolved_mp,
                    num_pages=num_pages,
                    page_size=page_size,
                    head_k_per_mp=head_k_per_mp,
                    head_dim=head_dim,
                    dtype=dtype,
                    device=device,
                    use_pnm=resolved_pnm,
                )
            )

        logger.info_rank0(
            f"Allocated ZixiaKVCache 5D pool: layers={num_layers}, "
            f"shape=({resolved_mp}, {num_pages}, {page_size}, {head_k_per_mp}, {head_dim}), "
            f"pnm={resolved_pnm}"
        )

    def k_cache(self, index: int) -> torch.Tensor:
        return self._k_caches[index]

    def v_cache(self, index: int) -> torch.Tensor:
        return self._v_caches[index]

    def store_kv(
        self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int
    ) -> None:
        num_tokens = k.shape[0]
        if num_tokens == 0:
            return
        idx = out_loc.long()
        k_buf = self._k_caches[layer_id]
        v_buf = self._v_caches[layer_id]

        if self._mp_dim == 1:
            k_flat = k_buf[0].view(self._num_slots, -1)
            v_flat = v_buf[0].view(self._num_slots, -1)
            k_flat[idx] = k.reshape(num_tokens, -1)
            v_flat[idx] = v.reshape(num_tokens, -1)
            return

        # Multi-MP head-sharded scatter: [T, mp_dim, head_k_per_mp, head_dim] -> mp_id banks
        k_4d = k.reshape(num_tokens, self._mp_dim, self._head_k_per_mp, self._head_dim)
        v_4d = v.reshape(num_tokens, self._mp_dim, self._head_k_per_mp, self._head_dim)
        for m in range(self._mp_dim):
            k_buf[m].view(self._num_slots, -1)[idx] = k_4d[:, m].reshape(num_tokens, -1)
            v_buf[m].view(self._num_slots, -1)[idx] = v_4d[:, m].reshape(num_tokens, -1)

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def mp_dim(self) -> int:
        return self._mp_dim

    @property
    def head_k_per_mp(self) -> int:
        return self._head_k_per_mp

    @property
    def page_size(self) -> int:
        return self._page_size

    @property
    def num_pages(self) -> int:
        return self._num_pages

    @property
    def use_pnm(self) -> bool:
        return self._use_pnm


__all__ = ["ZixiaKVCache"]
