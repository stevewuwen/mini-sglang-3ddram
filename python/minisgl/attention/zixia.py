from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch
from minisgl.core import Batch, get_global_ctx
from minisgl.distributed import get_tp_info
from minisgl.utils import (
    ZIXIA_SUPPORTED_PAGE_SIZES,
    div_ceil,
    div_even,
    get_zixia_topology,
    zixia_triton_fusion_enabled,
)

from .base import BaseAttnBackend, BaseAttnMetadata

if TYPE_CHECKING:
    from minisgl.models import ModelConfig


@dataclass
class ZixiaAttnMetadata(BaseAttnMetadata):
    cu_seqlens_q: torch.Tensor
    cu_seqlens_q_cpu: torch.Tensor
    cache_seqlens: torch.Tensor
    cache_seqlens_cpu: torch.Tensor
    block_table: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int
    all_seqlens_k_positive: bool

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.cu_seqlens_q[1 : 1 + bs] - 1


def _h2d_int32_pinned(values: List[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    cpu_t = torch.tensor(values, dtype=torch.int32, pin_memory=True)
    dev_t = cpu_t.to(device)
    return dev_t, cpu_t


def _gather_5d_kv_for_req(
    cache_5d: torch.Tensor,
    page_ids: torch.Tensor,
    k_len: int,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Gather [k_len, H_kv, D] from 5D cache [mp_dim, num_pages, page_size, head_k_per_mp, D].

    Works seamlessly for both single-MP (mp_dim == 1) and multi-MP head-sharded PNM (mp_dim >= 2).
    """
    mp_dim = cache_5d.shape[0]
    if mp_dim == 1:
        # [num_req_pages, page_size, H_kv, D] -> [k_len, H_kv, D]
        return cache_5d[0].index_select(0, page_ids).reshape(-1, num_kv_heads, head_dim)[:k_len]
    # [mp_dim, num_req_pages, page_size, head_k_per_mp, D]
    # -> [num_req_pages, page_size, mp_dim, head_k_per_mp, D] -> [k_len, H_kv, D]
    gathered = cache_5d.index_select(1, page_ids)
    return gathered.permute(1, 2, 0, 3, 4).reshape(-1, num_kv_heads, head_dim)[:k_len]


class ZixiaAttentionBackend(BaseAttnBackend):
    """Hybrid Prefill/Decode native attention backend for Zixia accelerators.

    - Decode (and 1-token extend with prefix cache hit, i.e., `max_seqlen_q == 1`):
      Dispatches zero-copy to native 5D `torch.ops.zixia.flash_attn_varlen_func` over
      `[mp_dim, num_pages, page_size, head_k_per_mp, head_dim]` (supports `page_size` in
      {8, 16, 32, 64, 128, 256}; DMA-aware `page_size=64/256` delivers 2.35x-3.27x lower
      hardware cycles than `page_size=16`).
    - Pure Prefill (`q_len == k_len`, `cached_len == 0`):
      Dispatches directly to native 4D `torch.ops.zixia.flash_attn` with native GQA support.
    - Prefix-Hit / Chunked Prefill (`1 < q_len < k_len`):
      Gathers page-aligned KV from the 5D pool (single-MP & multi-MP compatible) and computes
      causal attention via a safe FP32-mask matmul path that avoids zxcompute's `mha_run.cu`
      PlanCache dangling `mask_ptr` bug.
    """

    def __init__(self, config: ModelConfig) -> None:
        ctx = get_global_ctx()
        self.config = config
        self.kvcache = ctx.kv_cache
        self.page_size = ctx.page_size
        self.scale = config.head_dim**-0.5

        tp_size = get_tp_info().size
        self.num_qo_heads = div_even(config.num_qo_heads, tp_size)
        self.num_kv_heads = div_even(config.num_kv_heads, tp_size, allow_replicate=True)
        self.head_dim = config.head_dim

        topo = get_zixia_topology()
        assert topo.has_flash_attn_varlen_func, (
            "ZixiaAttentionBackend requires torch.ops.zixia.flash_attn_varlen_func"
        )
        assert self.page_size in ZIXIA_SUPPORTED_PAGE_SIZES, (
            f"ZixiaAttentionBackend requires page_size in {ZIXIA_SUPPORTED_PAGE_SIZES}, "
            f"got {self.page_size}"
        )
        self._has_flash_attn_4d = topo.has_flash_attn
        self._triton_available = topo.has_triton

    @property
    def supports_fused_rope_store_kv(self) -> bool:
        """Whether AttentionLayer may invoke fused Triton RoPE + 5D KV Store."""
        return (
            self._triton_available
            and zixia_triton_fusion_enabled()
            and self.kvcache.device.type == "zixia"
            and self.kvcache.dtype == torch.float16
        )

    def fused_rope_and_store_kv(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        layer_id: int,
        batch: Batch,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply NeoX RoPE to Q/K and write K_rot/V directly into 5D Zixia KV pool."""
        from minisgl.kernel.triton.zixia_fused import triton_fused_rope_and_store_kv_5d

        metadata = batch.attn_metadata
        need_k_rot = isinstance(metadata, ZixiaAttnMetadata) and metadata.max_seqlen_q > 1
        k_cache = self._as_5d_cache(self.kvcache.k_cache(layer_id))
        v_cache = self._as_5d_cache(self.kvcache.v_cache(layer_id))
        return triton_fused_rope_and_store_kv_5d(
            q=q,
            k=k,
            v=v,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            out_loc=batch.out_loc,
            k_cache_5d=k_cache,
            v_cache_5d=v_cache,
            page_size=self.page_size,
            return_k_rot=need_k_rot,
        )

    def _as_5d_cache(self, cache: torch.Tensor) -> torch.Tensor:
        if cache.ndim == 5:
            return cache
        if cache.ndim == 4:
            # Compatibility if a 4D [num_pages, page_size, H_kv, D] pool is supplied (mp_dim=1)
            return cache.unsqueeze(0)
        raise AssertionError(f"Expected 4D or 5D KV cache, got {cache.ndim}D: {tuple(cache.shape)}")

    def prepare_metadata(self, batch: Batch) -> None:
        reqs = batch.padded_reqs
        device = self.kvcache.device

        if not reqs:
            empty_i32 = torch.empty((0,), dtype=torch.int32, device=device)
            empty_cpu = torch.empty((0,), dtype=torch.int32)
            batch.attn_metadata = ZixiaAttnMetadata(
                cu_seqlens_q=torch.zeros((1,), dtype=torch.int32, device=device),
                cu_seqlens_q_cpu=torch.zeros((1,), dtype=torch.int32),
                cache_seqlens=empty_i32,
                cache_seqlens_cpu=empty_cpu,
                block_table=torch.empty((0, 0), dtype=torch.int32, device=device),
                max_seqlen_q=0,
                max_seqlen_k=0,
                all_seqlens_k_positive=True,
            )
            return

        seqlens_q = [req.extend_len for req in reqs]
        seqlens_k = [req.device_len for req in reqs]
        max_seqlen_q = max(seqlens_q)
        max_seqlen_k = max(seqlens_k)

        cu_q_vals = [0]
        acc = 0
        for s in seqlens_q:
            acc += s
            cu_q_vals.append(acc)

        cu_seqlens_q, cu_seqlens_q_cpu = _h2d_int32_pinned(cu_q_vals, device)
        cache_seqlens, cache_seqlens_cpu = _h2d_int32_pinned(seqlens_k, device)

        page_table = get_global_ctx().page_table
        if max_seqlen_k > 0:
            raw_page_starts = torch.stack(
                [page_table[req.table_idx, : max_seqlen_k : self.page_size] for req in reqs]
            )
            block_table = torch.div(raw_page_starts, self.page_size, rounding_mode="floor").to(
                torch.int32
            )
        else:
            block_table = torch.empty((len(reqs), 0), dtype=torch.int32, device=device)

        batch.attn_metadata = ZixiaAttnMetadata(
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_q_cpu=cu_seqlens_q_cpu,
            cache_seqlens=cache_seqlens,
            cache_seqlens_cpu=cache_seqlens_cpu,
            block_table=block_table,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            all_seqlens_k_positive=all(s > 0 for s in seqlens_k),
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
        *,
        kv_already_stored: bool = False,
    ) -> torch.Tensor:
        metadata = batch.attn_metadata
        assert isinstance(metadata, ZixiaAttnMetadata)

        if not kv_already_stored:
            self.kvcache.store_kv(k, v, batch.out_loc, layer_id)

        bs = int(metadata.cache_seqlens_cpu.numel())
        if bs == 0 or q.shape[0] == 0:
            return torch.zeros(q.shape, dtype=q.dtype, device=q.device)

        k_cache = self._as_5d_cache(self.kvcache.k_cache(layer_id))
        v_cache = self._as_5d_cache(self.kvcache.v_cache(layer_id))

        # Fast path 1: Native 5D PagedAttention for Decode & 1-token prefix-hit extend.
        # zxcompute 5D paged_attention supports FP16, max_seqlen_q == 1, single-MP & multi-MP.
        if (
            metadata.max_seqlen_q == 1
            and metadata.all_seqlens_k_positive
            and q.dtype == torch.float16
            and k_cache.dtype == torch.float16
        ):
            q_in = q if q.is_contiguous() else q.contiguous()
            out = torch.empty_like(q_in)
            torch.ops.zixia.flash_attn_varlen_func(
                out,
                q_in,
                k_cache,
                v_cache,
                metadata.cu_seqlens_q,
                metadata.cache_seqlens,
                1,
                metadata.max_seqlen_k,
                self.scale,
                False,
                metadata.block_table,
                None,
                [-1, -1],
                0.0,
                None,
            )
            return out

        # Fast path 2: Hybrid Prefill (4D native flash_attn for pure prefill,
        # 5D page gather + safe FP32-mask attention for prefix-hit / chunked prefill).
        out = torch.zeros(q.shape, dtype=q.dtype, device=q.device)
        k_3d = k.reshape(-1, self.num_kv_heads, self.head_dim)
        v_3d = v.reshape(-1, self.num_kv_heads, self.head_dim)
        gqa_repeat = self.num_qo_heads // self.num_kv_heads

        for i in range(bs):
            q_start = int(metadata.cu_seqlens_q_cpu[i].item())
            q_end = int(metadata.cu_seqlens_q_cpu[i + 1].item())
            q_len = q_end - q_start
            k_len = int(metadata.cache_seqlens_cpu[i].item())
            if q_len == 0 or k_len == 0:
                continue
            assert q_len <= k_len, f"q_len ({q_len}) must not exceed k_len ({k_len})"

            q_i = q[q_start:q_end].transpose(0, 1).unsqueeze(0).contiguous()  # [1, H_q, q_len, D]

            if q_len == k_len and self._has_flash_attn_4d and q.dtype == torch.float16:
                # Pure prefill: use contiguous current-batch (q, k, v) directly with native 4D FA.
                k_i = k_3d[q_start:q_end].transpose(0, 1).unsqueeze(0).contiguous()
                v_i = v_3d[q_start:q_end].transpose(0, 1).unsqueeze(0).contiguous()
                o_i = torch.ops.zixia.flash_attn(
                    q_i, k_i, v_i, None, 0.0, q_len > 1, self.scale
                )
                out[q_start:q_end] = o_i.squeeze(0).transpose(0, 1)
                continue

            # Gather full prefix + new KV pages from 5D pool (single-MP & multi-MP compatible).
            num_req_pages = div_ceil(k_len, self.page_size)
            page_ids = metadata.block_table[i, :num_req_pages].long()
            k_full = _gather_5d_kv_for_req(k_cache, page_ids, k_len, self.num_kv_heads, self.head_dim)
            v_full = _gather_5d_kv_for_req(v_cache, page_ids, k_len, self.num_kv_heads, self.head_dim)
            k_i = k_full.transpose(0, 1).unsqueeze(0).contiguous()  # [1, H_kv, k_len, D]
            v_i = v_full.transpose(0, 1).unsqueeze(0).contiguous()

            if q_len == 1 and self._has_flash_attn_4d and q.dtype == torch.float16:
                o_i = torch.ops.zixia.flash_attn(q_i, k_i, v_i, None, 0.0, False, self.scale)
                out[q_start:q_end] = o_i.squeeze(0).transpose(0, 1)
                continue

            # Safe bottom-right causal mask for 1 < q_len < k_len (avoids zxcompute mha_run.cu
            # PlanCache dangling mask_ptr bug after cache reuse / empty_cache).
            if gqa_repeat > 1:
                k_i = k_i.repeat_interleave(gqa_repeat, dim=1)
                v_i = v_i.repeat_interleave(gqa_repeat, dim=1)
            q_pos = torch.arange(q_len, device="cpu").unsqueeze(1)
            k_pos = torch.arange(k_len, device="cpu").unsqueeze(0)
            causal_bool = k_pos <= (q_pos + (k_len - q_len))
            add_mask = torch.where(causal_bool, 0.0, float("-inf")).to(q.device)
            scores = torch.matmul(q_i.float(), k_i.float().transpose(-2, -1)) * self.scale
            attn_probs = torch.softmax(scores + add_mask, dim=-1)
            o_i = torch.matmul(attn_probs, v_i.float()).to(q.dtype)
            out[q_start:q_end] = o_i.squeeze(0).transpose(0, 1)

        return out

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        raise NotImplementedError("CUDA Graph is not supported on ZixiaAttentionBackend")

    def prepare_for_capture(self, batch: Batch) -> None:
        raise NotImplementedError("CUDA Graph is not supported on ZixiaAttentionBackend")

    def prepare_for_replay(self, batch: Batch) -> None:
        raise NotImplementedError("CUDA Graph is not supported on ZixiaAttentionBackend")


__all__ = ["ZixiaAttnMetadata", "ZixiaAttentionBackend"]
