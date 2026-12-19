from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch
import torch.nn.functional as F
from minisgl.core import Batch, get_global_ctx

from .base import BaseAttnBackend, BaseAttnMetadata

if TYPE_CHECKING:
    from minisgl.models import ModelConfig


@dataclass
class CPUMetadata(BaseAttnMetadata):
    cu_seqlens_q: torch.Tensor
    cache_seqlens: torch.Tensor
    token_page_table: torch.Tensor

    def get_last_indices(self, bs: int) -> torch.Tensor:
        indices = self.cu_seqlens_q[1 : 1 + bs] - 1
        target_device = self.token_page_table.device
        return indices.to(target_device) if indices.device != target_device else indices


def paged_attention_varlen_torch(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    token_page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Pure PyTorch varlen paged causal attention for CPU and torch_native accelerator backends.

    Supports:
      - Non-contiguous `q` of shape `[total_q, H_q, D]` (e.g. from `qkv.split`).
      - 3D `[num_slots, H_kv, D]` or 4D `[num_pages, page_size, H_kv, D]` KV cache.
      - Variable-length prefill, decode, chunked prefill, prefix cache hit, mixed batches,
        and empty padding requests (`q_len == 0` or `k_len == 0`).
      - Bottom-right aligned causal masking for `1 < q_len < k_len`.
      - MHA, GQA, and MQA via `F.scaled_dot_product_attention` (explicit KV head expansion
        for PrivateUse1 devices such as `zixia` where SDPA `enable_gqa=True` may be unsupported).
      - `float32`, `bfloat16`, and `float16`.
    """
    assert q.ndim == 3, f"Expected 3D query tensor [total_q, H_q, D], got shape {tuple(q.shape)}"
    if k_cache.ndim == 5 and k_cache.shape[0] == 1:
        k_cache = k_cache[0]
    if v_cache.ndim == 5 and v_cache.shape[0] == 1:
        v_cache = v_cache[0]
    assert k_cache.ndim in (3, 4), f"Expected 3D or 4D k_cache, got {k_cache.ndim}D"
    assert v_cache.ndim in (3, 4), f"Expected 3D or 4D v_cache, got {v_cache.ndim}D"

    _, num_qo_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[-2]
    assert k_cache.shape[-1] == head_dim and v_cache.shape[-1] == head_dim
    assert v_cache.shape[-2] == num_kv_heads
    assert num_qo_heads % num_kv_heads == 0

    k_flat = (
        k_cache.view(-1, num_kv_heads, head_dim)
        if k_cache.is_contiguous()
        else k_cache.reshape(-1, num_kv_heads, head_dim)
    )
    v_flat = (
        v_cache.view(-1, num_kv_heads, head_dim)
        if v_cache.is_contiguous()
        else v_cache.reshape(-1, num_kv_heads, head_dim)
    )

    scale = softmax_scale if softmax_scale is not None else head_dim**-0.5
    enable_gqa = num_qo_heads != num_kv_heads

    # Always allocate a contiguous zero-initialized output tensor so downstream `.view(...)`
    # works even when `q` is non-contiguous and `k_len == 0` slices stay zeroed.
    out = torch.zeros(q.shape, dtype=q.dtype, device=q.device)
    bs = int(cache_seqlens.numel())

    for i in range(bs):
        q_start = int(cu_seqlens_q[i].item())
        q_end = int(cu_seqlens_q[i + 1].item())
        q_len = q_end - q_start
        k_len = int(cache_seqlens[i].item())
        if q_len == 0 or k_len == 0:
            continue
        assert q_len <= k_len, f"q_len ({q_len}) must not exceed k_len ({k_len})"

        slot_ids = token_page_table[i, :k_len].long()
        k_i = k_flat.index_select(0, slot_ids).transpose(0, 1).unsqueeze(0)
        v_i = v_flat.index_select(0, slot_ids).transpose(0, 1).unsqueeze(0)
        q_i = q[q_start:q_end].transpose(0, 1).unsqueeze(0)

        sdpa_enable_gqa = enable_gqa
        if enable_gqa and q.device.type == "zixia":
            repeat_factor = num_qo_heads // num_kv_heads
            k_i = k_i.repeat_interleave(repeat_factor, dim=1)
            v_i = v_i.repeat_interleave(repeat_factor, dim=1)
            sdpa_enable_gqa = False

        if q_len == 1:
            attn_mask = None
            is_causal = False
        elif q_len == k_len:
            attn_mask = None
            is_causal = True
        else:
            q_pos = torch.arange(q_len, device="cpu").unsqueeze(1)
            k_pos = torch.arange(k_len, device="cpu").unsqueeze(0)
            causal_bool = k_pos <= (q_pos + (k_len - q_len))
            if q.device.type == "zixia":
                # Avoid zxcompute's PlanCache dangling `mask_ptr` bug in mha_run.cu / attention.cu
                # (which caches the first call's temporary attn_mask pointer without updating it on
                # PlanCache hits, triggering MMU page faults after cache reuse / empty_cache).
                scores = torch.matmul(q_i.float(), k_i.float().transpose(-2, -1)) * scale
                add_mask = torch.where(causal_bool, 0.0, float("-inf")).to(q.device)
                attn_probs = torch.softmax(scores + add_mask, dim=-1)
                o_i = torch.matmul(attn_probs, v_i.float()).to(q.dtype)
                out[q_start:q_end] = o_i.squeeze(0).transpose(0, 1)
                continue
            attn_mask = causal_bool.to(q.device)
            is_causal = False

        o_i = F.scaled_dot_product_attention(
            q_i,
            k_i,
            v_i,
            attn_mask=attn_mask,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=sdpa_enable_gqa,
        )
        out[q_start:q_end] = o_i.squeeze(0).transpose(0, 1)

    return out


class CPUAttentionBackend(BaseAttnBackend):
    def __init__(self, config: ModelConfig) -> None:
        ctx = get_global_ctx()
        self.config = config
        self.kvcache = ctx.kv_cache
        self.page_size = ctx.page_size
        self.scale = config.head_dim**-0.5

    def prepare_metadata(self, batch: Batch) -> None:
        reqs = batch.padded_reqs
        seqlens_q = [req.extend_len for req in reqs]
        seqlens_k = [req.device_len for req in reqs]
        max_seqlen_k = max(seqlens_k) if seqlens_k else 0

        cu_seqlens_q = torch.tensor([0] + seqlens_q, dtype=torch.int32, device="cpu").cumsum_(dim=0)
        cache_seqlens = torch.tensor(seqlens_k, dtype=torch.int32, device="cpu")

        page_table = get_global_ctx().page_table
        if len(reqs) > 0:
            token_page_table = torch.stack(
                [page_table[req.table_idx, :max_seqlen_k] for req in reqs]
            )
        else:
            token_page_table = torch.empty((0, 0), dtype=torch.int32, device=page_table.device)

        batch.attn_metadata = CPUMetadata(
            cu_seqlens_q=cu_seqlens_q,
            cache_seqlens=cache_seqlens,
            token_page_table=token_page_table,
        )

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch
    ) -> torch.Tensor:
        metadata = batch.attn_metadata
        assert isinstance(metadata, CPUMetadata)
        self.kvcache.store_kv(k, v, batch.out_loc, layer_id)
        return paged_attention_varlen_torch(
            q=q,
            k_cache=self.kvcache.k_cache(layer_id),
            v_cache=self.kvcache.v_cache(layer_id),
            token_page_table=metadata.token_page_table,
            cache_seqlens=metadata.cache_seqlens,
            cu_seqlens_q=metadata.cu_seqlens_q,
            softmax_scale=self.scale,
        )

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        raise NotImplementedError("CUDA Graph is not supported on CPU")

    def prepare_for_capture(self, batch: Batch) -> None:
        raise NotImplementedError("CUDA Graph is not supported on CPU")

    def prepare_for_replay(self, batch: Batch) -> None:
        raise NotImplementedError("CUDA Graph is not supported on CPU")


class TorchNativeAttentionBackend(CPUAttentionBackend):
    """Device-agnostic pure-PyTorch paged attention backend (e.g. Zixia Phase 1 MVP)."""

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        raise NotImplementedError("CUDA Graph is not supported on TorchNativeAttentionBackend")

    def prepare_for_capture(self, batch: Batch) -> None:
        raise NotImplementedError("CUDA Graph is not supported on TorchNativeAttentionBackend")

    def prepare_for_replay(self, batch: Batch) -> None:
        raise NotImplementedError("CUDA Graph is not supported on TorchNativeAttentionBackend")
