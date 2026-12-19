from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List

import torch
from minisgl.utils import device_synchronize, is_sm90_supported, nvtx_annotate, should_pin_memory

if TYPE_CHECKING:
    from minisgl.core import Batch


@dataclass
class BatchSamplingArgs:
    temperatures: torch.Tensor | None
    top_k: torch.Tensor | None = None
    top_p: torch.Tensor | None = None


def make_device_tensor(data: List, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    pin = should_pin_memory(device)
    return torch.tensor(data, dtype=dtype, pin_memory=pin).to(device, non_blocking=pin)


def _sample_cpu(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor | int | None,
    top_p: torch.Tensor | float | None,
) -> torch.Tensor:
    bs, vocab_size = logits.shape
    if bs == 0:
        return torch.empty(0, dtype=torch.long, device=logits.device)

    logits_fp32 = logits.float()
    temps = temperatures.to(dtype=torch.float32, device=logits.device).view(-1, 1)
    if temps.shape[0] == 1 and bs > 1:
        temps = temps.expand(bs, 1)
    shifted = logits_fp32 - logits_fp32.max(dim=-1, keepdim=True).values
    probs = torch.softmax(shifted / temps, dim=-1)

    if top_k is None and top_p is None:
        return torch.multinomial(probs, num_samples=1).squeeze(-1)

    sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
    filtered_probs = sorted_probs

    if top_k is not None:
        if isinstance(top_k, int):
            k_tensor = torch.full((bs, 1), top_k, dtype=torch.long, device=logits.device)
        else:
            k_tensor = top_k.to(dtype=torch.long, device=logits.device).view(bs, 1)
        k_tensor = torch.where(k_tensor <= 0, vocab_size, k_tensor).clamp(min=1, max=vocab_size)
        ranks = torch.arange(vocab_size, device=logits.device).unsqueeze(0)
        filtered_probs = filtered_probs.masked_fill(ranks >= k_tensor, 0.0)

    if top_p is not None:
        if isinstance(top_p, (int, float)):
            p_tensor = torch.full((bs, 1), float(top_p), dtype=torch.float32, device=logits.device)
        else:
            p_tensor = top_p.to(dtype=torch.float32, device=logits.device).view(bs, 1)
        row_sum = filtered_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        norm_probs = filtered_probs / row_sum
        cum_probs = torch.cumsum(norm_probs, dim=-1)
        # Keep the smallest prefix whose cumulative probability reaches top_p (always keep rank 0)
        p_mask = (cum_probs - norm_probs) < p_tensor
        p_mask[:, 0] = True
        filtered_probs = filtered_probs.masked_fill(~p_mask, 0.0)

    row_sum = filtered_probs.sum(dim=-1, keepdim=True)
    # Guard against numerical underflow so multinomial always receives valid distributions
    zero_rows = row_sum.squeeze(-1) <= 0
    if zero_rows.any():
        filtered_probs = filtered_probs.clone()
        filtered_probs[zero_rows, 0] = 1.0
        row_sum = filtered_probs.sum(dim=-1, keepdim=True)
    filtered_probs = filtered_probs / row_sum

    sampled_sorted_idx = torch.multinomial(filtered_probs, num_samples=1)
    return sorted_indices.gather(-1, sampled_sorted_idx).squeeze(-1)


def _zixia_d2h_pinned(
    tensor: torch.Tensor,
    pinned_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy a Zixia device tensor to host via pin_memory=True PCIe DMA (~220 MB/s)
    instead of pageable D2H CPU BAR2 MMIO reads (~0.29 MB/s).
    """
    src = tensor if tensor.is_contiguous() else tensor.contiguous()
    if (
        pinned_buf is None
        or pinned_buf.dtype != src.dtype
        or pinned_buf.ndim != src.ndim
        or any(pinned_buf.shape[i] < src.shape[i] for i in range(src.ndim))
        or (src.ndim >= 2 and pinned_buf.shape[1:] != src.shape[1:])
    ):
        pinned_buf = torch.empty(src.shape, dtype=src.dtype, pin_memory=True)
    view = pinned_buf[: src.shape[0]] if src.ndim >= 1 else pinned_buf
    view.copy_(src)
    device_synchronize(src.device)
    return view, pinned_buf


def sample_impl(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor | int | None,
    top_p: torch.Tensor | float | None,
    *,
    pinned_logits_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    if logits.device.type == "zixia":
        # Transfer FP16/BF16 logits via pinned PCIe DMA (~7 ms for Qwen3 151936 vocab vs
        # ~2,100 ms pageable FP32 D2H), then cast to FP32 and run top-k/top-p on host CPU.
        orig_device = logits.device
        logits_cpu, _ = _zixia_d2h_pinned(logits, pinned_logits_buf)
        temps_cpu, _ = _zixia_d2h_pinned(temperatures)
        top_k_cpu = _zixia_d2h_pinned(top_k)[0] if isinstance(top_k, torch.Tensor) else top_k
        top_p_cpu = _zixia_d2h_pinned(top_p)[0] if isinstance(top_p, torch.Tensor) else top_p
        sampled_cpu = _sample_cpu(logits_cpu, temps_cpu, top_k_cpu, top_p_cpu)
        return sampled_cpu.to(orig_device)

    if not logits.is_cuda:
        return _sample_cpu(logits, temperatures, top_k, top_p)

    import flashinfer.sampling as sampling

    probs = sampling.softmax(logits, temperatures, enable_pdl=is_sm90_supported())
    if top_k is None and top_p is None:
        return sampling.sampling_from_probs(probs)

    if top_p is None:
        assert top_k is not None
        return sampling.top_k_sampling_from_probs(probs, top_k)

    if top_k is None:
        assert top_p is not None
        return sampling.top_p_sampling_from_probs(probs, top_p)

    assert top_k is not None and top_p is not None
    return sampling.top_k_top_p_sampling_from_probs(probs, top_k, top_p)


@dataclass
class Sampler:
    device: torch.device
    vocab_size: int
    _zixia_logits_buf: torch.Tensor | None = field(default=None, init=False, repr=False)

    def prepare(self, batch: Batch) -> BatchSamplingArgs:
        params = [r.sampling_params for r in batch.reqs]
        if all(p.is_greedy for p in params):
            return BatchSamplingArgs(temperatures=None)

        MIN_P = MIN_T = 1e-6
        ts = [max(0.0 if p.is_greedy else p.temperature, MIN_T) for p in params]
        top_ks = [p.top_k if p.top_k >= 1 else self.vocab_size for p in params]
        top_ps = [min(max(p.top_p, MIN_P), 1.0) for p in params]
        temperatures = make_device_tensor(ts, torch.float32, self.device)
        top_k, top_p = None, None
        if any(k != self.vocab_size for k in top_ks):
            top_k = make_device_tensor(top_ks, torch.int32, self.device)
        if any(p < 1.0 for p in top_ps):
            top_p = make_device_tensor(top_ps, torch.float32, self.device)
        return BatchSamplingArgs(temperatures, top_k=top_k, top_p=top_p)

    @nvtx_annotate("Sampler")
    def sample(self, logits: torch.Tensor, args: BatchSamplingArgs) -> torch.Tensor:
        if logits.device.type == "zixia":
            # Transfer FP16/BF16 logits via reusable pinned host buffer (PCIe DMA ~220 MB/s,
            # ~7-10 ms for B=1..4 x 151936 vocab) and run greedy argmax or FP32 top-k/top-p on
            # host CPU. This simultaneously avoids:
            #   1) on-device fp16->fp32 cast & slow pageable D2H (~0.29 MB/s), and
            #   2) torch_zixia (test_sglang ac6f6ef) multi-row large-vocab argmax reduction bug
            #      which corrupts rows >= 1 when B >= 2 and vocab_size == 151936.
            logits_cpu, self._zixia_logits_buf = _zixia_d2h_pinned(logits, self._zixia_logits_buf)
            if args.temperatures is None:
                return torch.argmax(logits_cpu, dim=-1).to(logits.device)
            temps_cpu, _ = _zixia_d2h_pinned(args.temperatures)
            top_k_cpu = (
                _zixia_d2h_pinned(args.top_k)[0]
                if isinstance(args.top_k, torch.Tensor)
                else args.top_k
            )
            top_p_cpu = (
                _zixia_d2h_pinned(args.top_p)[0]
                if isinstance(args.top_p, torch.Tensor)
                else args.top_p
            )
            sampled_cpu = _sample_cpu(logits_cpu, temps_cpu, top_k_cpu, top_p_cpu)
            return sampled_cpu.to(logits.device)
        if args.temperatures is None:  # greedy sampling
            return torch.argmax(logits, dim=-1)
        return sample_impl(logits.float(), args.temperatures, args.top_k, args.top_p)
