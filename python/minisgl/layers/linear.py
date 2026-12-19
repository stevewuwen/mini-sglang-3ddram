from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F
from minisgl.distributed import DistributedCommunicator, get_tp_info
from minisgl.utils import div_even, get_zixia_weight_layout_flags

from .base import BaseOP


def linear_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    weight_preconverted: bool | None = None,
) -> torch.Tensor:
    if x.device.type == "zixia" and x.dtype in (torch.float16, torch.bfloat16):
        zixia_ops = getattr(torch.ops, "zixia", None)
        zixia_linear = getattr(zixia_ops, "linear", None) if zixia_ops is not None else None
        if zixia_linear is not None:
            x_in = x if x.is_contiguous() else x.contiguous()
            # NEVER call .contiguous() on trsp1/pnm converted weights: matmul_weight_cvt
            # returns logical stride (1, N) + ZixiaBackendMeta, and .contiguous() would
            # scramble the [K/16, N, 16] buffer and strip metadata.
            if weight_preconverted is True or weight.is_contiguous():
                w_in = weight
            elif weight_preconverted is False:
                w_in = weight.contiguous()
            else:
                is_trsp1, is_pnm = get_zixia_weight_layout_flags(weight)
                w_in = weight if (is_trsp1 or is_pnm) else weight.contiguous()
            b_in = None if bias is None else (bias if bias.is_contiguous() else bias.contiguous())
            return zixia_linear(x_in, w_in, b_in)
    return F.linear(x, weight, bias)


class _LinearTPImpl(BaseOP):
    """Real implementation of a linear layer with tensor parallelism."""

    def __init__(
        self,
        full_isize: int,
        full_osize: int,
        local_isize: int,
        local_osize: int,
        has_bias: bool,
    ):
        self.full_input_size = full_isize
        self.full_output_size = full_osize
        self.local_input_size = local_isize
        self.local_output_size = local_osize
        self.weight = torch.empty(local_osize, local_isize)
        self.bias = torch.empty(local_osize) if has_bias else None
        self._weight_is_trsp1 = False
        self._weight_is_pnm = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear_forward(
            x,
            self.weight,
            self.bias,
            weight_preconverted=(self._weight_is_trsp1 or self._weight_is_pnm),
        )


class LinearReplicated(_LinearTPImpl):
    """
    Linear layer where weights are replicated (not sharded) across all TP ranks.
    Each GPU holds the full weight matrix.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        has_bias: bool,
    ):
        super().__init__(
            full_isize=input_size,
            full_osize=output_size,
            local_isize=input_size,
            local_osize=output_size,
            has_bias=has_bias,
        )


class LinearColParallelMerged(_LinearTPImpl):
    def __init__(
        self,
        input_size: int,
        output_sizes: List[int],
        has_bias: bool,
    ):
        # check that all output sizes are divisible by tp_size
        tp_info = get_tp_info()
        tp_output_sizes = [div_even(size, tp_info.size) for size in output_sizes]
        output_size = sum(output_sizes)
        tp_output_size = sum(tp_output_sizes)
        super().__init__(input_size, output_size, input_size, tp_output_size, has_bias)


class LinearQKVMerged(_LinearTPImpl):
    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        num_qo_heads: int,
        num_kv_heads: int,
        has_bias: bool,
    ):
        tp_info = get_tp_info()

        local_num_qo = div_even(num_qo_heads, tp_info.size)
        local_num_kv = div_even(num_kv_heads, tp_info.size, allow_replicate=True)
        full_isize = hidden_size
        full_osize = (num_qo_heads + 2 * num_kv_heads) * head_dim
        local_isize = hidden_size
        local_osize = (local_num_qo + 2 * local_num_kv) * head_dim
        super().__init__(full_isize, full_osize, local_isize, local_osize, has_bias)


class LinearOProj(_LinearTPImpl):
    def __init__(self, input_size: int, output_size: int, has_bias: bool):
        tp_info = get_tp_info()
        full_isize = input_size
        full_osize = output_size
        local_isize = div_even(input_size, tp_info.size)
        local_osize = output_size
        self._comm = DistributedCommunicator()
        self._tp_size = tp_info.size
        super().__init__(full_isize, full_osize, local_isize, local_osize, has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = linear_forward(
            x,
            self.weight,
            self.bias,
            weight_preconverted=(self._weight_is_trsp1 or self._weight_is_pnm),
        )
        if self._tp_size > 1:
            y = self._comm.all_reduce(y)
        return y


class LinearRowParallel(_LinearTPImpl):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        has_bias: bool,
    ):
        tp_info = get_tp_info()
        local_input_size = div_even(input_size, tp_info.size)
        local_output_size = output_size
        self._comm = DistributedCommunicator()
        self._tp_size = tp_info.size
        super().__init__(input_size, output_size, local_input_size, local_output_size, has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = linear_forward(
            x,
            self.weight,
            self.bias,
            weight_preconverted=(self._weight_is_trsp1 or self._weight_is_pnm),
        )
        if self._tp_size > 1:
            y = self._comm.all_reduce(y)
        return y
