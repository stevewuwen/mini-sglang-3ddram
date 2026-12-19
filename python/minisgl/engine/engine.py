from __future__ import annotations

from datetime import timedelta
from typing import Any, Dict, NamedTuple, Tuple

import torch
from minisgl.attention import create_attention_backend
from minisgl.core import Batch, Context, Req, set_global_ctx
from minisgl.distributed import destroy_distributed, enable_pynccl_distributed, set_tp_info
from minisgl.kvcache import create_kvcache_pool
from minisgl.layers import set_rope_device
from minisgl.models import create_model, load_weight
from minisgl.moe import create_moe_backend
from minisgl.utils import (
    ZIXIA_SUPPORTED_PAGE_SIZES,
    device_empty_cache,
    device_reset_peak_memory_stats,
    device_synchronize,
    div_even,
    get_device_module,
    get_zixia_topology,
    init_logger,
    is_sm90_supported,
    is_sm100_supported,
    prepare_model_weights_for_zixia,
    torch_dtype,
    zixia_default_page_size,
)

from .config import EngineConfig
from .graph import GraphRunner, get_free_memory, mem_GB
from .sample import BatchSamplingArgs, Sampler

logger = init_logger(__name__)


class ForwardOutput(NamedTuple):
    next_tokens_gpu: torch.Tensor
    next_tokens_cpu: torch.Tensor
    copy_done_event: Any | None = None


class Engine:
    def __init__(self, config: EngineConfig):
        device_type = config.resolved_device
        if device_type == "cuda":
            assert not torch.cuda.is_initialized()
        set_tp_info(rank=config.tp_info.rank, size=config.tp_info.size)
        _adjust_config(config)

        torch.manual_seed(42)
        if config.device == "cpu":
            self.device = torch.device("cpu")
            self.stream: Any | None = None
        elif config.device == "zixia":
            dev_mod = get_device_module("zixia")
            if dev_mod is None or not dev_mod.is_available():
                raise RuntimeError("Zixia device requested, but torch.zixia is not available.")
            # torch_zixia.set_device() does not trigger _lazy_init(); call init() explicitly
            # first so C++ runtime/allocator state is initialized before set_device/kernels.
            if hasattr(dev_mod, "init"):
                dev_mod.init()
            self.device = torch.device(f"zixia:{config.tp_info.rank}")
            dev_mod.set_device(self.device)
            # Keep ATen ops on the default stream so they stay strictly ordered with zxcompute
            # kernels (e.g. matmul_kernel.cu launches on stream=nullptr).
            self.stream = (
                dev_mod.default_stream(self.device)
                if hasattr(dev_mod, "default_stream")
                else dev_mod.Stream(device=self.device)
            )
            dev_mod.set_stream(self.stream)
        else:
            self.device = torch.device(f"cuda:{config.tp_info.rank}")
            torch.cuda.set_device(self.device)
            self.stream = torch.cuda.Stream()
            torch.cuda.set_stream(self.stream)
        self.dtype = config.dtype
        self.ctx = Context(config.page_size)
        set_global_ctx(self.ctx)

        self.tp_cpu_group = self._init_communication(config)
        init_free_memory = self._sync_get_memory()[1]
        logger.info_rank0(f"Free memory before loading model: {mem_GB(init_free_memory)}")

        # ======================= Model initialization ========================
        set_rope_device(self.device)
        with torch.device("meta"), torch_dtype(config.dtype):
            self.model = create_model(config.model_config)
        self.model.load_state_dict(self._load_weight_state_dict(config))
        if self.device.type == "zixia":
            prepare_model_weights_for_zixia(self.model)
            self._zixia_token_buf: torch.Tensor | None = torch.empty(
                max(1, config.max_running_req), dtype=torch.int32, pin_memory=True
            )
        else:
            self._zixia_token_buf = None

        # ======================= KV cache initialization ========================
        self.num_pages = self._determine_num_pages(init_free_memory, config)
        num_tokens = self.num_pages * config.page_size
        self.ctx.kv_cache = self.kv_cache = create_kvcache_pool(
            model_config=config.model_config,
            num_pages=self.num_pages + 1,  # +1 for dummy page
            page_size=config.page_size,
            device=self.device,
            dtype=self.dtype,
            use_zixia_5d=(self.device.type == "zixia" and "zixia" in config.attention_backend),
        )

        # ======================= Page table initialization ========================
        # NOTE: 1. aligned to 128 bytes; 2. store raw locations instead of pages
        self.max_seq_len = min(config.max_seq_len, num_tokens)
        aligned_max_seq_len = _align_up_32(self.max_seq_len)
        self.ctx.page_table = self.page_table = torch.zeros(  # + 1 for dummy request
            (config.max_running_req + 1, aligned_max_seq_len),
            dtype=torch.int32,
            device=self.device,
        )

        # ======================= Attention & MoE backend initialization ========================
        self.ctx.attn_backend = self.attn_backend = create_attention_backend(
            config.attention_backend, config.model_config
        )
        if config.model_config.is_moe:
            self.ctx.moe_backend = self.moe_backend = create_moe_backend(config.moe_backend)

        # ======================= Sampler initialization ========================
        self.sampler = Sampler(self.device, config.model_config.vocab_size)

        post_free_memory = self._sync_get_memory()[0]
        logger.info_rank0(f"Free memory after initialization: {mem_GB(post_free_memory)}")

        # ======================= Graph capture initialization ========================
        self.dummy_req = Req(
            input_ids=torch.tensor([0], dtype=torch.int32, device="cpu"),
            table_idx=config.max_running_req,
            cached_len=0,
            output_len=1,
            uid=-1,
            sampling_params=None,  # type: ignore
            cache_handle=None,  # type: ignore
        )
        self.page_table[self.dummy_req.table_idx].fill_(num_tokens)  # point to dummy page
        self.graph_runner = GraphRunner(
            stream=self.stream,
            device=self.device,
            model=self.model,
            attn_backend=self.attn_backend,
            cuda_graph_bs=config.cuda_graph_bs,
            cuda_graph_max_bs=config.cuda_graph_max_bs,
            free_memory=init_free_memory,
            max_seq_len=aligned_max_seq_len,
            vocab_size=config.model_config.vocab_size,
            dummy_req=self.dummy_req,
        )

    def _init_communication(self, config: EngineConfig) -> torch.distributed.ProcessGroup:
        if config.tp_info.size == 1 or config.use_pynccl:
            torch.distributed.init_process_group(
                backend="gloo",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.group.WORLD
            assert tp_cpu_group is not None
            max_bytes = (
                config.max_forward_len * config.model_config.hidden_size * self.dtype.itemsize
            )
            enable_pynccl_distributed(config.tp_info, tp_cpu_group, max_bytes)
        else:
            dist_backend = "zccl" if config.device == "zixia" else "nccl"
            torch.distributed.init_process_group(
                backend=dist_backend,
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.new_group(backend="gloo")
            assert tp_cpu_group is not None
        return tp_cpu_group

    def _load_weight_state_dict(self, config: EngineConfig) -> Dict[str, torch.Tensor]:
        if config.use_dummy_weight:
            if self.device.type == "zixia":
                return {
                    k: torch.randn(v.shape, dtype=v.dtype, device="cpu").to(self.device)
                    for k, v in self.model.state_dict().items()
                }
            return {
                k: torch.randn_like(v, device=self.device)
                for k, v in self.model.state_dict().items()
            }
        else:
            return {
                k: v if v.dtype == self.dtype else v.to(self.dtype)
                for k, v in load_weight(config.model_path, self.device, dtype=self.dtype)
            }

    def _determine_num_pages(self, old_free_memory: int, config: EngineConfig) -> int:
        new_free_memory = self._sync_get_memory()[1]
        cache_per_page = (
            2  # key + value
            * config.model_config.head_dim
            * div_even(config.model_config.num_kv_heads, config.tp_info.size, allow_replicate=True)
            * config.page_size
            * self.dtype.itemsize
            * config.model_config.num_layers
        )
        num_pages = config.num_page_override
        if num_pages is None:
            if self.device.type == "cpu":
                cpu_kv_budget_cap = 4 * 1024**3  # 4 GiB safety cap on CPU
                raw_budget = int(config.memory_ratio * new_free_memory)
                available_memory = min(raw_budget, cpu_kv_budget_cap)
                logger.info_rank0(
                    f"CPU KV cache budget: {mem_GB(available_memory)} "
                    f"(capped at {mem_GB(cpu_kv_budget_cap)} from {mem_GB(new_free_memory)} available; "
                    f"use --num-pages to adjust)"
                )
            else:
                model_memory = old_free_memory - new_free_memory
                available_memory = int(config.memory_ratio * old_free_memory) - model_memory
            num_pages = available_memory // cache_per_page

        assert num_pages > 1, "Not enough memory for KV cache, try reducing --num-pages"
        num_tokens = num_pages * config.page_size
        real_kv_size = num_pages * cache_per_page
        logger.info(f"Allocating {num_tokens} tokens for KV cache, K + V = {mem_GB(real_kv_size)}")
        return num_pages

    def _sync_get_memory(self) -> Tuple[int, int]:
        """Get the min and max free memory across TP ranks."""
        if self.device.type == "cpu":
            free_memory = get_free_memory(self.device)
            return free_memory, free_memory

        device_synchronize(self.device)
        device_empty_cache(self.device)
        device_reset_peak_memory_stats(self.device)
        free_memory = get_free_memory(self.device)
        free_mem_tensor = torch.tensor([free_memory, -free_memory], device="cpu", dtype=torch.int64)
        torch.distributed.all_reduce(
            free_mem_tensor, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group
        )
        min_free_memory = int(free_mem_tensor[0].item())
        max_free_memory = -int(free_mem_tensor[1].item())
        if max_free_memory - min_free_memory > 2 * 1024 * 1024 * 1024:
            logger.error(
                f"Memory across TP ranks are imbalanced:"
                f" min {mem_GB(min_free_memory)}, max {mem_GB(max_free_memory)}"
            )
            raise RuntimeError("Memory across TP ranks are imbalanced")

        return min_free_memory, max_free_memory

    def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
        if self.stream is not None and (dev_mod := get_device_module(self.device)) is not None:
            assert dev_mod.current_stream() == self.stream
        with self.ctx.forward_batch(batch):
            if self.graph_runner.can_use_cuda_graph(batch):
                logits = self.graph_runner.replay(batch)
            else:
                logits = self.model.forward()

        for req in batch.reqs:
            req.complete_one()

        next_tokens_gpu = self.sampler.sample(logits[: batch.size], args).to(torch.int32)
        if self.device.type == "cpu":
            return ForwardOutput(next_tokens_gpu, next_tokens_gpu, None)
        if self.device.type == "zixia":
            # Use a reusable pinned host buffer for DMA D2H token transfer and synchronize
            # cleanly to avoid PrivateUse1 cross-stream event races on FPGA.
            bs = int(next_tokens_gpu.numel())
            if self._zixia_token_buf is None or self._zixia_token_buf.numel() < bs:
                self._zixia_token_buf = torch.empty(bs, dtype=torch.int32, pin_memory=True)
            tok_view = self._zixia_token_buf[:bs]
            tok_view.copy_(next_tokens_gpu)
            device_synchronize(self.device)
            next_tokens_cpu = tok_view.clone()
            return ForwardOutput(next_tokens_gpu, next_tokens_cpu, None)

        next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)
        copy_done_event = torch.cuda.Event()
        copy_done_event.record(self.stream)
        return ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event)

    def shutdown(self) -> None:
        self.graph_runner.destroy_cuda_graphs()
        device_synchronize(self.device)
        device_empty_cache(self.device)
        torch.distributed.destroy_process_group()
        destroy_distributed()


def _align_up_32(num: int) -> int:
    return (num + 31) // 32 * 32


def _adjust_config(config: EngineConfig):
    def override(attr: str, value: Any):  # this is dangerous, use with caution
        object.__setattr__(config, attr, value)

    resolved_device = config.resolved_device
    if config.device != resolved_device:
        override("device", resolved_device)
        logger.info_rank0(f"Auto-selected device: {config.device}")

    if config.device == "cpu":
        assert config.tp_info.size == 1, "CPU mode currently only supports tp_size == 1"
        if config.attention_backend == "auto":
            override("attention_backend", "cpu")
            logger.info_rank0(f"Auto-selected attention backend: {config.attention_backend}")
        override("cuda_graph_max_bs", 0)
        override("cuda_graph_bs", [])
        return

    if config.device == "zixia":
        assert config.tp_info.size == 1, (
            "Zixia currently supports tp_size == 1 (enable ZCCL backend for multi-card TP > 1)"
        )
        if config.attention_backend == "auto":
            topo = get_zixia_topology()
            if topo.has_flash_attn_varlen_func and config.dtype == torch.float16:
                override("attention_backend", "zixia")
            else:
                override("attention_backend", "torch_native")
            logger.info_rank0(f"Auto-selected attention backend: {config.attention_backend}")
        if "zixia" in config.attention_backend:
            if config.page_size == 1:
                default_ps = zixia_default_page_size()
                override("page_size", default_ps)
                logger.info_rank0(
                    f"Auto-selected DMA-aware page_size={config.page_size} for Zixia backend"
                )
            elif config.page_size not in ZIXIA_SUPPORTED_PAGE_SIZES:
                raise ValueError(
                    f"Zixia attention backend requires page_size in {ZIXIA_SUPPORTED_PAGE_SIZES}, "
                    f"got {config.page_size}"
                )
        override("use_pynccl", False)
        override("cuda_graph_max_bs", 0)
        override("cuda_graph_bs", [])
        return

    if config.attention_backend == "auto":
        backend = "trtllm" if is_sm100_supported() else ("fa,fi" if is_sm90_supported() else "fi")
        override("attention_backend", backend)
        logger.info_rank0(f"Auto-selected attention backend: {config.attention_backend}")

    if "trtllm" in config.attention_backend and config.page_size not in [16, 32, 64]:
        override("page_size", 64)
        logger.warning_rank0("Page size is overridden to 64 for TRTLLM backend")

    if config.model_config.is_moe and config.moe_backend == "auto":
        override("moe_backend", "fused")
        logger.info_rank0(f"Auto-selected MoE backend: {config.moe_backend}")
