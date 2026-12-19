# mini-sglang-3ddram：Zixia FPGA 全栈移植、推理引擎架构设计与 3D DRAM 近存计算顶会论文路线图

> **文档定位与事实边界声明**
> - **已完成基线（2026-12-19 真机实测更新）**：`mini-sglang-3ddram` 已完成 **Phase 1 Zixia 适配代码改造**（35/35 本地单测全绿）+ **本地顶会级基准评测**（[BENCHMARK_REPORT.md](../benchmark/paper_eval/BENCHMARK_REPORT.md)）+ **真实 Zixia FPGA（XH410G-106-B0）L0–L3 全栈冒烟、Triton 融合实测与全宽单层 5 级消融验证**（完整真机实测报告见 [fpga_empirical_exploration_report.md](fpga_empirical_exploration_report.md)）。
> - **硬件事实来源**：静态源码分析见 [accelerator_guide.md](accelerator_guide.md) 与 [how_to_connect_to_fpga.md](how_to_connect_to_fpga.md)；**2026-12-19 实机探测与性能实测已全部补充至 [fpga_empirical_exploration_report.md](fpga_empirical_exploration_report.md)**（确认本机当前比特流为 `1 MP × 1 Cluster @ ~5.0 MHz`，PCIe Synopsys `0x16c3:0xabcd` Gen5 x16，64 GiB 显存）。
> - **【ATC 2027 冲刺 vs 中长期完整路线区分】**：本文第三部分 M1–M4 为 **6–9 个月中长期完整路线图（冲刺 ASPLOS / MICRO / EuroSys / SOSP，含 C++ 底层改造与多 MP 硬件扩展）**；冲刺 **ACM ATC 2027（2027-01-19 截稿）** 现已由 2026-12-19 真机 `mpDim==1` 门控正式锁定 **分支 B2-强化态**，详见 [atc2027_sprint_plan_and_audit.md](atc2027_sprint_plan_and_audit.md)。

---

## 第一部分：一步一步移植到 Zixia FPGA 加速器（三阶段工程 Runbook）

本地 Phase 1 代码改造已完成所有非硬件依赖的“最后一公里”铺垫（`--device zixia`、PrivateUse1 通用设备派发、`safetensors` CPU 中转加载、无 `tvm_ffi` 纯 PyTorch `fast_compare_key` 回退、`torch_native` 注意力后端与显式 GQA KV 扩展、`CPUMetadata.get_last_indices` 设备对齐、`transformers 4.52.4` `torch_dtype` 兼容）。接下来在预约到 FPGA 后，严格按 **Phase 1 冒烟首通 → Phase 2 原生算子替换 → Phase 3 PNM 全栈近存化** 三阶段推进。

### 1.0 移植前准备：离线同步与磁盘空间红线

远端 `lsw-dev` 容器有两个极易踩坑的环境硬约束：
1. **无外网**：严禁执行 `pip install` 或在线下载 HuggingFace 模型；容器 `dev` Conda 环境已预装 `torch 2.7.1`、`torch_zixia`、`triton 3.4.0`、`transformers 4.52.4`、`safetensors`、`fastapi`、`uvicorn`、`pyzmq`、`msgpack`、`openai`，直接复用即可。
2. **磁盘空间已彻底写满（2026-12-16 实测更新）**：根分区 `/` 与 `/root/model`（`/dev/nvme1n1p1`）已恶化至 **`0` 字节可用（100%）**（残留 `Qwen3.5-2B/4B/9B.tar.gz` 约 26.3 GB），`/root/code` 挂载卷仅余 ~11 GiB。上机前**必须**先协调管理员清理 `/dev/nvme1n1p1`；同步代码时排除本地虚拟环境、覆盖率报告和大型缓存，放入 `/root/code/mini-sglang-3ddram`（宿主机 `/mnt/NT00197/code`）。
3. **分支与编译宏漂移预警（2026-12-16 实测）**：远端 `torch_zixia` 当前被切回 `test_sglang`（`ac6f6ef`，缺少 `flash_attn_varlen_forward`）；`zxcompute` 当前以 `-DSIMULATED_PNM=1` 编译（未启用真硬件 `0x200000` 寄存器），上机前需先与管理员确认分支切换与是否重编 `ZX_DEVICE_TYPE=SOC`。

```bash
# [本地执行，非侵入同步源码至宿主机并映射入容器 /root/code/mini-sglang-3ddram]
rsync -avz --progress \
  --exclude '.git' \
  --exclude 'venv' \
  --exclude '__pycache__' \
  --exclude '.pytest_cache' \
  --exclude 'htmlcov' \
  --exclude '.coverage' \
  --exclude 'benchmark/paper_eval/results' \
  -e "ssh -p 7001" \
  /home/wenjun/mini-sglang-3ddram/ \
  ubuser@127.0.0.1:/mnt/NT00197/code/mini-sglang-3ddram/
```

进入 `lsw-dev` 容器后，非交互式脚本或新 Shell 必须显式加载完整 Zixia 环境（不要做 `pip install -e .` 以免触发离线联网检查，直接挂 `PYTHONPATH` 即可）：

```bash
# [预约通过后在 lsw-dev 容器内执行]
source /root/.conda/etc/profile.d/conda.sh && conda activate dev
source /root/code/zixia/VCC_SDK_SOC/install_zixia.sh

export DISABLE_VIV_FCC=1
export BUILD_LLVM_NEW_ZIXIA=1
export TRITON_CACHE_DIR=/root/.cache/triton
export TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6:/root/.conda/envs/dev/lib/libzstd.so.1
export PYTHONPATH=/root/code/mini-sglang-3ddram/python:${PYTHONPATH:-}
export MINISGL_DISABLE_TVM_FFI=1   # 离线容器无 tvm_ffi，强制走已验证的纯 PyTorch Radix 路径
```

---

### 1.1 Stage 1（Phase 1 FPGA 首通验证：L0–L3 已于 2026-12-19 全部实机通过 ✅）

> **2026-12-19 真机实测验收记录**（详尽数据见 [fpga_empirical_exploration_report.md](fpga_empirical_exploration_report.md)）：
> - **L0 ✅**：`device=zixia:0`, `name='ZIXIA 550'`, `free_mem=63.928 GiB / 64.000 GiB`, **`mpDim=1`**, **`multi_processor_count=1`**, `warp_size=64`, `L2=0`, `SMEM=1.22 MiB`, 真实主频 **`~5.0 MHz`**；`Stream(device=dev)` 与 `VIV_CUDA_PROFILER=1`（无 `0xFFFFFFFF`）全部正常。
> - **L1 & L2 ✅**：`pytest -o addopts="" -v tests/zixia/test_zixia_cmodel.py` 在真机 **4/4 全绿（71.79 s）**，Llama 与 Qwen3（QK-Norm/GQA/Chunked Prefill/RadixCache）均与 CPU FP32 Golden 逐 token 对齐。
> - **L3 ✅**：真实 28 层 `Qwen3-0.6B`（CPU 侧先转 `fp16` 再 H2D 加载仅 `11.65 s`，绕开了设备侧 `bf16→fp16` 慢 `1,124×` 的陷阱）：TTFT `47.08 s`，TPOT `37.05 s`，`gen5=197.01 s`（快于远端官版 `sglang` `388.46 s` 近 **2×**），生成 `[12095, 13, 576, 6722, 315]`（`' Paris. The capital of'`）与 CPU FP32 Golden **5/5 = 100% 精确一致**，RadixCache 复用 100% 一致！
> - **Stage 1 暴露的 4 个必修复代码级性能悬崖（优先并入 Stage 2）**：
>   1. `engine.py:186` 须改为 **CPU 侧先转 `dtype` 再 H2D**（`~810 s → 11.65 s`）；
>   2. `linear.py:22` **严禁对 `trsp1` 权重调用 `.contiguous()`**（`trsp1` 权重逻辑 `stride=(1, N)`，调 `.contiguous()` 会破坏权重并丢 `ZixiaBackendMeta` 导致乱码与慢 `8.5×`）；
>   3. `norm.py:160-161` 须消除 `residual.copy_(h)` / `out.copy_(res)` 连续 D2D `copy_`（绕开 `hal.cpp:8302` `0.60 MB/s` CPU BAR2 MMIO 陷阱）；
>   4. `sample.py:93-94` 须改用可复用 `pin_memory=True` Host Buffer（绕开 Pageable D2H `0.29 MB/s` 悬崖，随机采样提速 `~300×`）。

#### L0：设备、显存与 PNM 硬件能力探针（耗时 ~3s）
```bash
python -c '
import torch, torch_zixia
from minisgl.utils import is_zixia_available, get_device_module
from minisgl.engine.graph import get_free_memory

assert is_zixia_available(), "torch.zixia unavailable!"
dev = torch.device("zixia:0")
torch.zixia.set_device(dev)
free_b = get_free_memory(dev)
mp_dim = int(torch.ops.zixia.get_mp_dim())
print(f"[L0 OK] device={dev}, free_mem={free_b/1024**3:.2f} GiB, mpDim={mp_dim}")

# 验证基础 Tensor 搬运与 Stream 语义
s = torch.zixia.Stream(device=dev)
torch.zixia.set_stream(s)
assert torch.zixia.current_stream() == s
x = torch.randn(4, 16, dtype=torch.float16).to(dev)
y = (x * 2.0).to("cpu")
assert torch.allclose(y, x.cpu() * 2.0)
print("[L0 OK] Stream & H2D/D2H verified.")
'
```
*若 `torch.zixia.Stream(device=dev)` 报错*：检查 `torch_zixia` 中 `Stream` 构造函数是否仅接受 `Stream()` 无参调用（我们在 [engine.py](file:///home/wenjun/mini-sglang-3ddram/python/minisgl/engine/engine.py#L55-L58) 中可立即降级为 `dev_mod.Stream()`）。

#### L1：Phase 1 核心算子逐一上板精度对拍（耗时 ~10s）
逐个在 `zixia:0`（`float16`）上运行 `mini-sglang` 全部 6 类纯 PyTorch 算子，并与 CPU FP32 Golden 对比 `max_abs_err < 1e-2`：
- `RMSNorm` / `RMSNormFused`（含 3D 非连续 QK-Norm 视图原地 `copy_`）
- `RotaryEmbedding`（验证 `cos_sin_cache[positions.long()]` 与原地写回在 `zixia:0` 是否正常）
- `silu_and_mul`
- `MHAKVCache.store_kv`（验证高级索引 `k_cache[idx] = ...` 在 `zixia:0` 上是否支持 `int64` / `int32` 索引）
- `paged_attention_varlen_torch`（验证我们新增的 `q.device.type == "zixia"` 显式 `repeat_interleave` GQA 路径 + `F.scaled_dot_product_attention(..., enable_gqa=False)`）
- `Sampler`（Greedy `argmax` + Temperature/Top-k/Top-p）

> **重点排坑预警**：
> 1. 若 `k_cache[idx] = k` 在 `torch_zixia` 上出现 `index_put_` 不支持或极慢，立即改用 `k_cache.index_copy_(0, idx, k.reshape(k.shape[0], -1))`（1 行替换）。
> 2. 若 `F.scaled_dot_product_attention` 在 `q_len > 1` 的自定义 `bool` `attn_mask`（Chunked Prefill / Prefix Cache 命中分支）上报错，将 `attn_mask` 改为加性 float mask `torch.where(mask, 0.0, float("-inf")).to(q.dtype)` 即可绕过。

#### L2：2 层微型 Dummy-Weight Llama 端到端冒烟（耗时 ~15–30s）
复用 [test_zixia_phase1.py](file:///home/wenjun/mini-sglang-3ddram/tests/cpu/test_zixia_phase1.py) 中的 `_create_tiny_llama_dir`，将 `device="cpu"` 改为 `device="zixia"`，验证完整链路：`Engine` 初始化 → `load_weight` CPU 中转 → `MHAKVCache` 分配 → `RadixPrefixCache` 纯 PyTorch 前缀复用 → Chunked Prefill → Decode → `shutdown`。

#### L3：真实权重 `Qwen3-0.6B` 离线推理与 Golden 精度校验（耗时 ~3–6 分钟）
```bash
python -c '
import torch
from minisgl.llm import LLM
from minisgl.core import SamplingParams

llm = LLM(
    model_path="/root/model/modelscope/models/Qwen3-0.6B",
    device="zixia",
    dtype=torch.float16,
    attention_backend="torch_native",
    page_size=16,
    num_page_override=64,      # 1024 tokens KV，减少冷启动分配开销
    max_seq_len=128,
    max_extend_tokens=128,
)
try:
    out = llm.generate(
        ["The capital of France is"],
        SamplingParams(temperature=0.0, max_tokens=5, ignore_eos=False),
    )
    print("[L3 Zixia Output]:", out[0])
finally:
    llm.shutdown()
'
```
将输出 `token_ids` 与我们在本地实测通过的 `cuda_torch_native_fp16` / `cpu_torch_native_fp16` Golden 序列比对，完成 **Phase 1 里程碑验收**！

#### L4：在线 OpenAI API Server 联调
```bash
python -m minisgl \
  --model /root/model/modelscope/models/Qwen3-0.6B \
  --device zixia \
  --dtype float16 \
  --attention-backend torch_native \
  --num-pages 64 \
  --max-seq-len 128 \
  --host 0.0.0.0 --port 30000
```
*注意*：客户端 `curl` / `openai` 请求务必设置较大 timeout（如 `--max-time 1200`），避免因 FPGA 慢主频被客户端提前掐断连接。

---

### 1.2 Stage 2（Phase 2 原生 Zixia 算子与融合加速，1–2 周）

我们在本地 A40 与 Xeon 上实测的 **Exp 3 与 Exp 4 数据**为 Phase 2 的算子替换提供了精确的 ROI 排序（见 [BENCHMARK_REPORT.md](file:///home/wenjun/mini-sglang-3ddram/benchmark/paper_eval/BENCHMARK_REPORT.md) 第 4–5 节）：
- 在 `bs=4, p=512` 的 `torch_native` Decode 中，**Attention 占 42.9%（GPU）/ 41.7%（CPU）**，接入融合 PagedAttention 后降至 **11.7%**（**5.9× 算子提速**，端到端 `bs=4` 提速 **2.03×**）。
- **Linear 在 6B 模型中占 62%–84%**，是绝对计算与带宽核心。
- **Non-Linear（RMSNorm + RoPE + StoreKV + Activation）在 `Qwen3-0.6B` Decode 中占 30%–40%**，而在 Zixia **无硬件 L2 Cache（`l2CacheSize = 0`）** 架构上，未融合小算子每次都要将激活写回 DRAM 再读回，带宽浪费比有 L2 的 GPU 更加严重！

据此按 **P0 → P3** 严格顺序实施改造：

| 优先级 | 改造模块（本地路径） | 接入的 Zixia 原生能力 | 关键技术细节与避坑指南 |
| :--- | :--- | :--- | :--- |
| **P0 ✅** | [utils/zixia_config.py](../python/minisgl/utils/zixia_config.py), [models/weight.py](../python/minisgl/models/weight.py), [layers/linear.py](../python/minisgl/layers/linear.py), [layers/embedding.py](../python/minisgl/layers/embedding.py), [engine/engine.py](../python/minisgl/engine/engine.py) | `torch.ops.zixia.linear` + `matmul_weight_cvt(trsp1=True, pnm=...)` + CPU-side dtype cast | **2026-12-19–20 已合入主干并验收 ✅**：(1) CPU 侧完成 `bf16→fp16` 转换再 H2D（读取+H2D 仅 `10.3 s`）；(2) 加载后自动转换全部线性层权重，并为 `tie_word_embeddings=True` 的 `ParallelLMHead` 构建独立 `_trsp1_weight` 影子权重（保护 `embed_tokens`）；(3) `linear_forward` 缓存转换标记并严禁对 `trsp1`/`pnm` 权重调用 `.contiguous()`。详见 [zixia_phase2_implementation_and_eval.md](zixia_phase2_implementation_and_eval.md)。 |
| **P1 ✅** | 新增 [kvcache/zixia_pool.py](../python/minisgl/kvcache/zixia_pool.py) 与 [attention/zixia.py](../python/minisgl/attention/zixia.py)（注册 `"zixia"` 后端） | Prefill：4D `torch.ops.zixia.flash_attn` + 多 MP 5D gather 安全回退<br/>Decode：5D `torch.ops.zixia.flash_attn_varlen_func`（默认 `page_size=64`，支持 `8/16/32/64/128/256`） | **2026-12-19–20 已合入主干并验收 ✅**：多 MP 就绪 5D 池按层独立分配 `[mp_dim, num_pages, page_size, head_k_per_mp, head_dim]`（支持 2 MiB PNM Bank 对齐）；真机 28 层 `Qwen3-0.6B` `B=4, Sk=256` 下 `ps=16→64→256` 使完整 28 层 Decode 墙钟由 `23.60 s → 15.02 s → 13.30 s`（较 `L3_ps16 31.33 s` 快 **`2.35×`**）。 |
| **P2 ✅** | 新增 [kernel/triton/zixia_fused.py](../python/minisgl/kernel/triton/zixia_fused.py)，更新 [layers/norm.py](../python/minisgl/layers/norm.py), [layers/activation.py](../python/minisgl/layers/activation.py), [layers/attention.py](../python/minisgl/layers/attention.py), [engine/sample.py](../python/minisgl/engine/sample.py) | 原生 `rms_norm` + 阶段自适应 3 个 Triton 3.4.0 融合内核 + Pinned Sampler | **2026-12-19–20 已合入主干并验收 ✅**：(1) 彻底消灭 `norm.py` 与 QK-Norm 的 D2D `copy_()`；(2) `sample.py` 复走 Pinned PCIe DMA 读回 FP16 logits 并在 CPU 采样，兼治 `0.29 MB/s` 悬崖与 `torch_zixia ac6f6ef` `B≥2` 大词表 `argmax` 归约损坏；(3) 3 融合核合入后，真实 28 层 `Qwen3-0.6B` 短上下文稳态 TPOT 达 **`8.92–9.07 s`**（Mean `9.22 s`，较 Phase 1 `37.05 s` 快 **`4.02×`**，反超静态离线 `modelzoo 9.44 s`），`gen5 58.44 s`（较官方 `sglang 388.46 s` 快 **`6.65×`**）。 |
| **P3** | [engine/engine.py](file:///home/wenjun/mini-sglang-3ddram/python/minisgl/engine/engine.py), [scheduler/scheduler.py](file:///home/wenjun/mini-sglang-3ddram/python/minisgl/scheduler/scheduler.py) | ZCCL 多卡 TP + 异步流重叠（注：`ZIXIAGraph` 暂未暴露 Python API） | Phase 1 已在 `engine.py` 预留 `dist_backend = "zccl"`；`torch.zixia.Stream(device=dev)` 已确认支持。**2026-12-16 实证修正**：`torch_zixia` 虽编译了 `ZIXIAGraph.cpp.o` 但未提供 Python 绑定，`zxtctoolkit` SQLite 仅省首次 Plan 冷启动；故 34 天 ATC 窗口内不做图捕获，改为消除热路径冗余拷贝与高频 `weight_layout_flags` 查询。 |

---

### 1.3 Stage 3（Phase 3 全栈 PNM 近存计算与硬件 Cycle 级评测）

> **【2026-12-16 源码排雷关键修正】**：
> 1. 须先在预约上机第 1 分钟实测 `torch.ops.zixia.get_mp_dim()`（若 `mpDim == 1`，本节多 MP 机制物理不可行，立即转入 [atc2027_sprint_plan_and_audit.md](file:///home/wenjun/mini-sglang-3ddram/docs/atc2027_sprint_plan_and_audit.md) 的分支 B2）；
> 2. 当前预编译 `libzximpl.so` 带 `-DSIMULATED_PNM=1`，验证真硬件 `0x200000` 亲和须以 `ZX_DEVICE_TYPE=SOC` 增量重编目标算子；
> 3. `matmul_weight_cvt.cpp:72-74` 当前调用普通 UMA `at::empty` 而非 `cudaPNMContiguousMemAlloc`，且 Python 无 `set_weight_layout_flags`、`matmul_plan.cu` 硬算单权重 2 MiB `b_offset_mp`——因此 **Unified Weight Slab 需修改 `torch_zixia` + `zxcompute` C++**（移入中长期 ASPLOS/EuroSys 规划，34 天 ATC 窗口内不做）；
> 4. `zxattn::page_attention` 的 5D KV 布局实际是**按 `H_kv` 头切分 MP**（`kv_head_total = head_k_per_mp * mpDim`），而非按序列 block 切分 MP；
> 5. `VIV_CUDA_PROFILER=1`（`counter_profiler.cpp:577-755`）开箱输出 **17 项硬件计数**，除 `PF_NN_TOTAL_BUSY_CYCLES` / `ASYNC_DMA_BUSYCYCLES` 外还直接提供 **`TOTAL_READ_BANDWIDTH (MByte)`、`TOTAL_WRITE_BANDWIDTH (MByte)`、`TOTAL_SRAM_READ/WRITE` 与 `AVERAGE_READ/WRITE_LATENCY`**！

1. **权重 PNM 分区与 `0x200000` 硬件亲和绑定**：
   - 启动时查询 `mp_dim = int(torch.ops.zixia.get_mp_dim())`（`1 / 2 / 4`）。
   - 对所有 `N % mp_dim == 0` 且 `K % 16 == 0` 的线性层权重调用 `torch.ops.zixia.matmul_weight_cvt(w, kn_corder=False, trsp1=True, pnm=True)`（注：如要落入真 KMD `NUMA_POOL_ID`，需在 C++ 侧将 `matmul_weight_cvt.cpp:72` 改为走 `cudaPNMContiguousMemAlloc`）。
   - **中长期改进（需改 C++）**：针对逐 Tensor 2 MiB 对齐碎片（表 7.1：`Qwen3-0.6B` 4 MP `+33.3%`、16 Vaults `+326.7%`），在 `torch_zixia` 与 `zxcompute` `matmul_plan.cu` 中支持自定义 `mp_stride` 与 `set_weight_layout_flags` 后，落地 **Unified Vault-Aligned Weight Slab**。
2. **5D PNM Paged KV Cache 池（衔接 `torch.ops.zixia.flash_attn_varlen_func`）**：
   - 新增 `kvcache/pnm_mha_pool.py`（继承 `BaseKVCachePool`），通过 `torch.ops.zixia.pnm_alloc` 分配物理布局为 **`[mpDim, blocks_per_mp, page_block_size, H_kv // mpDim, head_dim]`** 的 5D Head-Sharded KV 缓冲池（每个 MP 分区起始地址 2 MiB 对齐，需满足 `H_kv % mpDim == 0` 且 FP16）。
   - Decode 阶段路由至 `torch.ops.zixia.flash_attn_varlen_func`，通过 Triton `FusedRoPEAnd5DStoreKV` 打通 Prefill 与 5D Decode 之间的布局桥接。
3. **硬件 Cycle 与 DRAM/SRAM 字节精确 Profiling（绕开 FPGA 慢主频失真）**：
   - 启用 `VIV_CUDA_PROFILER=1` 采集完整 17 项硬件计数器（`GPUTOTALCYCLES`、`GPUBUSYCYCLES`、`PF_NN_TOTAL_BUSY_CYCLES`、`ASYNC_DMA_BUSYCYCLES`、`TOTAL_READ/WRITE_BANDWIDTH (MByte)`、`TOTAL_SRAM_READ/WRITE`、`READ/WRITE_LATENCY`）。
   - **硬件踩坑自检**：如 `weight_host_register_setup.txt` 警示，FPGA 重启后若读到全 `0xFFFFFFFF` 计数器，须联系平台管理员确认宿主机基址偏移 `0x0` 的 bit 11 清零状态。

---

## 第二部分：如何写好这个推理引擎（顶会级系统工程设计指南）

写一个能发顶会（且能开源拿高 Star）的 LLM 推理引擎，切忌写成“堆满 `if device == 'zixia'` 补丁的脚本集合”，必须具备**清晰的存储层次抽象、可验证的数值契约与可插拔的调度策略**。

### 2.1 目标软件架构：`mini-sglang-3ddram` 四层解耦设计

```mermaid
flowchart TB
    subgraph L4["L4: 调度与局部性决策层 (Scheduler & Locality Manager)"]
        SCH["Continuous Batching Scheduler<br/>Prefill/Decode 分离与混批预算"]
        RADIX["Locality-Aware Striped RadixCache<br/>前缀复用 + 热点多 Vault 复制/均衡"]
        ALLOC["Vault-Aligned Slab & 5D KV Manager<br/>2MB PNM 大页虚拟化 + 零碎片分配"]
    end

    subgraph L3["L3: 分阶段执行路由层 (Dual-Phase Execution Engine)"]
        ROUTE["Dual-Phase Attention & GEMM Router<br/>Prefill (Compute-Bound) vs Decode (Memory-Bound)"]
        GRAPH["Micro-Graph / CommandBundle Cache<br/>CUDA Graph (GPU) / 256B TC Cmd + HRB (Zixia)"]
        PROF["Unified Roofline & Cycle Telemetry<br/>Host Wall / CUDA Event / Zixia NN+DMA Cycles"]
    end

    subgraph L2["L2: 无 L2 感知算子融合层 (SRAM-Aware Fused Kernels)"]
        GEMM["PNM Direct-GEMM / Block-FP8 Linear<br/>(trsp1+pnm, 0x200000 硬件亲和)"]
        ATTN["Hybrid Attention Backends<br/>torch_native | flashinfer | zxattn 4D/5D Split-KV"]
        FUSED["SRAM-Pinned Fused Non-Linear Ops<br/>Fused Add+RMSNorm | RoPE+5D-StoreKV | SiLU&Mul"]
    end

    subgraph L1["L1: 统一硬件抽象层 (DeviceHAL)"]
        HAL["DeviceHAL Interface<br/>stream / event / mem_get_info / pnm_alloc / comm(nccl|zccl|gloo)"]
        BACK["Backends: CPU (NUMA-Pinned) | CUDA (GPU) | Zixia (PNM FPGA) | 3D-DRAM Sim"]
    end

    L4 --> L3 --> L2 --> L1
```

### 2.2 五大核心工程设计原则（直接对应可维护性与可发论文性）

1. **原则一：单一抽象的 `DeviceHAL`，拒绝条件分支蔓延**
   - 我们已在 [torch_utils.py](file:///home/wenjun/mini-sglang-3ddram/python/minisgl/utils/torch_utils.py) 迈出第一步（`get_device_module` / `device_synchronize` / `device_empty_cache`）。在 Phase 2 应进一步收束为一个轻量 `DeviceHAL` 类（支持 `CPUHAL`、`CUDAHAL`、`ZixiaHAL`），统一封装：
     - `alloc_pnm_slab(num_mp, bytes_per_mp)`（Zixia 调 `torch.ops.zixia.pnm_alloc`，CPU 可扩展 `mbind` NUMA 绑定，CUDA 回退普通显存用于对照实验）；
     - `get_topology() -> HardwareTopology(mp_count, sram_bytes, l2_bytes, align_bytes)`——让上层 Tiling、Page 分配与 Slab 对齐全部由硬件拓扑自动驱动，**零硬编码魔数**！
2. **原则二：将“内存布局（Layout）”提升为一等公民**
   - 传统推理引擎（如原版 vLLM / mini-sglang）假设所有 Tensor 都是平坦 UMA 内存。但在 3D DRAM / PNM 架构下，**物理布局决定带宽上限**：
     - 权重必须显式区分 `UMA_ROW_MAJOR`、`TC_TRSP1`、`PNM_SHARD_N`、`PNM_TRSP1_SLAB`；
     - KV Cache 必须通过 `BaseKVCachePool` 抽象同时支持 **4D UMA Paged**（用于 Prefill / Baseline）与 **5D PNM Striped Paged `[mpDim, blocks_per_mp, page_size, H_kv, D]`**（用于 Decode Split-KV），并由同一套逻辑 `page_table` 映射到 `(mp_id, local_block_id)`！
3. **原则三：利用现有 `HybridBackend` 天然实现 P/D 异构最优路径**
   - `mini-sglang` 在 [attention/base.py](file:///home/wenjun/mini-sglang-3ddram/python/minisgl/attention/base.py) 已内置 `HybridBackend(prefill_backend, decode_backend)`。这是一个绝佳的设计杠杆：只需指定 `--attention-backend zixia_prefill,zixia_pnm_decode`，即可让 Prefill 走高算力利用率 4D FlashAttn + Async DMA 双缓冲，让 Decode 走 5D PNM Split-KV PageAttention，互不妥协！
4. **原则四：内置“数值门禁（Numerical Contract）”与双端自动回放**
   - 每次替换底层算子（Triton / `zxcompute` / PNM 布局）极易引入隐蔽精度 bug（例如我们调研发现的 `rms_norm` axis=2 陷阱、GQA head 对齐错误、256B DMA padding 越界）。
   - 将本轮建立的 **Exp 1 Golden Parity Harness** 固化为标准回归门禁：任何新后端必须对 `Qwen3-0.6B`（HF FP32 Golden）满足 `CosSim >= 0.9999`、`Rel L2 <= 0.002 (FP16)`，否则禁止合入主分支。
5. **原则五：内建 Roofline 与多粒度 Profiling 探针**
   - 保持本轮在 [run_paper_benchmark.py](file:///home/wenjun/mini-sglang-3ddram/benchmark/paper_eval/run_paper_benchmark.py) 中实现的“双模式测量”规范：
     - **吞吐/延迟模式**：零主机停顿（CUDA Event / Zixia Hardware Counter），报告 Median ± 95% CI 与 p95/p99；
     - **算子归因模式**：独占调用栈计时 + 硬件 `NN/DMA` Busy Cycles + 自动计算每阶段 **FLOPs、DRAM Bytes、Arithmetic Intensity 与 % of Empirical Roofline**，让每次工程优化都有确凿的瓶瓶颈归因。

---

## 第三部分：如何发表顶会论文（问题、思路、架构、解决方案与审稿攻防）

### 3.1 目标顶会定位与核心卖点匹配

你的研究同时具备 **真实国产近存硬件原型（Zixia ZX 550 PNM FPGA）+ 完整自主可控推理引擎（`mini-sglang-3ddram`）+ 垂直键合 3D DRAM 近存体系结构洞察**，这在当前顶会中极具稀缺性（绝大多数 PIM/NMC LLM 论文全靠纯软件模拟器，缺乏真实全栈驱动与端到端 Serving 系统验证！）：

| 目标顶会（CCF-A） | 契合度 | 审稿人核心看重维度 | 论文叙事侧重点 |
| :--- | :---: | :--- | :--- |
| **ASPLOS** | ⭐⭐⭐⭐⭐ | **软硬件跨层协同**（驱动/内存管理 + 编译器/算子 + Serving 调度 + 架构洞察） | 最完美契合！突出“从真实 PNM 硬件暴露的 4 大系统断层出发，设计跨 KMD/Allocator/Scheduler/Kernel 的全栈协同引擎，实机 FPGA 验证 + 3D DRAM ASIC 投影”。 |
| **HPCA / MICRO** | ⭐⭐⭐⭐⭐ | **微架构深度、存储层次建模、Cycle 级硬件剖析、定量消融** | 强化无 L2 + 1.22 MiB VIP SRAM + 256B Async DMA + `0x200000` 硬件亲和寄存器协同，结合 Ramulator2 / 3D DRAM 垂直键合建模做架构空间探索（DSE）。 |
| **ISCA** | ⭐⭐⭐⭐ | 颠覆性架构洞察 + 大规模系统/硬件共同设计 | 若进一步提出轻量化硬件微架构扩展（如硬件支持 Sub-2MB 虚拟化近存页表或动态 Split-KV 规约网络），直冲 ISCA！ |
| **MLSys / OSDI / SOSP** | ⭐⭐⭐⭐ | **纯系统吞吐/SLO/尾延迟/真实 Serving 负载（BurstGPT/ShareGPT）** | 若系统侧重动态 Serving 调度、前缀缓存热点均衡与内存碎片消除，且在真实多卡/多节点系统上展现大幅 P99/吞吐提升，极适合 MLSys / OSDI。 |

---

### 3.2 顶会级 Motivation：用本机实测数据 + Zixia 真机事实构成严密逻辑链

一篇顶会论文的 Section 2（Motivation & Characterization）必须用**不可辩驳的实测数据**引出研究问题。我们已经在本机跑出了极具说服力的第一手证据（全部来自 [BENCHMARK_REPORT.md](file:///home/wenjun/mini-sglang-3ddram/benchmark/paper_eval/BENCHMARK_REPORT.md)）：

1. **Observation 1（生产尺度下的不可逾越带宽墙）**：
   - 在实测 A40 GPU（STREAM 持续带宽 `554.2 GB/s`，FP16 算力 `113.2 TFLOP/s`，**Roofline 拐点 `204.2 FLOP/B`**）上，小模型 `Qwen3-0.6B` 受限于 Host 发射开销（Phase 1 `17.80 ms` → Phase 3 CUDA Graph `3.12 ms`，提速 `5.71×`）；
   - 但当模型扩大至生产级 6B（`Yi-6B-200k`），即使全套 FlashInfer + CUDA Graph 也仅达 **`21.80 ms/tok`（有效带宽 `555.6 GB/s` = 100.2% 实测 STREAM 带宽上限！）**，与 `torch_native`（`22.50 ms`）仅差 3%。**结论：在传统分离式显存上，纯软件优化已撞上物理带宽天花板，必须引入 3D DRAM 近存计算（NMC/PIM）。**
2. **Observation 2（缺乏近存局部性感知的多分区并行反而劣化性能）**：
   - 本机双路 Xeon 6338 实测显示，当线程从单 NUMA（32 核）扩展到跨 2-NUMA（64 核）且缺乏显式分区分配时，**STREAM 带宽反而暴跌 `-39.0%`（`82.2 → 50.1 GB/s`）**，真实 `Qwen3-0.6B` 推理的 **Prefill TTFT 反而恶化 `+18.7%`（`476.3 → 565.3 ms`）**，Decode 2× 核心仅换来 `+10%` 吞吐。**结论：在多 Vault 3D DRAM / 多 MP PNM 上，盲目复用传统平坦 UMA 引擎会触发灾难性的跨分区流量拥塞。**
3. **Observation 3（长上下文与批处理引发 KV 带宽主导逆转）**：
   - 实测与解析模型显示：在 `bs=16, ctx=4096` 下，`Llama-3-8B` 的 **KV Cache 读流量占总 Decode 访存高达 `36.4%`**（`Qwen3-0.6B` 更达 **`86.3%`**）；在 `bs=4, p=512` 下未优化的 Attention 耗时占比冲至 `42.9%`。**结论：现有只把权重放 PIM 的方案（Weight-only PIM）在长上下文 Serving 下迅速失效，必须实现 Weight + Dynamic Paged KV 双路近存化。**
4. **Observation 4（真实近存硬件与现代 LLM Serving 框架的四大系统鸿沟）**：
   - 通过剖析真实国产 PNM 硬件 Zixia ZX 550 全栈源码，我们首次在真实硅片级软硬件栈上揭示了现有 LLM 引擎（vLLM/SGLang）移植到 3D DRAM NMC/PIM 时必然遭遇的 **四大根本矛盾**（下文 3.3 节）。

---

### 3.3 五大核心研究问题（Research Problems）与系统方案设计（长期完整版 vs. ATC 34 天裁剪版）

> **重要版本区分（2026-12-16 源码排雷后）**：
> - 下文 M1–M4 为 **6–9 个月中长期完整架构路线（需修改 `torch_zixia` / `zxcompute` C++/CUDA 算子，适合冲刺 ASPLOS / MICRO / ISCA / EuroSys）**。
> - 经 2026-12-16 源码核查，M1-A（Weight Slab）、M2（按块跨 MP 条带/副本）、M3-B（`0x200000` MP 子集打包）与 M4-B（`ZIXIAGraph` / `command_modify`）在零底层改动下均不可行（详见 [atc2027_sprint_plan_and_audit.md](file:///home/wenjun/mini-sglang-3ddram/docs/atc2027_sprint_plan_and_audit.md) §2.1 红绿灯表）。**冲刺 ATC 2027（34 天窗口）严禁铺开 M1–M4 全量，须严格执行裁剪后的 2 机制 MVP（机制 1：无 L2 显式 SRAM 融合执行流水线；机制 2：按实机 `mpDim` 门控二选一 B1/B2）**。

```mermaid
flowchart LR
    subgraph P["真实 3D DRAM / PNM 硬件约束"]
        C1["2MB 物理分区对齐<br/>(KMD NUMA_POOL_ID)"]
        C2["MP/Vault 独立近存域<br/>(0x200000 硬件亲和)"]
        C3["无硬件 L2 Cache<br/>(仅 1.22MB VIP SRAM)"]
        C4["动态多请求 Serving<br/>(Prefill/Decode/Radix)"]
    end

    subgraph S["VaultServe (mini-sglang-3ddram) 四大核心创新机制"]
        M1["M1: Vault-Aligned Unified Slab &<br/>Virtualized 5D PNM KV Table<br/>消除 2MB 碎片 (+327% -> <1%)"]
        M2["M2: Locality-Aware Striped<br/>Radix Cache + Hot Replication<br/>消除共享前缀单 Vault 热点"]
        M3["M3: Phase-Adaptive Dual-Affinity<br/>Scheduler (Prefill/Decode 协同)<br/>解决计算密集与带宽密集布局冲突"]
        M4["M4: SRAM-Resident Fused<br/>Micro-Pipeline + Cost Tiling<br/>消除无 L2 下 30-40% 中间激活溢写"]
    end

    C1 --> M1
    C2 --> M2
    C4 --> M2
    C2 --> M3
    C4 --> M3
    C3 --> M4
```

#### 核心问题 1（内存管理层）：粗粒度物理近存对齐 vs 细粒度动态张量导致的显存碎片爆炸
- **问题本质**：3D DRAM / PNM 为了保证硬件页表与通道映射效率，驱动层（如 Zixia KMD `NUMA_POOL_ID` + `cudaPNMContiguousMemAlloc`）强制每个分区按 **2 MiB 大页**对齐。当近存分区数扩展至 $M \in \{4, 8, 16\}$ 个 Vault 时，传统的逐 Tensor / 逐请求分配会产生灾难性内部碎片——我们在表 7.1 中精确量化：`Qwen3-0.6B` 逐 Tensor 分配在 4 MP 时浪费 `+33.3%`，16 Vaults 时暴涨至 **`+326.7%`**；若扩展至细粒度 MoE 专家权重或动态短序列 KV 块，有效容量损失可达 **50%–70%**！
- **创新方案（M1：Vault-Aligned Hierarchical Slab & Virtualized 5D KV Pool）**：
  1. **静态权重跨层合并 Slab**：在模型加载期按全模型或层组维度，一次性向 `pnm_alloc` 申请连续 `mpDim × aligned_slab_bytes` 物理区，在每个 MP 的连续切片内部以 256B（Async DMA 对齐边界）紧密排布各 `trsp1+pnm` 权重张量，将权重碎片压缩至 **`<1%`**（表 7.1 实测：`0.00%–2.86%`）。
  2. **虚拟化 5D Paged KV 分配器**：一次性以 2 MiB 对齐申请 `[mpDim, super_blocks, page_size, H_kv, D]` 的 5D 物理 KV 池，在引擎层维护两级逻辑页表 `logical_page_id -> (vault_id, local_block_id)`，将每个 2 MiB 物理近存大页切分为数百个细粒度 16-token 逻辑 KV 页，实现 **“硬件看是 2 MiB 零越界近存大页，调度器看是 16-token 零碎片动态 Paged KV”**。

#### 核心问题 2（前缀缓存层）：Radix Prefix Sharing 与多 Vault 带宽均衡的根本冲突
- **问题本质**：现代 Serving（多轮对话、System Prompt、Agent 树状推理）高度依赖 RadixCache（我们实验五 6.4 节实测 90% 共享前缀带来 `5.90×` CPU / `1.93×` GPU TTFT 加速）。但在多 Vault 3D DRAM 上，**前缀复用会破坏负载均衡**：若将某段热门 System Prompt 的 KV 页按传统分配器连续塞入 Vault 0，当 32 个并发请求同时 Decode 时，Vault 0 发生严重队列拥塞，而 Vault 1..M 全部闲置，Split-KV 带宽退化为单 Vault（$1/M$）！
- **创新方案（M2：Locality-Aware Striped Radix Cache with Adaptive Hot-Prefix Replication）**：
  1. **Vault-Striped Radix Node**：在 Radix Tree 插入新前缀页时，强制以轮询/周期条带策略（`vault_id = (token_pos // page_size) % mpDim`）分配物理块，确保**任意长度超过 `mpDim × page_size` 的共享前缀天然均匀跨全部 Vault 分布**，在 Decode Split-KV 时自动聚合 $100\%$ 垂直键合带宽。
  2. **短热点前缀自适应副本化（Hot-Prefix Replication）**：对于极短但访问极热的前缀根节点（长度 `< mpDim × page_size` 且 `ref_count > threshold`），利用 3D DRAM 超大容量在多 Vault 保留只读副本（Copy-on-Hot），调度器根据各 Vault 实时在途 KV 读取字节数（`inflight_bytes[v]`）动态选择负载最轻的副本 Vault 读取，**零跨 Vault 通信代价消除长尾热斜（Skew）**！

#### 核心问题 3（调度与执行层）：Prefill 计算密集 vs Decode 带宽密集的近存数据流冲突
- **问题本质**：我们实测 Exp 4 证明 Prefill 算术强度高达 `191–1349 FLOP/B`（Compute-Bound），而 Decode 仅 `1.03–3.66 FLOP/B`（Extreme Memory-Bound）。两者在 3D DRAM 近存硬件上存在尖锐冲突：
  - Decode 要求 **Weight 按列切分到各 Vault + KV 5D Split-KV + 轻量规约**，以最小化跨 Vault 流量；
  - Prefill 处理大矩阵乘（大 $M$），若强制沿 $N$ 维切得过细（如 16 Vaults）会导致每个 Vault 的 Tensor Core Tiling 碎片化、输入激活 $X$ 跨 Vault 广播开销放大，且与 Decode 混批（Chunked Prefill）时会互相挤占 Vault 带宽与 VIP SRAM！
- **创新方案（M3：Phase-Adaptive Dual-Affinity Scheduler & Dynamic Split-KV Routing）**：
  1. **双亲和执行路由**：建立基于实测 Roofline 拐点 $I_{\text{ridge}}$ 的在线代价模型——当批处理有效算术强度 $I_{\text{batch}} < I_{\text{ridge}}$（Decode / 小 Chunk）走 **PNM Direct-GEMM（`0x200000` 本地认领）+ 5D Split-KV PageAttention**；当 $I_{\text{batch}} \ge I_{\text{ridge}}$（长 Prefill）走 **Async DMA Ping-Pong 广播 + 大 Tile TC GEMM + 4D FlashAttn**。
  2. **Vault 带宽感知的连续批处理与 Split-KV 粒度自适应**：对于短上下文请求，过度跨 16 Vault 切分 KV 会导致规约开销（LogSumExp Merge）超过访存收益；引擎按序列长度 $L_i$ 动态决定参与 Split-KV 的 Vault 子集 $k_i = \min(M, \lceil L_i / L_{\min} \rceil)$，并将多个短请求**空间错峰打包（Spatial Vault Packing）**到互斥的 Vault 集合并行执行，最大化全芯片近存带宽与算力利用率！

#### 核心问题 4（微架构与算子层）：无硬件 L2 Cache 导致的中间激活 DRAM 往返风暴
- **问题本质**：Zixia ZX 550 源码明确暴露 `l2CacheSize = 0`（高度贴合逻辑层面积受限的 3D DRAM Logic Die 范式），仅提供每 Cluster `~1.22 MiB` 软件显式管理的 VIP SRAM。我们 Exp 4 实测显示，**Non-Linear 算子（RMSNorm + RoPE + StoreKV + Activation）在 `Qwen3-0.6B` Decode 中占 30%–40%**。无 L2 时，拆开的 6–8 个小 Kernel 会迫使中间激活在 DRAM 与 Cluster 间往返十余次，平白吃掉宝贵的近存带宽。
- **创新方案（M4：SRAM-Budgeted Fused Micro-Pipeline）**：
  - 构建面向 `1.22 MiB` VIP SRAM 容量约束与 256B Async DMA 对齐约束的片上流水线融合器：
    1. **Epilogue-Norm 融合**：将 `Residual Add + RMSNorm` 融合在 VIP SRAM 内单次读出/写回；
    2. **QKV-RoPE-5DStoreKV 融合**：QKV Linear 输出不落 DRAM，直接在 VIP SRAM 内完成 QK-Norm、RoPE 旋转，并由 Async DMA 直接按 `5D PNM` 页表地址异步写回对应 Vault 的 KV 槽；
    3. **Device 侧 256B Command 动态热改复用**：借鉴 Zixia `command_modify.cuh`，在 Decode 每步仅更新序列长度与 KV 基址的几个 Word，消除 Host 侧 Command 重建与 PCIe 下发开销（攻克我们实测中 0.6B 级高达 `4.36×` 的 Host 发射瓶颈）。

#### 核心问题 5（进阶差异化拓展，视时间可选）：MoE 稀疏专家的 3D DRAM 近存负载均衡
- 3D DRAM 不仅有高带宽，更有**远超 HBM 的垂直堆叠容量优势**，天然契合稀疏 MoE（如远端离线库已有的 `Mixtral-8x7B`、`Qwen4-35B-A3B-FP8`）。若在论文 Evaluation 中增加 MoE 实验，提出 **Vault-Aware Expert Placement（热专家跨 Vault 副本化 + 冷专家按共现图聚类）**，能让论文覆盖 Dense + MoE 全主流范式，显著拉高审稿评分！

---

### 3.4 致命难题破解：FPGA 主频极慢，如何写出让顶会审稿人完全信服的 Evaluation？

**这是决定你论文能否中 ASPLOS / MICRO / ISCA / HPCA 的生死线！**
如果论文直接拿 CC9100 FPGA 的实机秒数（例如 `TPOT = 60s`）去和 H100（`3 ms`）对比，必被秒拒；如果全篇只用纯软件模拟器不用真机，又白白浪费了手里稀缺的国产 PNM FPGA 原型！

顶会最认可的黄金评测范式是 **“Two-Tier Validated Evaluation（实机 Cycle 级验证 + 校准后的 ASIC/3D-DRAM 投影）”**：

#### Tier 1：Zixia FPGA 真机实测（证明系统真实可跑 + 硬件 Cycle 精确度 + 相对加速比）
在真实 FPGA 上运行 `mini-sglang-3ddram`（真实权重 `Qwen3-0.6B`、`Llama-3.2-1B`、切片版 `Llama-3-8B` 单/多层），**严禁只报墙钟秒数，必须报四大频率无关（Frequency-Invariant）硬核指标**：
1. **归一化端到端加速比（Normalized Speedup）**：在完全相同的 FPGA 硬件上，对比 `Baseline 1 (SGLang/mini-sglang UMA torch_native)` vs `Baseline 2 (Zixia Native Ops without PNM)` vs `VaultServe (Full PNM + 5D KV + Slab + Fusion)` 的相对提速倍数；
2. **硬件周期分解（Hardware Cycle Breakdown）**：利用 `VIV_CUDA_PROFILER=1` 导出 `Total Cycles`、`PF_NN_TOTAL_BUSY_CYCLES`、`ASYNC_DMA_BUSYCYCLES` 与 `Stall/Launch Cycles`，直接验证 M3/M4 降低了多少 DMA 等待周期与发射气泡；
3. **显存带宽利用率（% of Peak FPGA DRAM Bandwidth）与显存碎片率**：实测 `VaultServe` 将有效 DRAM 带宽利用率从 UMA Baseline 的 ~X% 提升至 ~Y%，并将 2 MiB 对齐碎片实测压缩至 `<1%`；
4. **端到端数值与任务准确率验证**：在真实数据集（WikiText-2 Perplexity、GSM8K / HumanEval 子集）上证明 `VaultServe` 零精度退化。

#### Tier 2：实机校准的 ASIC & 3D DRAM 投影（公平对标 H100 / A40 / 学术 SOTA）
1. **校准方法（Calibration & Validation）**：
   - 将 Tier 1 在 FPGA 上实测的**每个算子的真实 DRAM 事务字节数、DMA/TC 重叠率 $\alpha$、Kernel 启动与规约周期占比**输入周期级存储/架构仿真模型（如基于 **Ramulator 2.0** 建模垂直键合 3D DRAM 多 Vault 时序与能量，或自研实机校准的分析-仿真混合模型）；
   - 首先用模型反向预测 FPGA 实测的 Cycle 数与本地 NVIDIA A40 实测的毫秒数（我们已有 `Qwen3-0.6B` 与 `Yi-6B` 的全套 A40 真机实测数据！），证明模型误差 **`< 5%–10%`**——**这一步“双实机交叉校准（FPGA + A40）”会让审稿人彻底信服你的投影精度！**
2. **公平多维度对比（Baselines & Workloads）**：
   - **硬件对照**：本地实测 NVIDIA A40 (GDDR6)、NVIDIA H100 SXM (HBM3, 3.35 TB/s)、Zixia ASIC Target (4-MP, 4 TB/s)、3D DRAM NMC (8-Vault 8 TB/s & 16-Vault 16 TB/s)；
   - **学术 SOTA 对照**：`vLLM / SGLang (GPU)`、`Vanilla Zixia UMA`、`Weight-Only PIM (类 AttAcc/NeuPIMs 策略)`、`VaultServe (Weight+5D-KV Full PNM)`；
   - **真实 Serving Trace**：使用开源真实到达轨迹 **ShareGPT / BurstGPT / Azure LLM Inference Trace**（Poisson / 真实时间戳到达），评测 **Goodput（在 TTFT & TPOT SLO 约束下可支撑的最大 QPS）**、**P99 尾延迟**、**前缀命中率敏感性**与 **能效比（Tokens/Joule）**！

---

### 3.5 Reviewer #2 尖锐质疑预演与逐条防御手册

| # | Reviewer #2 典型致命质疑 | 提前准备的硬核防御策略 |
| :-: | :--- | :--- |
| **Q1** | *“你们只在慢速 FPGA 原型上跑了 0.6B/1B 模型，凭什么说明 8B–70B 在 ASIC 3D DRAM 上也有效？”* | **双轨实证**：(a) FPGA 实机跑通完整 0.6B/1B 全模型 + **7B/8B/32B 单层真实形状（Full-Width Single-Layer）硬件 Cycle 实测**（逐层线性累加即可精确复现大模型行为，且单层只需几秒！）；(b) 用 FPGA + A40（已实测 6B）双实机校准的 Ramulator2/Roofline 模型预测 8B/32B/70B，并公布校准误差 `<8%`。 |
| **Q2** | *“和 AttAcc (ASPLOS'24)、NeuPIMs (ASPLOS'24)、IANUS (ASPLOS'24) 相比，你们的新意在哪里？”* | **四大明确区隔**：(a) 现有 PIM 论文多为静态 Batch 模拟器研究，**忽视了现代 Continuous Batching + PagedAttention + Radix Prefix Cache 带来的动态碎片与热点斜倾问题**；(b) 现有工作多为 Weight-only 或 KV-only 静态划分，我们针对真实 PNM 硬件约束（2MB 对齐 + 无 L2 + 硬件亲和寄存器）提出了 **Slab 虚拟化 + 条带化 Radix 副本 + 双亲和调度**；(c) 我们提供了**端到端可运行的真实引擎与真实硬件栈验证**。 |
| **Q3** | *“你们的 Slab 分配器不就是简单的内存池吗？系统创新度够吗？”* | 强调它绝非普通 malloc pool：它解决的是 **硬件 2 MiB NUMA 分区边界 × 硬件 `0x200000` Block 亲和索引 × 256B Async DMA 对齐 × 动态 16-token Paged KV 回收/前缀共享** 四重约束耦合下的虚拟化映射问题，并用实验量化其在 16 Vaults 下省下高达 3× 显存且不破坏本地性。 |
| **Q4** | *“热点前缀复制（Hot-Prefix Replication）会不会吃光显存容量？”* | 设定严格容量上限（如仅对总显存 `<2%` 的 Top-K 极短高频根前缀节点开启按需复制，且由 LRU 随时零代价回收副本），在消融实验中给出 **“+1.5% 容量开销换取 P99 TPOT 降低 35%+”** 的清晰 Pareto 曲线。 |
| **Q5** | *“多 Vault Split-KV 的规约（Reduction）与跨 Vault 通信开销在你们模型里算进去了吗？”* | 必须诚实计入！在模型与实机中明确拆分 **本地近存访存周期 + 跨 Vault LogSumExp/AllReduce 通信周期**，并展示 M3 的 **动态 Split-KV 子集选择（Spatial Vault Packing）** 如何自适应避开短序列规约负收益区间。 |
| **Q6** | *“为什么选 `mini-sglang` 而不是直接改官方 `vLLM` 或大版 `SGLang`？”* | `mini-sglang` 保留了完整现代 LLM Serving 核心机制（Continuous Batching、Chunked Prefill、Paged KV、RadixCache、Overlap Scheduling、CUDA Graph），代码量却精简 20×（~3,300 行），既消除工程冗余、使调度与内存策略改动完全透明可复现，又能直接在本地 CPU / A40 / 远端 Zixia FPGA 三端统一对比（我们已实测其 A40 6B Decode 达到 100% 实测 GDDR6 带宽上限，证明 Baseline 绝非弱基线！）。 |

---

### 3.6 6–9 个月可执行科研与投稿时间表（Milestone Roadmap）

| 时间窗口 | 阶段目标 | 核心交付物与可量化里程碑 |
| :--- | :--- | :--- |
| **Month 1（当前已完成前置）** | **Phase 1 FPGA 首通 + 局部性基线建库** | ✅ 本地 Phase 1 改造与 35 项测试完成<br/>✅ 本地 Xeon + A40 顶会基线 Benchmark 完成<br/>🔲 预约 FPGA，完成 L0–L4 首通与 `Qwen3-0.6B` Golden 精度对齐 |
| **Month 2** | **Phase 2 原生算子与无 L2 融合** | 接入 `torch.ops.zixia.linear`、`flash_attn_varlen_forward`、`rms_norm` 与 3 个 Triton 融合内核；在 FPGA 上实测 Cycle 级算子分解，验证无 L2 融合收益 |
| **Month 3–4** | **Phase 3 `VaultServe` 核心机制研发** | 实现 M1（Unified Slab + 5D PNM KV Pool）、M2（Striped RadixCache + 热点副本）、M3（Phase-Adaptive Dual-Affinity Router）；完成 0.6B/1B 全模型与 8B 单层 FPGA 真机 Cycle 测试 |
| **Month 5** | **双实机校准仿真与全套消融实验** | 基于 Ramulator 2.0 搭建 3D DRAM 垂直键合投影模型，完成 **FPGA + A40 双实机误差校准（<10%）**；跑完 ShareGPT/BurstGPT Serving Goodput、碎片、热点、扩展性全套消融 |
| **Month 6** | **论文撰写、图表打磨与 Artifact 整理** | 按顶会双栏模板完成全文（重点打磨 Fig.1 Motivation Roofline、Architecture 图、Breakdown 堆叠柱图、Goodput-SLO 曲线与 Ablation 阶梯图）；打包可复现 Artifact 代码库 |
| **Month 7–8** | **内部预审、补强实验与冲刺投稿** | 找导师/同门按 Reviewer #2 清单做 2 轮严苛 Mock Review，补齐长尾/敏感性实验，冲刺 **ASPLOS / HPCA / MICRO / ISCA / MLSys** 截稿期！ |

---

## 附录：本轮本地已落地资产索引

- **Phase 1 Zixia 适配源码（17 文件）**：核心包括 [torch_utils.py](file:///home/wenjun/mini-sglang-3ddram/python/minisgl/utils/torch_utils.py)、[engine/config.py](file:///home/wenjun/mini-sglang-3ddram/python/minisgl/engine/config.py)、[engine/engine.py](file:///home/wenjun/mini-sglang-3ddram/python/minisgl/engine/engine.py)、[engine/graph.py](file:///home/wenjun/mini-sglang-3ddram/python/minisgl/engine/graph.py)、[scheduler/scheduler.py](file:///home/wenjun/mini-sglang-3ddram/python/minisgl/scheduler/scheduler.py)、[models/weight.py](file:///home/wenjun/mini-sglang-3ddram/python/minisgl/models/weight.py)、[kernel/radix.py](file:///home/wenjun/mini-sglang-3ddram/python/minisgl/kernel/radix.py)、[attention/cpu.py](file:///home/wenjun/mini-sglang-3ddram/python/minisgl/attention/cpu.py)、[attention/__init__.py](file:///home/wenjun/mini-sglang-3ddram/python/minisgl/attention/__init__.py)、[server/args.py](file:///home/wenjun/mini-sglang-3ddram/python/minisgl/server/args.py) 及 6 个纯 PyTorch 算子分发文件。
- **单元测试与回归门禁**：[test_zixia_phase1.py](file:///home/wenjun/mini-sglang-3ddram/tests/cpu/test_zixia_phase1.py)（含全套 Mocked `torch.zixia` 分发、Radix 离线回退一致性、`safetensors` CPU 中转、FP16 `torch_native` E2E 测试）。
- **顶会级评测套件与原始结果**：
  - 评测脚本：[run_paper_benchmark.py](file:///home/wenjun/mini-sglang-3ddram/benchmark/paper_eval/run_paper_benchmark.py)、[numa_worker.py](file:///home/wenjun/mini-sglang-3ddram/benchmark/paper_eval/numa_worker.py)、[generate_report.py](file:///home/wenjun/mini-sglang-3ddram/benchmark/paper_eval/generate_report.py)
  - 评测报告与原始数据：[BENCHMARK_REPORT.md](file:///home/wenjun/mini-sglang-3ddram/benchmark/paper_eval/BENCHMARK_REPORT.md)、[paper_benchmark_results.json](file:///home/wenjun/mini-sglang-3ddram/benchmark/paper_eval/results/paper_benchmark_results.json)、[cross_backend_e2e.csv](file:///home/wenjun/mini-sglang-3ddram/benchmark/paper_eval/results/cross_backend_e2e.csv)、[batch_scaling.csv](file:///home/wenjun/mini-sglang-3ddram/benchmark/paper_eval/results/batch_scaling.csv)、[context_scaling.csv](file:///home/wenjun/mini-sglang-3ddram/benchmark/paper_eval/results/context_scaling.csv)
- **Zixia 硬件调研、真机实测、连接规范与 ATC 2027 冲刺审计文档**：
  - [fpga_empirical_exploration_report.md](fpga_empirical_exploration_report.md)（**2026-12-19 真机全栈探索、微基准、17 项硬件计数器、Triton 融合与 L0–L3/单层 5 级消融完整报告**）
  - [accelerator_guide.md](accelerator_guide.md)（含 12/16 第 7 节源码排雷与 12/19 第 8 节真机修正）
  - [how_to_connect_to_fpga.md](how_to_connect_to_fpga.md)
  - [atc2027_sprint_plan_and_audit.md](atc2027_sprint_plan_and_audit.md)（ATC 2027 审计、分支 B2 真机锁定结论与日程）
