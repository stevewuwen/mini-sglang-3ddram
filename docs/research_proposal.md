# mini-sglang-3ddram 研究方案与阶段性进展总览

> **文档说明与事实边界**
> - **更新日期**：2026 年 12 月 19 日（基于仓库提交 `abea705` 及 **2026-12-19 Zixia FPGA 真机全栈实测**）
> - **适用场景**：开题/中期汇报、导师沟通、顶会论文立项与工程研发总纲
> - **实证依据**：本地隔离实测报告 [BENCHMARK_REPORT.md](../benchmark/paper_eval/BENCHMARK_REPORT.md) 与 [benchmark/cpu/RESULTS.md](../benchmark/cpu/RESULTS.md)；**Zixia FPGA 真机全栈实测报告 [fpga_empirical_exploration_report.md](fpga_empirical_exploration_report.md)**；Zixia 源码审计 [accelerator_guide.md](accelerator_guide.md)、[atc2027_sprint_plan_and_audit.md](atc2027_sprint_plan_and_audit.md) 及验证套件 [test_zixia_cmodel.py](../tests/zixia/test_zixia_cmodel.py)。文中严格区分**真机实测已落地成果**、**解析投影**与**中长期规划机制**。

---

## 一、研究背景

### 1.1 LLM 推理的物理带宽墙与算存比失衡
大语言模型（LLM）自回归推理存在显著的双阶段异构特征：
- **Prefill（首字生成）阶段**：并行处理完整输入序列，算术强度高达 `191–1349 FLOP/B`，属于典型的 **Compute-Bound（计算密集型）**；
- **Decode（逐词生成）阶段**：每步仅生成 1 个 token，需完整读取模型权重与历史 KV Cache，在 `bs=1` 时算术强度低至 **`1.03–1.16 FLOP/B`**，属于极端的 **Memory-Bound（访存带宽密集型）**。

在传统分离式显存 GPU 上（如本机实测 NVIDIA A40 46 GiB GDDR6：持续 STREAM 带宽 `554.2 GB/s`，FP16 实测算力 `113.17 TFLOP/s`，**Roofline 拐点高达 `204.2 FLOP/B`**），单请求 Decode 低于硬件拐点近 `200×`，超过 99% 的计算单元处于空转。当模型扩展至 6B+ 生产尺度（如 `Yi-6B-200k`），即便启用全套软件优化（FlashInfer + CUDA Graph），有效带宽也已触及 `555.6 GB/s`（实测 STREAM 带宽上限的 `100.2%`），纯软件优化空间彻底耗尽。

### 1.2 垂直键合 3D DRAM 近存计算与国产去 L2 / PNM 硬件原型
- **3D DRAM 近存计算（NMC/PIM）**：通过垂直键合将多层 DRAM 与逻辑层紧耦合，按多 Vault/Channel 并行释放 **`8–16 TB/s`** 级近存聚合带宽（相对 A40 提升 `14.8×–29.6×`，相对 H100 HBM3 仍有 `2.4×–4.9×` 优势）以及远超 HBM 的存储容量，是打破 Decode 带宽墙与长上下文 KV 瓶颈的根本架构路径。
- **真实国产硬件原型平台（Zixia / ZX 550 / CC9100 FPGA）**：本研究依托真实国产 Zixia 全栈软硬件生态（KMD `zxgpu.ko` → UMD `libzixia.so` → `zxcc` LLVM 编译器 → `zxcompute`/`zxlib` 算子库 → `torch_zixia` PrivateUse1 + Triton 3.4.0）。其硬件微架构具备以下与 3D DRAM Logic Die 高度同构的关键特征：
  1. **去硬件 L2 Cache（`l2CacheSize = 0`）**，改用每 Cluster `~1.22 MiB` 软件显式管理的 **VIP SRAM（Scratchpad）**；
  2. **三引擎异步协同**：CC（向量标量核）+ TC/NN（256B 定长命令驱动矩阵核）+ **片内 Async DMA（256B 对齐双缓冲）**；
  3. **全栈 PNM（Processing Near Memory）通路**：KMD `NUMA_POOL_ID` 多 MP 物理内存分区（`mpDim ∈ {1, 2, 4}`）、2 MiB 大页硬对齐的 `cudaPNMContiguousMemAlloc`，以及通过 `__ldcv(0x200000)` 读取硬件 `MPBLOCK_COUNTER` 寄存器动态绑定本地分区的 `PNM_Turbo_Enable` 原语。

### 1.3 研究载体选择与学术界空白
当前顶会中绝大多数 PIM/NMC LLM 研究（如 AttAcc、NeuPIMs、IANUS 等）停留在静态 Batch 纯软件模拟器阶段，缺乏面向现代在线 Serving（Continuous Batching、Chunked Prefill、Paged KV Cache、Radix Prefix Cache）的全栈系统设计与真实软硬件验证。

本研究以精简透明（~5,000 行 Python）且完整保留现代 LLM Serving 核心机制的 `mini-sglang` 为基座，构建 **`mini-sglang-3ddram`（VaultServe）**，实现 **CPU（NUMA 绑定）/ NVIDIA GPU / Zixia CMODEL & FPGA** 三端统一评测与软硬件跨层协同优化。

---

## 二、现有问题

结合本地实测数据与 Zixia 全栈源码排雷审计，将现代 LLM Serving 引擎部署到去 L2 / 多分区近存（PNM / 3D DRAM）硬件时，存在五大系统级断层：

1. **平坦 UMA 引擎在多分区近存架构上的局部性崩塌**
   - 现有推理引擎假设平坦统一显存（UMA）。本机双路 Xeon 6338 实测表明：缺乏显式分区分配时，线程从单 NUMA（32 核）扩展至跨双 NUMA（64 核），STREAM 持续带宽反而从 `82.2 GB/s` 暴跌至 `50.1 GB/s`（**`-39.0%`**），真实 `Qwen3-0.6B` Prefill TTFT 反恶化 **`+18.7%`**。在多 MP / 多 Vault 架构上直接复用传统引擎将导致跨分区流量拥塞。
2. **大 Batch / 长上下文下 KV Cache 带宽主导逆转，Weight-Only PIM 失效**
   - 在 `bs=16, ctx=4096` 场景下，`Llama-3-8B` 的 KV 读流量占总 Decode 访存高达 **`36.4%`**，`Qwen3-0.6B` 更达 **`86.3%`**；`bs=4, p=512` 时未优化 `torch_native` Attention 耗时占比冲至 **`41.7%–42.9%`**。仅将权重近存化无法满足真实长上下文 Serving 需求，必须实现 **Weight + Dynamic Paged KV 双路近存化**。
3. **2 MiB 物理近存大页对齐与细粒度动态张量间的显存碎片灾难**
   - 驱动层为保障硬件页表与通道映射效率，强制每 MP 分区按 **2 MiB** 对齐。逐 Tensor 朴素分配在分区数扩展时产生灾难性内部碎片：实测建模显示 `Qwen3-0.6B` 在 4 MP 时浪费 **`+33.3%`**，在 16 Vaults 时暴涨至 **`+326.7%`**（细粒度 MoE 专家与动态短 KV 块碎片损失更严重）。
4. **去硬件 L2 Cache 导致的中间激活 DRAM 往返风暴与带宽悬崖**
   - Zixia 无 L2 Cache，而实测 `Qwen3-0.6B` Decode 中 Non-Linear 访存算子（RMSNorm + RoPE + StoreKV + Activation）占比高达 **`30%–40%`**；FPGA 102 板实测 CC 直访 DRAM 带宽仅 `1.37–2.39 B/cyc`，而片内 Async DMA 可达 `6.0–10.26 B/cyc`（**3–5× 带宽悬崖**）。小算子拆开执行迫使激活张量在 DRAM 与 Cluster 间往返十余次。此外，小模型还受制于 Host 发射气泡（A40 上 CUDA Graph 相对无 Graph 提速 `4.36×`）。
5. **现有真机 Serving 栈与底层硬件能力严重割裂**
   - 远端既有 `sglang` 在 Zixia 上仅接入 3 个原生 op（`linear`、`linear_qnt`、`rms_norm`），全程走低效 `torch_native` Attention，未用 `trsp1`/`pnm` 与融合算子（`Qwen3-0.6B` 生成 5 tokens 需 `388.46s`）。
   - 同时，底层 4D Prefill FlashAttn（`flash_attn_varlen_forward`）与 5D Head-Sharded Decode PageAttention（`flash_attn_varlen_func`）存在物理布局撕裂；上层 RadixCache 共享前缀在多 Vault 下亦可能引发单分区热点倾斜。

---

## 三、研究方案

总体采用 **“四层解耦架构 + 三阶段工程推进 + 双轨论文策略（短期精简冲刺 vs 中长期完整架构）+ 双层校准评测”**。

### 3.1 目标软件架构：`mini-sglang-3ddram` 四层解耦设计

```mermaid
flowchart TB
    subgraph L4["L4: 调度与局部性决策层 (Scheduler & Locality Manager)"]
        SCH["Continuous Batching Scheduler<br/>Prefill/Decode 分离、Chunked Prefill 与批处理预算"]
        RADIX["Prefix Cache & Locality Manager<br/>离线纯 PyTorch Radix / (长期) Striped Radix + 热点副本"]
        ALLOC["Memory & KV Pool Manager<br/>DMA-Aware Page Size / (长期) Vault-Aligned Slab & 5D KV"]
    end

    subgraph L3["L3: 分阶段执行路由与遥测层 (Dual-Phase Execution Engine)"]
        ROUTE["Dual-Phase Execution Router<br/>Prefill (Compute-Bound) vs Decode (Memory-Bound)"]
        PROF["Unified Roofline & Hardware Counter Telemetry<br/>Host Wall / CUDA Event / VIV_CUDA_PROFILER 17 项硬件计数"]
    end

    subgraph L2["L2: 去 L2 感知算子融合层 (No-L2 Scratchpad-Aware Kernels)"]
        GEMM["Layout-First Linear<br/>torch.ops.zixia.linear + matmul_weight_cvt (trsp1 / pnm)"]
        ATTN["Hybrid Attention Backends<br/>torch_native | FlashInfer | Zixia 4D Prefill + 5D Decode"]
        FUSED["VIP SRAM 驻留非 tt.dot Triton 融合内核 (warp_size=64)<br/>FusedAddRMSNorm | FusedSiLUMul | FusedRoPEAndStoreKV"]
    end

    subgraph L1["L1: 统一硬件抽象层 (DeviceHAL)"]
        HAL["Unified DeviceHAL<br/>init / stream / synchronize / mem_get_info / pnm_alloc / comm(nccl|zccl|gloo)"]
        BACK["Backends: CPU (NUMA-Pinned) | CUDA (GPU) | Zixia (CMODEL / FPGA)"]
    end

    L4 --> L3 --> L2 --> L1
```

### 3.2 三阶段工程落地与双轨论文路线

| 阶段 / 路线 | 核心任务与交付目标 | 当前状态 |
| :--- | :--- | :--- |
| **Phase 1：全栈可移植闭环与真机首通** | `PrivateUse1` 通用设备抽象、`--device zixia`、纯 PyTorch 离线 Radix、`safetensors` CPU 中转、无 `transformers` 本地加载、`torch_native` GQA、原生 `linear`/`rms_norm` 安全分发与真实 FPGA L0–L3 端到端对拍 | **已完成（2026-12-19 真机实测全通 ✅）**：本地 35 单测全绿 + 真机 FPGA `test_zixia_cmodel.py` 4/4 全绿 + **L3 真实 28 层 `Qwen3-0.6B` 5/5 逐 token 对齐 CPU FP32 Golden**（`gen5=197.01s`，快于远端官版 `sglang` 近 2×） |
| **Phase 2：原生算子替换、多 MP 就绪 5D KV 与去 L2 融合** | CPU 侧 `dtype` 转换、`trsp1+pnm` 布局（含 tied `lm_head` 影子权重）、多 MP 5D `ZixiaKVCache`、Hybrid P/D `ZixiaAttentionBackend`、3 个阶段自适应无 L2 Triton 融合核、消除 D2D `copy_()` 与 Pinned Sampler（兼治 `B≥2` 大词表 `argmax` 损坏） | **已全部合入主干并完成 28 层全模型真机验收（2026-12-19–20 ✅）**：`pytest` 9/9 全绿；28 层 `Qwen3-0.6B` 短上下文稳态 TPOT **`8.92–9.07 s`**（Mean `9.22 s`，**`4.02×`**，**反超 `modelzoo 9.44 s`**），`gen5 58.44 s`（较 `sglang 388.46 s` 快 **`6.65×`**）；`B=4, Sk=256` 28 层 Decode `L3→L5 2.35×`（`31.33 s → 13.30 s`）；详报告见 [zixia_phase2_implementation_and_eval.md](zixia_phase2_implementation_and_eval.md) |
| **Phase 3A：短期精简冲刺轨（ATC 2027，分支 B2-强化态，零底层 C++ 侵入）** | 2026-12-19 真机 L0 探针确认当前比特流 `mpDim == 1`、`multi_processor_count == 1`、`~5.0 MHz`，**正式锁定分支 B2-强化态**：<br/>• **机制 1**：无 L2 字节阈值感知融合流水线（`FusedRoPE+StoreKV` `27.65×` 周期、`FusedSiLUMul` `6.10×`、`FusedAddRMSNorm` Decode Triton `3.53×` vs Prefill Async DMA `4.72×` 反转路由）+ 消除 3 大系统拷贝悬崖；<br/>• **机制 2（分支 B2）**：DMA-Aware `page_size` 与批调度协同（实证 `ps=16→256` 使 5D PA 周期降 `3.27×`、DMA 降 `3.56×`、TC 读降 `16×`）；<br/>• 三道熔断线已提前解除/达标（详见 [atc2027_sprint_plan_and_audit.md](atc2027_sprint_plan_and_audit.md)）。 | **分支 B2 已锁定并完成真机单层铁证，进入全模型集成与数据冻结期** |
| **Phase 3B：中长期完整架构轨（VaultServe，6–9 月，冲 ASPLOS / MICRO / HPCA / EuroSys）** | 修改 `torch_zixia` / `zxcompute` C++ 底层，系统落地四大机制：<br/>• **M1**：Vault-Aligned Unified Weight Slab + 虚拟化 5D PNM KV Pool（消除 2 MiB 对齐碎片至 `<1%`）；<br/>• **M2**：Locality-Aware Striped RadixCache + 热点短前缀按需副本；<br/>• **M3**：Phase-Adaptive Dual-Affinity 调度路由；<br/>• **M4**：VIP SRAM 融合微流水线 + Device 侧命令热改复用；<br/>• 结合 Ramulator 2.0 3D DRAM 垂直键合仿真与稀疏 MoE 专家放置扩展（详见 [zixia_fpga_porting_and_paper_roadmap.md](zixia_fpga_porting_and_paper_roadmap.md)）。 | **中长期架构路线图已定型** |

### 3.3 “双层验证”评测范式（破解 FPGA 慢主频软肋）
- **Tier 1：Zixia FPGA 真机频率无关实测**
  - 模型组合：`Qwen3-0.6B`、`Llama-3.2-1B` 全模型端到端 + **`Llama-3-8B` 全宽单层参数扫描**（单层仅 ~2s，覆盖 `bs ∈ {1,4,8,16}`、`seqlen ∈ {256,1024,4096}`、`page_size ∈ {16,64,256}`）。
  - 5 级同构消融阶梯：`SGLang-Zixia (torch_native)` → `mini-sglang (torch_native)` → `+ Native Linear(trsp1) & RMSNorm` → `+ Native Paged/Flash Attention` → `+ No-L2 Triton Fusion + 机制 2 (B1/B2)`（附 `ModelZoo` 静态图参照上限）。
  - 核心指标：启用 `VIV_CUDA_PROFILER=1` 采集 **17 项硬件级计数器**（`GPUTOTALCYCLES`、`GPUBUSYCYCLES`、`PF_NN_TOTAL_BUSY_CYCLES`、`ASYNC_DMA_BUSYCYCLES`、`TOTAL_SRAM_READ/WRITE`、**真实片外 `TOTAL_READ/WRITE_BANDWIDTH (MByte)`** 与 `READ/WRITE_LATENCY`），汇报归一化周期加速比与真实片外 DRAM 字节缩减量。
- **Tier 2：FPGA + A40 双实机校准缩放模型**
  - 用 FPGA 实测 DRAM 事务字节、DMA/TC 重叠率与本地 A40（已实测 0.6B & 6B）交叉校准解析/仿真模型（证明双机误差 `<10%`），用于公平外推至 Zixia ASIC（4 TB/s）与 3D DRAM（8–16 TB/s）及回放真实 ShareGPT Serving Trace。

---

## 四、技术挑战

经源码深查与 Zixia CMODEL 实跑排雷，本项目面临三类硬核技术挑战：

### 4.1 底层驱动、算子库硬约束与实测 Bug
1. **PNM 编译与分配器边界限制**：
   - 远端当前预编 `libzximpl.so` 携带 `-DSIMULATED_PNM=1`（须以 `ZX_DEVICE_TYPE=SOC` 重编才激活真硬件 `0x200000` 寄存器）；
   - `matmul_weight_cvt.cpp` 实际调用 UMA `at::empty` 而非 `cudaPNMContiguousMemAlloc`，Python 无 `set_weight_layout_flags` API，且 `matmul_plan.cu` 按单权重 2 MiB 硬算 `b_offset_mp`，零 C++ 改动无法实现多权重 Unified Slab。
2. **5D PNM PageAttention 语义与运行时限制**：
   - `torch.ops.zixia.flash_attn_varlen_func` 仅支持 Decode（`max_seqlen_q=1`）与 FP16，`page_block_size <= 256`；其 5D 布局实际是**按 `H_kv` 头切分 MP 而非按序列块切分 MP**，阻断了零底层改动的块级条带化 Radix；
   - 每次调用含 1 次同步 D2H `cudaMemcpy`（破坏图捕获）与单线程串行 `combine_kernel` 规约；4D Prefill `flash_attn_varlen_forward` 明确拒绝 5D KV。
3. **只读硬件分发与无 Python Graph 绑定**：
   - `0x200000` 为只读硬件寄存器，不支持上层指定激活部分 MP 子集（`k_i < mpDim`）；
   - `torch_zixia` 虽编出 `ZIXIAGraph.cpp.o`，但未暴露 Python 绑定接口。
4. **CMODEL / 算子隐蔽 Bug（commit `a0fe4f8` 实测暴露）**：
   - `zxcompute` `mha_run.cu`/`attention.cu` 的 `PlanCache` 存在**悬空 `mask_ptr` Bug**（缓存首次临时 `attn_mask` 指针不更新，后续命中直接引发 MMU Page Fault）；
   - `torch.ops.zixia.rms_norm` 底层忽略非连续 stride（3D QK-Norm / split 切片未 `.contiguous()` 则输出乱码）；
   - `torch_zixia.set_device()` 不触发 `_lazy_init()`，且 `zxcompute` 部分算子发射在 `stream=nullptr`，使用非默认流会产生乱序竞态；
   - Zixia CMODEL/FPGA 上 `WarpMergeSort`/multinomial 采样与 RoPE `pow/einsum/trig` 初始化极慢或不稳定；Triton 后端 `warp_size=64`（非 32），且复杂 `tt.dot`（如 FP8 / GDN）在 `make_llir` 失败。

### 4.2 去 L2 存储层次与 P/D 异构的数据流协同难题
- 如何在仅 `1.22 MiB` VIP SRAM 容量、256B Async DMA 对齐和规避 `tt.dot` lowering 缺陷的前提下，确定最优算子融合粒度；
- 如何在 `page_size` 与 Chunked Prefill 调度中平衡 KV 内部碎片与 Async DMA 高带宽门槛，并弥合 4D Prefill 与 5D Decode 的布局鸿沟。

### 4.3 评测方法学与远端共享环境运维挑战
- **慢主频评测公信力**：FPGA 原型 `Qwen3-0.6B` TPOT ~`9.44s`、`Llama-3-8B` TPOT ~`71.76s`（墙钟等效 ~`223 MB/s`），必须通过频率无关硬件计数器与系统级洞见证明普适学术价值，避免沦为“工程移植报告”；
- **运维阻塞点**：远端离线无外网、根分区 `/` 与 `/root/model` 磁盘满至 `0 B`（需清理残留 26.3 GB 压缩包）、`torch_zixia` 近期切回旧分支 `test_sglang`（缺失 4D `flash_attn_varlen_forward`）、板卡实装 `mpCount` 待上机实测、以及重启后须确认寄存器偏移 `0x0` bit 11 清零以防计数器全返回 `0xFFFFFFFF`。

---

## 五、核心技术

### 5.1 已在仓库落地的核心技术
1. **PrivateUse1 多后端统一抽象与 Zixia 安全运行时**（[torch_utils.py](../python/minisgl/utils/torch_utils.py)、[engine.py](../python/minisgl/engine/engine.py)）
   - 统一封装 `get_device_module` / `device_synchronize` / `device_empty_cache` / `is_zixia_available` 及自动导入；在共享 CMODEL 服务器自动隔离每用户 `TMPDIR`，杜绝 `libvsiGPGPU.so` 临时 `.spv/.so` 权限与命名冲突。
   - 显式调用 `dev_mod.init()` 再 `set_device`，并绑定 `default_stream` 保障 ATen 与 `zxcompute` 内核严格保序；预留 `zccl` 多卡通信分发。
2. **Zixia 原生算子安全分发与底层 Bug 规避**
   - **显式 `linear_forward` 分发**（[linear.py](../python/minisgl/layers/linear.py)、[embedding.py](../python/minisgl/layers/embedding.py)）：统一路由线性层与 `ParallelLMHead` 至 `torch.ops.zixia.linear`，弥补 `torch_zixia` 未 patch `F.linear` 的缺口。
   - **Stride-Safe RMSNorm 封装**（[norm.py](../python/minisgl/layers/norm.py)）：`_rmsnorm_zixia` 强制 `.contiguous()` 再调用 `torch.ops.zixia.rms_norm`，并以 `x_f * x_f` 替代 `pow(2)`，彻底修复 3D QK-Norm 非连续视图越界。
   - **Zixia-Safe PagedAttention 路径**（[cpu.py](../python/minisgl/attention/cpu.py)）：显式 `repeat_interleave` GQA 扩展 + Zixia 专用 FP32 加性掩码计算路径，绕过 `zxcompute` `PlanCache` 悬空 `mask_ptr` 引起的 MMU Page Fault。
   - **RoPE CPU 预构建与 Host 协同采样**（[rotary.py](../python/minisgl/layers/rotary.py)、[sample.py](../python/minisgl/engine/sample.py)）：CPU 侧一次性构造 `cos/sin` 表再搬运至加速卡；小张量 `[bs, vocab]` 的 Top-k/Top-p 采样由 Host CPU 协同完成 FP32 精确采样。
3. **全链路离线零依赖支持**
   - **纯 PyTorch 向量化 Radix 匹配回退**（[radix.py](../python/minisgl/kernel/radix.py)）：离线无 `tvm_ffi` 时自动无缝降级，端到端零性能损耗；
   - **`safetensors` CPU 中转权重加载**（[weight.py](../python/minisgl/models/weight.py)）、**无 `transformers` 本地配置/分词加载器**（[hf.py](../python/minisgl/utils/hf.py)）以及零侵入内存态临时网络代理 [fpga_proxy](../fpga_proxy/README.md)。
4. **CPU C++ PagedAttention 与隔离式 Roofline 评测框架**
   - 实现 CPU C++ PagedAttention 算子与演化基准（[benchmark/cpu/](../benchmark/cpu/)）；
   - 构建独立子进程隔离、无主机停顿 `torch.cuda.Event` 计时、STREAM/GEMM Roofline 标定与算子独占归因自动化评测套件（[run_paper_benchmark.py](../benchmark/paper_eval/run_paper_benchmark.py)、[numa_worker.py](../benchmark/paper_eval/numa_worker.py)）。

### 5.2 Phase 2–3 设计中的核心创新技术
1. **No-L2 Scratchpad-Aware 执行流水线**：针对 `warp_size=64` 与 `1.22 MiB` VIP SRAM 编写 `FusedAddRMSNorm`、`FusedSiLUMul`、`FusedRoPEAndStoreKV` 三个非 `tt.dot` Triton 融合微内核，配合 `matmul_weight_cvt(trsp1)` 预排布与 Hybrid P/D 原生 Attention，将非 Linear 激活往返流量由片外 DRAM 迁入片上 SRAM。
2. **双门控近存 / DMA 协同机制**：多 MP 场景下构建 4D Prefill ↔ 5D Head-Sharded PNM KV 融合写回桥接（B1）；单 MP 场景下实施 DMA-Aware `page_size` 与 Batch/Chunk 联合调度（B2）。
3. **中长期 VaultServe 全栈近存机制（M1–M4，需 C++ 协同）**：Vault-Aligned Unified Weight Slab + 虚拟化 5D KV 页表、Striped RadixCache + 热点短前缀按需副本、Roofline 驱动的双亲和 P/D 执行路由，以及 17 项硬件计数器驱动的双实机校准模型。

---

## 六、实验结果

以下汇总目前已完成的功能验证、本地实测与解析建模结果（原始数据位于 `benchmark/paper_eval/results/` 与 `benchmark/cpu/`）：

### 6.1 功能闭环与 Golden 数值精度对拍（Exp 1 + 单测 + CMODEL）
- **自动化回归测试**：本地 Phase 1 Zixia 适配测试 [test_zixia_phase1.py](../tests/cpu/test_zixia_phase1.py) **35/35 全绿**；真实 Zixia CMODEL 验证套件 [test_zixia_cmodel.py](../tests/zixia/test_zixia_cmodel.py) 覆盖 L0 探针、L1 8 类算子精度对拍、以及 L2 真实 `safetensors` 的 Llama 与 Qwen3（QK-Norm + GQA + Chunked Prefill + RadixCache）贪婪解码与 CPU FP32 Golden 逐 token 对齐。
- **HuggingFace FP32 数值对拍（真实权重 `Qwen3-0.6B`，5 条跨领域 Prompt）**：
  - `cpu_torch_native_fp32`：**`CosSim = 1.000000`、`Rel L2 = 0.00000`、Top-1 与 24-token 贪婪生成 100.0% 逐 token 一致**，严格证明引擎零实现误差。
  - **FP16 vs BF16**：所有 FP16 配置（Zixia 主力精度）相对 L2 误差仅 **`0.00143–0.00173`**，比 BF16（`0.01170–0.01203`）**低约 7.2 倍**；`cuda_torch_native_fp16` Top-1 命中 100%、24-token 一致率 `99.2%`。

### 6.2 硬件 Roofline 标定与跨 NUMA 局部性崩塌实证（Exp 2 & Exp 5.3）

| 硬件平台 | 持续 STREAM 带宽 | FP32 / BF16 / FP16 峰值 (GFLOP/s) | Roofline 拐点 |
| :--- | ---: | ---: | ---: |
| Xeon 6338 单 NUMA（32 核 `0-31`） | **82.2 GB/s** | 2748.4 / 755.4 / 345.5 | 33.4 (FP32) / 9.2 (BF16) |
| Xeon 6338 跨 2-NUMA（64 核 `0-63`） | **50.1 GB/s (-39.0%)** | 2150.7 / 689.4 / 541.0 | 42.9 (FP32) / 13.7 (BF16) |
| NVIDIA A40 (46 GiB GDDR6) | **554.2 GB/s** | 18062.1 / 114814.1 / 113168.4 | **204.2 FLOP/B (FP16)** |

- **真实推理 NUMA 局部性劣化**：`Qwen3-0.6B` BF16 线程从单 NUMA 32 核扩至跨双 NUMA 64 核后，Prefill TTFT 从 `476.30 ms` **恶化至 `565.29 ms`（`+18.7%`）**，2× 核心在 Decode 仅带来 `+10%` 吞吐（`23.8 → 26.2 tok/s`）。

### 6.3 跨框架对比、Phase 1→2→3 演进与 6B 物理带宽墙（Exp 3）

| 模型与配置（NVIDIA A40 FP16, `p=256, d=32`） | Batch | TTFT (ms) | TPOT (ms) | Decode (tok/s) | 相对基线 / 关键结论 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `Qwen3-0.6B` HF CUDA | 1 | 27.66 | 26.44 | 37.8 | 参照基准 |
| `Qwen3-0.6B` Phase 1 `torch_native` | 1 | 18.18 | 17.80 | 56.2 | 比 HF 快 **1.49×** |
| `Qwen3-0.6B` Phase 2 `FlashInfer` | 1 | 14.92 | 13.58 | 73.6 | 相对 Phase 1 提速 **1.31×** |
| `Qwen3-0.6B` Phase 3 `FI + CUDA Graph` | 1 | 14.74 | **3.12** | **320.7** | 相对 Phase 2 提速 **4.36×**、Phase 1 **5.71×**、HF **8.48×** |
| `Qwen3-0.6B` Phase 1 `torch_native` | 4 | 29.10 | 28.74 | 139.2 | 逐请求 Python 循环开销放大 |
| `Qwen3-0.6B` Phase 2 `FlashInfer` | 4 | 15.53 | 14.18 | 282.0 | 相对 Phase 1 提速 **2.03×** |
| `Qwen3-0.6B` Phase 3 `FI + CUDA Graph` | 4 | 15.47 | **3.33** | **1201.6** | 相对 Phase 1 提速 **8.63×**（`bs=16` 达 **3908.5 tok/s**） |
| `Yi-6B-200k` Phase 1 `torch_native` | 1 | 39.51 | 22.50 | 44.5 | 有效带宽 `538.3 GB/s` |
| `Yi-6B-200k` Phase 3 `FI + CUDA Graph` | 1 | 40.58 | **21.80** | **45.9** | 有效带宽 **`555.6 GB/s`（100.2% 实测 STREAM 上限）**，撞物理带宽墙 |

- **CPU 精度倒挂实证**：Xeon 6338 上 `Qwen3-0.6B` Prefill `FP32`（`216.1 ms`）远快于 `FP16`（`726.3 ms`），而 Decode 阶段发生完全反转——`FP16`（`39.58 ms`）快于 `BF16`（`41.79 ms`）与 `FP32`（`50.36 ms`），实证 Prefill 算力受限 vs Decode 访存带宽受限。

### 6.4 算子独占分解与 CPU C++ PagedAttention 实测收益（Exp 4 + CPU Benchmark）
- **算子热点归因**：
  - `bs=4, p=512` `torch_native` Decode 中，**Attention 占比达 `41.7%`（CPU）/ `42.9%`（GPU）**，接入融合 PagedAttention 后骤降至 `11.7%`（**5.9× 提速**）；
  - `Qwen3-0.6B` Decode 中 **Non-Linear 算子（RMSNorm + RoPE + StoreKV + Activation）合计占 `30%–40%`**（6B 模型 Linear 占 `62%–84%`），为 Zixia 去 L2 融合提供定量优先级依据。
- **CPU C++ PagedAttention 收益**（Xeon 6338）：单算子 Decode 相比纯 PyTorch 提速 **`3.58×–37.49×`**（BF16 `bs=8, k=512, ps=1` 达 `37.49×`，FP32 `bs=8, k=512, ps=16` 达 `22.14×`）；端到端 `bs=4` 共享前缀 Decode 吞吐提速 **`1.40×`**（`101.97 → 143.07 tok/s`），Attention 耗时占比从 `35.9%` 降至 `10.3%`。

### 6.5 Radix Prefix Cache 消融与离线纯 PyTorch 回退验证（Exp 5.4）
- **前缀复用收益**（`Qwen3-0.6B, bs=4, p=512, d=16`，90% 共享前缀）：CPU TTFT 提速 **`5.90×`**（`3020.2 → 512.3 ms`），GPU TTFT 提速 **`1.93×`**（`29.06 → 15.09 ms`，TPOT 同步微降 `6.2%`）。
- **纯 PyTorch 回退开销**：`fast_compare_key` 纯 PyTorch 实现即便在 `16,384 tokens` 长键比对时仅需 **`39.6–65.6 μs`**（`<0.07 ms`，占 TTFT `<0.05%`），端到端性能与 C++ `tvm_ffi` 统计完全重合。

### 6.6 2 MiB 碎片建模与 3D DRAM Roofline 解析投影（Exp 6）
- **2 MiB 对齐碎片与 Slab 压缩效果**：

| 模型 (FP16 权重) | 2 / 4 / 8 / 16 分区逐 Tensor 碎片浪费 | Unified Slab 浪费 |
| :--- | :--- | :--- |
| `Qwen3-0.6B` (840 MiB) | `+6.7%` / **`+33.3%`** / **`+113.3%`** / **`+326.7%`** | **`0.00%–2.86%`** |
| `Yi-6B` (10560 MiB) | `+0.6%` / `+1.8%` / `+6.7%` / **`+16.4%`** | **`0.00%`** |
| `Llama-3-8B` (13312 MiB) | `0.0%` / `0.0%` / `0.0%` / **`+7.7%`** | **`0.00%`** |
| `Qwen3-32B` (59520 MiB) | `+0.2%` / `+1.5%` / `+3.2%` / **`+6.7%`** | **`0.00%`** |

- **3D DRAM Decode 吞吐上限解析投影（`bs=16, ctx=4096`, FP16）**：
  - `Llama-3-8B`（KV 读占 `36.4%`）：Xeon 上限 `44.0` → A40 上限 `375.8` → H100 `2271.3` → Zixia-4MP (4 TB/s) `2777.0` → 3D-DRAM 8V/16V **`5554.1 / 11108.1 tok/s`**；
  - 整体上，8–16 TB/s 垂直键合 3D DRAM 相对实测 A40 可提供 **`14.8×–29.6×`** Decode 吞吐上限跃迁，相对 H100 HBM3 仍具 **`2.4×–4.9×`** 带宽优势。
### 6.7 Zixia FPGA 真机全栈实测结果（2026-12-19 实测，详表见专项报告）
- **硬件规格与带宽谱实测**：本机实装 PCIe Gen5 x16（Synopsys `0x16c3:0xabcd`）、`1 MP × 1 Cluster @ ~5.0 MHz`、`64 GiB` 显存、`L2=0`、`VIV_CUDA_PROFILER=1` 17 项硬件计数有效。实测揭示三大隐藏系统悬崖：Pageable D2H `0.29 MB/s` vs Pinned D2H `219.7 MB/s`（**`363×–750×`**）、连续 D2D `copy_` `0.60 MB/s` vs CC `51.3 MB/s` / TC `trsp1` **`378.5 MB/s`（`75.7–86.4 B/cycle` = 67.5% AXI 理论峰值）**、设备侧 `bf16→fp16` 转换慢 CPU **`1,124×`**。
- **L0–L3 端到端真机闭环**：`tests/zixia/test_zixia_cmodel.py` **4/4 全绿**（`71.79 s`）；L3 真实 28 层 `Qwen3-0.6B` 采用 CPU-cast 加载仅需 **`11.65 s`**（`1.241 GiB`），TTFT `47.08 s`、TPOT `37.05 s`、`gen5 = 197.01 s`（快于远端官版 `sglang` `388.46 s` 近 **2×**），生成 `[12095, 13, 576, 6722, 315]`（`' Paris. The capital of'`）与 CPU FP32 Golden **5/5 = 100% 精确一致**。
- **核心机制真机硬件周期实证（`B=4, Sk=256`）**：
  - **无 L2 融合与反转定律**：`FusedRoPEAndStoreKV` 硬件周期提速 **`27.65×`**（14→1 kernel，`0.00000` 误差）；`FusedSiLUMul` 提速 **`1.39×–6.10×`**；`FusedAddRMSNorm` 实证 Decode 小批 Triton 胜 `3.53×` 墙钟 / `1.32×` 周期，而 Prefill 大批原生 Async DMA `rms_norm` 反胜 Triton **`4.72×` 周期**。
  - **DMA-Aware 页大小红利**：5D `flash_attn_varlen_func` 较 `torch_native` 提速 **`6.37×–140.48×`**（误差 `≤5e-5`）；仅将 `page_size` 从 `16 → 64 → 256` 就使总周期降 **`3.27×`**、`ASYNC_DMA_BUSYCYCLES` 降 **`3.56×`**、TC 读流量降 **`16×`**。
  - **全宽单层 5 级消融**：`Qwen3-0.6B` 硬件周期从 `59.62M → 1.40M`（**`42.58×` 周期 / `32.81×` 墙钟**，L3→L5 净增 **`3.24×`**）；`Llama-3-8B` 从 `133.23M → 6.81M`（**`19.56×` 周期 / `19.27×` 墙钟**，TC 利用率 `nnC/busyC` 从 **`9.3% → 82.7%`**，层有效带宽 **`67.5 B/cycle`**）。

  - **Phase 2 主干全模型端到端验收（2026-12-20）**：全部多 MP 就绪 Phase 2 改造已合入 `python/minisgl/` 并通过 **9/9 真机回归**；真实 28 层 `Qwen3-0.6B` 全模型短上下文稳态 TPOT 降至 **`8.92–9.07 s`**（Mean `9.22 s`，较 Phase 1 `37.05 s` 快 **`4.02×`**，反超官方静态图 `modelzoo 9.44 s`），`gen5` 降至 **`58.44 s`**（较官方 `sglang 388.46 s` 快 **`6.65×`**），5/5 Token 100% 精确一致；4 并发 E2E Serving（France/Germany/Japan/Italy）4/4 完美输出；`B=4, Sk=256` 完整 28 层 Decode `L3_ps16 31.33 s → L4_ps16 23.60 s → L5_ps64 15.02 s → L5_ps256 13.30 s`（净增 **`2.35×`**，折合 **`3.33 s/tok`**）。

---

## 七、相关仓库文档与代码索引
- **Zixia FPGA Phase 2（多 MP 就绪）代码合入与全模型验收报告（2026-12-20 新建）**：[docs/zixia_phase2_implementation_and_eval.md](zixia_phase2_implementation_and_eval.md)
- **Zixia FPGA 真机全栈探索与实测报告（2026-12-19 新建）**：[docs/fpga_empirical_exploration_report.md](fpga_empirical_exploration_report.md)
- 硬件全栈调研与源码排雷：[docs/accelerator_guide.md](accelerator_guide.md)
- FPGA 环境连接与安全红线：[docs/how_to_connect_to_fpga.md](how_to_connect_to_fpga.md)
- 全栈移植 Runbook 与中长期论文路线图：[docs/zixia_fpga_porting_and_paper_roadmap.md](zixia_fpga_porting_and_paper_roadmap.md)
- ACM ATC 2027 极限冲刺审计与裁剪日程：[docs/atc2027_sprint_plan_and_audit.md](atc2027_sprint_plan_and_audit.md)
- 本地顶会级性能评测报告：[benchmark/paper_eval/BENCHMARK_REPORT.md](../benchmark/paper_eval/BENCHMARK_REPORT.md)
- CPU C++ 算子优化评测报告：[benchmark/cpu/RESULTS.md](../benchmark/cpu/RESULTS.md)
- Phase 1 单测与 Zixia CMODEL 验证套件：[tests/cpu/test_zixia_phase1.py](../tests/cpu/test_zixia_phase1.py)、[tests/zixia/test_zixia_cmodel.py](../tests/zixia/test_zixia_cmodel.py)
