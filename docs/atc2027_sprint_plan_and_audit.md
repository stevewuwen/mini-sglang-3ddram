# ACM ATC 2027 极限冲刺（34 天）：源码排雷审计、路线图裁剪、客观投稿评估与实机执行方案

> **文档基准与事实边界声明**
> - **制定日期**：2026 年 12 月 16 日
> - **目标截稿日**：ACM ATC 2027 硬截稿日 **2027 年 1 月 19 日 AoE**（北京时间 **2027 年 1 月 20 日 19:59**，无延期，距制定日共 **34 天**；扣除 9–10 天写作修图，实际编码与真机实验窗口仅约 **3 周**，须于 **2027 年 1 月 9 日晚 24:00 冻结核心数据**）。
> - **实证依据**：本文所有技术边界均来自 2026-12-16 对远端 `lsw-dev` 容器的严格只读源码/日志核查（完整证据链见 [accelerator_guide.md](file:///home/wenjun/mini-sglang-3ddram/docs/accelerator_guide.md) 第 7 节）以及本地已完成基线（[BENCHMARK_REPORT.md](file:///home/wenjun/mini-sglang-3ddram/benchmark/paper_eval/BENCHMARK_REPORT.md)）。
> - **明确区分**：下文所有论断均标注「源码/日志实证」「待上机实测」或「架构推演」。

---

## 1. 2026-12-16 源码排雷关键发现速览（推翻原路线图的高危实证）

### 1.1 上机前必须立刻清除的 3 个运维阻塞红警
1. **根分区与模型盘已彻底写满（`0` 字节可用）**「日志/命令实证」：
   - `/` 与 `/root/model`（`/dev/nvme1n1p1`，1.8T）可用空间为 **`0B`（100%）**；`/root/code`（`/dev/nvme0n1p5`）仅剩 `11G`。
   - `/root/model/modelscope/models/` 内残留 `Qwen3.5-2B/4B/9B.tar.gz` 约 26.3 GB 未清理归档。不先清理将无法写 Triton/Inductor 缓存及实验日志。
2. **`torch_zixia` 已于 12 月 16 日被切回旧分支**「源码实证」：
   - 当前编译安装为 `test_sglang`（`ac6f6ef`，`pip show torch-zixia` 为 `1.0.0+gitac6f6efc`），较先前调研的 `cf9abff` **缺少** `torch.ops.zixia.flash_attn_varlen_forward`（4D Paged Prefill）、`recurrent_gated_delta_rule` 及 3D `matmul_weight_cvt`。
3. **当前已安装的 `zxcompute` 以 `-DSIMULATED_PNM=1` 编译**「源码实证」：
   - `/root/code/zxcompute/build/src/**/flags.make`（2026-12-16 09:57 编译安装至 `VCC_SDK_SOC/lib/libzximpl.so`）全部带 `-DSIMULATED_PNM=1`。
   - 根因见 `/root/code/zxcompute/cmake/FeatureFlags.cmake:12-27`：仅 `ZX_DEVICE_TYPE=SOC` 或 `PALLADIUM` 时才开启 `-DSIMULATED_PNM=0`（真硬件 `0x200000` 寄存器 + 2 MiB 硬件对齐）；`CMODEL`/`FPGA`/未设置均退化为软件模拟 PNM。

### 1.2 六大技术假设的源码级“现实边界”

| 核查维度 | 关键实证结论 | 源码 / 日志证据路径 |
| :--- | :--- | :--- |
| **1. 硬件规格 & `cmodel`** | • KMD `config_pnm_param` 支持 `pnm_node_nums ∈ {1,2,4}`；芯片库含 `0x9100/1009100/3009100`（1/2/4 MP × 1 Cluster）与 `0x9700/9800`（7/8 Clusters/MP）；**但本机 `XH410G-106-B0` 实际 `mpCount` 与 Cluster 数「待上机实测」**。<br/>• `modelzoo` 实机 `Qwen3-0.6B` TPOT `9.44s`、`Llama-3-8B` TPOT `71.76s`（墙钟等效 ~223 MB/s）；FPGA 102 板实测 **CC 直访 `1.37–2.39 B/cyc` vs Async DMA `6.0–10.26 B/cyc`（3–5× 带宽红利）**。<br/>• **无预编 `VCC_SDK_CMODEL`**；且 CMODEL 不支持 `cudaPNMContiguousMemAlloc` 与 HMM，22M 元素单算子需 378s，仅适合微型单算子正确性回归。 | `kmd/.../gc_hal_kernel_platform.h:65-93`、`gc_hal_kernel_video_memory.c:2693-2715`、`zixia_commons/.../gc_feature_database.h`、`modelzoo/logs/`、`FusedPostConvPrep_checklist.md:873-915, 1078`、`pnm_utils.h:25-26`、`hal.cpp:709` |
| **2. 远端 `sglang` 现状** | • 已跑通 `Qwen3-0.6B`（5 tok 耗时 `388.46s`）与 `Llama-3.2-1B`（`c=2, in=4, out=4`，`mean_tpot=43.55s`）。<br/>• 仅接入 3 个原生 op（`linear`、`linear_qnt`、`rms_norm`），**未启用 `trsp1`/`pnm`、原生 Attention、CUDA Graph 与 `torch.compile`**。<br/>• 暴露实坑：`torch.ops.zixia.rms_norm` 忽略非连续 stride，须先 `.contiguous()`。 | `/root/code/run_model_matrix.sh`、`/root/code/matrix/results.jsonl`、`/root/code/sglang_1214_2_4_4.jsonl`、`sglang/.../unquant.py:165`、`layernorm.py:562-570` |
| **3. M1（Weight Slab & 5D KV）** | • **Weight Slab 零 C++ 改动不可行**：`matmul_weight_cvt.cpp:72-74` 调 UMA `at::empty` 而非 `cudaPNMContiguousMemAlloc`；Python 无 API 给 `pnm_alloc` slice 附加 `ZixiaBackendMeta`；`zxcompute` `matmul` 按单权重 2 MiB 硬算 `b_offset_mp`。<br/>• **5D `page_attention` 已暴露为 `torch.ops.zixia.flash_attn_varlen_func`**，但仅支持 Decode（`max_seqlen_q=1`）+ FP16，`page_block_size <= 256`（测过 `64`/`256`），且 **5D MP 维是按 `H_kv` 头切分而非按块切分**（`h < head_k_per_mp * mpDim` 直接 `exit(EXIT_FAILURE)`）；4D Prefill 与 `reshape_and_cache_flash` 均拒绝 5D KV。 | `torch_zixia/.../RegisterZixiaOps.cpp`、`matmul_weight_cvt.cpp:72-100`、`linear.cpp:27-28`、`page_attn.cpp:23-105`、`paged_attention.cu:67-103`、`paged_attention_plan.cu:73-83`、`zxattn_flash_attention_varlen_wrapper.cu:124-136`、`reshape_and_cache_flash.cu:31` |
| **4. M2 & M3（Radix 副本 & MP 子集）** | • **M2 物理不成立**：`paged_attention_metadata_kernel.cuh:58-62` 注释掉了 `cur_mp != block_mp`，仅按 `block_idx % MAX_CLUSTER_NUM` 在 MP 内刚性切分 Cluster，不支持把块映射到指定 `mp_id`。<br/>• `paged_attention_run.cu:57-115` 每次执行 **1 次同步 D2H `cudaMemcpy` + 4 个 Kernel**，且 `combine_kernel` 用单线程 `threadIdx.x==0` 串行规约。<br/>• **M3 Spatial Vault Packing 不可行**：`pnm.cuh:42-50` 的 `0x200000` 为只读硬件动态分发寄存器，无法指定激活子集 `k_i < mpDim`。<br/>• Prefill/Decode 共享 `trsp1+pnm` 权重可跑（`DIRECT_MM_PIPELINE_M` 与 `SPLITK_CHUNKX` 均支持），但 `tuning_tiling.cu:133,155` 强制 `min_split_n = mp_num` 且 dotop 拒绝 `pnm`。 | `paged_attention_metadata_kernel.cuh:58-70`、`paged_attention_run.cu:57-115`、`paged_attention_kernel.cu:296-350`、`pnm.cuh:42-50`、`matmul_kernel_chunkx.cuh:61-69`、`tuning_tiling.cu:133,155`、`linear_layout.py:29-34` |
| **5. M4（Triton 融合 & 图捕获）** | • **非 `tt.dot` Triton 融合高可行**：实机 `profiler_falcon3_1B` 已跑通多类 `triton_poi_fused_*`（`warp_size=64`）；`Add+RMSNorm`/`SiLU+Mul`/`RoPE+StoreKV` 可避开 `tt.dot` 限制。<br/>• **无开箱 Python Graph 捕获**：UMD 虽有 `cuGraph*`、`torch_zixia` 编了 `ZIXIAGraph.cpp.o`，但 Python 无绑定且 `paged_attention` 的同步 D2H 拷贝破坏捕获；`command_modify.cuh` 为算子内部原语；HRB/SQLite 缓存均不消每步 Host 发射开销。<br/>• 实测 `zixia::weight_layout_flags` 高频调用 508 次即占 3.70%（1.349s）时间。 | `triton/backends/zixia/compiler.py:144-335`、`driver.py:581,630`、`modelzoo/profiler/profiler_falcon3_1B...txt`、`torch_zixia/__init__.py`、`umd/.../drv_api.cpp:15444-16521`、`hrb_queue.cpp`、`05-command-cache.md` |
| **6. 硬件 Profiling 能力** | • **`VIV_CUDA_PROFILER=1` 开箱输出 17 项逐 Kernel/MP/Cluster 硬件计数**：含 `GPUTOTALCYCLES`、`GPUBUSYCYCLES`、`PF_NN_TOTAL_BUSY_CYCLES`、`ASYNC_DMA_BUSYCYCLES`、`TOTAL_SRAM_READ/WRITE`、**真实片外 `TOTAL_READ/WRITE_BANDWIDTH (MByte)`** 与 `READ/WRITE_LATENCY (cycle)`。<br/>• 唯一运维前提：确认重启后偏移 `0x0` bit 11 已清零。 | `zixia/umd/gpcl/hal/counter_profiler.cpp:577-755, 1372-1373`、`zxcompute/doc/weight_host_register_setup.txt` |

---

## 2. ACM ATC 2027 资深 PC（Reviewer #2）严苛审计与裁剪方案

### 2.1 34 天可行性红绿灯对照表

| 路线图模块 | 34 天状态 | 核心判据 | 处置决策 |
| :--- | :--- | :--- | :--- |
| Phase 1 首通 + 原生 `linear(trsp1)` + `rms_norm` | **[绿灯]** | 开箱可用（注意 `rms_norm` `.contiguous()`） | **保留（W1 必达）** |
| `VIV_CUDA_PROFILER=1` 17 项硬件计数采集 | **[绿灯]** | 开箱可用（需查 bit 11）；直接给 DRAM MB 与 SRAM/DMA/NN 周期 | **保留（全文核心实证支柱）** |
| M4-A：3 个非 `tt.dot` 无 L2 Triton 融合算子 | **[绿灯偏黄]** | 实机已验证 `triton_poi_fused_*`；注意 `warp_size=64` | **保留为核心机制 1 主力** |
| 原生 4D Paged FlashAttn（`flash_attn_varlen_forward`） | **[黄灯]** | 需确认 `torch_zixia` 切回 `cf9abff` 或迁入 `test_sglang` | **保留（W1–W2 关键依赖）** |
| M1-B & M3-A：5D Head-Sharded PNM KV + P/D `trsp1+pnm` | **[黄灯 / 单 MP 则黑灯]** | 依赖实机 `mpDim >= 2` 与重编 `SIMULATED_PNM=0` | **设为条件分支 B1（由 Day 1 L0 门控）** |
| M1-A：Unified Weight Slab | **[红灯]** | 需改 `torch_zixia` + `zxcompute` `matmul_plan.cu` 跨 MP 步长 | **34 天内直接砍掉**（可仅作 Motivation 微基准量化碎片） |
| M2：Striped RadixCache + 热点副本 | **[红灯 / 黑灯]** | 与 `page_attention` 按 Head 切分 MP 语义冲突 | **34 天内直接砍掉** |
| M3-B：Spatial Vault Packing（MP 子集） | **[红灯 / 黑灯]** | `0x200000` 寄存器硬件只读分配，无法指定 MP 子集 | **34 天内直接砍掉** |
| M4-B：`ZIXIAGraph` / `command_modify.cuh` | **[红灯]** | 无 Python 绑定 + `page_attention` 同步 D2H 拷贝破坏捕获 | **34 天内直接砍掉** |
| Ramulator 2.0 3D DRAM 仿真 + MoE 扩展 | **[红灯]** | 工期超支 4–6 周且易被 ATC 批纯仿真凑数 | **34 天内直接砍掉**（换轻量解析双机校准模型 ≤15% 篇幅） |

### 2.2 论文主线重定位与 MVP 收敛（彻底消除 Overclaim）

1. **故事重定位（从“假 3D DRAM”转向“真去 L2 / 近存加速器 Serving 系统”）**：
   - **严禁宣称**用当前非 3D DRAM 的慢速 FPGA“验证了垂直键合 3D DRAM 架构”。
   - **重定位主线**：**《面向真实去 L2 / 显式 Scratchpad + Async DMA（及近存分区）硬件约束的实用 LLM 推理系统设计与真机剖析》**。3D DRAM / 未来高带宽 ASIC 仅作 *Discussion / Analytical Projection*（严格控制 **真机实测 ≥ 80%，解析缩放外推 ≤ 15–20%**）。
2. **强行收敛为 2 个 3 周内真能做完的 ATC 核心机制**：
   - **核心机制 1（必做）：No-L2 Scratchpad-Aware Execution Pipeline（去 L2 显式片上存储感知执行流水线）**
     - Hybrid P/D 原生 Attention 接入（消灭 `torch_native` 逐请求循环与拷贝）+ 3 个非 `tt.dot` Triton 融合微内核（`FusedAddRMSNorm`、`FusedSiLUMul`、`FusedRoPEAndStoreKV`）+ Layout-First 权重管理（`trsp1`）+ 热路径零冗余（消除 `rms_norm` 无效拷贝与高频元数据查询）。
     - 用 17 项硬件计数器直接证明：**片外 DRAM 读写总字节（MB）真实骤降 + 流量迁入 VIP SRAM + TC/DMA 重叠率与端到端周期加速**。
   - **核心机制 2（Day 1 `L0` 实测 `mpDim` 门控二选一）**：
     - **分支 B1（若 `mpDim >= 2` 且 `SIMULATED_PNM=0` 可用）**：**Head-Sharded PNM Co-Design**——构建 4D Prefill ↔ 5D Head-Sharded PNM KV 融合写回桥接（`FusedRoPEAnd5DStoreKV`）+ 实测并自适应决策 Prefill vs Decode 共享 `trsp1+pnm` 权重的跨 MP Tiling 与规约代价。
     - **分支 B2（若 `mpDim == 1` 或真 PNM 不可用）**：**DMA-Aware Page/Batch Co-Scheduling**——利用实证发现的去 L2 硬件 CC 直访（1.4 B/cyc）与 Async DMA（10 B/cyc）之间的 3–5× 带宽悬崖，在调度器与 KV 池层联合优化 `page_size`（16/64/256）与 Batching/Chunked Prefill 粒度，实测量化“KV 内部碎片 vs Async DMA 周期带宽利用率”的真实 Pareto 最优边界。
3. **最小完备公平评测设计**：
   - **5 级同构消融阶梯**（彻底规避弱基线质疑）：
     1. `SGLang-Zixia (torch_native)`（远端既有工业界现状）
     2. `mini-sglang (torch_native)`（同构对照，证明引擎壳无水分）
     3. `+ Native Linear (trsp1) & Native RMSNorm`
     4. `+ Native Paged/Flash Attention`
     5. `+ No-L2 Triton Fusion + 机制 2（B1 或 B2）`
     - 附参照上限：`ModelZoo (torch.compile + FlashAttn)` 静态图离线基线。
   - **模型尺度策略**：全模型端到端（`Qwen3-0.6B`、`Llama-3.2-1B`，验证 Golden 精度/PPL 与完整周期分解）+ **大模型单层全宽真机实测**（`Llama-3-8B` 单层仅 ~2s，扫遍 `bs ∈ {1,4,8,16}`、`seqlen ∈ {256,1024,4096}`、`page_size ∈ {16,64,256}`）+ **FPGA + A40 双实机校准的轻量 Roofline 缩放模型**（误差 `<10%`，仅 1 节）。

---

## 3. 客观评估：这套工作究竟能不能发在 ATC 上？

> 本节抛开滤镜，严格按 **ATC（CCF-A 系统顶会，录用率长期约 15%–18%）** 的真实审稿标准给出诚实评估。

### 3.1 结论先行
- **能发吗？** —— **技术题材完全够格上 ATC，但受限于“34 天极限工期 + 尚无确认的机时/多 MP 硬件状态”，冲刺 ATC 2027 属于“高风险搏击”而非“稳拿”**。
- **客观概率分档（前提是按本文彻底去 Overclaim、转向真实去 L2/近存系统叙事）**：
  | 最终在 1 月 9 日冻结的数据质量 | ATC 2027 预估录用概率 | 审稿人典型画像 |
  | :--- | :---: | :--- |
  | **情景 A（理想态，B1 跑通）**：`mpDim >= 2` + `SIMULATED_PNM=0` + `Qwen3-0.6B/1B` 全模型 + `Llama-3-8B` 单层全宽 + 5 级消融实测 4–8× 周期加速 + 17 项硬件 Counter 实证 DRAM 字节大幅下降 + 完整多请求 Serving（Continuous Batching / Prefix Cache） | **40% – 55%**（强 Borderline→Weak Accept 区间，需写作极佳） | 赞赏“罕见的真实国产 PNM/去 L2 硅片原型 + 扎实系统剖析 + 可复现引擎”，可能追问 ASIC 绝对吞吐与更大模型多卡扩展 |
  | **情景 B（务实态，B2 跑通）**：`mpDim == 1`（或未开真 PNM），完全聚焦“去 L2 显式 Scratchpad + Async DMA 加速器的 LLM Serving 系统”，通过原生 Attention + 3 个 Triton 融合 + DMA-Aware Page/Batch 调度拿到 4–8× 实机周期加速 + 硬件 DRAM/SRAM 字节铁证 | **25% – 40%**（Borderline，极依赖 Characterization 深度与系统抽象的普适性） | 认可工程扎实与实机 Counter 证据，但部分审稿人会质疑“单板单 MP 的架构洞见是否足够 general，算子融合/PagedAttention 在 GPU 上已常见” |
  | **情景 C（踩坑态）**：只跑通 Phase 1 + 原生 Linear/RMSNorm，缺少融合/原生 Attention 或只拿慢主频墙钟秒数凑数、硬讲 3D DRAM 仿真 | **< 5%**（几乎必拒） | 秒拒：工程移植报告（engineering porting report）+ 假硬件 Overclaim |

### 3.2 冲刺 ATC 的三大硬优势 vs 四大硬伤

- **三大硬优势（为什么值得拼一把）**：
  1. **稀缺的真实非 CUDA 异构硬件原型**：ATC 审稿人极度偏爱**真实硬件实测系统**（痛恨纯模拟），绝大多数 LLM-NMC/PIM 论文只有模拟器，而你手里有真实跑通全栈驱动、算子、Triton 与 17 项硬件 Counter 的国产去 L2/PNM 硬件原型。
  2. **17 项硬件 Counter 是极强杀手锏**：直接给出 `TOTAL_READ/WRITE_BANDWIDTH (MByte)`、`TOTAL_SRAM_READ/WRITE`、`PF_NN_TOTAL_BUSY_CYCLES`、`ASYNC_DMA_BUSYCYCLES`，能把“无 L2 架构下每项系统优化到底省了多少 MB 真实 DRAM 流量”拍在审稿人脸上，彻底绕开 FPGA 慢主频软肋。
  3. **扎实的前置基础**：本地 Phase 1 代码与 A40/Xeon 基线（`BENCHMARK_REPORT.md`）已就绪，不需要从零写推理引擎。

- **四大硬伤（必须清醒面对）**：
  1. **“系统创新度（Novelty）”是最大生死关**：ATC 不是移植报告会。如果你的贡献读起来像“把 SGLang 移植到国产卡并接了几个现成算子 + 写了 3 个经典融合 kernel”，Reviewer #2 会立刻给 **Reject（lack of systems novelty / incremental engineering）**。**破局关键**：必须把论文升华成**“面向去 L2 显式 Scratchpad+DMA 架构的通用 LLM Serving 抽象与定量系统法则”**——用真机 Counter 揭示传统 GPU Serving 假设（隐式 L2、小 Page、平坦 UMA、高频小算子）在去 L2 硬件上为何系统性崩塌，并抽象出可泛化至同类去 L2 NPU/TPU/PIM 加速器的设计原则（如 `Layout-First`、SRAM 预算驱动融合边界、DMA 阈值感知 Page/Batch 权衡）。
  2. **FPGA 慢主频限制真实并发 Serving 规模**：ATC 极看重真实到达分布（ShareGPT/BurstGPT）下的 Goodput 与 P99 尾延迟。FPGA 跑 1 个 0.6B token 要 ~9s，不可能在真机上跑数千请求的长时间 Trace！必须坦诚采用“真机小批次实测 + 真实单层全宽扫描 + 双机校准 Trace 回放（用真机实测的每步周期表驱动真实 ShareGPT 到达调度仿真）”，但这一折中在部分严苛系统审稿人眼里仍有被扣分风险。
  3. **34 天时间窗口毫无容错冗余**：任何一次环境故障（磁盘满、驱动挂、重编 `torch_zixia`/`zxcompute` 失败、预约排队 3 天、Triton 后端神秘报错）都可能直接吃掉 1 周。
  4. **单人作战的写作与修图压力**：9–10 天从零写完 12 页双栏高水准英文系统论文 + 6–8 张高质量图表 + 导师修改，需要极强的时间纪律。

### 3.3 理性建议：Go / No-Go 三道硬熔断线与备选 CCF-A 赛道

- **决策原则**：**先按“冲刺 ATC 2027”启动 W0，但严格执行三道硬熔断线**——绝不因为沉没成本硬交一篇半成品低分稿（浪费审稿周期与声誉）：
  1. **熔断线 1（2026-12-21 24:00）**：仍未拿到有效 FPGA 机时，或 `/dev/nvme1n1p1` 磁盘未清理完成无法跑通 L0–L3 → **立即熔断**。
  2. **熔断线 2（2026-12-26 24:00）**：仍未在真机跑通 `Qwen3-0.6B` Golden 对齐 + 至少 1 个原生 Attention 后端 + `VIV_CUDA_PROFILER=1` 非 `0xFFFFFFFF` 有效硬件计数 → **立即熔断**。
  3. **熔断线 3（2027-01-04 24:00）**：2 个核心机制在真机上的周期级综合收益相比同构 `mini-sglang torch_native` `< 2.0×`，或 Triton 融合在 Zixia 编译器深坑中未收敛 → **立即熔断**。
- **若触发熔断，你的工作一点都不会浪费——反而会变得更强**：
  - 将已拿到的真机首通、Counter 剖析与融合成果作为地基，增加 2–3 个月时间补齐 **C++ 层真正的 Unified Weight Slab（改 `matmul_plan.cu` 自定义 `b_offset_mp`）+ 真正的跨 MP/Block 调度或 `ZIXIAGraph` Python 绑定 + 完整 ShareGPT Goodput 评测**，直接冲刺契合度更高的 **ASPLOS（软硬件跨层协同，⭐⭐⭐⭐⭐）/ EuroSys / SOSP / MLSys / HPCA**，中稿把握会从 ~35% 跃升至 **65%+**！

---

## 4. 可直接发送给导师 / 管理员的紧急机时申请模板

> **主题**：【紧急机时与运维支持申请】冲刺 ACM ATC 2027（1 月 19 日截稿）—— Zixia FPGA（XH410G-106-B0）真机实验预约与磁盘清理请求
>
> **老师 / 管理员您好：**
>
> 我目前正基于 Zixia FPGA 原型平台推进大模型推理引擎（`mini-sglang`）的去 L2 显存优化与近存计算系统研究，计划冲刺 **ACM ATC 2027（硬截稿日 2027 年 1 月 19 日 AoE，无延期）**。目前本地 CPU/GPU 基线评测与 Phase 1 适配代码（35 项单测）已全部完成，并已通过严格只读调研摸清 `lsw-dev` 软件栈接口边界，现急需申请 **2026 年 12 月 17 日 – 2027 年 1 月 10 日** 期间的 FPGA 机时（建议每日固定时段或错峰夜间连续窗口，累计约 50–70 小时）以完成真机移植、算子融合与硬件计数器评测。
>
> 为避免上机后因环境问题浪费宝贵机时，**恳请在上机前协助确认/处理以下 4 项关键前置事项**：
> 1. **磁盘空间告急清理（阻塞级）**：当前 `lsw-dev` 容器内 `/` 与 `/root/model`（`/dev/nvme1n1p1`）剩余空间已为 **`0` 字节（100%）**，`/root/code`（`/dev/nvme0n1p5`）仅剩 `11G`（注意到 `/root/model/modelscope/models/` 下残留 `Qwen3.5-2B/4B/9B.tar.gz` 约 26.3 GB 压缩包）。烦请协助清理至少 20–30 GB 空间，否则无法写入 Triton 缓存与实验日志。
> 2. **板卡物理配置确认**：请问当前 `XH410G-106-B0` 烧录的比特流实际启用的 **`mpCount`（1 / 2 / 4）与 Cluster 数量**是多少？若支持多 MP，是否可协助确认是否需要以 `ZX_DEVICE_TYPE=SOC`（`-DSIMULATED_PNM=0`）编译 `zxcompute`？
> 3. **硬件计数器寄存器状态**：实验需使用 `VIV_CUDA_PROFILER=1` 采集 `PF_NN_TOTAL_BUSY_CYCLES` / `ASYNC_DMA_BUSYCYCLES` / `TOTAL_READ_BANDWIDTH`。烦请确认最近重启后宿主机偏移 `0x0` 寄存器 bit 11 是否已清零（避免计数器返回 `0xFFFFFFFF`）。
> 4. **分支与 CMODEL 确认**：目前容器内 `torch_zixia` 位于 `test_sglang`（`ac6f6ef`，缺少 `flash_attn_varlen_forward`），请问我是否可以在预约时段内独立新建个人目录/分支使用 `cf9abff`（不破坏他人环境）？另，内网其他机器上是否有预编译好的 `VCC_SDK_CMODEL` 可供我在非预约时段做纯软件单算子回归？
>
> 我承诺严格遵守预约时段与单容器隔离规范，所有实验脚本将提前在本地完成单测验证后再上板，最大化机时利用效率。盼复，非常感谢！

---

## 5. 34 天极限冲刺详细执行日程（2026-12-17 至 2027-01-19）

| 周次 / 阶段 | 日期 | 核心交付清单（Checklist） | 验收与门控 |
| :--- | :--- | :--- | :--- |
| **W0：无卡准备与扫障** | 12/17 – 12/18 | - [ ] 发出紧急机时与清盘申请，确认板卡 `mpCount` / 分支策略<br/>- [ ] 本地实现 `ZixiaLinear`（分发 `torch.ops.zixia.linear` + `trsp1` 预排布）与 `ZixiaRMSNorm`（`.contiguous()` + 3D 适配）<br/>- [ ] 本地实现 `ZixiaAttentionBackend`（4D `flash_attn_varlen_forward` + 5D `flash_attn_varlen_func` 双路径骨架）<br/>- [ ] 本地编写 3 个 Triton 融合内核初稿（`FusedAddRMSNorm`、`FusedSiLUMul`、`FusedRoPEAndStoreKV`）与 `VIV_CUDA_PROFILER` 17 项指标解析脚本<br/>- [ ] 本地 Mocked 全套单测通过 | 零机时浪费：上机前所有 Python/Triton 代码已可一键同步测试 |
| **W1：首通定性与基线冻结** | 12/19 – 12/25 | - [ ] 同步源码至 `/root/code/mini-sglang-3ddram`（`<10 MB`）<br/>- [ ] **首 10 分钟跑 L0 探针**：记录 `mpDim`、`clusterDim`、`free_mem`、`VIV_CUDA_PROFILER=1` 17 项有效值 → **锁定机制 2 分支（B1 或 B2）**<br/>- [ ] 跑通 L1–L3：`Qwen3-0.6B` & `Llama-3.2-1B` Golden 对齐（`CosSim >= 0.9999`）<br/>- [ ] 冻结 Baseline 1（远端 `sglang torch_native`）与 Baseline 2（`mini-sglang torch_native`）真机 Cycle/DRAM 字节基线<br/>- [ ] 跑通原生 `linear(trsp1)` + `rms_norm` + 至少 1 个原生 Attention 后端 | **12/21 熔断线 1**<br/>**12/26 熔断线 2** |
| **W2：两大核心机制落地与调优** | 12/26 – 01/03 | - [ ] 调试通过 3 个无 L2 Triton 融合算子（适配 `warp_size=64`、验证 `make_llir` 与 FP16 数值精度）<br/>- [ ] 消除热路径冗余拷贝与高频 `weight_layout_flags` 查询<br/>- [ ] **分支 B1（若 `mpDim>=2`）**：增量重编 `SIMULATED_PNM=0` 关键 op，落地 `FusedRoPEAnd5DStoreKV`（4D↔5D 桥接）与 P/D `trsp1+pnm` 实测策略<br/>- [ ] **分支 B2（若 `mpDim==1`）**：实现 DMA-Aware `page_size`（16/64/256）与 Batching 阈值调度策略并实测 DMA B/cyc 跃升 | **01/04 熔断线 3**（周期加速比 `>= 2.0×` 且 17 项 Counter 明确印证 DRAM MB 缩减） |
| **W3：完整 Evaluation 与数据冻结** | 01/04 – 01/09 | - [ ] 跑完 5 级同构消融阶梯（`Qwen3-0.6B`、`Llama-3.2-1B` 全模型 + `ModelZoo` 参照）<br/>- [ ] 跑完 `Llama-3-8B` 全宽单层参数扫描（`bs ∈ {1,4,8,16}`、`seqlen ∈ {256,1024,4096}`、`page_size ∈ {16,64,256}`）<br/>- [ ] 导出全套 `VIV_CUDA_PROFILER=1` 硬件周期与 DRAM/SRAM 字节 Breakdown CSV<br/>- [ ] 完成 FPGA + A40 双机校准轻量 Roofline 缩放模型（误差 `<10%`）及真机实测周期驱动的 ShareGPT Trace 回放<br/>- [ ] **01/09 24:00 彻底冻结所有实验数据** | 冻结后禁止改内核结构；仅允许单层 2 秒级微基准补漏 |
| **W4：写作、出图与 Mock Review** | 01/10 – 01/19 | - [ ] **01/10–01/12**：产出 6–7 张论文主图 + 完成 Design & Evaluation 章节<br/>- [ ] **01/13–01/15**：完成 Abstract、Intro、Motivation & Characterization、Related Work、Discussion 全文初稿<br/>- [ ] **01/16–01/18**：2 轮 Reviewer #2 挑刺、去 Overclaim、检查双盲匿名化与页数/格式规范<br/>- [ ] **01/19**：提前 24 小时完成最终 PDF 编译提交（硬截稿：北京时间 01/20 19:59） | 严守事实边界：所有真机实测 vs 解析外推图表清晰分区标注 |
