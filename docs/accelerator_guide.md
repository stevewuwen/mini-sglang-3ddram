# Zixia（紫霞 / ZX 550）大模型推理加速器深度使用与架构指南

> **调研基准与更新声明**
> - **目标平台**：国产 **Zixia（紫霞 / ZX 550 GPGPU / CC9100 FPGA 原型）**，当前环境部署为 `PLATFORM_TYPE=SOC`（SDK 版本 `1:1.0.0.38`），宿主机已加载 `zxgpu.ko 7.0.0.114` 并暴露 `/dev/zxgpu`。
> - **实际代码路径**：代码根目录为 **`/root/code`**（由宿主机 `/mnt/NT00197/code` 挂载），离线模型库位于 **`/root/model/modelscope/models`**（由宿主机 `/data/model` 挂载）。
> - **实证状态更新（2026-12-19）**：第 1–7 节保留前期静态源码只读剖析与 12/16 排雷基线；**2026-12-19 已获得 FPGA 真机执行权限并完成全栈编译/微基准/硬件计数器/端到端实测**，全部实机确认与修正汇总于本文 **第 8 节** 及专项报告 [fpga_empirical_exploration_report.md](fpga_empirical_exploration_report.md)。

---

## 1. 项目总览与目录结构

Zixia 软件栈是一套**高度兼容 CUDA 生态、面向自主 GPGPU + Tensor Core + 近存计算（PNM）微架构**的全栈软件体系，从内核驱动（KMD）到 LLM 在线推理引擎（SGLang）均在 `/root/code` 中保留了完整源码或构建产物。

### 1.1 全栈软件架构总览

```mermaid
flowchart TB
    subgraph L5["应用与推理框架层"]
        SGL["sglang (0.5.14, --device zixia)<br/>在线服务 / RadixCache / Continuous Batching"]
        MZ["modelzoo<br/>统一 LLM/CV/Diffusion 评测、Profiler、Autotune、DFX"]
        TF["transformers (4.52.4 fork)<br/>HF 模型定义 / Qwen3.5 GDN Fallback / FP8"]
    end

    subgraph L4["深度学习框架与图编译层"]
        PT["pytorch (2.7.1) + torch_zixia (PrivateUse1)<br/>torch.zixia / CachingAllocator / torch.ops.zixia.*"]
        IND["TorchInductor + Triton 3.4.0 (zixia backend)<br/>图融合 / Mix & Triton Codegen / DotOp Lowering"]
    end

    subgraph L3["高性能算子库与通信库层"]
        ZXC["zxcompute (libzximpl.so)<br/>zxblas / zxblaslt / zxdnn / zxattn / zxcore / zxtoolkit"]
        ZXL["zxlib (zxtoolkit deb)<br/>BlockMma / zxtctoolkit (Tiling+256B CmdGen+SQLite) / zxthrust"]
        ZCCL["nccl & zxlib/zccl (ZCCL)<br/>多卡集合通信 (AllReduce / SendRecv)"]
    end

    subgraph L2["编译器与基础驱动运行时层 (zixia / VCC_SDK_SOC)"]
        ZXCC["zxcc (LLVM + ZIXIA Target + libzx)<br/>CUDA/C++ -> Zixia ISA 二进制"]
        UMD["umd (libzixia.so / libzixiart.so)<br/>CUDA Driver/Runtime API + HRB/BLT Offload + Counter Profiler"]
        MGMT["zxml (libzxml.so) + zxsmi (zx-smi)<br/>设备管理与监控"]
    end

    subgraph L1["内核驱动与硬件层"]
        KMD["kmd (zxgpu.ko, Galcore/GPCL)<br/>PCIe HDMA / 48-bit MMU v2 / UMA+PNM Buddy Pool / dma-buf"]
        HW["ZX 550 / CC9100 FPGA 原型硬件<br/>Multi-MP (PNM) + CC + TC(NN) + Async DMA + VIP SRAM (无 L2)"]
    end

    SGL --> PT
    MZ --> PT
    TF --> PT
    PT --> IND
    PT --> ZXC
    PT --> ZCCL
    IND --> ZXCC
    IND --> ZXL
    ZXC --> ZXL
    ZXC --> UMD
    ZXL --> UMD
    ZCCL --> UMD
    ZXCC --> UMD
    UMD --> KMD
    MGMT --> KMD
    KMD --> HW
```

### 1.2 `/root/code` 核心目录与版本索引

| 目录路径（容器内） | 所属层级 | 当前分支 / Commit | 核心职责与说明 |
|---|---|---|---|
| `/root/code/zixia` | 基础 SDK 聚合仓 | `bringup/550-v0.1` (`e07a2abe8`) | 平台基础 SDK 总仓，聚合 KMD/UMD/zxcc/cmodel/zxml/zxsmi，安装产物位于 `VCC_SDK_SOC/`（版本 `1:1.0.0.38`） |
| `/root/code/zixia/kmd` | 内核驱动层 (KMD) | detached (`02aef2f`) | 基于 Galcore/GPCL 的 Linux 内核模块 `zxgpu.ko`，负责 PCIe 枚举、HDMA、MMU v2、UMA/PNM 显存池、命令队列与中断 |
| `/root/code/zixia/umd` | 用户态驱动/运行时 | detached (`05503eec`) | 实现 CUDA Driver (`libzixia.so`) 与 Runtime (`libzixiart.so`) 兼容 API、HRB 队列、PNM 分配接口与硬件 Counter Profiler |
| `/root/code/zixia/zxcc` | 编译器工具链 | detached (`900b63d5f`) | 基于 LLVM/Clang 的编译器（新增 `llvm/lib/Target/ZIXIA` 后端目标）与 `libzx` 设备运行库，产物为 `zxcc`、`libzxcc-lib.so`、`libnvrtc.so` |
| `/root/code/zixia/zixia_commons` | 硬件公共定义 | detached (`7e13df5`) | HAL 公共头文件、芯片寄存器/宏定义（`gcDefines_cc9100*.h`、`gcregAHB*.h`）与 Probe 定义 |
| `/root/code/zixia/cmodel` | 功能/架构仿真器 | detached (`c90c390`) | `PLATFORM_TYPE=CMODEL` 所需的软件功能仿真模型（含 `arch/XAQ2`、`qemu_cmodel`、`tensorcore`） |
| `/root/code/zixia/zxml` & `zxsmi` | 设备管理与 CLI | 子模块 | 对标 NVML 与 `nvidia-smi`，产出 `libzxml.so` 与 `bin/zx-smi`（需 KMD `smi_ctrl=1` 暴露 `/dev/smi_ctrl`） |
| `/root/code/zxcompute` | 高性能算子库 | `master` (`f144447c`) | 对标 cuBLAS/cuBLASLt/cuDNN/FlashAttn，核心实现库 `libzximpl.so` + 5 套独立 API 封装库（`zxblas`/`zxblaslt`/`zxdnn`/`zxattn`/`zxcore`）+ `zxtoolkit` |
| `/root/code/zxlib` | 底层工具与数学库 | `master` (`904acce`) | 发布独立 `zxtoolkit` 包：包含 `tensorcore/BlockMma`（`libbmma.so`）、`zxtctoolkit`（SW/HW Tiling + 256B CmdGen + SQLite 缓存）、`zxthrust`（Thrust/CUB）、`zccl`；旧 `cuBLAS`/`cudnn` 目录已不再发布 |
| `/root/code/nccl` | 集合通信库 (ZCCL) | 无 `.git` | 面向 Zixia 的 NCCL/ZCCL 适配版（含 `fake_cuda`、`topo/nv32f.xml`、`build/`），通过 `USE_ZCCL=1` 启用 |
| `/root/code/pytorch` | PyTorch 框架主仓 | `dev_2.7.1` (`2131c2d8f50`) | 以 CPU-only + Distributed 方式编译（`USE_CUDA=0`），通过 `PrivateUse1` 接入外部后端 |
| `/root/code/torch_zixia` | PyTorch Zixia 后端 | detached (`cf9abff`) | 注册 `torch.zixia`（通过 `torch.backends` entry point 自动加载），含 `ZIXIACachingAllocator`、自定义算子 `torch.ops.zixia.*`、Profiler Stub 与 TorchInductor/Triton 补丁 |
| `/root/code/transformers` | HF 模型库分支 | `test_sglang` (`38d79012b`) | HuggingFace Transformers 4.52.4 定制分支，含面向 Zixia 的 Qwen3.5 GDN 纯 PyTorch 回退与 FP8 线性层适配 |
| `/root/code/sglang` | LLM 在线推理引擎 | `fix_qwen3.5` (`26c8b13`) | SGLang 0.5.14 适配版，支持 `--device zixia`、ZCCL、FP8 MoE（`fused_moe_zixia_fp8.py`）与 GDN 回退（`gdn_zixia_fallback.py`） |
| `/root/code/vLLM` | SGLang 辅助依赖 | `test_sglang` (`a71fa56`) | **注意**：并非独立可运行的 Zixia vLLM 引擎！仅作为满足 SGLang 导入依赖的空壳包安装（日志提示 `UnspecifiedPlatform`、`No module named 'vllm._C'`） |
| `/root/code/modelzoo` | 模型评测与调试套件 | `master` (`a963db2`) | 统一推理/性能评测框架（`run.py`），覆盖 LLM/CV/Audio/Diffusion/RecSys，内置 `--profiler`、`--autotune`、`--pnm`/`--trsp1` 与双端 DFX 精度比对 |
| `/root/code/triton_whl` | Triton 安装包 | — | 仅存放 wheel（`triton-3.4.0+git89dbcb02`），**无 Triton 源码仓**；已安装后端位于 `/root/.conda/envs/dev/lib/python3.12/site-packages/triton/backends/zixia/` |
| `/root/code/matrix` & `run_model_matrix.sh` | 批量回归脚本与日志 | — | SGLang 多模型批量验证脚本及最新真机运行日志（如 `qwen3_0.6B.log`、`results.jsonl`） |
| `/root/code/weekly-profiler-comparison` | 性能周报比对工具 | — | 跨版本 PyTorch Eager/Compile 算子自耗时比对脚本（`compare.py`）与结果汇总 |

---

## 2. 软硬件交互与架构抽象（面向 3D DRAM 近存计算视角）

本节从**异构计算微架构、Host-Device PCIe/DMA 通信、片上存储层次与 PNM 近存内存管理**四个维度深入拆解，并结合你的**垂直键合 3D DRAM NMC/PIM** 研究方向做架构映射分析。

### 2.1 硬件微架构与三引擎协同模型（CC + TC/NN + Async DMA）

根据 `zixia/umd/gpcl/hal/hal.cpp`、`zixia/zixia_commons/cmodel/ext_inc/gcDefines_cc9100_tc_0061_0x61.h` 与 `zxcompute/AGENTS.md` / `src/intrinsic/execute.cuh`，ZX 550 并非传统纯 SIMT GPU，而是一种 **多 MP（Memory Partition）+ 多 Cluster + 三引擎协同** 架构：

1. **计算核心层次**：
   - **MP（Memory Partition / Core）**：由 `CU_DEVICE_ATTRIBUTE_MP_COUNT`（对应 `devInfo->mpCount = processor->coreCount`）暴露，KMD 支持 `1 / 2 / 4` 个 PNM 内存分区节点（`config_pnm_param`）。
   - **Cluster（对标 CUDA SM）**：由 `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT`（对应 `devInfo->totalClusterAliveCount[0]`）暴露，每个 Cluster 拥有独立的片上 **VIP SRAM** 与计算资源。
2. **Cluster 内三引擎异步协同**：
   - **CC（Compute Core，SIMT 标量/向量核）**：执行通用控制流、索引计算、Elementwise/Reduction/Softmax/Norm/Epilogue 等算子。主循环使用原生 4 路向量类型（FP32 → `_viv_v4f32`，FP16 → `_viv_half4`，BF16 → `_viv_bfloat164`），线程块内协作依赖 `__syncthreads()`（`AGENTS.md` 明确规定不使用 `__shfl*` 或 `wait_event(0)` 表达线程协作）。
   - **TC / NN（Tensor Core / Neural Net 矩阵加速引擎）**：源码显示支持 FP16、BF16、TF32、INT8、UINT8、FP8（E4M3/E5M2）、INT4/UINT4（Pack/Pad）及硬件级 MXFP8 特性标志（`NN_SUPPORT_MXFP8`、`gcdNEURAL_NET_CORE_COUNT=8`）。与 NVIDIA Warp-level `mma.sync` 指令不同，ZX 550 的 TC 通过 **256 字节定长硬件命令包（`CMD_BYTES = 256`，即 64 个 `uint32_t`）** 驱动：
     - **Host Plan 阶段**：调用 `zxtctoolkit` / `libbmma.so` 根据 `TensorDesc`、SW/HW Tiling 参数生成 256B 二进制 Command（支持 SQLite 持久化缓存），打包为 `CommandBundle` 拷贝至设备侧。
     - **Device Run 阶段**：CC 线程通过内建指令 `__viv_builtin_function_name(tc_trigger_nn)(0, cmd, 0, evt, a_ptr, b_ptr, c_ptr, nullptr, flag_A, flag_B, flag_C, 0)` 异步发射矩阵计算（`flag_*=1` 表示指向 SharedMem，`0` 表示 Global），并通过 `wait_event(evt)` 等待完成。
     - **动态参数原地热改**：对于动态量化等场景，无需回 Host 重新生成命令，CC 线程可在 Device 侧直接并行改写 256B 命令中的特定 Word/Bit 位段（见 `zxcompute/src/intrinsic/command_modify.cuh` 中的 `matmul_pertensor_cmd_fix_parallel`）。
   - **片内 Async DMA 引擎**：同样通过 `tc_trigger_nn` 异步触发（`dma_type=1` 为 `TriggerDmaGlobalToLocal`，`dma_type=2` 为 `TriggerDmaLocalToGlobal`），要求 **256B 对齐**、单维上限 8192（`matmul_weight_cvt.md`），与 VIP SRAM 配合构建 **Ping-Pong 双缓冲流水线**，实现 Global↔SMEM 搬运与 TC/CC 计算高度重叠。

### 2.2 Host 与 Device/FPGA 的通信机制及数据搬运流程

#### 1) PCIe 设备与 BAR 空间映射
KMD（`zixia/kmd/gpcl/hal/os/linux/kernel/platform/default/gc_hal_kernel_platform_default.h/.c`）通过 `USE_LINUX_PCIE=1` 注册 PCI 驱动，支持三类设备 ID：
- **Xilinx FPGA 原型**：`vendor=0x10ee, device=0x7012`（`load_zxgpu.sh` 默认等待 `0x10ee`）
- **Synopsys 原型/ASIC**：`vendor=0x16c3, device=0xabcd`
- **QEMU 仿真设备**：`vendor=0x1234, device=0x11e8`

SOC/FPGA 平台上的 PCIe BAR 分工如下：
- **BAR0（`BAR0_SIZE = 0x100000`）**：PCIe 控制器寄存器区，包含偏移 `0x0` 处的 **Synopsys DesignWare HDMA** 引擎寄存器与偏移 `0x8000` 处的 Outbound iATU 配置寄存器（支持最大 64 个 Outbound 窗口，并保留 P2P iATU 区域 `IATU_REGION_INDEX_FOR_P2P=12`）。
- **BAR2（`INBOUND_MEM_BAR = MEMORY_BAR`）**：Host 访问 Device 显存（DDR/HBM）的 Inbound 内存映射窗口。
- **BAR4**：映射全芯片各 Die / MP / Core 的前端（FE）MMIO 控制寄存器（`gpu_reg_layout`、`CORE_MP`）。
- **AXI-SRAM BAR（可选）**：驱动支持通过 `sRAMBars`/`sRAMOffsets` 映射外部共享 AXI-SRAM。

#### 2) Host ↔ Device 数据搬运（HDMA / Pinned Memory / dma-buf）
```mermaid
flowchart LR
    subgraph Host["Host (x86_64 CPU + System RAM)"]
        APP["PyTorch / SGLang / C++ 应用"]
        HOSTBUF["Host Tensor<br/>(Pageable 或 Pinned/cuMemHostRegister)"]
        UMD_C["UMD (libzixia.so / libzixiart.so)<br/>drvMemcpyHtoD / HRB Queue / BLT Offload"]
        KMD_C["KMD (zxgpu.ko)<br/>48-bit MMU v2 + HDMA Linked-List (64MB)"]
    end

    subgraph PCIe["PCIe 总线 (Xilinx 0x10ee:0x7012)"]
        HDMA["Synopsys HDMA<br/>16 Read (H2D) + 16 Write (D2H)<br/>32 路独立 MSI-X 中断"]
        MMIO["BAR4 MMIO / HRB Doorbell"]
    end

    subgraph Dev["ZX 550 / FPGA Device"]
        MCPU["mcpu / FE 前端调度器"]
        DRAM["Device DRAM (~64GB)<br/>UMA Pool + PNM NUMA Pools"]
        ADMA["片内 Async DMA<br/>(256B 对齐 strided copy)"]
        SRAM["Cluster VIP SRAM (SMEM ~1.22MB)<br/>Ping-Pong Double Buffer"]
        ENG["CC 向量核 + TC/NN 矩阵核"]
    end

    APP --> UMD_C
    HOSTBUF --> KMD_C
    UMD_C -->|"ioctl / HRB Packet"| KMD_C
    KMD_C -->|"写 HDMA 描述符 & Doorbell"| HDMA
    KMD_C -->|"提交 Kernel/DMA/Fence 包"| MMIO
    HDMA <-->|"H2D / D2H 批量传输"| DRAM
    MMIO --> MCPU
    MCPU --> ENG
    DRAM <-->|"Async DMA (tc_trigger_nn)"| SRAM
    SRAM <-->|"零 L2 直通访存"| ENG
```

关键机制拆解：
- **PCIe HDMA 通道**：KMD 在 `configure_dma_32_channel_msix` 中配置了 **16 路读通道（`DMA_H2D`）+ 16 路写通道（`DMA_D2H`）共 32 通道 MSI-X 中断**，支持链表（Linked-List）描述符预取（`DMA_CHANNEL_PREFETCH_LL_DESC_NUM=32`，默认 64MB LL Buffer）。
- **Host 拷贝路径选择**：UMD 在 `drvMemcpyHtoD_v2_common` / `drvMemcpyDtoH_v2_common` 中构造 `COMMAND_COPY_BUFFER`，根据 `BLT_OFFLOAD`（通过 **HRB，Host/Hardware Ring Buffer** 将 `HRB_PACKET_TYPE_DMA_COPY` 下发给 `mcpu` 异步执行）、BLT 引擎或 `doCpuCopyBuffer` 路径完成拷贝；同时 KMD 实现了 `dma-buf` 导出/导入（`zx_dma_mem.c`，用于零拷贝跨进程/设备共享），UMD 支持 `cuMemHostRegister`（Pinned Memory，供 `torch_zixia` `CachingHostAllocator` 加速异步 H2D/D2H）。
- **指令提交与地址翻译**：KMD 当前以 `flatMapping=1 processPageTable=1 mmu=1 isrPoll=3` 加载，启用 **48-bit 虚拟地址空间（`gcdVA_BITS=48`）**、**MMU v2（`gcdMMU_VERSION_2=1`）**、**HMM（`gcdENABLE_HMM=1`）** 以及每进程独立页表；虚拟内存分配粒度 `virtualMemAllocGranularity = 2MB`（`512 × 4KB`）。任务提交流水线支持 **HRB 环形队列**（`hrb_queue.cpp`：包含 `KERNEL`、`DMA_COPY`、`DMA_FILL`、`EVENT`、`SYNC`、`WAIT_FENCE`、`WAIT_VALUE`、`WRITE_VALUE`、`CALL_BACK` 等包类型）以及传统的 KMD `gckCOMMAND` 命令缓冲区提交。

### 2.3 片上存储层次与内存管理机制（含 PNM 原生近存设计）

#### 1) 存储层次总览（来自源码与真机日志的精确事实）

| 存储层级 | 源码/实测规格 | 硬件/软件管理方式 | 关键约束与特性 |
|---|---|---|---|
| **寄存器文件 (RF)** | `maxRegsPerBlock = maxRegsPerMP = 8192`（`16 × 512`） | 编译器 (`zxcc`) 分配 | 局部数组若未声明 `__shared__`，`vcc` 会溢写至 Global Memory（性能悬崖） |
| **Constant Memory** | `32 KB`（`totalConstantMemory = 1024 * 32`） | 只读常量缓存 | 存放小型编译期常量表（如 `c_target_words[]`） |
| **L1 Cache** | 支持 Global/Local L1（容量未在源码暴露具体数值） | 硬件透明缓存 | `__ldcv` 可绕过 L1 直接访问硬件寄存器/内存 |
| **VIP SRAM（片上 SMEM + PTCM）** | `gcdVIP_SRAM_SIZE = 1.5 MiB`（`1572864 B`），其中 `ZX_VIP_SRAM_SIZE = 1277952 B`（约 **1.22 MiB**）作为每 Cluster `localStorageSize`（SMEM），剩余部分为 `ptcm_size` | **软件显式管理**（`extern __shared__` + Async DMA） | 强制 **256B 对齐**；禁止静态 `__shared__ T arr[N]`；`physicalVipSramWidth` 256B / 等效 128B；支持 `bank_brick_size` 避免 Bank 冲突与 `circular_size` 环形缓冲 |
| **L2 Cache** | **无硬件 L2 Cache**（`hal.cpp:726, 773` 明确设置 `l2CacheSize = 0` 并注释 *"the 550 has no L2 cache"*） | — | **极其关键的架构特征**：Global 访存没有 L2 兜底，必须依赖大容量 VIP SRAM 复用 + Async DMA 预取 + PNM 近存局部性！ |
| **Device DRAM（Global / PNM）** | 本机真机日志显示可用 **63.71 GiB**（推测总容量 64 GiB）；KMD 地址空间常量 `ADDR_A_SIZE = 128 GiB`、`REGION_SIZE = 128 MiB` | **KMD 二级 Buddy + UMA/NUMA Pool** + **PyTorch `ZIXIACachingAllocator`** | 分为普通 **UMA Pool** 与按 MP 切分的 **PNM NUMA Pool（`Id=10`）**；PNM 页/对齐粒度为 **2 MiB（`0x200000`）** |

#### 2) 核心机制：Zixia 全栈 PNM（Processing Near Memory）架构
Zixia 从 KMD → UMD → 算子库 → PyTorch 完整打通了 **PNM 近存计算通路**，其设计思想与 3D DRAM 近存计算高度同构：

1. **驱动层分区内存池与 PNM 分配 API**：
   - KMD 在 `gc_hal_kernel_video_memory.c` 中启用 `gcdENABLE_PNM=1` 与 `gcdENABLE_BUDDY=1`：
     - `config_pnm_param(mpNums)` 将硬件 MP 数映射为 `pnm_node_nums ∈ {1, 2, 4}` 个独立内存通道（`channel_count = pnm_node_nums`、`channel_size = ADDR_A_SIZE / pnm_node_nums`、`perchl_block_size = REGION_SIZE / pnm_node_nums`）。
     - 显存池分为 `UMA_POOL_ID`（普通全局显存）与 `NUMA_POOL_ID (Id=10)`（多通道 PNM 池，关联 `enablePoolCnt == pnm_node_nums` 个物理分区池），并引入专用的 `gcvBUDDY_TYPE3`（`gcdBUDDY_MAX_ORDER_PNM_L2=14`，管理 64MB→4KB 块）和 `gcvHAL_PNM_VA_POOL` 快速虚拟地址池。
   - UMD 暴露了两套底层近存分配接口（`cu_api.cpp` / `drv_api.cpp`）：
     - `cuPNMAllocContiguous` / `cudaPNMContiguousMemAlloc(&ptr, bytesize, PNMUsersize)`：按 `2MB`（`LARGE_PAGE_SIZE`）向上对齐每个 MP 的 `PNMUsersize`，总大小按 `pnmsize × mpCount` 对齐，确保 **第 `m` 个 MP 的数据段精确落在第 `m` 个物理内存分区的 2MB 对齐起始地址上**。
     - `cuPNMAllocSparse` / `cuPNMMemSparseAlloc(...)`：支持多周期（`PeriodNums`）× 多分块（`ChunkNums`）的稀疏/周期性近存条带化分配。
   - PyTorch 封装为 `torch.ops.zixia.pnm_alloc(alloc_bytes, user_bytes, use_pnm)` 与 `torch.ops.zixia.get_mp_dim()`（见 `torch_zixia/csrc/custom/ops/pnm_utils.cpp`）。注意：`use_pnm=true` 需要真实硬件/驱动支持（在 CMODEL 等仿真器上会失败，此时通过 `use_pnm=false` 回退 `cudaMalloc` 作为 `SIMULATED_PNM`）。

2. **计算与近存数据的硬件亲和绑定（`PNM_Turbo_Enable`）**：
   - 在 `zxcompute/src/op/base/pnm.cuh` 中，真实 PNM 硬件模式下，Kernel 启动后由每个 Thread Block 的 `tid == 0` 执行一次绕过缓存的读取：
     ```cpp
     #define MPBLOCK_COUNTER_REGISTER_ADDR (0x200000)
     smem_ptr[0] = __ldcv((int*)MPBLOCK_COUNTER_REGISTER_ADDR);
     mpIdx     = (smem_ptr[0] & 0xff000000) >> 24;
     mBlockIdx =  smem_ptr[0] & 0x00ffffff;
     ```
   - 硬件动态告知当前 Block **正运行在哪个物理 MP（`mpIdx`）** 及其在该 MP 内的局部任务编号（`mBlockIdx`）。随后 Matmul Kernel（如 `matmul_kernel_direct_with_pipeline_m.cuh`）直接按 `b_tile_off = mpIdx * b_offset_mp + bid_x * b_offset_x` 索引权重，使 **每个 MP 的计算核心只读取紧邻自己内存分区的权重切片**，彻底避免跨通道/跨 Die 带宽瓶颈！
   - 配合 SW Tiling（`tuning_tiling.cu`），PNM 模式下强制 `min_split_n = mp_num`，且调整 `tileN` 必须整除 `N / mp_num`。

#### 3) 大模型三大核心张量（权重、KV Cache、激活值）的分配与访存模式

| 张量类型 | 分配机制 | 物理布局与对齐规则 | 访存与片上搬运方式 |
|---|---|---|---|
| **模型权重 (Weights)** | 默认走 `ZIXIACachingAllocator`（`cudaMalloc`，UMA 池）；开启 PNM 时可走 `cudaPNMContiguousMemAlloc`（NUMA 池）或 2MB 对齐布局 | 逻辑仍保持 `[N, K]`，通过 `torch.ops.zixia.matmul_weight_cvt` 预转换并打上 `ZixiaBackendMeta(trsp1, pnm)`：<br>• `trsp1`：`[K/16, N, 16]`（要求 `K%16==0`）<br>• `pnm`：`[mpDim, B, K, N/mpDim]`（要求 `N%mpDim==0`，每 MP 区按 **2MB** 对齐）<br>• `trsp1+pnm`：`[mpDim, B, K/16, N/mpDim, 16]` | • Decode（Memory-bound）优先走 `Direct GEMM` / Pipeline 路径，结合 `PNM_Turbo_Enable` 本地读取当前 MP 权重分片<br>• Prefill（Compute-bound）结合 Async DMA 将大块权重/激活双缓冲搬入 VIP SRAM 喂给 TC<br>• *限制*：`TRITON_ENABLE_LOWERING_DOTOP=1` 时 dotop 路径暂仅消费 `trsp1`、拒绝 `pnm` |
| **KV Cache** | **算子层 (`zxattn`)**：支持多 MP 分区 Paged KV；<br>**SGLang 当前实践**：`ZIXIACachingAllocator` 按 `--mem-fraction-static` 一次性静态预分配（实机 Qwen3-0.6B 日志：106,704 tokens，K/V 各 5.70 GB）+ `RadixCache` 树状前缀复用 | • **`zxattn::page_attention`（Decode `seqlen_q=1`）**：原生 **5D PNM Paged 布局 `[mpDim, blocks_per_mp, page_block_size, h_k, head_dim]`**，内部按 `mpDim` 执行 Split-KV 多 Die/Cluster 并行<br>• **`zxattn::flash_mla`**：面向 DeepSeek MLA 的压缩 Latent KV 分页缓存（`blocked_k` + `block_table` + `tile_scheduler_metadata`）<br>• **SGLang 当前默认**：`--attention-backend torch_native`（尚未接入 5D PNM `page_attention`） | • `zxattn` 算子内使用 Async DMA 按 Page Block 将 KV 从 DRAM 拉入 VIP SRAM 做在线 Softmax + 矩阵乘，利用 Split-KV 聚合多 MP 带宽<br>• SGLang 当前 `torch_native` 路径通过 PyTorch 标准算子访问普通 UMA 显存，带宽利用率受限于未启用原生 PagedAttention 与 CUDA Graph |
| **激活值 (Activations)** | PyTorch `ZIXIACachingAllocator` 动态分配（小块 `≤1MiB` 走 Small Pool，大块向上按 `2MiB` 对齐，支持 `PYTORCH_ZIXIA_ALLOC_CONF` 与 `expandable_segments`） | 常规 Row-Major 连续布局；在 `zxcompute` 内支持 `bank_brick_size`（消除 VIP SRAM Bank 冲突）与 `circular_size` 环形复用 | 由于**无 L2 Cache**，激活值在算子间通过 Global DRAM 传递，在算子内通过 TorchInductor 融合（Triton Kernel）或 `zxcompute` 的 Async DMA（256B 对齐）+ VIP SRAM Ping-Pong 尽量减少 DRAM 往返；FP8 推理时对激活执行 Per-Token-Group 动态量化（`per_token_group_quant_fp8`） |

#### 4) 与「垂直键合 3D DRAM 近存计算（NMC/PIM）」的架构类比与研究启示

> 以下对照旨在帮助你快速将 Zixia 软件栈的工程抽象迁移/类比到 3D DRAM NMC/PIM 研究中（类比部分为架构分析，不代表 Zixia 硬件本身采用特定封装工艺）：

| 维度 | Zixia（ZX 550）源码体现的机制 | 垂直键合 3D DRAM NMC/PIM 类比与启示 |
|---|---|---|
| **近存物理分区抽象** | `mpDim`（1/2/4）+ KMD `NUMA_POOL_ID` + `2MB` 粒度对齐的 `cudaPNMContiguousMemAlloc` | 直接对应 3D DRAM 的 **Channel / Vault / Stack 级物理分区**；驱动层通过专用 Allocator 将逻辑张量按硬件边界（如 DRAM Row/Bank-Group/Channel 大小）静态绑定到物理近存域，避免 OS/虚拟内存打散局部性 |
| **计算-数据亲和调度** | `PNM_Turbo_Enable` 通过 `__ldcv(0x200000)` 读硬件 `MPBLOCK_COUNTER` 动态认领本 MP 任务 | 非常值得借鉴的**软硬件协同原语**！在传统 CUDA 模型下，程序员无法控制哪个 CTA 调度到哪个 SM/Vault；Zixia 通过暴露只读硬件计数器寄存器，让 Kernel 在运行时“自感知物理位置”并只拉取本地近存数据，零开销解决近存任务路由问题 |
| **去 L2 化 + 大片上 Scratchpad** | 无硬件 L2（`l2CacheSize=0`），改为每 Cluster ~1.22MB 软件管理 VIP SRAM + Async DMA 显式双缓冲 | 极贴合 3D DRAM Logic Die 面积受限的设计范式（省去高功耗大面积一致性 L2，换取显式可控的 Scratchpad + DMA 引擎）；对 LLM 推理的启示是**算子融合（减少中间激活落 DRAM）与片上 Tiling 预算建模**决定端到端性能上限 |
| **Weight vs KV Cache 布局策略** | 权重静态按 `N` 维切分到各 MP（`[mpDim, K, N/mpDim]`）；`page_attention` 将 KV Cache 也按 `mpDim` 维度 5D 分区并做 Split-KV | 完美对应 LLM Decode 阶段两大 Memory-Bound 瓶颈（GEMV 读权重 + Attention 读 KV Cache）：权重静态切分列维实现**多 Vault 并行点积**，KV Cache 分页跨 Vault 散布实现 **Split-KV 聚合全部 3D DRAM 垂直键合带宽** |
| **控制流与微指令卸载** | Host 预生成 256B TC/DMA 命令 + SQLite 缓存 + Device 侧 `command_modify.cuh` 原地热改量化参数 | 对应 PIM/NMC 中常见的“低控制开销命令队列/微码（Micro-op / Command Descriptor）”设计；将复杂地址生成与分块决策离线/Plan 化，Device 仅执行轻量触发与动态字段补丁，极大降低近存逻辑层控制面积 |
| **系统层现存研究空白** | 底层已具备 PNM 权重 + 5D Paged KV + `pnm_alloc`，但上层 SGLang 仍在用 `torch_native` 且未打通 PNM 权重/KV 管理与 Triton DotOp PNM | **极佳的论文/工程切入点**：你可以基于这套现成的软硬件原型，探索如何将上层 Continuous Batching / RadixCache / KV Block 管理器与底层近存分区池（`pnm_alloc` / 5D Paged KV）协同调度！ |

---

## 3. 标准使用工作流（仅梳理步骤与命令，严禁未预约直接执行）

> **重要提醒**：以下命令均为根据 `/root/.bashrc`、各仓库 `README.md`、`build.sh`、`modelzoo/README.md` 与 `run_model_matrix.sh` 梳理的标准流程，**在未预约 FPGA 硬件前切勿实际运行**。

### 3.1 步骤一：宿主机驱动检查与容器环境初始化

1. **宿主机 KMD 加载参考**（通常由管理员或预约流程完成，当前宿主机已加载 `zxgpu.ko`）：
   ```bash
   # 参考脚本：/root/code/zixia/kmd/insmod_script/insmod_soc.sh
   # （如启用 zx-smi 监控，需将 smi_ctrl=0 改为 smi_ctrl=1）
   sudo insmod /root/code/zixia/VCC_SDK_SOC/SOC/5.15.0-119/zxgpu.ko \
       powerManagement=0 showArgs=1 recovery=0 flatMapping=1 processPageTable=1 \
       smallBatch=1 mmu=1 debugLevel=2 isrPoll=3 gpu_timeout=0 ci_mode=0 \
       mcpu_model=0 test_irq_mode=0 smi_ctrl=0
   sudo chmod 777 /dev/zxgpu*
   ```
2. **容器内环境变量初始化**（交互式进入 `lsw-dev` 时 `.bashrc` 会自动执行；非交互式脚本须显式加载）：
   ```bash
   source /root/.conda/etc/profile.d/conda.sh && conda activate dev
   source /root/code/zixia/VCC_SDK_SOC/install_zixia.sh

   export DISABLE_VIV_FCC=1
   export BUILD_LLVM_NEW_ZIXIA=1
   export TRITON_CACHE_DIR=/root/.cache/triton
   export TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor
   export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6:/root/.conda/envs/dev/lib/libzstd.so.1
   export USE_ZCCL=1
   export ZCCL_ROOT=/root/code/nccl/build
   export NCCL_TOPO_FILE=/root/code/nccl/topo/nv32f.xml
   export PYTHONPATH=${PYTHONPATH:-}:/root/code/sglang/python:/root/code/sglang/sgl-kernel/python
   ```
   > `install_zixia.sh` 会自动导出：`ZIXIA_PATH`、`VCC_ROOT`、`CUDA_PATH`（均指向 `/root/code/zixia/VCC_SDK_SOC`）、`ZIXIA_LIB_PATH`、`PLATFORM_TYPE=SOC`、`CUDA_MODULE_LOADING=LAZY`，并将 `$ZIXIA_PATH/bin` 与 `$ZIXIA_PATH/lib` 注入 `PATH` / `LD_LIBRARY_PATH`。

### 3.2 步骤二：模型准备、量化与权重布局转换

1. **本地离线模型库**（位于 `/root/model/modelscope/models/`）：
   - **Qwen 系列**：`Qwen3-0.6B`、`Qwen3.5-0.8B` / `2B` / `4B` / `9B`、`Qwen3.8-27B-mini`、`Qwen3.8-Flash-Next-FP8`、`Qwen4-35B-A3B-FP8`（含 `-mini`）、`Qwen2.5-0.5B-Instruct`
   - **Llama / Mixtral / Falcon / DeepSeek**：`Llama-2-7b-chat-hf`、`Meta-Llama-3-8B`、`Llama-3.2-1B-Instruct`、`Mixtral-8x7B-Instruct-new`、`Falcon3-1B-Instruct`、`deepseek_r1_7b`、`deepseek_r1_mini`（另有 `modelzoo/llm/deepseek/deepseek_r1_mini_6M` 与 `deepseek_r1_mini_6M_qnt`）
   - **SSM / 编码器 / CV / 扩散**：`mamba-130m/370m/790m/2.8b-hf`、`bert-base-uncased`、`stable-diffusion-3.5-medium`、`resnet*`、`whisper-tiny` 等。
2. **量化支持现状（如实说明）**：
   - `/root/code` 中**未包含独立的离线 PTQ 量化转换工具**；常规做法是直接加载 HuggingFace/ModelScope 预量化权重。
   - **已打通的端到端量化链路**：**Fine-grained Block-FP8（E4M3，weight block size `[128, 128]` + 动态激活量化）**，对应 `deepseek_r1_mini_6M_qnt`、`Qwen4-35B-A3B-FP8` 等模型，通过 `torch.ops.zixia.linear_qnt`（在 SGLang 中经由 `fused_moe_zixia_fp8.py` 与 `fp8.py` 调用）执行。
   - **底层算子库已支持但上层框架受限**：`zxcompute` 底层包含 INT8 per-tensor/per-channel、INT4（AWQ）、`rms_norm_quant` 等内核；但 SGLang 在 Zixia 平台上明确告警 AWQ 和 GGUF 暂未开放支持。
3. **权重硬件布局预转换（`trsp1` / `pnm`）**：
   - 无需离线改写 Checkpoint 文件，模型加载到 `zixia` 设备后在线调用 `torch.ops.zixia.matmul_weight_cvt(weight, kn_corder=False, trsp1=..., pnm=...)` 完成排布重排（`modelzoo` 通过 `--trsp1` / `--pnm` 标志自动调用 `utils/linear_layout.py:convert_linear_weight_layout`）。

### 3.3 步骤三：全栈编译与安装顺序（如需二次开发改代码）

> 当前环境 `/root/.lsw_init/*.done` 表明整套软件栈已预编译安装完毕。若修改源码，须按自底向上依赖顺序增量重编（**注意先清理磁盘空间**，当前 `/` 仅余 1.5GB）：

```bash
# 1. 编译基础 SDK (KMD / UMD / zxcc / zxml / zxsmi)
cd /root/code/zixia
./build.sh -p SOC                      # 可选平台: CMODEL | QEMU | HOST | SOC；支持 --umd / --zxsmi 等单组件开关

# 2. 编译 zxlib (BlockMma / zxtctoolkit / zxthrust / zccl)
cd /root/code/zxlib
bash build.sh                          # 产物覆盖安装至 $ZIXIA_PATH

# 3. 编译 zxcompute 算子库（强烈建议增量编译单算子！）
cd /root/code/zxcompute
export ZX_DEVICE_TYPE=SOC              # 可选: CMODEL | FPGA | SOC | PALLADIUM
bash build.sh                          # 全量编译 + 模板实例化 + 安装至 $ZIXIA_PATH
# 增量单算子编译（例如仅编 matmul，避免全量编译耗时与占盘）：
# python ./src/op/matmul/matmul_kernel_generator.py --kernel-config-dir ./src/op/matmul/ --op-name matmul --clean-build-dir true
# cmake -B build -DENABLED_OPS="matmul" -DBUILD_TEST=OFF . && cmake --build build -j$(nproc)

# 4. 编译 PyTorch (通常无需重编，仅改核心框架时使用)
cd /root/code/pytorch
PYTORCH_BUILD_NUMBER=0 PYTORCH_BUILD_VERSION=2.7.1 DEBUG=0 USE_CUDA=0 USE_ROCM=0 \
  USE_FBGEMM=0 USE_OPENMP=0 USE_SYSTEM_NCCL=0 USE_XPU=0 USE_DISTRIBUTED=1 \
  USE_TENSORPIPE=1 USE_GLOO=1 USE_MPI=0 USE_MKLDNN=0 USE_NNPACK=0 USE_XNNPACK=0 \
  USE_KINETO=0 python setup.py develop

# 5. 编译并开发模式安装 torch_zixia（修改自定义算子/分配器/Inductor 补丁后）
cd /root/code/torch_zixia
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python setup.py develop
```

### 3.4 步骤四：三种标准推理与评测执行路径

#### 路径 A：ModelZoo 离线推理、编译、Profiler 与 DFX 比对（推荐首选调试入口）
```bash
cd /root/code/modelzoo

# 1. 基础推理（torch.compile 动态图 + FP16 + FlashAttention + KV Cache）
python run.py --model_name llama3.2_1B --mode compile --dtype fp16 --max_tokens 5

# 2. 启用 PNM / trsp1 权重布局转换
python run.py --model_name llama3.2_1B --mode compile --trsp1 --pnm --max_tokens 5

# 3. 性能分析（生成 profiler/*.txt 与 profiler/*.xlsx）
python run.py --model_name falcon3_1B --mode compile --profiler \
    --profiler_cfg wait=0,warmup=1,active=2,repeat=1

# 4. Autotune 调优与复用
python run.py --model_name llama3.2_1B --mode compile --autotune --max_tokens 5
python run.py --model_name llama3.2_1B --mode compile --reuse_autotune --max_tokens 5

# 5. DFX 双端（CPU mix vs Zixia triton）逐 Kernel 精度对齐排查
python run.py --model_name bert --device cpu   --dump_types output
python run.py --model_name bert --device zixia --dump_types output
python run.py --model_name bert --compare output --analyze
```

#### 路径 B：SGLang 在线推理服务（参照 `/root/code/run_model_matrix.sh`）
```bash
cd /root/code/sglang

# 1. 启动普通 Transformer 模型（如 Qwen3-0.6B）
python -m sglang.launch_server \
    --device zixia \
    --model-path /root/model/modelscope/models/Qwen3-0.6B \
    --dtype float16 \
    --mem-fraction-static 0.2 \
    --attention-backend torch_native \
    --host 0.0.0.0 --port 30000 \
    --watchdog-timeout 60000 --context-len 128 --skip-server-warmup

# 2. 启动混合线性注意力模型（Qwen3.5 系列，需附加 GDN/Mamba 适配参数）
SGLANG_MAMBA_CONV_DTYPE=float16 SGLANG_ZIXIA_GDN_CHUNK_SIZE=16 \
python -m sglang.launch_server \
    --device zixia \
    --model-path /root/model/modelscope/models/Qwen3.5-0.8B \
    --dtype float16 --mem-fraction-static 0.2 \
    --mamba-radix-cache-strategy no_buffer --disable-overlap-schedule \
    --attention-backend torch_native --host 0.0.0.0 --port 30000 \
    --watchdog-timeout 60000 --context-len 128 --skip-server-warmup

# 3. 发送推理请求（服务就绪后：curl http://localhost:30000/health 返回 200）
curl -sS -X POST http://localhost:30000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Hello, who are you?"}],"temperature":0,"max_completion_tokens":5}'
```
> **FPGA 原型性能心理预期（来自 `/root/code/matrix` 与 `modelzoo/logs` 真实历史日志）**：FPGA 原型运行主频远低于流片 ASIC，因此单次推理耗时以秒至分钟计（例如 `Llama-2-7B` 加载 ~89.3s、TTFT ~97.9s、TPOT ~64.6s；SGLang `Qwen3-0.6B` 服务启动 ~265s、生成 5 tokens ~388s），这是 `--watchdog-timeout 60000` 调得极大的原因，切勿误判为卡死。

#### 路径 C：底层 `zxcompute` 算子级单测（适合算子与近存微基准实验）
```bash
cd /root/code/zxcompute
# 单算子 Python 驱动测试
cd test/op_test/test_zxcore/zxcore_rms_norm
python zxcore_rms_norm_test.py --batch 128 --dim 1536 --seed 0

# CSV 驱动多 Case 并行回归
cd /root/code/zxcompute
pytest pytest/test_op.py -n4
```

---

## 4. 二次开发与实验切入点

结合你的大模型推理系统与近存存储研究，以下列出四大最高价值的改造与实验切入点：

### 4.1 修改推理调度逻辑与 KV Cache 管理
- **SGLang 平台与执行流入口**：
  - 设备配置与通信后端映射：`sglang/python/sglang/srt/configs/device_config.py`、`platforms/device_mixin.py`（`"zixia": "zccl"`）。
  - 模型执行与 KV Pool 分配：`sglang/python/sglang/srt/model_executor/model_runner.py`（在此控制 KV Cache Pool 分配、Attention Backend 选择以及 Decode CUDA Graph 捕获开关）。
  - **高价值改造方向**：当前 SGLang 使用 `--attention-backend torch_native`，可新增基于 `torch.ops.zixia.flash_attn_varlen_func`（底层路由至 `zxattn::PagedAttentionForward` / 5D Decode `page_attention`）、`flash_attn_varlen_forward`（4D Prefill，注：`torch_zixia` `cf9abff` 有而 `test_sglang` 暂无）或 `flash_mla_with_kvcache` 的原生 Zixia Attention Backend，但需注意 5D 布局的真实语义是按 `H_kv` 头切分 MP 而非按序列块切分（详见第 7.4 节）。
- **ModelZoo 轻量实验入口**：若只需验证单请求/静态 Batch 的算法或权重布局思想（无需复杂 Serving 调度），直接继承 `/root/code/modelzoo/llm/llm_base.py:LLMBaseInference` 并在 `inference.py` 注册新类即可，迭代成本远低于 SGLang。

### 4.2 替换或新增算子（三层可扩展接口）
1. **Layer 1：Python / Triton / TorchInductor 层（快速原型）**
   - 直接编写 `@triton.jit` Kernel，通过已安装的 `/root/.conda/envs/dev/lib/python3.12/site-packages/triton/backends/zixia/`（`compiler.py` / `driver.py` / `matmul.py`）编译为 `zxbin`。
   - 调试环境变量：`TRITON_ZIXIA_DEBUG=1`（打印并 dump `.raw.ttgir`）、`TRITON_ENABLE_LOWERING_DOTOP=1`（启用硬件 DotOp 降低路径，见 `torch_zixia/patch/_inductor/mm.py`）。
   - *避坑提示*：当前 Zixia Triton 后端对复杂 `tt.dot`（如 block-FP8）与 GDN chunked-delta-rule 的 `make_llir` 存在 lowering 失败限制（见 `fused_moe_zixia_fp8.py` 与 `gdn_zixia_fallback.py` 注释）。
2. **Layer 2：PyTorch C++ 自定义算子绑定层（衔接框架与 `zxcompute`）**
   - 算子 Schema 注册：`/root/code/torch_zixia/torch_zixia/csrc/custom/ops/RegisterZixiaOps.cpp`（定义 `torch.ops.zixia.*`）。
   - ATen 原生算子分发：`/root/code/torch_zixia/torch_zixia/csrc/ATen/zixia_functions.yaml` 与 `native_functions.yaml`。
   - 权重/近存原语参考：`linear.cpp`、`matmul_weight_cvt.cpp`、`pnm_utils.cpp`、`page_attn.cpp`、`flash_mla.cpp`。
3. **Layer 3：`zxcompute` 底层 CUDA/C++ 硬件算子层（榨干 VIP SRAM / Async DMA / TC / PNM）**
   - 遵循统一分层：`API Wrapper (src/api/<lib>/) → Impl → PlanCache → Plan / Run → Kernel (src/op/<op>/)`。
   - 新增算子只需建目录 `src/op/<my_op>/` + 单行 `CMakeLists.txt`（`zx_add_op()`），利用 `-DENABLED_OPS="<my_op>"` 快速增量编译。
   - 核心底层原语头文件：
     - `src/intrinsic/execute.cuh`：`executeDMA`、`executeMatmul`、`executeConv2d`
     - `src/intrinsic/command_modify.cuh`：Device 侧原地修改 256B 命令
     - `src/op/base/pnm.cuh`：`PNM_Turbo_Enable`（读 `0x200000` 绑定 MP 亲和性）
     - `include/zxtoolkit/tensor_desc.hpp`：`TensorDesc`（支持 `sub_channel_num`、`bank_brick_size`、`offset_in_circular`、`circular_size`）

### 4.3 显存分配与近存放置实验
- **PyTorch Caching Allocator 调优**：通过 `PYTORCH_ZIXIA_ALLOC_CONF` 调整 `max_split_size_mb`、`garbage_collection_threshold`、`roundup_power2_divisions`、`expandable_segments:True`（源码：`torch_zixia/csrc/c10/ZIXIAAllocatorConfig.h`、`ZIXIACachingAllocator.cpp`）。
- **自定义 PNM 显存池实验**：在 Python 侧通过 `torch.ops.zixia.pnm_alloc(alloc_bytes, user_bytes, use_pnm=True)` 直接调用 `cudaPNMContiguousMemAlloc` 获取跨 MP 2MB 对齐的底层张量；若要研究细粒度近存页映射/条带化（如按 KV Block 或 MoE Expert 动态迁移），可深入 `zixia/umd/gpcl/driver/drv_api.cpp`（`drvPNMAllocContiguous` / `drvPNMAllocSparse`）与 `zixia/kmd/gpcl/hal/kernel/gc_hal_kernel_video_memory.c`（`gckVIDMEM_DeviceMemoryReservePNMEx`）。

### 4.4 性能 Profiling 与硬件计数器分析（四级观测体系）

| 观测层级 | 工具 / 开关 / API | 核心源码位置 | 采集指标与适用场景 |
|---|---|---|---|
| **1. 框架算子级 Profiler** | `modelzoo` 加 `--profiler`；或使用 `torch.profiler.profile`（自动挂载 PrivateUse1 Stub）及 `torch.zixia.profiler.profile()` | `torch_zixia/csrc/torch/profiler/stubs/zixia.cpp`、`torch_zixia/core/profiler.py`、`modelzoo/utils/profiler_util.py` | 基于 `cudaEventElapsedTime` / `cudaEventQueryOccurUs`，输出 `Self CPU` / `Self ZIXIA` / `ZIXIA total`（`.txt` 与 `.xlsx`），定位热点算子与 Host/Device 占比 |
| **2. 硬件级 Counter Profiler（Cycle 级）** | 环境变量 `VIV_CUDA_PROFILER=1`（或 Runtime `zixiaProfilerStart/Stop`） | `zixia/umd/gpcl/hal/hal.cpp:9466`、`zixia/umd/gpcl/hal/counter_profiler.cpp` | 逐 Kernel 采集硬件级周期计数，包含 **`PF_NN_TOTAL_BUSY_CYCLES`**（TC/NN 引擎忙周期）与 **`ASYNC_DMA_BUSYCYCLES`**（DMA 引擎忙周期），用于精确区分 Compute-Bound vs Memory-Bound！ |
| **3. 编译器与 Tiling 调优追踪** | `TORCHINDUCTOR_ZIXIA_GEMM_HW_AUTOTUNE=1`、`ZXTCTOOLKIT_ENV="SQL_PATH=..."`、`modelzoo` `--autotune` / `--dump_types` | `torch_zixia/patch/_inductor/config.py`、`zxlib/zxtctoolkit/docs/05-command-cache.md` | 探索 HW Tile（`tile_x`/`tile_y`/`kpc`）、`trsp1`、`bankbrick` 搜索空间，或导出逐 Kernel 输入输出做数值 DFX |
| **4. 跨版本回归分析** | `weekly-profiler-comparison/compare.py` | `/root/code/weekly-profiler-comparison/compare.py` | 对比不同 SDK/编译器版本的 Eager & Compile 算子性能回归 |

> **FPGA 真机硬件计数器踩坑必读（来自 `/root/code/zxcompute/doc/weight_host_register_setup.txt`）**：
> 在 S2C FPGA 原型机重启后，GPU 寄存器基址偏移 `0x0` 的 bit 11 可能默认置 1，导致 `PF_NN_TOTAL_BUSY_CYCLES` 和 `ASYNC_DMA_BUSYCYCLES` 全为无效占位值 `4294967295 (0xFFFFFFFF)`。该文档记录了在宿主机通过 `/root/sdk/S2C/bin/chip_status.rb`、`sys_space_view.rb` 和 `sys_space_write.rb` 仅清除该 bit 11 的标准操作规程（**需预约且在设备空闲时由宿主机操作，切勿盲目写固定值**）。

---

## 5. 关键源码索引（建议精读优先级）

| 优先级 | 容器内绝对路径 | 模块归属 | 核心职责与阅读价值 |
|---|---|---|---|
| **P0** | `/root/code/zxcompute/AGENTS.md` | `zxcompute` | 最精炼的 ZX 550 硬件编程铁律：SMEM 256B 对齐、无静默降级、vec4 向量映射、DMA/TC 同步与 PNM 约束 |
| **P0** | `/root/code/zxcompute/src/op/base/pnm.cuh` | `zxcompute` | `PNM_Turbo_Enable` 源码：展示硬件 `0x200000` 寄存器如何动态绑定 Block 与物理 MP 近存分区 |
| **P0** | `/root/code/zxcompute/src/intrinsic/execute.cuh` | `zxcompute` | `executeDMA` / `executeMatmul` / `executeConv2d` 与 `__viv_builtin_function_name(tc_trigger_nn)` 底层发射原语 |
| **P0** | `/root/code/zixia/kmd/gpcl/hal/kernel/gc_hal_kernel_video_memory.c` | `zixia/kmd` | `config_pnm_param`、`gckVIDMEM_DeviceMemoryReservePNMEx`、UMA/NUMA Pool 与 3 级 Buddy 分配器实现 |
| **P0** | `/root/code/zixia/umd/gpcl/hal/hal.cpp` | `zixia/umd` | 设备属性初始化（715–785 行：无 L2、VIP SRAM/PTCM 拆分、`mpCount`）、HRB/BLT 拷贝调度与 `VIV_CUDA_PROFILER` 挂载点 |
| **P0** | `/root/code/torch_zixia/torch_zixia/csrc/custom/ops/RegisterZixiaOps.cpp` | `torch_zixia` | PyTorch 侧所有 Zixia 原生算子总入口（`linear`/`linear_qnt`/`matmul_weight_cvt`/`pnm_alloc`/`flash_attn`/`page_attn`/`flash_mla`） |
| **P1** | `/root/code/zxcompute/doc/requirements/matmul_weight_cvt.md` | `zxcompute` | `trsp1`（16-ch）与 `pnm`（按 `mpDim` 切分 + 2MB 对齐）权重排布的精确数学定义 |
| **P1** | `/root/code/zxcompute/doc/requirements/page_attention.md` | `zxcompute` | Decode 阶段 5D PNM Paged KV-Cache（`[mpDim, blocks_per_mp, ...]`）与 Split-KV 规格文档 |
| **P1** | `/root/code/zxcompute/src/op/matmul/matmul_kernel_direct_with_pipeline_m.cuh` | `zxcompute` | 生产级 Matmul 流水线 Kernel：完整示范 PNM 寻址 + VIP SRAM 双缓冲 + Async DMA + TC 协同 |
| **P1** | `/root/code/zixia/kmd/gpcl/hal/os/linux/kernel/platform/default/gc_hal_kernel_platform_default.h` & `.c` | `zixia/kmd` | PCIe 设备 ID、BAR0/BAR2/BAR4 布局、iATU 与 Synopsys 32 通道 HDMA + MSI-X 实现 |
| **P1** | `/root/code/zixia/umd/gpcl/driver/drv_api.cpp` | `zixia/umd` | `drvPNMAllocContiguous`/`drvPNMAllocSparse`（4413 行起）、`drvMemcpyHtoD_v2_common` 与 `drvDeviceGetAttribute` |
| **P1** | `/root/code/torch_zixia/torch_zixia/csrc/custom/ops/pnm_utils.cpp` & `matmul_weight_cvt.cpp` | `torch_zixia` | PyTorch Tensor 与底层 `cudaPNMContiguousMemAlloc` 及 `ZixiaBackendMeta` 桥接实现 |
| **P1** | `/root/code/torch_zixia/torch_zixia/csrc/c10/ZIXIACachingAllocator.cpp` | `torch_zixia` | PyTorch PrivateUse1 显存缓存分配器（Small/Large 池、2MB 对齐、`expandable_segments`） |
| **P1** | `/root/code/sglang/python/sglang/srt/layers/moe/fused_moe_zixia_fp8.py` & `.../linear/kernels/gdn_zixia_fallback.py` | `sglang` | Zixia 在 SGLang 中的真实适配策略与当前 Triton 后端限制说明 |
| **P2** | `/root/code/zxcompute/src/zxtoolkit/tuning_tiling.cu` & `zxlib/zxtctoolkit/docs/01-overview.md` | `zxcompute` / `zxlib` | SW/HW Tiling 代价模型（PNM 下 `tileN` 约束）与 256B Command SQLite 缓存机制 |
| **P2** | `/root/code/torch_zixia/torch_zixia/patch/_inductor/config.py` & `mm.py` | `torch_zixia` | TorchInductor 对 Zixia DotOp Lowering 与 HW Tile Autotune 的补丁机制 |
| **P2** | `/root/code/torch_zixia/torch_zixia/csrc/torch/profiler/stubs/zixia.cpp` | `torch_zixia` | PyTorch Profiler 底层 Event 计时 Stub |
| **P2** | `/root/code/modelzoo/llm/llm_base.py` & `utils/linear_layout.py` | `modelzoo` | LLM 推理/评测/Profiler/权重转换的端到端参考实现 |
| **P2** | `/root/code/zxcompute/doc/weight_host_register_setup.txt` | `zxcompute` | FPGA 真机 NN/DMA 硬件周期计数器 `0xFFFFFFFF` 排查与寄存器位修复手册 |

---

## 6. 调研发现的环境异常与源码未体现信息（如实声明）

1. **磁盘空间状态更新（2026-12-19 实测）**：
   - `/root/code`（`/dev/nvme0n1p5`）：总量 1.4T，**已清理并恢复至 `99 GiB` 可用（93%）**；
   - 容器根 `/` 与 `/root/model`（`/dev/nvme1n1p1`）：总量 1.8T，**已从 12/16 的 `0` 字节恢复至 `6.4–6.6 GiB` 可用（100%）**；
   - `/dev/shm` 有 `80 GiB` 空闲但挂载为 `noexec`，**不可**作为 `TRITON_CACHE_DIR`（可用于存放 `VP_OUTPUT` `.vpd` 临时文件）。
2. **`vLLM` 仓库定位澄清**：`/root/code/vLLM` 仅为满足 SGLang 导入兼容的辅助空壳安装，不能作为独立 Zixia vLLM 推理后端使用。
3. **`triton` 源码缺失**：`/root/code` 中无 `triton/` 源码目录（`version_query.py` 查询 `triton` 会报目录不存在），仅存有预编译 `.whl` 与 conda 环境中已安装的 `triton/backends/zixia/` 运行时文件（含 `_zixia.*.so`、`compiler.py`、`driver.py`、`matmul.py`）。
4. **硬件实机物理规格（2026-12-19 真机实测已确认）**：
   - PCIe 设备为 **Synopsys `0x16c3:0xabcd`（PCIe Gen5 x16）**（非 Xilinx `0x10ee:0x7012`）；
   - `chipModel=0x1009800`（`chipRevision=0x8005`），但当前 FPGA 比特流仅激活 **`1 MP (get_mp_dim()==1) × 1 Cluster (multi_processor_count==1)`**；
   - 真实工作主频约 **`5.0–5.5 MHz`**（`CU_ATTR[13] CLOCK_RATE=4599530` kHz 仅为占位常数）；显存 `64.000 GiB`（`free=63.928 GiB`），`L2_cache_size=0`，`warp_size=64`，`SMEM=1,277,952 B`（1.22 MiB）；因 `mpCount==1`，`pnm_alloc(..., use_pnm=True)` 在 UMD 被拒绝。详尽实测见第 8 节与 [fpga_empirical_exploration_report.md](fpga_empirical_exploration_report.md)。
5. **`zx-smi` 管理节点未启用**：宿主机当前仅见 `/dev/zxgpu`，不存在 `/dev/smi_ctrl`（与 `insmod_soc.sh` 中 `smi_ctrl=0` 一致），因此在不重装驱动的情况下依赖 `/dev/smi_ctrl` 的 `zx-smi` / `zxml` 功能可能不可用。
6. **`zxcompute` 历史设计文档清理**：`matmul_weight_cvt.md` 注明 `zxcompute` 自 commit `8a8af070` 起移除了大部分 `doc/design/` 历史设计文档，当前文档以 `doc/requirements/` 与 `doc/checklist/` 为准。

---

## 7. 2026-12-16 增量排雷实证（面向开箱即用边界的源码级深查）

> 本节基于 2026-12-16 对 `lsw-dev` 容器的严格只读复核，增量补充前期未覆盖的**实机硬件拓扑线索、`cmodel` 边界、远端 `sglang` 现状、关键算子/PNM 硬限制、Triton/Graph/HRB 能力与完整硬件 Counter 清单**。以下结论严格区分「源码/日志实证」与「待上机实测」。

### 7.1 环境状态漂移与阻塞级构建陷阱（2026-12-16 实证）

1. **核心仓库分支与编译产物变动**：
   - **`torch_zixia` 分支回退**：于 2026-12-16 15:46 被切回并重编安装为 **`test_sglang`（`ac6f6ef`）**（`pip show torch-zixia` 为 `1.0.0+gitac6f6efc`）。对比先前调研的 `cf9abff`，`test_sglang` **缺少** `flash_attn_varlen_forward`（4D Paged Prefill）、`recurrent_gated_delta_rule`、`convolution3d` 以及 `matmul_weight_cvt` 对 3D batched 权重的支持（`git diff HEAD..cf9abff -- torch_zixia/csrc/custom/ops/`）。
   - **`sglang` / `transformers` / `zxcompute` 更新**：`sglang` 当前位于 **`develop`（`16b4b2a`）**（含 `mixtral8x7B`、`deepseek_r1_mini_qnt`、`deepseek_r1_7b`、`Qwen3.5-*` 适配）；`transformers` 位于 `test_sglang`（`7a95b4fc7`）；`zxcompute` 位于 `master`（`f144447c`，2026-12-16 09:57 重编安装至 `VCC_SDK_SOC/lib/`，新增 `causal_conv1d_varlen` 并修复 multi-batch FP16 `DIRECT_MM` 行错位）。
2. **`zxcompute` 编译期 `-DSIMULATED_PNM=1` 陷阱（重大实证）**：
   - 核查 `/root/code/zxcompute/build/src/**/flags.make` 发现，当前已安装到 `VCC_SDK_SOC/lib/libzximpl.so` 的所有 `zxcompute` 目标（含 `page_attention`、`matmul`、`zxtoolkit`）均以 **`-DSIMULATED_PNM=1`** 编译！
   - 根因见 `/root/code/zxcompute/cmake/FeatureFlags.cmake:12-27`：仅当编译期环境变量 `ZX_DEVICE_TYPE` 为 `"SOC"` 或 `"PALLADIUM"` 时才定义 `-DSIMULATED_PNM=0`；`"CMODEL"`、`"FPGA"` 或未设置均落入 **`-DSIMULATED_PNM=1`**！
   - **直接后果**：在 `SIMULATED_PNM=1` 下，`pnm.cuh:13-26` 不读取硬件 `0x200000` 寄存器而退化为软件 `blockIdx.x / (gridDim.x / mpDim)` 静态切分，`paged_attention.cu:88-103` 跳过 2 MiB 对齐，`paged_attention_run.cu:85-100` 走 `USE_PNM=false` 模板分支。如需验证真硬件 `0x200000` 亲和，**必须确认以 `ZX_DEVICE_TYPE=SOC` 重新编译相关算子**（前提是先清理磁盘）。

### 7.2 硬件真实规格、多 MP/Cluster 线索与 `cmodel` 无卡验证边界

1. **驱动与芯片库中记录的多 MP / Cluster 配置谱系（源码实证）**：
   - KMD `/root/code/zixia/kmd/gpcl/hal/os/linux/kernel/gc_hal_kernel_platform.h:65-93`（`gpu_reg_layout[]`）定义了单板最多 2 Die ×（2 `CORE_MP` [NORTH/SOUTH, `com_cfg_value=0xff`] + 4 `CORE_MP_LITE` [`0x1`]）。
   - KMD `/root/code/zixia/kmd/gpcl/hal/kernel/gc_hal_kernel_video_memory.c:2693-2715`（`config_pnm_param`）通过 `BUG_ON` 强制 `pnm_node_nums ∈ {1, 2, 4}`（`mpNums` 为 3 或 5 时减 1）。
   - `/root/code/zixia/zixia_commons/hal/inc/gc_feature_database.h` 收录 7 套芯片规格（均 `ChipRevision=0x8005`、`L1CacheSize=0x40` [64KB]、`NNCoreCount=8`、`NNMadPerCore=32`、`VIP_SRAM_SIZE=0x180000` [1.5 MiB]、`GPU_AXI_BUS_WIDTH=AXI_BUS_WIDTH=0x80` [128B]、`PHYSICAL_VIP_SRAM_WIDTH_IN_BYTE=0x100` [256B]）：
     | ChipID | `CoreCount` (MP) | `ClusterAliveMask` (Clusters/MP) | 备注 |
     |---|---|---|---|
     | `0x9100` (L4892) / `0x1009100` (L988) / `0x3009100` (L6844) | `1` / `2` / `4` | `0x1` (1 Cluster/MP) | `cc9100_0061` 家族 |
     | `0x9700` (L2940) / `0x3009700` (L1964) | `1` / `4` | `0x7f` (7 Clusters/MP) | 多 Cluster 变体 |
     | `0x9800` (L5868) / `0x1009800` (L3916) | `1` / `2` | `0xff` (8 Clusters/MP) | 如 `0x1009800` 共 16 Clusters（与 `zxblasltMatrixTransform_checklist.md:32` CMODEL 实测 `multiProcessorCount=16, warpSize=64` 吻合） |
   - **待上机实测**：所有现存只读日志均未打印本机 `XH410G-106-B0` 实际枚举到的 `chipID`、`mpCount` 与 `totalClusterAliveCount`；**预约上机第 1 分钟必须执行 `torch.ops.zixia.get_mp_dim()` 与 `torch.zixia.get_device_properties(0)` 核实**（若 `mpCount == 1`，多 MP 实验在本板物理不可行）。
2. **FPGA 实机周期级带宽与推理速度基线（日志实证）**：
   - `modelzoo/logs/`（`compile, dynamic=True, FLASH_ATTENTION, trsp1=False, pnm=False`）：
     - `Qwen3-0.6B`：加载 `9.66s`，TTFT `13.15s`，TPOT **`9.44s`**；
     - `Llama-3.2-1B`：加载 `18.52s`，TTFT `17.46s`，TPOT **`13.23s`**；
     - `Llama-2-7B`：加载 `89.31s`，TTFT `97.89s`，TPOT **`64.57s`**；
     - `Llama-3-8B`：加载 `116.60s`，TTFT `102.69s`，TPOT **`71.76s`**（按 16 GB 权重推算墙钟等效带宽仅 **~223 MB/s**，确证 FPGA 处于极低主频）。
   - `zxcompute/doc/checklist/FusedPostConvPrep_checklist.md:873-915`（FPGA 102 板实测 `VIV_CUDA_PROFILER=1`）：单周期等效带宽 CC 直访（GLOBAL）路径为 `1.37–2.39 B/cyc`（大维渐近 `5.0–6.7 B/cyc`），而 Async DMA 路径达 **`6.0–10.26 B/cyc`**，实证片内 Async DMA 相比无 L2 CC 直访具备 **~3–5× 周期级带宽优势**。
3. **`cmodel` 无卡验证边界（源码/日志实证）**：
   - **当前环境不可开箱使用**：`/root/code/zixia/` 仅有 `VCC_SDK_SOC`，无预编译 `VCC_SDK_CMODEL`（`/opt`、`/usr/local` 亦无）。源码在 `/root/code/zixia/cmodel`（支持 `./build.sh -p CMODEL`），但在清理 `/` 0B 与 `/root/code` 11G 磁盘前无法自行编译。
   - **功能与速度极限**：据 `torch_zixia/csrc/custom/ops/pnm_utils.h:25-26`、`zixia/umd/gpcl/hal/hal.cpp:709` 与 `zxcompute/doc/checklist/`（`zxblasDot`、`zxcoreConv3d`、`FusedPostConvPrep`）：
     - **不支持真实 PNM**：`cudaPNMContiguousMemAlloc` 在 CMODEL 必失败，必须 `use_pnm=false` + `SIMULATED_PNM=1`；不支持 ManagedMemory/HMM（`supportManagedMemory=0`）。
     - **仅适合小规模单算子功能回归**：`11.13weekly_testcase/results_cmodel/add_eager.txt` 中 2 次 `[1,16,1,55]` `aten::add` 耗时 `64 ms`；`FusedPostConvPrep_checklist.md:1078` 22M 元素单算子矩阵需 `378 s`；超大 shape 不可行且个别用例（如 `conv3d_cc_dma_tail_ci`）存在 CMODEL 特有死锁或非有限权重 `SIGABRT`（`zxcoreConv3d_checklist.md:845, 877`）。**无法用于端到端 LLM 吞吐/多 MP 实验。**

### 7.3 远端既有 `sglang` 适配现状（源码与日志实证）

- **真实跑通记录**：
  - `/root/code/run_model_matrix.sh` 覆盖 14 个模型，全部使用 `--device zixia --attention-backend torch_native --context-len 128 --skip-server-warmup`。
  - `/root/code/matrix/results.jsonl` 证实 `Qwen3-0.6B` HTTP 200 通过（加载 `15.56s`，ready `265s`，5 tokens 请求 `388.46s`）；`/root/code/sglang_1214_2_4_4.jsonl` 证实 `Llama-3.2-1B-Instruct`（`concurrency=2, in=4, out=4`）通过（总时长 `280.19s`，`mean_ttft=141.86s`，`mean_tpot=43.55s`）。
- **已接入与未接入的 Zixia 能力**：
  - **已调用**：仅 3 个原生算子——`torch.ops.zixia.linear`（`srt/layers/quantization/unquant.py:165`）、`torch.ops.zixia.linear_qnt`（`fp8_utils.py:901`、`fused_moe_zixia_fp8.py:44`）、`torch.ops.zixia.rms_norm`（`layernorm.py:570`，且在 L562–569 明确注明需先 `.contiguous()` 规避 stride 忽略 bug），以及 `torch.zixia.synchronize()`（`logits_processor.py:340,355,370`）。
  - **未启用**：未调用 `matmul_weight_cvt`（无 `trsp1`/`pnm`）、`pnm_alloc`、任何原生 Attention（全程 `torch_native`）、`CUDA Graph`（`matrix/qwen3_0.6B.log` 首行明确因 `torch_native` 自动禁用）与 `torch.compile`。

### 7.4 关键算子与 PNM 接口的真实签名及硬约束（源码实证）

基于 `/root/code/torch_zixia/torch_zixia/csrc/custom/ops/`（`RegisterZixiaOps.cpp`、`pnm_utils.cpp`、`matmul_weight_cvt.cpp`、`linear.cpp`、`page_attn.cpp`、`rms_norm.cpp`、`cvt_layout.h/.cpp`）及 `/root/code/zxcompute/src/op/`：

| Python 接口 (`torch.ops.zixia.*`) | 真实签名与底层路由 | 关键硬约束与极易踩坑实证 |
|---|---|---|
| `pnm_alloc` | `(int alloc_bytes, int user_bytes, bool use_pnm) -> Tensor`（1D `uint8`） | `use_pnm=True` 调 `cudaPNMContiguousMemAlloc`（需真硬件支持，模拟器失败）；`False` 退回 `cudaMalloc`。**不带 `ZixiaBackendMeta`**，且 Python 侧无 API 为其 slice/view 附加 `ZixiaBackendMeta(trsp1, pnm)`！ |
| `matmul_weight_cvt` | `(Tensor weight, bool kn_corder, bool trsp1, bool pnm) -> Tensor` | **重大实证**：`matmul_weight_cvt.cpp:72-74`（`test_sglang` 与 `cf9abff` 均如此）调用 **`at::empty`（普通 UMA `ZIXIACachingAllocator`）而非 `cudaPNMContiguousMemAlloc`**！仅重排数据并在 `TensorImpl` 挂载 `ZixiaBackendMeta`；`K%16==0`（`trsp1`）、`N%mpDim==0`（`pnm`）；不支持 FP8/uint8（`matmul_weight_cvt.md:181`）；`test_sglang` 仅支持 2D（`cf9abff` 支持 2D/3D）。且 `zxcompute` `matmul` 按单权重 `ALIGN_2MB` 硬算跨 MP 偏移（`b_offset_mp`），**零 C++ 改动无法把多权重拼进 Unified Slab**。 |
| `weight_layout_flags` | `(Tensor weight) -> (bool trsp1, bool pnm)` | **只读查询** `ZixiaBackendMeta`（`cvt_layout.cpp:38-41`），无对应的 `set_weight_layout_flags`。注：在 `profiler_falcon3_1B` 日志中该方法被高频调用 508 次，占用了 `3.70%`（1.349s）ZIXIA 时间。 |
| `linear` / `linear_qnt` | `linear(input, weight, bias)` → `zxcore::Linear`<br/>`linear_qnt(input, in_scale, weight, w_scale, bias, out_dtype, block_size)` | `linear.cpp:27-28` 依赖 `weight` 的 `ZixiaBackendMeta` 开关 `SetPnm` / `SetTrsp1ChNumWeight`；`zxcompute` `matmul` 的 `DIRECT_MM_PIPELINE_M` 与 `SPLITK_CHUNKX` 均支持 `PNM`（即 Prefill/Decode 可共享 `trsp1+pnm` 权重，但 `tuning_tiling.cu:133,155` 强制 `min_split_n = mp_num`，且 `TRITON_ENABLE_LOWERING_DOTOP=1` 拒绝 `pnm` 权重）；`linear_qnt` 硬编码 `SetPnm(0)`、`SetQuantBlockSize(128)`、`ZX_R_8F_E4M3`。 |
| `flash_attn_varlen_func` | `(out, q, k, v, cu_seqlens_q, seqused_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal, block_table, ...) -> Tensor`<br/>→ `zxattn::PagedAttentionForward` → `op::page_attention` | **三大颠覆性硬限制**：<br/>1. **仅 Decode (`max_seqlen_q == 1`) + 仅 FP16**：`paged_attention.cu:67-71` 明确未实现 causal mask（Prefill 算错）；`paged_attention_kernel.cu:38,286,354` 硬编码 `half*`（BF16 未启用）。<br/>2. **5D 布局 `[mpDim, blocks_per_mp, page_size, H_kv_per_mp, D]` 是按 `H_kv` 头切分 MP，而非按序列块切分 MP！**：`paged_attention_plan.cu:73-83` 算 `kv_head_total = head_k_per_mp * mpDim`、`h_h_k_ratio = h / kv_head_total`（`h < kv_head_total` 时 L81 直接 `exit(EXIT_FAILURE)`！）；`paged_attention_metadata_kernel.cuh:58-62` 注释掉了 `cur_mp != block_mp`，仅按 `block_idx % MAX_CLUSTER_NUM` 刚性切分同 MP 内 Cluster，**`block_table` 无法把逻辑块路由到指定 `mp_id`**！<br/>3. **运行期开销与对齐**：`page_block_size` 上限 256（测试覆盖 `64`/`256`，`16` 未验证）；每次调用执行 **1 次同步 D2H `cudaMemcpy`（`paged_attention_run.cu:58`，破坏 Graph 捕获）+ 4 个 Kernel**，其中 `combine_kernel`（`paged_attention_kernel.cu:296-324`）单线程串行规约 `mpDim × MAX_CLUSTER_NUM`。 |
| `flash_attn_varlen_forward` | 4D Prefill/Decode Paged/Varlen FlashAttn（**仅 `cf9abff` 已注册，`test_sglang` 缺失**） | `zxattn_flash_attention_varlen_wrapper.cu:124-136` **严格仅支持 4D UMA Paged KV (`[num_blocks, page_size, H_kv, D]` 或 HND)**，显式拒绝 5D PNM KV（`"not implemented yet"`）；`page_block_size` 须为偶数（`>=2`）。同理 `zxcompute` `reshape_and_cache_flash.cu:31` 也仅支持 4D KV。 |
| `rms_norm` | `(Tensor input, Tensor weight, float esp) -> Tensor` | `rms_norm.cpp:33` 硬编码 `norm_axes={2}`；且底层忽略非连续 stride（`sglang/layernorm.py:562-570` 实证非连续 view 必须先 `.contiguous()`）。 |

- **关于 `pnm.cuh`（`0x200000` 寄存器）MP 子集调度限制**：`zxcompute/src/op/base/pnm.cuh:42-50` 仅从硬件只读寄存器 `0x200000` 读取当前 Block 被硬件前端分配到的 `(mpIdx, mBlockIdx)`，**不支持从 Kernel 或调度器侧指定仅激活部分 MP 子集（`k_i < mpDim`）**；`matmul_kernel_*.cuh` 均按 `x_per_mp = gridDim.x / mpDim` 全量占满全部 MP。

### 7.5 Triton 融合、CUDA Graph / `ZIXIAGraph` 与 HRB / CommandBundle 边界

1. **Triton 3.4.0 Zixia 后端（非 `tt.dot` 算子可用，复杂 `tt.dot`/GDN 受限）**：
   - `/root/.conda/envs/dev/lib/python3.12/site-packages/triton/backends/zixia/compiler.py:144-335` 完整打通 `TTIR -> TTGIR -> LLVM-IR -> VBCL -> zxbin`。实机 `modelzoo/profiler/profiler_falcon3_1B_compile_dynamic_2026_12_14_16_20_04.txt` 已实证 `triton_poi_fused_embedding_0`、`triton_poi_fused__to_copy_cos_mul_sin_2`、`triton_poi_fused_add_cat_mul_2`、`triton_poi_fused_add_10` 等纯访存/向量融合 Kernel 在 SOC FPGA 正常运行。
   - **已知硬件/后端约束**：`warp_size = 64`（`driver.py:630`，非 32）；动态 SMEM > 48KB 需 `cuFuncSetAttribute` opt-in（`driver.py:581`）；存在特定 dtype `atomic_add` 限制（`torch_zixia/__init__.py:1009-1022`）；不支持 Gluon（`compiler.py:366`）；复杂 block-FP8 `tt.dot` 与 GDN `chunk_gated_delta_rule_fwd_kkt_solve_kernel` 会在 `make_llir` 失败（`fused_moe_zixia_fp8.py:10-14`、`gdn_zixia_fallback.py:4-7`）。
   - **结论**：编写纯向量/归约/访存型 `@triton.jit` 融合算子（`Add+RMSNorm`、`SiLU+Mul`、`RoPE+StoreKV`）**无需改编译器，具备高可行性**。
2. **CUDA Graph / `ZIXIAGraph`、HRB 与 `command_modify.cuh`（半成品/内部原语边界）**：
   - **UMD 层已实现 `cuGraph*`**：`zixia/umd/gpcl/driver/drv_api.cpp:15444-16521` 与 `graph.cpp` 完整实现 `cuGraph*` 与 Stream Capture（含 2026-11-26 commit `50c01776` 修复）。
   - **PyTorch 层未暴露 Python API**：`torch_zixia/csrc/ATen/ZIXIAGraph.cpp` 虽已编译入 `ZIXIAGraph.cpp.o`，但 **`torch_zixia/__init__.py` 与 `csrc/torch/` 均未提供 Python 绑定（`torch.zixia.CUDAGraph` / `ZIXIAGraph` 不存在）**，`ProcessGroupZCCL.cpp:1870` 仍留有 `// gemini_todo: graph`；且 `paged_attention_run.cu:58` 的同步 D2H `cudaMemcpy` 本身即违反 Stream Capture 规范。
   - **HRB / `command_modify.cuh` / `zxtctoolkit`**：HRB（`umd/gpcl/hal/hrb_queue.cpp`）为 UMD 内部包提交环；`command_modify.cuh` 为 `zxcompute` 设备端 `__device__` 内部原语；`zxtctoolkit` SQLite 缓存（`05-command-cache.md`，经 `ZXTCTOOLKIT_ENV="SQL_PATH=..."` 启用，默认 bypass）仅缓存首次 256B Command 生成以省冷启动 Plan 时间，**均不提供 Python 侧免发射复用机制**。

### 7.6 硬件级 Profiling Counter 完整开箱清单（`VIV_CUDA_PROFILER=1`）

根据 `/root/code/zixia/umd/gpcl/hal/counter_profiler.cpp:577-755, 1372-1373`，设置 `VIV_CUDA_PROFILER=1` 后，UMD 对**每个 Kernel、每个 GPU（MP）、每个 Cluster** 自动打印以下 **17 项硬件级指标**（开箱可用，无需修改驱动）：

| 类别 | 打印字段名 | 底层硬件探针来源（`counter_profiler.cpp`） | 分析用途 |
|---|---|---|---|
| **标识与墙钟** | `VPC_KERNELNAME`、`VPC_ELAPSETIME` (ms) | `profilerKernelInfo` + 时间戳（L1372–1373） | Kernel 级定位与墙钟耗时 |
| **总周期与空忙** | `GPUTOTALCYCLES`、`GPUBUSYCYCLES`、`GPUIDLECYCLES` | `MDUID_HI` GlobalTimer（L469–543）与 `0x53`（L674–678） | **频率无关**的总执行周期与空闲气泡占比 |
| **三引擎占用** | `PF_NN_TOTAL_BUSY_CYCLES`、`ASYNC_DMA_BUSYCYCLES` | `MDUID_TC` `0x26`（L638–641）与 `0x5f`（L643–646） | 精确拆分 TC 矩阵计算 vs 片内 Async DMA 重叠率（注：需确保重启后偏移 `0x0` bit 11 为 0，避免 `0xFFFFFFFF`） |
| **片上 VIP SRAM** | `TOTAL_SRAM_READ`、`TOTAL_SRAM_WRITE` | `MDUID_TC` `0x2A`（L630）、`0x2B`（L633） | 量化片上 Scratchpad 活跃周期 |
| **片外 DRAM/AXI 流量** | `TOTAL_READ_BANDWIDTH (MByte)`、`TOTAL_WRITE_BANDWIDTH (MByte)` | `MDUID_HI` `0x01/0x10`（读）、`0x02/0x11`（写）64-bit 累加（L650–671；另有 TC `0x1E-0x21`、`0x08/0x09`） | **核心指标！直接实测无 L2 融合/布局优化减少的真实片外 DRAM 读写 MB 数与 B/cycle 带宽** |
| **访存延迟（拥塞诊断）** | `TOTAL_READ_LATENCY`、`TOTAL_WRITE_LATENCY`、`MAX_READ_LATENCY`、`MAX_WRITE_LATENCY`、`AVERAGE_READ_LATENCY`、`AVERAGE_WRITE_LATENCY` (cycle) | `MDUID_TC` `0x31/0x32` 等与总请求数比值（L608–614, 720–725） | 量化访存排队延迟与内存通道拥塞（可弥补缺少细粒度 instruction-stall counter 的不足） |

> 附注：另存在环境变量开关 `VP_SUPPORT_FPGA_COUNTER=1`（开启 `MDUID_PA`）、`VP_SUPPORT_L2_COUNTER=1`（ZX 550 无 L2）、`VP_SUPPORT_DX11_COUNTER=1`（L88–106）。此外 `torch_zixia` `Stream`（`core/streams.py:14-29`）已完整支持 `Stream(device=dev, priority=0)` 参数。

---

## 8. 2026-12-19 真机全栈实测关键修正与增补（完整报告见专项文档）

> 2026-12-19 在获得 `XH410G-106-B0` FPGA 权限后，完成了全栈硬件探针、PCIe/DRAM 带宽标定、原生算子与 Triton 3.4.0 融合实测、17 项硬件计数器剖析及 `mini-sglang-3ddram` L0–L3 端到端验证。以下列出对第 1–7 节静态分析的 **8 项关键实机修正与新增发现**（完整表格与数据见 [fpga_empirical_exploration_report.md](fpga_empirical_exploration_report.md)）：

1. **硬件拓扑实机定性**：PCIe 为 **Synopsys `0x16c3:0xabcd` Gen5 x16**；`chipModel=0x1009800`，但当前比特流实装激活 **`1 MP × 1 Cluster`**（`get_mp_dim()==1`, `multi_processor_count==1`），工作主频实测 **`~5.0 MHz`**。因 `drv_api.cpp:4444` 拒绝 `mpCount==1`，`pnm_alloc(..., use_pnm=True)` 在本板当前比特流必败。
2. **17 项硬件计数器真实作用域修正**：实测重启前后 bit 11 均已清零（无 `0xFFFFFFFF`）；但 **`TOTAL_READ/WRITE_BANDWIDTH (MByte)` 仅统计 TC/NN 引擎流量**（`MDUID_HI 0x01/0x02` 在当前比特流返 0）。Async DMA 通过 `ASYNC_DMA_BUSYCYCLES`、`TOTAL_SRAM_READ/WRITE` 与 `TOTAL/AVERAGE_READ/WRITE_LATENCY`（可反推 256B 请求数）观测；CC / Triton 核通过 `GPUTOTALCYCLES` / `GPUBUSYCYCLES` 观测。
3. **三大隐藏系统带宽悬崖（静态调研未覆盖）**：
   - **Pageable D2H (`0.29 MB/s`) vs Pinned D2H (`219.7 MB/s`) — `363×–750×` 悬崖**：`drv_api.cpp:6702` 在非阻塞 + 未 pin 时强制 CPU BAR2 MMIO 读；所有 D2H（尤其 Sampler logits）必须使用 `pin_memory=True`；
   - **连续 D2D `copy_()` (`0.60 MB/s`) vs CC (`51.3 MB/s`) / TC `trsp1` (`378.5 MB/s`) — `85×–631×` 悬崖**：`hal.cpp:8302` 硬编码 `hwType = HWCOPY_CPU`，导致连续张量 D2D `copy_()` 绕回宿主机 CPU 做 BAR2 MMIO；
   - **设备侧 `bf16→fp16` Cast (`3.88 MB/s`) 较 CPU 慢 `1,124×`**：权重加载必须在 CPU 侧完成 dtype 转换再 H2D（`Qwen3-0.6B` 加载从推算 `~810 s` 降至 `11.65 s`）。
4. **`trsp1` 权重双红利与 `.contiguous()` 陷阱**：`matmul_weight_cvt(..., trsp1=True)` 返回列主序 `stride=(1, N)`（`is_contiguous()==False`），**严禁再调 `.contiguous()`**（否则强行转置物理块并丢弃 `ZixiaBackendMeta`，导致乱码且慢 `8.5×`）。正确调用下 `Llama3-8B` Linear 周期加速 **`5.27×`**（TC 有效带宽 **`86.4 B/cycle` = 67.5% AXI 峰值**），`lm_head (151936×1024)` 亦支持 `trsp1` 并提速 **`4.71×`**（误差 `0.00000`）。
5. **原生 `rms_norm` 与 5D `flash_attn_varlen_func` 实测能力更新**：
   - 当前 `zxcompute 988fcbbe` 中，`torch.ops.zixia.rms_norm` 已实测正常支持 2D/3D 非连续输入（误差 `0.0019`），且因走 Async DMA + VIP SRAM 相对 PyTorch 提速 **`4.97×–36.10×`**；
   - `torch.ops.zixia.flash_attn_varlen_func` 实测完整支持 **`page_size=16/32/64/256`**（误差 `≤5e-5`），较 `torch_native` 提速 **`6.37×–140.48×`**；固定 `B=4, Sk=256` 下 `page_size=16→64→256` 带来 **`3.27×` 硬件周期加速**、`3.56×` DMA 缩减与 `16×` TC 读放大消除。
6. **无 L2 + Async DMA 融合反转定律**：Triton 3.4.0 Zixia 后端一次编通 3 个融合核（`FusedRoPEAndStoreKV` 获 **`27.65×` 周期加速**、`FusedSiLUMul` 获 `1.39×–6.10×`）；但 `FusedAddRMSNorm` 在 Decode `M=1, N=4096` Triton 胜 `1.32×` 周期 / `3.53×` 墙钟，在 Prefill `M=128, N=4096` 反输给原生 Async DMA `rms_norm` **`4.72×` 周期**（Triton 走 CC 无 DMA）。
7. **工具链与 `torch_zixia` 最新分支更新**：`zxcc` 独立编译真机验证通过；`torch.compile` 开箱提速 `10.68×`；`torch_zixia` `origin/master`（`5f8ceac`, Dec 17）已合入 `set_weight_layout`、`near_memory.cpp` 与 `flash_attn_varlen_forward`。
8. **`mini-sglang-3ddram` 端到端实测成果**：L0–L2 `4/4` 全绿；L3 真实 28 层 `Qwen3-0.6B` 5/5 逐 token 与 CPU FP32 Golden 完全一致（`gen5=197.01 s`，快于远端官版 `sglang` `388.46 s` 近 2×）；全宽单层 5 级消融（`B=4, Sk=256`）实现 **`42.58×`（`Qwen3-0.6B`）与 `19.56×`（`Llama-3-8B`，TC 利用率 `82.7%`）** 硬件周期加速。
