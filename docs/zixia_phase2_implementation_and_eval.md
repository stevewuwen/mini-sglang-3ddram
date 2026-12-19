# Zixia FPGA Phase 2（多 MP 就绪）代码合入方案与真机实测验收报告

> **完成日期**：2026 年 12 月 19–20 日（实机环境：`XH410G-106-B0`，`zxgpu.ko 7.0.0.114`，`mpDim=1`，`~5.0–5.5 MHz`，`PyTorch 2.7.0a0 + torch_zixia 1.0.0+gitac6f6efc + Triton 3.4.0`）
> **关联前置报告**：[fpga_empirical_exploration_report.md](fpga_empirical_exploration_report.md)（L0–L3 探索与全宽单层 5 级消融）
> **核心结论**：
> 1. Phase 2 全部改造（4 处带宽悬崖/缺陷修复 + 多 MP 就绪 5D `ZixiaKVCache` + Hybrid P/D `ZixiaAttentionBackend` + 3 个无 L2 Triton 融合核 + 阶段自适应融合调度）已正式合入 `python/minisgl/` 主干，**100% 保持 CUDA/CPU 兼容**。
> 2. **全部 9 项 Zixia 回归测试（`test_zixia_phase2.py` 5/5 + `test_zixia_cmodel.py` 4/4）真机通过**。
> 3. **真实 28 层 `Qwen3-0.6B` 全模型端到端验收**：
>    - 短上下文（`B=1, Sk=5→9`）：**5/5 Greedy Token 100% 精确对齐 CPU FP32 Golden**；Mean TPOT 由 Phase 1 的 `37.05 s` 降至 **`9.22 s`**（稳态 **`8.92–9.07 s`**，**`4.02×`**，**已超越官方静态图 `modelzoo` 的 `9.44 s`**）；5-token 总耗时由 `197.01 s` 降至 **`58.44 s`**（较 Phase 1 快 **`3.37×`**，较官方 `sglang` 的 `388.46 s` 快 **`6.65×`**）。
>    - 多页批处理（`B=4, Sk=256`，真实 28 层 `Engine.forward_batch`）：`L3_ps16` **`31.33 s` / `122.21M cyc`** → `L4_ps16`（+机制 1 Triton 融合）**`23.60 s` / `96.97M cyc`**（`1.33×` 墙钟 / `1.26×` 周期）→ `L5_ps64`（+机制 2 `ps=64`）**`15.02 s` / `53.96M cyc`**（`2.09×` / `2.26×`）→ `L5_ps256`（`ps=256`）**`13.30 s` / `44.65M cyc`**（较 L3 快 **`2.35×` 墙钟 / `2.74×` 硬件周期**，Kernel 数 `1,096 → 400`，`ASYNC_DMA_BUSY` 降 **`3.51×`**，4 组输出 Token 100% 一致，折合 **`3.33 s/tok`**）。
>    - 4 并发 E2E Serving（France/Germany/Japan/Italy）：4/4 输出完全正确（修复了实测暴露的 `torch_zixia ac6f6ef` 大词表 `B≥2` `argmax` 上游归约损坏 Bug）。

---

## 1. 代码改动总览（文件级映射）

| 阶段 | 文件路径 | 类型 | 核心职责 |
| :--- | :--- | :---: | :--- |
| **基础设施 / 多 MP 抽象** | [zixia_config.py](../python/minisgl/utils/zixia_config.py) | 新建 | `ZixiaTopology` 运行时探测（`mp_dim` / 算子能力）、正交消融开关读取、`convert_zixia_linear_weight`、`prepare_model_weights_for_zixia`（含 tied `lm_head` 影子权重保护） |
| **基础设施导出** | [utils/\_\_init\_\_.py](../python/minisgl/utils/__init__.py) | 更新 | 导出全部 Zixia 配置与拓扑接口 |
| **Stage 2.1（加载加速）** | [models/weight.py](../python/minisgl/models/weight.py) | 更新 | `load_weight(..., dtype=...)` 在 CPU 侧完成 `bf16→fp16` 转换后再 H2D，规避设备端 `1,124×` 转换悬崖 |
| **Stage 2.1（`trsp1+pnm` 契约）** | [layers/linear.py](../python/minisgl/layers/linear.py)<br/>[layers/embedding.py](../python/minisgl/layers/embedding.py) | 更新 | 保护 `trsp1`/`pnm` 权重的 `(1, N)` stride 与 `ZixiaBackendMeta`（严禁 `.contiguous()`），缓存转换标记消除热路径查询；`ParallelLMHead._trsp1_weight` 保护 `tie_word_embeddings=True` 下的 `embed_tokens` |
| **Stage 2.1（零 `copy_()` Norm）** | [layers/norm.py](../python/minisgl/layers/norm.py) | 更新 | 去除 `_rmsnorm_zixia` 无效 `.contiguous()`；彻底消灭 `RMSNormFused` 的两处 `0.60 MB/s` D2D `copy_()`；接入阶段自适应 `FusedAddRMSNorm` 分发 |
| **Stage 2.1（Pinned 采样与防归约 Bug）** | [engine/sample.py](../python/minisgl/engine/sample.py) | 更新 | 复用 `pin_memory=True` CPU 缓冲以 `220 MB/s` PCIe DMA 读回 FP16 logits，在 CPU 执行 Greedy `argmax` 与 FP32 top-k/top-p，兼治 `0.29 MB/s` 悬崖与 `B≥2` 大词表 `argmax` 损坏 |
| **Stage 2.2（多 MP 5D KV 池）** | [kvcache/zixia_pool.py](../python/minisgl/kvcache/zixia_pool.py)<br/>[kvcache/\_\_init\_\_.py](../python/minisgl/kvcache/__init__.py) | 新建 / 更新 | 5D 原生布局 `[mp_dim, num_pages, page_size, head_k_per_mp, head_dim]` 按层独立分配；多 MP 下自动按 2 MiB 对齐走 `pnm_alloc` |
| **Stage 2.2（Hybrid P/D Attention）** | [attention/zixia.py](../python/minisgl/attention/zixia.py)<br/>[attention/\_\_init\_\_.py](../python/minisgl/attention/__init__.py)<br/>[attention/cpu.py](../python/minisgl/attention/cpu.py) | 新建 / 更新 | 注册 `"zixia"` 后端：Decode（含 1-token prefix hit）走 5D `flash_attn_varlen_func`，纯 Prefill 走 4D `flash_attn`，前缀命中 Prefill 走多 MP 兼容 5D gather + 安全 FP32 掩码 |
| **Stage 2.2（引擎与默认策略）** | [engine/engine.py](../python/minisgl/engine/engine.py) | 更新 | 启动时自动 `prepare_model_weights_for_zixia`、`attention_backend="auto"` 自动选 `"zixia"` 并默认设 DMA-aware `page_size=64`、复用 pinned token D2H 缓冲 |
| **Stage 2.3（无 L2 Triton 3 融合核）** | [kernel/triton/zixia_fused.py](../python/minisgl/kernel/triton/zixia_fused.py)<br/>[layers/attention.py](../python/minisgl/layers/attention.py)<br/>[layers/activation.py](../python/minisgl/layers/activation.py) | 新建 / 更新 | 实现并接入 `triton_fused_rope_and_store_kv_5d`（支持非连续 `qkv` / QK-Norm 后张量 / 多 MP 5D 直写 / Prefill `k_out` 回写）、`triton_silu_and_mul` 与 `triton_fused_add_rmsnorm` |
| **回归测试** | [tests/zixia/test_zixia_phase2.py](../tests/zixia/test_zixia_phase2.py) | 新建 | 5 项全覆盖真机单测与 E2E 测试（含 tied-bf16 Qwen3、多 MP 5D 布局与 `B=4×151,936` Pinned 采样回归） |

---

## 2. Stage 2.1 关键设计细节：5 处硬件/软件栈深坑根治

1. **CPU 侧 `bf16→fp16` 权重转换（[models/weight.py](../python/minisgl/models/weight.py#L90-L100)）**：
   - `load_weight` 在 Zixia 上原本已将 `safetensors` 暂存到 CPU，但此前在 `engine.py:186` 将 `bf16` 传上设备后再 `.to(torch.float16)`，触发 5 MHz 设备端 `3.88 MB/s` 悬崖（`Qwen3-0.6B` 卡顿 >10 分钟）。
   - 改为在 `_to_device` 传输前于 CPU 执行 `t.to(dtype)`，`Qwen3-0.6B` 权重读取+H2D 稳定在 **`10.3 s`**。
2. **`trsp1` 布局保护 + `tie_word_embeddings=True` 影子权重（[zixia_config.py](../python/minisgl/utils/zixia_config.py#L196-L275)、[linear.py](../python/minisgl/layers/linear.py#L13-L45)、[embedding.py](../python/minisgl/layers/embedding.py#L52-L115)）**：
   - `matmul_weight_cvt(w, False, True, False)` 产出逻辑 stride `(1, N)`（`is_contiguous()==False`）并挂载 `ZixiaBackendMeta(trsp1=True)`。`linear_forward` 通过 `weight_preconverted` 标记（以及未传标记时的 `weight_layout_flags` 回退检查）彻底禁止对已转换权重调用 `.contiguous()`。
   - **关键边界**：`Qwen3-0.6B` 启用 `tie_word_embeddings=True`，`ParallelLMHead` 与 `embed_tokens` 共享权重。若原地转换 `embed_tokens.weight`，`F.embedding` 查表会读出打乱的 `[K/16, N, 16]` 乱码。Phase 2 保持 `embed_tokens.weight` 行主序不变，为 `ParallelLMHead` 独立构建 `_trsp1_weight` 影子张量（约 300 MB，仅占 64 GiB 显存 0.5%），使全部 113 个矩阵乘（含 `151936×1024` `lm_head`）全部享受到 `trsp1` 加速（`lm_head` 单步提速 `4.71×`）。
3. **彻底消除 `RMSNormFused` 与 QK-Norm 的 D2D `copy_()`（[norm.py](../python/minisgl/layers/norm.py#L109-L185)、[attention.py](../python/minisgl/layers/attention.py#L47-L60)）**：
   - `hal.cpp:8302` 使连续 D2D `copy_()` 退化为 `0.60 MB/s` CPU BAR2 拷贝。所有模型（`Llama/Qwen2/Qwen3/Qwen3-MoE/Mistral`）均接收 `x, residual = norm.forward(x, residual)` 返回元组，故 Zixia 上直接返回 `(normed_h, h)`，消灭每层 4 次 `copy_()`；`AttentionLayer` 中 `q_norm`/`k_norm` 改为非原地调用，再消灭每层 2 次非连续切片写回。
4. **Pinned PCIe DMA 采样 & 修复上游 `B≥2` 大词表 `argmax` 归约损坏（[sample.py](../python/minisgl/engine/sample.py#L83-L200)）**：
   - **新暴露的严重上游缺陷**：在真实 28 层 `Qwen3-0.6B` `B=4` 并发测试中发现，当前容器所装 `torch_zixia (test_sglang ac6f6ef)`（尚缺 `origin/master` 的 `0ad0b5e` reduce 修复）在 `vocab_size = 151,936` 且 `B >= 2` 时，`torch.argmax(logits, dim=-1)` 仅第 0 行正确，**第 `1..B-1` 行全部返回未初始化垃圾值**（如 `-1273742746, -1189566838, 997439772`），直接导致 `tokenizer.decode` 抛 `OverflowError`。
   - **统一根治方案**：利用实测验证的 `torch.empty(..., pin_memory=True).copy_(logits)`（304 KB 仅耗时 **`7.28 ms`**，较 pageable `.to("cpu")` `1,062 ms` 快 **`146×`**），`Sampler` 复用 Pinned Host Buffer 直接以 **FP16** 读回 `[B, V]` logits（避免设备端 FP32 转换与翻倍流量），在宿主机 i9-14900K CPU 上完成 Greedy `argmax` 与 FP32 top-k/top-p 采样（`B=1..4` 总耗时 `< 10 ms`），彻底消除大词表多行归约 Bug 与采样带宽悬崖。

---

## 3. Stage 2.2 & 2.3 关键设计：多 MP 就绪 5D KV、Hybrid Attention 与无 L2 融合

### 3.1 多 MP 就绪 5D `ZixiaKVCache`（[zixia_pool.py](../python/minisgl/kvcache/zixia_pool.py)）
- 严格对齐 `zxcompute/src/op/page_attention/paged_attention.cu:51-101` 的物理布局约定：
  $$[\text{mp\_dim},\ \text{num\_pages},\ \text{page\_size},\ \text{head\_k\_per\_mp},\ \text{head\_dim}], \quad \text{head\_k\_per\_mp} = \frac{H_{kv}}{\text{mp\_dim}}$$
- **按层独立分配**：不再像 CUDA `MHAKVCache` 把所有层塞进一个 6D 大张量 `(2, L, P, ps, H_kv, D)`，确保 `mp_dim` 始终是每块物理内存的最外维：
  - **单 MP（`mp_dim == 1`）**：`torch.empty((1, P, ps, H_kv, D))`，与 4D 布局物理等价，零开销；
  - **多 MP（`mp_dim >= 2` 且 `use_pnm=True`）**：调用 `torch.ops.zixia.pnm_alloc` 并按 `ZIXIA_PNM_ALIGN_BYTES = 2 MiB` 对齐每 MP 起始步长 `stride(0)`。

### 3.2 Hybrid P/D `ZixiaAttentionBackend`（[attention/zixia.py](../python/minisgl/attention/zixia.py)）
- **Fast Path 1（`max_seqlen_q == 1`，覆盖全部 Decode 与 1-token Prefix-Hit Extend）**：零拷贝调用原生 5D `torch.ops.zixia.flash_attn_varlen_func`，支持 `page_size ∈ {8, 16, 32, 64, 128, 256}`（`auto` 模式下默认启用 DMA-aware `page_size=64`，可通过 `--page-size` 或 `MINISGL_ZIXIA_PAGE_SIZE` 切换）。
- **Fast Path 2A（纯 Prefill，`q_len == k_len`）**：直接对当前批 `(q_rot, k_rot, v)` 调原生 4D `torch.ops.zixia.flash_attn`（实测原生支持 GQA 与 `S=1..352+`，`max_err ≤ 0.0015`），零 5D 读回开销。
- **Fast Path 2B（前缀命中 / Chunked Prefill，`1 < q_len < k_len`）**：通过 `_gather_5d_kv_for_req` 按页重组 5D KV（单 MP `cache[0].index_select`，多 MP `cache.index_select(1, page_ids).permute(1,2,0,3,4)`），再走安全 FP32 下三角掩码矩阵乘（彻底绕开 `zxcompute` `mha_run.cu` PlanCache 悬垂 `mask_ptr` Bug）。

### 3.3 无 L2 Triton 3 融合核与阶段自适应调度（[zixia_fused.py](../python/minisgl/kernel/triton/zixia_fused.py)）
全部内核按 Zixia `warp_size=64`（`num_warps ∈ {2, 4}`）及 `int64` 偏移防溢出设计：
1. **`triton_fused_rope_and_store_kv_5d`**：接收独立 `(q, k, v)` 指针与步长，**无需任何 `.contiguous()` 预拷贝**即可同时服务 Llama（`qkv.split` 视图）与 Qwen3（QK-Norm 后连续 `q/k` + `qkv` 切片 `v`）；直接计算 `page_id = loc // PAGE_SIZE`、`off = loc % PAGE_SIZE`、`mp_id = kh // HEAD_K_PER_MP`、`local_h = kh % HEAD_K_PER_MP` 写入 5D KV 池；通过编译期常量 `WRITE_K_OUT` 控制 Prefill 同步回写 `k_rot`（喂给 4D `flash_attn`）、Decode 跳过 `k_rot` 写回（零冗余片外流量）。
2. **`triton_silu_and_mul`**：2D Grid `(M, cdiv(D, 256))` 单核融合 `SiLU(gate) * up`，零中间张量片外往返。
3. **阶段自适应 `FusedAddRMSNorm`（[norm.py](../python/minisgl/layers/norm.py#L156-L185)）**：遵循实证发现的 **No-L2 Async-DMA vs CC 融合反转律**：
   - 当 `x.numel() <= MINISGL_ZIXIA_ADD_RMSNORM_THRESHOLD`（默认 `65536`，覆盖 Decode 小批）：分发至 `triton_fused_add_rmsnorm`（1 核消去 `h` 读写往返，Decode `M=1` 提速 `3.53×` 墙钟 / `1.32×` 周期）；
   - 当 `x.numel() > threshold`（Prefill 大批）：分发至 `h = x + residual` + 原生 `torch.ops.zixia.rms_norm(h, w, eps)`，保留 **Async DMA + VIP SRAM** 通道，规避大批 Triton CC 直访造成的 `4.72×` 周期退化。

---

## 4. 多 MP（2 MP / 4 MP）前向兼容状态与软硬件边界

| 能力维度 | Phase 2 当前状态 | 切到 2 MP / 4 MP 硬件或 SOC 时的对接条件 |
| :--- | :--- | :--- |
| 运行时拓扑探测 (`get_mp_dim`) | **已合入**（[zixia_config.py](../python/minisgl/utils/zixia_config.py)） | 开箱自动识别 `mp_dim=2/4` |
| 5D Head-Sharded KV 池与 2 MiB 对齐 | **已合入并通过 `mp_dim=2` 步长填充真机单测** | 依赖 `mp_dim >= 2` 比特流 + `pnm_alloc`（当前单 MP 比特流 `drv_api.cpp:4444` 拒绝 `use_pnm=True`） |
| 4D Prefill → 5D Head-Sharded PNM 融合写回 & Gather | **已合入并通过 `mp_dim=2` 真机单测** | 开箱即用，零代码修改 |
| 权重 `trsp1+pnm` 双标志契约（`N % mp_dim == 0`） | **已合入**（`MINISGL_ZIXIA_PNM=auto\|0\|1`） | 需升级至 `torch_zixia origin/master (5f8ceac+)`（含 `near_memory.cpp` / `set_weight_layout`）并以 `ZX_DEVICE_TYPE=SOC`（`-DSIMULATED_PNM=0`）重编 `zxcompute` |
| 底层硬件固有限制（非 Python 层可绕过） | 已在后端严格遵守 | 5D `paged_attention` 仅按 `H_kv` 切分 MP 且仅支持 Decode（无因果掩码）；`0x200000` 寄存器只读，不支持软件指定激活 MP 子集 |

---

## 5. 正交消融开关与一键复现命令

| 环境变量 / CLI 参数 | 默认值（Zixia） | 作用 |
| :--- | :---: | :--- |
| `--attention-backend auto \| zixia \| torch_native` | `auto` → `zixia` | 切换 5D 原生 Attention 与 Phase 1 `torch_native` 基线 |
| `--page-size 8\|16\|32\|64\|128\|256` / `MINISGL_ZIXIA_PAGE_SIZE` | `64` | 控制 DMA-Aware KV 页大小 |
| `MINISGL_ZIXIA_TRSP1=0\|1` | `1` | 开关 `trsp1` 权重预排布（含 tied `lm_head` 影子权重） |
| `MINISGL_ZIXIA_PNM=auto\|0\|1` | `auto`（单 MP 为 `0`） | 控制多 MP PNM 权重/KV 放置 |
| `MINISGL_ZIXIA_TRITON_FUSION=0\|1` | `1` | 开关 3 个无 L2 Triton 融合核 |
| `MINISGL_ZIXIA_ADD_RMSNORM_THRESHOLD=<int>` | `65536` | 阶段自适应 `FusedAddRMSNorm` 的 `M*N` 切换阈值（设为 `0` 强制全原生 DMA，设为大值强制全 Triton） |

回归测试运行命令：
```bash
PYTHONPATH=python pytest -o addopts="" -v tests/zixia/test_zixia_phase2.py tests/zixia/test_zixia_cmodel.py
```

---

## 6. 真实 Zixia FPGA 全量验收数据（2026-12-19–20）

### 6.1 单元测试与微型 E2E 回归（9/9 全部通过）
- [test_zixia_phase2.py](../tests/zixia/test_zixia_phase2.py)：**5/5 PASSED（`38.06 s`）**
  - `test_trsp1_linear_and_tied_lm_head_integrity`（验证 `trsp1`、`embed_tokens` 不受污染、`_trsp1_weight` 与 `linear_forward` 保护）
  - `test_phase_adaptive_rmsnorm_and_triton_silu_mul`（验证阈值上下双路径精度 `< 5e-3` 与 `triton_silu_and_mul`）
  - `test_multi_mp_5d_kv_triton_rope_scatter_and_gather`（验证 `mp_dim=2` + 填充 `stride_mp` 的 5D Head-Sharded Triton 写回与跨页 gather 精度 `< 2e-3`）
  - `test_zixia_attention_backend_pagesizes_and_pinned_sampler`（验证 `ps=16/64/256` 5D Decode 与 **`B=4 × 151,936` Pinned Greedy/Stochastic Sampler**）
  - `test_e2e_phase2_zixia_backend_tied_qwen3_and_llama_golden_parity`（验证 tied-bf16 Qwen3 与 untied Llama 在 Chunked Prefill + RadixCache 下与 CPU FP32 100% 精确一致）
- [test_zixia_cmodel.py](../tests/zixia/test_zixia_cmodel.py)：**4/4 PASSED（`61.19 s`）**（Phase 1 路径零回归）

### 6.2 真实 28 层 `Qwen3-0.6B` 短上下文全模型 5 级 E2E 消融（`B=1, Prompt="The capital of France is", max_tokens=5`）

所有配置加载后均生成 **`[12095, 13, 576, 6722, 315]` → `' Paris. The capital of'`**（**5/5 = 100% 精确对齐 CPU FP32 Golden**）：

| 引擎 / 消融配置 | Attention / `ps` | `trsp1` | Triton 融合 | 加载耗时 (s) | 显存分配 (GiB) | TTFT (s) | Mean TPOT (s) | 稳态 TPOT (s) | `gen5` 总耗时 (s) | 相对 Phase 1 L1 (TPOT / `gen5`) |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 官方 `sglang`（参考） | `torch_native` | ✗ | ✗ | `15.56`* | — | — | — | — | `388.46` | `— / 0.51×` |
| 官方 `modelzoo`（离线静态图上限） | `torch.compile` | ✓ | Inductor | — | — | — | `9.44` | `9.44` | — | `3.92× / —` |
| **L1**（Phase 1 基线） | `torch_native` / 16 | ✗ | ✗ | `11.65` | `1.241` | `47.08` | `37.05` | `36.81–37.08` | `197.01` | `1.00× / 1.00×` |
| **L2**（`+trsp1` + 零 `copy_()` Norm） | `torch_native` / 16 | ✓ | ✗ | `52.48`† | `1.644` | `30.79` | `24.95` | `24.75–24.85` | `132.76` | `1.48× / 1.48×` |
| **L3**（`+5D ZixiaAttention`） | `zixia` / 16 | ✓ | ✗ | `52.47`† | `1.644` | `30.29` | `22.79` | `22.63–22.64` | `124.39` | `1.63× / 1.58×` |
| **L4**（`+机制 1: Triton 3 融合核`） | `zixia` / 16 | ✓ | ✓ | `52.49`† | `1.644` | `18.69` | `9.27` | `8.98–9.28` | `58.79` | **`4.00× / 3.35×`** |
| **L5-ps64**（默认配置） | `zixia` / **64** | ✓ | ✓ | `52.93`† | `2.305` | **`18.59`** | **`9.22`** | **`8.92–9.07`** | **`58.44`** | **`4.02× / 3.37×`**（较 `sglang` **`6.65×`**） |
| **L5-ps256** | `zixia` / 256 | ✓ | ✓ | `52.92`† | `2.326` | `18.65` | `9.35` | `9.09–9.27` | `59.06` | `3.96× / 3.34×` |

> *注：`sglang` 仅权重读取 `15.56 s`，完整服务启动需 `265 s`。† `L2–L5` `load_s` 含 safetensors CPU 侧 `bf16→fp16` 读取与 H2D（`10.3 s`）+ 113 个矩阵在线 `matmul_weight_cvt(trsp1)`（`~30 s`）+ 5D KV 池初始化（`~10 s`），离线预转换后可缩至 `~12 s`。*
> **关键洞见**：在 `B=1, Sk=5→9` 短上下文下，所有 `page_size ∈ {16, 64, 256}` 均只访问 **1 页**，故机制 1（Triton 融合，消除 `13.5 s/tok` 非线性/RoPE/StoreKV 开销）主导了 `L3→L4` 的 **`2.46×`** 跃升，并使动态 Serving 引擎稳态 TPOT（`8.92–9.07 s`）**反超静态离线 `modelzoo`（`9.44 s`）**。

### 6.3 真实 28 层 `Qwen3-0.6B` 并发 Serving、Pinned 随机采样与 98-Token RadixCache 复用
- **4 并发 E2E Serving（`L5_ps64`，4 请求 × 4 tokens = 16 输出 tokens，总耗时 `69.76 s`，均摊 `4.36 s/tok`）**：
  - `"The capital of France is"` → **`" Paris. The capital"`** (`[12095, 13, 576, 6722]`)
  - `"The capital of Germany is"` → **`" Berlin. The capital"`** (`[19846, 13, 576, 6722]`)
  - `"The capital of Japan is"` → **`" Tokyo. The capital"`** (`[26194, 13, 576, 6722]`)
  - `"The capital of Italy is"` → **`" Rome. The capital"`** (`[21718, 13, 576, 6722]`)
- **Pinned 随机采样（`temperature=0.8, top_k=32, top_p=0.9`, 3 tokens）**：单步耗时 `[10.96, 8.96, 8.99] s`，稳态 TPOT **`8.98 s`**，与 Greedy（`8.92–9.07 s`）零差距，彻底消除 `~2.1 s/tok` pageable D2H 惩罚。
- **98-Token 长前缀 RadixCache 复用（`page_size=64`，缓存前 64 tokens）**：
  - 请求 1（Germany，纯 Prefill 4D `flash_attn`）：`[45.21, 9.29, 9.25] s` → **`" Berlin. The"`**
  - 请求 2（Italy，64-token 命中 + 34-token 扩展）：`[66.98, 9.19, 9.24] s` → **`" Rome. The"`**（注：请求 2 扩展步命中安全 FP32 掩码回退路径，后续接入 `torch_zixia origin/master` 的 4D Paged `flash_attn_varlen_forward` 可进一步加速长前缀命中 Prefill）。

### 6.4 真实 28 层 `Qwen3-0.6B` 多页批处理 Decode 消融（`B=4, Sk=256`，完整 `Engine.forward_batch` 含 `lm_head` + Pinned Sampler）

在真实多页上下文（`Sk=256`，每请求 16 页 / 4 页 / 1 页）下，**机制 1（Triton 融合）与机制 2（DMA-Aware `page_size`）的协同净收益充分释放**，且 4 组配置的 4 并发 Greedy 输出 Token **`[127877, 3808, 18088, 220]` 100% 一致**：

| 消融配置 | `page_size`（每请求页数） | Triton 融合 | 28 层 Decode 墙钟 (s) | 相对 L3 墙钟加速 | 均摊每 Token (s/tok) | 28 层 Kernel 数 | 28 层硬件总周期 (`totC`) | 28 层活跃周期 (`busyC`) | 相对 L3 周期加速 | `PF_NN_BUSY` (`nnC/busyC`) | `ASYNC_DMA_BUSY` | TC `rdMB`（全模型有效 BW） |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **L3_ps16** | `16`（16 页） | ✗ | `31.325` | `1.00×` | `7.83` | `1,096` | `122,208,184` | `107,514,119` | `1.00×` | `25,685,433` (`23.9%`) | `14,234,651` | `1,158.19` (`11.30 B/cyc`) |
| **L4_ps16** | `16`（16 页） | ✓ | `23.603` | `1.33×` | `5.90` | **`400`** | `96,966,201` | `87,483,631` | `1.26×` | `24,121,356` (`27.6%`) | `14,136,192` | `1,170.57` (`14.03 B/cyc`) |
| **L5_ps64** | `64`（4 页） | ✓ | **`15.015`** | **`2.09×`** | **`3.75`** | **`400`** | `53,958,235` | `47,916,345` | **`2.26×`** | `18,120,280` (`37.8%`) | `5,318,000` (`-2.68×`) | `1,165.32` (`25.50 B/cyc`) |
| **L5_ps256** | `256`（1 页） | ✓ | **`13.303`** | **`2.35×`** | **`3.33`** | **`400`** | **`44,653,132`** | **`39,356,017`** | **`2.74×`** | **`16,945,966` (`43.1%`)** | **`4,051,595` (`-3.51×`)** | **`1,164.01` (`31.01 B/cyc`)** |

> **硬件计数精确交叉校验（`VIV_CUDA_PROFILER=1`，Cluster 0 口径）**：
> 1. 硬件 Profiler 对每次内核发射输出 8 个 Cluster 槽位（仅 Cluster 0 活跃，`busyC/nnC/dmaC/sram/rdMB` 在未启用 Cluster 1–7 上均为 `0`，而 `GPUTOTALCYCLES` 在 8 槽位重复打印全局时钟）；故真实内核数为 `总行数 / 8`（`8,768/8 = 1,096`、`3,200/8 = 400`），真实 `totC = 累计 GPUTOTALCYCLES / 8`。
> 2. 理论最小全模型读字节 = `28 × 30.64 MiB`（28 层权重+KV）+ `296.75 MiB`（`151,936 × 1024` FP16 `lm_head`）= `1,154.67 MiB`，实测 `L5_ps256` 为 `1,164.01 MiB`（偏差 `< 0.8%`）；且 `L4_ps16 → L5_ps256` 减少的 TC 读流量 **`6.562 MiB`** 折合 **`0.234 MiB/层`**，与单层实测（`0.250 - 0.016 = 0.234 MiB`）精确吻合至小数点后 3 位！
> 3. 对比 Phase 1 L1 在 `B=4, Sk=256` 下单层 `12.75 s × 28 + 4.28 s lm_head ≈ 361 s`（硬件周期 `59.62M × 28 + lm_head ≈ 1,680M cyc`），`L5_ps256`（`13.30 s` / `44.65M cyc`）实现约 **`27×` 墙钟 / `37×` 硬件周期**全模型端到端 Decode 加速。
