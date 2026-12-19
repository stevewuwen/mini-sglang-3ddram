# FPGA 开发环境（Zixia / ZX 550）接入与操作规范（AI Agent 友好版）

---

## 0. 强制安全与环境约束（AI Agent 必读）

> **在执行任何远程或容器内命令前，必须严格遵守以下红线约束：**
> 1. **离线无外网环境**：宿主机与容器均处于离线内网，**禁止**执行 `pip install`、`apt update/install`、`git fetch/pull` 公网仓库、`curl`/`wget` 外部 URL 等依赖公网的操作。
> 2. **FPGA 硬件需提前预约，默认严格只读**：除非用户明确告知已预约硬件并授权运行，否则**严禁**执行任何会编译、烧录、加载/卸载驱动（`insmod`/`rmmod`）、读写寄存器、启动推理服务或调用加速卡的命令/脚本（含 `python run.py`、`sglang.launch_server`、`pytest`、`zx-smi`、`torch.zixia.*` 初始化等）。只读调研期间仅允许使用 `ls`、`cat`、`head`/`tail`/`sed`、`find`、`grep`、`git status/log/diff/rev-parse`、`df`、`free`、`which`、`--version` 等无副作用命令。
> 3. **多用户共享宿主机，严禁碰其他容器**：宿主机运行着多名开发者的容器（如 `gsl-dev`、`han-dev`、`jz-dev`、`wangchen-dev` 等）；通过宿主机接入时，**仅允许访问 `lsw-dev` 容器**。
> 4. **特权容器高风险提示**：`lsw-dev` 以 `Privileged=true` 启动且宿主机已加载 `zxgpu.ko`（`/dev/zxgpu` 权限为 `0777`），任何错误操作均可能直接影响共享 FPGA 硬件。
> 5. **磁盘空间状态与缓存路径规范**（2026-12-19 实测更新）：
>    - `/root/code`（`/dev/nvme0n1p5`）：1.4T 已用 1.3T，**可用 `99 GiB`（93%）**（已较 12/16 的 11 GiB 缓解）；
>    - 容器根 `/` 与 `/root/model`（`/dev/nvme1n1p1`）：1.8T 已用 1.7T，**可用 `6.4–6.6 GiB`（100%）**（已较 12/16 的 `0` 字节缓解，但仍偏紧）；
>    - `/dev/shm`：可用 `80 GiB`，但**挂载为 `noexec`**，**禁止**将 `TRITON_CACHE_DIR` 指向 `/dev/shm`（加载 `.so` 会报 `failed to map segment from shared object`）；临时大日志/二进制 `.vpd`（`VP_OUTPUT`）可放 `/dev/shm`，编译产物与 Triton 缓存应放 `/root/code/` 或保持定期清理。

---

## 1. 三环境识别与连接拓扑

当前开发流程可能运行在 **3 种不同环境** 中，**第一步必须先执行 `whoami` 判定当前所处环境**，再选择对应的接入与命令执行方式。

### 1.1 环境判定速查表

| 当前用户 (`whoami`) | 所处位置 | 宿主机 SSH 方式 | 宿主机认证信息 | 进入 `lsw-dev` 容器方式 |
|---|---|---|---|---|
| **`wenjun`** | 本地/跳板开发机（通过本地端口转发隧道接入） | `ssh -p 7001 ubuser@127.0.0.1` | 用户 `ubuser` / 密码 `ubuser` | SSH 到宿主机后 `sudo docker exec lsw-dev ...` |
| **`lintern007`** | 同内网开发机（可直连宿主机） | `ssh ubuser@192.168.200.106`（默认端口 `22`） | 用户 `ubuser` / 密码 `ubuser`（与 `wenjun` 相同） | SSH 到宿主机后 `sudo docker exec lsw-dev ...` |
| **`root`** | **已位于 FPGA 目标容器 `lsw-dev` 内部** | **无需 SSH** | 无需认证（已是容器 `root`） | **无需 `docker exec`**，直接本地执行命令即可 |

> **说明**：
> - `wenjun` 环境依赖本地 `7001` 端口转发隧道，若连接失败先在本地执行 `ss -tlnp | grep 7001` 确认隧道存活。
> - `lintern007` 环境与 FPGA 宿主机处于同一内网，直接连接 `192.168.200.106:22`，无需端口转发。
> - `root` 环境下建议先执行 `hostname && test -f /.dockerenv && test -d /root/code/zixia && echo OK` 二次核验确实处于 `lsw-dev` 容器内（hostname 为 `lsw_dev`）。

### 1.2 连接拓扑与认证信息

```text
[环境 A] wenjun     ── SSH -p 7001 ubuser@127.0.0.1 (端口转发) ──┐
                                                                 ▼
[环境 B] lintern007 ── SSH ubuser@192.168.200.106   (内网直连) ──┴──┐
                                                                    │
  宿主机: XH410G-106-B0 (192.168.200.106) ◄─────────────────────────┘
    • OS: Ubuntu, Linux 5.15.0-119-generic x86_64
    • 用户: ubuser / 密码: ubuser (属于 sudo 组，不属于 docker 组)
    • 已加载驱动: zxgpu.ko -> /dev/zxgpu (/dev/smi_ctrl 当前未启用)
    │
    └── sudo docker exec lsw-dev ──┐
                                   ▼
  [环境 C] root (已在容器内) ──────┴──► 目标容器: lsw-dev (Ubuntu 22.04.5 LTS)
                                          • 镜像: harbor.local/develop/compiler_dev:v1.5-pytorch2.7.1
                                          • 容器内用户: root，默认工作目录: /root
                                          • 挂载映射:
                                              宿主机 /mnt/NT00197/code -> 容器 /root/code
                                              宿主机 /data/model       -> 容器 /root/model
```

---

## 2. 分环境执行与非交互式连接规范（AI Agent 推荐方案）

### 2.1 `root` 环境：容器内直接执行（免 SSH / 免 `docker exec`）

当 `whoami` 返回 `root` 时，当前终端 / AI Agent **本身就在 `lsw-dev` FPGA 容器内**，切勿再套用 `ssh` 或 `sudo docker exec`：

```bash
# 1. 快速确认确实位于 lsw-dev 容器内
whoami && hostname && ls -d /root/code/zixia /root/model

# 2. 直接执行本地只读命令（严格遵守第 0 节安全约束）
ls -la /root/code
/root/.conda/envs/dev/bin/python --version
```

> **提示**：即使已在容器内，AI Agent 以非交互式子 shell 执行命令时仍可能未加载 `/root/.bashrc`；只读查包请直接调用 `/root/.conda/envs/dev/bin/python`，需运行/编译时按第 4.2 节显式 `source` 环境。

### 2.2 `wenjun` / `lintern007` 环境：非交互式 SSH 背景说明

`wenjun` 与 `lintern007` 接入 FPGA 容器的流程完全一致，**唯一区别仅在于 SSH 目标地址与端口**：
- `wenjun`：`-p 7001 ubuser@127.0.0.1`
- `lintern007`：`ubuser@192.168.200.106`

共性前提与注意事项：
- 两套环境均**未安装 `sshpass` 和 `expect`**，且未配置到宿主机 `ubuser` 的免密 SSH 公钥。
- 本地 OpenSSH 版本均 ≥ 8.4（`wenjun` 为 `8.9p1`，`lintern007` 为 `9.6p1`），原生支持 `SSH_ASKPASS` + `SSH_ASKPASS_REQUIRE=force`，**无需任何第三方依赖**即可实现稳定、无 TTY 阻塞的非交互式密码认证。
- 宿主机 `ubuser`（密码均为 `ubuser`）不在 `docker` 组，所有 `docker` 命令须加 `sudo`；非交互式下使用 `echo ubuser | sudo -S -p '' docker ...`（`-p ''` 可抑制 stderr 输出 `[sudo] password for ubuser:` 污染结果）。

### 2.3 方案一：建立 SSH ControlMaster 复用连接（推荐，高频只读命令速度极快）

适用于 `wenjun` / `lintern007` 需要连续执行多条只读探索命令的场景（只需认证一次，用完务必 `-O exit` 关闭）：

```bash
# 0. 按当前用户自动匹配 SSH 目标参数（root 环境请直接使用 2.1 节，跳过此处）
case "$(whoami)" in
  wenjun)     SSH_TARGET=(-p 7001 ubuser@127.0.0.1) ;;
  lintern007) SSH_TARGET=(ubuser@192.168.200.106) ;;
  *)          echo "当前用户为 $(whoami)：root 请直接本地执行，其他用户请核对目标地址" >&2 ;;
esac
CTRL_SOCK="/tmp/ssh_fpga_mux_$(whoami)"

# 1. 创建一次性 ASKPASS 脚本并建立后台复用连接（空闲 600 秒自动过期）
ASKPASS=$(mktemp)
trap 'rm -f "$ASKPASS"' EXIT
printf '#!/bin/sh\necho ubuser\n' > "$ASKPASS"
chmod 700 "$ASKPASS"

SSH_ASKPASS="$ASKPASS" SSH_ASKPASS_REQUIRE=force DISPLAY=:0 \
  ssh -fN \
  -o StrictHostKeyChecking=accept-new \
  -o PreferredAuthentications=password \
  -o PubkeyAuthentication=no \
  -o ControlMaster=auto \
  -o ControlPath="$CTRL_SOCK" \
  -o ControlPersist=600 \
  "${SSH_TARGET[@]}"

# 2. 复用通道：先确认 lsw-dev 容器状态（若已 Up，无需执行 docker start）
ssh -S "$CTRL_SOCK" "${SSH_TARGET[@]}" \
  "echo ubuser | sudo -S -p '' docker ps -a --filter name=^/lsw-dev\$ --format '{{.Names}}\t{{.Status}}'"

# 3. 复用通道：在 lsw-dev 容器内执行非交互式只读命令
# 注意：`echo ubuser | sudo -S ... docker exec -i` 会把 sudo 的 stdin 管道占满导致远端忽略本地 heredoc；
# 推荐先本地 base64 编码脚本再传入（零文件写入、完全避免多层引号转义与 stdin 冲突）：
B64=$(base64 -w0 <<'EOF'
ls -la /root/code
EOF
)
ssh -S "$CTRL_SOCK" "${SSH_TARGET[@]}" \
  "echo ubuser | sudo -S -p '' docker exec lsw-dev bash -c 'echo $B64 | base64 -d | bash'"

# 4. 任务完成后关闭复用连接
ssh -S "$CTRL_SOCK" -O exit "${SSH_TARGET[@]}"
```

> **AI Agent 跨命令会话提示**：如果工具的每次命令调用都是独立的 Shell 会话（环境变量不会跨次保留），后续复用步骤只需直接写明对应的 socket 与目标即可：
> - `wenjun`：`ssh -S /tmp/ssh_fpga_mux_wenjun -p 7001 ubuser@127.0.0.1 "..."`
> - `lintern007`：`ssh -S /tmp/ssh_fpga_mux_lintern007 ubuser@192.168.200.106 "..."`

### 2.4 方案二：单条非交互式命令执行模板

适用于 `wenjun` / `lintern007` 偶发单次查询：

```bash
case "$(whoami)" in
  wenjun)     SSH_TARGET=(-p 7001 ubuser@127.0.0.1) ;;
  lintern007) SSH_TARGET=(ubuser@192.168.200.106) ;;
esac

ASKPASS=$(mktemp); trap 'rm -f "$ASKPASS"' EXIT
printf '#!/bin/sh\necho ubuser\n' > "$ASKPASS"; chmod 700 "$ASKPASS"

SSH_ASKPASS="$ASKPASS" SSH_ASKPASS_REQUIRE=force DISPLAY=:0 \
  ssh -o StrictHostKeyChecking=accept-new \
      -o PreferredAuthentications=password \
      -o PubkeyAuthentication=no \
      "${SSH_TARGET[@]}" \
  "echo ubuser | sudo -S -p '' docker exec lsw-dev bash -c 'ls -la /root/code'"
```

### 2.5 人类开发者交互式登录参考

```bash
# ── 步骤 1：根据当前所在环境登录宿主机（密码均为: ubuser）──
# [wenjun 环境]
ssh ubuser@127.0.0.1 -p 7001
# [lintern007 环境]
ssh ubuser@192.168.200.106
# [root 环境] 已在 lsw-dev 容器内部，跳过所有登录步骤，直接操作即可

# ── 步骤 2（wenjun / lintern007 登录后）：切 root 并进入 lsw-dev 容器 ──
sudo su                          # 密码: ubuser
docker ps -a --filter name=lsw-dev
# docker start lsw-dev           # 若状态不是 Up 再启动
docker exec -it lsw-dev bash
```

---

## 3. 常见连接与环境踩坑点（Pitfalls）

| 踩坑现象 | 适用环境 | 根因 | 正确处理方式 |
|---|---|---|---|
| 在 `root` 下误执行 `ssh` / `docker exec` 报错 | `root` | 未先执行 `whoami` 识别环境，套用了宿主机远程模板 | 执行前先查 `whoami`；若为 `root` 且 `hostname` 为 `lsw_dev`，已在容器内直接本地执行即可 |
| `the input device is not a TTY` | `wenjun` / `lintern007` | 非交互式 SSH 中沿用了 `docker exec -it` | 去掉 `-t`，改用 **`docker exec lsw-dev bash -c ...`**；多行脚本配合第 2.3 节的 base64 编码方案 |
| `docker: permission denied` | `wenjun` / `lintern007` | `ubuser` 不在 `docker` 用户组 | 必须使用 `echo ubuser \| sudo -S -p '' docker ...` |
| `sudo -S` 下 heredoc 失效或 `$()` / `awk` 引号转义错乱 | `wenjun` / `lintern007` | `echo ubuser \| sudo -S` 占满 stdin 导致 `docker exec -i` 读不到 heredoc，且 `ssh -> sudo -> docker exec -> bash -c` 多层嵌套易转义出错 | 统一使用第 2.3 节的 **本地 `base64 -w0 <<'EOF'` 编码 + 容器内 `base64 -d \| bash`** 彻底规避 stdin 冲突与转义问题 |
| `Connection refused` on `127.0.0.1:7001` | `wenjun` | 本地 SSH 端口转发隧道中断 | 本地运行 `ss -tlnp \| grep 7001` 检查监听状态并通知用户重建隧道 |
| 连接 `192.168.200.106:22` 超时或被拒 | `lintern007` | 内网路由/防火墙异常、沙箱禁网或宿主机离线 | 确认当前命令具有内网访问权限，并用 `nc -zv -w 3 192.168.200.106 22` 排查连通性 |
| 容器内 `python3` 版本不对或找不到 `zxcc` / `torch_zixia` | 全部环境 | 非交互式 `docker exec ... bash -c` 或非交互式子 shell **均不会加载 `/root/.bashrc`**，默认命中系统 `/usr/bin/python3`（3.12.3）而非 Conda `dev`（3.12.7），且未设置 `ZIXIA_PATH`/`LD_LIBRARY_PATH`/`PYTHONPATH` | 只读查包可直接调用 `/root/.conda/envs/dev/bin/python` 或 `/root/.conda/envs/dev/bin/pip`；**仅在预约并授权执行任务时**显式 `source` 环境（见第 4.2 节） |
| `rg: command not found` / `tree: command not found` | 全部环境 | 容器内未安装 `ripgrep`、`tree`、`tmux`、`clang` | 代码搜索改用 **`grep -rn`**（结合 `--include` / `--exclude-dir`），目录浏览改用 **`find <dir> -maxdepth N`** |
| `scp` 上传到 `/mnt/NT00197/code` 报 `Permission denied` 或传到 `~/` 报 `No space left on device` | `wenjun` / `lintern007` | 宿主机 `/mnt/NT00197/code` 权限为 `root:root 0755`（`ubuser` 只读），而宿主机根分区 `/`（含 `/home/ubuser`）剩余 `0` 字节 | 先 `scp` 到宿主机 **`/tmp/`**（`tmpfs`，约 61 GiB 空闲，`ubuser` 可写），再用 `sudo mv` 移入 `/mnt/NT00197/code/`，详见第 6 节 |
| `TRITON_CACHE_DIR=/dev/shm/...` 报 `failed to map segment from shared object` | 全部环境 | `/dev/shm`（80 GiB）以 `noexec` 挂载，Triton 编译出的 `zixia_utils.*.so` 无法 mmap 执行 | 将 `TRITON_CACHE_DIR` 与 `TORCHINDUCTOR_CACHE_DIR` 设为可执行分区路径（如 `/root/.cache/triton` 或 `/root/code/.tmp_triton_cache`） |
| 在 `mini-sglang-3ddram` 运行 `pytest` 报 `unrecognized arguments: --cov=minisgl` | 全部环境 | 离线 Conda `dev` 未安装 `pytest-cov`，与 `pyproject.toml` 默认 `addopts` 冲突 | 运行时显式加 **`pytest -o addopts=""`** |
| `VIV_CUDA_PROFILER=1` 在当前目录留下 `vprofiler_*.vpd` 污染 Git | 全部环境 | 未指定 `VP_OUTPUT` 时 UMD 默认写入当前工作目录 | 运行前导出 **`export VP_OUTPUT=/dev/shm/vprof_run`** |
| 实机大矩阵 `torch.randn(..., device="zixia")` 或设备侧 `bf16->fp16` 卡顿数分钟 | 全部环境 | 5 MHz 单 Cluster FPGA 上随机生成与 `bf16→fp16` 转换极慢（实测 `16 MiB` 转换慢 CPU `1,124×`） | 先在 CPU 生成或完成 dtype 转换再 `.to("zixia:0")`（H2D 达 `165–215 MB/s`）；D2H 务必使用 `pin_memory=True`（否则 Pageable D2H 跌至 `0.29 MB/s`） |

---

## 4. 关键路径与环境初始化配置

### 4.1 核心目录路径索引（容器 `lsw-dev` 内）

| 路径 | 职责与内容 |
|---|---|
| `/root/code` | **代码总工作区**（宿主机 `/mnt/NT00197/code`） |
| `/root/code/zixia` | 基础 SDK 仓（`kmd` / `umd` / `zxcc` / `zixia_commons` / `cmodel` / `zxml` / `zxsmi`） |
| `/root/code/zixia/VCC_SDK_SOC` | 已安装的 SOC SDK 前缀（含 `install_zixia.sh`、`bin/zxcc`、`bin/zx-smi`、`lib/libzixia*.so`、`version`=`1:1.0.0.38`） |
| `/root/code/zxcompute` | 高性能算子库（`zxblas`/`zxblaslt`/`zxdnn`/`zxattn`/`zxcore`/`zxtoolkit`；必读 `README.md` 与 `AGENTS.md`） |
| `/root/code/zxlib` | 独立工具与底层库（`tensorcore/BlockMma`、`zxtctoolkit`、`zxthrust`、`zccl`） |
| `/root/code/torch_zixia` | PyTorch `PrivateUse1` Zixia 后端（`torch.zixia`、`torch.ops.zixia.*`、Allocator、Profiler、Inductor 补丁） |
| `/root/code/pytorch` | PyTorch `dev_2.7.1` 源码仓 |
| `/root/code/sglang` | SGLang 0.5.14 Zixia 适配版（`--device zixia`） |
| `/root/code/transformers` | Transformers 4.52.4 Zixia 定制分支 |
| `/root/code/modelzoo` | 统一推理/评测/Profiler/Autotune/DFX 套件（入口 `run.py`） |
| `/root/code/nccl` | ZCCL 集合通信库构建目录与拓扑文件（`topo/nv32f.xml`） |
| `/root/code/vLLM` | SGLang 兼容辅助空壳包（非独立 Zixia vLLM 引擎） |
| `/root/code/run_model_matrix.sh` & `/root/code/matrix/` | SGLang 批量回归脚本与最新真机日志（只读查看运行参数与实机显存/耗时极有用） |
| `/root/model/modelscope/models` | **离线预置模型库**（Qwen3/3.5/3.8/4、Llama2/3/3.2、DeepSeek-R1、Mixtral-8x7B、Falcon3、Mamba 等） |
| `/root/.conda/envs/dev` | 唯一开发 Conda 环境（Python 3.12.7） |
| `/root/.bashrc` | 交互式登录自动加载的完整环境变量配置 |
| `/root/.lsw_init` | 环境初始化完成标记目录（`zixia.done`、`zxcompute.done`、`torch_zixia.done` 等） |

### 4.2 完整环境变量参考（摘自 `/root/.bashrc` 与 `install_zixia.sh`）

> 以下仅作参考；**只读调研源码时无需加载**，仅在已预约 FPGA 并需运行/编译时使用：

```bash
source /root/.conda/etc/profile.d/conda.sh && conda activate dev
source /root/code/zixia/VCC_SDK_SOC/install_zixia.sh
# 上述脚本自动设置: ZIXIA_PATH / VCC_ROOT / CUDA_PATH / ZIXIA_LIB_PATH / PLATFORM_TYPE=SOC / CUDA_MODULE_LOADING=LAZY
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

---

## 5. 环境硬件规格与可用基础工具清单

### 5.1 系统与硬件概览（2026-12-19 真机实测确认）
- **宿主机**：`XH410G-106-B0`（内网 IP `192.168.200.106`），`Intel(R) Core(TM) i9-14900K`（32 逻辑核），Linux `5.15.0-119-generic` x86_64，121 GiB RAM，32 GiB Swap；宿主机 Python `3.10.12`。
- **容器 OS**：Ubuntu `22.04.5 LTS`（hostname `lsw_dev`）。
- **加速器硬件与驱动（实测）**：
  - PCIe 设备 `0000:06:00.0`：**Synopsys `vendor=0x16c3, device=0xabcd`**，**PCIe Gen5 x16（`32.0 GT/s × 16`）**，BAR2 `64 GiB`、BAR4 `2 GiB`。
  - 已加载 `zxgpu.ko` `7.0.0.114`（`/dev/zxgpu`，`smi_ctrl=0` 无 `/dev/smi_ctrl`，`zx-smi` 报 `ZXML: Driver not loaded`）。
  - 芯片型号 `chipModel=0x1009800`（`chipRevision=0x8005`），当前比特流实际激活 **`1 MP (get_mp_dim()==1) × 1 Cluster (multi_processor_count==1)`**，`warp_size=64`，`L2_cache_size=0`，`max_shared_memory=1,277,952 B`（1.22 MiB），实测 FPGA 主频 **`~5.0 MHz`**。
  - 显存池：UMA `64.000 GiB`（`free=63.928 GiB`）+ 2 个 32 GiB NUMA 池；因 `mpCount==1`，`pnm_alloc(..., use_pnm=True)` 在 UMD 被拒绝。详尽真机微基准与端到端实测数据见 [fpga_empirical_exploration_report.md](fpga_empirical_exploration_report.md)。

### 5.2 容器内 CLI 工具可用性速查（含 Conda `dev` 与 SDK `bin`）

| 工具类别 | 可用工具及路径 | **未安装（切勿直接调用）** |
|---|---|---|
| **Python / 测试** | `python` / `python3` (`3.12.7`, `/root/.conda/envs/dev/bin/python`)、系统 `python3` (`3.12.3`, `/usr/bin/python3`)、`pip`、`pytest` (`7.4.4`) | — |
| **文本与文件搜索** | `grep` (`/usr/bin/grep`)、`find` (`/usr/bin/find`)、`awk`、`sed`、`jq` (`/root/.conda/envs/dev/bin/jq`)、`vim` | **`rg` (ripgrep)**、**`tree`**、**`tmux`** |
| **版本控制与二进制检查** | `git` (`2.43.0`, `/usr/bin/git`)、`ldd`、`readelf`、`nm`、`objdump`、`curl` | — |
| **编译器与构建** | `gcc` / `g++` (`/usr/bin/`)、`cmake`、`ninja`、`make`、`zxcc` (`/root/code/zixia/VCC_SDK_SOC/bin/zxcc`)、`zx-smi` (`/root/code/zixia/VCC_SDK_SOC/bin/zx-smi`，受 `smi_ctrl=0` 限制) | **`clang`**（系统 PATH 下未安装独立 clang） |

### 5.3 Conda `dev` 核心 Python 依赖版本

| 包名 | 版本 / 来源 |
|---|---|
| `torch` | `2.7.1`（开发模式安装自 `/root/code/pytorch`） |
| `torch_zixia` | `1.0.0+gitac6f6efc`（2026-12-16 15:46 已切回 `test_sglang` 分支重编，较 `cf9abff` 少 `flash_attn_varlen_forward` 等；开发模式安装自 `/root/code/torch_zixia`，禁用自动加载需设 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`） |
| `triton` | `3.4.0+git89dbcb02`（含内置 Zixia 后端：`site-packages/triton/backends/zixia/`） |
| `transformers` | `4.52.4+git38d79012`（开发模式安装自 `/root/code/transformers/src`） |
| `torchvision` | `0.20.1a0+866c61a` |
| `torchao` | `0.12.0` |
| `numpy` / `safetensors` / `accelerate` | `1.26.4` / `0.5.2` / `1.10.1` |
| `pytest` / `pytest-xdist` | `7.4.4` / `3.7.0` |
| `vllm` | `0.1.dev4+ga71fa56...empty`（仅为 SGLang 提供的空壳依赖） |

---

## 6. 本地与 FPGA 之间传输备份文件与删除远端备份

> **前提事实（2026-12-17 宿主机实测）**：
> - 宿主机 `/mnt/NT00197/code` 直接绑定挂载为 `lsw-dev` 容器内的 `/root/code`（即使 `lsw-dev` 处于停止状态，宿主机侧也可直接读写，无需启动容器）。
> - `/mnt/NT00197/code` 目录权限为 **`drwxr-xr-x root:root`**，`ubuser` 仅可读、不能直接写入或删除文件，因此**不能直接 `scp` 上传到 `/mnt/NT00197/code/`**，删除时也必须加 `sudo`。
> - 宿主机根分区 `/`（`/dev/nvme0n1p4`，包含 `/home/ubuser`）剩余 **`0` 字节（100%）**，**严禁**将备份包 `scp` 到 `~/`。
> - 宿主机 **`/tmp`** 挂载为 `tmpfs`（约 **61 GiB** 空闲，`drwxrwxrwt`），适合作为上传中转目录；移入 `/mnt/NT00197/code/`（`/dev/nvme0n1p5`，2026-12-17 实测约 99 GiB 可用）后会自动释放 `/tmp` 内存占用。
> - 本仓库 `.gitignore` 已忽略 `*.tar.gz`，备份包保存在本地仓库根目录不会被 Git 跟踪。
> - Gemini / Antigravity Agent 的打包、恢复与清理脚本用法另见 `fpga_proxy/README.md`。

### 6.1 把本地备份传到 FPGA（并恢复到 `lsw-dev` 容器）

> 注意：`scp` 指定端口使用**大写 `-P`**，`ssh` 使用**小写 `-p`**。

#### 人类交互式操作

```bash
# 假设本地备份文件名为 wuwenjun_backup_2026_1217.tar.gz
BACKUP_FILE="wuwenjun_backup_2026_1217.tar.gz"

# ── 步骤 1：先 scp 上传到宿主机 /tmp/（tmpfs 中转，切勿传到 ~/ 或直接传到 /mnt/NT00197/code/）──
# [lintern007 内网直连]
scp "./${BACKUP_FILE}" ubuser@192.168.200.106:/tmp/
# [wenjun 隧道]
# scp -P 7001 "./${BACKUP_FILE}" ubuser@127.0.0.1:/tmp/

# ── 步骤 2：在宿主机用 sudo mv 移入挂载目录（容器内立即映射为 /root/code/${BACKUP_FILE}）──
# [lintern007 内网直连]
ssh -t ubuser@192.168.200.106 "sudo mv -v /tmp/${BACKUP_FILE} /mnt/NT00197/code/ && sha256sum /mnt/NT00197/code/${BACKUP_FILE}"
# [wenjun 隧道]
# ssh -t -p 7001 ubuser@127.0.0.1 "sudo mv -v /tmp/${BACKUP_FILE} /mnt/NT00197/code/ && sha256sum /mnt/NT00197/code/${BACKUP_FILE}"

# ── 步骤 3（推荐）：本地核对 SHA-256 确认传输无损 ──
sha256sum "./${BACKUP_FILE}"
```

上传校验无误后，进入 `lsw-dev` 容器恢复（恢复到 `/root/` 前务必先执行 `df -h /` 确认容器根分区剩余空间充足）：

```bash
# 在 FPGA 宿主机进入 lsw-dev 容器
sudo docker start lsw-dev          # 若容器未运行
sudo docker exec -it lsw-dev bash

# 容器内先检查根分区空间，再恢复备份
df -h / /root/code
tar -xzf /root/code/wuwenjun_backup_2026_1217.tar.gz -C ~
# 或使用仓库自带恢复脚本（支持 --dry-run 预览与路径安全校验）：
# python3 /root/code/mini-sglang-3ddram/fpga_proxy/backup_gemini_agent.py --restore /root/code/wuwenjun_backup_2026_1217.tar.gz
~/.local/bin/agy install           # 按需重新写入 ~/.local/bin 到 PATH
```

#### AI Agent 非交互式模板（复用第 2.3 节 ControlMaster 连接）

```bash
BACKUP_FILE="wuwenjun_backup_2026_1217.tar.gz"
CTRL_SOCK="/tmp/ssh_fpga_mux_$(whoami)"

# 1. 复用 ControlMaster 上传到宿主机 /tmp/
case "$(whoami)" in
  lintern007)
    scp -o ControlPath="$CTRL_SOCK" "./${BACKUP_FILE}" ubuser@192.168.200.106:/tmp/
    SSH_TARGET=(ubuser@192.168.200.106)
    ;;
  wenjun)
    scp -o ControlPath="$CTRL_SOCK" -P 7001 "./${BACKUP_FILE}" ubuser@127.0.0.1:/tmp/
    SSH_TARGET=(-p 7001 ubuser@127.0.0.1)
    ;;
esac

# 2. 移入宿主机挂载目录 /mnt/NT00197/code/（零 stdin 冲突）并校验哈希
ssh -S "$CTRL_SOCK" "${SSH_TARGET[@]}" \
  "echo ubuser | sudo -S -p '' mv -v '/tmp/${BACKUP_FILE}' '/mnt/NT00197/code/${BACKUP_FILE}' && sha256sum '/mnt/NT00197/code/${BACKUP_FILE}'"
sha256sum "./${BACKUP_FILE}"
```

> **踩坑提示**：切勿使用 `ssh ... "echo ubuser | sudo -S tee /mnt/NT00197/code/..." < local.tar.gz`，因为远端 `echo ubuser |` 会抢占 `sudo`/`tee` 的标准输入，导致本地文件流被丢弃。统一走 `/tmp/` 中转 + `sudo mv` 最稳妥。

### 6.2 怎么删掉远程的备份

删除前请先确认本地已保存并校验完好备份（或容器内已完成恢复），且**务必精确写出单个文件名，严禁使用宽泛通配符或 `rm -rf`**。

#### 方式 1：本地通过 SSH 在宿主机侧直接删除（推荐，无需启动容器）

```bash
BACKUP_FILE="wuwenjun_backup_2026_1217.tar.gz"

# ── 人类交互式 ──
# [lintern007 内网直连]
ssh -t ubuser@192.168.200.106 "sudo rm -v /mnt/NT00197/code/${BACKUP_FILE}"
# [wenjun 隧道]
# ssh -t -p 7001 ubuser@127.0.0.1 "sudo rm -v /mnt/NT00197/code/${BACKUP_FILE}"

# ── AI Agent 非交互式（复用 ControlMaster）──
ssh -S "$CTRL_SOCK" "${SSH_TARGET[@]}" \
  "echo ubuser | sudo -S -p '' rm -v '/mnt/NT00197/code/${BACKUP_FILE}' && test ! -e '/mnt/NT00197/code/${BACKUP_FILE}' && echo DELETED_OK"
```

#### 方式 2：已在 `lsw-dev` 容器内（`root` 环境）直接删除

```bash
rm -v /root/code/wuwenjun_backup_2026_1217.tar.gz
```

> **顺手清理提示**：如果此前上传过程在宿主机 `/tmp/` 中断残留了半截文件，可同步执行 `rm -f /tmp/<备份文件名>.tar.gz` 释放宿主机 `tmpfs` 内存。
