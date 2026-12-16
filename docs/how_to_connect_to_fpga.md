# FPGA 开发环境（Zixia / ZX 550）接入与操作规范（AI Agent 友好版）

---

## 0. 强制安全与环境约束（AI Agent 必读）

> **在执行任何远程命令前，必须严格遵守以下红线约束：**
> 1. **离线无外网环境**：宿主机与容器均处于离线内网，**禁止**执行 `pip install`、`apt update/install`、`git fetch/pull` 公网仓库、`curl`/`wget` 外部 URL 等依赖公网的操作。
> 2. **FPGA 硬件需提前预约，默认严格只读**：除非用户明确告知已预约硬件并授权运行，否则**严禁**执行任何会编译、烧录、加载/卸载驱动（`insmod`/`rmmod`）、读写寄存器、启动推理服务或调用加速卡的命令/脚本（含 `python run.py`、`sglang.launch_server`、`pytest`、`zx-smi`、`torch.zixia.*` 初始化等）。只读调研期间仅允许使用 `ls`、`cat`、`head`/`tail`/`sed`、`find`、`grep`、`git status/log/diff/rev-parse`、`df`、`free`、`which`、`--version` 等无副作用命令。
> 3. **多用户共享宿主机，严禁碰其他容器**：宿主机运行着多名开发者的容器（如 `gsl-dev`、`han-dev`、`jz-dev`、`wangchen-dev` 等），**仅允许访问 `lsw-dev` 容器**。
> 4. **特权容器高风险提示**：`lsw-dev` 以 `Privileged=true` 启动且宿主机已加载 `zxgpu.ko`（`/dev/zxgpu` 权限为 `0777`），任何错误操作均可能直接影响共享 FPGA 硬件。
> 5. **磁盘空间已彻底写满告警**（2026-12-16 实测现状）：
>    - `/root/code`（`/dev/nvme0n1p5`）：1.4T 已用 1.3T，**仅余 ~11 GiB（100%）**；
>    - 容器根 `/` 与 `/root/model`（`/dev/nvme1n1p1`）：1.8T 已用 1.7T，**已恶化至 `0` 字节可用（100%）**（`/root/model/modelscope/models/` 内残留 `Qwen3.5-2B/4B/9B.tar.gz` 约 26.3 GB）。
>    - **禁止**在容器内随意生成临时大文件、缓存或全量编译产物，上机前须先协调清理 `/dev/nvme1n1p1`。

---

## 1. 连接拓扑与认证信息

当前本地机器已通过端口转发将远程 FPGA 宿主机 SSH 端口映射至本机 `127.0.0.1:7001`（若连接失败，先在本地执行 `ss -tlnp | grep 7001` 确认隧道存活）：

```text
本地终端 / AI Agent
  └── SSH (127.0.0.1:7001, 密码认证)
        └── 宿主机: XH410G-106-B0 (Ubuntu, Linux 5.15.0-119-generic x86_64)
              • 用户: ubuser / 密码: ubuser (属于 sudo 组，不属于 docker 组)
              • 已加载驱动: zxgpu.ko -> /dev/zxgpu (/dev/smi_ctrl 当前未启用)
              └── sudo docker exec lsw-dev (目标开发容器)
                    • 镜像: harbor.local/develop/compiler_dev:v1.5-pytorch2.7.1
                    • 容器内用户: root，默认工作目录: /root，Ubuntu 22.04.5 LTS
                    • 挂载映射:
                        宿主机 /mnt/NT00197/code -> 容器 /root/code
                        宿主机 /data/model       -> 容器 /root/model
```

---

## 2. 非交互式 SSH 连接规范（AI Agent 推荐方案）

### 2.1 背景说明
- 本地环境**未安装 `sshpass` 和 `expect`**，且未配置到 `ubuser@127.0.0.1:7001` 的免密 SSH 公钥。
- 本地 OpenSSH 版本为 **8.9p1**，原生支持 `SSH_ASKPASS` + `SSH_ASKPASS_REQUIRE=force`，**无需任何第三方依赖**即可实现稳定、无 TTY 阻塞的非交互式认证。
- `ubuser` 不在 `docker` 组，所有 `docker` 命令须加 `sudo`；非交互式下使用 `echo ubuser | sudo -S -p '' docker ...`（`-p ''` 可抑制 stderr 输出 `[sudo] password for ubuser:` 污染结果）。

### 2.2 方案一：建立 SSH ControlMaster 复用连接（推荐，高频只读命令速度极快）

适用于需要连续执行多条只读探索命令的场景（只需认证一次，用完务必 `-O exit` 关闭）：

```bash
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
  -o ControlPath=/tmp/ssh_fpga_mux \
  -o ControlPersist=600 \
  -p 7001 ubuser@127.0.0.1

# 2. 复用通道：先确认 lsw-dev 容器状态（若已 Up，无需执行 docker start）
ssh -S /tmp/ssh_fpga_mux -p 7001 ubuser@127.0.0.1 \
  "echo ubuser | sudo -S -p '' docker ps -a --filter name=^/lsw-dev\$ --format '{{.Names}}\t{{.Status}}'"

# 3. 复用通道：在 lsw-dev 容器内执行非交互式只读命令
# 注意：`echo ubuser | sudo -S ... docker exec -i` 会把 sudo 的 stdin 管道占满导致远端忽略本地 heredoc；
# 推荐先本地 base64 编码脚本再传入（零文件写入、完全避免多层引号转义与 stdin 冲突）：
B64=$(base64 -w0 <<'EOF'
ls -la /root/code
EOF
)
ssh -S /tmp/ssh_fpga_mux -p 7001 ubuser@127.0.0.1 \
  "echo ubuser | sudo -S -p '' docker exec lsw-dev bash -c 'echo $B64 | base64 -d | bash'"

# 4. 任务完成后关闭复用连接
ssh -S /tmp/ssh_fpga_mux -O exit -p 7001 ubuser@127.0.0.1
```

### 2.3 方案二：单条非交互式命令执行模板

适用于偶发单次查询：

```bash
ASKPASS=$(mktemp); trap 'rm -f "$ASKPASS"' EXIT
printf '#!/bin/sh\necho ubuser\n' > "$ASKPASS"; chmod 700 "$ASKPASS"

SSH_ASKPASS="$ASKPASS" SSH_ASKPASS_REQUIRE=force DISPLAY=:0 \
  ssh -o StrictHostKeyChecking=accept-new \
      -o PreferredAuthentications=password \
      -o PubkeyAuthentication=no \
      -p 7001 ubuser@127.0.0.1 \
  "echo ubuser | sudo -S -p '' docker exec lsw-dev bash -c 'ls -la /root/code'"
```

### 2.4 人类开发者交互式登录参考（保留原始流程）

```bash
# 1. 登录宿主机（密码: ubuser）
ssh ubuser@127.0.0.1 -p 7001

# 2. 切 root 并确认容器状态（仅在 Exited 时才执行 docker start）
sudo su                          # 密码: ubuser
docker ps -a --filter name=lsw-dev
# docker start lsw-dev           # 若状态不是 Up 再启动
docker exec -it lsw-dev bash
```

---

## 3. 常见连接与环境踩坑点（Pitfalls）

| 踩坑现象 | 根因 | 正确处理方式 |
|---|---|---|
| `the input device is not a TTY` | 非交互式 SSH 中沿用了 `docker exec -it` | 非交互式执行改用 **`docker exec lsw-dev bash -c ...`** 或配合 heredoc 使用 **`docker exec -i lsw-dev bash -s`**（去掉 `-t`） |
| `docker: permission denied` | `ubuser` 不在 `docker` 用户组 | 必须使用 `echo ubuser \| sudo -S -p '' docker ...` |
| 容器内 `python3` 版本不对或找不到 `zxcc` / `torch_zixia` | 非交互式 `docker exec ... bash -c` **不会加载 `/root/.bashrc`**，默认命中系统 `/usr/bin/python3`（3.12.3）而非 Conda `dev`（3.12.7），且未设置 `ZIXIA_PATH`/`LD_LIBRARY_PATH`/`PYTHONPATH` | 只读查包可直接调用 `/root/.conda/envs/dev/bin/python` 或 `/root/.conda/envs/dev/bin/pip`；**仅在预约并授权执行任务时**显式 `source` 环境（见第 4 节） |
| `rg: command not found` / `tree: command not found` | 容器内未安装 `ripgrep`、`tree`、`tmux`、`clang` | 代码搜索改用 **`grep -rn`**（结合 `--include` / `--exclude-dir`），目录浏览改用 **`find <dir> -maxdepth N`** |
| 多层引号转义错乱（`awk` / `$()` 报错） | `local -> ssh -> sudo -> docker exec -> bash -c` 嵌套过多 | 优先使用 `docker exec -i lsw-dev bash -s <<'EOF' ... EOF` 单引号 heredoc 彻底规避转义问题 |
| `Connection refused` on `127.0.0.1:7001` | 本地 SSH 端口转发隧道中断 | 本地运行 `ss -tlnp \| grep 7001` 检查监听状态并通知用户重建隧道 |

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

### 5.1 系统与硬件概览（实测只读信息）
- **宿主机**：`XH410G-106-B0`，Linux `5.15.0-119-generic` x86_64，32 vCPU，121 GiB RAM，32 GiB Swap；宿主机 Python `3.10.12`。
- **容器 OS**：Ubuntu `22.04.5 LTS`（hostname `lsw_dev`）。
- **加速器设备节点**：宿主机存在 `/dev/zxgpu`（`zxgpu.ko` 已加载），**不存在 `/dev/smi_ctrl`**（因 `smi_ctrl=0`）。历史真机日志显示设备可用显存约 **63.71 GiB**。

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
