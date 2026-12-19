# FPGA 容器临时外网代理 (`fpga_proxy`)

通过**本机轻量 HTTP/HTTPS 代理 + SSH 反向隧道 + FPGA 内存态转发**，让无外网环境的 FPGA Docker 容器（bridge 模式，如 `lsw-dev`）临时借用本机网络访问外网（如 `www.deepseek.com`）。

## 特点

- **不依赖 `tailscaled` 或第三方代理软件**：`http_proxy.py` 仅使用 Python 3 标准库（`asyncio`），同时支持普通 HTTP 与 HTTPS (`CONNECT`)。
- **零侵入 / 不改 FPGA 配置**：不修改 FPGA 的 `/etc/ssh/sshd_config`，不在 FPGA 或容器磁盘写入任何文件。
- **容器内非持久化**：仅在当前交互式终端手动 `export`，退出终端自动失效，防止他人长期蹭用代理。
- **自动清理**：本机按 `Ctrl+C` 关闭脚本时，本机代理、SSH 反向隧道与 FPGA 的 `172.17.0.1:18080` 转发进程会同时退出并释放端口。

## 数据链路

```text
lsw-dev 容器 (172.17.0.5)
  └─ http_proxy/https_proxy -> 172.17.0.1:18080 (FPGA docker0)
       └─ FPGA 内存态 python3 转发 -> 127.0.0.1:18080 (FPGA)
            └─ ssh -R 反向隧道 -> 127.0.0.1:18080 (本机)
                 └─ http_proxy.py -> 本机直接解析 DNS 并访问外网
```

## 快速使用

### 1. 在本机启动代理与隧道

在仓库根目录执行（保持该终端打开；也可放在 `tmux` 里）：

```bash
./fpga_proxy/start_fpga_proxy.sh
```

按提示输入 FPGA 的 SSH 密码后，看到如下输出即表示就绪：

```text
[fpga_bridge] Forwarding 172.17.0.1:18080 -> 127.0.0.1:18080 (Ctrl+C to stop)
```

> 如希望只允许 `lsw-dev` 容器 IP 访问 FPGA 转发端口，可在启动时通过 `ALLOWED_CLIENT_IP` 限制来源 IP（默认 `lsw-dev` IP 可在 FPGA 上用 `sudo docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' lsw-dev` 查看）：
> ```bash
> ALLOWED_CLIENT_IP=172.17.0.5 ./fpga_proxy/start_fpga_proxy.sh
> ```

### 2. 登录 FPGA 并进入容器

另开一个终端登录 FPGA 并进入 `lsw-dev` 容器：

```bash
ssh ubuser@192.168.200.106
sudo su
docker start lsw-dev
docker exec -it lsw-dev bash
```

### 3. 在容器当前终端临时开启代理（不持久化）

在 `lsw-dev` 容器内执行：

```bash
export http_proxy="http://172.17.0.1:18080"
export https_proxy="http://172.17.0.1:18080"
export HTTP_PROXY="$http_proxy"
export HTTPS_PROXY="$https_proxy"
export no_proxy="localhost,127.0.0.1,::1,172.17.0.0/16,192.168.0.0/16,10.0.0.0/8"
export NO_PROXY="$no_proxy"
```

### 4. 验证连通性

```bash
curl www.deepseek.com
curl -I https://www.deepseek.com
```

### 5. 使用完毕后关闭

- 在本机运行 `start_fpga_proxy.sh` 的终端按 **`Ctrl+C`**，本机代理与 FPGA 端口转发会同时停止。
- 如果 `lsw-dev` 容器终端还要继续使用，可手动取消当前 shell 的代理变量：
  ```bash
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY
  ```

## 可选环境变量配置

启动 `start_fpga_proxy.sh` 时可通过环境变量覆盖默认值：

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `FPGA_HOST` | `192.168.200.106` | FPGA 宿主机 IP |
| `FPGA_USER` | `ubuser` | FPGA SSH 用户名 |
| `PROXY_PORT` | `18080` | 本地代理与转发端口 |
| `FPGA_BIND_IP` | `172.17.0.1` | FPGA `docker0` 网关地址 |
| `ALLOWED_CLIENT_IP` | 空（不限容器 IP） | 仅允许指定来源 IP（如 `172.17.0.5`）连接 FPGA 转发端口 |

示例（自定义端口并限制来源 IP）：

```bash
PROXY_PORT=18081 ALLOWED_CLIENT_IP=172.17.0.5 ./fpga_proxy/start_fpga_proxy.sh
```

## 常见问题

- **启动报端口被占用**：说明本机或 FPGA 的 `18080` 端口已被占用，可换一个端口启动，如 `PROXY_PORT=18081 ./fpga_proxy/start_fpga_proxy.sh`。
- **容器内访问本地服务（如 `127.0.0.1` 上的 `sglang`）异常**：请确认已按第 3 步同时设置 `no_proxy` / `NO_PROXY`。
- **访问部分网站失败**：容器的出网能力与本机一致，本机直连可达的站点（如 `www.deepseek.com`、`github.com`）在容器内同样可达；本机网络本身被拦截的站点无法通过此代理绕过。

---

## 容器内 Gemini / Antigravity Agent 迁移与清理工具

本目录同时提供用于在 FPGA 容器间打包迁移或彻底清理 Gemini / Antigravity Agent 的辅助脚本：

### 1. 打包与恢复脚本：`backup_gemini_agent.py`

打包 `$HOME` 下所有 Gemini / Antigravity 相关文件（包含 `~/.gemini/`、`~/.local/bin/{agy,gemini,antigravity}`、`~/.cache/{antigravity,gemini}` 及 XDG 配置/数据/状态目录），并支持在新容器中一键恢复。

常用命令（在仓库根目录执行，也可直接使用脚本的绝对路径）：

```bash
# 预览将打包的文件和大小（默认归档输出到 fpga_proxy/gemini_agent_backup_<时间戳>.tar.gz，可用 -o 指定路径）
python3 fpga_proxy/backup_gemini_agent.py --dry-run

# 执行完整打包
python3 fpga_proxy/backup_gemini_agent.py

# 若只需快速打包不压缩（agy 二进制约 339MB，不压缩速度最快）
python3 fpga_proxy/backup_gemini_agent.py --compression none

# 跳过二进制或缓存，仅打包配置与会话数据
python3 fpga_proxy/backup_gemini_agent.py --exclude-binary --exclude-cache

# 在新容器中恢复
python3 fpga_proxy/backup_gemini_agent.py --restore fpga_proxy/gemini_agent_backup_xxxx.tar.gz
~/.local/bin/agy install   # 按需重新写入 shell PATH
```

### 2. 全部删除脚本：`clean_gemini_agent.py`

彻底清理上述 `$HOME` 下所有 Gemini / Antigravity 文件、`/tmp` 下的相关临时文件，以及 `~/.bashrc` / `~/.bash_profile` / `~/.profile` / `~/.zshrc` 中由 Antigravity/agy 写入的配置行（不影响其它用户配置，也不跟随软链误删外部目录）。

常用命令：

```bash
# 先预览将被删除的文件、释放空间及 shell rc 改动（强烈建议先执行）
python3 fpga_proxy/clean_gemini_agent.py --dry-run

# 交互确认后删除（需手动输入 yes）
python3 fpga_proxy/clean_gemini_agent.py

# 退出 agy 后在普通终端中无交互彻底删除（同时停止后台非祖先进程）
python3 fpga_proxy/clean_gemini_agent.py --kill-processes --yes
```

> **提示**：执行删除前请先退出当前 `agy` 会话并在普通终端运行，避免运行中的守护进程在 `~/.gemini` 下重新生成文件。

### 3. 本地与 FPGA 宿主机/容器间传输备份及删除远端备份

`lsw-dev` 容器的 `/root/code` 与 FPGA 宿主机 `/mnt/NT00197/code` 绑定挂载（即使容器处于停止状态，宿主机侧也可直接访问）。实操时注意宿主机两条权限/磁盘限制：
- `/mnt/NT00197/code` 归属 `root:root`（`0755`），`ubuser` 可读但**不能直接 `scp` 写入或直接 `rm`**，写/删均需 `sudo`。
- 宿主机根分区 `/`（含 `/home/ubuser`）剩余 `0` 字节，**切勿** `scp` 到 `~/`；应先通过宿主机 `/tmp`（`tmpfs`，约 61 GiB 空闲，`ubuser` 可写）中转。

#### 把本地备份传到 FPGA 并恢复

```bash
BACKUP_FILE="wuwenjun_backup_2026_1217.tar.gz"

# 1. 先 scp 到宿主机 /tmp/ 中转（wenjun 隧道环境改用: scp -P 7001 "./${BACKUP_FILE}" ubuser@127.0.0.1:/tmp/）
scp "./${BACKUP_FILE}" ubuser@192.168.200.106:/tmp/

# 2. 移入宿主机挂载目录 /mnt/NT00197/code/（容器内即 /root/code/）并校验 SHA-256
# （wenjun 隧道环境改用: ssh -t -p 7001 ubuser@127.0.0.1 ...）
ssh -t ubuser@192.168.200.106 "sudo mv -v /tmp/${BACKUP_FILE} /mnt/NT00197/code/ && sha256sum /mnt/NT00197/code/${BACKUP_FILE}"
sha256sum "./${BACKUP_FILE}"
```

随后登录 FPGA 进入 `lsw-dev` 容器，先确认容器 `/` 空间足够再恢复：

```bash
df -h / /root/code
python3 /root/code/mini-sglang-3ddram/fpga_proxy/backup_gemini_agent.py --restore "/root/code/${BACKUP_FILE}"
# 或直接解压: tar -xzf "/root/code/${BACKUP_FILE}" -C ~
~/.local/bin/agy install
```

#### 从 FPGA 下载备份到本地

```bash
# ubuser 对 /mnt/NT00197/code/ 下的 644 文件可直接 scp 拉取；仓库 .gitignore 已忽略 *.tar.gz，不会纳入 Git
# （wenjun 隧道环境改用: scp -P 7001 ubuser@127.0.0.1:/mnt/NT00197/code/<备份文件>.tar.gz ./）
scp ubuser@192.168.200.106:/mnt/NT00197/code/<备份文件>.tar.gz ./
```

#### 删除远端备份文件

确认本地已保留完好备份（或已在容器内恢复完成）后，精确指定单个文件名删除（勿用通配符或 `rm -rf`）：

```bash
BACKUP_FILE="wuwenjun_backup_2026_1217.tar.gz"

# 方式 A：本地通过 SSH 在宿主机侧删除（无需启动容器；wenjun 隧道环境加 -p 7001 并改主机为 127.0.0.1）
ssh -t ubuser@192.168.200.106 "sudo rm -v /mnt/NT00197/code/${BACKUP_FILE}"

# 方式 B：已在 lsw-dev 容器内以 root 直接删除
rm -v "/root/code/${BACKUP_FILE}"
```

> 若上传中断导致宿主机 `/tmp/` 残留未移动的临时文件，记得顺手执行 `rm -f /tmp/<备份文件>.tar.gz` 释放内存。更完整的 AI Agent 非交互式（ControlMaster）模板见 `docs/how_to_connect_to_fpga.md` 第 6 节。
