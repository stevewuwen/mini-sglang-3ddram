#!/usr/bin/env bash
set -euo pipefail

# Start local HTTP/HTTPS proxy + SSH reverse tunnel to FPGA +
# in-memory docker0 forwarder (172.17.0.1:<port> -> 127.0.0.1:<port>).
#
# Zero files are created or modified on the FPGA host or inside the container.
# Stopping this script (Ctrl+C) tears down the local proxy, the SSH tunnel,
# and the FPGA forwarder simultaneously.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

FPGA_HOST="${FPGA_HOST:-192.168.200.106}"
FPGA_USER="${FPGA_USER:-ubuser}"
PROXY_PORT="${PROXY_PORT:-18080}"
FPGA_BIND_IP="${FPGA_BIND_IP:-172.17.0.1}"
ALLOWED_CLIENT_IP="${ALLOWED_CLIENT_IP:-}"

PROXY_PID=""
cleanup() {
    trap - EXIT INT TERM
    if [[ -n "${PROXY_PID}" ]] && kill -0 "${PROXY_PID}" 2>/dev/null; then
        kill "${PROXY_PID}" 2>/dev/null || true
        wait "${PROXY_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

python3 -u "${SCRIPT_DIR}/http_proxy.py" --host 127.0.0.1 --port "${PROXY_PORT}" &
PROXY_PID=$!

# Wait until the local proxy is listening.
READY=0
for _ in $(seq 1 30); do
    if ! kill -0 "${PROXY_PID}" 2>/dev/null; then
        echo "[start_fpga_proxy] Local proxy exited unexpectedly (port ${PROXY_PORT} may be in use)." >&2
        exit 1
    fi
    if python3 -c "import socket, sys; s = socket.create_connection(('127.0.0.1', int(sys.argv[1])), 0.2); s.close()" "${PROXY_PORT}" 2>/dev/null; then
        READY=1
        break
    fi
    sleep 0.1
done

if [[ "${READY}" -ne 1 ]]; then
    echo "[start_fpga_proxy] Timed out waiting for local proxy on 127.0.0.1:${PROXY_PORT}." >&2
    exit 1
fi

PROXY_URL="http://${FPGA_BIND_IP}:${PROXY_PORT}"

cat <<EOF

========================================================================
Local proxy ready on 127.0.0.1:${PROXY_PORT}
Connecting to ${FPGA_USER}@${FPGA_HOST} ...

After login succeeds, run the following inside lsw-dev container
(temporary for the current bash session only, not persisted):

  export http_proxy="${PROXY_URL}"
  export https_proxy="${PROXY_URL}"
  export HTTP_PROXY="\$http_proxy"
  export HTTPS_PROXY="\$https_proxy"
  export no_proxy="localhost,127.0.0.1,::1,172.17.0.0/16,192.168.0.0/16,10.0.0.0/8"
  export NO_PROXY="\$no_proxy"

Test inside lsw-dev:
  curl www.deepseek.com
  curl -I https://www.deepseek.com

Press Ctrl+C here when done to close the proxy and FPGA forwarder.
========================================================================

EOF

# In-memory TCP forwarder executed on FPGA over SSH (no files written on FPGA).
# Exits immediately when SSH closes (stdin EOF) or on SIGINT/SIGTERM/SIGHUP.
REMOTE_BRIDGE_PY='
import asyncio, signal, sys, threading

bind_ip, port, allowed = sys.argv[2], int(sys.argv[3]), sys.argv[4]

async def pipe(r, w):
    try:
        while True:
            d = await r.read(65536)
            if not d:
                break
            w.write(d)
            await w.drain()
    except Exception:
        pass
    finally:
        try:
            if w.can_write_eof() and not w.is_closing():
                w.write_eof()
        except Exception:
            pass

async def handle(cr, cw):
    peer = cw.get_extra_info("peername")
    if allowed and (not peer or peer[0] != allowed):
        cw.close()
        return
    uw = None
    try:
        ur, uw = await asyncio.open_connection("127.0.0.1", port)
        t1 = asyncio.create_task(pipe(cr, uw))
        t2 = asyncio.create_task(pipe(ur, cw))
        done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
        if pending:
            _, sp = await asyncio.wait(pending, timeout=5.0)
            for t in sp:
                t.cancel()
            if sp:
                await asyncio.gather(*sp, return_exceptions=True)
        await asyncio.gather(*done, return_exceptions=True)
    except Exception:
        pass
    finally:
        for w in (uw, cw):
            if w is not None:
                try:
                    if not w.is_closing():
                        w.close()
                    await w.wait_closed()
                except Exception:
                    pass

async def main():
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        try:
            loop.add_signal_handler(s, stop.set)
        except NotImplementedError:
            pass

    def watch_stdin():
        try:
            while sys.stdin.buffer.read(1):
                pass
        except Exception:
            pass
        loop.call_soon_threadsafe(stop.set)

    threading.Thread(target=watch_stdin, daemon=True).start()
    srv = await asyncio.start_server(handle, host=bind_ip, port=port, reuse_address=True)
    allow_msg = f", allowed_src={allowed}" if allowed else ""
    print(f"[fpga_bridge] Forwarding {bind_ip}:{port} -> 127.0.0.1:{port}{allow_msg} (Ctrl+C to stop)", flush=True)
    try:
        await stop.wait()
    finally:
        srv.close()
        await srv.wait_closed()

asyncio.run(main())
'

REMOTE_BRIDGE_B64="$(printf '%s' "${REMOTE_BRIDGE_PY}" | base64 | tr -d '\n')"

ssh \
    -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=3 \
    -R "127.0.0.1:${PROXY_PORT}:127.0.0.1:${PROXY_PORT}" \
    "${FPGA_USER}@${FPGA_HOST}" \
    "python3 -u -c 'import base64, sys; exec(base64.b64decode(sys.argv[1]).decode(), {\"__name__\": \"__main__\"})' '${REMOTE_BRIDGE_B64}' '${FPGA_BIND_IP}' '${PROXY_PORT}' '${ALLOWED_CLIENT_IP}'"
