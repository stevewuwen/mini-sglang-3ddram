#!/usr/bin/env python3
"""Minimal zero-dependency HTTP/HTTPS (CONNECT) proxy.

Runs without authentication by default. Optionally set PROXY_AUTH="user:pass"
in the environment to enable HTTP Basic Auth.
"""

import argparse
import asyncio
import base64
import hmac
import os
import signal
import sys
from urllib.parse import urlsplit

MAX_HEADER_BYTES = 65536
HEADER_TIMEOUT = 30.0
CONNECT_TIMEOUT = 15.0
RELAY_BUF_SIZE = 65536

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailers",
    "upgrade",
}


def check_auth(headers: dict[str, str], expected_token: str | None) -> bool:
    if expected_token is None:
        return True
    auth_header = headers.get("proxy-authorization", "")
    parts = auth_header.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "basic":
        return False
    return hmac.compare_digest(parts[1].strip(), expected_token)


def parse_connect_target(target: str) -> tuple[str, int]:
    if target.startswith("["):
        end = target.find("]")
        if end == -1:
            raise ValueError("Invalid IPv6 CONNECT target")
        host = target[1:end]
        rest = target[end + 1 :]
        port = int(rest[1:]) if rest.startswith(":") else 443
        return host, port
    if ":" in target:
        host, port_s = target.rsplit(":", 1)
        return host, int(port_s)
    return target, 443


def parse_http_target(target: str, host_header: str) -> tuple[str, int, str]:
    parsed = urlsplit(target)
    if parsed.scheme and parsed.hostname:
        host = parsed.hostname
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        return host, port, path

    if not host_header:
        raise ValueError("Missing Host header")
    host, port = parse_connect_target(host_header if ":" in host_header else f"{host_header}:80")
    path = target if target.startswith("/") else f"/{target}"
    return host, port, path


async def close_writer(writer: asyncio.StreamWriter) -> None:
    try:
        if not writer.is_closing():
            writer.close()
        await writer.wait_closed()
    except Exception:
        pass


async def relay_one_way(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
) -> None:
    try:
        while True:
            data = await reader.read(RELAY_BUF_SIZE)
            if not data:
                break
            writer.write(data)
            await writer.drain()
    except (ConnectionError, OSError, asyncio.CancelledError):
        pass
    finally:
        try:
            if writer.can_write_eof() and not writer.is_closing():
                writer.write_eof()
        except Exception:
            pass


async def relay_bidirectional(
    client_reader: asyncio.StreamReader,
    client_writer: asyncio.StreamWriter,
    upstream_reader: asyncio.StreamReader,
    upstream_writer: asyncio.StreamWriter,
) -> None:
    t1 = asyncio.create_task(relay_one_way(client_reader, upstream_writer))
    t2 = asyncio.create_task(relay_one_way(upstream_reader, client_writer))
    done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
    if pending:
        _, still_pending = await asyncio.wait(pending, timeout=5.0)
        for task in still_pending:
            task.cancel()
        if still_pending:
            await asyncio.gather(*still_pending, return_exceptions=True)
    await asyncio.gather(*done, return_exceptions=True)


async def send_error(
    writer: asyncio.StreamWriter,
    status: str,
    extra_headers: list[str] | None = None,
) -> None:
    lines = [f"HTTP/1.1 {status}"]
    if extra_headers:
        lines.extend(extra_headers)
    lines.extend(["Content-Length: 0", "Connection: close", "", ""])
    try:
        writer.write("\r\n".join(lines).encode("latin-1"))
        await writer.drain()
    except Exception:
        pass


async def forward_http_body(
    client_reader: asyncio.StreamReader,
    upstream_writer: asyncio.StreamWriter,
    headers: dict[str, str],
) -> None:
    transfer_encoding = headers.get("transfer-encoding", "").lower()
    if "chunked" in transfer_encoding:
        while True:
            size_line = await client_reader.readline()
            if not size_line:
                break
            upstream_writer.write(size_line)
            chunk_size = int(size_line.split(b";", 1)[0].strip(), 16)
            if chunk_size == 0:
                while True:
                    trailer = await client_reader.readline()
                    upstream_writer.write(trailer)
                    if trailer in (b"\r\n", b"\n", b""):
                        break
                await upstream_writer.drain()
                break
            remaining = chunk_size + 2  # payload + trailing CRLF
            while remaining > 0:
                data = await client_reader.read(min(RELAY_BUF_SIZE, remaining))
                if not data:
                    return
                upstream_writer.write(data)
                remaining -= len(data)
            await upstream_writer.drain()
        return

    content_length_raw = headers.get("content-length")
    if content_length_raw:
        remaining = int(content_length_raw.strip())
        while remaining > 0:
            data = await client_reader.read(min(RELAY_BUF_SIZE, remaining))
            if not data:
                break
            upstream_writer.write(data)
            await upstream_writer.drain()
            remaining -= len(data)


async def handle_client(
    client_reader: asyncio.StreamReader,
    client_writer: asyncio.StreamWriter,
    expected_token: str | None,
) -> None:
    upstream_writer: asyncio.StreamWriter | None = None
    try:
        try:
            raw_head = await asyncio.wait_for(
                client_reader.readuntil(b"\r\n\r\n"),
                timeout=HEADER_TIMEOUT,
            )
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError, ConnectionError):
            return

        if len(raw_head) > MAX_HEADER_BYTES:
            await send_error(client_writer, "431 Request Header Fields Too Large")
            return

        header_lines = raw_head[:-4].decode("latin-1").split("\r\n")
        if not header_lines or not header_lines[0]:
            await send_error(client_writer, "400 Bad Request")
            return

        req_parts = header_lines[0].split()
        if len(req_parts) != 3:
            await send_error(client_writer, "400 Bad Request")
            return
        method, target, version = req_parts

        raw_headers: list[tuple[str, str]] = []
        headers_lower: dict[str, str] = {}
        for line in header_lines[1:]:
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            k_strip = k.strip()
            v_strip = v.strip()
            raw_headers.append((k_strip, v_strip))
            headers_lower[k_strip.lower()] = v_strip

        if not check_auth(headers_lower, expected_token):
            await send_error(
                client_writer,
                "407 Proxy Authentication Required",
                ['Proxy-Authenticate: Basic realm="fpga-proxy"'],
            )
            return

        if method.upper() == "CONNECT":
            try:
                host, port = parse_connect_target(target)
            except ValueError:
                await send_error(client_writer, "400 Bad Request")
                return

            try:
                upstream_reader, upstream_writer = await asyncio.wait_for(
                    asyncio.open_connection(host, port),
                    timeout=CONNECT_TIMEOUT,
                )
            except Exception:
                await send_error(client_writer, "502 Bad Gateway")
                return

            client_writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            await client_writer.drain()
            await relay_bidirectional(
                client_reader, client_writer, upstream_reader, upstream_writer
            )
            return

        # Plain HTTP request
        try:
            host, port, path = parse_http_target(target, headers_lower.get("host", ""))
        except ValueError:
            await send_error(client_writer, "400 Bad Request")
            return

        try:
            upstream_reader, upstream_writer = await asyncio.wait_for(
                asyncio.open_connection(host, port),
                timeout=CONNECT_TIMEOUT,
            )
        except Exception:
            await send_error(client_writer, "502 Bad Gateway")
            return

        # Strip hop-by-hop headers (including Proxy-Authorization) and close upstream cleanly
        extra_hop = {
            h.strip().lower()
            for h in headers_lower.get("connection", "").split(",")
            if h.strip()
        }
        out_lines = [f"{method} {path} {version}"]
        has_host = False
        for k, v in raw_headers:
            kl = k.lower()
            if kl in HOP_BY_HOP_HEADERS or kl in extra_hop:
                continue
            if kl == "host":
                has_host = True
            out_lines.append(f"{k}: {v}")
        if not has_host:
            host_val = f"[{host}]" if ":" in host else host
            if port != 80:
                host_val = f"{host_val}:{port}"
            out_lines.append(f"Host: {host_val}")
        out_lines.append("Connection: close")
        out_lines.extend(["", ""])

        upstream_writer.write("\r\n".join(out_lines).encode("latin-1"))
        await upstream_writer.drain()

        body_task = asyncio.create_task(
            forward_http_body(client_reader, upstream_writer, headers_lower)
        )
        resp_task = asyncio.create_task(relay_one_way(upstream_reader, client_writer))
        await asyncio.gather(body_task, resp_task, return_exceptions=True)
    finally:
        if upstream_writer is not None:
            await close_writer(upstream_writer)
        await close_writer(client_writer)


async def run_server(host: str, port: int, expected_token: str | None) -> None:
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    server = await asyncio.start_server(
        lambda r, w: handle_client(r, w, expected_token),
        host=host,
        port=port,
        limit=MAX_HEADER_BYTES,
        reuse_address=True,
    )
    auth_mode = "Basic Auth enabled" if expected_token is not None else "NO AUTH"
    print(f"[http_proxy] Listening on {host}:{port} ({auth_mode})", flush=True)

    try:
        await stop_event.wait()
    finally:
        server.close()
        await server.wait_closed()


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal HTTP/HTTPS proxy")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=18080, help="Bind port (default: 18080)")
    args = parser.parse_args()

    raw_auth = os.environ.get("PROXY_AUTH", "")
    if raw_auth:
        if ":" not in raw_auth:
            print("[http_proxy] Error: PROXY_AUTH must be in 'user:pass' format", file=sys.stderr)
            sys.exit(2)
        expected_token: str | None = base64.b64encode(raw_auth.encode("utf-8")).decode("ascii")
    else:
        expected_token = None

    try:
        asyncio.run(run_server(args.host, args.port, expected_token))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
