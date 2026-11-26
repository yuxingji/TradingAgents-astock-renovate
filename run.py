"""Local entrypoint: launches FastAPI server and opens the browser automatically.

Handles common Windows desktop UX pitfalls gracefully:
1. If this assistant is already running on the configured port (e.g. user
   double-clicked the desktop shortcut twice), open the browser directly instead
   of crashing with WinError 10048.
2. If an unrelated process occupies the default port, automatically pick the
   next free port (up to +20) and open it.
"""

from __future__ import annotations

import socket
import sys
import threading
import time
import urllib.request
import webbrowser
import json

import uvicorn

from renovate.config import AppConfig


def _configure_console_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _is_port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _is_our_server_running(host: str, port: int) -> bool:
    url = f"http://{host}:{port}/api/health"
    try:
        with urllib.request.urlopen(url, timeout=1.5) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("status") == "ok" and "default_llm_model" in data
    except Exception:
        return False


def _find_free_port(host: str, start_port: int, max_tries: int = 20) -> int:
    for offset in range(1, max_tries + 1):
        candidate = start_port + offset
        if not _is_port_in_use(host, candidate):
            return candidate
    raise RuntimeError(f"端口 {start_port}..{start_port + max_tries} 均已被占用，请在 .env 中设置 RENOVATE_PORT。")


def _open_browser_later(url: str) -> None:
    time.sleep(1.2)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main() -> None:
    _configure_console_utf8()
    cfg = AppConfig.from_env()
    host = cfg.host
    port = cfg.port

    if _is_port_in_use(host, port):
        if _is_our_server_running(host, port):
            url = f"http://{host}:{port}"
            print("=" * 64)
            print("  大A筹码分析与防情绪交易预警助手 已在运行中！")
            print(f"  正在为您直接打开页面：{url}")
            print("=" * 64)
            webbrowser.open(url)
            time.sleep(2.0)
            return
        old_port = port
        port = _find_free_port(host, old_port)
        print(f"[提示] 默认端口 {old_port} 被其他程序占用，已自动切换至空闲端口 {port}。")

    url = f"http://{host}:{port}"
    print("=" * 64)
    print("  大A筹码分析与防情绪交易预警助手 (TradingAgents-astock Renovate)")
    print(f"  正在启动本地服务：{url}")
    print("  关闭此窗口即可停止服务。")
    print("=" * 64)
    threading.Thread(target=_open_browser_later, args=(url,), daemon=True).start()
    uvicorn.run(
        "renovate.api.app:app",
        host=host,
        port=port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
