"""Local entrypoint: launches FastAPI server and opens the browser automatically."""

from __future__ import annotations

import threading
import time
import webbrowser

import uvicorn

from renovate.config import AppConfig


def _open_browser_later(url: str) -> None:
    time.sleep(1.2)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main() -> None:
    cfg = AppConfig.from_env()
    url = f"http://{cfg.host}:{cfg.port}"
    print("=" * 64)
    print("  大A筹码分析与防情绪交易预警助手 (TradingAgents-astock Renovate)")
    print(f"  正在启动本地服务：{url}")
    print("  关闭此窗口即可停止服务。")
    print("=" * 64)
    threading.Thread(target=_open_browser_later, args=(url,), daemon=True).start()
    uvicorn.run(
        "renovate.api.app:app",
        host=cfg.host,
        port=cfg.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
