"""FastAPI integration tests using a deterministic stub data client."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from renovate.api.app import create_app
from renovate.config import AppConfig
from renovate.data.models import QuoteSnapshot, SearchResult, StockExtras
from renovate.storage.journal import PaperTradeJournal


class _StubDataClient:
    def __init__(self) -> None:
        self.kline_adjust_calls: list[str] = []

    def search_stocks(self, query: str, limit: int = 8):
        return [SearchResult(code="600519", name="贵州茅台", market="SH")]

    def resolve_ticker(self, user_input: str):
        if user_input.upper() == "AAPL":
            raise ValueError("不是有效的 A 股代码")
        return "600519", "贵州茅台"

    def fetch_quote(self, code: str, as_of_date: str | None = None):
        return QuoteSnapshot(code=code, name="贵州茅台", price=1500.0, change_pct=-1.2, turnover_pct=0.8)

    def fetch_daily_kline(self, code: str, as_of_date: str | None = None, years: int = 4, **kwargs):
        if not kwargs.get("is_index"):
            self.kline_adjust_calls.append(str(kwargs.get("adjust", "qfq")))
        dates = pd.bdate_range("2025-01-02", periods=260)
        base = 3500.0 if kwargs.get("is_index") else 1500.0
        rows = [
            {
                "date": d.strftime("%Y-%m-%d"),
                "open": base + i * 0.5,
                "high": base + i * 0.5 + 15.0,
                "low": base + i * 0.5 - 15.0,
                "close": base + i * 0.5 + 2.0,
                "volume": 50000.0,
                "amount": 5e8,
                "pct_chg": 0.2,
                "turnover_pct": 2.1,
            }
            for i, d in enumerate(dates)
        ]
        df = pd.DataFrame(rows)
        if as_of_date:
            df = df[df["date"] <= as_of_date].reset_index(drop=True)
        return df, False

    def fetch_market_breadth_snapshot(self):
        return {"advancing": 2800, "declining": 2000, "flat": 120, "total_amount_yi": 12000.0, "index_amounts_yi": {}}

    def fetch_stock_extras(self, code: str, as_of_date: str | None = None):
        return StockExtras(fund_flow_5d_net_wan=-8200.0)


def _make_client(tmp_path: Path) -> TestClient:
    cfg = AppConfig(
        cache_db_path=tmp_path / "cache.sqlite3",
        journal_db_path=tmp_path / "journal.sqlite3",
        llm_api_key="",
    )
    app = create_app(
        config=cfg,
        data_client=_StubDataClient(),  # type: ignore[arg-type]
        journal=PaperTradeJournal(cfg.journal_db_path),
    )
    return TestClient(app)


def test_health_index_and_analyze_endpoints(tmp_path: Path):
    client = _make_client(tmp_path)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "CYQ Terminal" in r_home.text
    assert 'id="kline-chart"' in r_home.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_analyze = client.get("/api/analyze?ticker=600519&holding_status=holding&user_cost=1700")
    assert r_analyze.status_code == 200
    body = r_analyze.json()
    assert body["code"] == "600519"
    assert set(body["cyq"].keys()) == {"ultra", "long", "mid", "short"}
    assert len(body["kline_weekly"]) > 0
    ultra_dates = {s["date"] for s in body["cyq"]["ultra"]["history_snapshots"]}
    assert all(w["date"] in ultra_dates for w in body["kline_weekly"])
    assert body["risk"]["position_assessment"]["holding_status"] == "holding"
    assert body["risk"]["risk_reward"] is not None
    assert body["risk"]["risk_reward"]["atr14_pct"] > 0
    assert body["risk"]["position_sizing"] is not None
    assert body["risk"]["position_sizing"]["board_group"] == "10cm"
    assert body["risk"]["position_sizing"]["empirical_p95_slippage_pct"] > 0
    assert "historical_patterns" in body["risk"]
    assert "historical_patterns_summary" in body["risk"]
    assert "is_acute_crash_day" in body["market_weather"]
    assert "regime_position_cap_pct" in body["market_weather"]

    # Verify /api/analyze requested both qfq (chart/CYQ) and hfq (live pattern check)
    stub = _StubDataClient()
    cfg_check = AppConfig(
        cache_db_path=tmp_path / "cache2.sqlite3",
        journal_db_path=tmp_path / "journal2.sqlite3",
        llm_api_key="",
    )
    app_check = create_app(config=cfg_check, data_client=stub, journal=PaperTradeJournal(cfg_check.journal_db_path))  # type: ignore[arg-type]
    r_check = TestClient(app_check).get("/api/analyze?ticker=600519")
    assert r_check.status_code == 200
    assert "qfq" in stub.kline_adjust_calls
    assert "hfq" in stub.kline_adjust_calls

    # Reject non-A-share ticker
    r_bad = client.get("/api/analyze?ticker=AAPL")
    assert r_bad.status_code == 400

    # Diagnose without API key returns clear 400 guidance
    r_diag = client.post("/api/diagnose", json={"ticker": "600519"})
    assert r_diag.status_code == 400
    assert "API Key" in r_diag.json()["detail"]


def test_journal_api_endpoints(tmp_path: Path):
    client = _make_client(tmp_path)
    r_post = client.post(
        "/api/journal",
        json={
            "code": "600519",
            "name": "贵州茅台",
            "entry_date": "2025-07-15",
            "entry_price": 1550.0,
            "amount_yuan": 100000.0,
            "overall_light": "red",
        },
    )
    assert r_post.status_code == 200
    tid = r_post.json()["id"]

    r_list = client.get("/api/journal")
    assert r_list.status_code == 200
    assert len(r_list.json()) == 1

    r_del = client.delete(f"/api/journal/{tid}")
    assert r_del.status_code == 200
    assert client.get("/api/journal").json() == []


def test_security_blocks_base_url_override_without_api_key_and_no_wildcard_cors(tmp_path: Path):
    # Regression #3: even when server .env has a real API key, a request supplying
    # a third-party llm_base_url without its own llm_api_key MUST be rejected!
    cfg = AppConfig(
        cache_db_path=tmp_path / "cache.sqlite3",
        journal_db_path=tmp_path / "journal.sqlite3",
        llm_base_url="https://api.deepseek.com/v1",
        llm_api_key="sk-server-secret-key",
    )
    app = create_app(
        config=cfg,
        data_client=_StubDataClient(),  # type: ignore[arg-type]
        journal=PaperTradeJournal(cfg.journal_db_path),
    )
    client = TestClient(app)

    r_cors = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in {k.lower() for k in r_cors.headers.keys()}

    r_exfil = client.post(
        "/api/diagnose",
        json={"ticker": "600519", "llm_base_url": "https://evil.example/v1"},
    )
    assert r_exfil.status_code == 400
    assert "安全限制" in r_exfil.json()["detail"]
