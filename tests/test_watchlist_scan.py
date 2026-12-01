"""Unit & API tests for Batch 8 watchlist batch scan and ETF own-history slippage."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from renovate.analytics.cyq import compute_multi_timeframe_cyq
from renovate.analytics.warning_engine import evaluate_risk_dashboard
from renovate.analytics.watchlist_scan import parse_watchlist_codes
from renovate.api.app import create_app
from renovate.config import AppConfig
from renovate.data.cache import SqliteTTLCache
from renovate.data.models import MarketWeather, QuoteSnapshot, StockExtras
from renovate.storage.journal import PaperTradeJournal


def _make_ohlcv(
    rets: np.ndarray,
    start_price: float = 100.0,
    end_date: str = "2026-12-01",
    gap_std: float = 0.004,
) -> pd.DataFrame:
    rng = np.random.default_rng(77)
    dates = pd.bdate_range(end=end_date, periods=len(rets) + 1)
    closes = [start_price]
    for r in rets:
        closes.append(max(0.2, closes[-1] * (1.0 + float(r))))
    rows = []
    for i, c in enumerate(closes):
        prev = closes[i - 1] if i > 0 else c
        op = max(0.2, prev * (1.0 + float(rng.normal(0.0, gap_std)))) if i > 0 else c
        hi = max(op, c) * 1.012
        lo = min(op, c) * 0.988
        amt = 5e8
        vol = amt / max(c * 100.0, 1.0)
        rows.append(
            {
                "date": dates[i].strftime("%Y-%m-%d"),
                "open": round(op, 3 if start_price < 10 else 2),
                "high": round(hi, 3 if start_price < 10 else 2),
                "low": round(lo, 3 if start_price < 10 else 2),
                "close": round(c, 3 if start_price < 10 else 2),
                "volume": round(vol, 1),
                "amount": amt,
                "pct_chg": round((c / prev - 1.0) * 100.0, 2) if i > 0 else 0.0,
                "turnover_pct": 2.0,
            }
        )
    return pd.DataFrame(rows)


def test_parse_watchlist_codes_deduplicates_and_enforces_30_limit():
    assert parse_watchlist_codes("300308, sh600519, 300308.SZ, 515880") == ["300308", "600519", "515880"]
    ok30 = ",".join(f"600{i:03d}" for i in range(30))
    assert len(parse_watchlist_codes(ok30)) == 30
    bad31 = ",".join(f"600{i:03d}" for i in range(31))
    try:
        parse_watchlist_codes(bad31)
        assert False, "Expected >30 codes to raise ValueError"
    except ValueError as exc:
        assert "30" in str(exc)


def test_etf_slippage_uses_own_history_never_stock_limit_down_stats():
    rng = np.random.default_rng(12)
    # Calm broad ETF: daily moves around ±1%, max single-day drop ~3.5%, overnight gaps <= ~1%
    rets = rng.normal(0.0003, 0.011, size=260)
    rets[100] = -0.042  # single-day max drop = 4.2%
    df_etf = _make_ohlcv(rets, start_price=4.0, gap_std=0.003)

    cyq_map = compute_multi_timeframe_cyq(df_etf)
    weather = MarketWeather(
        as_of_date="2026-12-01",
        regime="caution",
        regime_label="震荡中性",
        veto_active=False,
        veto_banner="",
        is_acute_crash_day=False,
        regime_position_cap_pct=15.0,
    )
    risk = evaluate_risk_dashboard(
        df=df_etf,
        market_weather=weather,
        cyq_map=cyq_map,
        extras=StockExtras(),
        code="510300",
    )
    ps = risk.position_sizing
    assert ps is not None
    assert ps.board_name == "行业ETF"
    assert "ETF自身历史" in ps.slippage_basis
    assert "非个股跌停统计" in ps.slippage_basis
    # Must reflect ETF's own ~4.2% max drop, NOT individual stock's 18.45% limit-down stat!
    assert 3.5 <= ps.empirical_worst_slippage_pct <= 5.5
    assert ps.empirical_worst_slippage_pct < 10.0
    assert ps.empirical_p95_slippage_pct < 2.0


def test_api_watchlist_scan_stocks_etf_fin_flags_failure_isolation_and_cache(tmp_path: Path):
    rng = np.random.default_rng(55)
    dfs = {
        "300308": _make_ohlcv(rng.normal(0.001, 0.025, size=150), start_price=500.0),
        "002714": _make_ohlcv(rng.normal(-0.001, 0.02, size=150), start_price=42.0),
        "515880": _make_ohlcv(rng.normal(0.0005, 0.015, size=150), start_price=1.5),
    }
    names = {"300308": "中际旭创", "002714": "牧原股份", "515880": "通信ETF国泰", "000999": "故障股"}
    cache = SqliteTTLCache(tmp_path / "wl_cache.sqlite3")
    calls = {"kline": 0, "fin": 0}

    class _WlStubClient:
        def __init__(self):
            self.cache = cache

        def _fetch_tencent_batch_quotes(self, codes: list[str]):
            return {c: {"code": c, "name": names.get(c, c)} for c in codes}

        def resolve_ticker(self, user_input: str):
            return user_input, names.get(user_input, user_input)

        def fetch_quote(self, code: str, as_of_date: str | None = None):
            return QuoteSnapshot(code=code, name=names.get(code, code), price=100.0)

        def fetch_market_breadth_snapshot(self):
            return {"advancing": 2500, "declining": 2200, "flat": 100, "total_amount_yi": 11500.0, "index_amounts_yi": {}}

        def fetch_daily_kline(self, code: str, as_of_date: str | None = None, years: int = 2, **kwargs):
            calls["kline"] += 1
            if kwargs.get("is_index"):
                return _make_ohlcv(np.full(150, 0.0005), start_price=3800.0), False
            if code == "000999":
                raise RuntimeError("simulated kline failure")
            return dfs[code].copy(), False

        def fetch_financial_statements(self, code: str, as_of_date: str | None = None, max_periods: int = 8):
            calls["fin"] += 1
            if code == "002714":
                return [
                    {
                        "report_date": "2026-09-30",
                        "notice_date": "2026-10-30",
                        "report_name": "2026三季报",
                        "net_profit_yi": -90.0,
                        "net_profit_yoy_pct": -160.0,
                        "deduct_profit_yi": -91.0,
                        "debt_ratio_pct": 62.0,
                    }
                ]
            return [
                {
                    "report_date": "2026-09-30",
                    "notice_date": "2026-10-30",
                    "report_name": "2026三季报",
                    "net_profit_yi": 220.0,
                    "net_profit_yoy_pct": 210.0,
                    "deduct_profit_yi": 218.0,
                    "ocf_yi": 180.0,
                    "ocf_to_net_profit": 0.82,
                    "debt_ratio_pct": 23.5,
                }
            ]

        def fetch_stock_boards(self, code: str):
            return ([{"code": "BK0448", "name": "通信设备"}], [])

    cfg = AppConfig(cache_db_path=tmp_path / "c.sqlite3", journal_db_path=tmp_path / "j.sqlite3")
    app = create_app(config=cfg, data_client=_WlStubClient(), journal=PaperTradeJournal(cfg.journal_db_path))  # type: ignore[arg-type]
    tc = TestClient(app)

    r1 = tc.get("/api/watchlist-scan?codes=300308,002714,515880,000999")
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["scanned_count"] == 4
    assert b1["failed_count"] == 1
    assert b1["upstream_failed"] is False
    by_code = {it["code"]: it for it in b1["items"]}

    # Stock 300308: healthy financials -> fin_red_flag_count == 0
    s308 = by_code["300308"]
    assert s308["data_ok"] is True
    assert s308["asset_type"] == "stock"
    assert s308["price"] is not None and s308["stop_price"] is not None
    assert s308["dist_to_stop_pct"] is not None
    assert s308["max_position_pct"] is not None
    assert s308["binding_constraint"] in ("acute_crash", "market_regime", "risk_budget")
    assert isinstance(s308["hard_warning_codes"], list)
    assert s308["fin_red_flag_count"] == 0

    # Loss-making 002714: 2 red flags (FIN_LOSS_MAKING + FIN_PROFIT_DROP_SHARP)
    s2714 = by_code["002714"]
    assert s2714["data_ok"] is True
    assert s2714["fin_red_flag_count"] == 2

    # ETF 515880: fin_red_flag_count MUST be None!
    etf = by_code["515880"]
    assert etf["data_ok"] is True
    assert etf["asset_type"] == "etf"
    assert etf["fin_red_flag_count"] is None

    # Failed code isolated
    bad = by_code["000999"]
    assert bad["data_ok"] is False
    assert bad["error_reason"] and "simulated kline failure" in bad["error_reason"]

    # Zero emojis & no recommendation wording
    assert "推荐" not in r1.text
    emoji_re = re.compile(r"[\U0001F000-\U0001FAFF\u2300-\u23FF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]")
    assert not emoji_re.search(r1.text)

    # Order-invariant cache hit on reversed code list (0 extra kline/fin calls!)
    k_before, f_before = calls["kline"], calls["fin"]
    r2 = tc.get("/api/watchlist-scan?codes=000999,515880,002714,300308")
    assert r2.status_code == 200
    assert calls["kline"] == k_before and calls["fin"] == f_before
    assert [it["code"] for it in r2.json()["items"]] == ["000999", "515880", "002714", "300308"]

    # >30 codes rejected cleanly with HTTP 400
    r_31 = tc.get("/api/watchlist-scan?codes=" + ",".join(f"600{i:03d}" for i in range(31)))
    assert r_31.status_code == 400
