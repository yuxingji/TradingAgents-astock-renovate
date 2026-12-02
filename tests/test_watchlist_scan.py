"""Unit & API tests for Batch 8 / 8.5 watchlist batch scan, consistency & ETF slippage."""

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
from renovate.data.models import (
    HolderRecord,
    LockupRecord,
    MarketWeather,
    QuoteSnapshot,
    StockExtras,
)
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
    # Calm broad ETF: daily moves around ±1%, max single-day drop ~4.2%, overnight gaps <= ~1%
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
    assert ps.board_name == "ETF"
    assert ps.board_group == "10cm"
    assert ps.board_limit_pct == 10
    assert "ETF自身历史" in ps.slippage_basis
    assert "非个股跌停统计" in ps.slippage_basis
    # Must reflect ETF's own ~4.2% max drop, NOT individual stock's 18.45% limit-down stat!
    assert 3.5 <= ps.empirical_worst_slippage_pct <= 5.5
    assert ps.empirical_worst_slippage_pct < 10.0
    assert ps.empirical_p95_slippage_pct < 2.0


def test_etf_159xxx_20cm_dynamic_detection_and_no_10pct_truncation():
    """ChiNext ETF 159915 with a real -16.28% day must be classified 20cm and keep >10.5% drop days."""
    rng = np.random.default_rng(19)
    rets = rng.normal(0.0002, 0.018, size=260)
    rets[120] = -0.1628  # Real ChiNext ETF -16.28% drop day!
    df_159915 = _make_ohlcv(rets, start_price=2.2, gap_std=0.005)

    cyq_map = compute_multi_timeframe_cyq(df_159915)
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
        df=df_159915,
        market_weather=weather,
        cyq_map=cyq_map,
        extras=StockExtras(),
        code="159915",
    )
    ps = risk.position_sizing
    assert ps is not None
    assert ps.board_name == "ETF"
    assert ps.board_group == "20cm"
    assert ps.board_limit_pct == 20
    # Must preserve the real -16.28% drop day instead of discarding >10.5%!
    assert ps.empirical_worst_slippage_pct >= 15.5


def test_api_watchlist_scan_partial_failure_not_cached_and_recovers_on_retry(tmp_path: Path):
    rng = np.random.default_rng(55)
    dfs = {
        "300308": _make_ohlcv(rng.normal(0.001, 0.025, size=150), start_price=500.0),
        "002714": _make_ohlcv(rng.normal(-0.001, 0.02, size=150), start_price=42.0),
        "515880": _make_ohlcv(rng.normal(0.0005, 0.015, size=150), start_price=0.452),
        "000999": _make_ohlcv(rng.normal(0.0005, 0.015, size=150), start_price=25.0),
    }
    names = {"300308": "中际旭创", "002714": "牧原股份", "515880": "通信ETF国泰", "000999": "故障股"}
    cache = SqliteTTLCache(tmp_path / "wl_cache.sqlite3")
    calls = {"kline_by_code": {}, "fin": 0}
    state = {"fail_000999": True}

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

        def fetch_daily_kline(self, code: str, as_of_date: str | None = None, years: int = 6, **kwargs):
            if kwargs.get("is_index"):
                return _make_ohlcv(np.full(150, 0.0005), start_price=3800.0), False
            calls["kline_by_code"][code] = calls["kline_by_code"].get(code, 0) + 1
            if code == "000999" and state["fail_000999"]:
                raise RuntimeError("simulated kline failure")
            return dfs[code].copy(), False

        def fetch_stock_extras(self, code: str, as_of_date: str | None = None, include_dragon_tiger: bool = True):
            return StockExtras()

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

    # 1. Initial scan with 1 transient failure (000999)
    r1 = tc.get("/api/watchlist-scan?codes=300308,002714,515880,000999")
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["scanned_count"] == 4
    assert b1["failed_count"] == 1
    assert b1["upstream_failed"] is False
    by_code = {it["code"]: it for it in b1["items"]}

    s308 = by_code["300308"]
    assert s308["data_ok"] is True
    assert s308["asset_type"] == "stock"
    assert s308["effective_risk_dist_pct"] is not None
    assert s308["min_lot_shares"] == 100 and s308["lot_step_shares"] == 100
    assert isinstance(s308["hard_warnings"], list)
    assert [w["code"] for w in s308["hard_warnings"]] == s308["hard_warning_codes"]
    assert s308["fin_red_flag_count"] == 0
    assert s308["extras_partial"] is False

    assert by_code["002714"]["fin_red_flag_count"] == 2
    assert by_code["515880"]["fin_red_flag_count"] is None
    assert by_code["000999"]["data_ok"] is False

    # Zero emojis & no recommendation wording
    assert "推荐" not in r1.text
    emoji_re = re.compile(r"[\U0001F000-\U0001FAFF\u2300-\u23FF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]")
    assert not emoji_re.search(r1.text)

    # 2. Partial failure MUST NOT be cached: when 000999 recovers, retry re-fetches ONLY 000999!
    state["fail_000999"] = False
    k_308_before = calls["kline_by_code"]["300308"]
    k_999_before = calls["kline_by_code"]["000999"]
    r2 = tc.get("/api/watchlist-scan?codes=300308,002714,515880,000999")
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["failed_count"] == 0
    assert calls["kline_by_code"]["300308"] == k_308_before  # Succeeded item served from per-code cache
    assert calls["kline_by_code"]["000999"] > k_999_before   # Failed item retried & succeeded!

    # 3. Now all 4 succeeded -> reversed-order call hits full response cache with 0 extra kline calls!
    total_before = sum(calls["kline_by_code"].values())
    r3 = tc.get("/api/watchlist-scan?codes=000999,515880,002714,300308")
    assert r3.status_code == 200
    assert sum(calls["kline_by_code"].values()) == total_before
    assert [it["code"] for it in r3.json()["items"]] == ["000999", "515880", "002714", "300308"]

    # >30 codes rejected cleanly with HTTP 400
    r_31 = tc.get("/api/watchlist-scan?codes=" + ",".join(f"600{i:03d}" for i in range(31)))
    assert r_31.status_code == 400


def test_watchlist_scan_and_portfolio_risk_strictly_match_analyze(tmp_path: Path):
    """Under the exact same fixture, scan item's light, warnings, stop, target, cap MUST equal /api/analyze."""
    rng = np.random.default_rng(2026)
    # Build 400 bars (~1.6y) with distinct prices including sub-1-yuan ETF 515880
    dfs = {
        "300308": _make_ohlcv(rng.normal(0.0005, 0.024, size=400), start_price=480.0),
        "688981": _make_ohlcv(rng.normal(0.0004, 0.022, size=400), start_price=95.0),
        "515880": _make_ohlcv(rng.normal(0.0002, 0.014, size=400), start_price=0.452),
    }
    # Force exact sub-1-yuan 3-decimal close on the last bar of 515880 to test kline precision
    dfs["515880"].loc[dfs["515880"].index[-1], "close"] = 0.452
    dfs["515880"].loc[dfs["515880"].index[-1], "open"] = 0.449
    dfs["515880"].loc[dfs["515880"].index[-1], "high"] = 0.456
    dfs["515880"].loc[dfs["515880"].index[-1], "low"] = 0.447

    names = {"300308": "中际旭创", "688981": "中芯国际", "515880": "通信ETF国泰"}
    extras_by_code = {
        "300308": StockExtras(
            holders=[
                HolderRecord(end_date="2026-11-20", holder_num=120000, change_pct=28.5),
                HolderRecord(end_date="2026-10-31", holder_num=93400, change_pct=2.0),
            ],
            lockups=[
                LockupRecord(
                    free_date="2026-12-20",
                    free_shares_wan=5000.0,
                    free_ratio_pct=6.5,
                    share_type="首发原股东限售股份",
                )
            ],
            data_warnings=["主力资金流数据暂时不可用"],
        ),
        "688981": StockExtras(),
        "515880": StockExtras(data_warnings=["主力资金流数据暂时不可用"]),
    }

    class _SyncStubClient:
        def __init__(self):
            self.cache = SqliteTTLCache(tmp_path / "sync_cache.sqlite3")

        def _fetch_tencent_batch_quotes(self, codes: list[str]):
            return {c: {"code": c, "name": names[c]} for c in codes}

        def resolve_ticker(self, user_input: str):
            return user_input, names[user_input]

        def fetch_quote(self, code: str, as_of_date: str | None = None):
            px = float(dfs[code].iloc[-1]["close"])
            return QuoteSnapshot(code=code, name=names[code], price=px)

        def fetch_market_breadth_snapshot(self):
            return {"advancing": 2600, "declining": 2100, "flat": 100, "total_amount_yi": 12000.0, "index_amounts_yi": {}}

        def fetch_daily_kline(self, code: str, as_of_date: str | None = None, years: int = 6, **kwargs):
            if kwargs.get("is_index"):
                return _make_ohlcv(np.full(400, 0.0004), start_price=3800.0), False
            return dfs[code].copy(), False

        def fetch_stock_extras(self, code: str, as_of_date: str | None = None, include_dragon_tiger: bool = True):
            return extras_by_code[code]

        def fetch_financial_summary_lite(self, code: str, as_of_date: str | None = None, max_periods: int = 8):
            return []

        def fetch_stock_boards(self, code: str):
            return ([{"code": "BK0448", "name": "通信设备"}], [])

    cfg = AppConfig(cache_db_path=tmp_path / "c2.sqlite3", journal_db_path=tmp_path / "j2.sqlite3")
    app = create_app(config=cfg, data_client=_SyncStubClient(), journal=PaperTradeJournal(cfg.journal_db_path))  # type: ignore[arg-type]
    tc = TestClient(app)

    codes = ["300308", "688981", "515880"]
    scan_resp = tc.get("/api/watchlist-scan?codes=" + ",".join(codes))
    assert scan_resp.status_code == 200
    scan_by_code = {it["code"]: it for it in scan_resp.json()["items"]}

    pf_resp = tc.get("/api/portfolio-risk?codes=" + ",".join(codes))
    assert pf_resp.status_code == 200
    pf_by_code = {it["code"]: it for it in pf_resp.json()["items"]}

    for code in codes:
        an_resp = tc.get(f"/api/analyze?ticker={code}")
        assert an_resp.status_code == 200
        an = an_resp.json()
        risk = an["risk"]
        rr = risk["risk_reward"]
        ps = risk["position_sizing"]
        sc = scan_by_code[code]
        pf = pf_by_code[code]

        # Exact equality between /api/watchlist-scan and /api/analyze
        assert sc["overall_light"] == risk["overall_light"]
        assert sc["stop_price"] == rr["stop_price"]
        assert sc["target_1"] == rr["target_1"]
        assert sc["risk_reward_ratio"] == rr["risk_reward_ratio"]
        assert sc["max_position_pct"] == ps["max_position_pct"]
        assert sc["effective_risk_dist_pct"] == ps["effective_risk_dist_pct"]
        assert sc["min_lot_shares"] == ps["min_lot_shares"]
        assert sc["lot_step_shares"] == ps["lot_step_shares"]

        expected_warnings = [
            {"code": w["code"], "severity": w["severity"], "title": w["title"]}
            for w in risk["hard_warnings"]
            if w["severity"] in ("red", "yellow")
        ]
        assert sc["hard_warnings"] == expected_warnings
        assert sc["hard_warning_codes"] == [w["code"] for w in expected_warnings]

        # Exact equality between /api/portfolio-risk and /api/analyze
        assert pf["overall_light"] == risk["overall_light"]
        assert pf["stop_price"] == rr["stop_price"]

        # Verify 3-decimal kline precision for sub-1-yuan ETF 515880
        if code == "515880":
            last_daily = an["kline"][-1]
            last_weekly = an["kline_weekly"][-1]
            assert last_daily["close"] == 0.452
            assert last_daily["open"] == 0.449
            assert last_weekly["close"] == 0.452

    # Explicitly verify 300308 carries HOLDERS_SURGE (red) + LOCKUP_HAZARD (red) + extras_partial=True
    s308 = scan_by_code["300308"]
    warn_map = {w["code"]: w["severity"] for w in s308["hard_warnings"]}
    assert warn_map.get("HOLDERS_SURGE") == "red"
    assert warn_map.get("LOCKUP_HAZARD") == "red"
    assert s308["extras_partial"] is True
    assert s308["overall_light"] == "red"  # 2 stock red warnings -> red light!

    # Verify STAR board 688981 lot rules (200 min, step 1) and clean extras
    s688 = scan_by_code["688981"]
    assert s688["min_lot_shares"] == 200 and s688["lot_step_shares"] == 1
    assert s688["extras_partial"] is False
