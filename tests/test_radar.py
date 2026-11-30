"""Unit & API tests for Batch 3 Capital Flow Radar and hfq non-fallback rules."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from renovate.analytics.radar import (
    build_etf_flow_item_from_history,
    build_fund_flow_radar,
    build_speculative_radar,
    compute_late_session_volume,
    rank_heavyweight_flows,
    summarize_etf_flows,
)
from renovate.api.app import create_app
from renovate.config import AppConfig
from renovate.data.client import get_em_secid, get_market_prefix
from renovate.data.models import QuoteSnapshot, SearchResult, StockExtras
from renovate.storage.journal import PaperTradeJournal


def _make_m5_day(date_str: str, base_vol: float, late_vol: float, open_px: float = 100.0, late_close: float = 101.5) -> list[dict]:
    """Generate 48 five-minute bars for one A-share trading day (09:35..15:00)."""
    times = []
    # Morning 09:35..11:30 (24 bars)
    h, m = 9, 35
    for _ in range(24):
        times.append(f"{h:02d}{m:02d}")
        m += 5
        if m == 60:
            h += 1
            m = 0
    # Afternoon 13:05..15:00 (24 bars)
    h, m = 13, 5
    for _ in range(24):
        times.append(f"{h:02d}{m:02d}")
        m += 5
        if m == 60:
            h += 1
            m = 0
    bars = []
    for hhmm in times:
        is_late = hhmm > "1430"
        vol = late_vol if is_late else base_vol
        c = late_close if hhmm == "1500" else open_px
        bars.append(
            {
                "ts": date_str.replace("-", "") + hhmm,
                "date": date_str,
                "hhmm": hhmm,
                "open": open_px,
                "close": c,
                "high": max(open_px, c),
                "low": min(open_px, c),
                "volume": vol,
            }
        )
    return bars


def test_etf_market_prefix_and_secid_routing():
    assert get_market_prefix("510300") == "sh"
    assert get_market_prefix("563000") == "sh"
    assert get_em_secid("510300") == "1.510300"
    assert get_market_prefix("159919") == "sz"
    assert get_em_secid("159919") == "0.159919"
    assert get_market_prefix("920001") == "bj"


def test_broad_etf_share_delta_and_summary_math():
    hist = [
        ("2026-11-20", 551.85),
        ("2026-11-23", 554.00),
        ("2026-11-24", 556.50),
        ("2026-11-25", 559.00),
        ("2026-11-26", 561.03),
        ("2026-11-27", 576.37),
    ]
    item_sh = build_etf_flow_item_from_history(
        code="510300",
        name="沪深300ETF华泰柏瑞",
        exchange="SH",
        index_tracked="沪深300",
        history_pairs=hist,
        quote={"price": 4.162, "change_pct": 5.13, "amount_yi": 123.7, "main_net_inflow_1d_yi": 8.22},
        data_source="上交所官方每日ETF份额",
    )
    assert item_sh.stat_date == "2026-11-27"
    assert item_sh.shares_yi == 576.37
    assert item_sh.share_change_1d_yi == 15.34
    assert item_sh.share_change_5d_yi == 24.52
    assert item_sh.est_net_flow_1d_yi == round(15.34 * 4.162, 2)
    assert item_sh.est_net_flow_5d_yi == round(24.52 * 4.162, 2)

    # SZSE single-day snapshot without prior history -> deltas MUST remain None (never fabricated)
    item_sz = build_etf_flow_item_from_history(
        code="159919",
        name="沪深300ETF嘉实",
        exchange="SZ",
        index_tracked="沪深300",
        history_pairs=[("2026-11-27", 215.70)],
        quote={"price": 4.343, "change_pct": 5.0, "amount_yi": 18.2},
        data_source="深交所官方ETF列表",
    )
    assert item_sz.shares_yi == 215.70
    assert item_sz.share_change_1d_yi is None
    assert item_sz.share_change_5d_yi is None

    summary = summarize_etf_flows([item_sh, item_sz])
    assert summary.as_of_date == "2026-11-27"
    assert summary.covered_1d_count == 1
    assert summary.covered_5d_count == 1
    assert summary.total_share_change_1d_yi == 15.34
    assert summary.total_share_change_5d_yi == 24.52


def test_late_session_volume_is_always_flagged_unvalidated():
    bars = []
    # 3 prior days: base_vol=100, late_vol=100 -> prior avg late = 600
    for d in ("2026-11-24", "2026-11-25", "2026-11-26"):
        bars.extend(_make_m5_day(d, base_vol=100.0, late_vol=100.0))
    # Latest day: base_vol=100, late_vol=180 -> late_vol=1080, total=4200+1080=5280 -> share=20.5%, ratio=1.80x
    bars.extend(_make_m5_day("2026-11-27", base_vol=100.0, late_vol=180.0, open_px=100.0, late_close=101.2))

    sig = compute_late_session_volume(bars)
    assert sig.trade_date == "2026-11-27"
    assert sig.lookback_days == 3
    assert sig.late_30m_vol_ratio == 1.8
    assert sig.late_30m_vol_share_pct == 20.5
    assert sig.late_30m_price_change_pct == 1.2
    assert sig.is_mild_expansion is True
    # Strict honesty invariants
    assert sig.validated is False
    assert "未经历史验证" in sig.validation_label
    assert "未经历史验证" in sig.validation_note


def test_rank_heavyweight_flows_quiet_accumulation_and_universe_filter():
    csi_rows = [
        {
            "code": "600519", "name": "贵州茅台", "price": 1472.0, "change_pct": 1.2,
            "amount_yi": 58.5, "turnover_pct": 0.4, "volume_ratio": 1.4, "float_mcap_yi": 18400.0,
            "main_net_inflow_1d_yi": 3.5, "main_inflow_ratio_1d_pct": 6.0,
            "main_net_inflow_5d_yi": 12.0, "main_inflow_ratio_5d_pct": 5.2,
        },
        {
            "code": "300308", "name": "中际旭创", "price": 516.0, "change_pct": 19.98,
            "amount_yi": 333.9, "turnover_pct": 6.4, "volume_ratio": 1.44, "float_mcap_yi": 5728.0,
            "main_net_inflow_1d_yi": 37.7, "main_inflow_ratio_1d_pct": 11.3,
            "main_net_inflow_5d_yi": 83.9, "main_inflow_ratio_5d_pct": 6.9,
        },
    ]
    sse50_rows = [csi_rows[0]]

    total, top_5d = rank_heavyweight_flows(csi_rows, sse50_rows, universe="csi300", sort_by="net_inflow_5d", limit=10)
    assert total == 2
    assert top_5d[0].code == "300308"
    assert top_5d[1].universes == ["沪深300", "上证50"]

    # Quiet consolidation filter excludes +19.98% runaway mover and surfaces 600519
    _, quiet = rank_heavyweight_flows(csi_rows, sse50_rows, universe="csi300", sort_by="quiet_accumulation", limit=10)
    assert len(quiet) == 1
    assert quiet[0].code == "600519"
    assert quiet[0].is_quiet_consolidation is True


class _RadarStubClient:
    def fetch_sse_etf_shares_by_date(self, stat_date: str):
        base_map = {
            "510300": (stat_date, 570.0),
            "510310": (stat_date, 310.0),
            "510050": (stat_date, 250.0),
            "560050": (stat_date, 21.0),
            "563000": (stat_date, 14.0),
        }
        return base_map

    def fetch_szse_etf_share_latest(self, code: str):
        return "2026-11-27", 215.7, [("2026-11-27", 215.7)]

    def fetch_etf_quotes_and_flows(self, codes: list[str]):
        return {
            c: {"code": c, "name": f"ETF-{c}", "price": 4.0, "change_pct": 1.5, "amount_yi": 50.0, "main_net_inflow_1d_yi": 2.0}
            for c in codes
        }

    def fetch_board_fund_flows(self, board_fs: str, max_pages: int = 4):
        if board_fs == "b:BK0611":
            return [
                {
                    "code": "600519", "name": "贵州茅台", "price": 1472.0, "change_pct": 1.2,
                    "amount_yi": 58.5, "turnover_pct": 0.4, "volume_ratio": 1.4, "float_mcap_yi": 18400.0,
                    "main_net_inflow_1d_yi": 3.5, "main_inflow_ratio_1d_pct": 6.0,
                    "main_net_inflow_5d_yi": 12.0, "main_inflow_ratio_5d_pct": 5.2,
                }
            ]
        return [
            {
                "code": "600519", "name": "贵州茅台", "price": 1472.0, "change_pct": 1.2,
                "amount_yi": 58.5, "turnover_pct": 0.4, "volume_ratio": 1.4, "float_mcap_yi": 18400.0,
                "main_net_inflow_1d_yi": 3.5, "main_inflow_ratio_1d_pct": 6.0,
                "main_net_inflow_5d_yi": 12.0, "main_inflow_ratio_5d_pct": 5.2,
            },
            {
                "code": "300476", "name": "胜宏科技", "price": 142.36, "change_pct": 2.1,
                "amount_yi": 45.0, "turnover_pct": 4.2, "volume_ratio": 1.5, "float_mcap_yi": 1200.0,
                "main_net_inflow_1d_yi": 5.1, "main_inflow_ratio_1d_pct": 11.3,
                "main_net_inflow_5d_yi": 18.4, "main_inflow_ratio_5d_pct": 8.1,
            },
        ]

    def fetch_csi300_constituents(self):
        return [("600519", "贵州茅台"), ("300476", "胜宏科技")]

    def fetch_intraday_m5_bars(self, code: str, count: int = 240):
        return (
            _make_m5_day("2026-11-26", base_vol=100.0, late_vol=100.0)
            + _make_m5_day("2026-11-27", base_vol=100.0, late_vol=160.0)
        )

    def fetch_latest_dragon_tiger(self, limit: int = 80):
        return "2026-11-27", [
            {
                "code": "300476", "name": "胜宏科技", "trade_date": "2026-11-27",
                "close": 142.36, "change_pct": 20.0, "turnover_pct": 14.0,
                "lhb_net_buy_yi": 4.5, "reason": "日涨幅达到15%",
            },
            {
                "code": "002999", "name": "示例妖股", "trade_date": "2026-11-27",
                "close": 28.50, "change_pct": 10.0, "turnover_pct": 24.5,
                "lhb_net_buy_yi": 2.3, "reason": "日换手率达到20%",
            },
        ]

    def fetch_high_turnover_movers(self, limit: int = 60):
        return [
            {
                "code": "002999", "name": "示例妖股", "price": 28.50, "change_pct": 10.0,
                "amount_yi": 18.2, "turnover_pct": 24.5, "volume_ratio": 3.2,
                "float_mcap_yi": 75.0, "main_net_inflow_1d_yi": 1.8, "main_net_inflow_5d_yi": 3.1,
            },
            {
                "code": "301999", "name": "高换手次新", "price": 45.0, "change_pct": 12.5,
                "amount_yi": 11.5, "turnover_pct": 28.0, "volume_ratio": 2.9,
                "float_mcap_yi": 40.0, "main_net_inflow_1d_yi": 0.9, "main_net_inflow_5d_yi": 1.2,
            },
        ]


def test_radar_and_speculative_endpoints_are_strictly_isolated(tmp_path: Path):
    cfg = AppConfig(
        cache_db_path=tmp_path / "cache.sqlite3",
        journal_db_path=tmp_path / "journal.sqlite3",
    )
    stub = _RadarStubClient()
    app = create_app(config=cfg, data_client=stub, journal=PaperTradeJournal(cfg.journal_db_path))  # type: ignore[arg-type]
    tc = TestClient(app)

    # 1. /api/radar (Broad ETFs + CSI300/SSE50 heavyweights)
    r_main = tc.get("/api/radar?universe=csi300&sort_by=net_inflow_5d&limit=10")
    assert r_main.status_code == 200
    body = r_main.json()
    assert len(body["etf_summary"]["etfs"]) == 7
    etf_codes = {e["code"] for e in body["etf_summary"]["etfs"]}
    assert {"510300", "510310", "159919", "510050"}.issubset(etf_codes)
    assert body["late_volume_validated"] is False
    assert "未经历史验证" in body["late_volume_disclaimer"]
    assert len(body["heavyweight_flows"]) == 2
    assert body["heavyweight_flows"][0]["code"] == "300476"
    assert body["heavyweight_flows"][0]["late_session"]["validated"] is False
    assert body["heavyweight_flows"][0]["late_session"]["validation_label"] == "未经历史验证"
    # Speculative stock MUST NOT appear in heavyweight radar
    assert all(it["code"] != "002999" for it in body["heavyweight_flows"])

    # 2. /api/radar/speculative (Isolated high-volatility / Dragon-Tiger movers)
    r_spec = tc.get("/api/radar/speculative?limit=10")
    assert r_spec.status_code == 200
    sbody = r_spec.json()
    assert sbody["lhb_latest_date"] == "2026-11-27"
    spec_codes = [it["code"] for it in sbody["items"]]
    # CSI300 member 300476 is excluded when exclude_heavyweights=True; 002999 & 301999 appear
    assert "300476" not in spec_codes
    assert "002999" in spec_codes
    assert "301999" in spec_codes
    assert sbody["items"][0]["on_dragon_tiger"] is True


def test_analyze_does_not_fallback_to_qfq_when_hfq_fails_or_mismatches_date(tmp_path: Path):
    """Regression from Claude Code review of 5ae97e5:
    If hfq fetch raises OR its last bar date != qfq last bar date, NEVER fall back to qfq;
    return historical_patterns=[] and summary='后复权数据不可用，本次不做形态判定'."""

    class _BaseStub:
        def resolve_ticker(self, user_input: str):
            return "300476", "胜宏科技"

        def fetch_quote(self, code: str, as_of_date: str | None = None):
            return QuoteSnapshot(code=code, name="胜宏科技", price=70.0, change_pct=-1.5, turnover_pct=2.0)

        def fetch_market_breadth_snapshot(self):
            return {"advancing": 2500, "declining": 2200, "flat": 100, "total_amount_yi": 10000.0, "index_amounts_yi": {}}

        def fetch_stock_extras(self, code: str, as_of_date: str | None = None):
            return StockExtras()

        def _pattern_b_df(self, periods: int = 90) -> pd.DataFrame:
            dates = pd.bdate_range("2025-01-02", periods=periods)
            rows = []
            for i in range(periods):
                c = 100.0 if i < 70 else round(100.0 - (i - 69) * 1.5, 2)
                v = 100000.0 if i < periods - 1 else 50000.0
                rows.append(
                    {
                        "date": dates[i].strftime("%Y-%m-%d"),
                        "open": c, "high": round(c * 1.01, 2), "low": round(c * 0.99, 2), "close": c,
                        "volume": v, "amount": 1e8, "pct_chg": -1.5, "turnover_pct": 2.0,
                    }
                )
            return pd.DataFrame(rows)

    class _HfqErrorStub(_BaseStub):
        def fetch_daily_kline(self, code: str, as_of_date: str | None = None, years: int = 6, **kwargs):
            if kwargs.get("adjust") == "hfq":
                raise ConnectionError("hfq upstream error")
            return self._pattern_b_df(90), False

    class _HfqStaleDateStub(_BaseStub):
        def fetch_daily_kline(self, code: str, as_of_date: str | None = None, years: int = 6, **kwargs):
            if kwargs.get("adjust") == "hfq":
                # Ends 1 trading day earlier than qfq -> date mismatch!
                return self._pattern_b_df(89), False
            return self._pattern_b_df(90), False

    for idx, stub_cls in enumerate((_HfqErrorStub, _HfqStaleDateStub)):
        cfg = AppConfig(
            cache_db_path=tmp_path / f"c{idx}.sqlite3",
            journal_db_path=tmp_path / f"j{idx}.sqlite3",
        )
        app = create_app(config=cfg, data_client=stub_cls(), journal=PaperTradeJournal(cfg.journal_db_path))  # type: ignore[arg-type]
        resp = TestClient(app).get("/api/analyze?ticker=300476")
        assert resp.status_code == 200
        risk = resp.json()["risk"]
        # Even though qfq would have matched Pattern B, it MUST NOT fall back to qfq!
        assert risk["historical_patterns"] == []
        assert risk["historical_patterns_summary"] == "后复权数据不可用，本次不做形态判定"


def test_late_session_volume_ignores_incomplete_intraday_session_without_1500_bar():
    """Intraday session after 14:00 (e.g. 40 bars ending at 14:25, no 15:00 bar) MUST be ignored
    so late-session volume ratio does not drop to ~0 during trading hours."""
    bars = []
    bars.extend(_make_m5_day("2026-11-25", base_vol=100.0, late_vol=100.0))
    bars.extend(_make_m5_day("2026-11-26", base_vol=100.0, late_vol=160.0))
    # Incomplete intraday session on 2026-11-27: 41 bars up to 14:25 AND even 47 bars up to 14:55 (NO 15:00 bar!)
    for cutoff_hhmm in ("1425", "1455"):
        partial_day = [b for b in _make_m5_day("2026-11-27", base_vol=100.0, late_vol=0.0) if b["hhmm"] <= cutoff_hhmm]
        assert len(partial_day) >= 40
        sig = compute_late_session_volume(bars + partial_day)
        # Must fall back to 2026-11-26 (the latest COMPLETE session with >=46 bars and hhmm == "1500")
        assert sig.trade_date == "2026-11-26"
        assert sig.late_30m_vol_ratio == 1.6
        assert sig.validated is False


def test_sse_empty_cache_ttl_only_24h_for_weekends_or_3plus_days_old(tmp_path: Path):
    """Empty SSE response for yesterday (weekday, 1 day ago) MUST cache only 30m (1800s),
    NOT 24h, so early-morning requests never drop a trading day for a full day."""
    from datetime import date
    from types import SimpleNamespace
    from unittest.mock import patch

    from renovate.data.client import AShareDataClient

    cfg = AppConfig(cache_db_path=tmp_path / "cache.sqlite3", journal_db_path=tmp_path / "j.sqlite3")
    client = AShareDataClient(cfg)

    recorded_ttls: dict[str, int] = {}
    orig_set = client.cache.set

    def spy_set(key: str, value, ttl_seconds: int):
        recorded_ttls[key] = ttl_seconds
        return orig_set(key, value, ttl_seconds=ttl_seconds)

    client.cache.set = spy_set  # type: ignore[method-assign]
    fake_resp = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"result": []})

    # Pretend today is Wednesday 2026-11-25
    with (
        patch("renovate.data.client.market_today", return_value=date(2026, 11, 25)),
        patch.object(client._session, "get", return_value=fake_resp),
    ):
        client.fetch_sse_etf_shares_by_date("2026-11-24")  # Yesterday (Tue, 1d ago) -> 30m (1800s)
        client.fetch_sse_etf_shares_by_date("2026-11-23")  # 2d ago (Mon) -> 30m (1800s)
        client.fetch_sse_etf_shares_by_date("2026-11-21")  # Saturday -> 24h (86400s)
        client.fetch_sse_etf_shares_by_date("2026-11-20")  # 5d ago (old holiday) -> 24h (86400s)

    assert recorded_ttls["sse_etf_shares:2026-11-24"] == 1800
    assert recorded_ttls["sse_etf_shares:2026-11-23"] == 1800
    assert recorded_ttls["sse_etf_shares:2026-11-21"] == 86400
    assert recorded_ttls["sse_etf_shares:2026-11-20"] == 86400


def test_etf_share_change_enforces_trading_day_continuity():
    """Non-adjacent SZSE snapshots MUST NOT be labeled as 1-day change;
    SH with fewer than 6 trading days MUST NOT label first-vs-last as 5-day change."""
    cal = ["2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]

    # 1. SZSE snapshots 3 trading days apart (11-24 -> 11-27) -> share_change_1d_yi MUST be None + note
    sz_gap = build_etf_flow_item_from_history(
        code="159919",
        name="沪深300ETF嘉实",
        exchange="SZ",
        index_tracked="沪深300",
        history_pairs=[("2026-11-24", 210.0), ("2026-11-27", 215.7)],
        quote={"price": 4.343},
        trading_calendar=cal,
    )
    assert sz_gap.share_change_1d_yi is None
    assert sz_gap.share_change_5d_yi is None
    assert sz_gap.data_note is not None and "距上次快照 3 个交易日" in sz_gap.data_note

    # 2. SZSE snapshots on adjacent trading days (11-26 -> 11-27) -> valid 1-day change, 5d still None
    sz_adj = build_etf_flow_item_from_history(
        code="159919",
        name="沪深300ETF嘉实",
        exchange="SZ",
        index_tracked="沪深300",
        history_pairs=[("2026-11-26", 213.32), ("2026-11-27", 215.70)],
        quote={"price": 4.343},
        trading_calendar=cal,
    )
    assert sz_adj.share_change_1d_yi == 2.38
    assert sz_adj.share_change_5d_yi is None

    # 3. SH with only 4 trading days (< 6 points) -> 1d is valid, 5d MUST be None (not first-vs-last!)
    sh_short = build_etf_flow_item_from_history(
        code="510300",
        name="沪深300ETF华泰柏瑞",
        exchange="SH",
        index_tracked="沪深300",
        history_pairs=[
            ("2026-11-24", 556.5),
            ("2026-11-25", 559.0),
            ("2026-11-26", 561.03),
            ("2026-11-27", 576.37),
        ],
        quote={"price": 4.162},
        trading_calendar=cal,
    )
    assert sh_short.share_change_1d_yi == 15.34
    assert sh_short.share_change_5d_yi is None


def test_speculative_radar_excludes_bonds_and_etfs_and_tags_st_stocks():
    """Speculative radar MUST drop convertible bonds (11/12), ETFs, LOFs, and tag ST stocks with actual ±5%/±20% limits."""
    from renovate.analytics.radar import is_a_share_stock_code

    assert is_a_share_stock_code("123255") is False  # 鼎龙转债
    assert is_a_share_stock_code("113050") is False  # 沪市可转债
    assert is_a_share_stock_code("510300") is False  # ETF
    assert is_a_share_stock_code("159919") is False  # SZ ETF
    assert is_a_share_stock_code("161005") is False  # LOF
    assert is_a_share_stock_code("002242") is True
    assert is_a_share_stock_code("300666") is True
    assert is_a_share_stock_code("920001") is True

    class _MixedSpecStub(_RadarStubClient):
        def fetch_latest_dragon_tiger(self, limit: int = 80):
            return "2026-11-27", [
                {
                    "code": "123255", "name": "鼎龙转债", "trade_date": "2026-11-27",
                    "close": 168.0, "change_pct": 20.0, "turnover_pct": 180.0,
                    "lhb_net_buy_yi": 3.2, "reason": "可转债异动",
                },
                {
                    "code": "510300", "name": "沪深300ETF", "trade_date": "2026-11-27",
                    "close": 4.16, "change_pct": 5.1, "turnover_pct": 5.4,
                    "lhb_net_buy_yi": 5.0, "reason": "ETF异动",
                },
                {
                    "code": "002667", "name": "*ST威领", "trade_date": "2026-11-27",
                    "close": 18.85, "change_pct": 9.98, "turnover_pct": 14.0,
                    "lhb_net_buy_yi": 0.45, "reason": "日涨幅偏离值达7%",
                },
                {
                    "code": "000888", "name": "ST小幅示例", "trade_date": "2026-11-27",
                    "close": 5.20, "change_pct": 5.05, "turnover_pct": 13.0,
                    "lhb_net_buy_yi": 0.25, "reason": "连续三日异常波动",
                },
                {
                    "code": "300888", "name": "ST创业示例", "trade_date": "2026-11-27",
                    "close": 12.0, "change_pct": 19.95, "turnover_pct": 18.0,
                    "lhb_net_buy_yi": 0.80, "reason": "日涨幅达15%",
                },
            ]

        def fetch_high_turnover_movers(self, limit: int = 60):
            return [
                {
                    "code": "161005", "name": "富国天惠LOF", "price": 2.5, "change_pct": 9.9,
                    "amount_yi": 5.0, "turnover_pct": 25.0, "volume_ratio": 3.0,
                    "float_mcap_yi": 20.0, "main_net_inflow_1d_yi": 0.5, "main_net_inflow_5d_yi": 1.0,
                }
            ]

    resp = build_speculative_radar(_MixedSpecStub(), limit=10, exclude_heavyweights=True)  # type: ignore[arg-type]
    codes = [it.code for it in resp.items]
    assert "123255" not in codes
    assert "510300" not in codes
    assert "161005" not in codes
    assert set(codes) == {"002667", "000888", "300888"}

    by_code = {it.code: it for it in resp.items}
    # Main board *ST (revised 2026-07-06 rule) -> ±10% limit, "ST" tag, +9.98% triggers "大幅涨跌停波动"
    st_limit_up = by_code["002667"]
    assert st_limit_up.board_limit_pct == 10
    assert "ST" in st_limit_up.risk_tags
    assert "大幅涨跌停波动" in st_limit_up.risk_tags

    # Main board ST moving +5.05% is NOT near ±10% limit -> "ST" tag present, NOT "大幅涨跌停波动"
    st_mid = by_code["000888"]
    assert st_mid.board_limit_pct == 10
    assert "ST" in st_mid.risk_tags
    assert "大幅涨跌停波动" not in st_mid.risk_tags

    # ChiNext ST -> ±20% limit + "ST" tag
    st_chinext = by_code["300888"]
    assert st_chinext.board_limit_pct == 20
    assert "ST" in st_chinext.risk_tags

