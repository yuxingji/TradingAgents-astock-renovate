"""Unit & API tests for Batch 5 correlated substitutes finder."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from renovate.analytics.substitutes import (
    _avg_amount_20d_yi,
    _compute_cache_ttl,
    compute_corr_and_asymmetric_beta,
    deduplicate_sector_etfs,
    lot_rules_for_code,
    match_sector_etfs,
)
from renovate.api.app import create_app
from renovate.config import AppConfig, MARKET_TZ
from renovate.data.cache import SqliteTTLCache
from renovate.data.models import QuoteSnapshot, StockExtras, SubstituteCandidate
from renovate.storage.journal import PaperTradeJournal


def _make_series_df(rets: np.ndarray, start_price: float = 100.0, avg_amt_yi: float = 5.0, start: str = "2025-05-01") -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=len(rets) + 1)
    closes = [start_price]
    for r in rets:
        closes.append(max(1.0, closes[-1] * (1.0 + float(r))))
    rows = []
    for i, c in enumerate(closes):
        prev = closes[i - 1] if i > 0 else c
        amt_yuan = avg_amt_yi * 1e8
        vol_hands = amt_yuan / max(c * 100.0, 1.0)
        rows.append(
            {
                "date": dates[i].strftime("%Y-%m-%d"),
                "open": round(prev, 2),
                "high": round(max(prev, c) * 1.015, 2),
                "low": round(min(prev, c) * 0.985, 2),
                "close": round(c, 2),
                "volume": round(vol_hands, 1),
                "amount": round(amt_yuan, 2),
                "pct_chg": round((c / prev - 1.0) * 100.0, 2) if i > 0 else 0.0,
                "turnover_pct": 2.5,
            }
        )
    return pd.DataFrame(rows)


def test_official_a_share_lot_rules_by_board():
    assert lot_rules_for_code("688981", "stock") == (200, 1)  # 科创板: 200起、1股递增
    assert lot_rules_for_code("689009", "stock") == (200, 1)
    assert lot_rules_for_code("920001", "stock") == (100, 1)  # 北交所: 100起、1股递增
    assert lot_rules_for_code("830799", "stock") == (100, 1)
    assert lot_rules_for_code("300308", "stock") == (100, 100)  # 创业板: 100起、100递增
    assert lot_rules_for_code("600519", "stock") == (100, 100)  # 主板: 100起、100递增
    assert lot_rules_for_code("515880", "etf") == (100, 100)  # ETF: 100起、100递增


def test_corr_and_asymmetric_beta_flags_down_heavy_laggard():
    rng = np.random.default_rng(42)
    r_target = rng.normal(0.0, 0.03, size=140)
    # Candidate rises 0.5x on target up days, falls 1.2x on target down days -> clear "跌多涨少"!
    r_lag = np.where(r_target > 0, r_target * 0.50, r_target * 1.20) + rng.normal(0.0, 0.002, size=140)

    df_t = _make_series_df(r_target, start_price=500.0)
    df_c = _make_series_df(r_lag, start_price=30.0)
    stats = compute_corr_and_asymmetric_beta(df_t, df_c, min_overlap=120)
    assert stats is not None
    assert stats["corr60"] >= 0.90
    assert stats["corr120"] >= 0.90
    assert stats["up_beta"] is not None and 0.40 <= stats["up_beta"] <= 0.60
    assert stats["down_beta"] is not None and 1.10 <= stats["down_beta"] <= 1.30
    assert stats["beta_flag"] == "跌多涨少"


def test_match_sector_etfs_excludes_money_market_qdii_and_broad_indices():
    etf_pool = [
        {"code": "511880", "name": "银华日利ETF", "amount_yi": 300.0},
        {"code": "513310", "name": "中韩半导体ETF", "amount_yi": 200.0},
        {"code": "510300", "name": "沪深300ETF华泰柏瑞", "amount_yi": 130.0},
        {"code": "515880", "name": "通信ETF", "amount_yi": 15.0},
        {"code": "159507", "name": "通信设备ETF", "amount_yi": 4.2},
        {"code": "515050", "name": "5GETF", "amount_yi": 6.5},
        {"code": "512480", "name": "半导体ETF", "amount_yi": 25.0},
    ]
    matched = match_sector_etfs(["通信", "通信设备"], ["光通信模块", "CPO概念"], etf_pool)
    codes = [m[0]["code"] for m in matched]
    assert "515880" in codes
    assert "159507" in codes
    assert "515050" in codes
    assert "511880" not in codes
    assert "513310" not in codes
    assert "510300" not in codes
    assert "512480" not in codes


def test_api_substitutes_filters_st_illiquid_uncorrelated_and_runs_risk_engine(tmp_path: Path):
    rng = np.random.default_rng(7)
    r_target = rng.normal(0.001, 0.03, size=150)
    # 1. Strong correlated lower-cost stock (corr60 & corr120 > 0.85, liquid 6亿)
    r_good = r_target * 0.85 + rng.normal(0.0, 0.008, size=150)
    # 2. Correlated sector ETF (corr60 & corr120 > 0.80, liquid 12亿, 1 lot = ~150元)
    r_etf = r_target * 0.60 + rng.normal(0.0, 0.009, size=150)
    # 3. Correlated ONLY on last 60d, uncorrelated on first 90d -> MUST fail corr120 >= 0.65!
    r_half = np.concatenate([rng.normal(0.0, 0.03, size=90), r_target[90:] * 0.95])
    # 4. Illiquid stock (0.3亿 < 1亿) -> MUST be rejected!
    r_illiq = r_target * 0.95 + rng.normal(0.0, 0.003, size=150)

    dfs = {
        "300308": _make_series_df(r_target, start_price=500.0, avg_amt_yi=200.0),
        "600487": _make_series_df(r_good, start_price=40.0, avg_amt_yi=6.0),
        "515880": _make_series_df(r_etf, start_price=1.5, avg_amt_yi=12.0),
        "002999": _make_series_df(r_half, start_price=25.0, avg_amt_yi=5.0),
        "300999": _make_series_df(r_illiq, start_price=15.0, avg_amt_yi=0.3),
    }

    class _SubStubClient:
        def resolve_ticker(self, user_input: str):
            return "300308", "中际旭创"

        def fetch_quote(self, code: str, as_of_date: str | None = None):
            return QuoteSnapshot(code=code, name=code, price=500.0)

        def fetch_market_breadth_snapshot(self):
            return {"advancing": 2600, "declining": 2100, "flat": 100, "total_amount_yi": 12000.0, "index_amounts_yi": {}}

        def fetch_daily_kline(self, code: str, as_of_date: str | None = None, years: int = 2, **kwargs):
            if kwargs.get("is_index"):
                return _make_series_df(np.full(150, 0.001), start_price=3800.0, avg_amt_yi=3000.0), False
            return dfs[code].copy(), False

        def fetch_stock_boards(self, code: str):
            return (
                [{"code": "BK1215", "name": "通信"}, {"code": "BK0448", "name": "通信设备"}],
                [{"code": "BK1128", "name": "CPO概念"}],
            )

        def fetch_board_members_lite(self, board_code: str, limit: int = 100):
            return [
                {"code": "300308", "name": "中际旭创", "price": 500.0, "amount_yi": 200.0},
                {"code": "600487", "name": "亨通光电", "price": 40.0, "amount_yi": 6.0},
                {"code": "002999", "name": "半程相关股", "price": 25.0, "amount_yi": 5.0},
                {"code": "300999", "name": "低流动性股", "price": 15.0, "amount_yi": 0.5},
                {"code": "000888", "name": "*ST通信", "price": 8.0, "amount_yi": 3.0},
            ]

        def fetch_liquid_sector_etfs(self, max_pages: int = 3):
            return [{"code": "515880", "name": "通信ETF", "price": 1.5, "amount_yi": 12.0}]

    cfg = AppConfig(cache_db_path=tmp_path / "c.sqlite3", journal_db_path=tmp_path / "j.sqlite3")
    app = create_app(config=cfg, data_client=_SubStubClient(), journal=PaperTradeJournal(cfg.journal_db_path))  # type: ignore[arg-type]
    tc = TestClient(app)

    r = tc.get("/api/substitutes?ticker=300308")
    assert r.status_code == 200
    body = r.json()
    assert body["code"] == "300308"
    assert body["target_min_lot_shares"] == 100
    assert body["target_lot_step_shares"] == 100

    codes = [it["code"] for it in body["items"]]
    assert "600487" in codes
    assert "515880" in codes
    assert "000888" not in codes  # ST excluded
    assert "300999" not in codes  # <1亿 excluded
    assert "002999" not in codes  # corr120 < 0.65 excluded

    # Sorted by corr120 descending and every candidate has full risk-engine fields
    corrs = [it["corr120"] for it in body["items"]]
    assert corrs == sorted(corrs, reverse=True)
    for it in body["items"]:
        assert it["corr60"] >= 0.65 and it["corr120"] >= 0.65
        assert it["stop_price"] is not None
        assert it["max_position_pct"] is not None
        assert len(it["sources"]) >= 1

    # Strict no-recommendation and no-emoji invariants
    raw_txt = r.text
    assert "推荐" not in raw_txt
    emoji_re = re.compile(r"[\U0001F000-\U0001FAFF\u2300-\u23FF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]")
    assert not emoji_re.search(raw_txt)


def test_avg_amount_20d_never_multiplies_hfq_price_by_volume():
    # Simulate an hfq dataframe with inflated close (1500.0) and NO native `amount` column
    df_hfq_no_amt = pd.DataFrame(
        {
            "date": [f"2026-01-{d:02d}" for d in range(1, 21)],
            "close": [1500.0] * 20,
            "volume": [10000.0] * 20,  # if multiplied by hfq close, would falsely look like 15 亿元!
        }
    )
    assert _avg_amount_20d_yi(df_hfq_no_amt) == 0.0

    # With a qfq dataframe (real price 50.0, vol 10000 hands -> 50 * 10000 * 100 = 0.5 亿元), fallback works safely
    df_qfq_no_amt = pd.DataFrame(
        {
            "date": [f"2026-01-{d:02d}" for d in range(1, 21)],
            "close": [50.0] * 20,
            "volume": [10000.0] * 20,
        }
    )
    assert _avg_amount_20d_yi(df_hfq_no_amt, qfq_df=df_qfq_no_amt) == 0.5

    # Native `amount` always wins
    df_hfq_with_amt = df_hfq_no_amt.copy()
    df_hfq_with_amt["amount"] = [2.35e8] * 20
    assert _avg_amount_20d_yi(df_hfq_with_amt, qfq_df=df_qfq_no_amt) == 2.35


def test_deduplicate_sector_etfs_keeps_highest_turnover_and_caps_at_three():
    rng = np.random.default_rng(123)
    base = rng.normal(0.001, 0.02, size=140)
    # Cluster 1: 3 near-identical semiconductor ETFs (pairwise corr > 0.99), different 20d avg turnover
    e1 = _make_series_df(base + rng.normal(0.0, 0.0005, size=140), start_price=1.2, avg_amt_yi=3.0)
    e2 = _make_series_df(base + rng.normal(0.0, 0.0005, size=140), start_price=1.5, avg_amt_yi=18.0)  # most liquid!
    e3 = _make_series_df(base + rng.normal(0.0, 0.0005, size=140), start_price=0.9, avg_amt_yi=7.0)
    # Distinct clusters 2, 3, 4 (independent noise so pairwise corr < 0.90)
    e4 = _make_series_df(rng.normal(0.001, 0.02, size=140), start_price=1.1, avg_amt_yi=5.0)
    e5 = _make_series_df(rng.normal(0.001, 0.02, size=140), start_price=1.3, avg_amt_yi=4.0)
    e6 = _make_series_df(rng.normal(0.001, 0.02, size=140), start_price=1.4, avg_amt_yi=2.0)

    def _cand(code: str, corr120: float, amt: float) -> SubstituteCandidate:
        return SubstituteCandidate(
            code=code,
            name=f"ETF{code}",
            asset_type="etf",
            board_name="行业ETF",
            board_limit_pct=10,
            sources=["行业ETF:半导体"],
            price=1.2,
            change_pct=0.5,
            avg_amount_20d_yi=amt,
            min_lot_shares=100,
            lot_step_shares=100,
            min_lot_cost_yuan=120.0,
            overlap_days=140,
            corr60=corr120,
            corr120=corr120,
            structure_verdict="pullback",
            structure_label="回踩支撑",
            overall_light="green",
        )

    items = [
        _cand("512481", 0.89, 3.0),
        _cand("512480", 0.88, 18.0),  # highest liquidity in cluster 1 -> MUST be kept!
        _cand("512482", 0.90, 7.0),
        _cand("159801", 0.86, 5.0),
        _cand("159802", 0.84, 4.0),
        _cand("159803", 0.78, 2.0),  # 4th unique cluster -> dropped by max_etfs=3 cap!
    ]
    hfq_map = {
        "512481": e1,
        "512480": e2,
        "512482": e3,
        "159801": e4,
        "159802": e5,
        "159803": e6,
    }
    dedup = deduplicate_sector_etfs(items, hfq_map, dup_corr_threshold=0.97, max_etfs=3)
    codes = [x.code for x in dedup]
    assert codes == ["512480", "159801", "159802"]


def test_compute_cache_ttl_is_market_aware():
    # Historical date -> 24h
    assert _compute_cache_ttl(True) == 86400
    # Intraday Wednesday 10:30 Beijing time -> 10m (600s)
    intraday = datetime(2026, 11, 25, 10, 30, tzinfo=MARKET_TZ)
    assert _compute_cache_ttl(False, now=intraday) == 600
    # After close Wednesday 16:00 -> valid until Thursday 09:15 (17h15m = 62100s)
    after_close = datetime(2026, 11, 25, 16, 0, tzinfo=MARKET_TZ)
    assert _compute_cache_ttl(False, now=after_close) == 17 * 3600 + 15 * 60
    # Friday 16:00 -> valid until Monday 09:15 (65h15m = 234900s)
    fri_close = datetime(2026, 11, 27, 16, 0, tzinfo=MARKET_TZ)
    assert _compute_cache_ttl(False, now=fri_close) == (65 * 3600 + 15 * 60)


def test_batch55_review_fixes_zero_intraday_7th_concept_failures_replay_and_cache(tmp_path: Path):
    rng = np.random.default_rng(99)
    r_target = rng.normal(0.001, 0.03, size=150)
    r_cpo7 = r_target * 0.90 + rng.normal(0.0, 0.005, size=150)
    r_etf = r_target * 0.75 + rng.normal(0.0, 0.006, size=150)

    dfs = {
        "300308": _make_series_df(r_target, start_price=500.0, avg_amt_yi=120.0, start="2026-02-01"),
        "300502": _make_series_df(r_cpo7, start_price=120.0, avg_amt_yi=40.0, start="2026-02-01"),
        "515880": _make_series_df(r_etf, start_price=1.5, avg_amt_yi=10.0, start="2026-02-01"),
    }
    cache = SqliteTTLCache(tmp_path / "sub_cache.sqlite3")
    fetch_calls = {"count": 0}

    class _Batch55StubClient:
        def __init__(self):
            self.cache = cache

        def resolve_ticker(self, user_input: str):
            return "300308", "中际旭创"

        def fetch_quote(self, code: str, as_of_date: str | None = None):
            return QuoteSnapshot(code=code, name=code, price=500.0)

        def fetch_market_breadth_snapshot(self):
            return {"advancing": 2500, "declining": 2200, "flat": 100, "total_amount_yi": 11000.0, "index_amounts_yi": {}}

        def fetch_daily_kline(self, code: str, as_of_date: str | None = None, years: int = 2, **kwargs):
            fetch_calls["count"] += 1
            if kwargs.get("is_index"):
                return _make_series_df(np.full(150, 0.001), start_price=3800.0, avg_amt_yi=3000.0, start="2026-02-01"), False
            if code == "300394":
                raise RuntimeError("simulated upstream 502")
            return dfs[code].copy(), False

        def fetch_stock_boards(self, code: str):
            # 7 precise concept boards; CPO概念 is 7th (index 6) -> MUST NOT be truncated!
            concepts = [
                {"code": f"BK100{i}", "name": f"概念{i}"} for i in range(1, 7)
            ] + [{"code": "BK1128", "name": "CPO概念"}]
            return ([{"code": "BK0448", "name": "通信设备"}], concepts)

        def fetch_board_members_lite(self, board_code: str, limit: int = 100):
            # Simulate 9:35 AM early session: intraday amount_yi = 0.0!
            if board_code == "BK1128":
                return [
                    {"code": "300502", "name": "新易盛", "price": 120.0, "amount_yi": 0.0},
                    {"code": "300394", "name": "天孚通信", "price": 90.0, "amount_yi": 0.0},  # will fail fetch
                ]
            return []

        def fetch_liquid_sector_etfs(self, max_pages: int = 4):
            return [{"code": "515880", "name": "通信ETF", "price": 1.5, "amount_yi": 0.0}]

    cfg = AppConfig(cache_db_path=tmp_path / "c.sqlite3", journal_db_path=tmp_path / "j.sqlite3")
    app = create_app(config=cfg, data_client=_Batch55StubClient(), journal=PaperTradeJournal(cfg.journal_db_path))  # type: ignore[arg-type]
    tc = TestClient(app)

    # Historical replay date -> verifies survivorship warning, 7th concept board, zero intraday amount, failure reporting
    r1 = tc.get("/api/substitutes?ticker=300308&as_of_date=2026-08-20")
    assert r1.status_code == 200
    body1 = r1.json()
    codes1 = [it["code"] for it in body1["items"]]
    assert "300502" in codes1  # from 7th concept board (CPO概念) with 0.0 intraday amount!
    assert "515880" in codes1  # ETF with 0.0 intraday amount!
    assert body1["candidates_failed"] == 1
    assert any("因行情获取失败未评估" in w for w in body1["data_warnings"])
    assert any("幸存者偏差" in w for w in body1["data_warnings"])

    # Second call with different sort_by MUST hit response cache (0 extra fetch_daily_kline calls!)
    calls_after_first = fetch_calls["count"]
    r2 = tc.get("/api/substitutes?ticker=300308&as_of_date=2026-08-20&sort_by=min_lot_cost")
    assert r2.status_code == 200
    assert fetch_calls["count"] == calls_after_first
    assert r2.json()["items"][0]["code"] == "515880"  # cheapest lot first!


def test_substitutes_does_not_cache_empty_scan_during_upstream_outage(tmp_path: Path):
    rng = np.random.default_rng(11)
    df_t = _make_series_df(rng.normal(0.0, 0.02, size=150), start_price=100.0, avg_amt_yi=20.0)
    cache = SqliteTTLCache(tmp_path / "outage_cache.sqlite3")

    class _OutageStubClient:
        def __init__(self):
            self.cache = cache

        def resolve_ticker(self, user_input: str):
            return "300308", "中际旭创"

        def fetch_quote(self, code: str, as_of_date: str | None = None):
            return QuoteSnapshot(code=code, name=code, price=100.0)

        def fetch_market_breadth_snapshot(self):
            return {"advancing": 2500, "declining": 2200, "flat": 100, "total_amount_yi": 11000.0, "index_amounts_yi": {}}

        def fetch_daily_kline(self, code: str, as_of_date: str | None = None, years: int = 2, **kwargs):
            return df_t.copy(), False

        def fetch_stock_boards(self, code: str):
            return ([{"code": "BK0448", "name": "通信设备"}], [])

        def fetch_board_members_lite(self, board_code: str, limit: int = 100):
            return []  # simulates upstream 502 outage!

        def fetch_liquid_sector_etfs(self, max_pages: int = 4):
            return []

    cfg = AppConfig(cache_db_path=tmp_path / "c.sqlite3", journal_db_path=tmp_path / "j.sqlite3")
    app = create_app(config=cfg, data_client=_OutageStubClient(), journal=PaperTradeJournal(cfg.journal_db_path))  # type: ignore[arg-type]
    tc = TestClient(app)

    r = tc.get("/api/substitutes?ticker=300308")
    assert r.status_code == 200
    assert r.json()["candidates_scanned"] == 0
    # Must NOT have poisoned the cache key!
    assert cache.get("substitutes_v2:300308:latest") is None


def test_substitutes_distinguishes_push2_upstream_502_from_empty_pool(tmp_path: Path):
    rng = np.random.default_rng(17)
    df_t = _make_series_df(rng.normal(0.0, 0.02, size=150), start_price=100.0, avg_amt_yi=20.0)
    cache = SqliteTTLCache(tmp_path / "push2_502_cache.sqlite3")

    class _Push2OutageStub:
        def __init__(self):
            self.cache = cache
            self.last_push2_clist_error = "push2 clist 不可用: 502 Server Error: Bad Gateway"

        def resolve_ticker(self, user_input: str):
            return "300308", "中际旭创"

        def fetch_quote(self, code: str, as_of_date: str | None = None):
            return QuoteSnapshot(code=code, name=code, price=100.0)

        def fetch_market_breadth_snapshot(self):
            return {"advancing": 2500, "declining": 2200, "flat": 100, "total_amount_yi": 11000.0, "index_amounts_yi": {}}

        def fetch_daily_kline(self, code: str, as_of_date: str | None = None, years: int = 2, **kwargs):
            return df_t.copy(), False

        def fetch_stock_boards(self, code: str):
            return ([{"code": "BK0448", "name": "通信设备"}], [])

        def fetch_board_members_lite(self, board_code: str, limit: int = 100):
            return []

        def fetch_liquid_sector_etfs(self, max_pages: int = 4):
            return []

    cfg = AppConfig(cache_db_path=tmp_path / "c.sqlite3", journal_db_path=tmp_path / "j.sqlite3")
    app = create_app(config=cfg, data_client=_Push2OutageStub(), journal=PaperTradeJournal(cfg.journal_db_path))  # type: ignore[arg-type]
    tc = TestClient(app)

    r = tc.get("/api/substitutes?ticker=300308")
    assert r.status_code == 200
    body = r.json()
    assert body["upstream_failed"] is True
    assert body["upstream_error"] and "502" in body["upstream_error"]
    assert any("push2 暂不可用（502）" in w for w in body["data_warnings"])
    assert not any("候选池为空" in w for w in body["data_warnings"])
    assert cache.get("substitutes_v2:300308:latest") is None


def test_radar_reports_upstream_failed_on_push2_502_and_sina_fallback(tmp_path: Path):
    from renovate.analytics.radar import build_fund_flow_radar

    class _RadarFallbackStub:
        last_push2_clist_error = "push2 clist 不可用: 502 Server Error: Bad Gateway"

        def fetch_sse_etf_shares_by_date(self, stat_date: str):
            return {}

        def fetch_szse_etf_share_latest(self, code: str):
            return None, None, []

        def fetch_etf_quotes_and_flows(self, codes: list[str]):
            return {}

        def fetch_board_fund_flows(self, board_fs: str, max_pages: int = 4):
            if board_fs == "b:BK0500":
                return [
                    {
                        "code": "600519",
                        "name": "贵州茅台",
                        "price": 1465.5,
                        "change_pct": 0.5,
                        "amount_yi": 50.0,
                        "turnover_pct": 0.3,
                        "volume_ratio": None,
                        "float_mcap_yi": 18000.0,
                        "main_net_inflow_1d_yi": None,
                        "main_net_inflow_5d_yi": None,
                        "source": "sina_fallback",
                    },
                    {
                        "code": "300308",
                        "name": "中际旭创",
                        "price": 532.19,
                        "change_pct": 3.11,
                        "amount_yi": 349.94,
                        "turnover_pct": 6.14,
                        "volume_ratio": None,
                        "float_mcap_yi": 5907.0,
                        "main_net_inflow_1d_yi": None,
                        "main_net_inflow_5d_yi": None,
                        "source": "sina_fallback",
                    },
                    {
                        "code": "601318",
                        "name": "中国平安",
                        "price": 55.0,
                        "change_pct": 1.2,
                        "amount_yi": 120.0,
                        "turnover_pct": 1.1,
                        "volume_ratio": None,
                        "float_mcap_yi": 6000.0,
                        "main_net_inflow_1d_yi": None,
                        "main_net_inflow_5d_yi": None,
                        "source": "sina_fallback",
                    },
                ]
            return []

    for sort_mode in ("net_inflow_5d", "net_inflow_1d", "inflow_ratio_5d", "quiet_accumulation"):
        resp = build_fund_flow_radar(_RadarFallbackStub(), universe="csi300", sort_by=sort_mode, include_late_volume=False)  # type: ignore[arg-type]
        assert resp.upstream_failed is True
        assert resp.heavyweight_total_scanned == 3
        # Strictly sorted by amount_yi descending when fund-flow fields are unavailable
        assert [it.code for it in resp.heavyweight_flows] == ["300308", "601318", "600519"]
        # No invented volume_ratio (must be None) and is_quiet_consolidation must be False
        assert all(it.volume_ratio is None for it in resp.heavyweight_flows)
        assert all(it.main_net_inflow_5d_yi is None and it.main_net_inflow_1d_yi is None for it in resp.heavyweight_flows)
        assert all(it.is_quiet_consolidation is False for it in resp.heavyweight_flows)
        assert any("新浪行情" in w and "量比" in w and "按成交额降序" in w for w in resp.data_warnings)
