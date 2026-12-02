"""Unit & API tests for Batch 7 portfolio risk & correlation check (`/api/portfolio-risk`)."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from renovate.analytics.portfolio_risk import (
    compute_portfolio_corr_matrix,
    find_corr_clusters,
    parse_portfolio_codes,
)
from renovate.api.app import create_app
from renovate.config import AppConfig
from renovate.data.cache import SqliteTTLCache
from renovate.data.models import QuoteSnapshot
from renovate.storage.journal import PaperTradeJournal


def _make_df(rets: np.ndarray, start_price: float = 100.0, end_date: str = "2026-11-30") -> pd.DataFrame:
    dates = pd.bdate_range(end=end_date, periods=len(rets) + 1)
    closes = [start_price]
    for r in rets:
        closes.append(max(1.0, closes[-1] * (1.0 + float(r))))
    rows = []
    for i, c in enumerate(closes):
        prev = closes[i - 1] if i > 0 else c
        amt = 5e8
        vol = amt / max(c * 100.0, 1.0)
        rows.append(
            {
                "date": dates[i].strftime("%Y-%m-%d"),
                "open": round(prev, 2),
                "high": round(max(prev, c) * 1.015, 2),
                "low": round(min(prev, c) * 0.985, 2),
                "close": round(c, 2),
                "volume": round(vol, 1),
                "amount": amt,
                "pct_chg": round((c / prev - 1.0) * 100.0, 2) if i > 0 else 0.0,
                "turnover_pct": 2.0,
            }
        )
    return pd.DataFrame(rows)


def test_parse_portfolio_codes_deduplicates_and_enforces_20_limit():
    assert parse_portfolio_codes("300308, sh600519, 300308.SZ, 515880") == ["300308", "600519", "515880"]
    too_many = ",".join(f"600{i:03d}" for i in range(21))
    try:
        parse_portfolio_codes(too_many)
        assert False, "Expected >20 codes to raise ValueError"
    except ValueError as exc:
        assert "20" in str(exc)


def test_corr_matrix_symmetry_diagonal_and_new_stock_insufficient_overlap():
    rng = np.random.default_rng(7)
    base = rng.normal(0.001, 0.025, size=140)
    r_b = base * 0.90 + rng.normal(0.0, 0.006, size=140)
    r_c = rng.normal(0.0, 0.02, size=140)  # independent
    r_new = base[-35:] * 0.95  # newly listed: only 35 return days (< 60)!

    hfq = {
        "300308": _make_df(base, start_price=500.0),
        "300502": _make_df(r_b, start_price=120.0),
        "600519": _make_df(r_c, start_price=1450.0),
        "301999": _make_df(r_new, start_price=30.0),
    }
    ok_map = {k: True for k in hfq}
    codes = list(hfq.keys())
    cm = compute_portfolio_corr_matrix(codes, hfq, ok_map, min_overlap=60)

    n = len(codes)
    for i in range(n):
        # Diagonal is 1.0 for every valid item
        assert cm.corr120[i][i] == 1.0
        assert cm.corr60[i][i] == 1.0
        for j in range(n):
            assert cm.corr120[i][j] == cm.corr120[j][i]
            assert cm.corr60[i][j] == cm.corr60[j][i]
            assert cm.overlap_days[i][j] == cm.overlap_days[j][i]

    # 300308 & 300502 strongly correlated
    assert cm.corr120[0][1] is not None and cm.corr120[0][1] >= 0.85
    # New stock 301999 (< 60 overlapping days) MUST return None + explicit reason!
    assert cm.corr120[0][3] is None
    assert cm.corr60[0][3] is None
    assert cm.overlap_days[0][3] == 35
    assert "300308|301999" in cm.pair_notes
    assert "不足 60 天" in cm.pair_notes["300308|301999"]


def test_find_corr_clusters_transitive_connected_component():
    # A-B = 0.80 (>=0.70), B-C = 0.75 (>=0.70), A-C = 0.60 (<0.70) -> ALL THREE must merge into ONE cluster!
    codes = ["A", "B", "C", "D"]
    names = {"A": "甲", "B": "乙", "C": "丙", "D": "丁"}
    corr120 = [
        [1.0, 0.80, 0.60, 0.10],
        [0.80, 1.0, 0.75, 0.15],
        [0.60, 0.75, 1.0, 0.05],
        [0.10, 0.15, 0.05, 1.0],
    ]
    clusters = find_corr_clusters(codes, names, corr120, threshold=0.70)
    assert len(clusters) == 1
    assert clusters[0].members == ["A", "B", "C"]
    assert clusters[0].member_names == ["甲", "乙", "丙"]
    assert clusters[0].avg_corr == round((0.80 + 0.75 + 0.60) / 3.0, 3)
    assert clusters[0].min_corr == 0.60
    assert clusters[0].max_corr == 0.80


def test_api_portfolio_risk_supports_etf_isolates_failure_and_caches_order_invariantly(tmp_path: Path):
    rng = np.random.default_rng(101)
    base = rng.normal(0.001, 0.028, size=150)
    r_peer = base * 0.92 + rng.normal(0.0, 0.005, size=150)
    r_etf = base * 0.85 + rng.normal(0.0, 0.006, size=150)
    r_indep = rng.normal(0.0, 0.015, size=150)

    dfs = {
        "300308": _make_df(base, start_price=530.0),
        "300502": _make_df(r_peer, start_price=120.0),
        "515880": _make_df(r_etf, start_price=1.5),
        "600519": _make_df(r_indep, start_price=1465.0),
    }
    names = {
        "300308": "中际旭创",
        "300502": "新易盛",
        "515880": "通信ETF国泰",
        "600519": "贵州茅台",
        "000999": "故障测试股",
    }
    cache = SqliteTTLCache(tmp_path / "pf_cache.sqlite3")
    kline_calls = {"n": 0}

    class _PfStubClient:
        def __init__(self):
            self.cache = cache

        def resolve_ticker(self, user_input: str):
            return user_input, names.get(user_input, user_input)

        def fetch_quote(self, code: str, as_of_date: str | None = None):
            return QuoteSnapshot(code=code, name=names.get(code, code), price=100.0)

        def fetch_market_breadth_snapshot(self):
            return {"advancing": 2600, "declining": 2100, "flat": 100, "total_amount_yi": 12000.0, "index_amounts_yi": {}}

        def fetch_daily_kline(self, code: str, as_of_date: str | None = None, years: int = 2, **kwargs):
            kline_calls["n"] += 1
            if kwargs.get("is_index"):
                return _make_df(np.full(150, 0.001), start_price=3800.0), False
            if code == "000999":
                raise RuntimeError("simulated fetch error")
            return dfs[code].copy(), False

        def fetch_stock_boards(self, code: str):
            if code in ("300308", "300502"):
                return ([{"code": "BK1215", "name": "通信"}, {"code": "BK0448", "name": "通信设备"}], [])
            if code == "600519":
                return ([{"code": "BK0438", "name": "食品饮料"}, {"code": "BK0896", "name": "白酒"}], [])
            return ([], [])

    cfg = AppConfig(cache_db_path=tmp_path / "c.sqlite3", journal_db_path=tmp_path / "j.sqlite3")
    app = create_app(config=cfg, data_client=_PfStubClient(), journal=PaperTradeJournal(cfg.journal_db_path))  # type: ignore[arg-type]
    tc = TestClient(app)

    # 1. Mixed stocks + ETF + 1 failing code -> failing code isolated, others succeed!
    r1 = tc.get("/api/portfolio-risk?codes=300308,300502,515880,600519,000999")
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["upstream_failed"] is False
    by_code = {it["code"]: it for it in b1["items"]}

    # Verify ETF fields
    etf = by_code["515880"]
    assert etf["data_ok"] is True
    assert etf["asset_type"] == "etf"
    assert etf["board_name"] == "ETF"
    assert etf["board_limit_pct"] == 10
    assert etf["gap_limit_down_loss_pct"] == 10.0
    assert etf["industry_name"] == "通信ETF"
    assert etf["min_lot_shares"] == 100 and etf["lot_step_shares"] == 100
    assert etf["stop_price"] is not None and etf["effective_risk_dist_pct"] is not None

    # Verify ChiNext stock fields
    s308 = by_code["300308"]
    assert s308["data_ok"] is True
    assert s308["board_limit_pct"] == 20
    assert s308["gap_limit_down_loss_pct"] == 20.0
    assert s308["industry_name"] == "通信设备"
    assert s308["empirical_worst_slippage_pct"] is not None
    assert s308["atr14_pct"] is not None

    # Verify single failing code isolated without breaking rest
    bad_item = by_code["000999"]
    assert bad_item["data_ok"] is False
    assert bad_item["error_reason"] and "simulated fetch error" in bad_item["error_reason"]
    assert any("000999" in w for w in b1["warnings"])

    # Verify correlated cluster {300308, 300502, 515880} excludes independent 600519 & failed 000999
    assert len(b1["clusters"]) == 1
    assert set(b1["clusters"][0]["members"]) == {"300308", "300502", "515880"}
    assert b1["clusters"][0]["avg_corr"] >= 0.75

    # Strict wording & zero-emoji invariants
    raw = r1.text
    assert "推荐" not in raw and "建议减仓" not in raw
    emoji_re = re.compile(r"[\U0001F000-\U0001FAFF\u2300-\u23FF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]")
    assert not emoji_re.search(raw)

    # 2. All-success code set in DIFFERENT order MUST hit cache (0 extra fetch_daily_kline calls!) and return reordered!
    r_ok1 = tc.get("/api/portfolio-risk?codes=300308,300502,515880,600519")
    assert r_ok1.status_code == 200
    calls_before = kline_calls["n"]
    r2 = tc.get("/api/portfolio-risk?codes=600519,515880,300308,300502")
    assert r2.status_code == 200
    assert kline_calls["n"] == calls_before
    b2 = r2.json()
    assert b2["codes"] == ["600519", "515880", "300308", "300502"]
    assert [it["code"] for it in b2["items"]] == b2["codes"]
    assert b2["corr_matrix"]["codes"] == b2["codes"]
    assert b2["corr_matrix"]["corr120"][0][0] == 1.0

    # 3. Historical replay includes survivorship-bias warning
    r_hist = tc.get("/api/portfolio-risk?codes=300308,600519&as_of_date=2026-09-15")
    assert r_hist.status_code == 200
    assert r_hist.json()["is_historical"] is True
    assert any("幸存者偏差" in w for w in r_hist.json()["warnings"])

    # 4. >20 codes rejected cleanly with HTTP 400
    r_too_many = tc.get("/api/portfolio-risk?codes=" + ",".join(f"600{i:03d}" for i in range(21)))
    assert r_too_many.status_code == 400
