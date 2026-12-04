"""Unit & API tests for Batch 9: Watchlist Persistence, After-Close Scheduler & Daily Diff."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from renovate.analytics.scheduler import WatchlistScheduler, compute_next_run_at
from renovate.analytics.watchlist_diff import compute_watchlist_diff
from renovate.api.app import create_app
from renovate.config import MARKET_TZ, AppConfig
from renovate.data.cache import SqliteTTLCache
from renovate.data.models import (
    QuoteSnapshot,
    StockExtras,
    WatchlistScanItem,
    WatchlistScanResponse,
    WatchlistWarningBrief,
)
from renovate.storage.journal import PaperTradeJournal
from renovate.storage.watchlist_store import WatchlistStore, validate_schedule_time


def _make_ohlcv(rets: np.ndarray, start_price: float = 100.0, end_date: str = "2026-12-02") -> pd.DataFrame:
    dates = pd.bdate_range(end=end_date, periods=len(rets) + 1)
    closes = [start_price]
    for r in rets:
        closes.append(max(0.2, closes[-1] * (1.0 + float(r))))
    rows = []
    for i, c in enumerate(closes):
        prev = closes[i - 1] if i > 0 else c
        amt = 5e8
        vol = amt / max(c * 100.0, 1.0)
        rows.append(
            {
                "date": dates[i].strftime("%Y-%m-%d"),
                "open": round(prev, 3 if start_price < 10 else 2),
                "high": round(max(prev, c) * 1.012, 3 if start_price < 10 else 2),
                "low": round(min(prev, c) * 0.988, 3 if start_price < 10 else 2),
                "close": round(c, 3 if start_price < 10 else 2),
                "volume": round(vol, 1),
                "amount": amt,
                "pct_chg": round((c / prev - 1.0) * 100.0, 2) if i > 0 else 0.0,
                "turnover_pct": 2.0,
            }
        )
    return pd.DataFrame(rows)


def _sample_scan(
    as_of_date: str,
    items: list[WatchlistScanItem],
    regime: str = "caution",
    regime_label: str = "震荡中性",
    failed_count: int = 0,
    upstream_failed: bool = False,
) -> WatchlistScanResponse:
    return WatchlistScanResponse(
        as_of_date=as_of_date,
        is_historical=False,
        codes=[it.code for it in items],
        market_weather_regime=regime,
        market_weather_label=regime_label,
        items=items,
        scanned_count=len(items),
        failed_count=failed_count,
        upstream_failed=upstream_failed,
    )


def test_watchlist_store_config_validation_and_snapshot_quality_guard(tmp_path: Path):
    store = WatchlistStore(tmp_path / "wl.sqlite3")

    # Defaults
    cfg0 = store.get_config()
    assert cfg0.codes == []
    assert cfg0.schedule_enabled is True
    assert cfg0.schedule_time == "15:30"

    # Deduplication & normalization
    cfg1 = store.save_config(["sh600519", "300308.SZ", "300308", "515880"], schedule_enabled=True, schedule_time="15:30")
    assert cfg1.codes == ["600519", "300308", "515880"]
    assert cfg1.schedule_time == "15:30"

    # Invalid schedule_time rejected (before 15:05 close or malformed)
    for bad_t in ("14:59", "09:30", "25:00", "abc"):
        try:
            validate_schedule_time(bad_t)
            assert False, f"Expected {bad_t} to fail"
        except ValueError:
            pass

    # >30 codes rejected
    try:
        store.save_config([f"600{i:03d}" for i in range(31)])
        assert False, "Expected >30 codes to raise"
    except ValueError:
        pass

    # Snapshot persistence & quality guard
    it_ok = WatchlistScanItem(code="300308", name="中际旭创", overall_light="yellow", price=500.0, data_ok=True)
    it_bad = WatchlistScanItem(code="600519", name="贵州茅台", data_ok=False, error_reason="err")
    snap_d1 = _sample_scan("2026-12-01", [it_ok], failed_count=0)
    snap_d2_clean = _sample_scan("2026-12-02", [it_ok], failed_count=0)
    snap_d2_partial = _sample_scan("2026-12-02", [it_ok, it_bad], failed_count=1)
    # Same code set with partial failure must NOT overwrite clean snapshot
    snap_d2_degraded_same_codes = _sample_scan("2026-12-02", [it_ok], failed_count=1)
    snap_upstream_fail = _sample_scan("2026-12-03", [it_bad], failed_count=1, upstream_failed=True)

    assert store.save_snapshot(snap_d1, source="scheduled") is True
    assert store.save_snapshot(snap_d2_clean, source="scheduled") is True
    assert store.save_snapshot(snap_d2_degraded_same_codes, source="manual_scan") is False
    assert store.save_snapshot(snap_upstream_fail, source="scheduled") is False
    assert store.get_snapshot("2026-12-02").response.failed_count == 0
    assert store.get_previous_snapshot("2026-12-02").as_of_date == "2026-12-01"
    assert store.get_previous_snapshot("2026-12-01") is None
    # Different code set with partial failure (still >=1 ok) can save if needed
    assert store.save_snapshot(snap_d2_partial, source="scheduled") is True
    assert len(store.list_snapshots()) == 2


def test_compute_watchlist_diff_reports_changes_and_excludes_market_veto_noise():
    prev = _sample_scan(
        "2026-12-01",
        [
            WatchlistScanItem(
                code="300308",
                name="中际旭创",
                overall_light="yellow",
                price=500.0,
                stop_price=460.0,
                fin_red_flag_count=0,
                hard_warnings=[],
                data_ok=True,
            ),
            WatchlistScanItem(
                code="600519",
                name="贵州茅台",
                overall_light="red",
                price=1450.0,
                stop_price=1380.0,
                fin_red_flag_count=0,
                hard_warnings=[WatchlistWarningBrief(code="OVERHEAD_TRAP_WALL", severity="red", title="上方厚重套牢墙")],
                data_ok=True,
            ),
            WatchlistScanItem(
                code="510300",
                name="沪深300ETF",
                asset_type="etf",
                overall_light="yellow",
                price=4.10,
                stop_price=3.95,
                hard_warnings=[],
                data_ok=True,
            ),
        ],
        regime="caution",
        regime_label="震荡中性",
    )

    curr = _sample_scan(
        "2026-12-02",
        [
            WatchlistScanItem(
                code="300308",
                name="中际旭创",
                overall_light="red",
                price=455.0,  # Breached prev stop 460.0!
                stop_price=430.0,
                fin_red_flag_count=1,
                hard_warnings=[
                    WatchlistWarningBrief(code="MARKET_BEAR_VETO", severity="yellow", title="大盘弱势破位"),
                    WatchlistWarningBrief(code="HOLDERS_SURGE", severity="red", title="股东户数大幅增加"),
                ],
                data_ok=True,
            ),
            WatchlistScanItem(
                code="600519",
                name="贵州茅台",
                overall_light="yellow",
                price=1480.0,
                stop_price=1400.0,
                fin_red_flag_count=0,
                hard_warnings=[
                    WatchlistWarningBrief(code="MARKET_BEAR_VETO", severity="yellow", title="大盘弱势破位"),
                ],
                data_ok=True,
            ),
            WatchlistScanItem(
                code="510300",
                name="沪深300ETF",
                asset_type="etf",
                overall_light="yellow",
                price=4.08,
                stop_price=3.95,
                hard_warnings=[
                    WatchlistWarningBrief(code="MARKET_BEAR_VETO", severity="yellow", title="大盘弱势破位"),
                ],
                data_ok=True,
            ),
        ],
        regime="bear_veto",
        regime_label="大盘弱势破位",
    )

    # Without previous snapshot
    diff_none = compute_watchlist_diff(curr, None)
    assert diff_none.has_previous is False
    assert diff_none.changes == []

    # With previous snapshot
    diff = compute_watchlist_diff(curr, prev)
    assert diff.has_previous is True
    assert diff.compared_count == 3
    assert diff.market_regime_changed is True
    assert diff.worsened_count == 1
    assert diff.improved_count == 1
    assert diff.new_red_warning_count == 1
    assert diff.breached_prev_stop_count == 1

    # 510300 ONLY gained MARKET_BEAR_VETO -> must NOT appear as per-stock noise!
    change_codes = [c.code for c in diff.changes]
    assert "510300" not in change_codes
    # 300308 sorted first (worsened to red + breached prev stop + new red warning)
    assert change_codes == ["300308", "600519"]
    c308 = diff.changes[0]
    assert c308.light_change == "worsened"
    assert c308.breached_prev_stop is True
    assert c308.fin_red_flag_increased is True
    assert [w.code for w in c308.new_warnings] == ["HOLDERS_SURGE"]

    c519 = diff.changes[1]
    assert c519.light_change == "improved"
    assert [w.code for w in c519.cleared_warnings] == ["OVERHEAD_TRAP_WALL"]

    # Clean natural Chinese summary: zero emojis, zero internal field names, zero recommendations
    joined = "\n".join(diff.summary_lines)
    assert "推荐" not in joined and "extras_partial" not in joined and "data_ok" not in joined
    emoji_re = re.compile(r"[\U0001F000-\U0001FAFF\u2300-\u23FF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]")
    assert not emoji_re.search(joined)


def test_compute_next_run_at_respects_weekdays_and_post_close_cutoff():
    # Mon 14:00 -> Mon 15:30 (even if legacy "15:20" is passed, clamped to 15:30!)
    mon_pre = datetime(2026, 11, 30, 14, 0, tzinfo=MARKET_TZ)
    assert compute_next_run_at(mon_pre, "15:30", already_ran_today=False).strftime("%Y-%m-%d %H:%M") == "2026-11-30 15:30"
    assert compute_next_run_at(mon_pre, "15:20", already_ran_today=False).strftime("%Y-%m-%d %H:%M") == "2026-11-30 15:30"
    # Mon 15:30 -> Tue 15:30
    mon_post = datetime(2026, 11, 30, 15, 30, tzinfo=MARKET_TZ)
    assert compute_next_run_at(mon_post, "15:30", already_ran_today=False).strftime("%Y-%m-%d %H:%M") == "2026-12-01 15:30"
    # Fri 16:00 -> Mon 15:30
    fri_post = datetime(2026, 12, 4, 16, 0, tzinfo=MARKET_TZ)
    assert compute_next_run_at(fri_post, "15:30", already_ran_today=False).strftime("%Y-%m-%d %H:%M") == "2026-12-07 15:30"
    # Sat 10:00 -> Mon 15:30
    sat = datetime(2026, 12, 5, 10, 0, tzinfo=MARKET_TZ)
    assert compute_next_run_at(sat, "15:30", already_ran_today=False).strftime("%Y-%m-%d %H:%M") == "2026-12-07 15:30"


def test_scheduler_after_close_holiday_idempotency_and_single_retry(tmp_path: Path):
    rng = np.random.default_rng(88)
    df308 = _make_ohlcv(rng.normal(0.001, 0.02, size=120), start_price=500.0, end_date="2026-12-02")
    state = {"fail_second": True, "now": datetime(2026, 12, 2, 14, 50, tzinfo=MARKET_TZ)}

    class _SchedClient:
        def __init__(self):
            self.cache = SqliteTTLCache(tmp_path / "sc_cache.sqlite3")

        def _fetch_tencent_batch_quotes(self, codes: list[str]):
            return {c: {"code": c, "name": c} for c in codes}

        def resolve_ticker(self, user_input: str):
            return user_input, user_input

        def fetch_quote(self, code: str, as_of_date: str | None = None):
            return QuoteSnapshot(code=code, name=code, price=100.0)

        def fetch_market_breadth_snapshot(self):
            return {"advancing": 2500, "declining": 2100, "flat": 100, "total_amount_yi": 12000.0, "index_amounts_yi": {}}

        def fetch_daily_kline(self, code: str, as_of_date: str | None = None, years: int = 6, **kwargs):
            if kwargs.get("is_index"):
                return _make_ohlcv(np.full(120, 0.0005), start_price=3800.0, end_date="2026-12-02"), False
            if code == "600519" and state["fail_second"]:
                raise RuntimeError("transient glitch")
            return df308.copy(), False

        def fetch_stock_extras(self, code: str, as_of_date: str | None = None, include_dragon_tiger: bool = True):
            return StockExtras()

        def fetch_financial_summary_lite(self, code: str, as_of_date: str | None = None, max_periods: int = 8):
            return []

    store = WatchlistStore(tmp_path / "sc_wl.sqlite3")
    store.save_config(["300308", "600519"], schedule_enabled=True, schedule_time="15:30")
    sched = WatchlistScheduler(
        client=_SchedClient(),  # type: ignore[arg-type]
        store=store,
        retry_delay_sec=600.0,
        now_fn=lambda: state["now"],
    )

    # 1. Before 15:30 -> do not run
    assert sched.should_run_scheduled() == (False, False)

    # 2. Weekend -> do not run
    state["now"] = datetime(2026, 12, 5, 16, 0, tzinfo=MARKET_TZ)
    assert sched.should_run_scheduled() == (False, False)

    # 3. Weekday 15:35 -> runs, gets partial failure (600519 fails)
    state["now"] = datetime(2026, 12, 2, 15, 35, tzinfo=MARKET_TZ)
    assert sched.should_run_scheduled() == (True, False)
    r1 = sched.run_once(source="scheduled", is_retry=False)
    assert r1 is not None and r1.failed_count == 1
    assert sched.get_status().last_run_status == "partial"

    # 4. Two minutes later (15:37) -> too soon for retry
    state["now"] = datetime(2026, 12, 2, 15, 37, tzinfo=MARKET_TZ)
    assert sched.should_run_scheduled() == (False, False)

    # 5. 11 minutes later (15:46) -> single retry fires; 600519 recovers -> status=ok!
    state["now"] = datetime(2026, 12, 2, 15, 46, tzinfo=MARKET_TZ)
    state["fail_second"] = False
    assert sched.should_run_scheduled() == (True, True)
    r2 = sched.run_once(source="scheduled_retry", is_retry=True)
    assert r2 is not None and r2.failed_count == 0
    assert sched.get_status().last_run_status == "ok"

    # 6. Later same day (16:00) -> already completed, never re-runs!
    state["now"] = datetime(2026, 12, 2, 16, 0, tzinfo=MARKET_TZ)
    assert sched.should_run_scheduled() == (False, False)

    # 7. Weekday holiday (2026-12-03 wall date, but market last bar is still 2026-12-02) -> runs once, then stops!
    state["now"] = datetime(2026, 12, 3, 15, 35, tzinfo=MARKET_TZ)
    assert sched.should_run_scheduled() == (True, False)
    r_hol = sched.run_once(source="scheduled", is_retry=False)
    assert r_hol is not None and r_hol.as_of_date == "2026-12-02"
    state["now"] = datetime(2026, 12, 3, 15, 40, tzinfo=MARKET_TZ)
    assert sched.should_run_scheduled() == (False, False)


def test_api_watchlist_persistence_snapshots_diff_and_run_now_end_to_end(tmp_path: Path):
    rng = np.random.default_rng(31)
    dfs = {
        "300308": _make_ohlcv(rng.normal(0.001, 0.02, size=140), start_price=500.0, end_date="2026-12-02"),
        "515880": _make_ohlcv(rng.normal(0.0005, 0.015, size=140), start_price=0.452, end_date="2026-12-02"),
    }
    names = {"300308": "中际旭创", "515880": "通信ETF国泰"}
    kline_calls = {"n": 0}

    class _ApiStubClient:
        def __init__(self):
            self.cache = SqliteTTLCache(tmp_path / "api_cache.sqlite3")

        def _fetch_tencent_batch_quotes(self, codes: list[str]):
            return {c: {"code": c, "name": names[c]} for c in codes}

        def resolve_ticker(self, user_input: str):
            return user_input, names[user_input]

        def fetch_quote(self, code: str, as_of_date: str | None = None):
            return QuoteSnapshot(code=code, name=names[code], price=float(dfs[code].iloc[-1]["close"]))

        def fetch_market_breadth_snapshot(self):
            return {"advancing": 2600, "declining": 2100, "flat": 100, "total_amount_yi": 12000.0, "index_amounts_yi": {}}

        def fetch_daily_kline(self, code: str, as_of_date: str | None = None, years: int = 6, **kwargs):
            if kwargs.get("is_index"):
                return _make_ohlcv(np.full(140, 0.0005), start_price=3800.0, end_date="2026-12-02"), False
            kline_calls["n"] += 1
            return dfs[code].copy(), False

        def fetch_stock_extras(self, code: str, as_of_date: str | None = None, include_dragon_tiger: bool = True):
            return StockExtras()

        def fetch_financial_summary_lite(self, code: str, as_of_date: str | None = None, max_periods: int = 8):
            return []

    cfg = AppConfig(
        cache_db_path=tmp_path / "c.sqlite3",
        journal_db_path=tmp_path / "j.sqlite3",
        watchlist_db_path=tmp_path / "w.sqlite3",
        enable_scheduler=True,
    )
    wl_store = WatchlistStore(cfg.watchlist_db_path)
    app = create_app(
        config=cfg,
        data_client=_ApiStubClient(),  # type: ignore[arg-type]
        journal=PaperTradeJournal(cfg.journal_db_path),
        watchlist_store=wl_store,
    )

    with TestClient(app) as tc:
        # 1. Empty defaults
        r0 = tc.get("/api/watchlist")
        assert r0.status_code == 200
        assert r0.json()["codes"] == []
        assert r0.json()["schedule_time"] == "15:30"

        # Empty run-now rejected with HTTP 400
        assert tc.post("/api/watchlist/schedule/run-now").status_code == 400

        # Empty latest snapshot returns 200 has_snapshot=False
        rl0 = tc.get("/api/watchlist/snapshots/latest")
        assert rl0.status_code == 200
        assert rl0.json()["has_snapshot"] is False

        # 2. Save watchlist & schedule
        assert tc.put("/api/watchlist", json={"codes": ["300308"], "schedule_time": "10:00"}).status_code == 400
        rp = tc.put("/api/watchlist", json={"codes": ["300308", "515880", "300308"], "schedule_enabled": True, "schedule_time": "15:35"})
        assert rp.status_code == 200
        assert rp.json()["codes"] == ["300308", "515880"]
        assert rp.json()["schedule_time"] == "15:35"

        # Seed a previous trading day's snapshot so latest returns a real cross-day diff
        wl_store.save_snapshot(
            _sample_scan(
                "2026-12-01",
                [
                    WatchlistScanItem(code="300308", name="中际旭创", overall_light="green", price=510.0, stop_price=480.0, data_ok=True),
                    WatchlistScanItem(code="515880", name="通信ETF国泰", asset_type="etf", overall_light="green", price=0.46, stop_price=0.41, data_ok=True),
                ],
            ),
            source="scheduled",
        )

        # 3. Trigger background pre-warm scan via run-now and wait briefly for completion
        rt = tc.post("/api/watchlist/schedule/run-now")
        assert rt.status_code == 200
        assert rt.json()["triggered"] is True
        for _ in range(100):
            st = tc.get("/api/watchlist/schedule/status").json()
            if not st["is_running"] and st["last_run_status"] == "ok":
                break
            time.sleep(0.05)
        st = tc.get("/api/watchlist/schedule/status").json()
        assert st["last_run_status"] == "ok"
        assert st["last_run_scanned"] == 2 and st["last_run_failed"] == 0

        # 4. Snapshots & latest diff
        snaps = tc.get("/api/watchlist/snapshots").json()
        assert [s["as_of_date"] for s in snaps] == ["2026-12-02", "2026-12-01"]

        latest = tc.get("/api/watchlist/snapshots/latest").json()
        assert latest["has_snapshot"] is True
        assert latest["snapshot"]["as_of_date"] == "2026-12-02"
        assert latest["previous_as_of_date"] == "2026-12-01"
        assert latest["diff"]["has_previous"] is True
        assert latest["diff"]["compared_count"] == 2

        by_date = tc.get("/api/watchlist/snapshots/2026-12-01")
        assert by_date.status_code == 200
        assert by_date.json()["snapshot"]["as_of_date"] == "2026-12-01"
        assert tc.get("/api/watchlist/snapshots/2099-01-01").status_code == 404

        # 5. Pre-warm verification: subsequent /api/watchlist-scan hits cache with 0 extra kline fetches!
        calls_before = kline_calls["n"]
        r_warm = tc.get("/api/watchlist-scan?codes=300308,515880")
        assert r_warm.status_code == 200
        assert kline_calls["n"] == calls_before

        # Zero emojis & no internal field names in user-facing responses
        emoji_re = re.compile(r"[\U0001F000-\U0001FAFF\u2300-\u23FF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]")
        assert not emoji_re.search(r_warm.text)
        assert "extras_partial" not in " ".join(r_warm.json().get("warnings", []))


def test_scheduler_morning_catchup_when_prev_day_missing_and_skips_when_present(tmp_path: Path):
    """Weekday 00:00-09:15 must catch up when previous trading day snapshot is missing, and skip when present."""
    rng = np.random.default_rng(95)
    market_date = {"d": "2026-12-02"}
    clock = {"now": datetime(2026, 12, 3, 8, 50, tzinfo=MARKET_TZ)}

    class _MorningClient:
        def __init__(self):
            self.cache = SqliteTTLCache(tmp_path / "m_cache.sqlite3")

        def _fetch_tencent_batch_quotes(self, codes: list[str]):
            return {c: {"code": c, "name": c} for c in codes}

        def resolve_ticker(self, user_input: str):
            return user_input, user_input

        def fetch_quote(self, code: str, as_of_date: str | None = None):
            return QuoteSnapshot(code=code, name=code, price=100.0)

        def fetch_market_breadth_snapshot(self):
            return {"advancing": 2500, "declining": 2100, "flat": 100, "total_amount_yi": 12000.0, "index_amounts_yi": {}}

        def fetch_daily_kline(self, code: str, as_of_date: str | None = None, years: int = 6, **kwargs):
            end_d = market_date["d"]
            if kwargs.get("is_index"):
                return _make_ohlcv(np.full(120, 0.0005), start_price=3800.0, end_date=end_d), False
            return _make_ohlcv(rng.normal(0.001, 0.02, size=120), start_price=500.0, end_date=end_d), False

        def fetch_stock_extras(self, code: str, as_of_date: str | None = None, include_dragon_tiger: bool = True):
            return StockExtras()

        def fetch_financial_summary_lite(self, code: str, as_of_date: str | None = None, max_periods: int = 8):
            return []

    store = WatchlistStore(tmp_path / "m_wl.sqlite3")
    store.save_config(["300308", "510300"], schedule_enabled=True, schedule_time="15:30")
    sched = WatchlistScheduler(
        client=_MorningClient(),  # type: ignore[arg-type]
        store=store,
        now_fn=lambda: clock["now"],
    )

    # Case A: Yesterday (2026-12-02) had no snapshot -> Thu 08:50 MUST catch up!
    assert sched.should_run_scheduled() == (True, False)
    r_am = sched.run_once(source="scheduled_morning", is_retry=False)
    assert r_am is not None and r_am.as_of_date == "2026-12-02" and r_am.failed_count == 0
    assert store.get_snapshot("2026-12-02") is not None

    # 5 minutes later (08:55) -> already caught up, MUST NOT re-run
    clock["now"] = datetime(2026, 12, 3, 8, 55, tzinfo=MARKET_TZ)
    assert sched.should_run_scheduled() == (False, False)
    # Next scheduled run MUST still be today's 15:30 after-close slot (NOT pushed to tomorrow!)
    assert sched.get_status().next_run_at == "2026-12-03 15:30"

    # During trading hours (10:30) -> MUST NOT run
    clock["now"] = datetime(2026, 12, 3, 10, 30, tzinfo=MARKET_TZ)
    assert sched.should_run_scheduled() == (False, False)

    # Same day 15:35 after close -> morning catch-up MUST NOT block today's after-close scan!
    # Simulate 09:15 market-open cache expiration between morning (08:50) and after-close (15:35).
    sched.client.cache = SqliteTTLCache(tmp_path / "m_cache_pm.sqlite3")
    market_date["d"] = "2026-12-03"
    clock["now"] = datetime(2026, 12, 3, 15, 35, tzinfo=MARKET_TZ)
    assert sched.should_run_scheduled() == (True, False)
    r_pm = sched.run_once(source="scheduled", is_retry=False)
    assert r_pm is not None and r_pm.as_of_date == "2026-12-03"

    # Case B: Next morning (Fri 2026-12-04 08:50) already has Thu 2026-12-03 clean snapshot -> MUST NOT run!
    clock["now"] = datetime(2026, 12, 4, 8, 50, tzinfo=MARKET_TZ)
    assert sched.should_run_scheduled() == (False, False)

    # Case C: Monday 2026-12-07 08:50 when Friday 2026-12-04 snapshot is missing -> MUST catch up!
    clock["now"] = datetime(2026, 12, 7, 8, 50, tzinfo=MARKET_TZ)
    assert sched.should_run_scheduled() == (True, False)

    # Case D: Holiday morning (e.g. Mon 2026-12-07 where market last closed 2026-12-03) -> runs ONCE then stops!
    r_hol = sched.run_once(source="scheduled_morning", is_retry=False)
    assert r_hol is not None and r_hol.as_of_date == "2026-12-03"
    clock["now"] = datetime(2026, 12, 7, 8, 55, tzinfo=MARKET_TZ)
    assert sched.should_run_scheduled() == (False, False)


def test_put_watchlist_rejects_invalid_prefixes_and_lists_all_bad_codes(tmp_path: Path):
    cfg = AppConfig(
        cache_db_path=tmp_path / "c.sqlite3",
        journal_db_path=tmp_path / "j.sqlite3",
        watchlist_db_path=tmp_path / "w.sqlite3",
        enable_scheduler=False,
    )
    app = create_app(config=cfg)
    tc = TestClient(app)

    # Rejects 999999, B-share 900901, convertible bond 110001, US ticker AAPL, and lists EVERY bad code!
    r_bad = tc.put(
        "/api/watchlist",
        json={"codes": ["300308", "999999", "900901", "110001", "AAPL", "510300", "920001"]},
    )
    assert r_bad.status_code == 400
    detail = r_bad.json()["detail"]
    for bad in ("999999", "900901", "110001", "AAPL"):
        assert bad in detail
    for good in ("300308", "510300", "920001"):
        assert good not in detail

    # Accepts all official A-share stock prefixes (60/68/00/30/8/4/92) & ETF prefixes (51/56/58/15/16)
    valid_all = [
        "600519", "688981", "000001", "300308", "830799", "430047", "920001",
        "510300", "560010", "588200", "159915", "161725",
    ]
    r_ok = tc.put("/api/watchlist", json={"codes": valid_all})
    assert r_ok.status_code == 200
    assert r_ok.json()["codes"] == valid_all


def test_market_ttl_stays_10m_through_1530_then_switches_overnight():
    from renovate.analytics.substitutes import _compute_cache_ttl
    from renovate.data.client import AShareDataClient

    # 15:10 & 15:29 on Wednesday -> still 600s (10m) so unsettled closing bars are never locked overnight
    t1510 = datetime(2026, 12, 2, 15, 10, tzinfo=MARKET_TZ)
    t1529 = datetime(2026, 12, 2, 15, 29, tzinfo=MARKET_TZ)
    t1530 = datetime(2026, 12, 2, 15, 30, tzinfo=MARKET_TZ)
    assert AShareDataClient._market_day_ttl(False, now=t1510) == 600
    assert AShareDataClient._market_day_ttl(False, now=t1529) == 600
    assert _compute_cache_ttl(False, now=t1510) == 600
    assert _compute_cache_ttl(False, now=t1529) == 600

    # At 15:30 -> switches to overnight TTL until Thursday 09:15 (17h 45m = 63900s)
    expected_overnight = 17 * 3600 + 45 * 60
    assert AShareDataClient._market_day_ttl(False, now=t1530) == expected_overnight
    assert _compute_cache_ttl(False, now=t1530) == expected_overnight


def test_schedule_time_min_1530_migration_validation_and_trigger_cutoff(tmp_path: Path):
    """Legacy DB '15:20' migrates to '15:30'; PUT 15:20 returns 400; 15:25 does not trigger, 15:30 triggers."""
    import sqlite3

    db_path = tmp_path / "legacy_wl.sqlite3"
    # 1. Seed a legacy SQLite DB containing schedule_time='15:20'
    conn = sqlite3.connect(db_path)
    with conn:
        conn.execute(
            """
            CREATE TABLE watchlist_config (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                codes_json TEXT NOT NULL,
                schedule_enabled INTEGER NOT NULL DEFAULT 1,
                schedule_time TEXT NOT NULL DEFAULT '15:20',
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO watchlist_config (id, codes_json, schedule_enabled, schedule_time, updated_at) "
            "VALUES (1, '[\"688981\",\"300476\"]', 1, '15:20', '2026-12-02 23:50:00')"
        )
    conn.close()

    # Opening WatchlistStore must migrate '15:20' -> '15:30' both in memory and on disk
    store = WatchlistStore(db_path)
    rec = store.get_config()
    assert rec.codes == ["688981", "300476"]
    assert rec.schedule_time == "15:30"
    conn_check = sqlite3.connect(db_path)
    raw_db_time = conn_check.execute("SELECT schedule_time FROM watchlist_config WHERE id = 1").fetchone()[0]
    conn_check.close()
    assert raw_db_time == "15:30"

    # 2. PUT 15:20 and 15:29 rejected with HTTP 400; 15:30 accepted
    cfg = AppConfig(
        cache_db_path=tmp_path / "c.sqlite3",
        journal_db_path=tmp_path / "j.sqlite3",
        watchlist_db_path=db_path,
        enable_scheduler=False,
    )
    app = create_app(config=cfg, watchlist_store=store)
    tc = TestClient(app)
    r_1520 = tc.put("/api/watchlist", json={"codes": ["688981", "300476"], "schedule_time": "15:20"})
    assert r_1520.status_code == 400
    assert "15:30" in r_1520.json()["detail"]
    assert tc.put("/api/watchlist", json={"codes": ["688981", "300476"], "schedule_time": "15:29"}).status_code == 400
    r_1530 = tc.put("/api/watchlist", json={"codes": ["688981", "300476"], "schedule_time": "15:30"})
    assert r_1530.status_code == 200
    assert r_1530.json()["schedule_time"] == "15:30"

    # 3. Scheduler cutoff: 15:25 MUST NOT trigger; 15:30 MUST trigger; next_run_at at 15:25 is 15:30 today
    clock = {"now": datetime(2026, 12, 3, 15, 25, tzinfo=MARKET_TZ)}
    sched = WatchlistScheduler(client=None, store=store, now_fn=lambda: clock["now"])  # type: ignore[arg-type]
    assert sched.should_run_scheduled() == (False, False)
    assert sched.get_status().next_run_at == "2026-12-03 15:30"

    clock["now"] = datetime(2026, 12, 3, 15, 30, tzinfo=MARKET_TZ)
    assert sched.should_run_scheduled() == (True, False)
