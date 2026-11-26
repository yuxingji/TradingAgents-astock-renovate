"""Unit tests for the multi-timeframe CYQ chip distribution engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from renovate.analytics.cyq import TIMEFRAME_SPECS, compute_cyq_for_timeframe, compute_multi_timeframe_cyq

SPECS_BY_KEY = {s.key: s for s in TIMEFRAME_SPECS}


def _make_ohlcv(closes: list[float], turnover_pct: float | list[float] = 2.5, spread: float = 0.02) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=len(closes))
    rows = []
    for i, c in enumerate(closes):
        tr = turnover_pct[i] if isinstance(turnover_pct, list) else turnover_pct
        prev = closes[i - 1] if i > 0 else c
        rows.append(
            {
                "date": dates[i].strftime("%Y-%m-%d"),
                "open": round(prev, 2),
                "high": round(c * (1 + spread), 2),
                "low": round(c * (1 - spread), 2),
                "close": round(c, 2),
                "volume": 100000.0,
                "amount": 100000.0 * c * 100.0,
                "pct_chg": round((c / prev - 1.0) * 100.0, 2) if i > 0 else 0.0,
                "turnover_pct": tr,
            }
        )
    return pd.DataFrame(rows)


def test_cyq_bins_sum_to_100_and_all_timeframes_present():
    closes = [10.0 + 0.02 * i for i in range(300)]
    df = _make_ohlcv(closes, turnover_pct=2.0)
    res = compute_multi_timeframe_cyq(df)

    assert set(res.keys()) == {"ultra", "long", "mid", "short"}
    for tf in res.values():
        total = sum(tf.latest.bins)
        assert 99.0 <= total <= 101.0
        assert 0.0 <= tf.latest.profit_ratio <= 100.0
        assert tf.latest.p5 <= tf.latest.p50 <= tf.latest.p95
        assert tf.history_snapshots[-1].date == df.iloc[-1]["date"]


def test_cyq_tight_consolidation_has_low_concentration():
    closes = [20.0 + 0.1 * np.sin(i / 3.0) for i in range(150)]
    df = _make_ohlcv(closes, turnover_pct=3.0, spread=0.005)
    mid = compute_cyq_for_timeframe(df, SPECS_BY_KEY["mid"])
    assert mid.latest.concentration_90 < 8.0
    assert 19.5 <= mid.latest.avg_cost <= 20.5


def test_cyq_detects_top_distribution_chip_migration():
    # 120 days flat base at 10.0 -> 30 days sharp rally to 25.0 -> 45 days heavy turnover at 25.0
    closes = [10.0] * 120 + list(np.linspace(10.0, 25.0, 30)) + [25.0] * 45
    turns = [2.0] * 120 + [3.0] * 30 + [12.0] * 45
    df = _make_ohlcv(closes, turnover_pct=turns, spread=0.015)

    res = compute_cyq_for_timeframe(df, SPECS_BY_KEY["long"])
    assert res.migration.status == "distributing"
    assert res.migration.low_zone_delta_pct <= -12.0
    assert res.migration.high_zone_delta_pct >= 12.0


def test_cyq_handles_one_word_limit_bars_without_nan():
    closes = [10.0] * 30 + [11.0, 12.1, 13.31]
    df = _make_ohlcv(closes, turnover_pct=1.0, spread=0.0)  # high == low
    res = compute_cyq_for_timeframe(df, SPECS_BY_KEY["short"])
    assert not np.isnan(res.latest.avg_cost)
    assert res.latest.profit_ratio >= 95.0


def test_cyq_low_turnover_bluechip_has_no_bar0_spike():
    # Regression #1: 0.3% daily turnover (Moutai/ICBC level) across long & 90d short
    # timeframes must NEVER pile 70%+ chips onto the first bar of the window.
    closes = list(np.linspace(4.0, 9.0, 400))
    df = _make_ohlcv(closes, turnover_pct=0.3, spread=0.01)
    long_cyq = compute_cyq_for_timeframe(df, SPECS_BY_KEY["long"])
    short_cyq = compute_cyq_for_timeframe(df, SPECS_BY_KEY["short"])
    assert max(long_cyq.latest.bins) < 10.0
    assert max(short_cyq.latest.bins) < 15.0
    assert long_cyq.latest.avg_cost > 5.5
    # Short (trailing 90d newly formed) average cost must sit near the recent 90d prices
    recent_90_mean = float(df.tail(90)["close"].mean())
    assert abs(short_cyq.latest.avg_cost - recent_90_mean) < 0.8


def test_cyq_clean_rally_after_2y_base_not_misclassified_as_distributing():
    # Regression #2: 2-year flat base at 10 -> 60-day strong rally to 20 at 3% turnover
    # is a healthy/locked breakout rally, NOT top distribution!
    closes = [10.0] * 480 + list(np.linspace(10.0, 20.0, 60))
    df = _make_ohlcv(closes, turnover_pct=3.0, spread=0.015)
    long_cyq = compute_cyq_for_timeframe(df, SPECS_BY_KEY["long"])
    mid_cyq = compute_cyq_for_timeframe(df, SPECS_BY_KEY["mid"])
    assert long_cyq.migration.status != "distributing"
    assert mid_cyq.migration.status != "distributing"


def test_cyq_mid_grid_covers_full_history_no_edge_pileup_after_rerating():
    # Regression (Round 2): low-turnover (0.4%) blue chip sideways at ~50 for 3 years,
    # then re-rated to 90-110 over the last year. Mid-term CYQ accumulates from full
    # history, so its grid MUST span [~50, ~110] — old 50-yuan chips must sit near 50,
    # NEVER clamped into an artificial ~88-yuan edge spike polluting p15 / stop-loss!
    rng = np.random.default_rng(42)
    base_3y = list(50.0 + rng.uniform(-1.5, 1.5, size=750))
    rerated_1y = list(np.linspace(90.0, 110.0, 250) + rng.uniform(-1.0, 1.0, size=250))
    df = _make_ohlcv(base_3y + rerated_1y, turnover_pct=0.4, spread=0.01)

    res = compute_multi_timeframe_cyq(df)
    mid = res["mid"]
    short = res["short"]

    # Mid grid must cover the 50-yuan historical base; no fake spike at ~88
    assert mid.price_grid[0] < 55.0
    assert mid.latest.bins[0] < 5.0
    # Old 50-yuan chips must stay around 50, NOT piled near 88
    near_88_share = sum(
        b for p, b in zip(mid.price_grid, mid.latest.bins) if 85.0 <= p <= 91.0
    )
    assert near_88_share < 15.0
    assert mid.latest.p15 < 60.0
    assert not (85.0 <= mid.latest.main_peak_price <= 91.0)

    # Short (trailing 90d newly formed chips) must live cleanly inside the recent 90d range
    recent_90_low = float(df.tail(90)["low"].min())
    recent_90_high = float(df.tail(90)["high"].max())
    assert recent_90_low <= short.latest.avg_cost <= recent_90_high
    assert short.latest.bins[0] < 10.0


def test_cyq_log_grid_preserves_resolution_on_crashed_stock():
    # Regression (Round 3): 10 -> 100 bubble, top churn, then crash to ~8 yuan.
    # Log-spaced geomspace grid must keep >= 10 bins within ±15% of current ~8 yuan
    # price and prevent quantile collapse (p5 < p15).
    rng = np.random.default_rng(7)
    rally = list(np.linspace(10.0, 100.0, 150))
    top_churn = list(100.0 + rng.uniform(-3.0, 3.0, size=100))
    crash = list(np.geomspace(100.0, 8.0, 200))
    bottom_base = list(8.0 + rng.uniform(-0.5, 0.5, size=120))
    df = _make_ohlcv(rally + top_churn + crash + bottom_base, turnover_pct=2.0, spread=0.02)

    mid = compute_cyq_for_timeframe(df, SPECS_BY_KEY["mid"])
    curr_close = mid.latest.close
    bins_in_band = [p for p in mid.price_grid if curr_close * 0.85 <= p <= curr_close * 1.15]

    assert len(bins_in_band) >= 10
    assert mid.latest.p5 < mid.latest.p15
    assert 99.0 <= sum(mid.latest.bins) <= 101.0


def test_cyq_ultra_5y_emits_weekly_snapshots_covering_full_cycle():
    # 5+ years (~1300 trading days) full bull-bear cycle
    closes = (
        [15.0] * 500
        + list(np.linspace(15.0, 60.0, 250))
        + [58.0] * 250
        + list(np.linspace(58.0, 22.0, 300))
    )
    df = _make_ohlcv(closes, turnover_pct=1.2, spread=0.015)
    ultra = compute_cyq_for_timeframe(df, SPECS_BY_KEY["ultra"])

    assert len(ultra.history_snapshots) >= 240
    assert ultra.history_snapshots[-1].date == df.iloc[-1]["date"]
    assert 99.0 <= sum(ultra.latest.bins) <= 101.0
    assert ultra.price_grid[0] < 16.0 and ultra.price_grid[-1] > 59.0
