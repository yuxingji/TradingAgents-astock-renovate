"""Unit tests for deterministic risk rules, bear-market veto, and position logic."""

from __future__ import annotations

import numpy as np
import pandas as pd

from renovate.analytics.cyq import compute_multi_timeframe_cyq
from renovate.analytics.market_weather import aggregate_market_weather
from renovate.analytics.warning_engine import evaluate_risk_dashboard
from renovate.data.models import HolderRecord, IndexHealth, LockupRecord, StockExtras


def _make_df(closes: list[float], vols: list[float] | None = None, turns: list[float] | None = None) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=len(closes))
    rows = []
    for i, c in enumerate(closes):
        prev = closes[i - 1] if i > 0 else c
        rows.append(
            {
                "date": dates[i].strftime("%Y-%m-%d"),
                "open": round(prev, 2),
                "high": round(max(c, prev) * 1.015, 2),
                "low": round(min(c, prev) * 0.985, 2),
                "close": round(c, 2),
                "volume": vols[i] if vols else 100000.0,
                "amount": 1e8,
                "pct_chg": round((c / prev - 1.0) * 100.0, 2) if i > 0 else 0.0,
                "turnover_pct": turns[i] if turns else 3.0,
            }
        )
    return pd.DataFrame(rows)


def _bear_weather():
    bear_idx = [
        IndexHealth(
            code="000300", name="沪深300", close=3300, change_pct=-2.5,
            ma20=3500, ma60=3650, ma120=3700, ma250=3600,
            above_ma20=False, above_ma60=False, above_ma120=False,
            ma60_slope_pct=-1.4, status="bear",
        ),
        IndexHealth(
            code="000852", name="中证1000", close=5200, change_pct=-3.1,
            ma20=5600, ma60=5900, ma120=6000, ma250=5800,
            above_ma20=False, above_ma60=False, above_ma120=False,
            ma60_slope_pct=-2.1, status="bear",
        ),
    ]
    return aggregate_market_weather("2026-07-15", is_historical=True, indices=bear_idx)


def _bull_weather():
    bull_idx = [
        IndexHealth(
            code="000300", name="沪深300", close=4100, change_pct=0.8,
            ma20=4020, ma60=3900, ma120=3750, ma250=3600,
            above_ma20=True, above_ma60=True, above_ma120=True,
            ma60_slope_pct=1.2, status="bull",
        ),
        IndexHealth(
            code="000852", name="中证1000", close=6400, change_pct=1.1,
            ma20=6250, ma60=6000, ma120=5800, ma250=5500,
            above_ma20=True, above_ma60=True, above_ma120=True,
            ma60_slope_pct=1.5, status="bull",
        ),
    ]
    return aggregate_market_weather("2026-11-26", is_historical=False, indices=bull_idx, advancing=3400, declining=1400)


def test_bear_market_veto_overrides_stock_signal_to_red():
    # _bear_weather() has 2 indices dropping >2% (acute crash) -> hard red even for rising stocks
    closes = [10.0 + 0.03 * i for i in range(180)]
    df = _make_df(closes)
    cyq = compute_multi_timeframe_cyq(df)
    weather = _bear_weather()
    assert weather.veto_active is True

    risk = evaluate_risk_dashboard(df, weather, cyq, StockExtras())
    assert risk.overall_light == "red"
    assert risk.left_side_blocked is True
    assert any(w.code == "MARKET_BEAR_VETO" for w in risk.hard_warnings)


def test_bear_veto_always_stays_red_even_for_defensive_stock():
    # Round 2 regression: market-wide bear veto MUST be an unconditional red card
    # with NO yellow downgrade and NO position-sizing/buy suggestion, even when an
    # individual stock looks resilient above MA20 (prevents late catch-up crash traps).
    slow_bear = aggregate_market_weather(
        "2026-11-26",
        is_historical=False,
        indices=[
            IndexHealth(
                code="000300", name="沪深300", close=3900, change_pct=0.06,
                ma20=4006, ma60=4251, ma120=4500, ma250=4593,
                above_ma20=False, above_ma60=False, above_ma120=False,
                ma60_slope_pct=-2.5, status="bear",
            ),
            IndexHealth(
                code="000852", name="中证1000", close=5531, change_pct=-0.18,
                ma20=6180, ma60=6897, ma120=7412, ma250=7729,
                above_ma20=False, above_ma60=False, above_ma120=False,
                ma60_slope_pct=-4.1, status="bear",
            ),
        ],
        advancing=1730,
        declining=3395,
    )
    assert slow_bear.veto_active is True
    closes = list(np.linspace(38.0, 41.5, 220))
    df = _make_df(closes, turns=[1.0] * 220)
    cyq = compute_multi_timeframe_cyq(df)
    risk = evaluate_risk_dashboard(df, slow_bear, cyq, StockExtras())

    assert risk.overall_light == "red"
    assert risk.left_side_blocked is True
    assert "严禁" in risk.overall_headline
    assert "≤10%" not in risk.overall_headline
    assert risk.right_side_conditions[3]["passed"] is False


def test_crash_after_top_distribution_detected_as_breakdown():
    # Base -> rally -> heavy top distribution -> heavy-volume crash
    closes = (
        [10.0] * 100
        + list(np.linspace(10.0, 28.0, 40))
        + [28.0] * 35
        + list(np.linspace(27.5, 19.0, 15))
    )
    vols = [100000.0] * 140 + [350000.0] * 35 + [480000.0] * 15
    turns = [2.0] * 140 + [11.0] * 35 + [10.0] * 15
    df = _make_df(closes, vols=vols, turns=turns)
    cyq = compute_multi_timeframe_cyq(df)

    risk = evaluate_risk_dashboard(df, _bull_weather(), cyq, StockExtras())
    assert risk.pullback_vs_breakdown.verdict in ("top_breakdown", "downtrend_knife")
    assert risk.overall_light == "red"
    assert risk.left_side_blocked is True


def test_holding_at_loss_triggers_averaging_down_warning_and_recovery_math():
    closes = [20.0] * 100 + list(np.linspace(20.0, 10.0, 30))
    df = _make_df(closes)
    cyq = compute_multi_timeframe_cyq(df)
    extras = StockExtras(
        holders=[
            HolderRecord(end_date="2026-09-30", holder_num=125000, change_pct=25.0),
            HolderRecord(end_date="2026-06-30", holder_num=100000, change_pct=5.0),
        ],
        lockups=[
            LockupRecord(free_date="2026-12-20", free_shares_wan=5000.0, free_ratio_pct=12.5, share_type="首发原股东限售"),
        ],
    )

    risk = evaluate_risk_dashboard(
        df,
        _bull_weather(),
        cyq,
        extras,
        holding_status="holding",
        user_cost=20.0,
        position_pct=40.0,
    )
    assert risk.position_assessment.pnl_pct == -50.0
    assert risk.position_assessment.recovery_gain_needed_pct == 100.0
    assert risk.position_assessment.averaging_down_warning is not None
    codes = {w.code for w in risk.hard_warnings}
    assert "HOLDERS_SURGE" in codes
    assert "LOCKUP_HAZARD" in codes


def test_stop_loss_is_actionable_and_stale_holders_ignored():
    # Regression #4 & #15: after a big rally, invalidation_price must stay within
    # [-10%, -1.5%] of latest close; holder data >180 days old must not trigger warnings.
    closes = [10.0] * 120 + list(np.linspace(10.0, 30.0, 80))
    df = _make_df(closes)
    cyq = compute_multi_timeframe_cyq(df)
    stale_extras = StockExtras(
        holders=[
            HolderRecord(end_date="2025-12-31", holder_num=200000, change_pct=50.0),
            HolderRecord(end_date="2025-09-30", holder_num=130000, change_pct=2.0),
        ]
    )
    risk = evaluate_risk_dashboard(df, _bull_weather(), cyq, stale_extras)
    latest_close = float(df.iloc[-1]["close"])
    assert risk.invalidation_price is not None
    assert latest_close * 0.899 <= risk.invalidation_price <= latest_close * 0.99
    assert all(w.code != "HOLDERS_SURGE" for w in risk.hard_warnings)
