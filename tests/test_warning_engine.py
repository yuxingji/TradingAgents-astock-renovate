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
    # _bear_weather() has 2 indices dropping >2% (acute crash) -> hard red & 0% cap
    closes = [10.0 + 0.03 * i for i in range(180)]
    df = _make_df(closes)
    cyq = compute_multi_timeframe_cyq(df)
    weather = _bear_weather()
    assert weather.veto_active is True
    assert weather.is_acute_crash_day is True
    assert weather.regime_position_cap_pct == 0.0

    risk = evaluate_risk_dashboard(df, weather, cyq, StockExtras(), code="600519")
    assert risk.overall_light == "red"
    assert risk.left_side_blocked is True
    assert risk.position_sizing is not None
    assert risk.position_sizing.is_acute_crash_day is True
    assert risk.position_sizing.max_position_pct == 0.0
    assert risk.position_sizing.binding_constraint == "acute_crash"
    assert any(w.code == "MARKET_BEAR_VETO" for w in risk.hard_warnings)


def test_slow_bear_lowers_position_cap_to_10pct_without_hard_zero_ban():
    # v0.2 Batch 2 rule: non-acute weak market (bear_veto) caps position at 10%
    # rather than locking to 0% or issuing an unconditional ban.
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
    assert slow_bear.is_acute_crash_day is False
    assert slow_bear.regime_position_cap_pct == 10.0

    closes = list(np.linspace(38.0, 41.5, 220))
    df = _make_df(closes, turns=[1.0] * 220)
    cyq = compute_multi_timeframe_cyq(df)
    risk = evaluate_risk_dashboard(df, slow_bear, cyq, StockExtras(), code="600519")

    assert risk.overall_light == "yellow"
    assert risk.left_side_blocked is True
    assert risk.position_sizing is not None
    assert risk.position_sizing.is_acute_crash_day is False
    assert risk.position_sizing.market_regime_cap_pct == 10.0
    assert 0.0 < risk.position_sizing.max_position_pct <= 10.0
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


def test_atr14_stop_floor_prevents_inflated_rr_and_sets_20cm_board_warning():
    # Volatile 20cm stock (~8% daily amplitude) whose recent 10d low sits near close:
    # stop-loss MUST be pushed down to at least 1x ATR14 so R:R is not inflated.
    dates = pd.bdate_range("2025-01-02", periods=140)
    rows = []
    for i in range(140):
        # Overhead trap around 130 earlier, then consolidating near 100 with ~8% daily swings
        c = 130.0 if i < 60 else (100.0 if i >= 80 else 130.0 - (i - 60) * 1.5)
        amp = 0.04 if i >= 120 else 0.015
        rows.append(
            {
                "date": dates[i].strftime("%Y-%m-%d"),
                "open": round(c, 2),
                "high": round(c * (1.0 + amp), 2),
                "low": round(c * (1.0 - amp), 2),
                "close": round(c, 2),
                "volume": 200000.0,
                "amount": 2e8,
                "pct_chg": 0.0,
                "turnover_pct": 3.5,
            }
        )
    df = pd.DataFrame(rows)
    cyq = compute_multi_timeframe_cyq(df)
    risk = evaluate_risk_dashboard(df, _bull_weather(), cyq, StockExtras(), code="301308")

    assert risk.risk_reward is not None
    rr = risk.risk_reward
    assert rr.atr14_pct >= 7.0
    assert rr.downside_pct is not None and rr.downside_pct >= rr.atr14_pct - 0.1
    assert rr.stop_in_atr_multiple is not None and rr.stop_in_atr_multiple >= 0.99
    assert rr.stop_floor_enforced is True

    assert risk.position_sizing is not None
    ps = risk.position_sizing
    assert ps.board_group == "20cm"
    assert ps.board_limit_pct == 20
    assert ps.board_warning is not None and "±20%" in ps.board_warning
    # 1% / ~8% effective risk distance -> ~12.2%, strictly below 20% bull regime cap
    assert ps.binding_constraint == "risk_budget"
    assert ps.max_position_pct < 15.0


def test_historical_patterns_matched_vs_unmatched_and_no_opportunity_labels():
    # 1. Flat upward series: matches neither Pattern A nor Pattern B -> empty + explicit label
    df_none = _make_df([10.0 + 0.05 * i for i in range(120)])
    cyq_none = compute_multi_timeframe_cyq(df_none)
    risk_none = evaluate_risk_dashboard(df_none, _bull_weather(), cyq_none, StockExtras(), code="600519")
    assert risk_none.historical_patterns == []
    assert "无可比历史形态" in risk_none.historical_patterns_summary

    # 2. Synthetic Pattern B trigger on the final bar (deep oversold below MA20 & 60d high, shrinking volume)
    dates = pd.bdate_range("2025-01-02", periods=90)
    rows = []
    for i in range(90):
        c = 100.0 if i < 70 else round(100.0 - (i - 69) * 1.5, 2)  # last close = 70.0 (-30% from hi60, < -10% vs MA20)
        v = 100000.0 if i < 89 else 50000.0  # last bar vol = 0.5x MA20
        rows.append(
            {
                "date": dates[i].strftime("%Y-%m-%d"),
                "open": c,
                "high": round(c * 1.01, 2),
                "low": round(c * 0.99, 2),
                "close": c,
                "volume": v,
                "amount": 1e8,
                "pct_chg": 0.0 if i == 0 else -1.5,
                "turnover_pct": 2.0,
            }
        )
    df_b = pd.DataFrame(rows)
    cyq_b = compute_multi_timeframe_cyq(df_b)
    risk_b = evaluate_risk_dashboard(df_b, _bull_weather(), cyq_b, StockExtras(), code="300476")
    assert len(risk_b.historical_patterns) == 1
    hp = risk_b.historical_patterns[0]
    assert hp.pattern_key == "pattern_b"
    assert hp.oos_confirmed is False
    assert hp.status_label == "样本外未证实"
    assert hp.oos_n > 0
    assert hp.oos_distinct_signal_dates > 0
    assert "机会" not in hp.model_dump_json()


def test_zero_emojis_in_backend_outputs_and_diagnosis_rules():
    import json
    import re
    from types import SimpleNamespace
    from unittest.mock import patch

    from renovate.ai.diagnosis import _build_blind_payload, run_anti_sycophancy_diagnosis
    from renovate.config import AppConfig
    from renovate.data.models import AnalysisResponse, QuoteSnapshot

    emoji_re = re.compile(r"[\U0001F000-\U0001FAFF\u2300-\u23FF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]")
    closes = [20.0] * 100 + list(np.linspace(20.0, 10.0, 30))
    df = _make_df(closes)
    cyq = compute_multi_timeframe_cyq(df)

    # Check both acute crash and slow bear + holding loss (averaging_down_warning)
    for w in (_bear_weather(), _bull_weather()):
        r = evaluate_risk_dashboard(df, w, cyq, StockExtras(), holding_status="holding", user_cost=20.0, code="301308")
        assert not emoji_re.search(w.model_dump_json()), "Emoji leaked in MarketWeather"
        assert not emoji_re.search(r.model_dump_json()), "Emoji leaked in RiskDashboard"

    # Check diagnosis guard: acute crash -> 【系统硬锁】, slow bear (healthy stock) -> 【弱势控仓】 (NOT 【系统硬锁】)
    fake_json = json.dumps(
        {
            "red_team_risks": ["r1", "r2", "r3"],
            "chip_interpretation": "interp",
            "invalidation_rule": "stop",
            "action_plan": "plan",
        },
        ensure_ascii=False,
    )
    fake_completion = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=fake_json))])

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
    df_up = _make_df(list(np.linspace(38.0, 41.5, 220)), turns=[1.0] * 220)
    cyq_up = compute_multi_timeframe_cyq(df_up)

    def _mk_analysis(weather):
        rk = evaluate_risk_dashboard(df_up, weather, cyq_up, StockExtras(), code="301308")
        return AnalysisResponse(
            code="301308",
            name="江波龙",
            as_of_date=weather.as_of_date,
            is_historical=False,
            quote=QuoteSnapshot(code="301308", name="江波龙", price=41.5),
            market_weather=weather,
            extras=StockExtras(),
            kline=[],
            kline_weekly=[],
            cyq=cyq_up,
            risk=rk,
            llm_configured=True,
        )

    cfg = AppConfig(llm_api_key="sk-test")
    slow_analysis = _mk_analysis(slow_bear)
    payload = _build_blind_payload(slow_analysis)
    assert payload["market_weather"]["is_acute_crash_day"] is False
    assert payload["risk_dashboard"]["risk_reward"] is not None
    assert payload["risk_dashboard"]["position_sizing"] is not None

    with patch("renovate.ai.diagnosis.OpenAI") as mock_oai:
        mock_oai.return_value.chat.completions.create.return_value = fake_completion
        resp_slow = run_anti_sycophancy_diagnosis(slow_analysis, cfg)
        assert "【弱势控仓】" in resp_slow.action_plan
        assert "【系统硬锁】" not in resp_slow.action_plan

        resp_acute = run_anti_sycophancy_diagnosis(_mk_analysis(_bear_weather()), cfg)
        assert "【系统硬锁】" in resp_acute.action_plan


def test_shenghong_1127_regression_target1_uses_cumulative_trapped_chips_and_p95_slippage():
    """Regression for 胜宏科技 2026-11-27: heavy overhead chip pile at 176-190 sits well below
    the distant resistance peak at 228.92. target_1 MUST land on the cumulative >=8% chip pile
    (not jump to 228.92 and inflate R:R), and position sizing MUST add board p95 slippage."""
    from renovate.data.models import ChipMigration, CyqSnapshot, CyqTimeframeResult, PeakZone

    # Construct CYQ matching 胜宏科技 2026-11-27 structure: close=142.36, 1y avg=164.97,
    # heavy trapped chips across 176-190 (~9.6%) and distant peak at 228.92 (10.1%).
    price_grid = [
        120.0, 126.37, 135.0, 142.36, 145.74, 149.25, 168.08, 172.12,
        176.26, 180.50, 184.84, 189.29, 203.27, 228.92, 245.84,
    ]
    bins = [
        15.0, 31.4, 10.0, 4.0, 1.98, 0.69, 0.56, 0.66,
        1.23, 2.47, 2.21, 2.38, 2.50, 14.92, 10.00,
    ]
    snap = CyqSnapshot(
        date="2026-11-27",
        close=142.36,
        profit_ratio=60.4,
        avg_cost=164.97,
        main_peak_price=126.37,
        concentration_90=42.0,
        concentration_70=31.0,
        p5=120.0,
        p15=124.0,
        p50=135.71,
        p85=234.43,
        p95=245.84,
        upper_trap_ratio=2.7,
        lower_support_ratio=56.4,
        bins=bins,
    )
    mig = ChipMigration(
        lookback_days=20,
        low_zone_prev_pct=45.0,
        low_zone_curr_pct=46.4,
        low_zone_delta_pct=1.4,
        high_zone_prev_pct=35.0,
        high_zone_curr_pct=34.0,
        high_zone_delta_pct=-1.0,
        status="neutral",
        summary="温和换手",
    )
    mid_tf = CyqTimeframeResult(
        key="mid",
        label="1年",
        window_bars=250,
        decay_factor=0.985,
        price_grid=price_grid,
        latest=snap,
        peak_zones=[
            PeakZone(price=126.37, share_pct=31.4, kind="support"),
            PeakZone(price=228.92, share_pct=10.1, kind="resistance"),
        ],
        migration=mig,
        history_snapshots=[snap],
    )
    cyq_map = {
        "long": mid_tf.model_copy(update={"key": "long"}),
        "mid": mid_tf,
        "short": mid_tf.model_copy(update={"key": "short"}),
    }

    # Build OHLCV ending at 142.36 with ~8.5% ATR14 (realistic 20cm volatility)
    dates = pd.bdate_range("2025-06-02", periods=130)
    rows = []
    for i in range(130):
        c = 142.36
        rows.append(
            {
                "date": dates[i].strftime("%Y-%m-%d"),
                "open": 144.0,
                "high": 148.5,
                "low": 136.5,
                "close": c,
                "volume": 200000.0,
                "amount": 2.8e9,
                "pct_chg": -0.5,
                "turnover_pct": 4.2,
            }
        )
    df = pd.DataFrame(rows)

    mock_report = {
        "csi300_universe": {
            "constituent_loaded": 300,
            "empirical_board_stop_slippage": {
                "20cm": {
                    "p95_stop_slippage_pct": -0.76,
                    "avg_stop_slippage_pct": -0.15,
                    "worst_stop_slippage_pct": -15.63,
                }
            },
            "patterns": {},
        }
    }
    risk = evaluate_risk_dashboard(
        df, _bull_weather(), cyq_map, StockExtras(), code="300476", backtest_report=mock_report
    )
    rr = risk.risk_reward
    assert rr is not None
    # Cumulative overhead chips reach >=8% at 184.84 (1.98+0.69+0.56+0.66+1.23+2.47+2.21 = 9.80%)
    # instead of jumping to distant 228.92 peak!
    assert rr.target_1 == 184.84
    assert rr.target_2 == 228.92
    assert rr.target_source == "cyq_cumulative_trap"
    assert rr.risk_reward_ratio is not None and rr.risk_reward_ratio < 3.6  # far below the old 4.76!

    ps = risk.position_sizing
    assert ps is not None
    assert ps.empirical_p95_slippage_pct == 0.76
    assert ps.effective_risk_dist_pct == round(max(rr.downside_pct or 0.0, rr.atr14_pct) + 0.76, 2)


def test_live_pattern_detection_uses_hfq_pattern_df_when_supplied():
    """When `pattern_df` (hfq) is passed, pattern detection MUST evaluate `pattern_df` rather than `df` (qfq)."""
    # qfq `df` is flat uptrend (matches neither Pattern A nor Pattern B)
    df_qfq = _make_df([10.0 + 0.05 * i for i in range(120)])
    cyq = compute_multi_timeframe_cyq(df_qfq)

    # hfq `pattern_df` triggers Pattern B on the final bar
    dates = pd.bdate_range("2025-01-02", periods=90)
    rows = []
    for i in range(90):
        c = 100.0 if i < 70 else round(100.0 - (i - 69) * 1.5, 2)
        v = 100000.0 if i < 89 else 50000.0
        rows.append(
            {
                "date": dates[i].strftime("%Y-%m-%d"),
                "open": c,
                "high": round(c * 1.01, 2),
                "low": round(c * 0.99, 2),
                "close": c,
                "volume": v,
                "amount": 1e8,
                "pct_chg": 0.0 if i == 0 else -1.5,
                "turnover_pct": 2.0,
            }
        )
    df_hfq = pd.DataFrame(rows)

    risk_qfq_only = evaluate_risk_dashboard(df_qfq, _bull_weather(), cyq, StockExtras(), code="601919")
    assert risk_qfq_only.historical_patterns == []

    risk_with_hfq = evaluate_risk_dashboard(
        df_qfq, _bull_weather(), cyq, StockExtras(), code="601919", pattern_df=df_hfq
    )
    assert len(risk_with_hfq.historical_patterns) == 1
    assert risk_with_hfq.historical_patterns[0].pattern_key == "pattern_b"
