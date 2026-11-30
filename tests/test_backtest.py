"""Unit tests for v0.2 Batch 1 PIT-safe empirical statistics & backtest engine."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from renovate.analytics.backtest import (
    DEFAULT_EXEC_PARAMS,
    DEFAULT_PATTERN_PARAMS,
    ExecutionParams,
    board_limit_pct,
    evaluate_market_veto_sensitivity,
    evaluate_pattern_on_universe,
    signal_pattern_a,
    signal_pattern_b,
    simulate_baseline_trades,
    simulate_pattern_trades,
    summarize_trades,
)


def _make_df(
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    volumes: list[float],
    start: str = "2023-01-03",
) -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=len(closes))
    rows = []
    for i in range(len(closes)):
        prev = closes[i - 1] if i > 0 else closes[i]
        rows.append(
            {
                "date": dates[i].strftime("%Y-%m-%d"),
                "open": float(opens[i]),
                "high": float(highs[i]),
                "low": float(lows[i]),
                "close": float(closes[i]),
                "volume": float(volumes[i]),
                "amount": float(volumes[i] * closes[i] * 100.0),
                "pct_chg": round((closes[i] / prev - 1.0) * 100.0, 2) if i > 0 else 0.0,
                "turnover_pct": 2.0,
            }
        )
    return pd.DataFrame(rows)


def test_pit_invariance_appending_future_bars_never_changes_past_signals():
    """Appending arbitrary extreme future bars after `t` MUST NOT change signal(df, t)."""
    rng = np.random.default_rng(123)
    n = 140
    closes = [20.0]
    for _ in range(n - 1):
        closes.append(max(5.0, closes[-1] * (1.0 + rng.uniform(-0.04, 0.04))))
    opens = [c * (1.0 + rng.uniform(-0.02, 0.02)) for c in closes]
    highs = [max(o, c) * 1.015 for o, c in zip(opens, closes)]
    lows = [min(o, c) * 0.985 for o, c in zip(opens, closes)]
    vols = [float(rng.uniform(5e4, 2.5e5)) for _ in range(n)]
    base_df = _make_df(opens, highs, lows, closes, vols)

    # Append 30 extreme future bars (+50% rocket, then -60% crash, huge volume)
    ext_closes = closes + [closes[-1] * 1.5] * 15 + [closes[-1] * 0.4] * 15
    ext_opens = opens + [closes[-1] * 1.55] * 15 + [closes[-1] * 0.35] * 15
    ext_highs = highs + [closes[-1] * 1.65] * 15 + [closes[-1] * 0.45] * 15
    ext_lows = lows + [closes[-1] * 1.45] * 15 + [closes[-1] * 0.30] * 15
    ext_vols = vols + [9e6] * 30
    ext_df = _make_df(ext_opens, ext_highs, ext_lows, ext_closes, ext_vols)

    for t in range(0, n):
        assert signal_pattern_a(base_df, t) == signal_pattern_a(ext_df, t)
        assert signal_pattern_b(base_df, t) == signal_pattern_b(ext_df, t)


def test_limit_up_open_on_t_plus_1_is_skipped():
    """If t+1 opens at board limit-up (+10% main board / +20% ChiNext), order cannot fill."""
    n = 90
    opens = [10.0] * n
    highs = [10.2] * n
    lows = [9.8] * n
    closes = [10.0] * n
    vols = [100000.0] * n

    # Construct clear Pattern A firing FIRST at t = 65 (2nd OHCL bar on 65, vol jump on 64-65)
    for i in (64, 65):
        opens[i] = 10.15
        closes[i] = 10.00
        highs[i] = 10.20
        lows[i] = 9.90
        vols[i] = 200000.0
    # Day t+1 = 66 opens +10% limit-up on main board (600519) -> MUST be skipped
    opens[66] = 11.00
    highs[66] = 11.00
    lows[66] = 11.00
    closes[66] = 11.00

    df = _make_df(opens, highs, lows, closes, vols)
    assert signal_pattern_a(df, 64) is False
    assert signal_pattern_a(df, 65) is True

    trades_main, skipped_main = simulate_pattern_trades(
        df, code="600519", signal_fn=signal_pattern_a, horizon=5, use_stop_loss=False
    )
    assert skipped_main == 1
    assert len(trades_main) == 0

    # Same +10% open on 20cm ChiNext (300476) IS fillable because limit is +20%!
    trades_20cm, skipped_20cm = simulate_pattern_trades(
        df, code="300476", signal_fn=signal_pattern_a, horizon=5, use_stop_loss=False
    )
    assert skipped_20cm == 0
    assert len(trades_20cm) == 1
    assert trades_20cm[0].entry_price == 11.00


def test_stop_loss_gap_down_fills_at_min_of_stop_and_open_respecting_t_plus_1():
    """Stop-loss checks start on entry_idx + 1 (T+1), and gap-down fills at min(stop, open)."""
    n = 95
    opens = [10.0] * n
    highs = [10.2] * n
    lows = [9.8] * n
    closes = [10.0] * n
    vols = [100000.0] * n

    # Trigger Pattern A FIRST at t = 65
    for i in (64, 65):
        opens[i] = 10.15
        closes[i] = 10.00
        highs[i] = 10.20
        lows[i] = 9.90
        vols[i] = 200000.0

    # Entry at t+1 = 66 open = 10.00; even if intraday low on day 66 dips to 8.50,
    # A-share T+1 forbids selling on day 66!
    opens[66] = 10.00
    lows[66] = 8.50
    closes[66] = 9.90

    # Day 67 gaps down to 8.20 (well below 8% stop at 9.20!) -> must fill at min(9.20, 8.20) = 8.20
    opens[67] = 8.20
    highs[67] = 8.40
    lows[67] = 8.00
    closes[67] = 8.10

    df = _make_df(opens, highs, lows, closes, vols)
    exec_p = ExecutionParams(stop_loss_pct=0.08, round_trip_cost=0.002)
    trades, skipped = simulate_pattern_trades(
        df, code="300476", signal_fn=signal_pattern_a, horizon=5, use_stop_loss=True, exec_params=exec_p
    )
    assert skipped == 0
    assert len(trades) == 1
    tr = trades[0]
    assert tr.stop_triggered is True
    assert tr.entry_date == df.iloc[66]["date"]
    assert tr.exit_date == df.iloc[67]["date"]
    assert tr.exit_price == 8.20
    # Gross = (8.20/10.00 - 1) = -18.0%, net = -18.0% - 0.2% = -18.2%
    assert math.isclose(tr.net_return_pct, -18.2, abs_tol=1e-2)
    # Stop slippage = (8.20 / 9.20 - 1) * 100 = -10.87%
    assert tr.stop_slippage_pct is not None and tr.stop_slippage_pct < -10.0


def test_cooldown_prevents_overlapping_signals_and_baseline_diff_works():
    """Verify 10-day cooldown, round-trip cost, SE CI, and pattern - baseline diff."""
    n = 150
    opens = [20.0] * n
    highs = [20.4] * n
    lows = [19.6] * n
    closes = [20.0] * n
    vols = [100000.0] * n

    # Create a sustained Pattern A cluster starting at t=65 (2nd OHCL bar on 65);
    # 10d cooldown must keep only 1 trade entering at bar 66 open = 20.00!
    for i in range(64, 71):
        opens[i] = 20.3
        closes[i] = 20.0
        highs[i] = 20.4
        lows[i] = 19.8
        vols[i] = 200000.0
    # Entry at bar 66 open = 20.00, then price rises +10% to 22.00 from bar 67 onward
    opens[66] = 20.0
    for i in range(67, n):
        opens[i] = 22.0
        closes[i] = 22.0
        highs[i] = 22.2
        lows[i] = 21.8

    df = _make_df(opens, highs, lows, closes, vols)
    report = evaluate_pattern_on_universe({"600519": df}, "pattern_a")
    h5 = report["horizons"]["5d"]["hold"]
    assert h5["pattern"]["n"] == 1
    assert h5["baseline"]["n"] >= 5
    assert h5["diff"]["win_rate_pp"] is not None
    # Net return = +10.0% - 0.2% cost = +9.8%
    assert math.isclose(h5["pattern"]["mean_pct"], 9.8, abs_tol=0.1)


def test_market_veto_sensitivity_runs_strictly_pit():
    """Market veto study splits veto_active vs veto_inactive days cleanly."""
    # 120 bars bull trend then 120 bars bear breakdown
    n = 240
    closes = list(np.linspace(3500.0, 4200.0, 120)) + list(np.linspace(4180.0, 3100.0, 120))
    opens = [closes[0]] + closes[:-1]
    highs = [max(o, c) * 1.01 for o, c in zip(opens, closes)]
    lows = [min(o, c) * 0.99 for o, c in zip(opens, closes)]
    vols = [1e8] * n
    df = _make_df(opens, highs, lows, closes, vols, start="2023-01-03")

    index_dfs = {
        "000001": ("上证指数", df.copy()),
        "000300": ("沪深300", df.copy()),
        "000852": ("中证1000", df.copy()),
        "399006": ("创业板指", df.copy()),
    }
    res = evaluate_market_veto_sensitivity(index_dfs, target_index_code="000300")
    is_split = res["splits"]["in_sample"]
    assert is_split["veto_active_days"] > 20
    assert is_split["veto_inactive_days"] > 20
    assert is_split["horizons"]["5d"]["veto_active"]["n"] >= 1
    assert is_split["horizons"]["5d"]["veto_inactive"]["n"] >= 1


def test_board_limits_and_empty_summary():
    assert board_limit_pct("600519") == 0.10
    assert board_limit_pct("300476") == 0.20
    assert board_limit_pct("688981") == 0.20
    assert board_limit_pct("920001") == 0.30

    empty = summarize_trades([], skipped_limit_up=2)
    assert empty["n"] == 0
    assert empty["insufficient_sample"] is True
    assert empty["skipped_limit_up"] == 2


def test_eastmoney_kline_negative_cooldown_skips_second_attempt(tmp_path):
    """After one Eastmoney push2his failure, client must skip it for 5m and go straight to Tencent."""
    from renovate.config import AppConfig
    from renovate.data.client import AShareDataClient

    cfg = AppConfig(cache_db_path=tmp_path / "cache.sqlite3", journal_db_path=tmp_path / "j.sqlite3")
    client = AShareDataClient(cfg)

    em_calls = 0
    tx_calls = 0

    def fake_em(*args, **kwargs):
        nonlocal em_calls
        em_calls += 1
        raise ConnectionError("RemoteDisconnected")

    def fake_tx(*args, **kwargs):
        nonlocal tx_calls
        tx_calls += 1
        df = _make_df([10.0, 10.2], [10.3, 10.4], [9.9, 10.0], [10.1, 10.3], [1000.0, 1100.0])
        if tx_calls == 1:
            df["turnover_pct"] = 0.0  # simulate host without native turnover -> triggers estimation
        return df

    client._fetch_em_kline = fake_em  # type: ignore[method-assign]
    client._fetch_tencent_kline = fake_tx  # type: ignore[method-assign]
    client._estimate_turnover_from_quote = lambda code, df: (df, True)  # type: ignore[method-assign]

    df1, est1 = client.fetch_daily_kline("600519", years=1)
    df2, est2 = client.fetch_daily_kline("000001", years=1)
    assert not df1.empty and est1 is True
    assert not df2.empty and est2 is False  # native turnover from proxy.finance.qq.com preserved
    assert em_calls == 1  # Second stock skipped Eastmoney immediately!
    assert tx_calls == 2


def test_negative_qfq_prices_are_skipped_cleanly():
    """High-dividend stocks with negative additive-qfq bars must never emit <-100% fake returns."""
    n = 95
    opens = [1.0] * n
    highs = [1.1] * n
    lows = [0.9] * n
    closes = [1.0] * n
    vols = [100000.0] * n

    for i in (64, 65):
        opens[i] = 1.05
        closes[i] = 1.00
        highs[i] = 1.08
        lows[i] = 0.95
        vols[i] = 200000.0
    # Inject a negative additive-qfq price on day 67
    opens[67] = -0.20
    lows[67] = -0.30
    closes[67] = -0.15

    df = _make_df(opens, highs, lows, closes, vols)
    trades, _ = simulate_pattern_trades(df, "601919", signal_pattern_a, horizon=5, use_stop_loss=True)
    assert trades == []
    base_trades, _ = simulate_baseline_trades(df, "601919", horizon=5, use_stop_loss=True)
    assert all(tr.net_return_pct > -100.0 for tr in base_trades)


def test_one_word_limit_down_blocks_stop_loss_until_next_sellable_day():
    """On a locked one-word limit-down day, stop-loss cannot fill; it must carry forward to next openable day."""
    n = 95
    opens = [10.0] * n
    highs = [10.2] * n
    lows = [9.8] * n
    closes = [10.0] * n
    vols = [100000.0] * n

    for i in (64, 65):
        opens[i] = 10.15
        closes[i] = 10.00
        highs[i] = 10.20
        lows[i] = 9.90
        vols[i] = 200000.0

    # Buy at day 66 open = 10.00 (stop at 9.20)
    opens[66] = 10.00
    closes[66] = 10.00
    # Day 67: locked one-word -10% limit-down at 9.00 (open == high == low == 9.00) -> CANNOT sell!
    opens[67] = highs[67] = lows[67] = closes[67] = 9.00
    # Day 68: opens at 8.30 and trades (high > low) -> first sellable day, exits at 8.30!
    opens[68] = 8.30
    highs[68] = 8.50
    lows[68] = 8.15
    closes[68] = 8.40

    df = _make_df(opens, highs, lows, closes, vols)
    trades, _ = simulate_pattern_trades(
        df, code="600519", signal_fn=signal_pattern_a, horizon=5, use_stop_loss=True
    )
    assert len(trades) == 1
    tr = trades[0]
    assert tr.stop_triggered is True
    assert tr.limit_down_blocked_days == 1
    assert tr.exit_date == df.iloc[68]["date"]
    assert tr.exit_price == 8.30


def test_monthly_block_bootstrap_reports_cluster_diagnostics():
    """Monthly block bootstrap must report CI range, distinct signal dates, top-3-month share & date-equal mean."""
    from renovate.analytics.backtest import SimulatedTrade

    trades = []
    # 60 trades clustered across 6 months (10 per month on 2 dates each)
    for m_idx in range(1, 7):
        for d_day in (5, 18):
            for s in range(5):
                ret = 3.0 if (m_idx % 2 == 1) else -2.0
                trades.append(
                    SimulatedTrade(
                        code=f"60000{s}",
                        board="10cm",
                        signal_date=f"2025-0{m_idx}-{d_day:02d}",
                        entry_date=f"2025-0{m_idx}-{d_day+1:02d}",
                        exit_date=f"2025-0{m_idx}-{d_day+6:02d}",
                        entry_price=10.0,
                        exit_price=10.0 * (1 + ret / 100.0),
                        gross_return_pct=ret + 0.2,
                        net_return_pct=ret,
                        horizon=5,
                    )
                )
    summary = summarize_trades(trades)
    assert summary["ci_method"] == "monthly_block_bootstrap"
    assert summary["distinct_signal_dates"] == 12
    assert summary["distinct_months"] == 6
    assert summary["top3_months_share_pct"] == 50.0
    assert summary["win_rate_ci95_range"] is not None
    lo, hi = summary["win_rate_ci95_range"]
    assert 0.0 <= lo <= summary["win_rate_pct"] <= hi <= 100.0
    assert summary["date_equal_mean_pct"] == 0.5


def test_p95_stop_slippage_and_strict_confirmation_margin():
    """p95 slippage must capture real gap risk (not diluted by ~90% zero-slip stops or 1 extreme outlier);
    is_edge_confirmed must reject a 0.1pp rounding-edge CI margin (e.g. 48.0 vs 47.9)."""
    from renovate.analytics.backtest import SimulatedTrade, is_edge_confirmed

    # 100 triggered stops: 90 fill at exact stop (0.0%), 9 gap -1.0%..-2.6%, 1 extreme outlier -15.0%
    slips = [0.0] * 90 + [-1.0, -1.2, -1.4, -1.6, -1.8, -2.0, -2.2, -2.4, -2.6, -15.0]
    trades = [
        SimulatedTrade(
            code="300476",
            board="20cm",
            signal_date="2025-05-06",
            entry_date="2025-05-07",
            exit_date="2025-05-09",
            entry_price=100.0,
            exit_price=92.0 * (1.0 + s / 100.0),
            gross_return_pct=-8.0 + s,
            net_return_pct=-8.2 + s,
            horizon=15,
            stop_triggered=True,
            stop_slippage_pct=s,
        )
        for s in slips
    ]
    summary = summarize_trades(trades)
    # 5th percentile of signed slippage sits around -1.8%, NOT diluted to ~-0.3% and NOT -15.0%!
    assert -2.5 <= summary["p95_stop_slippage_pct"] <= -1.5
    assert summary["worst_stop_slippage_pct"] == -15.0

    # Rounding-edge CI lower bound (48.0 vs baseline 47.9 = 0.1pp) MUST NOT be marked confirmed
    pat_edge = {"n": 1017, "distinct_signal_dates": 399, "win_rate_ci95_range": [48.0, 59.8]}
    base_edge = {"win_rate_pct": 47.9}
    diff_edge = {"mean_pp": 1.45, "median_pp": 1.23, "date_equal_mean_pp": 1.0}
    assert is_edge_confirmed(pat_edge, base_edge, diff_edge) is False

    # Clear margin (>= 1.0pp above baseline) IS confirmed
    pat_clear = {"n": 1017, "distinct_signal_dates": 399, "win_rate_ci95_range": [49.5, 61.0]}
    assert is_edge_confirmed(pat_clear, base_edge, diff_edge) is True


def test_batch4_broad_etf_surge_strictly_pit_and_rolling_p95():
    """Study 1: broad ETF share surge uses ONLY prior 60 days' P95 (never peeks ahead)."""
    from renovate.analytics.backtest import RadarValidationParams, evaluate_broad_etf_surge_study

    n = 160
    closes = [3500.0 + i * 2.0 for i in range(n)]
    opens = closes[:]
    highs = [c * 1.01 for c in closes]
    lows = [c * 0.99 for c in closes]
    vols = [1e8] * n
    idx_df = _make_df(opens, highs, lows, closes, vols, start="2025-01-02")
    dates = idx_df["date"].tolist()

    # Steady 0.1% daily share growth, with one huge +5.0% jump on day 80
    shares_by_date: dict[str, dict[str, float]] = {}
    sh = 100.0
    for i, d in enumerate(dates):
        if i == 80:
            sh *= 1.05
        else:
            sh *= 1.001
        shares_by_date[d] = {"510300": sh, "510310": sh * 0.5, "510050": sh * 0.4}

    res = evaluate_broad_etf_surge_study(
        csi300_index_df=idx_df,
        sse_shares_by_date=shares_by_date,
        radar_params=RadarValidationParams(etf_lookback_days=60, etf_surge_percentile=95.0),
    )
    oos = res["splits"]["out_of_sample"]
    assert oos["surge_signal_days_raw"] == 1
    assert oos["horizons"]["5d"]["pattern"]["n"] == 1
    assert oos["horizons"]["5d"]["pattern"]["distinct_signal_dates"] == 1
    assert oos["horizons"]["5d"]["pattern"]["date_range"] == [dates[80], dates[80]]


def test_batch4_main_fund_flow_rank_splits_surged_vs_not_surged():
    """Study 2: top-10% 5d fund flow splits signal days into surged (>=7%) and not_surged (<7%)."""
    from renovate.analytics.backtest import RadarValidationParams, evaluate_main_fund_flow_rank_study

    n = 60
    stock_dfs: dict[str, pd.DataFrame] = {}
    fflow_by_code: dict[str, list[tuple[str, float]]] = {}
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-06-04", periods=n)]

    for s_idx in range(10):
        code = f"60000{s_idx}"
        closes = [10.0] * n
        if s_idx == 0:
            # Top inflow stock #0 surges +8% on day 15
            closes[15] = 10.8
            for k in range(16, n):
                closes[k] = 11.2
        elif s_idx == 1:
            # Top inflow stock #1 stays flat (+1%) on day 30
            closes[30] = 10.1
            for k in range(31, n):
                closes[k] = 10.6
        opens = [closes[max(0, i - 1)] for i in range(n)]
        highs = [max(o, c) * 1.01 for o, c in zip(opens, closes)]
        lows = [min(o, c) * 0.99 for o, c in zip(opens, closes)]
        vols = [100000.0] * n
        df = _make_df(opens, highs, lows, closes, vols, start="2026-06-04")
        stock_dfs[code] = df

        ff = []
        for i, d in enumerate(dates):
            # Distinct baseline so stock #9 leads normal days; #0 leads ONLY on day 15 (+8%), #1 ONLY on day 30 (+1%)
            val = 1e6 * (s_idx + 1)
            if s_idx == 0 and i == 15:
                val = 9e8
            elif s_idx == 1 and i == 30:
                val = 9e8
            ff.append((d, val))
        fflow_by_code[code] = ff

    res = evaluate_main_fund_flow_rank_study(
        stock_dfs=stock_dfs,
        fflow_by_code=fflow_by_code,
        radar_params=RadarValidationParams(fflow_top_pct=0.10, fflow_min_cross_section=5, fflow_surged_pct_chg=7.0),
    )
    h5 = res["splits"]["out_of_sample"]["horizons"]["5d"]
    assert h5["all_top10pct"]["pattern"]["n"] >= 2
    assert h5["surged_ge_7pct"]["pattern"]["n"] >= 1
    assert h5["not_surged_lt_7pct"]["pattern"]["n"] >= 1
    assert "oos_confirmed" in res


def test_batch4_daily_late_session_proxy_is_strictly_pit():
    """Study 3: daily late-session proxy respects PIT invariance and triggers on close near high + mild vol."""
    from renovate.analytics.backtest import signal_late_session_daily_proxy

    n = 40
    opens = [10.0] * n
    highs = [10.2] * n
    lows = [9.8] * n
    closes = [10.0] * n
    vols = [100000.0] * n

    # Bar 25: close near high (CLV = 0.95), pct_chg = +2.0%, vol = 1.5x MA20 -> MUST trigger
    opens[25] = 10.0
    lows[25] = 9.9
    highs[25] = 10.22
    closes[25] = 10.20
    vols[25] = 155000.0

    df = _make_df(opens, highs, lows, closes, vols)
    assert signal_late_session_daily_proxy(df, 24) is False
    assert signal_late_session_daily_proxy(df, 25) is True

    # Appending extreme future bars must NEVER alter bar 25
    ext = _make_df(
        opens + [50.0] * 10,
        highs + [55.0] * 10,
        lows + [45.0] * 10,
        closes + [52.0] * 10,
        vols + [9e6] * 10,
    )
    assert signal_late_session_daily_proxy(ext, 25) is True


def test_tencent_kline_multi_host_failover_and_native_turnover(tmp_path):
    """If one Tencent host returns WAF 501, _fetch_tencent_kline fails over cleanly
    and parses native turnover_pct (col 7) + amount (col 8, 万元 -> 元) when present."""
    from datetime import date
    from types import SimpleNamespace
    from unittest.mock import patch

    from renovate.config import AppConfig
    from renovate.data.client import AShareDataClient

    cfg = AppConfig(cache_db_path=tmp_path / "c.sqlite3", journal_db_path=tmp_path / "j.sqlite3")
    client = AShareDataClient(cfg)
    called_urls: list[str] = []

    def fake_get(url, params=None, timeout=12.0, **kwargs):
        called_urls.append(url)
        if "proxy.finance.qq.com" in url:
            # Simulate primary host succeeding with native turnover & amount
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {
                    "code": 0,
                    "data": {
                        "sz002714": {
                            "qfqday": [
                                ["2026-11-26", "43.00", "43.50", "43.80", "42.90", "500000.00", {}, "1.50", "215000.00", ""],
                                ["2026-11-27", "43.55", "42.95", "43.55", "42.12", "546049.00", {}, "1.66", "232643.07", ""],
                            ]
                        }
                    },
                },
            )
        raise ConnectionError("should not be reached when primary succeeds")

    with patch.object(client._session, "get", side_effect=fake_get):
        df = client._fetch_tencent_kline("sz002714", years=1, end_date=date(2026, 11, 27), adjust="qfq")
    assert len(df) == 2
    assert df.iloc[-1]["turnover_pct"] == 1.66
    assert df.iloc[-1]["amount"] == 2326430700.0

    # Now test failover when proxy.finance.qq.com returns 501 -> falls over to ifzq.gtimg.cn
    failover_urls: list[str] = []

    def fake_failover(url, params=None, timeout=12.0, **kwargs):
        failover_urls.append(url)
        if "proxy.finance.qq.com" in url:
            raise RuntimeError("501 WAF")
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "code": 0,
                "data": {"sz002714": {"qfqday": [["2026-11-27", "43.55", "42.95", "43.55", "42.12", "546049.00"]]}},
            },
        )

    with patch.object(client._session, "get", side_effect=fake_failover):
        df2 = client._fetch_tencent_kline("sz002714", years=1, end_date=date(2026, 11, 27), adjust="qfq")
    assert len(df2) == 1
    assert any("proxy.finance.qq.com" in u for u in failover_urls)
    assert any("ifzq.gtimg.cn" in u for u in failover_urls)


def test_tencent_kline_mid_chunk_failure_raises_and_legacy_fqkline_ignores_extra_cols(tmp_path):
    """Review fix (b71d63d):
    1. If chunk 1 succeeds and chunk 2 fails on all 3 hosts, MUST raise (no silent mid-history gap!).
    2. Legacy `fqkline/get` MUST NOT misread bar[7]/bar[8] as turnover_pct/amount."""
    from datetime import date
    from types import SimpleNamespace
    from unittest.mock import patch
    import pytest

    from renovate.config import AppConfig
    from renovate.data.client import AShareDataClient

    cfg = AppConfig(cache_db_path=tmp_path / "c2.sqlite3", journal_db_path=tmp_path / "j2.sqlite3")
    client = AShareDataClient(cfg)

    # 1. Chunk 1 succeeds, chunk 2 fails across all hosts -> MUST raise RuntimeError!
    def fake_partial_fail(url, params=None, timeout=12.0, **kwargs):
        p = (params or {}).get("param", "")
        if "2022-" in p or "2023-" in p:
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"code": 0, "data": {"sz002714": {"qfqday": [["2023-05-05", "40", "41", "42", "39", "10000"]]}}},
            )
        raise ConnectionError("all hosts dead on later chunk")

    with patch.object(client._session, "get", side_effect=fake_partial_fail):
        with pytest.raises(RuntimeError, match="failed across all hosts"):
            client._fetch_tencent_kline("sz002714", years=4, end_date=date(2026, 11, 27), adjust="qfq")

    # 2. Legacy fqkline (ifzq.gtimg.cn) with extra columns at index 7/8 MUST NOT parse them as turnover/amount
    def fake_legacy_only(url, params=None, timeout=12.0, **kwargs):
        if "newfqkline" in url:
            raise ConnectionError("primary down")
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "code": 0,
                "data": {
                    "sz002714": {
                        "qfqday": [["2026-11-27", "43.55", "42.95", "43.55", "42.12", "546049.00", {}, "99.99", "888888"]]
                    }
                },
            },
        )

    with patch.object(client._session, "get", side_effect=fake_legacy_only):
        df_leg = client._fetch_tencent_kline("sz002714", years=1, end_date=date(2026, 11, 27), adjust="qfq")
    assert len(df_leg) == 1
    assert df_leg.iloc[0]["turnover_pct"] == 0.0
    assert df_leg.iloc[0]["amount"] == 0.0


def test_board_limit_pct_historical_st_rule():
    """Main-board ST stocks had ±5% before 2026-07-06 and ±10% on/after 2026-07-06."""
    assert board_limit_pct("002667", is_st=True, trade_date="2026-07-05") == 0.05
    assert board_limit_pct("600123", is_st=True, trade_date="2024-03-15") == 0.05
    assert board_limit_pct("002667", is_st=True, trade_date="2026-07-06") == 0.10
    assert board_limit_pct("002667", is_st=True, trade_date="2026-11-27") == 0.10
    assert board_limit_pct("002667", is_st=False, trade_date="2024-03-15") == 0.10
    assert board_limit_pct("300888", is_st=True, trade_date="2024-03-15") == 0.20
    assert board_limit_pct("688123", is_st=True, trade_date="2024-03-15") == 0.20
    assert board_limit_pct("920001", is_st=True, trade_date="2024-03-15") == 0.30
