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
        return _make_df([10.0, 10.2], [10.3, 10.4], [9.9, 10.0], [10.1, 10.3], [1000.0, 1100.0])

    client._fetch_em_kline = fake_em  # type: ignore[method-assign]
    client._fetch_tencent_kline = fake_tx  # type: ignore[method-assign]
    client._estimate_turnover_from_quote = lambda code, df: (df, True)  # type: ignore[method-assign]

    df1, est1 = client.fetch_daily_kline("600519", years=1)
    df2, est2 = client.fetch_daily_kline("000001", years=1)
    assert not df1.empty and est1 is True
    assert not df2.empty and est2 is True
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
