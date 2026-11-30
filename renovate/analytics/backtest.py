"""Point-in-time (PIT) empirical statistics & backtest engine (v0.2 Batch 1.5).

Design invariants:
1. All pattern parameters and execution assumptions live in frozen dataclasses
   (`PatternParams`, `ExecutionParams`) locked BEFORE running backtests.
2. Every signal function `signal(df, t) -> bool` strictly slices `df.iloc[: t + 1]`
   and NEVER accesses any bar > t (enforced by append-future-bars unit tests).
3. Backtests run on back-adjusted (`hfq`) prices to avoid additive forward-adjusted
   (`qfq`) near-zero / negative price distortion on high-dividend stocks.
4. Realistic A-share execution:
   - Signal at close of day `t` -> buy at open of day `t + 1`.
   - If `t + 1` opens at/near the board daily limit-up (+10% / +20% / +30%),
     the order cannot fill and is recorded in `skipped_limit_up`.
   - Two holding horizons (5 and 15 trading days) and two exit variants:
     hold-to-horizon and stop-loss (checked daily starting `t + 2` per A-share T+1).
   - One-word limit-down lock (`open == high == low <= prev_close * (1 - limit)`):
     cannot sell on a locked limit-down day; stop-loss carries forward to the
     first subsequent sellable day (`open[d']`).
   - Non-locked gap-down stop fills at `min(stop_price, open[d])`, recording
     exact stop slippage `(fill - stop) / stop * 100`.
   - Round-trip transaction cost = 0.2% (commission + 0.05% sell stamp tax + slippage).
   - 10-day non-overlapping cooldown after each signal.
5. Clustered-signal uncertainty via deterministic Monthly Block Bootstrap (95% CI),
   alongside distinct signal dates, top-3-month concentration, date-equal mean,
   and mean/median diff vs 10-day unconditional baseline.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd

from renovate.analytics.market_weather import aggregate_market_weather, evaluate_index_health


# ---------------------------------------------------------------------------
# Centralized locked parameters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PatternParams:
    """Locked rule parameters for Pattern A and Pattern B."""

    # Pattern A: 阴线不破底 + 温和放量 (down-candles open > close holding floor + mild vol)
    a_down_window: int = 4
    a_down_min_count: int = 2
    a_down_min_pct_chg: float = -4.0
    a_floor_window: int = 5
    a_prev_low_window: int = 15
    a_floor_tolerance: float = 0.985
    a_vol_short_window: int = 5
    a_vol_base_window: int = 20
    a_vol_min_ratio: float = 1.10

    # Pattern B: 极端超跌 + 缩量
    b_ma_window: int = 20
    b_ma_bias_max: float = -0.10
    b_high_window: int = 60
    b_drawdown_max: float = -0.20
    b_vol_window: int = 20
    b_vol_max_ratio: float = 0.85


@dataclass(frozen=True)
class ExecutionParams:
    """Locked execution & split parameters for reproducible evaluation."""

    horizons: tuple[int, ...] = (5, 15)
    cooldown_days: int = 10
    round_trip_cost: float = 0.002  # 0.2% round-trip (commission + 0.05% stamp tax + slippage)
    stop_loss_pct: float = 0.08  # 8% stop-loss for stop-loss variant
    warmup_bars: int = 60
    bootstrap_resamples: int = 2000
    bootstrap_seed: int = 20261129
    in_sample_start: str = "2021-01-01"
    in_sample_end: str = "2024-12-31"
    out_of_sample_start: str = "2025-01-01"
    out_of_sample_end: str = "2026-12-31"


DEFAULT_PATTERN_PARAMS = PatternParams()
DEFAULT_EXEC_PARAMS = ExecutionParams()

SignalFn = Callable[[pd.DataFrame, int, PatternParams], bool]


# ---------------------------------------------------------------------------
# Board rules
# ---------------------------------------------------------------------------


_MAIN_BOARD_ST_10PCT_EFFECTIVE_DATE = "2026-07-06"


def board_limit_pct(
    code: str,
    is_st: bool = False,
    trade_date: str | None = None,
) -> float:
    """Daily price-limit ratio by A-share board prefix and point-in-time ST rule.

    Per SSE/SZSE revised Trading Rules effective 2026-07-06, Main-Board ST / *ST
    daily limits changed from ±5% to ±10%. Historical dates before 2026-07-06
    keep ±5% for Main-Board ST; ChiNext/STAR stay ±20% and BSE stays ±30%.
    """
    c = str(code).strip()
    if c.startswith(("688", "689", "300", "301")):
        return 0.20
    if c.startswith(("92", "8", "4")):
        return 0.30
    if is_st and trade_date is not None and str(trade_date)[:10] < _MAIN_BOARD_ST_10PCT_EFFECTIVE_DATE:
        return 0.05
    return 0.10


def board_group(code: str) -> Literal["10cm", "20cm", "30cm"]:
    lim = board_limit_pct(code)
    if lim >= 0.29:
        return "30cm"
    if lim >= 0.19:
        return "20cm"
    return "10cm"


# ---------------------------------------------------------------------------
# Pure Point-in-Time signal functions (strictly uses rows <= t)
# ---------------------------------------------------------------------------


def _extract_ohlcv_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract float64 OHLCV + pct_chg arrays once per stock for fast PIT evaluation."""
    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    vols = df["volume"].to_numpy(dtype=np.float64)
    if "pct_chg" in df.columns:
        pcts = df["pct_chg"].to_numpy(dtype=np.float64)
    else:
        pcts = np.zeros_like(closes)
        if len(closes) > 1:
            pcts[1:] = (closes[1:] / np.maximum(closes[:-1], 1e-6) - 1.0) * 100.0
    return opens, highs, lows, closes, pcts, vols


def _signal_pattern_a_arrays(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    pcts: np.ndarray,
    vols: np.ndarray,
    t: int,
    params: PatternParams = DEFAULT_PATTERN_PARAMS,
) -> bool:
    """Array-level PIT implementation of Pattern A (strictly accesses indices <= t)."""
    min_req = max(params.a_vol_base_window, params.a_floor_window + params.a_prev_low_window, params.a_down_window)
    if t < min_req - 1 or t >= len(closes):
        return False

    end = t + 1  # exclusive upper bound; guarantees zero access past t
    # 1. Repeated down-candles (open > close) without crash bars
    s_down = end - params.a_down_window
    down_count = int(np.sum((opens[s_down:end] > closes[s_down:end]) & (pcts[s_down:end] > params.a_down_min_pct_chg)))
    if down_count < params.a_down_min_count:
        return False

    # 2. Holding platform floor (reject non-positive prices)
    f_start = end - params.a_floor_window
    p_start = f_start - params.a_prev_low_window
    recent_low = float(np.min(lows[f_start:end]))
    prev_low = float(np.min(lows[p_start:f_start]))
    if recent_low <= 0 or prev_low <= 0 or recent_low < prev_low * params.a_floor_tolerance:
        return False

    # 3. Mild volume expansion
    vol_short = float(np.mean(vols[end - params.a_vol_short_window : end]))
    vol_base = float(np.mean(vols[end - params.a_vol_base_window : end]))
    if vol_base <= 0 or vol_short < vol_base * params.a_vol_min_ratio:
        return False

    return True


def _signal_pattern_b_arrays(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    pcts: np.ndarray,
    vols: np.ndarray,
    t: int,
    params: PatternParams = DEFAULT_PATTERN_PARAMS,
) -> bool:
    """Array-level PIT implementation of Pattern B (strictly accesses indices <= t)."""
    min_req = max(params.b_ma_window, params.b_high_window, params.b_vol_window)
    if t < min_req - 1 or t >= len(closes):
        return False

    end = t + 1
    close_t = float(closes[t])
    if close_t <= 0 or float(np.min(lows[end - params.b_high_window : end])) <= 0:
        return False

    ma20 = float(np.mean(closes[end - params.b_ma_window : end]))
    if ma20 <= 0 or (close_t / ma20 - 1.0) > params.b_ma_bias_max:
        return False

    hi60 = float(np.max(highs[end - params.b_high_window : end]))
    if hi60 <= 0 or (close_t / hi60 - 1.0) > params.b_drawdown_max:
        return False

    vol_t = float(vols[t])
    vol_ma = float(np.mean(vols[end - params.b_vol_window : end]))
    if vol_ma <= 0 or vol_t > vol_ma * params.b_vol_max_ratio:
        return False

    return True


def signal_pattern_a(
    df: pd.DataFrame,
    t: int,
    params: PatternParams = DEFAULT_PATTERN_PARAMS,
) -> bool:
    """Pattern A: 阴线不破底 + 温和放量. Strictly uses `df.iloc[: t + 1]`."""
    if df is None or t < 0 or t >= len(df):
        return False
    sub = df.iloc[: t + 1]
    opens, highs, lows, closes, pcts, vols = _extract_ohlcv_arrays(sub)
    return _signal_pattern_a_arrays(opens, highs, lows, closes, pcts, vols, t, params)


def signal_pattern_b(
    df: pd.DataFrame,
    t: int,
    params: PatternParams = DEFAULT_PATTERN_PARAMS,
) -> bool:
    """Pattern B: 极端超跌 + 缩量. Strictly uses `df.iloc[: t + 1]`."""
    if df is None or t < 0 or t >= len(df):
        return False
    sub = df.iloc[: t + 1]
    opens, highs, lows, closes, pcts, vols = _extract_ohlcv_arrays(sub)
    return _signal_pattern_b_arrays(opens, highs, lows, closes, pcts, vols, t, params)


_FAST_SIGNAL_MAP: dict[SignalFn, Callable[..., bool]] = {
    signal_pattern_a: _signal_pattern_a_arrays,
    signal_pattern_b: _signal_pattern_b_arrays,
}

PATTERN_REGISTRY: dict[str, tuple[str, SignalFn]] = {
    "pattern_a": ("形态A · 阴线不破底 + 温和放量", signal_pattern_a),
    "pattern_b": ("形态B · 极端超跌 + 缩量", signal_pattern_b),
}


# ---------------------------------------------------------------------------
# Trade simulation & statistical aggregation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimulatedTrade:
    code: str
    board: Literal["10cm", "20cm", "30cm"]
    signal_date: str
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    gross_return_pct: float
    net_return_pct: float
    horizon: int
    stop_triggered: bool = False
    stop_price: float | None = None
    stop_slippage_pct: float | None = None  # (fill - stop) / stop * 100, <= 0 on gap-through
    limit_down_blocked_days: int = 0
    locked_at_exit: bool = False


def _is_limit_up_open(prev_close: float, open_price: float, code: str) -> bool:
    if prev_close <= 0:
        return False
    limit = board_limit_pct(code)
    return open_price >= prev_close * (1.0 + limit - 0.003)


def _is_locked_limit_down(
    prev_close: float,
    day_open: float,
    day_high: float,
    day_low: float,
    code: str,
) -> bool:
    """True when a bar is locked one-word limit-down (open == high == low == limit-down)."""
    if prev_close <= 0 or day_open <= 0:
        return False
    limit = board_limit_pct(code)
    is_one_word = abs(day_high - day_low) <= max(day_open * 0.0005, 0.015)
    at_limit_down = day_open <= prev_close * (1.0 - limit + 0.003)
    return is_one_word and at_limit_down


def _execute_single_trade_arrays(
    dates: list[str],
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    code: str,
    signal_idx: int,
    horizon: int,
    use_stop_loss: bool,
    exec_params: ExecutionParams,
) -> tuple[SimulatedTrade | None, bool]:
    """Execute one trade triggered at `signal_idx` close on pre-extracted arrays."""
    entry_idx = signal_idx + 1
    exit_idx = entry_idx + horizon
    if exit_idx >= len(closes):
        return None, False

    prev_close = float(closes[signal_idx])
    entry_open = float(opens[entry_idx])
    if prev_close <= 0 or entry_open <= 0:
        return None, False

    # Reject non-positive prices anywhere in trade window
    if (
        float(np.min(opens[entry_idx : exit_idx + 1])) <= 0
        or float(np.min(lows[entry_idx : exit_idx + 1])) <= 0
        or float(np.min(closes[entry_idx : exit_idx + 1])) <= 0
    ):
        return None, False

    if _is_limit_up_open(prev_close, entry_open, code):
        return None, True

    actual_exit_idx = exit_idx
    exit_price = float(closes[exit_idx])
    stop_triggered = False
    stop_price: float | None = None
    stop_slippage_pct: float | None = None
    limit_down_blocked_days = 0
    locked_at_exit = False

    if use_stop_loss:
        stop_price = entry_open * (1.0 - exec_params.stop_loss_pct)
        stop_pending = False
        carried_over = False
        # A-share T+1: earliest sellable day is entry_idx + 1
        for d in range(entry_idx + 1, exit_idx + 1):
            day_open = float(opens[d])
            day_high = float(highs[d])
            day_low = float(lows[d])
            prior_close = float(closes[d - 1])

            if not stop_pending and day_low <= stop_price:
                stop_pending = True

            if stop_pending:
                if _is_locked_limit_down(prior_close, day_open, day_high, day_low, code):
                    limit_down_blocked_days += 1
                    carried_over = True
                    continue
                # First sellable day:
                # - If carried over from an earlier locked limit-down, exit at market open.
                # - Otherwise fill at min(stop_price, day_open) for overnight gap-down.
                exit_price = day_open if carried_over else min(stop_price, day_open)
                actual_exit_idx = d
                stop_triggered = True
                stop_slippage_pct = round((exit_price / stop_price - 1.0) * 100.0, 3)
                break
        else:
            if stop_pending:
                # Still locked limit-down through the end of the horizon window;
                # search past exit_idx for first unlock day, or mark locked_at_exit.
                unlocked = False
                for d_ext in range(exit_idx + 1, min(len(closes), exit_idx + 15)):
                    o_ext = float(opens[d_ext])
                    h_ext = float(highs[d_ext])
                    l_ext = float(lows[d_ext])
                    pc_ext = float(closes[d_ext - 1])
                    if o_ext <= 0:
                        break
                    if _is_locked_limit_down(pc_ext, o_ext, h_ext, l_ext, code):
                        limit_down_blocked_days += 1
                        continue
                    exit_price = o_ext
                    actual_exit_idx = d_ext
                    stop_triggered = True
                    stop_slippage_pct = round((exit_price / stop_price - 1.0) * 100.0, 3)
                    unlocked = True
                    break
                if not unlocked:
                    locked_at_exit = True
                    stop_triggered = True
                    exit_price = float(closes[exit_idx])
                    stop_slippage_pct = round((exit_price / stop_price - 1.0) * 100.0, 3)

    gross_ret = (exit_price / entry_open - 1.0) * 100.0
    net_ret = gross_ret - exec_params.round_trip_cost * 100.0

    trade = SimulatedTrade(
        code=code,
        board=board_group(code),
        signal_date=dates[signal_idx],
        entry_date=dates[entry_idx],
        exit_date=dates[actual_exit_idx],
        entry_price=round(entry_open, 4),
        exit_price=round(exit_price, 4),
        gross_return_pct=round(gross_ret, 3),
        net_return_pct=round(net_ret, 3),
        horizon=horizon,
        stop_triggered=stop_triggered,
        stop_price=round(stop_price, 4) if stop_price is not None else None,
        stop_slippage_pct=stop_slippage_pct,
        limit_down_blocked_days=limit_down_blocked_days,
        locked_at_exit=locked_at_exit,
    )
    return trade, False


def simulate_pattern_trades(
    df: pd.DataFrame,
    code: str,
    signal_fn: SignalFn,
    horizon: int,
    use_stop_loss: bool = False,
    date_start: str | None = None,
    date_end: str | None = None,
    pattern_params: PatternParams = DEFAULT_PATTERN_PARAMS,
    exec_params: ExecutionParams = DEFAULT_EXEC_PARAMS,
) -> tuple[list[SimulatedTrade], int]:
    """Run non-overlapping trade simulation for one stock & signal function."""
    if df is None or len(df) < exec_params.warmup_bars + horizon + 2:
        return [], 0

    df_sorted = df.sort_values("date").reset_index(drop=True)
    dates = df_sorted["date"].astype(str).str.slice(0, 10).tolist()
    opens, highs, lows, closes, pcts, vols = _extract_ohlcv_arrays(df_sorted)
    fast_fn = _FAST_SIGNAL_MAP.get(signal_fn)

    trades: list[SimulatedTrade] = []
    skipped_limit_up = 0
    last_signal_idx = -10**9

    for t in range(exec_params.warmup_bars, len(df_sorted) - horizon - 1):
        d = dates[t]
        if date_start and d < date_start:
            continue
        if date_end and d > date_end:
            continue
        if t - last_signal_idx < exec_params.cooldown_days:
            continue
        fired = (
            fast_fn(opens, highs, lows, closes, pcts, vols, t, pattern_params)
            if fast_fn is not None
            else signal_fn(df_sorted, t, pattern_params)
        )
        if not fired:
            continue

        last_signal_idx = t
        trade, skipped = _execute_single_trade_arrays(
            dates, opens, highs, lows, closes, code, t, horizon, use_stop_loss, exec_params
        )
        if skipped:
            skipped_limit_up += 1
        elif trade is not None:
            trades.append(trade)

    return trades, skipped_limit_up


def simulate_baseline_trades(
    df: pd.DataFrame,
    code: str,
    horizon: int,
    use_stop_loss: bool = False,
    date_start: str | None = None,
    date_end: str | None = None,
    exec_params: ExecutionParams = DEFAULT_EXEC_PARAMS,
) -> tuple[list[SimulatedTrade], int]:
    """Unconditional baseline: sample every `cooldown_days` trading days on same stock & range."""
    if df is None or len(df) < exec_params.warmup_bars + horizon + 2:
        return [], 0

    df_sorted = df.sort_values("date").reset_index(drop=True)
    dates = df_sorted["date"].astype(str).str.slice(0, 10).tolist()
    opens, highs, lows, closes, _, _ = _extract_ohlcv_arrays(df_sorted)

    eligible = [
        t
        for t in range(exec_params.warmup_bars, len(df_sorted) - horizon - 1)
        if (not date_start or dates[t] >= date_start) and (not date_end or dates[t] <= date_end)
    ]
    if not eligible:
        return [], 0

    trades: list[SimulatedTrade] = []
    skipped_limit_up = 0
    for idx_pos in range(0, len(eligible), exec_params.cooldown_days):
        t = eligible[idx_pos]
        trade, skipped = _execute_single_trade_arrays(
            dates, opens, highs, lows, closes, code, t, horizon, use_stop_loss, exec_params
        )
        if skipped:
            skipped_limit_up += 1
        elif trade is not None:
            trades.append(trade)

    return trades, skipped_limit_up


def _monthly_block_bootstrap_ci(
    trades: list[SimulatedTrade],
    n_boot: int = 2000,
    seed: int = 20261129,
) -> tuple[list[float] | None, str]:
    """Cluster-robust 95% win-rate CI by resampling whole `YYYY-MM` blocks with replacement."""
    by_month: dict[str, list[float]] = defaultdict(list)
    for tr in trades:
        by_month[tr.signal_date[:7]].append(1.0 if tr.net_return_pct > 0.0 else 0.0)

    months = sorted(by_month.keys())
    if len(months) >= 3:
        wins_per_m = np.array([sum(by_month[m]) for m in months], dtype=np.float64)
        cnt_per_m = np.array([len(by_month[m]) for m in months], dtype=np.float64)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(months), size=(n_boot, len(months)))
        boot_wins = wins_per_m[idx].sum(axis=1)
        boot_cnts = cnt_per_m[idx].sum(axis=1)
        boot_rates = (boot_wins / np.maximum(boot_cnts, 1.0)) * 100.0
        lo, hi = np.percentile(boot_rates, [2.5, 97.5])
        return [round(float(lo), 1), round(float(hi), 1)], "monthly_block_bootstrap"

    # Fall back to signal-date block bootstrap if fewer than 3 distinct months exist
    by_day: dict[str, list[float]] = defaultdict(list)
    for tr in trades:
        by_day[tr.signal_date].append(1.0 if tr.net_return_pct > 0.0 else 0.0)
    days = sorted(by_day.keys())
    if len(days) >= 3:
        wins_per_d = np.array([sum(by_day[d]) for d in days], dtype=np.float64)
        cnt_per_d = np.array([len(by_day[d]) for d in days], dtype=np.float64)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(days), size=(n_boot, len(days)))
        boot_rates = (wins_per_d[idx].sum(axis=1) / np.maximum(cnt_per_d[idx].sum(axis=1), 1.0)) * 100.0
        lo, hi = np.percentile(boot_rates, [2.5, 97.5])
        return [round(float(lo), 1), round(float(hi), 1)], "daily_block_bootstrap"

    return None, "insufficient_blocks"


def summarize_trades(
    trades: list[SimulatedTrade],
    skipped_limit_up: int = 0,
    exec_params: ExecutionParams = DEFAULT_EXEC_PARAMS,
) -> dict[str, Any]:
    """Compute distribution stats + monthly block bootstrap 95% CI + clustering diagnostics."""
    n = len(trades)
    if n == 0:
        return {
            "n": 0,
            "distinct_signal_dates": 0,
            "distinct_months": 0,
            "top3_months_share_pct": None,
            "top3_months": [],
            "skipped_limit_up": skipped_limit_up,
            "insufficient_sample": True,
            "win_rate_pct": None,
            "win_rate_ci95_range": None,
            "ci_method": "insufficient_blocks",
            "median_pct": None,
            "mean_pct": None,
            "date_equal_mean_pct": None,
            "p10_pct": None,
            "worst_pct": None,
            "best_pct": None,
            "stop_triggered_count": 0,
            "stop_triggered_pct": None,
            "stop_gap_through_count": 0,
            "limit_down_blocked_trades": 0,
            "avg_stop_slippage_pct": None,
            "p95_stop_slippage_pct": None,
            "worst_stop_slippage_pct": None,
            "date_range": None,
        }

    rets = np.array([tr.net_return_pct for tr in trades], dtype=np.float64)
    win_rate = float(np.mean(rets > 0.0) * 100.0)
    ci_range, ci_method = _monthly_block_bootstrap_ci(
        trades,
        n_boot=exec_params.bootstrap_resamples,
        seed=exec_params.bootstrap_seed,
    )

    # Clustering & equal-date mean diagnostics
    by_date: dict[str, list[float]] = defaultdict(list)
    month_counts: Counter[str] = Counter()
    for tr in trades:
        by_date[tr.signal_date].append(tr.net_return_pct)
        month_counts[tr.signal_date[:7]] += 1

    date_means = [float(np.mean(vals)) for vals in by_date.values()]
    top3 = month_counts.most_common(3)
    top3_share = round(sum(cnt for _, cnt in top3) / n * 100.0, 1)

    stopped = [tr for tr in trades if tr.stop_triggered]
    slips = [tr.stop_slippage_pct for tr in stopped if tr.stop_slippage_pct is not None]
    gap_through = sum(1 for s in slips if s < -0.001)
    ld_blocked = sum(1 for tr in trades if tr.limit_down_blocked_days > 0)

    sig_dates = sorted(by_date.keys())
    return {
        "n": n,
        "distinct_signal_dates": len(sig_dates),
        "distinct_months": len(month_counts),
        "top3_months_share_pct": top3_share,
        "top3_months": [[m, c] for m, c in top3],
        "skipped_limit_up": skipped_limit_up,
        "insufficient_sample": False,
        "win_rate_pct": round(win_rate, 1),
        "win_rate_ci95_range": ci_range,
        "ci_method": ci_method,
        "median_pct": round(float(np.median(rets)), 2),
        "mean_pct": round(float(np.mean(rets)), 2),
        "date_equal_mean_pct": round(float(np.mean(date_means)), 2),
        "p10_pct": round(float(np.percentile(rets, 10)), 2),
        "worst_pct": round(float(np.min(rets)), 2),
        "best_pct": round(float(np.max(rets)), 2),
        "stop_triggered_count": len(stopped),
        "stop_triggered_pct": round(len(stopped) / n * 100.0, 1),
        "stop_gap_through_count": gap_through,
        "limit_down_blocked_trades": ld_blocked,
        "avg_stop_slippage_pct": round(float(np.mean(slips)), 2) if slips else 0.0,
        "p95_stop_slippage_pct": round(float(np.percentile(slips, 5)), 2) if slips else 0.0,
        "worst_stop_slippage_pct": round(float(np.min(slips)), 2) if slips else 0.0,
        "date_range": [sig_dates[0], sig_dates[-1]],
    }


def compute_diff_vs_baseline(pattern_stats: dict[str, Any], baseline_stats: dict[str, Any]) -> dict[str, float | None]:
    """Compute `pattern - baseline` differences across win rate, median, mean, date-equal mean, p10, worst."""
    keys = [
        ("win_rate_pct", "win_rate_pp"),
        ("median_pct", "median_pp"),
        ("mean_pct", "mean_pp"),
        ("date_equal_mean_pct", "date_equal_mean_pp"),
        ("p10_pct", "p10_pp"),
        ("worst_pct", "worst_pp"),
    ]
    out: dict[str, float | None] = {}
    for src, dst in keys:
        pv = pattern_stats.get(src)
        bv = baseline_stats.get(src)
        out[dst] = round(float(pv) - float(bv), 2) if (pv is not None and bv is not None) else None
    return out


def is_edge_confirmed(pattern_stats: dict[str, Any], baseline_stats: dict[str, Any], diff: dict[str, Any]) -> bool:
    """Strict empirical confirmation gate: requires cluster-robust CI >= baseline + 1.0pp AND positive mean/median/date-equal diff."""
    ci = pattern_stats.get("win_rate_ci95_range")
    base_wr = baseline_stats.get("win_rate_pct")
    if (
        pattern_stats.get("n", 0) < 30
        or pattern_stats.get("distinct_signal_dates", 0) < 15
        or not ci
        or base_wr is None
    ):
        return False
    # Require >= 1.0pp margin above baseline so 0.1pp rounding / bootstrap jitter is never called confirmed
    return (
        float(ci[0]) >= float(base_wr) + 1.0
        and (diff.get("mean_pp") or -999) > 0
        and (diff.get("median_pp") or -999) > 0
        and (diff.get("date_equal_mean_pp") or -999) > 0
    )


def evaluate_pattern_on_universe(
    stock_dfs: dict[str, pd.DataFrame],
    pattern_key: str,
    date_start: str | None = None,
    date_end: str | None = None,
    pattern_params: PatternParams = DEFAULT_PATTERN_PARAMS,
    exec_params: ExecutionParams = DEFAULT_EXEC_PARAMS,
    include_board_breakdown: bool = False,
) -> dict[str, Any]:
    """Evaluate one pattern across a 1-stock or multi-stock universe vs unconditional baseline."""
    if pattern_key not in PATTERN_REGISTRY:
        raise ValueError(f"Unknown pattern: {pattern_key}")
    label, signal_fn = PATTERN_REGISTRY[pattern_key]

    results_by_horizon: dict[str, Any] = {}
    for horizon in exec_params.horizons:
        horizon_entry: dict[str, Any] = {}
        for variant_name, use_stop in (("hold", False), ("stop_loss", True)):
            pat_trades: list[SimulatedTrade] = []
            pat_skipped = 0
            base_trades: list[SimulatedTrade] = []
            base_skipped = 0

            for code, df in stock_dfs.items():
                pt, ps = simulate_pattern_trades(
                    df=df,
                    code=code,
                    signal_fn=signal_fn,
                    horizon=horizon,
                    use_stop_loss=use_stop,
                    date_start=date_start,
                    date_end=date_end,
                    pattern_params=pattern_params,
                    exec_params=exec_params,
                )
                bt, bs = simulate_baseline_trades(
                    df=df,
                    code=code,
                    horizon=horizon,
                    use_stop_loss=use_stop,
                    date_start=date_start,
                    date_end=date_end,
                    exec_params=exec_params,
                )
                pat_trades.extend(pt)
                pat_skipped += ps
                base_trades.extend(bt)
                base_skipped += bs

            pat_summary = summarize_trades(pat_trades, pat_skipped, exec_params)
            base_summary = summarize_trades(base_trades, base_skipped, exec_params)
            diff = compute_diff_vs_baseline(pat_summary, base_summary)
            confirmed = is_edge_confirmed(pat_summary, base_summary, diff)
            variant_payload: dict[str, Any] = {
                "pattern": pat_summary,
                "baseline": base_summary,
                "diff": diff,
                "statistically_confirmed": confirmed,
            }

            if include_board_breakdown:
                by_board: dict[str, Any] = {}
                for b_grp in ("10cm", "20cm", "30cm"):
                    b_pat = [tr for tr in pat_trades if tr.board == b_grp]
                    b_base = [tr for tr in base_trades if tr.board == b_grp]
                    if b_pat or b_base:
                        bp_s = summarize_trades(b_pat, 0, exec_params)
                        bb_s = summarize_trades(b_base, 0, exec_params)
                        by_board[b_grp] = {
                            "pattern": bp_s,
                            "baseline": bb_s,
                            "diff": compute_diff_vs_baseline(bp_s, bb_s),
                        }
                variant_payload["by_board"] = by_board

            horizon_entry[variant_name] = variant_payload

        results_by_horizon[f"{horizon}d"] = horizon_entry

    return {
        "pattern_key": pattern_key,
        "pattern_label": label,
        "stock_count": len(stock_dfs),
        "window": [date_start, date_end],
        "horizons": results_by_horizon,
    }


def evaluate_stock_full_report(
    code: str,
    name: str,
    df: pd.DataFrame,
    pattern_params: PatternParams = DEFAULT_PATTERN_PARAMS,
    exec_params: ExecutionParams = DEFAULT_EXEC_PARAMS,
) -> dict[str, Any]:
    """Generate full, in-sample (2021-2024), and out-of-sample (2025-2026) report for 1 stock."""
    splits = {
        "in_sample": (exec_params.in_sample_start, exec_params.in_sample_end),
        "out_of_sample": (exec_params.out_of_sample_start, exec_params.out_of_sample_end),
        "full": (exec_params.in_sample_start, exec_params.out_of_sample_end),
    }
    patterns_out: dict[str, Any] = {}
    for pkey in PATTERN_REGISTRY:
        patterns_out[pkey] = {
            split_name: evaluate_pattern_on_universe(
                stock_dfs={code: df},
                pattern_key=pkey,
                date_start=ds,
                date_end=de,
                pattern_params=pattern_params,
                exec_params=exec_params,
            )
            for split_name, (ds, de) in splits.items()
        }

    latest_idx = len(df) - 1
    latest_signals = {
        pkey: bool(fn(df, latest_idx, pattern_params))
        for pkey, (_, fn) in PATTERN_REGISTRY.items()
    }
    return {
        "code": code,
        "name": name,
        "board": board_group(code),
        "bars": len(df),
        "data_date_range": [str(df["date"].iloc[0])[:10], str(df["date"].iloc[-1])[:10]] if not df.empty else None,
        "latest_signals": latest_signals,
        "patterns": patterns_out,
    }


# ---------------------------------------------------------------------------
# Market Veto (`veto_active`) sensitivity backtest on CSI 300
# ---------------------------------------------------------------------------


def evaluate_market_veto_sensitivity(
    index_dfs: dict[str, tuple[str, pd.DataFrame]],
    target_index_code: str = "000300",
    exec_params: ExecutionParams = DEFAULT_EXEC_PARAMS,
) -> dict[str, Any]:
    """Evaluate CSI 300 forward 5d/15d returns when `veto_active` is True vs False."""
    if target_index_code not in index_dfs:
        raise ValueError(f"Missing target index {target_index_code} in index_dfs")

    norm_dfs: dict[str, tuple[str, pd.DataFrame]] = {}
    for code, (name, raw_df) in index_dfs.items():
        sdf = raw_df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
        norm_dfs[code] = (name, sdf)

    _, csi300_df = norm_dfs[target_index_code]
    csi_dates = csi300_df["date"].astype(str).str.slice(0, 10).tolist()
    csi_opens, csi_highs, csi_lows, csi_closes, _, _ = _extract_ohlcv_arrays(csi300_df)

    date_pos_maps: dict[str, dict[str, int]] = {}
    for code, (_, sdf) in norm_dfs.items():
        s_dates = sdf["date"].astype(str).str.slice(0, 10).tolist()
        date_pos_maps[code] = {d: i for i, d in enumerate(s_dates)}

    veto_flags: list[bool | None] = [None] * len(csi_dates)
    for t in range(exec_params.warmup_bars, len(csi_dates)):
        d = csi_dates[t]
        idx_items = []
        for code, (name, sdf) in norm_dfs.items():
            pos = date_pos_maps[code].get(d)
            if pos is None or pos < 20:
                continue
            item = evaluate_index_health(code, name, sdf.iloc[: pos + 1])
            if item is not None:
                idx_items.append(item)
        if idx_items:
            weather = aggregate_market_weather(as_of_date=d, is_historical=True, indices=idx_items)
            veto_flags[t] = weather.veto_active

    splits = {
        "in_sample": (exec_params.in_sample_start, exec_params.in_sample_end),
        "out_of_sample": (exec_params.out_of_sample_start, exec_params.out_of_sample_end),
        "full": (exec_params.in_sample_start, exec_params.out_of_sample_end),
    }

    report: dict[str, Any] = {
        "target_index": target_index_code,
        "data_date_range": [csi_dates[0], csi_dates[-1]] if csi_dates else None,
        "interpretation_note": (
            "无统计证据表明大盘红牌（MA60 破位）能有效预测后续下跌或降低回撤："
            "各组样本量仅数十笔、置信区间大幅重叠，且 2021–2024 样本内红牌日后续收益并未弱于非红牌日。"
        ),
        "splits": {},
    }

    for split_name, (ds, de) in splits.items():
        valid_days = [
            t
            for t in range(exec_params.warmup_bars, len(csi_dates))
            if veto_flags[t] is not None and ds <= csi_dates[t] <= de
        ]
        veto_day_count = sum(1 for t in valid_days if veto_flags[t] is True)
        non_veto_day_count = sum(1 for t in valid_days if veto_flags[t] is False)

        horizon_out: dict[str, Any] = {}
        for h in exec_params.horizons:
            veto_trades: list[SimulatedTrade] = []
            non_veto_trades: list[SimulatedTrade] = []
            last_v = -10**9
            last_nv = -10**9

            for t in valid_days:
                if t + 1 + h >= len(csi_dates):
                    continue
                if veto_flags[t] is True:
                    if t - last_v >= exec_params.cooldown_days:
                        last_v = t
                        tr, _ = _execute_single_trade_arrays(
                            csi_dates, csi_opens, csi_highs, csi_lows, csi_closes, target_index_code, t, h, False, exec_params
                        )
                        if tr is not None:
                            veto_trades.append(tr)
                elif veto_flags[t] is False:
                    if t - last_nv >= exec_params.cooldown_days:
                        last_nv = t
                        tr, _ = _execute_single_trade_arrays(
                            csi_dates, csi_opens, csi_highs, csi_lows, csi_closes, target_index_code, t, h, False, exec_params
                        )
                        if tr is not None:
                            non_veto_trades.append(tr)

            v_sum = summarize_trades(veto_trades, 0, exec_params)
            nv_sum = summarize_trades(non_veto_trades, 0, exec_params)
            horizon_out[f"{h}d"] = {
                "veto_active": v_sum,
                "veto_inactive": nv_sum,
                "diff_veto_minus_normal": compute_diff_vs_baseline(v_sum, nv_sum),
            }

        report["splits"][split_name] = {
            "window": [ds, de],
            "total_trading_days": len(valid_days),
            "veto_active_days": veto_day_count,
            "veto_active_pct": round(veto_day_count / len(valid_days) * 100.0, 1) if valid_days else None,
            "veto_inactive_days": non_veto_day_count,
            "horizons": horizon_out,
        }

    return report


def export_params_metadata(
    pattern_params: PatternParams = DEFAULT_PATTERN_PARAMS,
    exec_params: ExecutionParams = DEFAULT_EXEC_PARAMS,
) -> dict[str, Any]:
    return {
        "pattern_params": asdict(pattern_params),
        "execution_params": asdict(exec_params),
    }


# ---------------------------------------------------------------------------
# Batch 4: Empirical Validation of Radar Signals (ETF Surge, Fund Flow, Late Proxy)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RadarValidationParams:
    """Locked parameters for Batch 4 empirical validation of radar signals."""

    # Study 1: Broad-based ETF single-day share surge -> CSI 300 forward 5d / 15d
    etf_codes: tuple[str, ...] = ("510300", "510310", "510050")
    etf_lookback_days: int = 60
    etf_surge_percentile: float = 95.0

    # Study 2: Individual stock 5-day main-force net inflow top-10% cross-sectional rank
    fflow_sum_days: int = 5
    fflow_top_pct: float = 0.10
    fflow_min_cross_section: int = 50
    fflow_surged_pct_chg: float = 7.0

    # Study 3: Daily late-session mild-accumulation proxy (尾盘代理指标：日线版)
    late_clv_min: float = 0.80        # (close - low) / (high - low) >= 0.80
    late_pct_chg_min: float = -2.0
    late_pct_chg_max: float = 4.0
    late_vol_window: int = 20
    late_vol_min_ratio: float = 1.15
    late_vol_max_ratio: float = 2.20


DEFAULT_RADAR_PARAMS = RadarValidationParams()


def _signal_late_session_daily_proxy_arrays(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    pcts: np.ndarray,
    vols: np.ndarray,
    t: int,
    params: RadarValidationParams = DEFAULT_RADAR_PARAMS,
) -> bool:
    """Array-level PIT implementation of daily late-session proxy (strictly <= t)."""
    if t < params.late_vol_window - 1 or t >= len(closes):
        return False
    hi = float(highs[t])
    lo = float(lows[t])
    cl = float(closes[t])
    if lo <= 0 or hi <= lo or cl <= 0:
        return False
    clv = (cl - lo) / (hi - lo)
    if clv < params.late_clv_min:
        return False
    chg = float(pcts[t])
    if not (params.late_pct_chg_min <= chg <= params.late_pct_chg_max):
        return False
    vol_t = float(vols[t])
    vol_ma = float(np.mean(vols[t + 1 - params.late_vol_window : t + 1]))
    if vol_ma <= 0:
        return False
    vr = vol_t / vol_ma
    return params.late_vol_min_ratio <= vr <= params.late_vol_max_ratio


def signal_late_session_daily_proxy(
    df: pd.DataFrame,
    t: int,
    params: RadarValidationParams = DEFAULT_RADAR_PARAMS,
) -> bool:
    """Daily proxy for late-session mild buying: close in top 20% of range, -2%..+4% move, 1.15x..2.20x vol."""
    if df is None or t < 0 or t >= len(df):
        return False
    sub = df.iloc[: t + 1]
    opens, highs, lows, closes, pcts, vols = _extract_ohlcv_arrays(sub)
    return _signal_late_session_daily_proxy_arrays(opens, highs, lows, closes, pcts, vols, t, params)


def evaluate_broad_etf_surge_study(
    csi300_index_df: pd.DataFrame,
    sse_shares_by_date: dict[str, dict[str, float]],
    radar_params: RadarValidationParams = DEFAULT_RADAR_PARAMS,
    exec_params: ExecutionParams = DEFAULT_EXEC_PARAMS,
) -> dict[str, Any]:
    """Study 1: CSI 300 forward 5d/15d returns after broad-ETF daily share growth > prior-60d P95.

    Strictly PIT: rolling P95 uses ONLY the prior `etf_lookback_days` valid daily share growth
    observations strictly before day `t`. Buys CSI 300 (`000300`) at day `t + 1` open.
    """
    if csi300_index_df is None or csi300_index_df.empty:
        return {"error": "CSI 300 index dataframe is empty"}

    df_sorted = csi300_index_df.sort_values("date").reset_index(drop=True)
    dates = df_sorted["date"].astype(str).str.slice(0, 10).tolist()
    opens, highs, lows, closes, _, _ = _extract_ohlcv_arrays(df_sorted)

    etf_codes = radar_params.etf_codes
    agg_shares: list[float | None] = []
    for d in dates:
        day_map = sse_shares_by_date.get(d)
        if day_map and all((c in day_map and day_map[c] > 0) for c in etf_codes):
            agg_shares.append(sum(float(day_map[c]) for c in etf_codes))
        else:
            agg_shares.append(None)

    # Daily share growth rate (%) strictly between consecutive trading days
    growth_pct: list[float | None] = [None] * len(dates)
    for i in range(1, len(dates)):
        if agg_shares[i] is not None and agg_shares[i - 1] is not None and agg_shares[i - 1] > 0:
            growth_pct[i] = (agg_shares[i] / agg_shares[i - 1] - 1.0) * 100.0

    # Strictly PIT surge flag: growth_pct[t] > 0 AND > percentile(prior 60 valid growth_pcts strictly < t)
    surge_flags: list[bool] = [False] * len(dates)
    valid_history: list[float] = []
    for t in range(len(dates)):
        g = growth_pct[t]
        if g is not None:
            if len(valid_history) >= radar_params.etf_lookback_days:
                window = valid_history[-radar_params.etf_lookback_days :]
                p_thresh = float(np.percentile(window, radar_params.etf_surge_percentile))
                if g > 0.0 and g > p_thresh + 1e-9:
                    surge_flags[t] = True
            valid_history.append(g)

    splits = {
        "in_sample": (exec_params.in_sample_start, exec_params.in_sample_end),
        "out_of_sample": (exec_params.out_of_sample_start, exec_params.out_of_sample_end),
        "full": (exec_params.in_sample_start, exec_params.out_of_sample_end),
    }

    split_results: dict[str, Any] = {}
    for split_name, (ds, de) in splits.items():
        horizon_out: dict[str, Any] = {}
        eligible_indices = [
            t for t in range(len(dates))
            if ds <= dates[t] <= de and growth_pct[t] is not None
        ]
        surge_day_count = sum(1 for t in eligible_indices if surge_flags[t])

        for h in exec_params.horizons:
            pat_trades: list[SimulatedTrade] = []
            last_sig = -10**9
            for t in eligible_indices:
                if t + 1 + h >= len(dates):
                    continue
                if not surge_flags[t] or (t - last_sig < exec_params.cooldown_days):
                    continue
                last_sig = t
                tr, _ = _execute_single_trade_arrays(
                    dates, opens, highs, lows, closes, "000300", t, h, False, exec_params
                )
                if tr is not None:
                    pat_trades.append(tr)

            base_trades, base_skipped = simulate_baseline_trades(
                df=df_sorted,
                code="000300",
                horizon=h,
                use_stop_loss=False,
                date_start=ds,
                date_end=de,
                exec_params=exec_params,
            )
            pat_s = summarize_trades(pat_trades, 0, exec_params)
            base_s = summarize_trades(base_trades, base_skipped, exec_params)
            diff = compute_diff_vs_baseline(pat_s, base_s)
            confirmed = is_edge_confirmed(pat_s, base_s, diff)
            horizon_out[f"{h}d"] = {
                "pattern": pat_s,
                "baseline": base_s,
                "diff": diff,
                "statistically_confirmed": confirmed,
            }

        split_results[split_name] = {
            "window": [ds, de],
            "valid_etf_days": len(eligible_indices),
            "surge_signal_days_raw": surge_day_count,
            "horizons": horizon_out,
        }

    oos_5d_ok = bool(split_results["out_of_sample"]["horizons"]["5d"]["statistically_confirmed"])
    oos_15d_ok = bool(split_results["out_of_sample"]["horizons"]["15d"]["statistically_confirmed"])
    return {
        "study": "broad_etf_single_day_share_surge",
        "etf_codes": list(etf_codes),
        "target_index": "000300",
        "params": asdict(radar_params),
        "etf_share_days_loaded": sum(1 for x in agg_shares if x is not None),
        "oos_confirmed_5d": oos_5d_ok,
        "oos_confirmed_15d": oos_15d_ok,
        "oos_confirmed": oos_5d_ok or oos_15d_ok,
        "splits": split_results,
    }


def evaluate_main_fund_flow_rank_study(
    stock_dfs: dict[str, pd.DataFrame],
    fflow_by_code: dict[str, list[tuple[str, float]]],
    radar_params: RadarValidationParams = DEFAULT_RADAR_PARAMS,
    exec_params: ExecutionParams = DEFAULT_EXEC_PARAMS,
) -> dict[str, Any]:
    """Study 2: CSI 300 top-10% 5-day main-force net inflow -> forward 5d/15d vs baseline.

    Explicitly reports 3 groups to test whether Eastmoney fund flow merely mirrors price:
    - `all_top10pct`: all stocks ranked in daily top 10% by 5-day cumulative net inflow
    - `surged_ge_7pct`: subset whose signal-day `pct_chg >= 7.0%`
    - `not_surged_lt_7pct`: subset whose signal-day `pct_chg < 7.0%`
    """
    # Pre-extract per-stock OHLCV arrays + date-to-index maps and rolling 5-day net inflow sums
    prepared: dict[str, tuple[list[str], dict[str, int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    date_to_scores: dict[str, list[tuple[float, str, int, float]]] = defaultdict(list)

    all_ff_dates: set[str] = set()
    sum_n = radar_params.fflow_sum_days

    for code, df in stock_dfs.items():
        ff_rows = fflow_by_code.get(code)
        if df is None or len(df) < 30 or not ff_rows or len(ff_rows) < sum_n:
            continue
        df_s = df.sort_values("date").reset_index(drop=True)
        dates = df_s["date"].astype(str).str.slice(0, 10).tolist()
        date_idx = {d: i for i, d in enumerate(dates)}
        opens, highs, lows, closes, pcts, vols = _extract_ohlcv_arrays(df_s)
        prepared[code] = (dates, date_idx, opens, highs, lows, closes, pcts, vols)

        ff_sorted = sorted(ff_rows, key=lambda x: x[0])
        vals = [float(v) for _, v in ff_sorted]
        for i in range(sum_n - 1, len(ff_sorted)):
            d = ff_sorted[i][0]
            t = date_idx.get(d)
            if t is None:
                continue
            sum_5d = sum(vals[i + 1 - sum_n : i + 1])
            all_ff_dates.add(d)
            date_to_scores[d].append((sum_5d, code, t, float(pcts[t])))

    if not all_ff_dates:
        return {
            "study": "csi300_5d_main_fund_flow_top10pct",
            "error": "No overlapping fund-flow history and K-line dates available",
            "oos_confirmed": False,
        }

    sorted_dates = sorted(all_ff_dates)
    min_cs = min(radar_params.fflow_min_cross_section, max(5, len(prepared) // 2))
    valid_dates = [d for d in sorted_dates if len(date_to_scores[d]) >= min_cs]
    if not valid_dates:
        return {
            "study": "csi300_5d_main_fund_flow_top10pct",
            "error": "Insufficient cross-sectional coverage per date",
            "oos_confirmed": False,
        }

    data_start, data_end = valid_dates[0], valid_dates[-1]
    has_in_sample = data_start <= exec_params.in_sample_end

    # Determine splits based on actual available history (Eastmoney fflow typically covers ~120 trading days in 2026)
    eval_splits: dict[str, tuple[str, str]] = {"out_of_sample": (max(data_start, exec_params.out_of_sample_start), data_end)}
    if has_in_sample:
        eval_splits["in_sample"] = (max(data_start, exec_params.in_sample_start), exec_params.in_sample_end)

    split_out: dict[str, Any] = {}
    for split_name, (ds, de) in eval_splits.items():
        split_dates = [d for d in valid_dates if ds <= d <= de]
        horizons_out: dict[str, Any] = {}

        for h in exec_params.horizons:
            # Same-window unconditional baseline across all prepared stocks
            base_trades: list[SimulatedTrade] = []
            base_skipped = 0
            for code in prepared:
                bt, bs = simulate_baseline_trades(
                    df=stock_dfs[code],
                    code=code,
                    horizon=h,
                    use_stop_loss=False,
                    date_start=ds,
                    date_end=de,
                    exec_params=ExecutionParams(
                        horizons=exec_params.horizons,
                        cooldown_days=exec_params.cooldown_days,
                        round_trip_cost=exec_params.round_trip_cost,
                        stop_loss_pct=exec_params.stop_loss_pct,
                        warmup_bars=5,
                        bootstrap_resamples=exec_params.bootstrap_resamples,
                        bootstrap_seed=exec_params.bootstrap_seed,
                    ),
                )
                base_trades.extend(bt)
                base_skipped += bs
            base_s = summarize_trades(base_trades, base_skipped, exec_params)

            # Execute cross-sectional top-10% trades with per-stock 10-day cooldown
            all_trades: list[SimulatedTrade] = []
            all_skipped = 0
            surged_trades: list[SimulatedTrade] = []
            surged_skipped = 0
            quiet_trades: list[SimulatedTrade] = []
            quiet_skipped = 0
            last_sig_by_code: dict[str, int] = {}

            for d in split_dates:
                ranked = sorted(date_to_scores[d], key=lambda x: x[0], reverse=True)
                k = max(1, int(round(len(ranked) * radar_params.fflow_top_pct)))
                for _, code, t, day_pct_chg in ranked[:k]:
                    prev_t = last_sig_by_code.get(code, -10**9)
                    if t - prev_t < exec_params.cooldown_days:
                        continue
                    dates, _, opens, highs, lows, closes, _, _ = prepared[code]
                    if t + 1 + h >= len(dates):
                        continue
                    last_sig_by_code[code] = t
                    tr, skipped = _execute_single_trade_arrays(
                        dates, opens, highs, lows, closes, code, t, h, False, exec_params
                    )
                    is_surged = day_pct_chg >= radar_params.fflow_surged_pct_chg
                    if skipped:
                        all_skipped += 1
                        if is_surged:
                            surged_skipped += 1
                        else:
                            quiet_skipped += 1
                    elif tr is not None:
                        all_trades.append(tr)
                        if is_surged:
                            surged_trades.append(tr)
                        else:
                            quiet_trades.append(tr)

            groups: dict[str, Any] = {}
            for gname, g_trades, g_skip in (
                ("all_top10pct", all_trades, all_skipped),
                ("surged_ge_7pct", surged_trades, surged_skipped),
                ("not_surged_lt_7pct", quiet_trades, quiet_skipped),
            ):
                gs = summarize_trades(g_trades, g_skip, exec_params)
                gdiff = compute_diff_vs_baseline(gs, base_s)
                groups[gname] = {
                    "pattern": gs,
                    "baseline": base_s,
                    "diff": gdiff,
                    "statistically_confirmed": is_edge_confirmed(gs, base_s, gdiff),
                }

            horizons_out[f"{h}d"] = groups

        split_out[split_name] = {
            "window": [ds, de],
            "trading_days_evaluated": len(split_dates),
            "horizons": horizons_out,
        }

    oos_h = split_out["out_of_sample"]["horizons"]
    oos_all_ok = bool(oos_h["5d"]["all_top10pct"]["statistically_confirmed"] or oos_h["15d"]["all_top10pct"]["statistically_confirmed"])
    oos_quiet_ok = bool(oos_h["5d"]["not_surged_lt_7pct"]["statistically_confirmed"] or oos_h["15d"]["not_surged_lt_7pct"]["statistically_confirmed"])

    return {
        "study": "csi300_5d_main_fund_flow_top10pct",
        "stocks_with_fflow": len(prepared),
        "data_date_range": [data_start, data_end],
        "trading_days_total": len(valid_dates),
        "in_sample_available": has_in_sample,
        "history_depth_note": (
            f"东财日度资金流历史接口（fflow/daykline）最多仅回溯约 {len(valid_dates)} 个交易日（{data_start} 至 {data_end}），"
            "不具备 2021–2024 样本内对照期，统计功效有限，需谨慎解读。"
        ),
        "params": asdict(radar_params),
        "oos_confirmed_all": oos_all_ok,
        "oos_confirmed_not_surged": oos_quiet_ok,
        "oos_confirmed": oos_all_ok or oos_quiet_ok,
        "splits": split_out,
    }


def evaluate_daily_late_proxy_study(
    stock_dfs: dict[str, pd.DataFrame],
    radar_params: RadarValidationParams = DEFAULT_RADAR_PARAMS,
    exec_params: ExecutionParams = DEFAULT_EXEC_PARAMS,
) -> dict[str, Any]:
    """Study 3: Daily late-session proxy across CSI 300 (hfq), IS 2021-24 vs OOS 2025-26."""
    splits = {
        "in_sample": (exec_params.in_sample_start, exec_params.in_sample_end),
        "out_of_sample": (exec_params.out_of_sample_start, exec_params.out_of_sample_end),
        "full": (exec_params.in_sample_start, exec_params.out_of_sample_end),
    }

    split_out: dict[str, Any] = {}
    for split_name, (ds, de) in splits.items():
        horizons_out: dict[str, Any] = {}
        for h in exec_params.horizons:
            variant_out: dict[str, Any] = {}
            for variant_name, use_stop in (("hold", False), ("stop_loss", True)):
                pat_trades: list[SimulatedTrade] = []
                pat_skipped = 0
                base_trades: list[SimulatedTrade] = []
                base_skipped = 0

                for code, df in stock_dfs.items():
                    if df is None or len(df) < exec_params.warmup_bars + h + 2:
                        continue
                    df_s = df.sort_values("date").reset_index(drop=True)
                    dates = df_s["date"].astype(str).str.slice(0, 10).tolist()
                    opens, highs, lows, closes, pcts, vols = _extract_ohlcv_arrays(df_s)

                    last_sig = -10**9
                    for t in range(exec_params.warmup_bars, len(df_s) - h - 1):
                        d = dates[t]
                        if d < ds or d > de:
                            continue
                        if t - last_sig < exec_params.cooldown_days:
                            continue
                        if not _signal_late_session_daily_proxy_arrays(
                            opens, highs, lows, closes, pcts, vols, t, radar_params
                        ):
                            continue
                        last_sig = t
                        tr, sk = _execute_single_trade_arrays(
                            dates, opens, highs, lows, closes, code, t, h, use_stop, exec_params
                        )
                        if sk:
                            pat_skipped += 1
                        elif tr is not None:
                            pat_trades.append(tr)

                    bt, bs = simulate_baseline_trades(
                        df=df_s,
                        code=code,
                        horizon=h,
                        use_stop_loss=use_stop,
                        date_start=ds,
                        date_end=de,
                        exec_params=exec_params,
                    )
                    base_trades.extend(bt)
                    base_skipped += bs

                ps = summarize_trades(pat_trades, pat_skipped, exec_params)
                bs_sum = summarize_trades(base_trades, base_skipped, exec_params)
                diff = compute_diff_vs_baseline(ps, bs_sum)
                variant_out[variant_name] = {
                    "pattern": ps,
                    "baseline": bs_sum,
                    "diff": diff,
                    "statistically_confirmed": is_edge_confirmed(ps, bs_sum, diff),
                }
            horizons_out[f"{h}d"] = variant_out

        split_out[split_name] = {
            "window": [ds, de],
            "stock_count": len(stock_dfs),
            "horizons": horizons_out,
        }

    oos_5d_ok = bool(split_out["out_of_sample"]["horizons"]["5d"]["hold"]["statistically_confirmed"])
    oos_15d_ok = bool(split_out["out_of_sample"]["horizons"]["15d"]["hold"]["statistically_confirmed"])
    return {
        "study": "daily_late_session_proxy",
        "label": "尾盘温和买盘日线代理（收盘位于日内上沿20% + 涨幅-2%~+4% + 温和放量1.15~2.2x）",
        "price_adjustment": "hfq",
        "stock_count": len(stock_dfs),
        "params": asdict(radar_params),
        "oos_confirmed_5d": oos_5d_ok,
        "oos_confirmed_15d": oos_15d_ok,
        "oos_confirmed": oos_5d_ok or oos_15d_ok,
        "splits": split_out,
    }
