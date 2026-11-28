"""Point-in-time (PIT) empirical statistics & backtest engine (v0.2 Batch 1).

Design invariants:
1. All pattern parameters and execution assumptions live in frozen dataclasses
   (`PatternParams`, `ExecutionParams`) locked BEFORE running backtests.
2. Every signal function `signal(df, t) -> bool` strictly slices `df.iloc[: t + 1]`
   and NEVER accesses any bar > t (enforced by append-future-bars unit tests).
3. Realistic A-share execution:
   - Signal at close of day `t` -> buy at open of day `t + 1`.
   - If `t + 1` opens at/near the board daily limit-up (+10% / +20% / +30%),
     the order cannot fill and is recorded in `skipped_limit_up`.
   - Two holding horizons (5 and 15 trading days) and two exit variants:
     hold-to-horizon and stop-loss (checked daily starting `t + 2` per A-share T+1;
     fill price = `min(stop_price, open[d])` to simulate overnight gap-down /
     limit-down jumping straight through the stop, plus tracking stop slippage).
   - Round-trip transaction cost = 0.2% (commission + 0.05% sell stamp tax + slippage).
   - 10-day non-overlapping cooldown after each signal.
4. Mandatory unconditional baseline: same stock, same date range, sampled every
   10 trading days under identical execution rules -> outputs `pattern - baseline`.
5. In-sample (2021-2024) vs out-of-sample (2025-2026) split reporting, plus
   market-veto (`veto_active`) sensitivity backtest on CSI 300 (`000300`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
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

    # Pattern A: 高开低走不破底 + 温和放量
    a_ohcl_window: int = 4
    a_ohcl_min_count: int = 2
    a_ohcl_min_pct_chg: float = -4.0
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


def board_limit_pct(code: str) -> float:
    """Daily price-limit ratio by A-share board prefix."""
    c = str(code).strip()
    if c.startswith(("688", "689", "300", "301")):
        return 0.20
    if c.startswith(("8", "4", "92")):
        return 0.30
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
    min_req = max(params.a_vol_base_window, params.a_floor_window + params.a_prev_low_window, params.a_ohcl_window)
    if t < min_req - 1 or t >= len(closes):
        return False

    end = t + 1  # exclusive upper bound; guarantees zero access past t
    # 1. Repeated open-high/close-low without crash bars
    s_ohcl = end - params.a_ohcl_window
    ohcl_count = int(np.sum((opens[s_ohcl:end] > closes[s_ohcl:end]) & (pcts[s_ohcl:end] > params.a_ohcl_min_pct_chg)))
    if ohcl_count < params.a_ohcl_min_count:
        return False

    # 2. Holding platform floor (reject negative/zero additive-qfq windows)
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
    """Pattern A: 高开低走不破底 + 温和放量. Strictly uses `df.iloc[: t + 1]`."""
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
    "pattern_a": ("形态A · 高开低走不破底 + 温和放量", signal_pattern_a),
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


def _is_limit_up_open(prev_close: float, open_price: float, code: str) -> bool:
    if prev_close <= 0:
        return False
    limit = board_limit_pct(code)
    # 0.3% tolerance for A-share 0.01 RMB rounding on limit prices
    return open_price >= prev_close * (1.0 + limit - 0.003)


def _execute_single_trade(
    df: pd.DataFrame,
    code: str,
    signal_idx: int,
    horizon: int,
    use_stop_loss: bool,
    exec_params: ExecutionParams,
) -> tuple[SimulatedTrade | None, bool]:
    """Execute one trade triggered at `signal_idx` close.

    Returns (trade_or_none, skipped_limit_up).
    """
    entry_idx = signal_idx + 1
    exit_idx = entry_idx + horizon
    if exit_idx >= len(df):
        return None, False

    prev_close = float(df["close"].iloc[signal_idx])
    entry_open = float(df["open"].iloc[entry_idx])
    if prev_close <= 0 or entry_open <= 0:
        return None, False

    # Guard against negative/zero additive forward-adjusted (qfq) prices on high-dividend stocks
    window_slice = df.iloc[entry_idx : exit_idx + 1]
    if (
        float(window_slice["open"].min()) <= 0
        or float(window_slice["low"].min()) <= 0
        or float(window_slice["close"].min()) <= 0
    ):
        return None, False

    if _is_limit_up_open(prev_close, entry_open, code):
        return None, True

    actual_exit_idx = exit_idx
    exit_price = float(df["close"].iloc[exit_idx])
    stop_triggered = False
    stop_price: float | None = None
    stop_slippage_pct: float | None = None

    if use_stop_loss:
        stop_price = entry_open * (1.0 - exec_params.stop_loss_pct)
        # A-share T+1: earliest sellable day is entry_idx + 1
        for d in range(entry_idx + 1, exit_idx + 1):
            day_low = float(df["low"].iloc[d])
            if day_low <= stop_price:
                day_open = float(df["open"].iloc[d])
                exit_price = min(stop_price, day_open)
                actual_exit_idx = d
                stop_triggered = True
                stop_slippage_pct = round((exit_price / stop_price - 1.0) * 100.0, 3)
                break

    gross_ret = (exit_price / entry_open - 1.0) * 100.0
    net_ret = gross_ret - exec_params.round_trip_cost * 100.0

    trade = SimulatedTrade(
        code=code,
        board=board_group(code),
        signal_date=str(df["date"].iloc[signal_idx])[:10],
        entry_date=str(df["date"].iloc[entry_idx])[:10],
        exit_date=str(df["date"].iloc[actual_exit_idx])[:10],
        entry_price=round(entry_open, 4),
        exit_price=round(exit_price, 4),
        gross_return_pct=round(gross_ret, 3),
        net_return_pct=round(net_ret, 3),
        horizon=horizon,
        stop_triggered=stop_triggered,
        stop_price=round(stop_price, 4) if stop_price is not None else None,
        stop_slippage_pct=stop_slippage_pct,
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
    fast_fn = _FAST_SIGNAL_MAP.get(signal_fn)
    arrays = _extract_ohlcv_arrays(df_sorted) if fast_fn is not None else None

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
            fast_fn(*arrays, t, pattern_params)
            if (fast_fn is not None and arrays is not None)
            else signal_fn(df_sorted, t, pattern_params)
        )
        if not fired:
            continue

        last_signal_idx = t
        trade, skipped = _execute_single_trade(
            df_sorted, code, t, horizon, use_stop_loss, exec_params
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
        trade, skipped = _execute_single_trade(
            df_sorted, code, t, horizon, use_stop_loss, exec_params
        )
        if skipped:
            skipped_limit_up += 1
        elif trade is not None:
            trades.append(trade)

    return trades, skipped_limit_up


def summarize_trades(
    trades: list[SimulatedTrade],
    skipped_limit_up: int = 0,
) -> dict[str, Any]:
    """Compute required distribution stats + 95% SE CI + stop-loss slippage stats."""
    n = len(trades)
    if n == 0:
        return {
            "n": 0,
            "skipped_limit_up": skipped_limit_up,
            "insufficient_sample": True,
            "win_rate_pct": None,
            "win_rate_ci95_pct": None,
            "median_pct": None,
            "mean_pct": None,
            "p10_pct": None,
            "worst_pct": None,
            "best_pct": None,
            "stop_triggered_count": 0,
            "stop_triggered_pct": None,
            "stop_gap_through_count": 0,
            "avg_stop_slippage_pct": None,
            "worst_stop_slippage_pct": None,
            "date_range": None,
        }

    rets = np.array([tr.net_return_pct for tr in trades], dtype=np.float64)
    p = float(np.mean(rets > 0.0))
    se = math.sqrt(p * (1.0 - p) / n)
    ci95 = 1.96 * se * 100.0

    stopped = [tr for tr in trades if tr.stop_triggered]
    slips = [tr.stop_slippage_pct for tr in stopped if tr.stop_slippage_pct is not None]
    gap_through = sum(1 for s in slips if s < -0.001)

    sig_dates = sorted(tr.signal_date for tr in trades)
    return {
        "n": n,
        "skipped_limit_up": skipped_limit_up,
        "insufficient_sample": False,
        "win_rate_pct": round(p * 100.0, 1),
        "win_rate_ci95_pct": round(ci95, 1),
        "median_pct": round(float(np.median(rets)), 2),
        "mean_pct": round(float(np.mean(rets)), 2),
        "p10_pct": round(float(np.percentile(rets, 10)), 2),
        "worst_pct": round(float(np.min(rets)), 2),
        "best_pct": round(float(np.max(rets)), 2),
        "stop_triggered_count": len(stopped),
        "stop_triggered_pct": round(len(stopped) / n * 100.0, 1),
        "stop_gap_through_count": gap_through,
        "avg_stop_slippage_pct": round(float(np.mean(slips)), 2) if slips else 0.0,
        "worst_stop_slippage_pct": round(float(np.min(slips)), 2) if slips else 0.0,
        "date_range": [sig_dates[0], sig_dates[-1]],
    }


def compute_diff_vs_baseline(pattern_stats: dict[str, Any], baseline_stats: dict[str, Any]) -> dict[str, float | None]:
    """Compute `pattern - baseline` differences across all key return metrics."""
    keys = [
        ("win_rate_pct", "win_rate_pp"),
        ("median_pct", "median_pp"),
        ("mean_pct", "mean_pp"),
        ("p10_pct", "p10_pp"),
        ("worst_pct", "worst_pp"),
    ]
    out: dict[str, float | None] = {}
    for src, dst in keys:
        pv = pattern_stats.get(src)
        bv = baseline_stats.get(src)
        out[dst] = round(float(pv) - float(bv), 2) if (pv is not None and bv is not None) else None
    return out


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

            pat_summary = summarize_trades(pat_trades, pat_skipped)
            base_summary = summarize_trades(base_trades, base_skipped)
            variant_payload: dict[str, Any] = {
                "pattern": pat_summary,
                "baseline": base_summary,
                "diff": compute_diff_vs_baseline(pat_summary, base_summary),
            }

            if include_board_breakdown:
                by_board: dict[str, Any] = {}
                for b_grp in ("10cm", "20cm", "30cm"):
                    b_pat = [tr for tr in pat_trades if tr.board == b_grp]
                    b_base = [tr for tr in base_trades if tr.board == b_grp]
                    if b_pat or b_base:
                        bp_s = summarize_trades(b_pat)
                        bb_s = summarize_trades(b_base)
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

    # Check whether each pattern fired on latest bar (strictly PIT)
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
    """Evaluate CSI 300 forward 5d/15d returns when `veto_active` is True vs False.

    Strictly point-in-time: for each trading date `d`, slices every index to
    `<= d`, runs `evaluate_index_health` + `aggregate_market_weather`, and logs
    subsequent CSI 300 returns (10-day non-overlapping within each regime).
    """
    if target_index_code not in index_dfs:
        raise ValueError(f"Missing target index {target_index_code} in index_dfs")

    # Sort & normalize all index DataFrames once
    norm_dfs: dict[str, tuple[str, pd.DataFrame]] = {}
    for code, (name, raw_df) in index_dfs.items():
        sdf = raw_df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
        norm_dfs[code] = (name, sdf)

    _, csi300_df = norm_dfs[target_index_code]
    csi_dates = csi300_df["date"].astype(str).str.slice(0, 10).tolist()

    # Pre-index each index dataframe by date -> positional row index for fast O(1) PIT slicing
    date_pos_maps: dict[str, dict[str, int]] = {}
    for code, (_, sdf) in norm_dfs.items():
        s_dates = sdf["date"].astype(str).str.slice(0, 10).tolist()
        date_pos_maps[code] = {d: i for i, d in enumerate(s_dates)}

    # Compute daily PIT veto_active series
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
                        tr, _ = _execute_single_trade(csi300_df, target_index_code, t, h, False, exec_params)
                        if tr is not None:
                            veto_trades.append(tr)
                elif veto_flags[t] is False:
                    if t - last_nv >= exec_params.cooldown_days:
                        last_nv = t
                        tr, _ = _execute_single_trade(csi300_df, target_index_code, t, h, False, exec_params)
                        if tr is not None:
                            non_veto_trades.append(tr)

            v_sum = summarize_trades(veto_trades)
            nv_sum = summarize_trades(non_veto_trades)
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
