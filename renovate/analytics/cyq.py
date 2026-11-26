"""Multi-timeframe CYQ (Chip Distribution) quantitative engine.

Computes three complementary chip horizons on forward-adjusted daily OHLCV + turnover,
ALWAYS accumulating from the full available history (4+ years) with zero artificial
bar-0 seed spike:
- `long`  (长周期 · 月线级/3年): full-history accumulation, slow decay=0.65
- `mid`   (中周期 · 周线级/1年): full-history accumulation, medium decay=0.85
- `short` (短周期 · 日线级/近90日新成筹码, Tongdaxin style): surviving chips strictly
  formed within the trailing 90 trading days (exact windowed turnover survival, zero
  cold-start seed bias even on 0.2% daily-turnover blue chips!).

Every daily snapshot is strictly point-in-time (uses only bars <= t) and sums to 100%.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from renovate.data.models import (
    ChipMigration,
    CyqSnapshot,
    CyqTimeframeResult,
    PeakZone,
)


@dataclass(frozen=True)
class TimeframeSpec:
    key: Literal["ultra", "long", "mid", "short"]
    label: str
    window_bars: int
    decay_factor: float
    migration_lookback: int
    trailing_only: bool = False  # True = Tongdaxin-style trailing-N-day newly formed chips
    weekly_snapshots: bool = False  # True = emit 1 snapshot per week (last trading day of week) for 5Y scrubbing


TIMEFRAME_SPECS: tuple[TimeframeSpec, ...] = (
    TimeframeSpec(
        key="ultra",
        label="超长周期 · 5年大周期",
        window_bars=1250,
        decay_factor=0.50,
        migration_lookback=120,
        trailing_only=False,
        weekly_snapshots=True,
    ),
    TimeframeSpec(
        key="long",
        label="长周期 · 月线级(3年)",
        window_bars=750,
        decay_factor=0.65,
        migration_lookback=60,
        trailing_only=False,
    ),
    TimeframeSpec(
        key="mid",
        label="中周期 · 周线级(1年)",
        window_bars=250,
        decay_factor=0.85,
        migration_lookback=30,
        trailing_only=False,
    ),
    TimeframeSpec(
        key="short",
        label="短周期 · 日线级(近90日新筹)",
        window_bars=90,
        decay_factor=1.0,
        migration_lookback=15,
        trailing_only=True,
    ),
)

_NUM_BINS = 160
_HISTORY_SCRUB_BARS = 180
_WEEKLY_SCRUB_WEEKS = 265


def _triangular_deposit(
    price_grid: np.ndarray,
    low: float,
    high: float,
    apex: float,
    bin_widths: np.ndarray | None = None,
) -> np.ndarray:
    """Distribute one day's traded volume across `price_grid` via triangular PDF.

    When `bin_widths` is provided (for non-uniform log-spaced grids), each grid
    point's density is weighted by its local Δp so discrete integration over
    price remains unbiased across wide daily bars.
    """
    weights = np.zeros_like(price_grid, dtype=np.float64)
    if high <= low or (high - low) < 1e-6:
        idx = int(np.argmin(np.abs(price_grid - apex)))
        weights[idx] = 1.0
        return weights

    clamped_apex = float(np.clip(apex, low, high))
    mask = (price_grid >= low) & (price_grid <= high)
    if not np.any(mask):
        idx = int(np.argmin(np.abs(price_grid - clamped_apex)))
        weights[idx] = 1.0
        return weights

    prices = price_grid[mask]
    left_span = max(clamped_apex - low, 1e-6)
    right_span = max(high - clamped_apex, 1e-6)

    tri = np.where(
        prices <= clamped_apex,
        (prices - low) / left_span,
        (high - prices) / right_span,
    )
    tri = np.maximum(tri, 0.05)
    if bin_widths is not None:
        tri = tri * bin_widths[mask]
    weights[mask] = tri
    total = float(weights.sum())
    if total > 0:
        weights /= total
    else:
        idx = int(np.argmin(np.abs(price_grid - clamped_apex)))
        weights[idx] = 1.0
    return weights


def _quantile_price(price_grid: np.ndarray, cdf: np.ndarray, q: float) -> float:
    idx = int(np.searchsorted(cdf, q, side="left"))
    idx = min(max(idx, 0), len(price_grid) - 1)
    return float(price_grid[idx])


def _summarize_distribution(
    date_str: str,
    close: float,
    price_grid: np.ndarray,
    dist: np.ndarray,
) -> CyqSnapshot:
    """Compute exact CYQ summary metrics for a normalized distribution (sum == 1)."""
    total = float(dist.sum())
    norm = dist / total if total > 0 else np.full_like(dist, 1.0 / len(dist))
    cdf = np.cumsum(norm)

    profit_ratio = float(norm[price_grid <= close].sum() * 100.0)
    avg_cost = float(np.dot(price_grid, norm))
    main_peak_price = float(price_grid[int(np.argmax(norm))])

    p5 = _quantile_price(price_grid, cdf, 0.05)
    p15 = _quantile_price(price_grid, cdf, 0.15)
    p50 = _quantile_price(price_grid, cdf, 0.50)
    p85 = _quantile_price(price_grid, cdf, 0.85)
    p95 = _quantile_price(price_grid, cdf, 0.95)

    conc_90 = ((p95 - p5) / (p95 + p5) * 100.0) if (p95 + p5) > 0 else 0.0
    conc_70 = ((p85 - p15) / (p85 + p15) * 100.0) if (p85 + p15) > 0 else 0.0

    upper_mask = (price_grid > close) & (price_grid <= close * 1.15)
    lower_mask = (price_grid >= close * 0.85) & (price_grid <= close)
    upper_trap = float(norm[upper_mask].sum() * 100.0)
    lower_support = float(norm[lower_mask].sum() * 100.0)

    return CyqSnapshot(
        date=date_str,
        close=round(close, 2),
        profit_ratio=round(profit_ratio, 1),
        avg_cost=round(avg_cost, 2),
        main_peak_price=round(main_peak_price, 2),
        concentration_90=round(conc_90, 1),
        concentration_70=round(conc_70, 1),
        p5=round(p5, 2),
        p15=round(p15, 2),
        p50=round(p50, 2),
        p85=round(p85, 2),
        p95=round(p95, 2),
        upper_trap_ratio=round(upper_trap, 1),
        lower_support_ratio=round(lower_support, 1),
        bins=[round(float(v * 100.0), 3) for v in norm],
    )


def _extract_peak_zones(
    price_grid: np.ndarray,
    dist: np.ndarray,
    close: float,
    max_peaks: int = 3,
) -> list[PeakZone]:
    """Identify top local chip peak zones (support / resistance / current)."""
    if len(dist) < 5:
        return []
    kernel = np.array([0.25, 0.5, 0.25])
    smoothed = np.convolve(dist, kernel, mode="same")

    candidates: list[tuple[int, float]] = []
    for i in range(1, len(smoothed) - 1):
        if smoothed[i] >= smoothed[i - 1] and smoothed[i] >= smoothed[i + 1] and smoothed[i] > 0.01:
            candidates.append((i, float(smoothed[i])))

    candidates.sort(key=lambda x: x[1], reverse=True)
    selected: list[int] = []
    min_sep = max(4, len(price_grid) // 12)
    for idx, _ in candidates:
        if all(abs(idx - s) >= min_sep for s in selected):
            selected.append(idx)
        if len(selected) >= max_peaks:
            break

    zones: list[PeakZone] = []
    for idx in selected:
        lo = max(0, idx - 2)
        hi = min(len(dist), idx + 3)
        share_pct = float(dist[lo:hi].sum() * 100.0)
        p = float(price_grid[idx])
        if p > close * 1.02:
            kind: Literal["support", "resistance", "current"] = "resistance"
        elif p < close * 0.98:
            kind = "support"
        else:
            kind = "current"
        zones.append(PeakZone(price=round(p, 2), share_pct=round(share_pct, 1), kind=kind))
    return zones


def _analyze_migration(
    price_grid: np.ndarray,
    prev_dist: np.ndarray,
    curr_dist: np.ndarray,
    lookback_df: pd.DataFrame,
    lookback_days: int,
) -> ChipMigration:
    """Distinguish true top distribution (高位滞涨/放量派发) from locked rallies.

    A healthy rally from a 2Y base naturally lifts chips upward as shares trade at
    higher prices. True distribution requires BOTH significant low->high chip shift
    AND stalling/topping price action (high-zone sideways churn or post-peak rollover,
    not an active clean breakout rally).
    """
    p_min = float(price_grid[0])
    p_max = float(price_grid[-1])
    span = max(p_max - p_min, 1e-6)
    low_cut = p_min + span * 0.35
    high_cut = p_min + span * 0.65

    low_mask = price_grid <= low_cut
    high_mask = price_grid >= high_cut

    low_prev = float(prev_dist[low_mask].sum() * 100.0)
    low_curr = float(curr_dist[low_mask].sum() * 100.0)
    high_prev = float(prev_dist[high_mask].sum() * 100.0)
    high_curr = float(curr_dist[high_mask].sum() * 100.0)

    low_delta = low_curr - low_prev
    high_delta = high_curr - high_prev

    curr_close = float(lookback_df.iloc[-1]["close"])
    price_pos = (curr_close - p_min) / span
    range_amplitude = (p_max - p_min) / max(p_min, 1e-6)

    # Price action over the recent half of the lookback window to separate active rally vs stalling/topping
    mid_idx = len(lookback_df) // 2
    mid_close = float(lookback_df.iloc[mid_idx]["close"]) if len(lookback_df) >= 2 else curr_close
    start_close = float(lookback_df.iloc[0]["close"])
    total_ret_pct = (curr_close / max(start_close, 1e-6) - 1.0) * 100.0
    recent_half_ret_pct = (curr_close / max(mid_close, 1e-6) - 1.0) * 100.0
    lookback_high = float(lookback_df["high"].max())
    dd_from_lb_high_pct = (curr_close / max(lookback_high, 1e-6) - 1.0) * 100.0
    avg_recent_turnover = float(lookback_df.iloc[mid_idx:]["turnover_pct"].mean()) if "turnover_pct" in lookback_df.columns else 2.0

    # Price is stalling/topping at highs when recent half gain is flat/negative or pulling back from peak
    is_stalling_or_topping = (recent_half_ret_pct <= 6.0) or (dd_from_lb_high_pct <= -6.0)
    is_active_rally = (total_ret_pct >= 18.0) and (recent_half_ret_pct >= 8.0) and (dd_from_lb_high_pct > -5.0)

    if (
        range_amplitude >= 0.25
        and low_delta <= -12.0
        and high_delta >= 12.0
        and is_stalling_or_topping
        and (avg_recent_turnover >= 3.0 or dd_from_lb_high_pct <= -6.0)
    ):
        status: Literal["distributing", "locked", "accumulating", "neutral"] = "distributing"
        summary = (
            f"近 {lookback_days} 日出现高位滞涨/回落伴随「筹码上移搬家」：低位筹码减少 {abs(low_delta):.1f}%，"
            f"高位筹码激增 +{high_delta:.1f}%（近半程涨幅 {recent_half_ret_pct:+.1f}%），警惕主力高位派发！"
        )
    elif is_active_rally and low_curr >= 15.0:
        status = "locked"
        summary = (
            f"近 {lookback_days} 日处于强势拉升过程（涨幅 +{total_ret_pct:.1f}%），"
            f"低位仍有 {low_curr:.1f}% 获利筹码留存，属于拉升期正常换手而非高位滞涨派发（仍需防短线追高）。"
        )
    elif low_curr >= 35.0 and low_delta > -8.0 and price_pos >= 0.45:
        status = "locked"
        summary = (
            f"近 {lookback_days} 日低位主峰锁仓稳定（仍占 {low_curr:.1f}%，变化 {low_delta:+.1f}%），"
            "主力底仓尚未大规模松动。"
        )
    elif range_amplitude >= 0.20 and low_delta >= 10.0 and price_pos <= 0.40:
        status = "accumulating"
        summary = (
            f"近 {lookback_days} 日筹码向低位区间聚集（+{low_delta:.1f}%），"
            "上方旧套牢盘正在逐步消化，需配合右侧趋势企稳确认。"
        )
    else:
        status = "neutral"
        summary = (
            f"近 {lookback_days} 日筹码温和换手（低位区 {low_delta:+.1f}%，高位区 {high_delta:+.1f}%），"
            "暂未出现极端高位派发或底部剧烈换手。"
        )

    return ChipMigration(
        lookback_days=lookback_days,
        low_zone_prev_pct=round(low_prev, 1),
        low_zone_curr_pct=round(low_curr, 1),
        low_zone_delta_pct=round(low_delta, 1),
        high_zone_prev_pct=round(high_prev, 1),
        high_zone_curr_pct=round(high_curr, 1),
        high_zone_delta_pct=round(high_delta, 1),
        status=status,
        summary=summary,
    )


def compute_cyq_for_timeframe(
    df: pd.DataFrame,
    spec: TimeframeSpec,
    turnover_estimated: bool = False,
) -> CyqTimeframeResult:
    """Compute CYQ chip distribution & scrubber history for one timeframe.

    Uses the FULL available `df` history for `long`/`mid` (no cold-start truncation
    seed bias), and exact trailing-N-day surviving newly-formed chips for `short`.
    """
    if df is None or df.empty:
        raise ValueError("K 线数据为空，无法计算筹码分布。")

    full = df.reset_index(drop=True)
    n = len(full)
    scrub_start = max(0, n - _HISTORY_SCRUB_BARS)
    actual_lb = min(spec.migration_lookback, max(1, n - 1))
    mig_idx = max(0, n - 1 - actual_lb)

    # Build price grid covering 100% of bars that deposit into this timeframe
    # so out-of-window historical chips NEVER get clamped into edge bins as fake peaks.
    if spec.trailing_only:
        calc_from = max(0, min(mig_idx, scrub_start) - spec.window_bars)
        grid_source = full.iloc[calc_from:]
    else:
        calc_from = 0
        grid_source = full

    low_min = float(grid_source["low"].min())
    high_max = float(grid_source["high"].max())
    if high_max <= low_min:
        high_max = low_min * 1.05 + 0.01

    # Log-spaced (constant percentage step) grid with multiplicative padding so
    # severe crash stocks (e.g. 100 -> 8 yuan) retain fine resolution near current price.
    grid_lo = max(0.01, low_min * 0.97)
    grid_hi = max(grid_lo * 1.02, high_max * 1.03)
    price_grid = np.geomspace(grid_lo, grid_hi, _NUM_BINS)
    bin_widths = np.gradient(price_grid)

    # Pre-extract per-bar turnover & triangular deposits for clean, fast loops
    raw_turns = np.array(
        [float(v) if (v is not None and float(v) > 0) else 1.0 for v in full["turnover_pct"]],
        dtype=np.float64,
    )
    eff_turns = np.clip((raw_turns / 100.0) * spec.decay_factor, 0.0005, 0.995)

    snapshots: list[CyqSnapshot] = []
    prev_dist_for_migration = np.zeros(_NUM_BINS, dtype=np.float64)
    final_norm = np.full(_NUM_BINS, 1.0 / _NUM_BINS, dtype=np.float64)

    if not spec.trailing_only:
        # For 5Y weekly mode, mark the last trading day of each ISO week so every
        # weekly K-line bar has an exact matching CYQ snapshot with zero look-ahead.
        week_end_indices: set[int] = set()
        if spec.weekly_snapshots:
            iso_keys = [
                pd.Timestamp(str(d)[:10]).isocalendar()[:2]
                for d in full["date"]
            ]
            for i in range(n):
                if i == n - 1 or iso_keys[i] != iso_keys[i + 1]:
                    week_end_indices.add(i)

        # Full-history accumulation from bar 0 with zero bar-0 seed bias
        dist = np.zeros(_NUM_BINS, dtype=np.float64)
        for i in range(n):
            row = full.iloc[i]
            apex = (
                float(row["open"]) + float(row["high"]) + float(row["low"]) + 2.0 * float(row["close"])
            ) / 5.0
            day_dist = _triangular_deposit(price_grid, float(row["low"]), float(row["high"]), apex, bin_widths=bin_widths)
            tr = float(eff_turns[i])
            dist = dist * (1.0 - tr) + day_dist * tr

            s = float(dist.sum())
            norm_dist = (dist / s) if s > 0 else day_dist
            if i == mig_idx:
                prev_dist_for_migration = norm_dist.copy()

            should_emit = (i in week_end_indices) if spec.weekly_snapshots else (i >= scrub_start)
            if should_emit:
                snapshots.append(
                    _summarize_distribution(
                        date_str=str(row["date"])[:10],
                        close=float(row["close"]),
                        price_grid=price_grid,
                        dist=norm_dist,
                    )
                )
            if i == n - 1:
                final_norm = norm_dist

        if spec.weekly_snapshots and len(snapshots) > _WEEKLY_SCRUB_WEEKS:
            snapshots = snapshots[-_WEEKLY_SCRUB_WEEKS:]
    else:
        # Tongdaxin-style short-term active chips: exact surviving chips formed
        # ONLY during the trailing `spec.window_bars` trading days ending at bar i.
        # Computed cleanly in O(window * bins) only for indices needed (mig_idx & scrub_start..n-1).
        win = spec.window_bars
        day_dists: list[np.ndarray] = []
        for i in range(n):
            if i < calc_from:
                day_dists.append(np.empty(0, dtype=np.float64))
            else:
                row = full.iloc[i]
                apex = (
                    float(row["open"]) + float(row["high"]) + float(row["low"]) + 2.0 * float(row["close"])
                ) / 5.0
                day_dists.append(_triangular_deposit(price_grid, float(row["low"]), float(row["high"]), apex, bin_widths=bin_widths))

        # Suffix survival products for exact windowed sum
        for i in range(n):
            if i != mig_idx and i < scrub_start:
                continue
            start_k = max(0, i - win + 1)
            dist = np.zeros(_NUM_BINS, dtype=np.float64)
            surv = 1.0
            for k in range(i, start_k - 1, -1):
                tr_k = float(eff_turns[k])
                dist += day_dists[k] * (tr_k * surv)
                surv *= (1.0 - tr_k)
            s = float(dist.sum())
            norm_dist = (dist / s) if s > 0 else day_dists[i]
            if i == mig_idx:
                prev_dist_for_migration = norm_dist.copy()
            if i >= scrub_start:
                row = full.iloc[i]
                snapshots.append(
                    _summarize_distribution(
                        date_str=str(row["date"])[:10],
                        close=float(row["close"]),
                        price_grid=price_grid,
                        dist=norm_dist,
                    )
                )
            if i == n - 1:
                final_norm = norm_dist

    latest = snapshots[-1]
    peak_zones = _extract_peak_zones(price_grid, final_norm, float(full.iloc[-1]["close"]))
    migration = _analyze_migration(
        price_grid=price_grid,
        prev_dist=prev_dist_for_migration,
        curr_dist=final_norm,
        lookback_df=full.iloc[mig_idx:].reset_index(drop=True),
        lookback_days=actual_lb,
    )

    return CyqTimeframeResult(
        key=spec.key,
        label=spec.label,
        window_bars=min(n, spec.window_bars),
        decay_factor=spec.decay_factor,
        price_grid=[round(float(p), 2) for p in price_grid],
        latest=latest,
        peak_zones=peak_zones,
        migration=migration,
        history_snapshots=snapshots,
        turnover_estimated=turnover_estimated,
    )


def compute_multi_timeframe_cyq(
    df: pd.DataFrame,
    turnover_estimated: bool = False,
) -> dict[str, CyqTimeframeResult]:
    """Compute Long (3Y), Mid (1Y), and Short (90D trailing active) CYQ."""
    return {
        spec.key: compute_cyq_for_timeframe(df, spec, turnover_estimated=turnover_estimated)
        for spec in TIMEFRAME_SPECS
    }
