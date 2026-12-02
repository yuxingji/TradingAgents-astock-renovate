"""Deterministic A-share risk, reward/risk, position-sizing & pattern-context engine.

Core design philosophy:
1. Deterministic hard rules ALWAYS come before LLM interpretation.
2. Quantify structure rather than issuing binary vetoes: weak market lowers the
   position cap to 10%; ONLY an acute crash day locks the cap to 0%.
3. Stop-loss (`invalidation_price`) must sit at least 1x ATR14 below close so
   normal daily noise cannot produce artificially inflated R:R ratios.
4. Position sizing combines market-regime cap and 1% risk-per-trade budget
   (using effective risk distance including empirical board stop slippage).
5. Historical pattern stats are strictly loaded from reproducible backtests
   (`reports/backtest_results.json`) with honest out-of-sample confirmation flags.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from renovate.analytics.backtest import PATTERN_REGISTRY, board_group as _board_group
from renovate.data.models import (
    CyqTimeframeResult,
    HistoricalPatternStat,
    MarketWeather,
    PositionAssessment,
    PositionSizingPlan,
    PullbackVsBreakdown,
    RiskDashboard,
    RiskRewardPlan,
    StockExtras,
    WarningItem,
)

DEFAULT_BACKTEST_REPORT_PATH = Path(__file__).resolve().parent.parent.parent / "reports" / "backtest_results.json"
_REPORT_CACHE: dict[str, tuple[int, dict[str, Any]]] = {}

# Fallback empirical board stop-loss slippage magnitudes: (p95, avg, worst) positive %
_DEFAULT_BOARD_SLIPPAGE: dict[str, tuple[float, float, float]] = {
    "10cm": (0.87, 0.15, 18.45),
    "20cm": (1.04, 0.18, 16.08),
    "30cm": (1.50, 0.30, 20.0),
}

_REGIME_CAP_FALLBACK: dict[str, float] = {
    "bull": 20.0,
    "caution": 15.0,
    "bear_veto": 10.0,
}


def _load_backtest_report(report_path: Path = DEFAULT_BACKTEST_REPORT_PATH) -> dict[str, Any] | None:
    """Load `reports/backtest_results.json` with mtime-based in-memory caching."""
    try:
        if not report_path.is_file():
            return None
        key = str(report_path.resolve())
        mtime_ns = report_path.stat().st_mtime_ns
        cached = _REPORT_CACHE.get(key)
        if cached is not None and cached[0] == mtime_ns:
            return cached[1]
        data = json.loads(report_path.read_text(encoding="utf-8"))
        _REPORT_CACHE[key] = (mtime_ns, data)
        return data
    except Exception:
        return None


def _lot_rules(code: str) -> tuple[int, int]:
    """Return (min_lot_shares, lot_step_shares) by official A-share board rules.

    - 科创板 (688/689): 200 shares minimum, increments by 1 share.
    - 北交所 (920/83/87/88/43): 100 shares minimum, increments by 1 share.
    - 主板 / 创业板 / ETF: 100 shares minimum, increments by 100 shares.
    """
    c = str(code or "").strip()
    if c.startswith(("688", "689")):
        return 200, 1
    if c.startswith(("920", "83", "87", "88", "43", "8", "4")):
        return 100, 1
    return 100, 100


def _is_etf_code(code: str) -> bool:
    c = str(code or "").strip()
    return c.isdigit() and len(c) == 6 and c.startswith(("51", "56", "58", "15", "16"))


def _detect_etf_limit_pct(code: str, df: pd.DataFrame | None = None) -> tuple[Literal["10cm", "20cm"], int]:
    """Detect whether an A-share ETF has ±20% or ±10% daily price limits.

    - `588xxx` (STAR Market ETFs) are always ±20%.
    - ChiNext/dual-board ETFs on SZ (`159xxx`, e.g. `159915`, `159949`) also carry ±20% limits:
      detect empirically whenever any trailing historical bar exhibits `10.5% < |pct_chg| <= 20.5%`.
    """
    c = str(code or "").strip()
    if c.startswith("588"):
        return "20cm", 20
    if df is not None and len(df) >= 2:
        tail = df.tail(750)
        closes = tail["close"].astype(float)
        prev_c = closes.shift(1)
        valid = (prev_c > 0) & (closes > 0)
        abs_pct = ((closes - prev_c).abs() / prev_c * 100.0)[valid]
        if ((abs_pct > 10.5) & (abs_pct <= 20.5)).any():
            return "20cm", 20
    return "10cm", 10


def _board_meta(code: str, df: pd.DataFrame | None = None) -> tuple[str, Literal["10cm", "20cm", "30cm"], int]:
    """Return (board_name, board_group, daily_limit_pct_int) for an A-share stock or ETF code."""
    c = str(code or "").strip()
    if _is_etf_code(c):
        b_group, b_limit = _detect_etf_limit_pct(c, df)
        return "ETF", b_group, b_limit
    if c.startswith(("688", "689")):
        return "科创板", "20cm", 20
    if c.startswith(("300", "301")):
        return "创业板", "20cm", 20
    if c.startswith(("8", "4", "92")):
        return "北交所", "30cm", 30
    grp = _board_group(c) if c else "10cm"
    return "主板", grp, 10


def _compute_etf_own_slippage(df: pd.DataFrame, b_limit: int) -> tuple[float, float, float]:
    """Estimate ETF slippage strictly from the ETF's own historical K-line (never stock limit-down stats).

    Returns positive magnitudes `(p95_overnight_gap_down_pct, avg_overnight_gap_down_pct, max_single_day_drop_pct)`:
    - `p95` / `avg`: 95th percentile & mean of down-opening overnight gaps `(prev_close - open) / prev_close`
      across trailing 750 bars (realistic overnight stop slippage for liquid market-maker ETFs).
    - `worst`: ETF's own historical maximum single-day close-to-close drop magnitude over trailing 750 bars.
    - Filters ONLY corrupt/unadjusted outliers `> 20.5%` (never clips at `10.5%`, so ±20% ChiNext/STAR ETFs
      like `159915` keep their real >10.5% drop days).
    """
    if df is None or len(df) < 10:
        return 0.50, 0.20, float(b_limit)

    tail = df.tail(750).copy()
    prev_c = tail["close"].astype(float).shift(1)
    opens = tail["open"].astype(float)
    closes = tail["close"].astype(float)

    valid = (prev_c > 0) & (opens > 0) & (closes > 0)
    gap_down = ((prev_c - opens) / prev_c * 100.0)[valid]
    gap_down = gap_down[(gap_down > 0.0) & (gap_down <= 20.5)]

    day_drop = ((prev_c - closes) / prev_c * 100.0)[valid]
    day_drop = day_drop[(day_drop > 0.0) & (day_drop <= 20.5)]

    if len(gap_down) >= 15:
        p95_val = round(float(np.percentile(gap_down.to_numpy(dtype=np.float64), 95)), 2)
        avg_val = round(float(gap_down.mean()), 2)
    elif len(gap_down) >= 3:
        p95_val = round(float(gap_down.max()), 2)
        avg_val = round(float(gap_down.mean()), 2)
    else:
        p95_val, avg_val = 0.50, 0.20

    worst_val = round(float(day_drop.max()), 2) if len(day_drop) >= 3 else float(b_limit)
    return p95_val, avg_val, worst_val


def _compute_atr14_pct(df: pd.DataFrame) -> float:
    """14-day Average True Range divided by latest close (decimal ratio, e.g. 0.045 = 4.5%)."""
    if df is None or len(df) < 2:
        return 0.03
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # Exclude row 0 (no real previous close) when len >= 2
    valid_tr = tr.iloc[1:]
    window = min(14, len(valid_tr))
    atr14 = float(valid_tr.tail(window).mean()) if window > 0 else 0.0
    latest_close = float(close.iloc[-1])
    if latest_close <= 0 or atr14 <= 0:
        return 0.03
    return max(atr14 / latest_close, 0.005)


def _lookup_board_slippage(
    b_group: Literal["10cm", "20cm", "30cm"],
    report: dict[str, Any] | None,
) -> tuple[float, float, float]:
    """Return positive magnitudes (p95_slippage_pct, avg_slippage_pct, worst_slippage_pct) for board group."""
    default_p95, default_avg, default_worst = _DEFAULT_BOARD_SLIPPAGE.get(b_group, (0.80, 0.20, 12.0))
    if not report:
        return default_p95, default_avg, default_worst
    csi = report.get("csi300_universe") or {}
    board_map = csi.get("empirical_board_stop_slippage") or {}
    entry = board_map.get(b_group)
    if not entry:
        return default_p95, default_avg, default_worst
    p95_mag = abs(float(entry.get("p95_stop_slippage_pct", default_p95)))
    avg_mag = abs(float(entry.get("avg_stop_slippage_pct", default_avg)))
    worst_mag = abs(float(entry.get("worst_stop_slippage_pct", default_worst)))
    return round(p95_mag, 2), round(avg_mag, 2), round(worst_mag, 2)


def _find_overhead_targets(
    cyq_mid: CyqTimeframeResult,
    latest_close: float,
    resistance_zone: tuple[float, float] | None,
    cum_threshold_pct: float = 8.0,
    cum_t2_threshold_pct: float = 20.0,
) -> tuple[float | None, float | None, Literal["cyq_cumulative_trap", "cyq_resistance_peak", "resistance_zone", "none"]]:
    """Find nearest overhead resistance using cumulative trapped-chip mass (>=8%) plus CYQ peaks.

    Scanning cumulative trapped chips from current price upward prevents R:R inflation
    when heavy overhead chip piles sit below the highest named peak in `peak_zones`.
    """
    min_above = latest_close * 1.005
    cum_t1: float | None = None
    cum_t2: float | None = None
    cum_pct = 0.0
    for p, b in zip(cyq_mid.price_grid, cyq_mid.latest.bins):
        if p <= min_above:
            continue
        cum_pct += float(b)
        if cum_t1 is None and cum_pct >= cum_threshold_pct:
            cum_t1 = round(float(p), 2)
        if cum_t2 is None and cum_pct >= cum_t2_threshold_pct:
            cum_t2 = round(float(p), 2)
            break

    target_peaks = sorted(
        [round(float(z.price), 2) for z in cyq_mid.peak_zones if z.kind == "resistance" and z.price > min_above]
    )

    target_source: Literal["cyq_cumulative_trap", "cyq_resistance_peak", "resistance_zone", "none"] = "none"
    target_1: float | None = None
    if cum_t1 is not None and target_peaks:
        if cum_t1 <= target_peaks[0]:
            target_1 = cum_t1
            target_source = "cyq_cumulative_trap"
        else:
            target_1 = target_peaks[0]
            target_source = "cyq_resistance_peak"
    elif cum_t1 is not None:
        target_1 = cum_t1
        target_source = "cyq_cumulative_trap"
    elif target_peaks:
        target_1 = target_peaks[0]
        target_source = "cyq_resistance_peak"
    elif resistance_zone and resistance_zone[0] > min_above:
        target_1 = round(float(resistance_zone[0]), 2)
        target_source = "resistance_zone"

    target_2: float | None = None
    if target_1 is not None:
        higher_peaks = [p for p in target_peaks if p > target_1 * 1.03]
        if higher_peaks:
            target_2 = higher_peaks[0]
        elif cum_t2 is not None and cum_t2 > target_1 * 1.05:
            target_2 = cum_t2
        elif resistance_zone and resistance_zone[1] > target_1 * 1.05:
            target_2 = round(float(resistance_zone[1]), 2)

    return target_1, target_2, target_source


def _evaluate_historical_patterns(
    df: pd.DataFrame,
    report: dict[str, Any] | None,
) -> tuple[list[HistoricalPatternStat], str]:
    """Evaluate locked PIT patterns on the latest bar and attach reproducible CSI 300 stats."""
    if df is None or df.empty:
        return [], "无可比历史形态（K 线数据不足）"

    t_last = len(df) - 1
    matched_keys: list[str] = []
    for pkey, (_, sig_fn) in PATTERN_REGISTRY.items():
        try:
            if sig_fn(df, t_last):
                matched_keys.append(pkey)
        except Exception:
            continue

    if not matched_keys:
        return [], "无可比历史形态（当前未命中已回测的形态A / 形态B）"

    csi = (report or {}).get("csi300_universe") or {}
    patterns_data = csi.get("patterns") or {}
    loaded = csi.get("constituent_loaded", 300)
    universe_label = f"沪深300当前成分股({loaded}只, 后复权hfq, 含幸存者偏差)"

    results: list[HistoricalPatternStat] = []
    for pkey in matched_keys:
        plabel = PATTERN_REGISTRY[pkey][0]
        pdata = patterns_data.get(pkey) or {}
        oos_h15 = ((pdata.get("out_of_sample") or {}).get("horizons") or {}).get("15d", {}).get("hold") or {}
        is_h15 = ((pdata.get("in_sample") or {}).get("horizons") or {}).get("15d", {}).get("hold") or {}

        oos_p = oos_h15.get("pattern") or {}
        oos_b = oos_h15.get("baseline") or {}
        oos_d = oos_h15.get("diff") or {}
        is_p = is_h15.get("pattern") or {}
        is_d = is_h15.get("diff") or {}

        oos_confirmed = bool(oos_h15.get("statistically_confirmed", False))
        status_label = "样本外证实" if oos_confirmed else "样本外未证实"

        oos_ci_raw = oos_p.get("win_rate_ci95_range")
        oos_ci = (float(oos_ci_raw[0]), float(oos_ci_raw[1])) if isinstance(oos_ci_raw, (list, tuple)) and len(oos_ci_raw) == 2 else None
        is_ci_raw = is_p.get("win_rate_ci95_range")
        is_ci = (float(is_ci_raw[0]), float(is_ci_raw[1])) if isinstance(is_ci_raw, (list, tuple)) and len(is_ci_raw) == 2 else None
        oos_dr_raw = oos_p.get("date_range")
        oos_dr = (str(oos_dr_raw[0]), str(oos_dr_raw[1])) if isinstance(oos_dr_raw, (list, tuple)) and len(oos_dr_raw) == 2 else None

        top3_share = float(oos_p.get("top3_months_share_pct") or 0.0)
        note_parts = [
            "统计基于当前沪深300成分股后复权回测，存在幸存者偏差（偏乐观上界）。",
        ]
        if top3_share >= 30.0:
            note_parts.append(f"样本外信号高度聚集（前3个月占比 {top3_share:.1f}%），月度分块自举置信区间较宽。")
        if not oos_confirmed:
            note_parts.append("2025–2026 样本外未证实相对随机基准存在稳定正超额，仅作历史分布参考，不构成看涨依据。")

        results.append(
            HistoricalPatternStat(
                pattern_key=pkey,
                pattern_label=plabel,
                universe_label=universe_label,
                horizon_days=15,
                oos_n=int(oos_p.get("n") or 0),
                oos_distinct_signal_dates=int(oos_p.get("distinct_signal_dates") or 0),
                oos_top3_months_share_pct=top3_share,
                oos_win_rate_pct=float(oos_p["win_rate_pct"]) if oos_p.get("win_rate_pct") is not None else None,
                oos_win_rate_ci95_range=oos_ci,
                oos_baseline_win_rate_pct=float(oos_b["win_rate_pct"]) if oos_b.get("win_rate_pct") is not None else None,
                oos_mean_diff_pp=float(oos_d["mean_pp"]) if oos_d.get("mean_pp") is not None else None,
                oos_median_diff_pp=float(oos_d["median_pp"]) if oos_d.get("median_pp") is not None else None,
                oos_date_equal_mean_pct=float(oos_p["date_equal_mean_pct"]) if oos_p.get("date_equal_mean_pct") is not None else None,
                oos_date_range=oos_dr,
                is_n=int(is_p.get("n") or 0),
                is_win_rate_pct=float(is_p["win_rate_pct"]) if is_p.get("win_rate_pct") is not None else None,
                is_win_rate_ci95_range=is_ci,
                is_mean_diff_pp=float(is_d["mean_pp"]) if is_d.get("mean_pp") is not None else None,
                is_median_diff_pp=float(is_d["median_pp"]) if is_d.get("median_pp") is not None else None,
                oos_confirmed=oos_confirmed,
                status_label=status_label,
                note="".join(note_parts),
            )
        )

    labels = "；".join(f"{r.pattern_label}（{r.status_label}）" for r in results)
    return results, f"当前命中 {len(results)} 项已回测形态：{labels}"


def _compute_atr_ratio(df: pd.DataFrame) -> float:
    """Recent 5-day ATR / 20-day ATR to spot sudden crash-volatility spikes."""
    if len(df) < 25:
        return 1.0
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    prev_close = df["close"].astype(float).shift(1).fillna(df["open"].astype(float))
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr5 = float(tr.tail(5).mean())
    atr20 = float(tr.tail(25).iloc[:-5].mean())
    return round(atr5 / atr20, 2) if atr20 > 0 else 1.0


def evaluate_pullback_vs_breakdown(
    df: pd.DataFrame,
    cyq_long: CyqTimeframeResult,
    cyq_mid: CyqTimeframeResult,
    cyq_short: CyqTimeframeResult,
) -> PullbackVsBreakdown:
    """5-dimension deterministic classifier: Healthy Pullback vs Top Breakdown."""
    close_s = df["close"].astype(float)
    vol_s = df["volume"].astype(float)
    latest_close = float(close_s.iloc[-1])

    ma20_s = close_s.rolling(20, min_periods=5).mean()
    ma60_s = close_s.rolling(60, min_periods=20).mean()
    ma20 = float(ma20_s.iloc[-1])
    ma20_prev = float(ma20_s.iloc[-6]) if len(ma20_s) >= 6 else ma20
    ma60 = float(ma60_s.iloc[-1])
    ma60_prev = float(ma60_s.iloc[-11]) if len(ma60_s) >= 11 else ma60

    # 3-year relative position & drawdown from 60-day high
    hi_3y = float(df["high"].tail(750).max())
    lo_3y = float(df["low"].tail(750).min())
    pos_3y_pct = ((latest_close - lo_3y) / max(hi_3y - lo_3y, 1e-6)) * 100.0
    hi_60d = float(df["high"].tail(60).max())
    dd_from_60d_pct = ((latest_close - hi_60d) / max(hi_60d, 1e-6)) * 100.0

    # Down-day volume vs up-day volume over last 10 bars
    recent10 = df.tail(10)
    down_bars = recent10[recent10["pct_chg"] < -0.5]
    up_bars = recent10[recent10["pct_chg"] > 0.5]
    down_vol = float(down_bars["volume"].mean()) if not down_bars.empty else 0.0
    up_vol = float(up_bars["volume"].mean()) if not up_bars.empty else 0.0
    vol_ma20 = float(vol_s.tail(20).mean()) if len(vol_s) >= 5 else 1.0
    heavy_down_volume = (down_vol > vol_ma20 * 1.25) or (up_vol > 0 and down_vol > up_vol * 1.35)

    atr_ratio = _compute_atr_ratio(df)

    checklist: list[WarningItem] = []
    breakdown_score = 0

    # 1. 大周期筹码搬家（最关键）
    if cyq_long.migration.status == "distributing" or cyq_mid.migration.status == "distributing":
        breakdown_score += 2
        checklist.append(
            WarningItem(
                code="CHIP_MIGRATION_TOP",
                severity="red",
                category="大周期筹码",
                title="大周期筹码上移搬家（派发迹象）",
                detail=cyq_long.migration.summary if cyq_long.migration.status == "distributing" else cyq_mid.migration.summary,
                metric_value=f"低位峰 {cyq_long.migration.low_zone_delta_pct:+.1f}%",
            )
        )
    elif cyq_long.migration.status == "locked":
        checklist.append(
            WarningItem(
                code="CHIP_LOCKED",
                severity="green",
                category="大周期筹码",
                title="长周期底仓筹码锁定较好",
                detail=cyq_long.migration.summary,
                metric_value=f"低位留存 {cyq_long.migration.low_zone_curr_pct:.1f}%",
            )
        )
    else:
        checklist.append(
            WarningItem(
                code="CHIP_MIGRATION_NEUTRAL",
                severity="yellow",
                category="大周期筹码",
                title="长周期筹码处于换手过渡期",
                detail=cyq_long.migration.summary,
                metric_value=f"低位变化 {cyq_long.migration.low_zone_delta_pct:+.1f}%",
            )
        )

    # 2. 关键趋势生命线（MA20 / MA60）
    if latest_close < ma60 and ma20 < ma20_prev:
        breakdown_score += 2
        checklist.append(
            WarningItem(
                code="MA60_BROKEN",
                severity="red",
                category="趋势结构",
                title="有效跌破 60 日中期生命线且短均线向下",
                detail=f"现价 {latest_close:.2f} 低于 60 日线({ma60:.2f}) 与 20 日线({ma20:.2f})，已不属于主升浪健康回踩。",
                metric_value=f"较MA60 {(latest_close/ma60 - 1)*100:+.1f}%",
            )
        )
    elif latest_close < ma20:
        breakdown_score += 1
        checklist.append(
            WarningItem(
                code="MA20_BROKEN",
                severity="yellow",
                category="趋势结构",
                title="跌破 20 日线，暂处短线回调",
                detail=f"现价 {latest_close:.2f} 低于 20 日线({ma20:.2f})，未收复前不能确认止跌。",
                metric_value=f"较MA20 {(latest_close/ma20 - 1)*100:+.1f}%",
            )
        )
    else:
        checklist.append(
            WarningItem(
                code="TREND_INTACT",
                severity="green",
                category="趋势结构",
                title="站在 20/60 日均线上方",
                detail=f"现价 {latest_close:.2f} 高于 20 日线({ma20:.2f})，趋势尚未破坏。",
                metric_value=f"较MA20 {(latest_close/ma20 - 1)*100:+.1f}%",
            )
        )

    # 3. 量价结构（放量砸盘 vs 缩量洗盘）
    if heavy_down_volume and dd_from_60d_pct <= -6.0:
        breakdown_score += 2
        checklist.append(
            WarningItem(
                code="HEAVY_SELL_VOLUME",
                severity="red",
                category="量价结构",
                title="下跌伴随明显放量砸盘（非温和洗盘）",
                detail="近 10 日阴线均量显著高于阳线或 20 日均量，属于资金出逃特征而非缩量回踩。",
                metric_value=f"近60日回撤 {dd_from_60d_pct:.1f}%",
            )
        )
    elif dd_from_60d_pct <= -4.0 and not heavy_down_volume:
        checklist.append(
            WarningItem(
                code="SHRINKING_PULLBACK",
                severity="green",
                category="量价结构",
                title="回调过程量能相对温和",
                detail="下跌日未出现持续失控放量，暂未见大规模恐慌踩踏。",
                metric_value=f"近60日回撤 {dd_from_60d_pct:.1f}%",
            )
        )
    else:
        checklist.append(
            WarningItem(
                code="VOLUME_NEUTRAL",
                severity="yellow",
                category="量价结构",
                title="量价暂平稳，需紧盯高位换手",
                detail="未出现极端放量砸盘，但需防高位滞涨放量。",
                metric_value=f"换手 {float(df.iloc[-1].get('turnover_pct', 0)):.1f}%",
            )
        )

    # 4. 波动率骤升（流动性踩踏检测）
    if atr_ratio >= 1.45 and dd_from_60d_pct <= -8.0:
        breakdown_score += 1
        checklist.append(
            WarningItem(
                code="VOLATILITY_SPIKE",
                severity="red",
                category="下杀烈度",
                title="波动率骤增（踩踏急跌特征）",
                detail=f"近 5 日平均振幅是前期 20 日的 {atr_ratio:.2f} 倍，下杀过急，严禁徒手接飞刀。",
                metric_value=f"ATR比 {atr_ratio:.2f}x",
            )
        )
    else:
        checklist.append(
            WarningItem(
                code="VOLATILITY_OK",
                severity="green",
                category="下杀烈度",
                title="日内波动幅度处于可控区间",
                detail=f"近 5 日振幅与前期比值为 {atr_ratio:.2f} 倍，暂未出现失控踩踏。",
                metric_value=f"ATR比 {atr_ratio:.2f}x",
            )
        )

    # 5. 3年大周期位置
    if pos_3y_pct >= 78.0:
        breakdown_score += 1
        checklist.append(
            WarningItem(
                code="HIGH_3Y_POSITION",
                severity="yellow",
                category="3年大周期位置",
                title="处于近 3 年价格高位区（赔率偏低）",
                detail=f"现价位于 3 年高低区间({lo_3y:.2f}–{hi_3y:.2f})的 {pos_3y_pct:.0f}% 位置，高位回落杀伤力大。",
                metric_value=f"3年分位 {pos_3y_pct:.0f}%",
            )
        )
    else:
        checklist.append(
            WarningItem(
                code="POS_3Y_OK",
                severity="green",
                category="3年大周期位置",
                title="未处于 3 年极端山顶区",
                detail=f"现价位于 3 年高低区间({lo_3y:.2f}–{hi_3y:.2f})的 {pos_3y_pct:.0f}% 位置。",
                metric_value=f"3年分位 {pos_3y_pct:.0f}%",
            )
        )

    bias_ma20_pct = (latest_close / max(ma20, 1e-6) - 1.0) * 100.0

    # Final classification
    if breakdown_score >= 4 and dd_from_60d_pct <= -8.0:
        return PullbackVsBreakdown(
            verdict="top_breakdown",
            verdict_label="见顶瓦解 / 派发破位（非健康回踩）",
            risk_level="red",
            summary="大周期筹码松动/破位伴随明显杀跌，这属于【趋势瓦解】而不是【牛市健康回踩】，切勿幻想马上创出新高。",
            checklist=checklist,
        )
    if latest_close < ma20 and ma20 < ma20_prev and latest_close < ma60 and ma60 <= ma60_prev:
        return PullbackVsBreakdown(
            verdict="downtrend_knife",
            verdict_label="下降通道（左侧接飞刀高危区）",
            risk_level="red",
            summary="中短期均线同步向下发散、上方堆积套牢盘，仍在下跌通道中，严禁盲目抄底和补仓。",
            checklist=checklist,
        )
    if bias_ma20_pct >= 12.0 or (bias_ma20_pct >= 6.0 and cyq_short.latest.profit_ratio >= 92.0):
        return PullbackVsBreakdown(
            verdict="uptrend_extended",
            verdict_label="短期过热 / 追高偏离区",
            risk_level="yellow",
            summary=f"短期涨幅偏离 20 日均线 {bias_ma20_pct:+.1f}%（短线获利盘 {cyq_short.latest.profit_ratio:.0f}%），此时追买极易买在短期高位。",
            checklist=checklist,
        )
    if latest_close >= ma60 and dd_from_60d_pct <= -4.0 and breakdown_score <= 1:
        return PullbackVsBreakdown(
            verdict="healthy_pullback",
            verdict_label="暂属温和回踩（需守住支撑峰）",
            risk_level="green",
            summary="中期均线与大周期筹码尚未破坏，回调量能相对克制；但仍须设定明确跌破止损位，绝不无脑满仓。",
            checklist=checklist,
        )
    return PullbackVsBreakdown(
        verdict="neutral_consolidation",
        verdict_label="震荡换手整理期",
        risk_level="yellow",
        summary="多空在当前筹码中枢拉锯，等待明确放量突破压力峰或缩量回踩支撑峰企稳。",
        checklist=checklist,
    )


def evaluate_risk_dashboard(
    df: pd.DataFrame,
    market_weather: MarketWeather,
    cyq_map: dict[str, CyqTimeframeResult],
    extras: StockExtras,
    holding_status: Literal["watching", "holding"] = "watching",
    user_cost: float | None = None,
    position_pct: float | None = None,
    code: str = "",
    backtest_report: dict[str, Any] | None = None,
    pattern_df: pd.DataFrame | None = None,
    pattern_df_unavailable_reason: str | None = None,
) -> RiskDashboard:
    """Run deterministic risk, R:R, position-cap, and empirical pattern evaluation."""
    cyq_long = cyq_map["long"]
    cyq_mid = cyq_map["mid"]
    cyq_short = cyq_map["short"]

    close_s = df["close"].astype(float)
    latest_close = float(close_s.iloc[-1])
    ma20_s = close_s.rolling(20, min_periods=5).mean()
    ma20 = float(ma20_s.iloc[-1])
    ma20_prev5 = float(ma20_s.iloc[-6]) if len(ma20_s) >= 6 else ma20

    pullback = evaluate_pullback_vs_breakdown(df, cyq_long, cyq_mid, cyq_short)
    hard_warnings: list[WarningItem] = []

    # 1. Market-wide regime / acute crash warning
    if market_weather.is_acute_crash_day:
        hard_warnings.append(
            WarningItem(
                code="MARKET_BEAR_VETO",
                severity="red",
                category="大盘风控",
                title="急跌日风控触发（当日仓位上限锁定 0%）",
                detail=market_weather.veto_banner,
                metric_value="仓位上限 0%",
            )
        )
    elif market_weather.veto_active:
        hard_warnings.append(
            WarningItem(
                code="MARKET_BEAR_VETO",
                severity="yellow",
                category="大盘风控",
                title="大盘弱势破位（单票仓位上限压低至 10%）",
                detail=market_weather.veto_banner,
                metric_value="仓位上限 10%",
            )
        )

    # 2. Chasing risk (require actual upward extension, not just slow-bull profit cushion)
    cost_dev_pct = (latest_close / max(cyq_mid.latest.avg_cost, 1e-6) - 1.0) * 100.0
    bias_ma20_pct = (latest_close / max(ma20, 1e-6) - 1.0) * 100.0
    if cost_dev_pct >= 15.0 or (bias_ma20_pct >= 10.0 and cyq_short.latest.profit_ratio >= 92.0):
        hard_warnings.append(
            WarningItem(
                code="CHASING_RISK_HIGH",
                severity="red",
                category="追高警报",
                title="追高风险极高（远离筹码平均成本）",
                detail=(
                    f"现价 {latest_close:.2f} 高出中期筹码平均成本({cyq_mid.latest.avg_cost:.2f}) "
                    f"{cost_dev_pct:+.1f}%（较MA20 {bias_ma20_pct:+.1f}%），短线获利盘高达 {cyq_short.latest.profit_ratio:.0f}%，随时面临获利回吐砸盘！"
                ),
                metric_value=f"偏离 {cost_dev_pct:+.1f}%",
            )
        )
    elif cost_dev_pct >= 8.0 or (bias_ma20_pct >= 4.0 and cyq_short.latest.profit_ratio >= 92.0):
        hard_warnings.append(
            WarningItem(
                code="CHASING_RISK_MED",
                severity="yellow",
                category="追高警报",
                title="短线获利盘较高，不宜急追",
                detail=(
                    f"现价较中期平均成本偏离 {cost_dev_pct:+.1f}%（短线获利盘 {cyq_short.latest.profit_ratio:.0f}%），"
                    "慢牛/逆势股可等回踩均线或支撑峰再观察，切忌拉升时追高。"
                ),
                metric_value=f"偏离 {cost_dev_pct:+.1f}%",
            )
        )

    # 3. Overhead trapping wall (上方 15% 内密集套牢盘)
    if cyq_mid.latest.upper_trap_ratio >= 35.0:
        hard_warnings.append(
            WarningItem(
                code="OVERHEAD_TRAP_WALL",
                severity="red",
                category="套牢盘压力",
                title="上方存在厚重套牢筹码墙（反弹极易受阻）",
                detail=(
                    f"在现价上方 0%–15% 区间内堆积了 {cyq_mid.latest.upper_trap_ratio:.1f}% 的中期套牢筹码，"
                    "一旦反弹就会遇到大量解套盘抛压。"
                ),
                metric_value=f"上方套牢 {cyq_mid.latest.upper_trap_ratio:.1f}%",
            )
        )
    elif cyq_mid.latest.upper_trap_ratio >= 20.0:
        hard_warnings.append(
            WarningItem(
                code="OVERHEAD_TRAP_MED",
                severity="yellow",
                category="套牢盘压力",
                title="上方存在中等套牢压力",
                detail=f"现价上方 15% 内有 {cyq_mid.latest.upper_trap_ratio:.1f}% 套牢筹码，反弹需放量消化。",
                metric_value=f"上方套牢 {cyq_mid.latest.upper_trap_ratio:.1f}%",
            )
        )

    # 4. Chip concentration (筹码干净度)
    if cyq_mid.latest.concentration_90 <= 12.0:
        hard_warnings.append(
            WarningItem(
                code="CHIP_CLEAN",
                severity="green",
                category="筹码干净度",
                title="中期筹码高度集中（结构干净）",
                detail=f"90% 筹码集中度仅 {cyq_mid.latest.concentration_90:.1f}%，说明筹码收敛充分，大资金博弈成本一致。",
                metric_value=f"集中度 {cyq_mid.latest.concentration_90:.1f}%",
            )
        )
    elif cyq_mid.latest.concentration_90 >= 25.0:
        hard_warnings.append(
            WarningItem(
                code="CHIP_DISPERSED",
                severity="yellow",
                category="筹码干净度",
                title="筹码发散混乱（多峰博弈）",
                detail=f"90% 筹码集中度达 {cyq_mid.latest.concentration_90:.1f}%，成本分散，资金合力不强。",
                metric_value=f"集中度 {cyq_mid.latest.concentration_90:.1f}%",
            )
        )

    # 5. Long-term chip migration (3Y distribution check)
    if cyq_long.migration.status == "distributing":
        hard_warnings.append(
            WarningItem(
                code="LONG_TERM_DISTRIBUTION",
                severity="red",
                category="3年大周期筹码",
                title="警告：3 年大周期出现主力高位派发！",
                detail=cyq_long.migration.summary,
                metric_value=f"高位+{cyq_long.migration.high_zone_delta_pct:.1f}%",
            )
        )

    # 6. Lockup expiry hazard (未来 90 天内限售解禁)
    upcoming_lockups = [
        lk for lk in extras.lockups
        if lk.free_date >= market_weather.as_of_date
    ]
    if upcoming_lockups:
        total_ratio = sum((lk.free_ratio_pct or 0.0) for lk in upcoming_lockups)
        sev: Literal["red", "yellow"] = "red" if total_ratio >= 5.0 else "yellow"
        hard_warnings.append(
            WarningItem(
                code="LOCKUP_HAZARD",
                severity=sev,
                category="解禁排雷",
                title=f"未来 90 天存在限售股解禁（共 {len(upcoming_lockups)} 批）",
                detail=(
                    f"最近一批解禁日 {upcoming_lockups[0].free_date}（{upcoming_lockups[0].free_shares_wan:.0f} 万股，"
                    f"{upcoming_lockups[0].share_type or '限售股'}），低成本筹码解禁可能冲击现有筹码峰。"
                ),
                metric_value=f"占比 {total_ratio:.1f}%" if total_ratio > 0 else f"{len(upcoming_lockups)} 批",
            )
        )

    # 7. Holder count surge (股东户数暴增 = 筹码派发给散户；超过 180 天的陈旧数据不触发红绿灯)
    if len(extras.holders) >= 2:
        latest_h = extras.holders[0]
        prev_h = extras.holders[1]
        holder_age_days = 0
        try:
            as_of_dt = datetime.strptime(market_weather.as_of_date[:10], "%Y-%m-%d").date()
            holder_dt = datetime.strptime(latest_h.end_date[:10], "%Y-%m-%d").date()
            holder_age_days = (as_of_dt - holder_dt).days
        except ValueError:
            holder_age_days = 0

        if holder_age_days <= 180:
            chg = (
                latest_h.change_pct
                if latest_h.change_pct is not None
                else ((latest_h.holder_num - prev_h.holder_num) / max(prev_h.holder_num, 1) * 100.0)
            )
            if chg >= 15.0:
                hard_warnings.append(
                    WarningItem(
                        code="HOLDERS_SURGE",
                        severity="red",
                        category="股东户数",
                        title="股东户数大幅增加（筹码向散户发散！）",
                        detail=(
                            f"最新一期({latest_h.end_date})股东户数 {latest_h.holder_num:,} 户，较上期激增 +{chg:.1f}%，"
                            "典型的主力筹码分散给散户信号！"
                        ),
                        metric_value=f"+{chg:.1f}%",
                    )
                )
            elif chg <= -8.0:
                hard_warnings.append(
                    WarningItem(
                        code="HOLDERS_SHRINK",
                        severity="green",
                        category="股东户数",
                        title="股东户数明显减少（筹码趋向集中）",
                        detail=f"最新一期({latest_h.end_date})股东户数 {latest_h.holder_num:,} 户，较上期减少 {chg:.1f}%。",
                        metric_value=f"{chg:.1f}%",
                    )
                )

    # 8. Main-force 5-day fund flow divergence
    if extras.fund_flow_5d_net_wan is not None:
        if extras.fund_flow_5d_net_wan < -5000:
            hard_warnings.append(
                WarningItem(
                    code="FUND_OUTFLOW",
                    severity="yellow",
                    category="主力资金",
                    title="近 5 日主力资金明显净流出",
                    detail=f"近 5 日主力（超大单+大单）累计净流出 {abs(extras.fund_flow_5d_net_wan)/1e4:.2f} 亿元，警惕诱多。",
                    metric_value=f"{extras.fund_flow_5d_net_wan/1e4:+.2f}亿",
                )
            )
        elif extras.fund_flow_5d_net_wan > 5000:
            hard_warnings.append(
                WarningItem(
                    code="FUND_INFLOW",
                    severity="green",
                    category="主力资金",
                    title="近 5 日主力资金呈净流入",
                    detail=f"近 5 日主力累计净流入 +{extras.fund_flow_5d_net_wan/1e4:.2f} 亿元。",
                    metric_value=f"+{extras.fund_flow_5d_net_wan/1e4:.2f}亿",
                )
            )

    # Right-side stabilization gate (左侧永不给买点，必须满足右侧 3 条铁律)
    recent_low_10 = float(df["low"].tail(10).min())
    prev_low_20 = float(df["low"].tail(30).iloc[:-10].min()) if len(df) >= 20 else recent_low_10
    no_new_low = recent_low_10 >= prev_low_20 * 0.995
    above_rising_ma20 = (latest_close >= ma20) and (ma20 >= ma20_prev5 * 0.995)
    not_distributing = cyq_long.migration.status != "distributing" and cyq_mid.migration.status != "distributing"

    right_side_conditions = [
        {
            "label": "① 停止创新低（近10日未再创阶段新低）",
            "passed": no_new_low,
            "detail": f"近10日最低 {recent_low_10:.2f} vs 前期最低 {prev_low_20:.2f}",
        },
        {
            "label": "② 右侧趋势走平/拐头（站上20日线且未下砸）",
            "passed": above_rising_ma20,
            "detail": f"现价 {latest_close:.2f} / 20日线 {ma20:.2f} (5日前 {ma20_prev5:.2f})",
        },
        {
            "label": "③ 大中周期未出现主力高位搬家派发",
            "passed": not_distributing,
            "detail": "长周期状态: " + cyq_long.migration.status,
        },
        {
            "label": "④ 大盘未处弱势破位或急跌日风控状态",
            "passed": (not market_weather.veto_active) and (not market_weather.is_acute_crash_day),
            "detail": market_weather.regime_label,
        },
    ]
    # Keep left_side_blocked strictly aligned with all 4 displayed right-side gate conditions
    left_side_blocked = (
        (not above_rising_ma20)
        or (not no_new_low)
        or (not not_distributing)
        or market_weather.veto_active
        or market_weather.is_acute_crash_day
    )

    # Support / Resistance / Invalidation price
    support_peaks = [z.price for z in cyq_mid.peak_zones if z.kind in ("support", "current")]
    resist_peaks = [z.price for z in cyq_mid.peak_zones if z.kind == "resistance"]
    support_low = round(min(cyq_mid.latest.p15, min(support_peaks) if support_peaks else cyq_mid.latest.p15), 2)
    support_high = round(min(latest_close, max(support_peaks) if support_peaks else cyq_mid.latest.avg_cost), 2)
    if support_low > support_high:
        support_low, support_high = support_high, support_low
    support_zone = (support_low, support_high)

    resistance_zone = None
    if resist_peaks:
        r_lo = round(min(resist_peaks), 2)
        r_hi = round(max(max(resist_peaks), cyq_mid.latest.p85), 2)
        resistance_zone = (r_lo, r_hi)
    elif cyq_mid.latest.p85 > latest_close * 1.02:
        resistance_zone = (round(latest_close * 1.03, 2), round(cyq_mid.latest.p85, 2))

    # Actionable protective stop-loss: pick the CLOSER (higher) of recent 10d low
    # vs mid-term p15 support, while enforcing a minimum distance of max(1.5%, 1x ATR14)
    # below close so normal daily volatility never creates an artificially inflated R:R.
    atr14_ratio = _compute_atr14_pct(df)
    atr14_pct_val = round(atr14_ratio * 100.0, 2)
    min_stop_dist = max(0.015, atr14_ratio)
    max_stop_dist = min(0.25, max(0.10, min_stop_dist * 1.5))

    raw_stop = max(recent_low_10 * 0.985, cyq_mid.latest.p15 * 0.98)
    floor_stop = latest_close * (1.0 - max_stop_dist)
    ceiling_stop = latest_close * (1.0 - min_stop_dist)
    stop_floor_enforced = raw_stop > ceiling_stop
    invalidation_price = round(min(max(raw_stop, floor_stop), ceiling_stop), 2)

    # Risk / Reward plan (backend source of truth: cumulative >=8% overhead trapped chips + CYQ peaks)
    target_1, target_2, target_source = _find_overhead_targets(cyq_mid, latest_close, resistance_zone)

    lower_peaks = sorted(
        [z.price for z in cyq_mid.peak_zones if z.price < latest_close * 0.995],
        reverse=True,
    )
    support_1 = round(lower_peaks[0], 2) if lower_peaks else None

    upside_pct = round((target_1 / latest_close - 1.0) * 100.0, 2) if (target_1 and latest_close > 0) else None
    downside_pct = (
        round((1.0 - invalidation_price / latest_close) * 100.0, 2)
        if (latest_close > 0 and invalidation_price < latest_close)
        else None
    )
    risk_reward_ratio = (
        round(upside_pct / downside_pct, 2)
        if (upside_pct is not None and downside_pct is not None and downside_pct > 0)
        else None
    )
    stop_in_atr_multiple = (
        round(downside_pct / atr14_pct_val, 2)
        if (downside_pct is not None and atr14_pct_val > 0)
        else None
    )

    risk_reward = RiskRewardPlan(
        current_price=round(latest_close, 2),
        stop_price=invalidation_price,
        target_1=target_1,
        target_2=target_2,
        support_1=support_1,
        upside_pct=upside_pct,
        downside_pct=downside_pct,
        risk_reward_ratio=risk_reward_ratio,
        atr14_pct=atr14_pct_val,
        stop_in_atr_multiple=stop_in_atr_multiple,
        stop_floor_enforced=stop_floor_enforced,
        target_source=target_source,
    )

    # Load reproducible backtest report (for empirical slippage & historical pattern stats)
    report = backtest_report if backtest_report is not None else _load_backtest_report()

    # Position sizing plan: min(market_regime_cap, 1% risk budget / effective_risk_dist)
    # Stocks use p95 stop slippage from CSI300 hfq backtest; ETFs use the ETF's own historical
    # overnight gap-down P95 & single-day max drop (never individual-stock limit-down stats).
    b_name, b_group, b_limit = _board_meta(code, df=df)
    is_etf = _is_etf_code(code)
    if is_etf:
        emp_p95_slip, emp_avg_slip, emp_worst_slip = _compute_etf_own_slippage(df, b_limit)
        slippage_basis = "ETF自身历史隔夜低开P95 / 历史最大单日跌幅（非个股跌停统计）"
        slip_label = f"ETF自身历史隔夜低开P95 {emp_p95_slip:.2f}%"
    else:
        emp_p95_slip, emp_avg_slip, emp_worst_slip = _lookup_board_slippage(b_group, report)
        slippage_basis = f"个股回测{b_group}板块止损滑点P95"
        slip_label = f"{b_group}板块止损滑点P95 {emp_p95_slip:.2f}%"

    base_risk_dist_pct = max(downside_pct or 0.0, atr14_pct_val)
    effective_risk_dist_pct = round(base_risk_dist_pct + emp_p95_slip, 2)
    risk_per_trade_pct = 1.0
    risk_budget_cap_pct = (
        round(min(100.0, (risk_per_trade_pct / (effective_risk_dist_pct / 100.0))), 1)
        if effective_risk_dist_pct > 0
        else None
    )

    if market_weather.is_acute_crash_day:
        market_regime_cap_pct = 0.0
        max_position_pct = 0.0
        binding_constraint: Literal["acute_crash", "market_regime", "risk_budget"] = "acute_crash"
        sizing_reasons = [
            f"急跌日风控触发（{'，'.join(market_weather.acute_crash_reasons) or '多指数急跌'}），当日仓位上限锁定 0%"
        ]
    else:
        market_regime_cap_pct = (
            float(market_weather.regime_position_cap_pct)
            if market_weather.regime_position_cap_pct > 0
            else _REGIME_CAP_FALLBACK.get(market_weather.regime, 15.0)
        )
        if risk_budget_cap_pct is not None and risk_budget_cap_pct < market_regime_cap_pct:
            max_position_pct = round(risk_budget_cap_pct, 1)
            binding_constraint = "risk_budget"
        else:
            max_position_pct = round(market_regime_cap_pct, 1)
            binding_constraint = "market_regime"
        sizing_reasons = [
            f"大盘环境（{market_weather.regime_label}）对应上限 {market_regime_cap_pct:.0f}%",
            f"有效止损风险距离 {effective_risk_dist_pct:.2f}%（止损/ATR14 {base_risk_dist_pct:.2f}% + {slip_label}），按单笔亏损 ≤1% 对应仓位 {risk_budget_cap_pct:.1f}%",
            f"取较小值 -> 单票仓位上限 {max_position_pct:.1f}%",
        ]

    stress_loss_at_cap_pct = (
        round(max_position_pct * ((downside_pct or 0.0) + emp_worst_slip) / 100.0, 2)
        if max_position_pct > 0
        else 0.0
    )
    if is_etf:
        board_warning = (
            f"ETF 滑点按自身历史估算（隔夜低开P95 {emp_p95_slip:.2f}%，历史单日最大跌幅 {emp_worst_slip:.2f}%，非个股跌停统计）"
            if b_limit >= 20
            else None
        )
    else:
        board_warning = (
            f"{b_name} ±{b_limit}% 涨跌幅，隔夜跳空可能直接穿越止损位"
            f"（沪深300后复权回测该板块止损滑点P95 {emp_p95_slip:.2f}%，历史最差 {emp_worst_slip:.1f}%）"
            if b_limit >= 20
            else None
        )

    min_lot_shares, lot_step_shares = _lot_rules(code)
    position_sizing = PositionSizingPlan(
        max_position_pct=max_position_pct,
        market_regime_cap_pct=market_regime_cap_pct,
        risk_budget_cap_pct=risk_budget_cap_pct,
        risk_per_trade_pct=risk_per_trade_pct,
        effective_risk_dist_pct=effective_risk_dist_pct,
        board_name=b_name,
        board_group=b_group,
        board_limit_pct=b_limit,
        min_lot_shares=min_lot_shares,
        lot_step_shares=lot_step_shares,
        empirical_p95_slippage_pct=emp_p95_slip,
        empirical_avg_slippage_pct=emp_avg_slip,
        empirical_worst_slippage_pct=emp_worst_slip,
        slippage_basis=slippage_basis,
        stress_loss_at_cap_pct=stress_loss_at_cap_pct,
        is_acute_crash_day=market_weather.is_acute_crash_day,
        binding_constraint=binding_constraint,
        board_warning=board_warning,
        reasons=sizing_reasons,
    )

    # Historical pattern stats: run on back-adjusted `pattern_df` (hfq) when provided so live
    # signal detection matches the hfq backtest exactly; NEVER silently fall back to qfq when
    # caller explicitly signals `pattern_df_unavailable_reason`; never emits "机会" labels.
    if pattern_df_unavailable_reason:
        historical_patterns = []
        historical_patterns_summary = pattern_df_unavailable_reason
    else:
        pat_src = pattern_df if (pattern_df is not None and not pattern_df.empty) else df
        historical_patterns, historical_patterns_summary = _evaluate_historical_patterns(pat_src, report)

    # Overall status light (v0.2口径: weak market lowers cap to 10%, ONLY acute crash locks cap to 0%)
    stock_red_count = sum(
        1 for w in hard_warnings if w.severity == "red" and w.code != "MARKET_BEAR_VETO"
    )

    if market_weather.is_acute_crash_day:
        overall_light: Literal["red", "yellow", "green"] = "red"
        overall_label = "急跌日风控 · 仓位上限 0%"
        overall_headline = (
            f"触发急跌日风控（{'，'.join(market_weather.acute_crash_reasons) or '多指数急跌'}）："
            "当日仓位上限锁定 0%，等待波动回落后再评估，严禁左侧抄底与补仓。"
        )
    elif pullback.risk_level == "red" or stock_red_count >= 2:
        overall_light = "red"
        overall_label = "个股高危破位 · 严守止损"
        overall_headline = "个股触发破位或多重硬风控警报：当前严禁追高、严禁左侧接飞刀、严禁亏损补仓。"
    elif market_weather.veto_active:
        overall_light = "yellow"
        overall_label = f"大盘弱势 · 仓位上限 {max_position_pct:.0f}%"
        overall_headline = (
            f"大盘处于弱势破位区，单票仓位上限已压低至 {max_position_pct:.1f}%（仅急跌日锁至 0%）；"
            f"如按盈亏比试错，进场前须写死跌破 {invalidation_price:.2f} 元止损。"
        )
    elif left_side_blocked or stock_red_count == 1 or pullback.risk_level == "yellow":
        overall_light = "yellow"
        overall_label = f"谨慎观察 · 仓位上限 {max_position_pct:.0f}%"
        overall_headline = (
            f"右侧条件尚未全部满足或存在局部筹码隐患，单票仓位上限 {max_position_pct:.1f}%，切勿冲动重仓。"
        )
    else:
        overall_light = "green"
        overall_label = f"结构可控 · 仓位上限 {max_position_pct:.0f}%"
        overall_headline = (
            f"大盘与筹码结构相对健康，单票仓位上限 {max_position_pct:.1f}%；"
            f"有效跌破 {invalidation_price:.2f} 元无条件认错离场。"
        )

    # Position assessment (watching vs holding)
    position = _build_position_assessment(
        holding_status=holding_status,
        user_cost=user_cost,
        position_pct=position_pct,
        latest_close=latest_close,
        avg_cost=cyq_mid.latest.avg_cost,
        overall_light=overall_light,
        invalidation_price=invalidation_price,
        resistance_zone=resistance_zone,
        max_position_pct=max_position_pct,
        is_acute_crash_day=market_weather.is_acute_crash_day,
    )

    return RiskDashboard(
        overall_light=overall_light,
        overall_label=overall_label,
        overall_headline=overall_headline,
        left_side_blocked=left_side_blocked,
        right_side_conditions=right_side_conditions,
        pullback_vs_breakdown=pullback,
        hard_warnings=hard_warnings,
        invalidation_price=invalidation_price,
        support_zone=support_zone,
        resistance_zone=resistance_zone,
        position_assessment=position,
        risk_reward=risk_reward,
        position_sizing=position_sizing,
        historical_patterns=historical_patterns,
        historical_patterns_summary=historical_patterns_summary,
    )


def _build_position_assessment(
    holding_status: Literal["watching", "holding"],
    user_cost: float | None,
    position_pct: float | None,
    latest_close: float,
    avg_cost: float,
    overall_light: Literal["red", "yellow", "green"],
    invalidation_price: float,
    resistance_zone: tuple[float, float] | None,
    max_position_pct: float = 20.0,
    is_acute_crash_day: bool = False,
) -> PositionAssessment:
    if holding_status == "watching" or user_cost is None or user_cost <= 0:
        if is_acute_crash_day or max_position_pct <= 0:
            rule = "当日触发急跌日风控（仓位上限 0%）：严禁动用真钱抄底，可先通过模拟本记录跟踪。"
        elif overall_light == "red":
            rule = "个股触发破位高危警报：暂不入场，等待结构修复后再重新核算盈亏比与止损位。"
        elif overall_light == "yellow":
            rule = (
                f"当前单票仓位上限 {max_position_pct:.1f}%：右侧条件尚未完全共振或大盘偏弱，"
                f"若小仓试错须前置跌破 {invalidation_price:.2f} 元硬止损。"
            )
        else:
            rule = (
                f"满足右侧基础条件：单票仓位上限 {max_position_pct:.1f}%，"
                f"进场前先写死跌破 {invalidation_price:.2f} 元止损。"
            )
        return PositionAssessment(
            holding_status="watching",
            zone_description=f"当前空仓观察中。市场中期平均成本 {avg_cost:.2f} 元，现价 {latest_close:.2f} 元。",
            action_rule=rule,
        )

    pnl_pct = round((latest_close / user_cost - 1.0) * 100.0, 2)
    vs_avg_pct = round((user_cost / max(avg_cost, 1e-6) - 1.0) * 100.0, 2)
    recovery_needed = round((user_cost / max(latest_close, 1e-6) - 1.0) * 100.0, 2) if latest_close < user_cost else 0.0

    averaging_warn = None
    if pnl_pct <= -5.0:
        averaging_warn = (
            f"严禁亏损补仓：当前浮亏 {abs(pnl_pct):.1f}%（需上涨 +{recovery_needed:.1f}% 才能回本）。"
            "在未重新站稳右侧趋势前，补仓摊低成本只会成倍放大真实亏损金额。"
        )

    if user_cost > avg_cost * 1.08:
        zone_desc = f"你的成本 {user_cost:.2f} 元高出市场中期平均成本({avg_cost:.2f} 元) +{vs_avg_pct:.1f}%，处于高位套牢区。"
    elif user_cost < avg_cost * 0.95:
        zone_desc = f"你的成本 {user_cost:.2f} 元低于市场中期平均成本({avg_cost:.2f} 元) {vs_avg_pct:.1f}%，拥有一定安全垫。"
    else:
        zone_desc = f"你的成本 {user_cost:.2f} 元与市场中期平均成本({avg_cost:.2f} 元)接近，处于核心博弈区。"

    if pnl_pct <= -8.0:
        res_txt = f"（上方阻力区 {resistance_zone[0]:.2f}–{resistance_zone[1]:.2f}）" if resistance_zone else ""
        action_rule = (
            f"已深度浮亏 {pnl_pct:.1f}%：切忌赌徒心理盲目补仓；若结构继续走弱，利用反抽至压力区{res_txt}分批降仓，保留本金。"
        )
    elif is_acute_crash_day or overall_light == "red":
        action_rule = f"触发高危/急跌风控：若有盈利或小亏优先控仓防深套，有效跌破 {invalidation_price:.2f} 元坚决执行止损纪律。"
    else:
        action_rule = f"当前浮盈/盈亏 {pnl_pct:+.1f}%：守住止损/止盈底线 {invalidation_price:.2f} 元，不破位可按计划持有，忌频繁情绪化倒腾。"

    return PositionAssessment(
        holding_status="holding",
        user_cost=round(user_cost, 2),
        position_pct=position_pct,
        pnl_pct=pnl_pct,
        recovery_gain_needed_pct=recovery_needed,
        vs_avg_cost_pct=vs_avg_pct,
        zone_description=zone_desc,
        action_rule=action_rule,
        averaging_down_warning=averaging_warn,
    )
