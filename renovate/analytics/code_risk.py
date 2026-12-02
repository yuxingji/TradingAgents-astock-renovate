"""Single-source-of-truth per-code CYQ + risk evaluation engine (v0.3 Batch 8.5).

Ensures `/api/analyze`, `/api/watchlist-scan`, and `/api/portfolio-risk` always run on
identical inputs:
- 6-year `qfq` K-line for CYQ, structure, stops, targets, and ETF own-history slippage
- 6-year `hfq` K-line strictly date-aligned with `qfq` for live historical pattern matching
- Daily-cached `StockExtras` (holders, lockups, fund flow; dragon-tiger optional for scan/portfolio)
- Explicit `extras_partial` flag whenever any extras sub-source (e.g. `push2his` fund flow) is unavailable
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Literal

import pandas as pd

from renovate.analytics.cyq import compute_multi_timeframe_cyq
from renovate.analytics.warning_engine import evaluate_risk_dashboard
from renovate.data.client import AShareDataClient
from renovate.data.models import CyqTimeframeResult, MarketWeather, RiskDashboard, StockExtras

logger = logging.getLogger(__name__)


@dataclass
class CodeRiskResult:
    code: str
    as_of_date: str
    df_qfq: pd.DataFrame
    df_hfq: pd.DataFrame | None
    turnover_estimated: bool
    extras: StockExtras
    extras_partial: bool
    cyq_map: dict[str, CyqTimeframeResult]
    risk: RiskDashboard


def _fetch_extras_safe(
    client: AShareDataClient,
    code: str,
    cutoff: str,
    include_dragon_tiger: bool,
) -> StockExtras:
    fetch_fn = getattr(client, "fetch_stock_extras", None)
    if not callable(fetch_fn):
        return StockExtras()
    try:
        try:
            return fetch_fn(code, as_of_date=cutoff, include_dragon_tiger=include_dragon_tiger)
        except TypeError:
            return fetch_fn(code, as_of_date=cutoff)
    except Exception as exc:
        logger.warning("Failed to fetch stock extras for %s: %s", code, exc)
        return StockExtras(data_warnings=["附加风控数据暂时不可用"])


def compute_code_risk(
    client: AShareDataClient,
    code: str,
    cutoff: str,
    weather: MarketWeather,
    *,
    holding_status: Literal["watching", "holding"] = "watching",
    user_cost: float | None = None,
    position_pct: float | None = None,
    include_dragon_tiger: bool = True,
    min_bars: int = 10,
) -> CodeRiskResult:
    """Compute CYQ + deterministic risk dashboard for one A-share stock or ETF.

    Used identically by `/api/analyze`, `/api/watchlist-scan`, and `/api/portfolio-risk`
    so signal light, hard warnings, stop, target_1, R:R, and position cap never diverge.
    """
    df_qfq, turnover_estimated = client.fetch_daily_kline(code=code, as_of_date=cutoff, years=6)
    if df_qfq is None or df_qfq.empty or len(df_qfq) < min_bars:
        raise ValueError(f"截至 {cutoff} 前复权历史 K 线不足（需至少 {min_bars} 个交易日）")

    actual_date = str(df_qfq.iloc[-1]["date"])[:10]
    extras = _fetch_extras_safe(client, code, cutoff, include_dragon_tiger=include_dragon_tiger)
    extras_partial = bool(extras.data_warnings)
    cyq_map = compute_multi_timeframe_cyq(df_qfq, turnover_estimated=turnover_estimated)

    # Fetch 6-year back-adjusted (hfq) K-line for live pattern detection so it matches
    # the hfq backtest price basis. NEVER fall back to qfq on mismatch or failure.
    df_hfq: pd.DataFrame | None = None
    pattern_df: pd.DataFrame | None = None
    pattern_unavailable_reason: str | None = None
    try:
        hfq_df, _ = client.fetch_daily_kline(code=code, as_of_date=cutoff, years=6, adjust="hfq")
        if hfq_df is None or len(hfq_df) < min_bars:
            pattern_unavailable_reason = "后复权数据不可用，本次不做形态判定"
        else:
            df_hfq = hfq_df
            hfq_last_date = str(hfq_df.iloc[-1]["date"])[:10]
            if hfq_last_date != actual_date:
                logger.warning(
                    "hfq last date (%s) mismatches qfq last date (%s) for %s; skipping pattern detection",
                    hfq_last_date,
                    actual_date,
                    code,
                )
                pattern_unavailable_reason = "后复权数据不可用，本次不做形态判定"
            else:
                pattern_df = hfq_df
    except Exception as exc:
        logger.warning("Failed to fetch hfq kline for %s pattern check; skipping pattern detection: %s", code, exc)
        pattern_unavailable_reason = "后复权数据不可用，本次不做形态判定"

    risk = evaluate_risk_dashboard(
        df=df_qfq,
        market_weather=weather,
        cyq_map=cyq_map,
        extras=extras,
        holding_status=holding_status,
        user_cost=user_cost,
        position_pct=position_pct,
        code=code,
        pattern_df=pattern_df,
        pattern_df_unavailable_reason=pattern_unavailable_reason,
    )

    return CodeRiskResult(
        code=code,
        as_of_date=actual_date,
        df_qfq=df_qfq,
        df_hfq=df_hfq,
        turnover_estimated=turnover_estimated,
        extras=extras,
        extras_partial=extras_partial,
        cyq_map=cyq_map,
        risk=risk,
    )
