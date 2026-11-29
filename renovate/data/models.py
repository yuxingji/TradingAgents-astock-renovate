"""Typed domain models for A-share data, CYQ analytics, warnings, and journal."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class QuoteSnapshot(BaseModel):
    code: str
    name: str
    price: float
    last_close: float = 0.0
    open: float = 0.0
    high: float = 0.0
    low: float = 0.0
    change_pct: float = 0.0
    turnover_pct: float = 0.0
    pe_ttm: float = 0.0
    pb: float = 0.0
    mcap_yi: float = 0.0
    float_mcap_yi: float = 0.0
    is_historical_snapshot: bool = False
    snapshot_warning: str | None = None


class HolderRecord(BaseModel):
    end_date: str
    holder_num: int
    change_pct: float | None = None


class LockupRecord(BaseModel):
    free_date: str
    free_shares_wan: float
    free_ratio_pct: float | None = None
    share_type: str = ""


class DragonTigerRecord(BaseModel):
    trade_date: str
    reason: str
    net_buy_wan: float | None = None
    buy_wan: float | None = None
    sell_wan: float | None = None


class StockExtras(BaseModel):
    holders: list[HolderRecord] = Field(default_factory=list)
    lockups: list[LockupRecord] = Field(default_factory=list)
    dragon_tiger: list[DragonTigerRecord] = Field(default_factory=list)
    fund_flow_5d_net_wan: float | None = None
    fund_flow_today_net_wan: float | None = None
    data_warnings: list[str] = Field(default_factory=list)


class SearchResult(BaseModel):
    code: str
    name: str
    market: str


class IndexHealth(BaseModel):
    code: str
    name: str
    close: float
    change_pct: float
    ma20: float
    ma60: float
    ma120: float
    ma250: float
    above_ma20: bool
    above_ma60: bool
    above_ma120: bool
    ma60_slope_pct: float
    amount_yi: float = 0.0
    amount_ratio_20d: float = 1.0
    status: Literal["bull", "caution", "bear"]


class MarketWeather(BaseModel):
    as_of_date: str
    is_historical: bool = False
    regime: Literal["bull", "caution", "bear_veto"]
    regime_label: str
    veto_active: bool
    veto_banner: str
    is_acute_crash_day: bool = False
    acute_crash_reasons: list[str] = Field(default_factory=list)
    regime_position_cap_pct: float = 15.0
    advancing: int = 0
    declining: int = 0
    flat: int = 0
    advance_ratio_pct: float | None = None
    total_amount_yi: float = 0.0
    indices: list[IndexHealth] = Field(default_factory=list)
    signals: list[str] = Field(default_factory=list)


class PeakZone(BaseModel):
    price: float
    share_pct: float
    kind: Literal["support", "resistance", "current"]


class ChipMigration(BaseModel):
    lookback_days: int
    low_zone_prev_pct: float
    low_zone_curr_pct: float
    low_zone_delta_pct: float
    high_zone_prev_pct: float
    high_zone_curr_pct: float
    high_zone_delta_pct: float
    status: Literal["distributing", "locked", "accumulating", "neutral"]
    summary: str


class CyqSnapshot(BaseModel):
    date: str
    close: float
    profit_ratio: float
    avg_cost: float
    main_peak_price: float
    concentration_90: float
    concentration_70: float
    p5: float
    p15: float
    p50: float
    p85: float
    p95: float
    upper_trap_ratio: float
    lower_support_ratio: float
    bins: list[float]


class CyqTimeframeResult(BaseModel):
    key: Literal["ultra", "long", "mid", "short"]
    label: str
    window_bars: int
    decay_factor: float
    price_grid: list[float]
    latest: CyqSnapshot
    peak_zones: list[PeakZone]
    migration: ChipMigration
    history_snapshots: list[CyqSnapshot]
    turnover_estimated: bool = False


class WarningItem(BaseModel):
    code: str
    severity: Literal["red", "yellow", "green"]
    category: str
    title: str
    detail: str
    metric_value: str


class PullbackVsBreakdown(BaseModel):
    verdict: Literal["healthy_pullback", "top_breakdown", "downtrend_knife", "uptrend_extended", "neutral_consolidation"]
    verdict_label: str
    risk_level: Literal["red", "yellow", "green"]
    summary: str
    checklist: list[WarningItem]


class PositionAssessment(BaseModel):
    holding_status: Literal["watching", "holding"]
    user_cost: float | None = None
    position_pct: float | None = None
    pnl_pct: float | None = None
    recovery_gain_needed_pct: float | None = None
    vs_avg_cost_pct: float | None = None
    zone_description: str
    action_rule: str
    averaging_down_warning: str | None = None


class RiskRewardPlan(BaseModel):
    current_price: float
    stop_price: float
    target_1: float | None = None
    target_2: float | None = None
    support_1: float | None = None
    upside_pct: float | None = None
    downside_pct: float | None = None
    risk_reward_ratio: float | None = None
    atr14_pct: float
    stop_in_atr_multiple: float | None = None
    stop_floor_enforced: bool = False
    target_source: Literal["cyq_cumulative_trap", "cyq_resistance_peak", "resistance_zone", "none"] = "none"


class PositionSizingPlan(BaseModel):
    max_position_pct: float
    market_regime_cap_pct: float
    risk_budget_cap_pct: float | None = None
    risk_per_trade_pct: float = 1.0
    effective_risk_dist_pct: float
    board_name: str
    board_group: Literal["10cm", "20cm", "30cm"]
    board_limit_pct: int
    empirical_p95_slippage_pct: float = 0.0
    empirical_avg_slippage_pct: float = 0.0
    empirical_worst_slippage_pct: float = 0.0
    stress_loss_at_cap_pct: float | None = None
    is_acute_crash_day: bool = False
    binding_constraint: Literal["acute_crash", "market_regime", "risk_budget"]
    board_warning: str | None = None
    reasons: list[str] = Field(default_factory=list)


class HistoricalPatternStat(BaseModel):
    pattern_key: str
    pattern_label: str
    universe_label: str
    horizon_days: int = 15
    oos_n: int = 0
    oos_distinct_signal_dates: int = 0
    oos_top3_months_share_pct: float = 0.0
    oos_win_rate_pct: float | None = None
    oos_win_rate_ci95_range: tuple[float, float] | None = None
    oos_baseline_win_rate_pct: float | None = None
    oos_mean_diff_pp: float | None = None
    oos_median_diff_pp: float | None = None
    oos_date_equal_mean_pct: float | None = None
    oos_date_range: tuple[str, str] | None = None
    is_n: int = 0
    is_win_rate_pct: float | None = None
    is_win_rate_ci95_range: tuple[float, float] | None = None
    is_mean_diff_pp: float | None = None
    is_median_diff_pp: float | None = None
    oos_confirmed: bool = False
    status_label: str = "样本外未证实"
    note: str = ""


class RiskDashboard(BaseModel):
    overall_light: Literal["red", "yellow", "green"]
    overall_label: str
    overall_headline: str
    left_side_blocked: bool
    right_side_conditions: list[dict]
    pullback_vs_breakdown: PullbackVsBreakdown
    hard_warnings: list[WarningItem]
    invalidation_price: float | None = None
    support_zone: tuple[float, float] | None = None
    resistance_zone: tuple[float, float] | None = None
    position_assessment: PositionAssessment
    risk_reward: RiskRewardPlan | None = None
    position_sizing: PositionSizingPlan | None = None
    historical_patterns: list[HistoricalPatternStat] = Field(default_factory=list)
    historical_patterns_summary: str = "无可比历史形态（当前未命中已回测历史形态）"


class AnalysisResponse(BaseModel):
    code: str
    name: str
    as_of_date: str
    is_historical: bool
    quote: QuoteSnapshot
    market_weather: MarketWeather
    extras: StockExtras
    kline: list[dict]
    kline_weekly: list[dict] = Field(default_factory=list)
    cyq: dict[str, CyqTimeframeResult]
    risk: RiskDashboard
    llm_configured: bool


class DiagnoseRequest(BaseModel):
    ticker: str
    as_of_date: str | None = None
    holding_status: Literal["watching", "holding"] = "watching"
    user_cost: float | None = None
    position_pct: float | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_api_key: str | None = None


class DiagnoseResponse(BaseModel):
    code: str
    name: str
    as_of_date: str
    model: str
    red_team_risks: list[str]
    chip_interpretation: str
    invalidation_rule: str
    action_plan: str
    raw_markdown: str
    disclaimer: str


class PaperTradeCreate(BaseModel):
    code: str
    name: str
    entry_date: str
    entry_price: float
    amount_yuan: float = 100000.0
    market_regime: str = ""
    overall_light: str = "red"
    note: str = "手痒模拟抄底"


class PaperTradeEntry(BaseModel):
    id: int
    code: str
    name: str
    entry_date: str
    entry_price: float
    amount_yuan: float
    market_regime: str
    overall_light: str
    note: str
    created_at: str
    latest_price: float | None = None
    latest_date: str | None = None
    return_pct: float | None = None
    pnl_yuan: float | None = None
    return_5d_pct: float | None = None
    return_15d_pct: float | None = None
