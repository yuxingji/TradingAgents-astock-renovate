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
    min_lot_shares: int = 100
    lot_step_shares: int = 100
    empirical_p95_slippage_pct: float = 0.0
    empirical_avg_slippage_pct: float = 0.0
    empirical_worst_slippage_pct: float = 0.0
    slippage_basis: str = "个股回测板块止损滑点P95"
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
    include_valuation: bool = True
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
    valuation_interpretation: str = ""
    invalidation_rule: str
    action_plan: str
    unverified_numbers: list[str] = Field(default_factory=list)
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
    # Batch 8: Optional entry-plan snapshot (server never stores total account capital)
    stop_price: float | None = None
    stop_dist_pct: float | None = None
    target_1: float | None = None
    risk_reward_ratio: float | None = None
    cap_pct: float | None = None
    weight_pct: float | None = None
    acute_crash_day: bool | None = None
    structure_label: str | None = None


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
    # Entry-plan snapshot fields (null for legacy trades)
    stop_price: float | None = None
    stop_dist_pct: float | None = None
    target_1: float | None = None
    risk_reward_ratio: float | None = None
    cap_pct: float | None = None
    weight_pct: float | None = None
    acute_crash_day: bool | None = None
    structure_label: str | None = None
    # Realized settlement fields
    latest_price: float | None = None
    latest_date: str | None = None
    return_pct: float | None = None
    pnl_yuan: float | None = None
    return_5d_pct: float | None = None
    return_15d_pct: float | None = None
    # Batch 8: Path-dependent risk & stop-execution settlement
    min_low_since_entry: float | None = None
    max_high_since_entry: float | None = None
    mae_pct: float | None = None
    mfe_pct: float | None = None
    stop_hit_date: str | None = None
    exit_if_stopped_pct: float | None = None


# ---------------------------------------------------------------------------
# Batch 3: Capital Flow Radar (Broad ETF Shares, CSI300/SSE50, Speculative)
# ---------------------------------------------------------------------------


class EtfShareHistoryPoint(BaseModel):
    date: str
    shares_yi: float


class BroadEtfFlowItem(BaseModel):
    code: str
    name: str
    exchange: Literal["SH", "SZ"]
    index_tracked: str
    stat_date: str | None = None
    price: float | None = None
    change_pct: float | None = None
    amount_yi: float | None = None
    shares_yi: float | None = None
    aum_yi: float | None = None
    share_change_1d_yi: float | None = None
    share_change_5d_yi: float | None = None
    est_net_flow_1d_yi: float | None = None
    est_net_flow_5d_yi: float | None = None
    main_net_inflow_1d_yi: float | None = None
    history: list[EtfShareHistoryPoint] = Field(default_factory=list)
    data_source: str = ""
    data_note: str | None = None


class EtfFlowSummary(BaseModel):
    as_of_date: str | None = None
    etfs: list[BroadEtfFlowItem] = Field(default_factory=list)
    total_share_change_1d_yi: float | None = None
    total_share_change_5d_yi: float | None = None
    total_est_net_flow_1d_yi: float | None = None
    total_est_net_flow_5d_yi: float | None = None
    covered_1d_count: int = 0
    covered_5d_count: int = 0
    proxy_note: str = (
        "宽基 ETF 份额净申购是机构/托底资金的直接代理指标（上交所官方日度份额 + 深交所最新份额）。"
        "份额显著扩张反映一级市场净申购，但不保证指数立即反转。"
    )


class LateSessionVolumeSignal(BaseModel):
    trade_date: str | None = None
    late_30m_vol_share_pct: float | None = None
    late_30m_vol_ratio: float | None = None
    late_30m_price_change_pct: float | None = None
    lookback_days: int = 0
    is_mild_expansion: bool = False
    validated: bool = False
    validation_label: str = "未经历史验证"
    validation_note: str = (
        "未经历史验证：腾讯5分钟K线仅保留近数周数据，无法在5年回测引擎中检验统计有效性，仅作盘面观察参考。"
    )


class HeavyweightFlowItem(BaseModel):
    code: str
    name: str
    board_name: str
    board_limit_pct: int
    universes: list[str] = Field(default_factory=list)
    price: float
    change_pct: float
    amount_yi: float
    turnover_pct: float
    volume_ratio: float | None = None
    float_mcap_yi: float
    main_net_inflow_1d_yi: float | None = None
    main_inflow_ratio_1d_pct: float | None = None
    main_net_inflow_5d_yi: float | None = None
    main_inflow_ratio_5d_pct: float | None = None
    is_quiet_consolidation: bool = False
    late_session: LateSessionVolumeSignal | None = None


class FundFlowRadarResponse(BaseModel):
    generated_at: str
    universe: Literal["csi300", "sse50", "all"]
    sort_by: Literal["net_inflow_5d", "net_inflow_1d", "inflow_ratio_5d", "quiet_accumulation"]
    etf_summary: EtfFlowSummary
    heavyweight_total_scanned: int = 0
    heavyweight_flows: list[HeavyweightFlowItem] = Field(default_factory=list)
    late_volume_validated: bool = False
    late_volume_disclaimer: str = (
        "尾盘温和放量指标未经历史验证（短周期分钟数据无法做5年样本外回测），请勿将其视为统计证实的买入信号。"
    )
    upstream_failed: bool = False
    upstream_error: str | None = None
    data_warnings: list[str] = Field(default_factory=list)


class SpeculativeStockItem(BaseModel):
    code: str
    name: str
    board_name: str
    board_limit_pct: int
    price: float
    change_pct: float
    amount_yi: float
    turnover_pct: float
    volume_ratio: float | None = None
    float_mcap_yi: float | None = None
    main_net_inflow_1d_yi: float | None = None
    main_net_inflow_5d_yi: float | None = None
    on_dragon_tiger: bool = False
    lhb_trade_date: str | None = None
    lhb_net_buy_yi: float | None = None
    lhb_reason: str | None = None
    late_session: LateSessionVolumeSignal | None = None
    risk_tags: list[str] = Field(default_factory=list)


class SpeculativeRadarResponse(BaseModel):
    generated_at: str
    source_note: str = (
        "独立活跃异动/高波动标的池（基于最新龙虎榜与高换手强波动筛选），与沪深300/上证50权重池严格隔离。"
    )
    risk_warning: str = (
        "高波动/游资博弈标的换手剧烈且跳空风险极高，本列表仅客观呈现资金异动事实，不构成买入推荐，严禁无止损追高。"
    )
    lhb_latest_date: str | None = None
    items: list[SpeculativeStockItem] = Field(default_factory=list)
    upstream_failed: bool = False
    upstream_error: str | None = None
    data_warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Batch 5: Correlated Lower-Cost Substitutes (Industry + Concept + Sector ETF)
# ---------------------------------------------------------------------------


class SubstituteCandidate(BaseModel):
    code: str
    name: str
    asset_type: Literal["stock", "etf"]
    board_name: str
    board_limit_pct: int
    sources: list[str] = Field(default_factory=list)
    price: float
    change_pct: float
    avg_amount_20d_yi: float
    min_lot_shares: int
    lot_step_shares: int
    min_lot_cost_yuan: float
    overlap_days: int
    corr60: float
    corr120: float
    up_beta: float | None = None
    down_beta: float | None = None
    beta_flag: Literal["跌多涨少", "弹性均衡", "涨多跌少"] = "弹性均衡"
    stop_price: float | None = None
    target_1: float | None = None
    upside_pct: float | None = None
    downside_pct: float | None = None
    risk_reward_ratio: float | None = None
    max_position_pct: float | None = None
    structure_verdict: str = ""
    structure_label: str = ""
    overall_light: Literal["red", "yellow", "green"] = "yellow"


class SubstitutesResponse(BaseModel):
    code: str
    name: str
    as_of_date: str
    target_price: float
    target_min_lot_shares: int
    target_lot_step_shares: int
    target_min_lot_cost_yuan: float
    industry_boards: list[str] = Field(default_factory=list)
    concept_boards: list[str] = Field(default_factory=list)
    candidates_scanned: int = 0
    candidates_passed: int = 0
    candidates_failed: int = 0
    min_corr_threshold: float = 0.65
    min_avg_amount_20d_yi: float = 1.0
    items: list[SubstituteCandidate] = Field(default_factory=list)
    upstream_failed: bool = False
    upstream_error: str | None = None
    disclaimer: str = (
        "仅基于近60日与120日后复权收益率相关系数(均≥0.65)及流动性(20日日均成交≥1亿)筛选同行业/概念/ETF标的；"
        "历史走势相关不代表未来同步，跟风标的可能弱于龙头或正顶在阻力位下方，不构成投资建议。"
    )
    data_warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Batch 6: PIT Financial Fundamentals, Historical PE/PB Anchors & Consensus EPS
# ---------------------------------------------------------------------------


class FinancialPeriodItem(BaseModel):
    report_date: str
    notice_date: str
    report_name: str
    revenue_yi: float | None = None
    revenue_yoy_pct: float | None = None
    net_profit_yi: float | None = None
    net_profit_yoy_pct: float | None = None
    deduct_profit_yi: float | None = None
    deduct_profit_yoy_pct: float | None = None
    gross_margin_pct: float | None = None
    net_margin_pct: float | None = None
    roe_pct: float | None = None
    roe_ttm_pct: float | None = None
    roe_single_q_pct: float | None = None
    ocf_yi: float | None = None
    ocf_to_net_profit: float | None = None
    debt_ratio_pct: float | None = None
    current_ratio: float | None = None
    eps: float | None = None
    bps: float | None = None


class FinancialRedFlag(BaseModel):
    code: str
    severity: Literal["red", "yellow"]
    title: str
    detail: str
    metric_value: str | None = None


class ValuationAnchorBand(BaseModel):
    metric: Literal["PE_TTM", "PB_MRQ"]
    current_multiple: float | None = None
    current_percentile_pct: float | None = None
    p25_multiple: float | None = None
    p50_multiple: float | None = None
    p75_multiple: float | None = None
    implied_price_p25: float | None = None
    implied_price_p50: float | None = None
    implied_price_p75: float | None = None
    sample_days: int = 0
    positive_days: int = 0
    date_range: str = ""
    applicability: Literal[
        "normal",
        "distorted_high_growth",
        "distorted_cyclical",
        "distorted_equity_change",
        "not_applicable_loss",
        "insufficient_history",
    ] = "normal"
    applicability_label: str = "常规适用"
    applicability_note: str = ""


class ConsensusForecastItem(BaseModel):
    year: int
    year_mark: Literal["A", "E"]
    eps: float
    implied_pe: float | None = None


class ConsensusForecastSummary(BaseModel):
    available: bool = False
    org_count: int = 0
    buy_count: int = 0
    add_count: int = 0
    neutral_count: int = 0
    items: list[ConsensusForecastItem] = Field(default_factory=list)
    note: str = (
        "机构一致预期 EPS 独立展示，不参与历史估值锚计算；卖方盈利预测普遍存在滞后与乐观偏差，仅供参考。"
    )


class ValuationAnalysisResponse(BaseModel):
    code: str
    name: str
    as_of_date: str
    is_historical: bool = False
    current_price: float
    total_market_cap_yi: float | None = None
    float_market_cap_a_yi: float | None = None
    market_cap_scope: str = (
        "total_market_cap_yi 为全股本总市值（含限售股与港股），float_market_cap_a_yi 为 A 股流通市值（与行情快照口径一致）。"
    )
    industry_name: str = ""
    is_cyclical_industry: bool = False
    latest_report_name: str | None = None
    latest_notice_date: str | None = None
    pit_alignment_note: str = (
        "所有财报数据严格按公告披露日(NOTICE_DATE)截至分析日过滤，避免按报告期提前泄漏未来财报。"
    )
    primary_anchor_metric: Literal["PE_TTM", "PB_MRQ"] = "PE_TTM"
    anchor_applicability_summary: str = ""
    pe_anchor: ValuationAnchorBand
    pb_anchor: ValuationAnchorBand
    ps_ttm: float | None = None
    pcf_ocf_ttm: float | None = None
    financial_periods: list[FinancialPeriodItem] = Field(default_factory=list)
    financial_red_flags: list[FinancialRedFlag] = Field(default_factory=list)
    consensus: ConsensusForecastSummary = Field(default_factory=ConsensusForecastSummary)
    disclaimer: str = (
        "历史估值分位与隐含价格区间仅是基于过去3-5年市场定价的参考锚点，未经统计回测证实具有择时或预测收益能力，"
        "不构成目标价承诺或投资建议。"
    )
    data_warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Batch 7: Portfolio Risk Check (Codes-Only, Zero Holdings/Capital on Server)
# ---------------------------------------------------------------------------


class PortfolioRiskItem(BaseModel):
    code: str
    name: str
    asset_type: Literal["stock", "etf"] = "stock"
    board_name: str = ""
    board_limit_pct: int = 10
    min_lot_shares: int = 100
    lot_step_shares: int = 100
    price: float | None = None
    industry_name: str = ""
    stop_price: float | None = None
    downside_pct: float | None = None
    effective_risk_dist_pct: float | None = None
    empirical_worst_slippage_pct: float | None = None
    slippage_basis: str = ""
    gap_limit_down_loss_pct: float | None = None
    overall_light: Literal["red", "yellow", "green"] | None = None
    structure_label: str = ""
    atr14_pct: float | None = None
    data_ok: bool = True
    error_reason: str | None = None


class PortfolioCorrMatrix(BaseModel):
    codes: list[str] = Field(default_factory=list)
    corr120: list[list[float | None]] = Field(default_factory=list)
    corr60: list[list[float | None]] = Field(default_factory=list)
    overlap_days: list[list[int]] = Field(default_factory=list)
    pair_notes: dict[str, str] = Field(default_factory=dict)


class PortfolioCorrCluster(BaseModel):
    members: list[str] = Field(default_factory=list)
    member_names: list[str] = Field(default_factory=list)
    avg_corr: float
    min_corr: float | None = None
    max_corr: float | None = None


class PortfolioRiskResponse(BaseModel):
    as_of_date: str
    is_historical: bool = False
    codes: list[str] = Field(default_factory=list)
    items: list[PortfolioRiskItem] = Field(default_factory=list)
    corr_matrix: PortfolioCorrMatrix = Field(default_factory=PortfolioCorrMatrix)
    clusters: list[PortfolioCorrCluster] = Field(default_factory=list)
    corr_threshold: float = 0.70
    upstream_failed: bool = False
    upstream_error: str | None = None
    warnings: list[str] = Field(default_factory=list)
    disclaimer: str = (
        "仅基于后复权日收益率相关性（默认阈值 0.70）与各标的独立止损距离/板块滑点输出客观数学测算；"
        "服务端不接收、不存储持仓股数、成本或账户资金，历史相关性不代表未来同步，不构成投资建议。"
    )


# ---------------------------------------------------------------------------
# Batch 8 / 8.5: Watchlist Batch Scan (Up to 30 A-share Stocks / ETFs)
# ---------------------------------------------------------------------------


class WatchlistWarningBrief(BaseModel):
    code: str
    severity: Literal["red", "yellow"]
    title: str


class WatchlistScanItem(BaseModel):
    code: str
    name: str
    asset_type: Literal["stock", "etf"] = "stock"
    price: float | None = None
    change_pct: float | None = None
    overall_light: Literal["red", "yellow", "green"] | None = None
    structure_verdict: str = ""
    structure_label: str = ""
    stop_price: float | None = None
    target_1: float | None = None
    dist_to_stop_pct: float | None = None
    dist_to_target_pct: float | None = None
    effective_risk_dist_pct: float | None = None
    risk_reward_ratio: float | None = None
    max_position_pct: float | None = None
    binding_constraint: Literal["acute_crash", "market_regime", "risk_budget"] | None = None
    min_lot_shares: int = 100
    lot_step_shares: int = 100
    hard_warning_codes: list[str] = Field(default_factory=list)
    hard_warnings: list[WatchlistWarningBrief] = Field(default_factory=list)
    historical_pattern_hit: str | None = None
    historical_pattern_label: str | None = None
    historical_pattern_oos_confirmed: bool | None = None
    fin_red_flag_count: int | None = None
    extras_partial: bool = False
    data_ok: bool = True
    error_reason: str | None = None


class WatchlistScanResponse(BaseModel):
    as_of_date: str
    is_historical: bool = False
    codes: list[str] = Field(default_factory=list)
    market_weather_regime: str = ""
    market_weather_label: str = ""
    items: list[WatchlistScanItem] = Field(default_factory=list)
    scanned_count: int = 0
    failed_count: int = 0
    upstream_failed: bool = False
    upstream_error: str | None = None
    warnings: list[str] = Field(default_factory=list)
    disclaimer: str = (
        "批量扫描复用单票筹码风控与 PIT 财报红旗引擎，仅客观汇总结构、止损阻力、仓位上限与警报事实，不构成投资建议。"
    )


# ---------------------------------------------------------------------------
# Batch 9: Watchlist Persistence, After-Close Pre-Warm Scheduler & Daily Diff
# ---------------------------------------------------------------------------


class WatchlistConfigUpdate(BaseModel):
    codes: list[str] = Field(default_factory=list)
    schedule_enabled: bool | None = None
    schedule_time: str | None = None


class WatchlistSchedulerStatus(BaseModel):
    enabled: bool = True
    schedule_time: str = "15:20"
    is_running: bool = False
    started_at: str | None = None
    last_run_at: str | None = None
    last_run_as_of_date: str | None = None
    last_run_source: str | None = None
    last_run_status: Literal["idle", "running", "ok", "partial", "failed"] = "idle"
    last_run_duration_sec: float | None = None
    last_run_scanned: int = 0
    last_run_failed: int = 0
    last_error: str | None = None
    next_run_at: str | None = None


class WatchlistConfigResponse(BaseModel):
    codes: list[str] = Field(default_factory=list)
    schedule_enabled: bool = True
    schedule_time: str = "15:20"
    updated_at: str | None = None
    latest_snapshot_date: str | None = None
    scheduler: WatchlistSchedulerStatus = Field(default_factory=WatchlistSchedulerStatus)


class WatchlistSnapshotSummary(BaseModel):
    as_of_date: str
    codes_count: int = 0
    scanned_count: int = 0
    failed_count: int = 0
    market_weather_regime: str = ""
    market_weather_label: str = ""
    source: str = "scheduled"
    created_at: str = ""


class WatchlistDiffItem(BaseModel):
    code: str
    name: str
    asset_type: Literal["stock", "etf"] = "stock"
    prev_light: Literal["red", "yellow", "green"] | None = None
    curr_light: Literal["red", "yellow", "green"] | None = None
    light_change: Literal["worsened", "improved", "unchanged"] = "unchanged"
    new_warnings: list[WatchlistWarningBrief] = Field(default_factory=list)
    cleared_warnings: list[WatchlistWarningBrief] = Field(default_factory=list)
    prev_price: float | None = None
    curr_price: float | None = None
    prev_stop_price: float | None = None
    breached_prev_stop: bool = False
    prev_fin_red_flag_count: int | None = None
    curr_fin_red_flag_count: int | None = None
    fin_red_flag_increased: bool = False


class WatchlistDailyDiff(BaseModel):
    has_previous: bool = False
    curr_as_of_date: str
    prev_as_of_date: str | None = None
    compared_count: int = 0
    market_regime_changed: bool = False
    prev_market_regime_label: str = ""
    curr_market_regime_label: str = ""
    worsened_count: int = 0
    improved_count: int = 0
    new_red_warning_count: int = 0
    new_yellow_warning_count: int = 0
    breached_prev_stop_count: int = 0
    changes: list[WatchlistDiffItem] = Field(default_factory=list)
    summary_lines: list[str] = Field(default_factory=list)


class WatchlistLatestSnapshotResponse(BaseModel):
    has_snapshot: bool = False
    snapshot: WatchlistScanResponse | None = None
    snapshot_source: str | None = None
    snapshot_created_at: str | None = None
    previous_as_of_date: str | None = None
    diff: WatchlistDailyDiff | None = None
    scheduler: WatchlistSchedulerStatus = Field(default_factory=WatchlistSchedulerStatus)


class WatchlistRunTriggerResponse(BaseModel):
    triggered: bool
    message: str
    scheduler: WatchlistSchedulerStatus
