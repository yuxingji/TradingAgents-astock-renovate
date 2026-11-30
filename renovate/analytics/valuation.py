"""PIT-safe financial fundamentals, historical PE/PB valuation anchors & consensus EPS (v0.3 Batch 6).

Strict design invariants:
1. Point-in-time (PIT) alignment: financial statements are filtered STRICTLY by
   announcement date (`NOTICE_DATE <= as_of_date`), NEVER by `REPORT_DATE`.
2. Valuation anchors use official daily `PE_TTM` and `PB_MRQ` series (3-5 years) so
   implied prices (`current_price * pXX / current_multiple`) are split-proof.
3. Explicit applicability classification prevents blind historical PE usage on:
   - Loss-making companies (`PE_TTM <= 0` -> `not_applicable_loss`, primary = `PB_MRQ`),
   - Cyclical industries or frequent-loss histories (`distorted_cyclical`, primary = `PB_MRQ`),
   - Explosive-growth companies where historical PE formed on tiny base profits
     (`distorted_high_growth`).
4. Institutional consensus EPS (`RPT_WEB_RESPREDICT`) is kept strictly separate from
   historical valuation anchors and disabled on historical replay dates to prevent
   lookahead leakage.
5. Zero emojis, zero "推荐" wording, zero claims that valuation percentiles predict returns.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from renovate.analytics.radar import is_a_share_stock_code
from renovate.data.client import AShareDataClient, is_historical_date, parse_as_of_date
from renovate.data.models import (
    ConsensusForecastItem,
    ConsensusForecastSummary,
    FinancialPeriodItem,
    FinancialRedFlag,
    ValuationAnalysisResponse,
    ValuationAnchorBand,
)

# Industries where earnings cycle strongly and PE is classically inverted (low PE at cycle peak, high/neg PE at trough)
_CYCLICAL_INDUSTRY_KEYWORDS: tuple[str, ...] = (
    "煤炭",
    "钢铁",
    "有色",
    "稀土",
    "黄金",
    "白银",
    "贵金属",
    "工业金属",
    "能源金属",
    "小金属",
    "铜",
    "铝",
    "锂",
    "钴",
    "镍",
    "锌",
    "铅",
    "锡",
    "钨",
    "钼",
    "养殖",
    "猪",
    "生猪",
    "农林牧渔",
    "畜牧",
    "饲料",
    "航运",
    "港口",
    "化工",
    "基础化工",
    "化学",
    "农化",
    "氯碱",
    "纯碱",
    "塑料",
    "橡胶",
    "石油",
    "石化",
    "油服",
    "水泥",
    "建材",
    "房地产",
    "地产",
    "光伏",
    "硅料",
    "造纸",
    "航空",
    "化纤",
    "玻璃",
    "采掘",
)

# Financial industries where high asset-liability ratio is structurally normal (exempt from debt-ratio red flag)
_FINANCIAL_INDUSTRY_KEYWORDS: tuple[str, ...] = (
    "银行",
    "保险",
    "证券",
    "多元金融",
    "信托",
    "租赁",
)


def is_cyclical_industry(industry_name: str) -> bool:
    name = str(industry_name or "").strip()
    return any(kw in name for kw in _CYCLICAL_INDUSTRY_KEYWORDS)


def _is_financial_industry(industry_name: str) -> bool:
    name = str(industry_name or "").strip()
    return any(kw in name for kw in _FINANCIAL_INDUSTRY_KEYWORDS)


def evaluate_financial_red_flags(
    periods: list[FinancialPeriodItem],
    industry_name: str = "",
) -> list[FinancialRedFlag]:
    """Run deterministic fundamental risk checks on PIT-filtered financial periods."""
    flags: list[FinancialRedFlag] = []
    if not periods:
        return flags

    latest = periods[0]
    p_name = latest.report_name

    # 1. Loss-making check
    if (latest.net_profit_yi is not None and latest.net_profit_yi < 0) or (
        latest.deduct_profit_yi is not None and latest.deduct_profit_yi < 0
    ):
        np_txt = f"{latest.net_profit_yi:.2f}亿" if latest.net_profit_yi is not None else "未知"
        ded_txt = f"{latest.deduct_profit_yi:.2f}亿" if latest.deduct_profit_yi is not None else "未知"
        flags.append(
            FinancialRedFlag(
                code="FIN_LOSS_MAKING",
                severity="red",
                title="最新财报处于亏损或扣非亏损状态",
                detail=(
                    f"{p_name}（公告日 {latest.notice_date}）归母净利润 {np_txt}、扣非净利润 {ded_txt}，"
                    "市盈率估值失效，基本面尚未证明持续盈利能力。"
                ),
                metric_value=f"归母 {np_txt} / 扣非 {ded_txt}",
            )
        )
    # 2. Deduct profit vs headline net profit divergence (non-recurring earnings reliance)
    elif (
        latest.net_profit_yi is not None
        and latest.net_profit_yi > 0
        and latest.deduct_profit_yi is not None
        and latest.deduct_profit_yi / latest.net_profit_yi < 0.70
    ):
        ratio_pct = round(latest.deduct_profit_yi / latest.net_profit_yi * 100.0, 1)
        flags.append(
            FinancialRedFlag(
                code="FIN_NON_RECURRING_PROFIT",
                severity="yellow",
                title="扣非净利润显著低于归母净利润",
                detail=(
                    f"{p_name} 扣非净利仅占归母净利的 {ratio_pct:.1f}%（{latest.deduct_profit_yi:.2f}亿 vs "
                    f"{latest.net_profit_yi:.2f}亿），主业盈利质量弱于表观利润，含较高非经常性损益。"
                ),
                metric_value=f"扣非占比 {ratio_pct:.1f}%",
            )
        )

    # 3. Revenue / profit sharp YoY decline
    if latest.net_profit_yoy_pct is not None and latest.net_profit_yoy_pct <= -30.0:
        flags.append(
            FinancialRedFlag(
                code="FIN_PROFIT_DROP_SHARP",
                severity="red",
                title="归母净利润同比大幅下滑",
                detail=(
                    f"{p_name} 归母净利润同比 {latest.net_profit_yoy_pct:+.2f}%，"
                    "业绩处于显著下行通道，历史静态估值存在“估值陷阱”风险。"
                ),
                metric_value=f"净利同比 {latest.net_profit_yoy_pct:+.2f}%",
            )
        )
    elif latest.net_profit_yoy_pct is not None and latest.net_profit_yoy_pct <= -15.0:
        flags.append(
            FinancialRedFlag(
                code="FIN_PROFIT_DROP_MODERATE",
                severity="yellow",
                title="归母净利润同比承压",
                detail=f"{p_name} 归母净利润同比 {latest.net_profit_yoy_pct:+.2f}%，盈利增速转负。",
                metric_value=f"净利同比 {latest.net_profit_yoy_pct:+.2f}%",
            )
        )

    if latest.revenue_yoy_pct is not None and latest.revenue_yoy_pct <= -20.0:
        flags.append(
            FinancialRedFlag(
                code="FIN_REVENUE_CONTRACTION",
                severity="red",
                title="营业收入同比显著收缩",
                detail=f"{p_name} 营业收入同比 {latest.revenue_yoy_pct:+.2f}%，需求或行业景气明显承压。",
                metric_value=f"营收同比 {latest.revenue_yoy_pct:+.2f}%",
            )
        )

    # 4. Operating cashflow weaker than headline net profit
    if (
        not _is_financial_industry(industry_name)
        and latest.net_profit_yi is not None
        and latest.net_profit_yi > 0
        and latest.ocf_to_net_profit is not None
        and latest.ocf_to_net_profit < 0.50
    ):
        flags.append(
            FinancialRedFlag(
                code="FIN_WEAK_CASHFLOW",
                severity="yellow",
                title="经营现金流明显弱于账面利润",
                detail=(
                    f"{p_name} 经营现金流净额 {latest.ocf_yi:.2f}亿，仅为归母净利润的 "
                    f"{latest.ocf_to_net_profit:.2f} 倍（低于 0.50 倍），需核查应收账款、存货占款或季节性回款节奏。"
                ),
                metric_value=f"现金流/净利 {latest.ocf_to_net_profit:.2f}x",
            )
        )

    # 5. High debt-to-asset ratio (excluding financial institutions)
    if (
        not _is_financial_industry(industry_name)
        and latest.debt_ratio_pct is not None
        and latest.debt_ratio_pct >= 70.0
    ):
        sev: Literal["red", "yellow"] = "red" if latest.debt_ratio_pct >= 80.0 else "yellow"
        flags.append(
            FinancialRedFlag(
                code="FIN_HIGH_DEBT_RATIO",
                severity=sev,
                title="资产负债率偏高",
                detail=(
                    f"{p_name} 资产负债率达 {latest.debt_ratio_pct:.2f}%，财务杠杆较高，行业下行期偿债与再融资压力较大。"
                ),
                metric_value=f"负债率 {latest.debt_ratio_pct:.2f}%",
            )
        )

    # 6. Same-period YoY gross margin compression (>= 5 percentage points)
    if latest.gross_margin_pct is not None and len(latest.report_date) == 10:
        prior_yr = str(int(latest.report_date[:4]) - 1) + latest.report_date[4:]
        prev_same = next((p for p in periods[1:] if p.report_date == prior_yr), None)
        if prev_same is not None and prev_same.gross_margin_pct is not None:
            gm_diff = round(latest.gross_margin_pct - prev_same.gross_margin_pct, 2)
            if gm_diff <= -5.0:
                flags.append(
                    FinancialRedFlag(
                        code="FIN_MARGIN_COMPRESSION",
                        severity="yellow",
                        title="毛利率同比显著回落",
                        detail=(
                            f"{p_name} 毛利率 {latest.gross_margin_pct:.2f}%，较上年同期（{prev_same.report_name} "
                            f"{prev_same.gross_margin_pct:.2f}%）下降 {abs(gm_diff):.2f} 个百分点，竞争格局或产品定价承压。"
                        ),
                        metric_value=f"毛利率 {gm_diff:+.2f}pct",
                    )
                )

    return flags


def _detect_bps_jump_note(periods: list[FinancialPeriodItem]) -> str | None:
    """Detect sudden >= +40% or <= -30% quarter-over-quarter BPS jumps (equity raise / placement / capital event)."""
    recent = periods[:4]
    for i in range(len(recent) - 1):
        curr = recent[i]
        prev = recent[i + 1]
        if curr.bps is None or prev.bps is None or curr.bps <= 0 or prev.bps <= 0:
            continue
        chg = (curr.bps / prev.bps - 1.0) * 100.0
        if chg >= 40.0 or chg <= -30.0:
            return (
                f"注意：每股净资产(BPS)由 {prev.report_name} 的 {prev.bps:.2f} 元突变至 "
                f"{curr.report_name} 的 {curr.bps:.2f} 元（{chg:+.1f}%），疑似增发/股权融资或资本公积大幅变动，"
                "历史 PB 分位中枢存在结构性失真，勿机械套用历史 PB 区间。"
            )
    return None


def _compute_anchor_band(
    metric: Literal["PE_TTM", "PB_MRQ"],
    history_rows: list[dict[str, Any]],
    current_price: float,
    current_multiple: float | None,
    cyclical: bool,
    high_growth: bool,
    high_growth_reason: str,
    bps_jump_note: str | None = None,
) -> ValuationAnchorBand:
    col = "pe_ttm" if metric == "PE_TTM" else "pb_mrq"
    vals_all = [r[col] for r in history_rows if r.get(col) is not None]
    vals_pos = np.array([float(v) for v in vals_all if float(v) > 0], dtype=np.float64)
    sample_days = len(vals_all)
    pos_days = len(vals_pos)
    neg_ratio = (sample_days - pos_days) / sample_days if sample_days > 0 else 0.0
    date_range = f"{history_rows[0]['date']} ~ {history_rows[-1]['date']}" if history_rows else ""

    p25: float | None = None
    p50: float | None = None
    p75: float | None = None
    pct_rank: float | None = None
    imp25: float | None = None
    imp50: float | None = None
    imp75: float | None = None

    if pos_days >= 30:
        p25 = round(float(np.percentile(vals_pos, 25)), 2)
        p50 = round(float(np.percentile(vals_pos, 50)), 2)
        p75 = round(float(np.percentile(vals_pos, 75)), 2)
        if current_multiple is not None and current_multiple > 0:
            pct_rank = round(float(np.mean(vals_pos <= current_multiple) * 100.0), 1)
            imp25 = round(current_price * (p25 / current_multiple), 2)
            imp50 = round(current_price * (p50 / current_multiple), 2)
            imp75 = round(current_price * (p75 / current_multiple), 2)

    if metric == "PE_TTM":
        if current_multiple is None or current_multiple <= 0:
            return ValuationAnchorBand(
                metric="PE_TTM",
                current_multiple=round(current_multiple, 2) if current_multiple is not None else None,
                current_percentile_pct=None,
                p25_multiple=p25,
                p50_multiple=p50,
                p75_multiple=p75,
                implied_price_p25=None,
                implied_price_p50=None,
                implied_price_p75=None,
                sample_days=sample_days,
                positive_days=pos_days,
                date_range=date_range,
                applicability="not_applicable_loss",
                applicability_label="亏损不适用",
                applicability_note="当前滚动净利润(TTM)为负或缺失，PE 估值锚失效，已切换以 PB 历史区间为主参考。",
            )
        if pos_days < 120:
            return ValuationAnchorBand(
                metric="PE_TTM",
                current_multiple=round(current_multiple, 2),
                current_percentile_pct=pct_rank,
                p25_multiple=p25,
                p50_multiple=p50,
                p75_multiple=p75,
                implied_price_p25=imp25,
                implied_price_p50=imp50,
                implied_price_p75=imp75,
                sample_days=sample_days,
                positive_days=pos_days,
                date_range=date_range,
                applicability="insufficient_history",
                applicability_label="历史样本不足",
                applicability_note=f"窗口内正 PE 有效交易日仅 {pos_days} 天（不足 120 天），历史分位参考性弱。",
            )
        if cyclical or neg_ratio >= 0.15:
            reason = (
                "所属行业为强周期板块，盈利高点常对应低 PE、低点常对应高/负 PE（周期倒挂）"
                if cyclical
                else f"近窗口内有 {neg_ratio * 100:.1f}% 的交易日处于亏损状态，盈利波动剧烈"
            )
            return ValuationAnchorBand(
                metric="PE_TTM",
                current_multiple=round(current_multiple, 2),
                current_percentile_pct=pct_rank,
                p25_multiple=p25,
                p50_multiple=p50,
                p75_multiple=p75,
                implied_price_p25=imp25,
                implied_price_p50=imp50,
                implied_price_p75=imp75,
                sample_days=sample_days,
                positive_days=pos_days,
                date_range=date_range,
                applicability="distorted_cyclical",
                applicability_label="周期股失真",
                applicability_note=f"{reason}，历史 PE 分位极易误导，建议优先参考 PB 历史区间。",
            )
        if high_growth:
            return ValuationAnchorBand(
                metric="PE_TTM",
                current_multiple=round(current_multiple, 2),
                current_percentile_pct=pct_rank,
                p25_multiple=p25,
                p50_multiple=p50,
                p75_multiple=p75,
                implied_price_p25=imp25,
                implied_price_p50=imp50,
                implied_price_p75=imp75,
                sample_days=sample_days,
                positive_days=pos_days,
                date_range=date_range,
                applicability="distorted_high_growth",
                applicability_label="高速成长失真",
                applicability_note=(
                    f"{high_growth_reason}；过去 3-5 年历史 PE 形成于低利润基数阶段，"
                    "直接按历史中位数 PE 外推隐含价格可能明显失真，需结合业绩可持续性独立判断。"
                ),
            )
        return ValuationAnchorBand(
            metric="PE_TTM",
            current_multiple=round(current_multiple, 2),
            current_percentile_pct=pct_rank,
            p25_multiple=p25,
            p50_multiple=p50,
            p75_multiple=p75,
            implied_price_p25=imp25,
            implied_price_p50=imp50,
            implied_price_p75=imp75,
            sample_days=sample_days,
            positive_days=pos_days,
            date_range=date_range,
            applicability="normal",
            applicability_label="常规适用",
            applicability_note="盈利记录相对连续且非典型强周期行业，历史 PE-TTM 25%/50%/75% 分位可作估值区间锚点参考。",
        )

    # PB_MRQ band
    if current_multiple is None or current_multiple <= 0:
        return ValuationAnchorBand(
            metric="PB_MRQ",
            current_multiple=round(current_multiple, 2) if current_multiple is not None else None,
            current_percentile_pct=None,
            p25_multiple=p25,
            p50_multiple=p50,
            p75_multiple=p75,
            implied_price_p25=None,
            implied_price_p50=None,
            implied_price_p75=None,
            sample_days=sample_days,
            positive_days=pos_days,
            date_range=date_range,
            applicability="not_applicable_loss",
            applicability_label="净资产异常不适用",
            applicability_note="当前市净率为负或缺失，PB 估值锚不可用。",
        )
    if pos_days < 120:
        return ValuationAnchorBand(
            metric="PB_MRQ",
            current_multiple=round(current_multiple, 2),
            current_percentile_pct=pct_rank,
            p25_multiple=p25,
            p50_multiple=p50,
            p75_multiple=p75,
            implied_price_p25=imp25,
            implied_price_p50=imp50,
            implied_price_p75=imp75,
            sample_days=sample_days,
            positive_days=pos_days,
            date_range=date_range,
            applicability="insufficient_history",
            applicability_label="历史样本不足",
            applicability_note=f"窗口内正 PB 有效交易日仅 {pos_days} 天（不足 120 天），历史分位参考性弱。",
        )
    pb_note = (
        "强周期或当前亏损标的优先以 PB-MRQ 历史区间作为资产底部与估值水位锚点。"
        if cyclical
        else "PB-MRQ 可作辅助估值水位参考；轻资产或 ROE 剧烈变化的高成长股 PB 中枢可能随盈利能力抬升/回落而漂移。"
    )
    if bps_jump_note:
        return ValuationAnchorBand(
            metric="PB_MRQ",
            current_multiple=round(current_multiple, 2),
            current_percentile_pct=pct_rank,
            p25_multiple=p25,
            p50_multiple=p50,
            p75_multiple=p75,
            implied_price_p25=imp25,
            implied_price_p50=imp50,
            implied_price_p75=imp75,
            sample_days=sample_days,
            positive_days=pos_days,
            date_range=date_range,
            applicability="distorted_equity_change",
            applicability_label="股本变动失真",
            applicability_note=f"{bps_jump_note} {pb_note}",
        )
    return ValuationAnchorBand(
        metric="PB_MRQ",
        current_multiple=round(current_multiple, 2),
        current_percentile_pct=pct_rank,
        p25_multiple=p25,
        p50_multiple=p50,
        p75_multiple=p75,
        implied_price_p25=imp25,
        implied_price_p50=imp50,
        implied_price_p75=imp75,
        sample_days=sample_days,
        positive_days=pos_days,
        date_range=date_range,
        applicability="normal",
        applicability_label="常规适用",
        applicability_note=pb_note,
    )


def build_valuation_analysis(
    client: AShareDataClient,
    ticker: str,
    as_of_date: str | None = None,
    history_years: int = 5,
) -> ValuationAnalysisResponse:
    """Build complete PIT-aligned financial & historical valuation anchor analysis for an A-share stock."""
    cutoff = parse_as_of_date(as_of_date)
    hist = is_historical_date(cutoff)
    code, resolved_name = client.resolve_ticker(ticker)
    if not is_a_share_stock_code(code):
        raise ValueError(f"{code} ({resolved_name}) 非 A 股上市公司个股（如 ETF/指数），无上市公司财报与 PE/PB 历史估值锚。")

    warnings: list[str] = []

    # 1. Fetch PIT-aligned financial statements, valuation history, and live-only consensus EPS
    raw_fin = client.fetch_financial_statements(code=code, as_of_date=cutoff, max_periods=8)
    val_rows = client.fetch_valuation_history(code=code, as_of_date=cutoff, years=history_years)
    raw_cons = client.fetch_consensus_eps(code=code, as_of_date=cutoff)

    # Double-enforce strict PIT invariant by NOTICE_DATE <= cutoff even if a stub/cache returns extra rows
    periods: list[FinancialPeriodItem] = []
    for item in raw_fin:
        nd = str(item.get("notice_date") or "")[:10]
        if not nd or nd > cutoff:
            continue
        periods.append(FinancialPeriodItem(**item))
    periods.sort(key=lambda x: x.report_date, reverse=True)

    val_rows = [r for r in val_rows if str(r.get("date") or "")[:10] <= cutoff]
    val_rows.sort(key=lambda x: x["date"])

    # Determine current price & valuation multiples (rescaling if latest K-line is newer than valuation series)
    current_price: float | None = None
    actual_date = cutoff
    try:
        df_qfq, _ = client.fetch_daily_kline(code=code, as_of_date=cutoff, years=1, adjust="qfq")
        if df_qfq is not None and not df_qfq.empty:
            current_price = round(float(df_qfq.iloc[-1]["close"]), 2)
            actual_date = str(df_qfq.iloc[-1]["date"])[:10]
    except Exception:
        pass

    latest_val = val_rows[-1] if val_rows else None
    if current_price is None:
        if latest_val is not None and latest_val.get("close"):
            current_price = round(float(latest_val["close"]), 2)
            actual_date = str(latest_val["date"])[:10]
        else:
            raise ValueError(f"未能获取到 {code} ({resolved_name}) 截至 {cutoff} 的价格与估值历史数据。")

    industry_name = ""
    if latest_val and latest_val.get("board_name"):
        industry_name = str(latest_val["board_name"]).strip()
    elif raw_cons and raw_cons.get("industry_board"):
        industry_name = str(raw_cons["industry_board"]).strip()
    else:
        try:
            ind_boards, _ = client.fetch_stock_boards(code)
            if ind_boards:
                industry_name = str(ind_boards[-1].get("name") or ind_boards[0].get("name") or "").strip()
        except Exception:
            pass

    # Rescale latest multiples if live K-line price moved since the latest RPT_VALUEANALYSIS_DET bar
    scale = 1.0
    if latest_val is not None and latest_val.get("close") and float(latest_val["close"]) > 0:
        val_date = str(latest_val["date"])[:10]
        if val_date != actual_date:
            scale = current_price / float(latest_val["close"])

    def _scaled(val: Any) -> float | None:
        if val is None:
            return None
        return round(float(val) * scale, 2)

    cur_pe = _scaled(latest_val.get("pe_ttm")) if latest_val else None
    cur_pb = _scaled(latest_val.get("pb_mrq")) if latest_val else None
    cur_ps = _scaled(latest_val.get("ps_ttm")) if latest_val else None
    cur_pcf = _scaled(latest_val.get("pcf_ocf_ttm")) if latest_val else None
    total_mcap_yi = _scaled(latest_val.get("total_mcap_yi")) if latest_val else None
    float_mcap_a_yi = _scaled(latest_val.get("float_mcap_a_yi")) if latest_val else None

    if not val_rows:
        warnings.append("未能拉取到历史日度估值序列(RPT_VALUEANALYSIS_DET)，历史分位区间不可用")
    if not periods:
        warnings.append(f"截至 {cutoff}（按公告披露日过滤）未拉取到已披露财报记录")

    # 2. High-growth, cyclical & BPS-jump classification
    cyclical = is_cyclical_industry(industry_name)
    bps_jump_note = _detect_bps_jump_note(periods)
    high_growth = False
    high_growth_reason = ""
    if periods:
        lat = periods[0]
        if lat.net_profit_yoy_pct is not None and lat.net_profit_yoy_pct >= 80.0:
            high_growth = True
            high_growth_reason = f"{lat.report_name} 归母净利同比 {lat.net_profit_yoy_pct:+.1f}%（≥+80%）"
        elif lat.revenue_yoy_pct is not None and lat.revenue_yoy_pct >= 50.0:
            high_growth = True
            high_growth_reason = f"{lat.report_name} 营收同比 {lat.revenue_yoy_pct:+.1f}%（≥+50%）"

    pe_anchor = _compute_anchor_band(
        metric="PE_TTM",
        history_rows=val_rows,
        current_price=current_price,
        current_multiple=cur_pe,
        cyclical=cyclical,
        high_growth=high_growth,
        high_growth_reason=high_growth_reason,
    )
    pb_anchor = _compute_anchor_band(
        metric="PB_MRQ",
        history_rows=val_rows,
        current_price=current_price,
        current_multiple=cur_pb,
        cyclical=cyclical,
        high_growth=high_growth,
        high_growth_reason=high_growth_reason,
        bps_jump_note=bps_jump_note,
    )

    # Select primary valuation anchor metric & clear applicability summary
    both_unreliable = pe_anchor.applicability != "normal" and pb_anchor.applicability != "normal"
    if pe_anchor.applicability in ("not_applicable_loss", "distorted_cyclical", "insufficient_history") and pb_anchor.applicability in ("normal", "distorted_equity_change"):
        primary_metric: Literal["PE_TTM", "PB_MRQ"] = "PB_MRQ"
        if both_unreliable:
            app_summary = (
                f"PE 与 PB 两个历史估值锚当前均不可靠（PE：{pe_anchor.applicability_label}；"
                f"PB：{pb_anchor.applicability_label}），历史分位隐含价格仅作极端参照，切勿机械套用。"
            )
        elif pe_anchor.applicability == "not_applicable_loss":
            app_summary = "当前滚动亏损导致 PE 失效，已自动切换 PB-MRQ 历史区间为主估值锚。"
        elif pe_anchor.applicability == "distorted_cyclical":
            app_summary = f"行业（{industry_name or '强周期'}）存在明显周期倒挂特征，PE 历史分位易失真，已自动切换 PB-MRQ 为主估值锚。"
        else:
            app_summary = "历史有效正 PE 样本不足 120 个交易日，已切换 PB-MRQ 为主估值锚。"
    else:
        primary_metric = "PE_TTM"
        if both_unreliable:
            app_summary = (
                f"PE 与 PB 两个历史估值锚当前均不可靠（PE：{pe_anchor.applicability_label}；"
                f"PB：{pb_anchor.applicability_label}），历史分位隐含价格仅作极端参照，切勿机械套用。"
            )
        elif pe_anchor.applicability == "distorted_high_growth":
            app_summary = (
                "业绩高速爆发导致历史 PE 形成于低利润基数期（标记为“高速成长失真”），"
                "历史 PE 区间仅作极端参照，切勿机械套用历史中位数定价。"
            )
        elif pe_anchor.applicability == "normal":
            if pb_anchor.applicability == "distorted_equity_change":
                app_summary = "以 3-5 年 PE-TTM 历史分位为主锚点；PB-MRQ 因净资产/股本突变标记为“股本变动失真”，仅作参考。"
            else:
                app_summary = "盈利记录连续且非强周期行业，以 3-5 年 PE-TTM 历史分位为主锚点、PB-MRQ 为辅助锚点。"
        else:
            app_summary = "当前 PE 与 PB 历史估值样本均受限，请结合财报基本面谨慎评估。"

    if bps_jump_note:
        app_summary = f"{app_summary} 另：{bps_jump_note}"

    # 3. Deterministic financial red flags
    red_flags = evaluate_financial_red_flags(periods, industry_name=industry_name)

    # 4. Separate institutional consensus EPS (STRICTLY excluded from historical anchors & disabled on historical replay)
    if hist:
        consensus = ConsensusForecastSummary(
            available=False,
            note="历史回放日期不展示当前机构一致预期（避免未来预测信息泄漏）。",
        )
    elif raw_cons and raw_cons.get("items"):
        cons_items: list[ConsensusForecastItem] = []
        for it in raw_cons["items"]:
            eps_v = float(it["eps"])
            imp_pe = round(current_price / eps_v, 2) if eps_v > 0 else None
            cons_items.append(
                ConsensusForecastItem(
                    year=int(it["year"]),
                    year_mark=it["year_mark"],
                    eps=round(eps_v, 3),
                    implied_pe=imp_pe,
                )
            )
        consensus = ConsensusForecastSummary(
            available=True,
            org_count=int(raw_cons.get("org_count") or 0),
            buy_count=int(raw_cons.get("buy_count") or 0),
            add_count=int(raw_cons.get("add_count") or 0),
            neutral_count=int(raw_cons.get("neutral_count") or 0),
            items=cons_items,
            note=(
                "以下为卖方机构一致预期 EPS（独立展示，不混入历史估值锚计算）；"
                "卖方预测普遍存在滞后与乐观偏差，景气拐点阶段误差较大。"
            ),
        )
    else:
        consensus = ConsensusForecastSummary(
            available=False,
            note="暂无有效卖方机构一致预期 EPS 覆盖（不参与历史估值锚计算）。",
        )

    return ValuationAnalysisResponse(
        code=code,
        name=resolved_name,
        as_of_date=actual_date,
        is_historical=hist,
        current_price=current_price,
        total_market_cap_yi=total_mcap_yi,
        float_market_cap_a_yi=float_mcap_a_yi,
        industry_name=industry_name,
        is_cyclical_industry=cyclical,
        latest_report_name=periods[0].report_name if periods else None,
        latest_notice_date=periods[0].notice_date if periods else None,
        primary_anchor_metric=primary_metric,
        anchor_applicability_summary=app_summary,
        pe_anchor=pe_anchor,
        pb_anchor=pb_anchor,
        ps_ttm=cur_ps,
        pcf_ocf_ttm=cur_pcf,
        financial_periods=periods,
        financial_red_flags=red_flags,
        consensus=consensus,
        data_warnings=warnings,
    )
