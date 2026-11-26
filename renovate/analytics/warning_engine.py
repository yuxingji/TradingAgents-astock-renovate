"""Deterministic A-share risk & anti-emotional-trading warning engine.

Core design philosophy:
1. Deterministic hard rules ALWAYS come before LLM interpretation.
2. Market-wide bear veto overrides individual stock bullish signals.
3. Explicitly separates "healthy bull pullback" from "top breakdown / crash".
4. Enforces Left-Side Knife Block: never issues a green buy light while price is
   still making lower lows below a falling MA20.
5. Translates every financial metric into plain, unmistakable Chinese for family users.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

import numpy as np
import pandas as pd

from renovate.data.models import (
    CyqTimeframeResult,
    MarketWeather,
    PositionAssessment,
    PullbackVsBreakdown,
    RiskDashboard,
    StockExtras,
    WarningItem,
)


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
            verdict_label="🔴 见顶瓦解 / 派发破位（绝非回踩！）",
            risk_level="red",
            summary="大周期筹码松动/破位伴随明显杀跌，这属于【趋势瓦解】而不是【牛市健康回踩】，切勿幻想马上创出新高！",
            checklist=checklist,
        )
    if latest_close < ma20 and ma20 < ma20_prev and latest_close < ma60 and ma60 <= ma60_prev:
        return PullbackVsBreakdown(
            verdict="downtrend_knife",
            verdict_label="🔴 下降通道（左侧接飞刀高危区）",
            risk_level="red",
            summary="中短期均线同步向下发散、上方堆积套牢盘，仍在下跌通道中，严禁盲目抄底和补仓。",
            checklist=checklist,
        )
    if bias_ma20_pct >= 12.0 or (bias_ma20_pct >= 6.0 and cyq_short.latest.profit_ratio >= 92.0):
        return PullbackVsBreakdown(
            verdict="uptrend_extended",
            verdict_label="🟡 短期过热 / 追高偏离区",
            risk_level="yellow",
            summary=f"短期涨幅偏离 20 日均线 {bias_ma20_pct:+.1f}%（短线获利盘 {cyq_short.latest.profit_ratio:.0f}%），此时追买极易买在短期山顶。",
            checklist=checklist,
        )
    if latest_close >= ma60 and dd_from_60d_pct <= -4.0 and breakdown_score <= 1:
        return PullbackVsBreakdown(
            verdict="healthy_pullback",
            verdict_label="🟢 暂属温和回踩（需守住支撑峰）",
            risk_level="green",
            summary="中期均线与大周期筹码尚未破坏，回调量能相对克制；但仍须设定明确跌破止损位，绝不无脑满仓。",
            checklist=checklist,
        )
    return PullbackVsBreakdown(
        verdict="neutral_consolidation",
        verdict_label="🟡 震荡换手整理期",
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
) -> RiskDashboard:
    """Run all deterministic hard rules and build the Mom-friendly Risk Dashboard."""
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

    # 1. Market-wide red-card veto
    if market_weather.veto_active:
        hard_warnings.append(
            WarningItem(
                code="MARKET_BEAR_VETO",
                severity="red",
                category="大盘总开关",
                title="大盘破位一票否决（严禁抄底）",
                detail=market_weather.veto_banner,
                metric_value=market_weather.regime_label,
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
            "label": "④ 大盘气象站未触发熊市红牌熔断",
            "passed": not market_weather.veto_active,
            "detail": market_weather.regime_label,
        },
    ]
    # Keep left_side_blocked strictly aligned with all 4 displayed right-side gate conditions
    left_side_blocked = (not above_rising_ma20) or (not no_new_low) or (not not_distributing) or market_weather.veto_active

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
    # vs mid-term p15 support, bounded within [-10%, -1.5%] below latest close so
    # an already-rallied stock never shows an unusable -35% stop-loss.
    raw_stop = max(recent_low_10 * 0.985, cyq_mid.latest.p15 * 0.98)
    floor_stop = latest_close * 0.90
    ceiling_stop = latest_close * 0.985
    invalidation_price = round(min(max(raw_stop, floor_stop), ceiling_stop), 2)

    # Overall traffic light:
    # - Acute crash / left-side stock breakdown / >=2 stock red warnings -> RED.
    # - In a weak/bear market, if the individual stock ITSELF passes all 3
    #   right-side trend & chip checks with ZERO stock-level red warnings (e.g.
    #   defensive bank stocks trending cleanly above MA20/MA60) AND the market is
    #   not in an acute panic crash day, distinguish it as YELLOW ("逆势偏强·极轻仓防守")
    #   rather than lumping it together with falling knives!
    stock_red_count = sum(
        1 for w in hard_warnings if w.severity == "red" and w.code != "MARKET_BEAR_VETO"
    )
    acute_market_crash = market_weather.veto_active and (
        (market_weather.advance_ratio_pct is not None and market_weather.advance_ratio_pct < 20.0)
        or sum(1 for i in market_weather.indices if i.change_pct <= -2.0) >= 2
    )
    stock_right_side_strong = no_new_low and above_rising_ma20 and not_distributing and stock_red_count == 0

    if acute_market_crash or pullback.risk_level == "red" or stock_red_count >= 2 or (market_weather.veto_active and not stock_right_side_strong):
        overall_light: Literal["red", "yellow", "green"] = "red"
        overall_label = "🔴 高危红灯 · 严禁买入/抄底"
        overall_headline = (
            "触发硬风控红灯！当前严禁追高、严禁左侧抄底、严禁亏损补仓。"
            if not market_weather.veto_active
            else "大盘处于熊市破位区间且个股存在套牢/追高/左侧风险！严禁抄底与补仓。"
        )
    elif market_weather.veto_active and stock_right_side_strong:
        overall_light = "yellow"
        overall_label = "🟡 大盘弱势压制 · 个股逆势偏强"
        overall_headline = (
            f"大盘整体仍处熊市弱势，但该股自身筹码结构与右侧趋势健康（逆势防御特征）；"
            f"绝不可重仓追高，若参与须极轻仓（≤10%）且跌破 {invalidation_price:.2f} 元无条件止损。"
        )
    elif left_side_blocked or stock_red_count == 1 or pullback.risk_level == "yellow":
        overall_light = "yellow"
        overall_label = "🟡 谨慎黄灯 · 观察为主"
        overall_headline = "右侧条件尚未全部满足或存在局部筹码隐患，仅可轻仓观察，切勿冲动重仓。"
    else:
        overall_light = "green"
        overall_label = "🟢 结构可控 · 严守止损"
        overall_headline = (
            f"大盘与筹码结构相对健康；若操作须严守分批轻仓纪律，有效跌破 {invalidation_price:.2f} 元无条件认错离场。"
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
) -> PositionAssessment:
    if holding_status == "watching" or user_cost is None or user_cost <= 0:
        if overall_light == "red":
            rule = "当前亮红灯：彻底管住手，先点下方「手痒模拟抄底」记录，绝不动用真钱！"
        elif overall_light == "yellow":
            rule = f"当前亮黄灯：耐心等待右侧企稳信号全部变绿，或缩量回踩支撑区再评估，切忌一把梭哈。"
        else:
            rule = f"满足右侧基础条件：单票仓位绝不超过总资金 20%，进场前先写死跌破 {invalidation_price:.2f} 元止损。"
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
            f"🚨 严禁亏损补仓！你当前浮亏 {abs(pnl_pct):.1f}%（需上涨 +{recovery_needed:.1f}% 才能回本）。"
            "在未重新站稳右侧趋势前，补仓摊低成本只会成倍放大真实亏损金额！"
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
            f"已深度浮亏 {pnl_pct:.1f}%：切忌赌徒心理盲目补仓！若大盘或个股亮红灯，利用缩量反抽至压力区{res_txt}分批降仓，保留东山再起的本金。"
        )
    elif overall_light == "red":
        action_rule = f"系统亮红灯！若仍有盈利或小亏，优先锁定利润/减仓防深套，有效跌破 {invalidation_price:.2f} 元坚决执行纪律。"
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
