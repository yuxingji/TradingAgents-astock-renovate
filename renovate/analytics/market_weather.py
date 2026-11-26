"""Global A-Share Market Weather Station (大盘气象站 — 系统性风险总开关).

Evaluates 4 core indices (上证指数 / 沪深300 / 中证1000 / 创业板指) on MA20/60/120/250
plus live advancing/declining breadth (when not in historical replay mode).
Triggers a hard `veto_active=True` red banner during bear-market breakdowns so
retail investors cannot rationalize crash days as "bull-market pullbacks".
"""

from __future__ import annotations

import pandas as pd

from renovate.data.client import AShareDataClient, MAJOR_INDICES, is_historical_date, parse_as_of_date
from renovate.data.models import IndexHealth, MarketWeather


def evaluate_index_health(
    code: str,
    name: str,
    df: pd.DataFrame,
    live_amount_yi: float = 0.0,
) -> IndexHealth | None:
    """Compute moving-average structure and regime for a single index dataframe."""
    if df is None or len(df) < 20:
        return None

    close_s = df["close"].astype(float)
    latest = df.iloc[-1]
    close = float(latest["close"])
    pct_chg = float(latest.get("pct_chg", 0.0) or 0.0)

    ma20 = float(close_s.tail(20).mean())
    ma60_series = close_s.rolling(60, min_periods=20).mean()
    ma60 = float(ma60_series.iloc[-1])
    ma60_prev = float(ma60_series.iloc[-11]) if len(ma60_series) >= 11 else ma60
    ma60_slope = ((ma60 - ma60_prev) / ma60_prev * 100.0) if ma60_prev > 0 else 0.0

    ma120 = float(close_s.tail(min(120, len(close_s))).mean())
    ma250 = float(close_s.tail(min(250, len(close_s))).mean())

    above_20 = close >= ma20
    above_60 = close >= ma60
    above_120 = close >= ma120

    # Amount ratio vs 20-day mean
    amt_s = df["amount"].astype(float) if "amount" in df.columns else pd.Series([0.0] * len(df))
    amt_last = float(amt_s.iloc[-1]) / 1e8 if float(amt_s.iloc[-1]) > 0 else live_amount_yi
    amt_ma20 = float(amt_s.tail(20).mean()) / 1e8 if float(amt_s.tail(20).mean()) > 0 else 0.0
    amt_ratio = (amt_last / amt_ma20) if amt_ma20 > 0 else 1.0

    if not above_60 and (ma60_slope < -0.3 or not above_120):
        status = "bear"
    elif above_20 and above_60 and ma60_slope >= -0.2:
        status = "bull"
    else:
        status = "caution"

    return IndexHealth(
        code=code,
        name=name,
        close=round(close, 2),
        change_pct=round(pct_chg, 2),
        ma20=round(ma20, 2),
        ma60=round(ma60, 2),
        ma120=round(ma120, 2),
        ma250=round(ma250, 2),
        above_ma20=above_20,
        above_ma60=above_60,
        above_ma120=above_120,
        ma60_slope_pct=round(ma60_slope, 2),
        amount_yi=round(amt_last, 1),
        amount_ratio_20d=round(amt_ratio, 2),
        status=status,
    )


def build_market_weather(
    client: AShareDataClient,
    as_of_date: str | None = None,
) -> MarketWeather:
    """Build complete Market Weather Station snapshot (PIT-safe for historical dates)."""
    cutoff = parse_as_of_date(as_of_date)
    hist = is_historical_date(cutoff)

    breadth = (
        {"advancing": 0, "declining": 0, "flat": 0, "total_amount_yi": 0.0, "index_amounts_yi": {}}
        if hist
        else client.fetch_market_breadth_snapshot()
    )

    indices: list[IndexHealth] = []
    for code, name, t_sym, em_secid in MAJOR_INDICES:
        df, _ = client.fetch_daily_kline(
            code=code,
            as_of_date=cutoff,
            years=2,
            is_index=True,
            tencent_symbol=t_sym,
            em_secid=em_secid,
        )
        live_amt = float((breadth.get("index_amounts_yi") or {}).get(code, 0.0))
        item = evaluate_index_health(code, name, df, live_amount_yi=live_amt)
        if item is not None:
            indices.append(item)

    return aggregate_market_weather(
        as_of_date=cutoff,
        is_historical=hist,
        indices=indices,
        advancing=int(breadth.get("advancing", 0)),
        declining=int(breadth.get("declining", 0)),
        flat=int(breadth.get("flat", 0)),
        total_amount_yi=float(breadth.get("total_amount_yi", 0.0)),
    )


def aggregate_market_weather(
    as_of_date: str,
    is_historical: bool,
    indices: list[IndexHealth],
    advancing: int = 0,
    declining: int = 0,
    flat: int = 0,
    total_amount_yi: float = 0.0,
) -> MarketWeather:
    """Pure function: turn index health + breadth into regime & red-card veto."""
    signals: list[str] = []
    bear_count = sum(1 for i in indices if i.status == "bear")
    below_60_count = sum(1 for i in indices if not i.above_ma60)
    below_20_count = sum(1 for i in indices if not i.above_ma20)
    sharp_drop_count = sum(1 for i in indices if i.change_pct <= -2.0)

    total_stocks = advancing + declining + flat
    adv_ratio = round(advancing / total_stocks * 100.0, 1) if total_stocks > 0 else None

    if below_60_count >= 2:
        signals.append(f"{below_60_count}/{len(indices)} 大核心指数跌破 60 日中期生命线，中期趋势走弱")
    if bear_count >= 2:
        signals.append(f"{bear_count}/{len(indices)} 大指数处于 60 日线下行或跌破半年线的弱势熊市结构")
    if sharp_drop_count >= 2:
        signals.append(f"当日 {sharp_drop_count} 大指数单日跌幅超 2%，存在恐慌踩踏迹象")
    if is_historical:
        above_20_count = len(indices) - below_20_count
        signals.append(
            f"历史复盘模式：{above_20_count}/{len(indices)} 大核心指数站上 20 日线（全市场个股历史宽度暂不可回溯，当前以 4 大宽基均线共振判定）"
        )
    elif adv_ratio is not None:
        if adv_ratio < 25.0:
            signals.append(f"全市场仅 {adv_ratio:.1f}% 个股上涨（普跌冰点/踩踏区），切忌盲目接飞刀")
        elif adv_ratio < 40.0:
            signals.append(f"全市场上涨家数仅占 {adv_ratio:.1f}%，赚钱效应偏弱")
        elif adv_ratio > 65.0:
            signals.append(f"全市场 {adv_ratio:.1f}% 个股上涨，短线赚钱效应较强（仍需防个股追高）")

    # Determine regime & hard red-card veto
    if bear_count >= 2 or (below_60_count >= 3) or (sharp_drop_count >= 3 and below_20_count >= 3):
        regime = "bear_veto"
        regime_label = "🔴 熊市破位 · 严禁抄底"
        veto_active = True
        veto_banner = (
            "系统性下跌红牌：大盘核心指数已跌破中期生命线并走弱。"
            "历史数据中此时抄底极易抄在半山腰，系统已强制关闭所有买入建议，仅提示风控与反抽减仓！"
        )
    elif below_20_count >= 2 or below_60_count >= 1 or (adv_ratio is not None and adv_ratio < 35.0):
        regime = "caution"
        regime_label = "🟡 震荡分化 · 控仓防守"
        veto_active = False
        veto_banner = (
            "市场处于震荡分化期：大盘尚未形成全面主升浪，严禁追高和重仓，"
            "仅观察筹码低位集中且站稳右侧趋势的标的。"
        )
    else:
        regime = "bull"
        regime_label = "🟢 趋势健康 · 仍防追高"
        veto_active = False
        veto_banner = (
            "大盘整体站在 20/60 日生命线上方，系统性风险较低；"
            "但个股依然要严守筹码位置与不追高纪律。"
        )

    if not signals:
        signals.append("主要指数均线结构暂平稳，请重点核查个股长/中/短三周期筹码位置。")

    return MarketWeather(
        as_of_date=as_of_date,
        is_historical=is_historical,
        regime=regime,
        regime_label=regime_label,
        veto_active=veto_active,
        veto_banner=veto_banner,
        advancing=advancing,
        declining=declining,
        flat=flat,
        advance_ratio_pct=adv_ratio,
        total_amount_yi=round(total_amount_yi, 1),
        indices=indices,
        signals=signals,
    )
