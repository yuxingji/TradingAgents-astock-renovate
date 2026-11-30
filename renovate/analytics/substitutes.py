"""Correlated lower-cost substitute finder (v0.3 Batch 5).

Strict design invariants:
1. NEVER receives, computes, or logs user account capital (lot affordability math runs
   entirely in the browser using `min_lot_shares`, `lot_step_shares`, `price`, `stop`,
   and `max_position_pct`).
2. Candidate pool = Eastmoney industry boards ∪ precise concept boards ∪ matching liquid
   A-share sector ETFs, each labeled with its exact source(s).
3. Excludes ST stocks and illiquid names (requires 20-day avg daily amount >= 1.0 亿元).
4. Hard correlation filter on back-adjusted (`hfq`) daily returns: BOTH `corr60 >= 0.65`
   AND `corr120 >= 0.65`.
5. Computes conditional upside/downside beta (`up_beta` / `down_beta`) separately on
   target up days and target down days, flagging asymmetric laggards as `"跌多涨少"`.
6. Runs the exact same deterministic CYQ + risk engine (`warning_engine`) on every
   passing candidate so structural traps (e.g. sitting right below a resistance wall)
   are exposed immediately.
7. NEVER emits "推荐" wording or fabricated win rates.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import re
from typing import Any, Literal

import numpy as np
import pandas as pd

from renovate.analytics.cyq import compute_multi_timeframe_cyq
from renovate.analytics.market_weather import build_market_weather
from renovate.analytics.radar import is_a_share_stock_code, is_st_stock
from renovate.analytics.warning_engine import evaluate_risk_dashboard
from renovate.data.client import AShareDataClient, parse_as_of_date
from renovate.data.models import MarketWeather, StockExtras, SubstituteCandidate, SubstitutesResponse

logger = logging.getLogger(__name__)

# Keywords that indicate non-A-share-sector ETFs (money market, bonds, gold, overseas/HK QDII)
_ETF_EXCLUDE_KEYWORDS: tuple[str, ...] = (
    "货币", "日利", "添益", "短融", "国债", "政金", "城投", "可转债", "黄金", "白银", "豆粕", "原油",
    "纳斯达克", "纳指", "标普", "道琼斯", "日经", "德国", "法国", "沙特", "东南亚", "中概",
    "恒生", "港股", "香港", "中韩", "中美", "沪深300", "上证50", "中证500", "中证1000", "中证2000",
    "A50", "A500", "创业板ETF", "科创50", "双创50",
)

# Common Eastmoney industry/concept tokens -> clean sector ETF search tokens
_SECTOR_TOKEN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "通信": ("通信", "5G", "光通信"),
    "通信设备": ("通信", "5G", "通信设备"),
    "光通信": ("通信", "5G", "光通信", "算力", "人工智能"),
    "CPO": ("通信", "5G", "算力", "人工智能"),
    "算力": ("算力", "云计算", "人工智能", "通信"),
    "半导体": ("半导体", "芯片", "集成电路"),
    "电子": ("电子", "半导体", "芯片", "消费电子"),
    "煤炭": ("煤炭", "能源", "资源"),
    "养殖": ("养殖", "畜牧", "农业"),
    "农林牧渔": ("农业", "养殖", "畜牧"),
    "白酒": ("酒", "食品饮料", "消费"),
    "酿酒": ("酒", "食品饮料", "消费"),
    "医药": ("医药", "医疗", "创新药", "生物"),
    "银行": ("银行", "金融"),
    "证券": ("证券", "券商", "金融"),
    "保险": ("证券", "金融", "保险"),
    "光伏": ("光伏", "新能源"),
    "电池": ("电池", "新能源车", "锂电"),
    "新能源": ("新能源", "电池", "光伏"),
    "汽车": ("汽车", "新能源车", "智能汽车"),
    "军工": ("军工", "国防", "航天"),
    "有色": ("有色", "稀土", "黄金股", "矿业"),
    "电力": ("电力", "绿电", "公用"),
    "钢铁": ("钢铁", "资源"),
    "计算机": ("计算机", "软件", "大数据", "人工智能"),
    "软件": ("软件", "计算机", "信创"),
    "传媒": ("传媒", "游戏", "影视"),
}


def lot_rules_for_code(code: str, asset_type: Literal["stock", "etf"] = "stock") -> tuple[int, int]:
    """Official A-share lot rules: (min_lot_shares, lot_step_shares).

    - 科创板 (688/689): 200 shares minimum, increments by 1 share.
    - 北交所 (920/83/87/88/43): 100 shares minimum, increments by 1 share.
    - 主板 / 创业板 / ETF: 100 shares minimum, increments by 100 shares.
    """
    c = str(code or "").strip()
    if asset_type == "etf":
        return 100, 100
    if c.startswith(("688", "689")):
        return 200, 1
    if c.startswith(("920", "83", "87", "88", "43", "8", "4")):
        return 100, 1
    return 100, 100


def asset_board_info(code: str, name: str = "", asset_type: Literal["stock", "etf"] = "stock") -> tuple[str, int]:
    """Return (board_name, daily_limit_pct_int)."""
    c = str(code or "").strip()
    if asset_type == "etf":
        if c.startswith("588") or "科创" in name or "创业板" in name:
            return "行业ETF", 20
        return "行业ETF", 10
    if c.startswith(("688", "689")):
        return "科创板", 20
    if c.startswith(("300", "301")):
        return "创业板", 20
    if c.startswith(("920", "83", "87", "88", "43", "8", "4")):
        return "北交所", 30
    return "主板", 10


def _is_sector_etf_code(code: str) -> bool:
    c = str(code or "").strip()
    return c.isdigit() and len(c) == 6 and c.startswith(("51", "56", "58", "15"))


def match_sector_etfs(
    industry_names: list[str],
    concept_names: list[str],
    etf_pool: list[dict[str, Any]],
    max_matches: int = 8,
) -> list[tuple[dict[str, Any], str]]:
    """Match liquid A-share sector ETFs against a stock's industry and precise concept names."""
    keywords: list[str] = []
    seen_kw: set[str] = set()

    def _add_kw(kw: str) -> None:
        k = kw.strip()
        if len(k) >= 2 and k not in seen_kw:
            seen_kw.add(k)
            keywords.append(k)

    for raw in industry_names + concept_names[:6]:
        cleaned = re.sub(r"(概念|板块|行业|及器件|开采|制造|服务|设备)$", "", raw).strip()
        _add_kw(raw)
        if cleaned:
            _add_kw(cleaned)
        for key, syns in _SECTOR_TOKEN_SYNONYMS.items():
            if key in raw:
                for s in syns:
                    _add_kw(s)

    matched: list[tuple[dict[str, Any], str]] = []
    seen_codes: set[str] = set()
    for etf in etf_pool:
        code = str(etf.get("code") or "").strip()
        name = str(etf.get("name") or "").strip()
        if not _is_sector_etf_code(code) or code in seen_codes:
            continue
        if any(ex in name for ex in _ETF_EXCLUDE_KEYWORDS):
            continue
        if code.startswith(("511", "513")):  # money-market / QDII
            continue
        if float(etf.get("amount_yi") or 0.0) < 0.4:
            continue
        for kw in keywords:
            if kw in name:
                seen_codes.add(code)
                matched.append((etf, f"行业ETF:{kw}"))
                break
        if len(matched) >= max_matches:
            break
    return matched


def compute_corr_and_asymmetric_beta(
    target_hfq_df: pd.DataFrame,
    cand_hfq_df: pd.DataFrame,
    min_overlap: int = 120,
) -> dict[str, Any] | None:
    """Compute 60d/120d Pearson correlations and conditional up/down beta on aligned hfq returns.

    Uses strictly date-aligned back-adjusted (`hfq`) daily percentage returns.
    `up_beta` is the through-the-origin OLS slope on days where target return > 0;
    `down_beta` is the through-the-origin OLS slope on days where target return < 0.
    """
    if target_hfq_df is None or cand_hfq_df is None or len(target_hfq_df) < min_overlap + 1 or len(cand_hfq_df) < min_overlap + 1:
        return None

    t_s = target_hfq_df[["date", "close"]].drop_duplicates(subset=["date"], keep="last").sort_values("date").copy()
    c_s = cand_hfq_df[["date", "close"]].drop_duplicates(subset=["date"], keep="last").sort_values("date").copy()
    t_s["rt"] = t_s["close"].astype(float).pct_change()
    c_s["rc"] = c_s["close"].astype(float).pct_change()

    merged = pd.merge(t_s[["date", "rt"]], c_s[["date", "rc"]], on="date", how="inner").dropna()
    merged = merged[np.isfinite(merged["rt"]) & np.isfinite(merged["rc"])]
    if len(merged) < min_overlap:
        return None

    rt120 = merged["rt"].to_numpy(dtype=np.float64)[-120:]
    rc120 = merged["rc"].to_numpy(dtype=np.float64)[-120:]
    rt60 = rt120[-60:]
    rc60 = rc120[-60:]

    if np.std(rt60) < 1e-12 or np.std(rc60) < 1e-12 or np.std(rt120) < 1e-12 or np.std(rc120) < 1e-12:
        return None

    corr60 = float(np.corrcoef(rt60, rc60)[0, 1])
    corr120 = float(np.corrcoef(rt120, rc120)[0, 1])
    if not (np.isfinite(corr60) and np.isfinite(corr120)):
        return None

    up_mask = rt120 > 0.0
    dn_mask = rt120 < 0.0
    up_beta: float | None = None
    down_beta: float | None = None
    if int(np.sum(up_mask)) >= 10:
        denom = float(np.sum(rt120[up_mask] ** 2))
        if denom > 1e-12:
            up_beta = round(float(np.sum(rt120[up_mask] * rc120[up_mask]) / denom), 2)
    if int(np.sum(dn_mask)) >= 10:
        denom = float(np.sum(rt120[dn_mask] ** 2))
        if denom > 1e-12:
            down_beta = round(float(np.sum(rt120[dn_mask] * rc120[dn_mask]) / denom), 2)

    beta_flag: Literal["跌多涨少", "弹性均衡", "涨多跌少"] = "弹性均衡"
    if up_beta is not None and down_beta is not None:
        if down_beta - up_beta >= 0.20 and down_beta > up_beta * 1.15:
            beta_flag = "跌多涨少"
        elif up_beta - down_beta >= 0.20 and up_beta > down_beta * 1.15:
            beta_flag = "涨多跌少"

    return {
        "overlap_days": int(len(merged)),
        "corr60": round(corr60, 3),
        "corr120": round(corr120, 3),
        "up_beta": up_beta,
        "down_beta": down_beta,
        "beta_flag": beta_flag,
    }


def _avg_amount_20d_yi(df: pd.DataFrame) -> float:
    """Compute 20-day average daily turnover amount in 亿元 (fallback to close*vol*100 if amount missing)."""
    if df is None or df.empty:
        return 0.0
    tail = df.tail(20)
    if "amount" in tail.columns:
        amt_s = tail["amount"].astype(float)
        if float((amt_s > 0).mean()) >= 0.5:
            return round(float(amt_s.mean()) / 1e8, 2)
    # Fallback estimate from close * volume (volume is in 手 = 100 shares)
    est = tail["close"].astype(float) * tail["volume"].astype(float) * 100.0
    return round(float(est.mean()) / 1e8, 2)


def build_substitutes(
    client: AShareDataClient,
    ticker: str,
    as_of_date: str | None = None,
    limit: int = 12,
    sort_by: Literal["corr120", "min_lot_cost", "risk_reward"] = "corr120",
    only_cheaper: bool = False,
    min_corr: float = 0.65,
    min_avg_amount_20d_yi: float = 1.0,
    max_candidates_scan: int = 40,
) -> SubstitutesResponse:
    """Build correlated substitute candidates for `ticker` without touching account capital."""
    cutoff = parse_as_of_date(as_of_date)
    code, resolved_name = client.resolve_ticker(ticker)
    warnings: list[str] = []

    target_qfq, _ = client.fetch_daily_kline(code=code, as_of_date=cutoff, years=2, adjust="qfq")
    target_hfq, _ = client.fetch_daily_kline(code=code, as_of_date=cutoff, years=2, adjust="hfq")
    if target_qfq.empty or target_hfq.empty or len(target_hfq) < 121:
        raise ValueError(f"未能获取到 {code} ({resolved_name}) 截至 {cutoff} 的足够后复权历史数据（需至少 121 个交易日）。")

    actual_date = str(target_qfq.iloc[-1]["date"])[:10]
    target_price = round(float(target_qfq.iloc[-1]["close"]), 2)
    target_asset: Literal["stock", "etf"] = "etf" if _is_sector_etf_code(code) else "stock"
    t_min_lot, t_step_lot = lot_rules_for_code(code, target_asset)
    t_lot_cost = round(target_price * t_min_lot, 2)

    weather: MarketWeather = build_market_weather(client, as_of_date=cutoff)

    # 1. Gather candidate pool: Eastmoney industry boards ∪ precise concept boards ∪ matching sector ETFs
    ind_boards, con_boards = client.fetch_stock_boards(code)
    industry_names = [b["name"] for b in ind_boards]
    concept_names = [b["name"] for b in con_boards]

    # Map candidate code -> {"code", "name", "asset_type", "sources", "amount_yi", "board_hits"}
    pool_map: dict[str, dict[str, Any]] = {}

    def _register(cand_code: str, cand_name: str, asset_type: Literal["stock", "etf"], source_label: str, amt_yi: float) -> None:
        if cand_code == code:
            return
        if asset_type == "stock":
            if not is_a_share_stock_code(cand_code) or is_st_stock(cand_name):
                return
        if amt_yi < 0.4:
            return
        if cand_code not in pool_map:
            pool_map[cand_code] = {
                "code": cand_code,
                "name": cand_name,
                "asset_type": asset_type,
                "sources": [source_label],
                "amount_yi": amt_yi,
                "board_hits": 1,
            }
        else:
            if source_label not in pool_map[cand_code]["sources"]:
                pool_map[cand_code]["sources"].append(source_label)
            pool_map[cand_code]["board_hits"] += 1
            pool_map[cand_code]["amount_yi"] = max(pool_map[cand_code]["amount_yi"], amt_yi)

    # Prioritize sub-industry boards (rank 2 & 3 first, then rank 1)
    ordered_ind = ind_boards[1:] + ind_boards[:1] if len(ind_boards) >= 2 else ind_boards
    for b in ordered_ind[:2]:
        for m in client.fetch_board_members_lite(b["code"], limit=80):
            _register(m["code"], m["name"], "stock", f"行业:{b['name']}", float(m.get("amount_yi") or 0.0))

    # Precise concept boards (up to 6)
    for b in con_boards[:6]:
        for m in client.fetch_board_members_lite(b["code"], limit=80):
            _register(m["code"], m["name"], "stock", f"概念:{b['name']}", float(m.get("amount_yi") or 0.0))

    # Matching liquid A-share sector ETFs
    etf_list = client.fetch_liquid_sector_etfs(max_pages=3)
    for etf, src_label in match_sector_etfs(industry_names, concept_names, etf_list, max_matches=8):
        _register(etf["code"], etf["name"], "etf", src_label, float(etf.get("amount_yi") or 0.0))

    if not pool_map:
        warnings.append("未能拉取到所属行业/概念成分股或行业ETF，候选池为空")

    # Rank candidates for K-line scanning: ETFs first, then multi-board overlaps & highest liquidity
    all_cands = list(pool_map.values())
    all_cands.sort(
        key=lambda x: (
            1 if x["asset_type"] == "etf" else 0,
            x["board_hits"],
            x["amount_yi"],
        ),
        reverse=True,
    )
    to_scan = all_cands[:max_candidates_scan]

    # 2. Evaluate correlation + liquidity + full deterministic risk engine in parallel
    def _eval_one(meta: dict[str, Any]) -> SubstituteCandidate | None:
        c_code = meta["code"]
        c_name = meta["name"]
        a_type: Literal["stock", "etf"] = meta["asset_type"]
        try:
            c_hfq, _ = client.fetch_daily_kline(code=c_code, as_of_date=cutoff, years=2, adjust="hfq")
            if c_hfq is None or len(c_hfq) < 121:
                return None

            avg_amt_20d = _avg_amount_20d_yi(c_hfq)
            if avg_amt_20d < min_avg_amount_20d_yi:
                return None

            stats = compute_corr_and_asymmetric_beta(target_hfq, c_hfq, min_overlap=120)
            if stats is None:
                return None
            if stats["corr60"] < min_corr or stats["corr120"] < min_corr:
                return None

            # Fetch 3y qfq K-line for full CYQ + warning_engine evaluation
            c_qfq, est_turn = client.fetch_daily_kline(code=c_code, as_of_date=cutoff, years=3, adjust="qfq")
            if c_qfq is None or len(c_qfq) < 60:
                return None

            c_price = round(float(c_qfq.iloc[-1]["close"]), 3 if a_type == "etf" else 2)
            c_chg = round(float(c_qfq.iloc[-1].get("pct_chg", 0.0)), 2)
            min_lot, step_lot = lot_rules_for_code(c_code, a_type)
            lot_cost = round(c_price * min_lot, 2)
            if only_cheaper and lot_cost >= t_lot_cost:
                return None

            # Verify exact date alignment before running hfq pattern check inside warning_engine
            qfq_last = str(c_qfq.iloc[-1]["date"])[:10]
            hfq_last = str(c_hfq.iloc[-1]["date"])[:10]
            pat_df = c_hfq if qfq_last == hfq_last else None
            pat_unavail = None if pat_df is not None else "后复权数据不可用，本次不做形态判定"

            cyq_map = compute_multi_timeframe_cyq(c_qfq, turnover_estimated=est_turn)
            risk = evaluate_risk_dashboard(
                df=c_qfq,
                market_weather=weather,
                cyq_map=cyq_map,
                extras=StockExtras(),
                code=c_code,
                pattern_df=pat_df,
                pattern_df_unavailable_reason=pat_unavail,
            )

            b_name, b_lim = asset_board_info(c_code, c_name, a_type)
            rr = risk.risk_reward
            ps = risk.position_sizing
            return SubstituteCandidate(
                code=c_code,
                name=c_name,
                asset_type=a_type,
                board_name=b_name,
                board_limit_pct=b_lim,
                sources=meta["sources"][:4],
                price=c_price,
                change_pct=c_chg,
                avg_amount_20d_yi=avg_amt_20d,
                min_lot_shares=min_lot,
                lot_step_shares=step_lot,
                min_lot_cost_yuan=lot_cost,
                overlap_days=stats["overlap_days"],
                corr60=stats["corr60"],
                corr120=stats["corr120"],
                up_beta=stats["up_beta"],
                down_beta=stats["down_beta"],
                beta_flag=stats["beta_flag"],
                stop_price=rr.stop_price if rr else risk.invalidation_price,
                target_1=rr.target_1 if rr else None,
                upside_pct=rr.upside_pct if rr else None,
                downside_pct=rr.downside_pct if rr else None,
                risk_reward_ratio=rr.risk_reward_ratio if rr else None,
                max_position_pct=ps.max_position_pct if ps else None,
                structure_verdict=risk.pullback_vs_breakdown.verdict,
                structure_label=risk.pullback_vs_breakdown.verdict_label,
                overall_light=risk.overall_light,
            )
        except Exception as exc:
            logger.debug("Substitute eval skipped for %s: %s", c_code, exc)
            return None

    passed: list[SubstituteCandidate] = []
    if to_scan:
        with ThreadPoolExecutor(max_workers=min(8, len(to_scan))) as pool:
            futs = [pool.submit(_eval_one, meta) for meta in to_scan]
            for fut in as_completed(futs):
                item = fut.result()
                if item is not None:
                    passed.append(item)

    if sort_by == "min_lot_cost":
        passed.sort(key=lambda x: (x.min_lot_cost_yuan, -x.corr120))
    elif sort_by == "risk_reward":
        passed.sort(
            key=lambda x: (
                x.risk_reward_ratio if x.risk_reward_ratio is not None else -1.0,
                x.corr120,
            ),
            reverse=True,
        )
    else:
        passed.sort(key=lambda x: (x.corr120, x.corr60), reverse=True)

    return SubstitutesResponse(
        code=code,
        name=resolved_name,
        as_of_date=actual_date,
        target_price=target_price,
        target_min_lot_shares=t_min_lot,
        target_lot_step_shares=t_step_lot,
        target_min_lot_cost_yuan=t_lot_cost,
        industry_boards=industry_names,
        concept_boards=concept_names[:8],
        candidates_scanned=len(to_scan),
        candidates_passed=len(passed),
        min_corr_threshold=min_corr,
        min_avg_amount_20d_yi=min_avg_amount_20d_yi,
        items=passed[:limit],
        data_warnings=warnings,
    )
