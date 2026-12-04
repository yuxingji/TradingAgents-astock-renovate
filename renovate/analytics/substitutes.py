"""Correlated lower-cost substitute finder (v0.3 Batch 5.5).

Strict design invariants:
1. NEVER receives, computes, or logs user account capital (lot affordability math runs
   entirely in the browser using `min_lot_shares`, `lot_step_shares`, `price`, `stop`,
   and `max_position_pct`).
2. Candidate pool = Eastmoney industry boards ∪ ALL precise concept boards ∪ matching
   A-share sector ETFs, each labeled with its exact source(s). NEVER pre-filters by
   today's intraday turnover (which breaks right after 9:30 open); relies strictly on
   historical 20-day average daily turnover >= 1.0 亿元 from native `amount` (never hfq close * vol).
3. Separate scan budgets for stocks and ETFs so ETFs never crowd out stocks. Passing ETFs
   are deduplicated when pairwise 120d hfq return correlation >= 0.97 (keeping the highest
   20d avg turnover), and capped at top 3 by `corr120`.
4. Excludes ST stocks and enforces hard `hfq` correlation filter: BOTH `corr60 >= 0.65`
   AND `corr120 >= 0.65`.
5. Computes conditional upside/downside beta (`up_beta` / `down_beta`) separately on
   target up days and target down days, flagging asymmetric laggards as `"跌多涨少"`.
6. Runs the exact same deterministic CYQ + risk engine (`warning_engine`) on every
   passing candidate; reports `candidates_failed` explicitly in `data_warnings`.
7. Caches full unfiltered result by `(code, as_of_date)` with market-aware TTL
   (10 min intraday, until next trading day 09:15 after close/weekends, 24h historical).
8. NEVER emits "推荐" wording or fabricated win rates.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import logging
import re
from typing import Any, Literal

import numpy as np
import pandas as pd

from renovate.analytics.cyq import compute_multi_timeframe_cyq
from renovate.analytics.market_weather import build_market_weather
from renovate.analytics.radar import is_a_share_stock_code, is_st_stock
from renovate.analytics.warning_engine import evaluate_risk_dashboard
from renovate.config import MARKET_TZ
from renovate.data.client import AShareDataClient, is_historical_date, parse_as_of_date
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
            return "ETF", 20
        return "ETF", 10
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


def _compute_cache_ttl(is_hist: bool, now: datetime | None = None) -> int:
    """Compute market-aware cache TTL in seconds.

    - Historical replay: 24h (86400s).
    - Live during A-share trading hours (Mon–Fri 09:15–15:05 Beijing time): 10m (600s).
    - After close or weekend/pre-open: valid until next weekday 09:15 Beijing time.
    """
    if is_hist:
        return 3600 * 24

    cur = now or datetime.now(MARKET_TZ)
    wd = cur.weekday()
    hhmm = cur.hour * 100 + cur.minute
    # Keep 10m TTL through 15:30 so unsettled 15:05-15:30 closing bars are never locked overnight
    if wd < 5 and 915 <= hhmm < 1530:
        return 600

    # Find next weekday 09:15
    target = cur.replace(hour=9, minute=15, second=0, microsecond=0)
    if wd < 5 and hhmm < 915:
        pass  # today 09:15
    else:
        target = target + timedelta(days=1)
        while target.weekday() >= 5:
            target = target + timedelta(days=1)
    secs = int((target - cur).total_seconds())
    return max(600, min(secs, 3600 * 72))


def match_sector_etfs(
    industry_names: list[str],
    concept_names: list[str],
    etf_pool: list[dict[str, Any]],
    max_matches: int = 12,
) -> list[tuple[dict[str, Any], str]]:
    """Match A-share sector ETFs against ALL industry & precise concept names (no intraday amount cutoff)."""
    keywords: list[str] = []
    seen_kw: set[str] = set()

    def _add_kw(kw: str) -> None:
        k = kw.strip()
        if len(k) >= 2 and k not in seen_kw:
            seen_kw.add(k)
            keywords.append(k)

    for raw in industry_names + concept_names:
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
    """Compute 60d/120d Pearson correlations and conditional up/down beta on aligned hfq returns."""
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


def _pairwise_corr120(df_a: pd.DataFrame, df_b: pd.DataFrame) -> float | None:
    """Compute 120d Pearson correlation between two hfq dataframes for ETF deduplication."""
    if df_a is None or df_b is None or len(df_a) < 60 or len(df_b) < 60:
        return None
    a = df_a[["date", "close"]].drop_duplicates(subset=["date"], keep="last").sort_values("date").copy()
    b = df_b[["date", "close"]].drop_duplicates(subset=["date"], keep="last").sort_values("date").copy()
    a["ra"] = a["close"].astype(float).pct_change()
    b["rb"] = b["close"].astype(float).pct_change()
    m = pd.merge(a[["date", "ra"]], b[["date", "rb"]], on="date", how="inner").dropna()
    m = m[np.isfinite(m["ra"]) & np.isfinite(m["rb"])]
    if len(m) < 60:
        return None
    ra = m["ra"].to_numpy(dtype=np.float64)[-120:]
    rb = m["rb"].to_numpy(dtype=np.float64)[-120:]
    if np.std(ra) < 1e-12 or np.std(rb) < 1e-12:
        return None
    val = float(np.corrcoef(ra, rb)[0, 1])
    return val if np.isfinite(val) else None


def deduplicate_sector_etfs(
    etf_items: list[SubstituteCandidate],
    hfq_by_code: dict[str, pd.DataFrame],
    dup_corr_threshold: float = 0.97,
    max_etfs: int = 3,
) -> list[SubstituteCandidate]:
    """Deduplicate near-identical ETFs (pairwise corr >= 0.97 -> keep highest 20d turnover), then cap at top 3 by corr120."""
    if not etf_items:
        return []
    # Sort by 20d avg turnover descending so greedy selection always keeps the most liquid ETF in each cluster
    by_liq = sorted(etf_items, key=lambda x: x.avg_amount_20d_yi, reverse=True)
    kept: list[SubstituteCandidate] = []
    for cand in by_liq:
        df_c = hfq_by_code.get(cand.code)
        is_dup = False
        for existing in kept:
            df_e = hfq_by_code.get(existing.code)
            pc = _pairwise_corr120(df_c, df_e)
            if pc is not None and pc >= dup_corr_threshold:
                is_dup = True
                break
        if not is_dup:
            kept.append(cand)

    # Finally retain at most `max_etfs` ranked by corr120 descending
    kept.sort(key=lambda x: (x.corr120, x.corr60), reverse=True)
    return kept[:max_etfs]


def _avg_amount_20d_yi(df: pd.DataFrame, qfq_df: pd.DataFrame | None = None) -> float:
    """Compute 20-day average daily turnover amount in 亿元 strictly from native `amount` (never hfq close * vol).

    If `df` lacks native `amount` and `qfq_df` is supplied, checks `qfq_df`'s native `amount`
    (or unadjusted/qfq close * vol * 100 as a last resort when qfq close is positive).
    Returns 0.0 when no reliable turnover amount is available so illiquid/unverifiable items fail safely.
    """
    for src in (df, qfq_df):
        if src is None or src.empty or "amount" not in src.columns:
            continue
        tail = src.tail(20)
        amt_s = tail["amount"].astype(float)
        if float((amt_s > 0).mean()) >= 0.5:
            return round(float(amt_s.mean()) / 1e8, 2)

    # Only use qfq (never hfq!) close * volume if native amount was unavailable
    if qfq_df is not None and not qfq_df.empty:
        tail = qfq_df.tail(20)
        closes = tail["close"].astype(float)
        if float((closes > 0).all()):
            est = closes * tail["volume"].astype(float) * 100.0
            return round(float(est.mean()) / 1e8, 2)

    return 0.0


def _apply_view_filters(
    resp: SubstitutesResponse,
    only_cheaper: bool,
    sort_by: Literal["corr120", "min_lot_cost", "risk_reward"],
    limit: int,
) -> SubstitutesResponse:
    items = list(resp.items)
    if only_cheaper:
        items = [x for x in items if x.min_lot_cost_yuan < resp.target_min_lot_cost_yuan]
    if sort_by == "min_lot_cost":
        items.sort(key=lambda x: (x.min_lot_cost_yuan, -x.corr120))
    elif sort_by == "risk_reward":
        items.sort(
            key=lambda x: (
                x.risk_reward_ratio if x.risk_reward_ratio is not None else -1.0,
                x.corr120,
            ),
            reverse=True,
        )
    else:
        items.sort(key=lambda x: (x.corr120, x.corr60), reverse=True)
    return resp.model_copy(update={"items": items[:limit]})


def build_substitutes(
    client: AShareDataClient,
    ticker: str,
    as_of_date: str | None = None,
    limit: int = 12,
    sort_by: Literal["corr120", "min_lot_cost", "risk_reward"] = "corr120",
    only_cheaper: bool = False,
    min_corr: float = 0.65,
    min_avg_amount_20d_yi: float = 1.0,
    max_stock_scan: int = 40,
    max_etf_scan: int = 12,
) -> SubstitutesResponse:
    """Build correlated substitute candidates for `ticker` without touching account capital."""
    cutoff = parse_as_of_date(as_of_date)
    hist = is_historical_date(cutoff)
    code, resolved_name = client.resolve_ticker(ticker)

    # Check market-aware response cache by (code, as_of_date)
    cache_obj = getattr(client, "cache", None)
    cache_key = f"substitutes_v2:{code}:{cutoff if hist else 'latest'}"
    if cache_obj is not None:
        cached = cache_obj.get(cache_key)
        if cached is not None:
            return _apply_view_filters(SubstitutesResponse(**cached), only_cheaper, sort_by, limit)

    warnings: list[str] = []
    if hist:
        warnings.append("候选池为当前成分（行业/概念成分、ST 状态与 ETF 列表），历史复盘存在幸存者偏差")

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

    # 1. Gather candidate pool: industry boards ∪ ALL precise concept boards ∪ matching sector ETFs
    # NO intraday turnover threshold here (otherwise early morning 9:35 drops everything!).
    ind_boards, con_boards = client.fetch_stock_boards(code)
    industry_names = [b["name"] for b in ind_boards]
    concept_names = [b["name"] for b in con_boards]

    stock_pool: dict[str, dict[str, Any]] = {}
    etf_pool_map: dict[str, dict[str, Any]] = {}

    def _register(
        cand_code: str,
        cand_name: str,
        asset_type: Literal["stock", "etf"],
        source_label: str,
        amt_yi: float,
    ) -> None:
        if cand_code == code:
            return
        if asset_type == "stock":
            if not is_a_share_stock_code(cand_code) or is_st_stock(cand_name):
                return
            target_map = stock_pool
        else:
            target_map = etf_pool_map

        if cand_code not in target_map:
            target_map[cand_code] = {
                "code": cand_code,
                "name": cand_name,
                "asset_type": asset_type,
                "sources": [source_label],
                "amount_yi": amt_yi,
                "board_hits": 1,
            }
        else:
            if source_label not in target_map[cand_code]["sources"]:
                target_map[cand_code]["sources"].append(source_label)
            target_map[cand_code]["board_hits"] += 1
            target_map[cand_code]["amount_yi"] = max(target_map[cand_code]["amount_yi"], amt_yi)

    # Industry boards (prioritize sub-industry rank 2 & 3 first)
    used_fallback_sources: set[str] = set()
    ordered_ind = ind_boards[1:] + ind_boards[:1] if len(ind_boards) >= 2 else ind_boards
    for b in ordered_ind[:2]:
        for m in client.fetch_board_members_lite(b["code"], limit=60):
            if m.get("source") and m["source"] != "push2":
                used_fallback_sources.add(str(m["source"]))
            _register(m["code"], m["name"], "stock", f"行业:{b['name']}", float(m.get("amount_yi") or 0.0))

    # ALL precise concept boards (do NOT truncate at [:6] — e.g. CPO概念 ranks 7th on 中际旭创!)
    for b in con_boards:
        for m in client.fetch_board_members_lite(b["code"], limit=35):
            if m.get("source") and m["source"] != "push2":
                used_fallback_sources.add(str(m["source"]))
            _register(m["code"], m["name"], "stock", f"概念:{b['name']}", float(m.get("amount_yi") or 0.0))

    # Matching A-share sector ETFs (separate budget so ETFs never displace stocks!)
    etf_list = client.fetch_liquid_sector_etfs(max_pages=4)
    for etf_row in etf_list[:1]:
        if etf_row.get("source") and etf_row["source"] != "push2":
            used_fallback_sources.add(str(etf_row["source"]))
    for etf, src_label in match_sector_etfs(industry_names, concept_names, etf_list, max_matches=max_etf_scan):
        _register(etf["code"], etf["name"], "etf", src_label, float(etf.get("amount_yi") or 0.0))

    upstream_err = getattr(client, "last_push2_clist_error", None)
    upstream_failed = False
    if not stock_pool and not etf_pool_map:
        if upstream_err:
            upstream_failed = True
            warnings.append("行情源 push2 暂不可用（502），平替无法扫描")
        else:
            warnings.append("未能拉取到所属行业/概念成分股或行业ETF，候选池为空")
    elif used_fallback_sources:
        warnings.append("行情源 push2 暂不可用，已自动切换至备用数据源（东财数据中心/新浪/腾讯）完成平替扫描")

    # Separate scan budgets: up to `max_stock_scan` stocks + up to `max_etf_scan` ETFs
    stock_cands = sorted(
        stock_pool.values(),
        key=lambda x: (x["board_hits"], x["amount_yi"]),
        reverse=True,
    )[:max_stock_scan]
    etf_cands = sorted(
        etf_pool_map.values(),
        key=lambda x: x["amount_yi"],
        reverse=True,
    )[:max_etf_scan]
    to_scan = stock_cands + etf_cands

    # 2. Evaluate correlation + 20d avg turnover + full deterministic risk engine in parallel
    def _eval_one(
        meta: dict[str, Any],
    ) -> tuple[Literal["ok", "filtered", "failed"], SubstituteCandidate | None, pd.DataFrame | None]:
        c_code = meta["code"]
        c_name = meta["name"]
        a_type: Literal["stock", "etf"] = meta["asset_type"]
        try:
            c_hfq, _ = client.fetch_daily_kline(code=c_code, as_of_date=cutoff, years=2, adjust="hfq")
            if c_hfq is None or c_hfq.empty:
                return "failed", None, None
            if len(c_hfq) < 121:
                return "filtered", None, None

            # Quick native-amount liquidity check first (if native amount present on hfq)
            avg_amt_20d = _avg_amount_20d_yi(c_hfq)
            if avg_amt_20d > 0 and avg_amt_20d < min_avg_amount_20d_yi:
                return "filtered", None, None

            stats = compute_corr_and_asymmetric_beta(target_hfq, c_hfq, min_overlap=120)
            if stats is None or stats["corr60"] < min_corr or stats["corr120"] < min_corr:
                return "filtered", None, None

            # Fetch 3y qfq K-line for full CYQ + warning_engine + fallback native/qfq turnover verification
            c_qfq, est_turn = client.fetch_daily_kline(code=c_code, as_of_date=cutoff, years=3, adjust="qfq")
            if c_qfq is None or c_qfq.empty:
                return "failed", None, None
            if len(c_qfq) < 60:
                return "filtered", None, None

            if avg_amt_20d <= 0:
                avg_amt_20d = _avg_amount_20d_yi(c_hfq, qfq_df=c_qfq)
            if avg_amt_20d < min_avg_amount_20d_yi:
                return "filtered", None, None

            c_price = round(float(c_qfq.iloc[-1]["close"]), 3 if a_type == "etf" else 2)
            c_chg = round(float(c_qfq.iloc[-1].get("pct_chg", 0.0)), 2)
            min_lot, step_lot = lot_rules_for_code(c_code, a_type)
            lot_cost = round(c_price * min_lot, 2)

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
            cand_item = SubstituteCandidate(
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
            return "ok", cand_item, c_hfq
        except Exception as exc:
            logger.warning("Substitute eval failed for %s: %s", c_code, exc)
            return "failed", None, None

    passed_stocks: list[SubstituteCandidate] = []
    passed_etfs: list[SubstituteCandidate] = []
    etf_hfq_map: dict[str, pd.DataFrame] = {}
    failed_count = 0

    if to_scan:
        with ThreadPoolExecutor(max_workers=min(8, len(to_scan))) as pool:
            futs = [pool.submit(_eval_one, meta) for meta in to_scan]
            for fut in as_completed(futs):
                status, item, df_hfq = fut.result()
                if status == "failed":
                    failed_count += 1
                elif status == "ok" and item is not None:
                    if item.asset_type == "etf":
                        passed_etfs.append(item)
                        if df_hfq is not None:
                            etf_hfq_map[item.code] = df_hfq
                    else:
                        passed_stocks.append(item)

    if failed_count > 0:
        warnings.append(f"{len(to_scan)} 只候选中 {failed_count} 只因行情获取失败未评估")

    # Deduplicate near-identical ETFs (pairwise corr >= 0.97 -> keep highest 20d turnover) and cap at top 3
    dedup_etfs = deduplicate_sector_etfs(passed_etfs, etf_hfq_map, dup_corr_threshold=0.97, max_etfs=3)
    combined = passed_stocks + dedup_etfs
    combined.sort(key=lambda x: (x.corr120, x.corr60), reverse=True)

    full_resp = SubstitutesResponse(
        code=code,
        name=resolved_name,
        as_of_date=actual_date,
        target_price=target_price,
        target_min_lot_shares=t_min_lot,
        target_lot_step_shares=t_step_lot,
        target_min_lot_cost_yuan=t_lot_cost,
        industry_boards=industry_names,
        concept_boards=concept_names,
        candidates_scanned=len(to_scan),
        candidates_passed=len(combined),
        candidates_failed=failed_count,
        min_corr_threshold=min_corr,
        min_avg_amount_20d_yi=min_avg_amount_20d_yi,
        items=combined,
        upstream_failed=upstream_failed,
        upstream_error=str(upstream_err) if upstream_failed else None,
        data_warnings=warnings,
    )

    # Only cache when we actually scanned candidates and not all of them failed
    # (never poison the cache until next morning during a temporary upstream 502 outage)
    if cache_obj is not None and not upstream_failed and len(to_scan) > 0 and failed_count < len(to_scan):
        ttl = _compute_cache_ttl(hist)
        cache_obj.set(cache_key, full_resp.model_dump(), ttl_seconds=ttl)

    return _apply_view_filters(full_resp, only_cheaper, sort_by, limit)
