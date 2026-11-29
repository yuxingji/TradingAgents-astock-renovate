"""Capital Flow Radar engine (v0.2 Batch 3).

Strict design boundaries:
1. Broad-based ETF share-count changes (`510300 / 510310 / 159919 / 510050` + A50 ETFs)
   are the primary proxy for institutional / national-team support buying, using verified
   official exchange share counts (SSE daily historical API + SZSE latest snapshot).
2. Heavyweight index constituents (`沪深300` / `上证50`) are ranked strictly in `/api/radar`
   and NEVER mixed with high-volatility speculative stocks.
3. Speculative / high-volatility movers ("妖股" / Dragon-Tiger + high-turnover) live in
   their own separate endpoint (`/api/radar/speculative`) with explicit risk warnings.
4. Late-session 30-minute volume expansion (`尾盘温和放量`) is ALWAYS flagged
   `validated=False` / `"未经历史验证"` because Tencent 5-minute data only covers a few
   weeks and cannot be validated through the 5-year Batch 1 backtest engine.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import logging
from typing import Any, Literal

from renovate.config import MARKET_TZ, market_today
from renovate.data.client import AShareDataClient
from renovate.data.models import (
    BroadEtfFlowItem,
    EtfFlowSummary,
    EtfShareHistoryPoint,
    FundFlowRadarResponse,
    HeavyweightFlowItem,
    LateSessionVolumeSignal,
    SpeculativeRadarResponse,
    SpeculativeStockItem,
)

logger = logging.getLogger(__name__)

# Curated core broad-based & A50 ETFs: (code, display_name, exchange, index_tracked)
BROAD_ETFS: tuple[tuple[str, str, Literal["SH", "SZ"], str], ...] = (
    ("510300", "沪深300ETF华泰柏瑞", "SH", "沪深300"),
    ("510310", "沪深300ETF易方达", "SH", "沪深300"),
    ("159919", "沪深300ETF嘉实", "SZ", "沪深300"),
    ("510050", "上证50ETF华夏", "SH", "上证50"),
    ("560050", "中国A50ETF汇添富", "SH", "MSCI中国A50"),
    ("563000", "中国A50ETF易方达", "SH", "中证A50"),
    ("159591", "A50ETF富国", "SZ", "中证A50"),
)

_BOARD_CSI300 = "b:BK0500"
_BOARD_SSE50 = "b:BK0611"


def _board_label_and_limit(code: str) -> tuple[str, int]:
    c = str(code or "").strip()
    if c.startswith(("688", "689")):
        return "科创板", 20
    if c.startswith(("300", "301")):
        return "创业板", 20
    if c.startswith(("8", "4", "92")):
        return "北交所", 30
    return "主板", 10


# ---------------------------------------------------------------------------
# Pure analytical helpers (100% unit-testable without network)
# ---------------------------------------------------------------------------


def compute_late_session_volume(bars: list[dict[str, Any]]) -> LateSessionVolumeSignal:
    """Compute last-30m (14:35–15:00) volume share & relative expansion from 5m bars.

    ALWAYS returns `validated=False` and `validation_label="未经历史验证"`.
    """
    if not bars:
        return LateSessionVolumeSignal()

    by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in bars:
        d = str(b.get("date") or "")[:10]
        hhmm = str(b.get("hhmm") or "").strip()
        if d and len(hhmm) == 4:
            by_day[d].append(b)

    # Keep only reasonably complete trading sessions (>= 36 of 48 five-minute bars)
    full_days: list[tuple[str, float, float, float | None]] = []
    for d in sorted(by_day.keys()):
        day_bars = sorted(by_day[d], key=lambda x: str(x["hhmm"]))
        if len(day_bars) < 36:
            continue
        total_vol = sum(max(0.0, float(x.get("volume") or 0.0)) for x in day_bars)
        late_bars = [x for x in day_bars if str(x["hhmm"]) > "1430"]
        late_vol = sum(max(0.0, float(x.get("volume") or 0.0)) for x in late_bars)
        late_chg: float | None = None
        if late_bars:
            o0 = float(late_bars[0].get("open") or 0.0)
            c1 = float(late_bars[-1].get("close") or 0.0)
            if o0 > 0 and c1 > 0:
                late_chg = round((c1 / o0 - 1.0) * 100.0, 2)
        if total_vol > 0:
            full_days.append((d, total_vol, late_vol, late_chg))

    if not full_days:
        return LateSessionVolumeSignal()

    latest_date, latest_total, latest_late, latest_chg = full_days[-1]
    share_pct = round((latest_late / latest_total) * 100.0, 1)

    prior = full_days[:-1]
    ratio: float | None = None
    if prior:
        prior_avg_late = sum(x[2] for x in prior) / len(prior)
        if prior_avg_late > 0:
            ratio = round(latest_late / prior_avg_late, 2)

    is_mild = (
        ratio is not None
        and 1.2 <= ratio <= 2.5
        and share_pct >= 14.0
    )
    return LateSessionVolumeSignal(
        trade_date=latest_date,
        late_30m_vol_share_pct=share_pct,
        late_30m_vol_ratio=ratio,
        late_30m_price_change_pct=latest_chg,
        lookback_days=len(prior),
        is_mild_expansion=is_mild,
        validated=False,
        validation_label="未经历史验证",
    )


def build_etf_flow_item_from_history(
    code: str,
    name: str,
    exchange: Literal["SH", "SZ"],
    index_tracked: str,
    history_pairs: list[tuple[str, float]],
    quote: dict[str, Any] | None = None,
    data_source: str = "",
    data_note: str | None = None,
) -> BroadEtfFlowItem:
    """Pure builder turning sorted `(date, shares_yi)` history + quote into `BroadEtfFlowItem`."""
    q = quote or {}
    price = q.get("price")
    pts = [EtfShareHistoryPoint(date=d, shares_yi=round(float(v), 4)) for d, v in sorted(history_pairs)]

    stat_date = pts[-1].date if pts else None
    shares_yi = round(pts[-1].shares_yi, 2) if pts else None
    aum_yi = round(shares_yi * float(price), 1) if (shares_yi is not None and price) else None

    chg_1d: float | None = None
    chg_5d: float | None = None
    if len(pts) >= 2:
        chg_1d = round(pts[-1].shares_yi - pts[-2].shares_yi, 2)
    if len(pts) >= 6:
        # 5-trading-day cumulative change: T minus T-5
        chg_5d = round(pts[-1].shares_yi - pts[-6].shares_yi, 2)
    elif len(pts) >= 2 and exchange == "SH":
        # Fallback if fewer than 6 dates available
        chg_5d = round(pts[-1].shares_yi - pts[0].shares_yi, 2)

    est_1d = round(chg_1d * float(price), 2) if (chg_1d is not None and price) else None
    est_5d = round(chg_5d * float(price), 2) if (chg_5d is not None and price) else None

    return BroadEtfFlowItem(
        code=code,
        name=q.get("name") or name,
        exchange=exchange,
        index_tracked=index_tracked,
        stat_date=stat_date,
        price=round(float(price), 3) if price else None,
        change_pct=q.get("change_pct"),
        amount_yi=q.get("amount_yi"),
        shares_yi=shares_yi,
        aum_yi=aum_yi,
        share_change_1d_yi=chg_1d,
        share_change_5d_yi=chg_5d,
        est_net_flow_1d_yi=est_1d,
        est_net_flow_5d_yi=est_5d,
        main_net_inflow_1d_yi=q.get("main_net_inflow_1d_yi"),
        history=pts[-6:],
        data_source=data_source,
        data_note=data_note,
    )


def summarize_etf_flows(items: list[BroadEtfFlowItem]) -> EtfFlowSummary:
    """Aggregate individual broad-based ETF items into `EtfFlowSummary`."""
    dates = [it.stat_date for it in items if it.stat_date]
    as_of = max(dates) if dates else None

    c1 = [it.share_change_1d_yi for it in items if it.share_change_1d_yi is not None]
    c5 = [it.share_change_5d_yi for it in items if it.share_change_5d_yi is not None]
    f1 = [it.est_net_flow_1d_yi for it in items if it.est_net_flow_1d_yi is not None]
    f5 = [it.est_net_flow_5d_yi for it in items if it.est_net_flow_5d_yi is not None]

    return EtfFlowSummary(
        as_of_date=as_of,
        etfs=items,
        total_share_change_1d_yi=round(sum(c1), 2) if c1 else None,
        total_share_change_5d_yi=round(sum(c5), 2) if c5 else None,
        total_est_net_flow_1d_yi=round(sum(f1), 2) if f1 else None,
        total_est_net_flow_5d_yi=round(sum(f5), 2) if f5 else None,
        covered_1d_count=len(c1),
        covered_5d_count=len(c5),
    )


def rank_heavyweight_flows(
    csi300_rows: list[dict[str, Any]],
    sse50_rows: list[dict[str, Any]],
    universe: Literal["csi300", "sse50", "all"] = "csi300",
    sort_by: Literal["net_inflow_5d", "net_inflow_1d", "inflow_ratio_5d", "quiet_accumulation"] = "net_inflow_5d",
    limit: int = 20,
) -> tuple[int, list[HeavyweightFlowItem]]:
    """Merge CSI300 & SSE50 fund-flow rows, tag quiet-consolidation proxies, and rank."""
    sse50_codes = {r["code"] for r in sse50_rows}
    csi300_codes = {r["code"] for r in csi300_rows}

    merged: dict[str, dict[str, Any]] = {}
    if universe in ("csi300", "all"):
        for r in csi300_rows:
            merged[r["code"]] = r
    if universe in ("sse50", "all"):
        for r in sse50_rows:
            merged.setdefault(r["code"], r)

    items: list[HeavyweightFlowItem] = []
    for code, r in merged.items():
        b_name, b_lim = _board_label_and_limit(code)
        univs: list[str] = []
        if code in csi300_codes:
            univs.append("沪深300")
        if code in sse50_codes:
            univs.append("上证50")

        chg = float(r.get("change_pct") or 0.0)
        vol_ratio = float(r.get("volume_ratio") or 1.0)
        inflow_5d = r.get("main_net_inflow_5d_yi")
        # Objective proxy for "温和放量震荡未大涨" (NOT a verified buy signal)
        is_quiet = (
            -3.5 <= chg <= 4.5
            and 1.05 <= vol_ratio <= 2.8
            and inflow_5d is not None
            and float(inflow_5d) > 0.0
        )

        items.append(
            HeavyweightFlowItem(
                code=code,
                name=str(r.get("name") or code),
                board_name=b_name,
                board_limit_pct=b_lim,
                universes=univs,
                price=float(r.get("price") or 0.0),
                change_pct=chg,
                amount_yi=float(r.get("amount_yi") or 0.0),
                turnover_pct=float(r.get("turnover_pct") or 0.0),
                volume_ratio=vol_ratio,
                float_mcap_yi=float(r.get("float_mcap_yi") or 0.0),
                main_net_inflow_1d_yi=r.get("main_net_inflow_1d_yi"),
                main_inflow_ratio_1d_pct=r.get("main_inflow_ratio_1d_pct"),
                main_net_inflow_5d_yi=inflow_5d,
                main_inflow_ratio_5d_pct=r.get("main_inflow_ratio_5d_pct"),
                is_quiet_consolidation=is_quiet,
            )
        )

    total_scanned = len(items)
    if sort_by == "net_inflow_1d":
        items.sort(key=lambda x: x.main_net_inflow_1d_yi if x.main_net_inflow_1d_yi is not None else -1e9, reverse=True)
    elif sort_by == "inflow_ratio_5d":
        items.sort(key=lambda x: x.main_inflow_ratio_5d_pct if x.main_inflow_ratio_5d_pct is not None else -1e9, reverse=True)
    elif sort_by == "quiet_accumulation":
        quiet_only = [x for x in items if x.is_quiet_consolidation]
        pool = quiet_only if quiet_only else items
        pool.sort(key=lambda x: x.main_net_inflow_5d_yi if x.main_net_inflow_5d_yi is not None else -1e9, reverse=True)
        items = pool
    else:
        items.sort(key=lambda x: x.main_net_inflow_5d_yi if x.main_net_inflow_5d_yi is not None else -1e9, reverse=True)

    return total_scanned, items[:limit]


# ---------------------------------------------------------------------------
# Live orchestrators (fetch + cache + parallel 5m enrichment)
# ---------------------------------------------------------------------------


def _fetch_recent_sse_trading_days(
    client: AShareDataClient,
    needed_days: int = 6,
    max_calendar_lookback: int = 16,
) -> dict[str, list[tuple[str, float]]]:
    """Fetch recent `needed_days` trading days of official SSE ETF share snapshots."""
    today = market_today()
    sh_codes = {c for c, _, ex, _ in BROAD_ETFS if ex == "SH"}
    history_by_code: dict[str, list[tuple[str, float]]] = {c: [] for c in sh_codes}

    found_dates = 0
    for offset in range(max_calendar_lookback):
        dt = today - timedelta(days=offset)
        if dt.weekday() >= 5:  # Skip Saturday/Sunday
            continue
        dt_str = dt.strftime("%Y-%m-%d")
        day_map = client.fetch_sse_etf_shares_by_date(dt_str)
        if not day_map:
            continue
        found_dates += 1
        for code in sh_codes:
            if code in day_map:
                actual_dt, shares_yi = day_map[code]
                history_by_code[code].append((actual_dt, shares_yi))
        if found_dates >= needed_days:
            break

    for code in history_by_code:
        history_by_code[code].sort(key=lambda x: x[0])
    return history_by_code


def build_broad_etf_summary(client: AShareDataClient, warnings: list[str]) -> EtfFlowSummary:
    """Fetch official SSE & SZSE ETF share counts + quotes and assemble `EtfFlowSummary`."""
    all_codes = [c for c, _, _, _ in BROAD_ETFS]
    quotes = client.fetch_etf_quotes_and_flows(all_codes)
    if not quotes:
        warnings.append("宽基 ETF 实时行情/成交额暂时不可用，估算申赎金额将留空")

    sh_hist = _fetch_recent_sse_trading_days(client, needed_days=6)
    items: list[BroadEtfFlowItem] = []

    for code, default_name, exchange, idx_name in BROAD_ETFS:
        q = quotes.get(code)
        if exchange == "SH":
            hist_pairs = sh_hist.get(code) or []
            note = None if len(hist_pairs) >= 2 else "上交所历史份额数据暂缺"
            items.append(
                build_etf_flow_item_from_history(
                    code=code,
                    name=default_name,
                    exchange="SH",
                    index_tracked=idx_name,
                    history_pairs=hist_pairs,
                    quote=q,
                    data_source="上交所官方每日ETF份额(TOT_VOL/万份)",
                    data_note=note,
                )
            )
        else:
            _, _, sz_hist = client.fetch_szse_etf_share_latest(code)
            note = (
                None
                if len(sz_hist) >= 6
                else "深交所1945接口仅公开最新交易日份额，日度/5日变动随本地每日快照累积"
            )
            items.append(
                build_etf_flow_item_from_history(
                    code=code,
                    name=default_name,
                    exchange="SZ",
                    index_tracked=idx_name,
                    history_pairs=sz_hist,
                    quote=q,
                    data_source="深交所官方ETF列表(CATALOGID=1945/万份)",
                    data_note=note,
                )
            )

    return summarize_etf_flows(items)


def _attach_late_session_signals(
    client: AShareDataClient,
    codes: list[str],
    max_workers: int = 6,
) -> dict[str, LateSessionVolumeSignal]:
    """Fetch 5-minute intraday bars in parallel and compute unvalidated late-30m signals."""
    if not codes:
        return {}
    out: dict[str, LateSessionVolumeSignal] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(codes))) as pool:
        futs = {pool.submit(client.fetch_intraday_m5_bars, code, 240): code for code in codes}
        for fut in as_completed(futs):
            code = futs[fut]
            try:
                bars = fut.result()
                out[code] = compute_late_session_volume(bars)
            except Exception:
                out[code] = LateSessionVolumeSignal()
    return out


def build_fund_flow_radar(
    client: AShareDataClient,
    universe: Literal["csi300", "sse50", "all"] = "csi300",
    sort_by: Literal["net_inflow_5d", "net_inflow_1d", "inflow_ratio_5d", "quiet_accumulation"] = "net_inflow_5d",
    limit: int = 20,
    include_late_volume: bool = True,
) -> FundFlowRadarResponse:
    """Build `/api/radar` response: Broad ETF shares + CSI300/SSE50 fund-flow ranking."""
    warnings: list[str] = []
    etf_summary = build_broad_etf_summary(client, warnings)

    csi300_rows = client.fetch_board_fund_flows(_BOARD_CSI300, max_pages=4)
    sse50_rows = client.fetch_board_fund_flows(_BOARD_SSE50, max_pages=1)
    if not csi300_rows and universe in ("csi300", "all"):
        warnings.append("沪深300成分股资金流排行暂时不可用")
    if not sse50_rows and universe in ("sse50", "all"):
        warnings.append("上证50成分股资金流排行暂时不可用")

    total_scanned, ranked = rank_heavyweight_flows(
        csi300_rows=csi300_rows,
        sse50_rows=sse50_rows,
        universe=universe,
        sort_by=sort_by,
        limit=limit,
    )

    if include_late_volume and ranked:
        # Enrich top 15 ranked stocks with Tencent 5m late-session volume metrics (validated=False)
        top_codes = [it.code for it in ranked[: min(15, len(ranked))]]
        late_map = _attach_late_session_signals(client, top_codes)
        for it in ranked:
            if it.code in late_map:
                it.late_session = late_map[it.code]

    return FundFlowRadarResponse(
        generated_at=datetime.now(MARKET_TZ).strftime("%Y-%m-%d %H:%M:%S %z"),
        universe=universe,
        sort_by=sort_by,
        etf_summary=etf_summary,
        heavyweight_total_scanned=total_scanned,
        heavyweight_flows=ranked,
        late_volume_validated=False,
        data_warnings=warnings,
    )


def build_speculative_radar(
    client: AShareDataClient,
    limit: int = 20,
    exclude_heavyweights: bool = True,
    include_late_volume: bool = False,
) -> SpeculativeRadarResponse:
    """Build `/api/radar/speculative` response: isolated high-volatility / dragon-tiger movers."""
    warnings: list[str] = []

    heavy_codes: set[str] = set()
    if exclude_heavyweights:
        heavy_codes.update(c for c, _ in client.fetch_csi300_constituents())
        heavy_codes.update(r["code"] for r in client.fetch_board_fund_flows(_BOARD_SSE50, max_pages=1))

    lhb_date, lhb_rows = client.fetch_latest_dragon_tiger(limit=80)
    movers = client.fetch_high_turnover_movers(limit=60)
    if not lhb_rows:
        warnings.append("最新龙虎榜数据暂时不可用")
    if not movers:
        warnings.append("高换手异动列表暂时不可用")

    mover_by_code = {r["code"]: r for r in movers}
    lhb_by_code = {r["code"]: r for r in lhb_rows}

    candidate_codes: list[str] = []
    for r in lhb_rows:
        if r["code"] not in heavy_codes:
            candidate_codes.append(r["code"])
    for r in movers:
        c = r["code"]
        if c in heavy_codes or c in lhb_by_code:
            continue
        if float(r.get("turnover_pct") or 0.0) >= 12.0 and abs(float(r.get("change_pct") or 0.0)) >= 6.0:
            candidate_codes.append(c)

    # Deduplicate preserving priority (Dragon-Tiger first, then high turnover)
    seen: set[str] = set()
    ordered_codes = []
    for c in candidate_codes:
        if c not in seen:
            seen.add(c)
            ordered_codes.append(c)

    items: list[SpeculativeStockItem] = []
    for code in ordered_codes:
        lhb = lhb_by_code.get(code)
        mv = mover_by_code.get(code)
        b_name, b_lim = _board_label_and_limit(code)

        name = (mv or lhb or {}).get("name") or code
        price = float((mv or {}).get("price") or (lhb or {}).get("close") or 0.0)
        chg = float((mv or {}).get("change_pct") if mv is not None else (lhb or {}).get("change_pct") or 0.0)
        turn = float((mv or {}).get("turnover_pct") if mv is not None else (lhb or {}).get("turnover_pct") or 0.0)
        amt_yi = float((mv or {}).get("amount_yi") or 0.0)

        risk_tags: list[str] = []
        if lhb is not None:
            risk_tags.append("龙虎榜")
        if turn >= 20.0:
            risk_tags.append("超高换手")
        elif turn >= 12.0:
            risk_tags.append("高换手")
        if b_lim >= 20:
            risk_tags.append(f"±{b_lim}%高弹性")
        if abs(chg) >= 9.5:
            risk_tags.append("大幅涨跌停波动")

        items.append(
            SpeculativeStockItem(
                code=code,
                name=str(name),
                board_name=b_name,
                board_limit_pct=b_lim,
                price=round(price, 2),
                change_pct=round(chg, 2),
                amount_yi=round(amt_yi, 2),
                turnover_pct=round(turn, 2),
                volume_ratio=(mv or {}).get("volume_ratio"),
                float_mcap_yi=(mv or {}).get("float_mcap_yi"),
                main_net_inflow_1d_yi=(mv or {}).get("main_net_inflow_1d_yi"),
                main_net_inflow_5d_yi=(mv or {}).get("main_net_inflow_5d_yi"),
                on_dragon_tiger=lhb is not None,
                lhb_trade_date=(lhb or {}).get("trade_date"),
                lhb_net_buy_yi=(lhb or {}).get("lhb_net_buy_yi"),
                lhb_reason=(lhb or {}).get("reason"),
                risk_tags=risk_tags,
            )
        )

    # Sort: Dragon-Tiger by net buy desc first, then remaining high-turnover movers by turnover desc
    items.sort(
        key=lambda x: (
            1 if x.on_dragon_tiger else 0,
            x.lhb_net_buy_yi if x.lhb_net_buy_yi is not None else -1e9,
            x.turnover_pct,
        ),
        reverse=True,
    )
    final_items = items[:limit]

    if include_late_volume and final_items:
        late_map = _attach_late_session_signals(client, [it.code for it in final_items[:10]])
        for it in final_items:
            if it.code in late_map:
                it.late_session = late_map[it.code]

    return SpeculativeRadarResponse(
        generated_at=datetime.now(MARKET_TZ).strftime("%Y-%m-%d %H:%M:%S %z"),
        lhb_latest_date=lhb_date,
        items=final_items,
        data_warnings=warnings,
    )
