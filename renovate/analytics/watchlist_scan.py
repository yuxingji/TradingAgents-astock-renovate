"""Watchlist daily batch scan engine (v0.3 Batch 8).

Scans up to 30 user-supplied A-share stock or ETF codes in parallel (max 6 workers),
reusing the deterministic CYQ + `warning_engine` risk dashboard and PIT financial
red-flag rules (`valuation.evaluate_financial_red_flags`, cached daily per code).

Design invariants:
1. Accepts ONLY codes + optional `as_of_date` (zero account capital or holdings).
2. Supports up to 30 deduplicated codes, including A-share stocks and ETFs.
3. Single-stock failure is isolated (`data_ok=False`, `error_reason`) and never aborts
   the remaining watchlist items.
4. Financial red flags are strictly PIT-filtered (`NOTICE_DATE <= as_of_date`), cached
   daily per `(code, as_of_date)`, and strictly `None` for ETFs.
5. Full response uses the exact same market-aware TTL caching policy as `portfolio-risk`
   and `substitutes` (10m intraday, until next weekday 09:15 after close/weekends, 24h
   historical), order-invariant on code set, and never caches total-failure responses.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import re
from typing import Any, Literal

from renovate.analytics.cyq import compute_multi_timeframe_cyq
from renovate.analytics.market_weather import build_market_weather
from renovate.analytics.portfolio_risk import is_etf_code
from renovate.analytics.substitutes import _compute_cache_ttl
from renovate.analytics.valuation import evaluate_financial_red_flags
from renovate.analytics.warning_engine import evaluate_risk_dashboard
from renovate.data.client import (
    AShareDataClient,
    is_historical_date,
    normalize_a_share_code,
    parse_as_of_date,
)
from renovate.data.models import (
    FinancialPeriodItem,
    MarketWeather,
    StockExtras,
    WatchlistScanItem,
    WatchlistScanResponse,
)

logger = logging.getLogger(__name__)

MAX_WATCHLIST_CODES = 30


def parse_watchlist_codes(raw_codes: str | list[str]) -> list[str]:
    """Parse comma/whitespace-separated or list input into 1..30 deduplicated 6-digit A-share/ETF codes."""
    if isinstance(raw_codes, str):
        tokens = [t.strip() for t in re.split(r"[,，;\s]+", raw_codes) if t.strip()]
    else:
        tokens = [str(t).strip() for t in raw_codes if str(t).strip()]

    if not tokens:
        raise ValueError("请提供至少 1 个自选股或 ETF 代码（如 codes=300308,600519,510300）。")

    dedup: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        norm = normalize_a_share_code(tok)
        if norm not in seen:
            seen.add(norm)
            dedup.append(norm)

    if len(dedup) > MAX_WATCHLIST_CODES:
        raise ValueError(f"单次自选股扫描最多支持 {MAX_WATCHLIST_CODES} 个代码（当前提交 {len(dedup)} 个）。")
    return dedup


def _get_fin_red_flag_count(
    client: AShareDataClient,
    code: str,
    cutoff: str,
) -> int | None:
    """Compute PIT financial red-flag count using valuation rules, cached daily per (code, cutoff)."""
    cache_obj = getattr(client, "cache", None)
    cache_key = f"fin_red_flag_cnt_v1:{code}:{cutoff}"
    if cache_obj is not None:
        cached = cache_obj.get(cache_key)
        if cached is not None and "count" in cached:
            val = cached["count"]
            return int(val) if val is not None else None

    lite_fn = getattr(client, "fetch_financial_summary_lite", None)
    try:
        if callable(lite_fn):
            raw_fin = lite_fn(code=code, as_of_date=cutoff, max_periods=8)
        else:
            raw_fin = client.fetch_financial_statements(code=code, as_of_date=cutoff, max_periods=8)
    except Exception as exc:
        logger.info("Watchlist financial red-flag fetch skipped for %s: %s", code, exc)
        return None

    periods: list[FinancialPeriodItem] = []
    for item in raw_fin:
        nd = str(item.get("notice_date") or "")[:10]
        if not nd or nd > cutoff:
            continue
        periods.append(FinancialPeriodItem(**item))
    periods.sort(key=lambda x: x.report_date, reverse=True)

    if not periods:
        return None

    # Only resolve industry name when needed for bank/financial debt/OCF exemption (avoids 30 extra calls)
    industry_name = ""
    lat = periods[0]
    needs_fin_industry_check = (
        (lat.debt_ratio_pct is not None and lat.debt_ratio_pct >= 70.0)
        or (lat.ocf_to_net_profit is not None and lat.ocf_to_net_profit < 0.50)
    )
    if needs_fin_industry_check:
        try:
            ind_boards, _ = client.fetch_stock_boards(code)
            if len(ind_boards) >= 2:
                industry_name = str(ind_boards[1].get("name") or ind_boards[0].get("name") or "").strip()
            elif ind_boards:
                industry_name = str(ind_boards[0].get("name") or "").strip()
        except Exception:
            pass

    flags = evaluate_financial_red_flags(periods, industry_name=industry_name)
    count = len(flags)
    if cache_obj is not None:
        cache_obj.set(cache_key, {"count": count}, ttl_seconds=3600 * 24)
    return count


def _reorder_watchlist_response(
    resp: WatchlistScanResponse,
    target_codes: list[str],
) -> WatchlistScanResponse:
    if resp.codes == target_codes:
        return resp
    by_code = {it.code: it for it in resp.items}
    if any(c not in by_code for c in target_codes) or len(target_codes) != len(resp.items):
        return resp
    return resp.model_copy(
        update={
            "codes": list(target_codes),
            "items": [by_code[c] for c in target_codes],
        }
    )


def build_watchlist_scan(
    client: AShareDataClient,
    raw_codes: str | list[str],
    as_of_date: str | None = None,
) -> WatchlistScanResponse:
    """Batch-scan up to 30 A-share stocks / ETFs for structure, stops, R:R, caps, warnings & fin red flags."""
    codes = parse_watchlist_codes(raw_codes)
    cutoff = parse_as_of_date(as_of_date)
    hist = is_historical_date(cutoff)

    cache_obj = getattr(client, "cache", None)
    sorted_key = ",".join(sorted(codes))
    cache_key = f"watchlist_scan_v1:{sorted_key}:{cutoff if hist else 'latest'}"
    if cache_obj is not None:
        cached = cache_obj.get(cache_key)
        if cached is not None:
            return _reorder_watchlist_response(WatchlistScanResponse(**cached), codes)

    warnings: list[str] = []
    if hist:
        warnings.append("历史复盘模式下仅基于截至该日的前/后复权行情与公告披露日财报扫描")

    upstream_failed = False
    upstream_error: str | None = None
    try:
        weather: MarketWeather = build_market_weather(client, as_of_date=cutoff)
    except Exception as exc:
        logger.warning("Market weather fetch failed during watchlist scan: %s", exc)
        upstream_failed = True
        upstream_error = f"大盘晴雨表获取失败：{exc}"
        warnings.append(f"大盘环境数据暂不可用（{exc}），各标的仍基于个股行情完成扫描")
        weather = MarketWeather(
            as_of_date=cutoff,
            regime="caution",
            regime_label="数据受限",
            veto_active=False,
            veto_banner="",
            is_acute_crash_day=False,
            regime_position_cap_pct=15.0,
        )

    # Batch-resolve display names in 1 single HTTP request via Tencent batch quote when available
    batch_quotes: dict[str, dict[str, Any]] = {}
    batch_fn = getattr(client, "_fetch_tencent_batch_quotes", None)
    if callable(batch_fn):
        try:
            batch_quotes = batch_fn(codes) or {}
        except Exception:
            batch_quotes = {}

    def _scan_one(code: str) -> tuple[WatchlistScanItem, str | None]:
        a_type: Literal["stock", "etf"] = "etf" if is_etf_code(code) else "stock"
        name = str((batch_quotes.get(code) or {}).get("name") or "").strip()
        if not name:
            try:
                _, resolved = client.resolve_ticker(code)
                name = resolved or code
            except Exception:
                name = code

        try:
            df_qfq, est_turn = client.fetch_daily_kline(code=code, as_of_date=cutoff, years=3, adjust="qfq")
            if df_qfq is None or df_qfq.empty or len(df_qfq) < 20:
                reason = f"截至 {cutoff} 前复权历史 K 线不足（需至少 20 个交易日）"
                return (
                    WatchlistScanItem(
                        code=code,
                        name=name,
                        asset_type=a_type,
                        data_ok=False,
                        error_reason=reason,
                    ),
                    None,
                )

            df_hfq = None
            try:
                df_hfq, _ = client.fetch_daily_kline(code=code, as_of_date=cutoff, years=2, adjust="hfq")
            except Exception as hfq_exc:
                logger.warning("Watchlist HFQ kline fetch failed for %s: %s", code, hfq_exc)

            last_bar = df_qfq.iloc[-1]
            qfq_last = str(last_bar["date"])[:10]
            price = round(float(last_bar["close"]), 3 if a_type == "etf" else 2)
            change_pct = round(float(last_bar.get("pct_chg", 0.0)), 2)

            hfq_last = str(df_hfq.iloc[-1]["date"])[:10] if (df_hfq is not None and not df_hfq.empty) else ""
            pat_df = df_hfq if (df_hfq is not None and qfq_last == hfq_last) else None
            pat_unavail = None if pat_df is not None else "后复权数据不可用，本次不做形态判定"

            cyq_map = compute_multi_timeframe_cyq(df_qfq, turnover_estimated=est_turn)
            risk = evaluate_risk_dashboard(
                df=df_qfq,
                market_weather=weather,
                cyq_map=cyq_map,
                extras=StockExtras(),
                code=code,
                pattern_df=pat_df,
                pattern_df_unavailable_reason=pat_unavail,
            )

            rr = risk.risk_reward
            ps = risk.position_sizing
            stop_px = rr.stop_price if rr is not None else risk.invalidation_price
            target_1 = rr.target_1 if rr is not None else None
            dist_stop = rr.downside_pct if rr is not None else None
            dist_target = rr.upside_pct if rr is not None else None
            rr_ratio = rr.risk_reward_ratio if rr is not None else None
            cap_pct = ps.max_position_pct if ps is not None else None
            binding = ps.binding_constraint if ps is not None else None

            warn_codes = [w.code for w in risk.hard_warnings if w.severity in ("red", "yellow")]
            pat_hit = risk.historical_patterns[0].pattern_key if risk.historical_patterns else None

            fin_flag_cnt: int | None = None
            if a_type == "stock":
                fin_flag_cnt = _get_fin_red_flag_count(client, code, cutoff)

            return (
                WatchlistScanItem(
                    code=code,
                    name=name,
                    asset_type=a_type,
                    price=price,
                    change_pct=change_pct,
                    overall_light=risk.overall_light,
                    structure_verdict=risk.pullback_vs_breakdown.verdict,
                    structure_label=risk.pullback_vs_breakdown.verdict_label,
                    stop_price=stop_px,
                    target_1=target_1,
                    dist_to_stop_pct=dist_stop,
                    dist_to_target_pct=dist_target,
                    risk_reward_ratio=rr_ratio,
                    max_position_pct=cap_pct,
                    binding_constraint=binding,
                    hard_warning_codes=warn_codes,
                    historical_pattern_hit=pat_hit,
                    fin_red_flag_count=fin_flag_cnt,
                    data_ok=True,
                    error_reason=None,
                ),
                qfq_last,
            )
        except Exception as exc:
            logger.warning("Watchlist scan failed for %s: %s", code, exc)
            return (
                WatchlistScanItem(
                    code=code,
                    name=name,
                    asset_type=a_type,
                    data_ok=False,
                    error_reason=f"行情或风控计算失败：{exc}",
                ),
                None,
            )

    item_by_code: dict[str, WatchlistScanItem] = {}
    actual_dates: list[str] = []
    with ThreadPoolExecutor(max_workers=min(6, len(codes))) as pool:
        futs = {pool.submit(_scan_one, c): c for c in codes}
        for fut in as_completed(futs):
            c = futs[fut]
            it, dt_str = fut.result()
            item_by_code[c] = it
            if dt_str:
                actual_dates.append(dt_str)

    items = [item_by_code[c] for c in codes]
    failed_items = [it for it in items if not it.data_ok]
    if failed_items:
        brief = "、".join(f"{it.code}({it.error_reason or '失败'})" for it in failed_items[:5])
        warnings.append(f"{len(codes)} 只自选标的中 {len(failed_items)} 只扫描失败：{brief}")
        if len(failed_items) == len(codes):
            upstream_failed = True
            upstream_error = upstream_error or "全部自选标的均未能获取有效行情数据，请稍后重试"

    actual_as_of = max(actual_dates) if actual_dates else cutoff
    resp = WatchlistScanResponse(
        as_of_date=actual_as_of,
        is_historical=hist,
        codes=codes,
        market_weather_regime=weather.regime,
        market_weather_label=weather.regime_label,
        items=items,
        scanned_count=len(codes),
        failed_count=len(failed_items),
        upstream_failed=upstream_failed,
        upstream_error=upstream_error,
        warnings=warnings,
    )

    if cache_obj is not None and not upstream_failed and len(failed_items) < len(codes):
        ttl = _compute_cache_ttl(hist)
        cache_obj.set(cache_key, resp.model_dump(), ttl_seconds=ttl)

    return resp
