"""Watchlist daily batch scan engine (v0.3 Batch 8.5).

Scans up to 30 user-supplied A-share stock or ETF codes in parallel (max 6 workers),
calling the exact same `compute_code_risk` single-source-of-truth engine as `/api/analyze`
and `/api/portfolio-risk`, plus PIT financial red-flag rules (`valuation.evaluate_financial_red_flags`,
cached daily per code).

Design invariants:
1. Accepts ONLY codes + optional `as_of_date` (zero account capital or holdings).
2. Supports up to 30 deduplicated codes, including A-share stocks and ETFs.
3. Single-stock failure is isolated (`data_ok=False`, `error_reason`) and never aborts
   the remaining watchlist items.
4. Guaranteed consistency with `/api/analyze`: identical 6-year qfq/hfq window, identical
   daily-cached extras (holders, lockups, fund flow), identical CYQ + warning_engine output.
   When any extras sub-source fails (e.g. `push2his` outage), `extras_partial=True` is set.
5. Partial failures are NEVER cached: whole-response cache is written ONLY when `failed_count == 0`;
   meanwhile individual succeeded items are cached per code so retries only re-fetch failed codes.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import re
from typing import Any, Literal

from renovate.analytics.code_risk import compute_code_risk
from renovate.analytics.market_weather import build_market_weather
from renovate.analytics.portfolio_risk import is_etf_code
from renovate.analytics.substitutes import _compute_cache_ttl, lot_rules_for_code
from renovate.analytics.valuation import evaluate_financial_red_flags
from renovate.data.client import (
    AShareDataClient,
    is_historical_date,
    normalize_a_share_code,
    parse_as_of_date,
)
from renovate.data.models import (
    FinancialPeriodItem,
    MarketWeather,
    WatchlistScanItem,
    WatchlistScanResponse,
    WatchlistWarningBrief,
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
    is_hist: bool = False,
) -> int | None:
    """Compute PIT financial red-flag count using valuation rules, cached with market-aware TTL."""
    cache_obj = getattr(client, "cache", None)
    cache_key = f"fin_red_flag_cnt_v1:{code}:{cutoff if is_hist else 'latest'}"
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
        cache_obj.set(cache_key, {"count": count}, ttl_seconds=_compute_cache_ttl(is_hist))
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
    cache_key = f"watchlist_scan_v2:{sorted_key}:{cutoff if hist else 'latest'}"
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

    weather_fp = (
        f"{weather.as_of_date}:{weather.regime}:{int(weather.veto_active)}:"
        f"{int(weather.is_acute_crash_day)}:{weather.regime_position_cap_pct:.1f}"
    )
    base_ttl = _compute_cache_ttl(hist)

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
        min_lot_default, step_lot_default = lot_rules_for_code(code, a_type)

        item_cache_key = f"watchlist_item_v2:{code}:{cutoff if hist else 'latest'}:{weather_fp}"
        if cache_obj is not None and not upstream_failed:
            cached_item = cache_obj.get(item_cache_key)
            if cached_item is not None and "item" in cached_item:
                try:
                    return WatchlistScanItem(**cached_item["item"]), cached_item.get("actual_date")
                except Exception:
                    pass

        name = str((batch_quotes.get(code) or {}).get("name") or "").strip()
        if not name:
            try:
                _, resolved = client.resolve_ticker(code)
                name = resolved or code
            except Exception:
                name = code

        try:
            res = compute_code_risk(
                client=client,
                code=code,
                cutoff=cutoff,
                weather=weather,
                include_dragon_tiger=False,
                min_bars=10,
            )
            df_qfq = res.df_qfq
            risk = res.risk
            last_bar = df_qfq.iloc[-1]
            price = round(float(last_bar["close"]), 3 if a_type == "etf" else 2)
            change_pct = round(float(last_bar.get("pct_chg", 0.0)), 2)

            rr = risk.risk_reward
            ps = risk.position_sizing
            stop_px = rr.stop_price if rr is not None else risk.invalidation_price
            target_1 = rr.target_1 if rr is not None else None
            dist_stop = rr.downside_pct if rr is not None else None
            dist_target = rr.upside_pct if rr is not None else None
            rr_ratio = rr.risk_reward_ratio if rr is not None else None
            cap_pct = ps.max_position_pct if ps is not None else None
            eff_risk_dist = ps.effective_risk_dist_pct if ps is not None else dist_stop
            binding = ps.binding_constraint if ps is not None else None
            min_lot = ps.min_lot_shares if ps is not None else min_lot_default
            step_lot = ps.lot_step_shares if ps is not None else step_lot_default

            warn_briefs = [
                WatchlistWarningBrief(code=w.code, severity=w.severity, title=w.title)
                for w in risk.hard_warnings
                if w.severity in ("red", "yellow")
            ]
            warn_codes = [w.code for w in warn_briefs]

            pat0 = risk.historical_patterns[0] if risk.historical_patterns else None
            pat_hit = pat0.pattern_key if pat0 is not None else None
            pat_label = pat0.pattern_label if pat0 is not None else None
            pat_oos_confirmed = pat0.oos_confirmed if pat0 is not None else None

            fin_flag_cnt: int | None = None
            if a_type == "stock":
                fin_flag_cnt = _get_fin_red_flag_count(client, code, cutoff, is_hist=hist)

            item = WatchlistScanItem(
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
                effective_risk_dist_pct=eff_risk_dist,
                risk_reward_ratio=rr_ratio,
                max_position_pct=cap_pct,
                binding_constraint=binding,
                min_lot_shares=min_lot,
                lot_step_shares=step_lot,
                hard_warning_codes=warn_codes,
                hard_warnings=warn_briefs,
                historical_pattern_hit=pat_hit,
                historical_pattern_label=pat_label,
                historical_pattern_oos_confirmed=pat_oos_confirmed,
                fin_red_flag_count=fin_flag_cnt,
                extras_partial=res.extras_partial,
                data_ok=True,
                error_reason=None,
            )
            if cache_obj is not None and not upstream_failed:
                item_ttl = min(base_ttl, 600) if item.extras_partial else base_ttl
                cache_obj.set(
                    item_cache_key,
                    {"item": item.model_dump(), "actual_date": res.as_of_date},
                    ttl_seconds=item_ttl,
                )
            return item, res.as_of_date
        except Exception as exc:
            logger.warning("Watchlist scan failed for %s: %s", code, exc)
            return (
                WatchlistScanItem(
                    code=code,
                    name=name,
                    asset_type=a_type,
                    min_lot_shares=min_lot_default,
                    lot_step_shares=step_lot_default,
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

    partial_count = sum(1 for it in items if it.data_ok and it.extras_partial)
    if partial_count > 0:
        warnings.append(
            f"{partial_count} 只标的的主力资金流等附加数据暂缺，资金流类警报暂未检测"
        )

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

    # NEVER cache partial-failure responses: only cache full response when ALL codes succeeded.
    # Individual succeeded items are already cached per code above so retries only re-run failures.
    if cache_obj is not None and not upstream_failed and len(failed_items) == 0 and len(items) > 0:
        resp_ttl = min(base_ttl, 600) if partial_count > 0 else base_ttl
        cache_obj.set(cache_key, resp.model_dump(), ttl_seconds=resp_ttl)

    return resp
