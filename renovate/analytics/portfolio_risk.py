"""Portfolio risk & correlation check engine (v0.3 Batch 7).

Strict design invariants:
1. Zero privacy leakage: NEVER receives, computes, or logs share counts, dollar amounts,
   cost basis, or account capital. Accepts ONLY a deduplicated list of 1..20 A-share stock
   or ETF codes and optional `as_of_date`. All money math happens in the browser.
2. Reuses the exact same deterministic CYQ + `warning_engine` stop/slippage rules per holding
   (including 1.0x ATR14 stop floor, board P95 slippage, worst empirical slippage, and
   single-day one-word limit-down loss `gap_limit_down_loss_pct`).
3. Pairwise `hfq` daily return correlation matrix (120-day primary + 60-day secondary):
   strictly symmetric, diagonal = 1.0 for valid items, `None` with explicit reason whenever
   aligned overlapping return days < 60.
4. Connected-component clustering at `corr120 >= 0.70`: identifies holdings that behave as
   "the same bet" even when transitive (e.g. A-B >= 0.70, B-C >= 0.70, A-C = 0.60 -> {A, B, C}).
5. Individual holding failures never abort the rest of the portfolio; failed items report
   `data_ok=False` and `error_reason`.
6. Market-aware response cache keyed by `(sorted_code_set, as_of_date)` reusing the exact
   TTL policy from `substitutes._compute_cache_ttl` (10m intraday, until next weekday 09:15
   after close/weekends, 24h historical); never caches when upstream fails or all items fail.
7. Strictly factual output: zero emojis, zero "推荐" / "建议减仓" / unverified win-rate text.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import re
from typing import Any, Literal

import numpy as np
import pandas as pd

from renovate.analytics.cyq import compute_multi_timeframe_cyq
from renovate.analytics.market_weather import build_market_weather
from renovate.analytics.radar import is_st_stock
from renovate.analytics.substitutes import (
    _compute_cache_ttl,
    asset_board_info,
    lot_rules_for_code,
)
from renovate.analytics.warning_engine import evaluate_risk_dashboard
from renovate.data.client import (
    AShareDataClient,
    is_historical_date,
    normalize_a_share_code,
    parse_as_of_date,
)
from renovate.data.models import (
    MarketWeather,
    PortfolioCorrCluster,
    PortfolioCorrMatrix,
    PortfolioRiskItem,
    PortfolioRiskResponse,
    StockExtras,
)

logger = logging.getLogger(__name__)

MAX_PORTFOLIO_CODES = 20
_ETF_CODE_PREFIXES: tuple[str, ...] = ("51", "56", "58", "15", "16")
_MAIN_BOARD_ST_10PCT_EFFECTIVE_DATE = "2026-07-06"

# Common ETF fund-manager suffixes stripped when inferring ETF tracked-theme display label
_ETF_MANAGER_SUFFIX_RE = re.compile(
    r"(?:华泰柏瑞|易方达|华夏|嘉实|国泰|广发|南方|博时|富国|鹏华|汇添富|银华|天弘|"
    r"华宝|招商|工银|国联安|平安|景顺长城|万家|大成|华安|建信|兴业|中银|海富通|永赢)$"
)


def is_etf_code(code: str) -> bool:
    c = str(code or "").strip()
    return c.isdigit() and len(c) == 6 and c.startswith(_ETF_CODE_PREFIXES)


def parse_portfolio_codes(raw_codes: str | list[str]) -> list[str]:
    """Parse comma/whitespace-separated or list input into 1..20 deduplicated 6-digit A-share/ETF codes."""
    if isinstance(raw_codes, str):
        tokens = [t.strip() for t in re.split(r"[,，;\s]+", raw_codes) if t.strip()]
    else:
        tokens = [str(t).strip() for t in raw_codes if str(t).strip()]

    if not tokens:
        raise ValueError("请提供至少 1 个 A 股或 ETF 代码（如 codes=300308,300502,600519）。")

    dedup: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        norm = normalize_a_share_code(tok)
        if norm not in seen:
            seen.add(norm)
            dedup.append(norm)

    if len(dedup) > MAX_PORTFOLIO_CODES:
        raise ValueError(f"单次组合体检最多支持 {MAX_PORTFOLIO_CODES} 个代码（当前提交 {len(dedup)} 个）。")
    return dedup


def _gap_limit_down_pct(
    code: str,
    name: str,
    asset_type: Literal["stock", "etf"],
    board_limit_pct: int,
    trade_date: str,
) -> float:
    """Single-day one-word limit-down max loss % (respecting historical main-board ST 5% rule before 2026-07-06)."""
    if (
        asset_type == "stock"
        and board_limit_pct == 10
        and is_st_stock(name)
        and trade_date < _MAIN_BOARD_ST_10PCT_EFFECTIVE_DATE
    ):
        return 5.0
    return float(board_limit_pct)


def _clean_etf_industry_label(name: str) -> str:
    n = str(name or "").strip()
    if not n:
        return "ETF"
    cleaned = _ETF_MANAGER_SUFFIX_RE.sub("", n).strip()
    return cleaned or n


def compute_portfolio_corr_matrix(
    codes: list[str],
    hfq_by_code: dict[str, pd.DataFrame | None],
    data_ok_by_code: dict[str, bool],
    min_overlap: int = 60,
) -> PortfolioCorrMatrix:
    """Compute symmetric N×N 120-day (primary) and 60-day `hfq` daily return correlation matrices.

    - Diagonal `(i, i)` is `1.0` for valid (`data_ok=True`) items and `None` for failed items.
    - Off-diagonal `(i, j)`: aligned `hfq` daily returns; if overlapping trading days `< min_overlap` (60),
      returns `None` for both `corr120` and `corr60` and records the exact reason in `pair_notes`.
    - When `60 <= overlap < 120`, `corr60` uses the last 60 days and `corr120` uses all available
      overlapping days with an explicit note in `pair_notes`.
    """
    n = len(codes)
    ret_series: dict[str, pd.Series | None] = {}
    for c in codes:
        df = hfq_by_code.get(c)
        if not data_ok_by_code.get(c, False) or df is None or len(df) < 2:
            ret_series[c] = None
            continue
        tmp = df[["date", "close"]].drop_duplicates(subset=["date"], keep="last").sort_values("date").copy()
        s = pd.Series(tmp["close"].astype(float).to_numpy(), index=tmp["date"].astype(str).str[:10]).pct_change()
        s = s.replace([np.inf, -np.inf], np.nan).dropna()
        ret_series[c] = s

    corr120: list[list[float | None]] = [[None] * n for _ in range(n)]
    corr60: list[list[float | None]] = [[None] * n for _ in range(n)]
    overlap_mat: list[list[int]] = [[0] * n for _ in range(n)]
    pair_notes: dict[str, str] = {}

    for i in range(n):
        ci = codes[i]
        si = ret_series[ci]
        if data_ok_by_code.get(ci, False) and si is not None:
            corr120[i][i] = 1.0
            corr60[i][i] = 1.0
            overlap_mat[i][i] = int(len(si))

    for i in range(n):
        ci = codes[i]
        si = ret_series[ci]
        for j in range(i + 1, n):
            cj = codes[j]
            sj = ret_series[cj]
            pair_key = f"{ci}|{cj}"
            if si is None or sj is None:
                overlap_mat[i][j] = overlap_mat[j][i] = 0
                pair_notes[pair_key] = "存在行情缺失标的，无法计算相关性"
                continue

            aligned = pd.concat([si.rename("a"), sj.rename("b")], axis=1, join="inner").dropna()
            ov = int(len(aligned))
            overlap_mat[i][j] = overlap_mat[j][i] = ov

            if ov < min_overlap:
                pair_notes[pair_key] = f"有效重叠交易日仅 {ov} 天（不足 {min_overlap} 天），无法计算相关性"
                continue

            ra120 = aligned["a"].to_numpy(dtype=np.float64)[-120:]
            rb120 = aligned["b"].to_numpy(dtype=np.float64)[-120:]
            ra60 = aligned["a"].to_numpy(dtype=np.float64)[-60:]
            rb60 = aligned["b"].to_numpy(dtype=np.float64)[-60:]

            c120_val: float | None = None
            c60_val: float | None = None
            if np.std(ra120) >= 1e-12 and np.std(rb120) >= 1e-12:
                v = float(np.corrcoef(ra120, rb120)[0, 1])
                if np.isfinite(v):
                    c120_val = round(v, 3)
            if np.std(ra60) >= 1e-12 and np.std(rb60) >= 1e-12:
                v = float(np.corrcoef(ra60, rb60)[0, 1])
                if np.isfinite(v):
                    c60_val = round(v, 3)

            corr120[i][j] = corr120[j][i] = c120_val
            corr60[i][j] = corr60[j][i] = c60_val
            if c120_val is None:
                pair_notes[pair_key] = "收益序列方差为零，无法计算相关性"
            elif ov < 120:
                pair_notes[pair_key] = f"重叠交易日 {ov} 天（不足 120 天，120 日相关性按全部 {ov} 天计算）"

    return PortfolioCorrMatrix(
        codes=list(codes),
        corr120=corr120,
        corr60=corr60,
        overlap_days=overlap_mat,
        pair_notes=pair_notes,
    )


def find_corr_clusters(
    codes: list[str],
    name_by_code: dict[str, str],
    corr120: list[list[float | None]],
    threshold: float = 0.70,
) -> list[PortfolioCorrCluster]:
    """Find connected components where undirected edge (i, j) exists iff `corr120[i][j] >= threshold`.

    Returns only multi-member clusters (`len(members) >= 2`) sorted by cluster size desc, then `avg_corr` desc.
    """
    n = len(codes)
    if n < 2 or len(corr120) != n:
        return []

    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            val = corr120[i][j]
            if val is not None and val >= threshold:
                adj[i].append(j)
                adj[j].append(i)

    visited = [False] * n
    clusters: list[PortfolioCorrCluster] = []
    for start in range(n):
        if visited[start] or not adj[start]:
            continue
        comp: list[int] = []
        q: deque[int] = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        comp.sort()
        if len(comp) < 2:
            continue

        pair_vals: list[float] = []
        for idx_a in range(len(comp)):
            for idx_b in range(idx_a + 1, len(comp)):
                val = corr120[comp[idx_a]][comp[idx_b]]
                if val is not None:
                    pair_vals.append(float(val))
        if not pair_vals:
            continue

        members = [codes[idx] for idx in comp]
        clusters.append(
            PortfolioCorrCluster(
                members=members,
                member_names=[name_by_code.get(c, c) for c in members],
                avg_corr=round(sum(pair_vals) / len(pair_vals), 3),
                min_corr=round(min(pair_vals), 3),
                max_corr=round(max(pair_vals), 3),
            )
        )

    clusters.sort(key=lambda cl: (len(cl.members), cl.avg_corr), reverse=True)
    return clusters


def _reorder_response(resp: PortfolioRiskResponse, target_codes: list[str]) -> PortfolioRiskResponse:
    """Permute a cached PortfolioRiskResponse into the caller's requested code order."""
    if resp.codes == target_codes:
        return resp
    idx_map = {c: i for i, c in enumerate(resp.codes)}
    if any(c not in idx_map for c in target_codes) or len(target_codes) != len(resp.codes):
        return resp
    perm = [idx_map[c] for c in target_codes]
    items_reordered = [resp.items[i] for i in perm]

    cm = resp.corr_matrix
    n = len(target_codes)
    c120_new = [[cm.corr120[perm[i]][perm[j]] for j in range(n)] for i in range(n)]
    c60_new = [[cm.corr60[perm[i]][perm[j]] for j in range(n)] for i in range(n)]
    ov_new = [[cm.overlap_days[perm[i]][perm[j]] for j in range(n)] for i in range(n)]

    # Normalize pair_notes keys to match new upper-triangle order (i < j)
    notes_new: dict[str, str] = {}
    for i in range(n):
        for j in range(i + 1, n):
            ci, cj = target_codes[i], target_codes[j]
            note = cm.pair_notes.get(f"{ci}|{cj}") or cm.pair_notes.get(f"{cj}|{ci}")
            if note:
                notes_new[f"{ci}|{cj}"] = note

    name_map = {it.code: it.name for it in items_reordered}
    clusters_new = find_corr_clusters(target_codes, name_map, c120_new, threshold=resp.corr_threshold)
    return resp.model_copy(
        update={
            "codes": list(target_codes),
            "items": items_reordered,
            "corr_matrix": PortfolioCorrMatrix(
                codes=list(target_codes),
                corr120=c120_new,
                corr60=c60_new,
                overlap_days=ov_new,
                pair_notes=notes_new,
            ),
            "clusters": clusters_new,
        }
    )


def build_portfolio_risk(
    client: AShareDataClient,
    raw_codes: str | list[str],
    as_of_date: str | None = None,
    corr_threshold: float = 0.70,
) -> PortfolioRiskResponse:
    """Evaluate portfolio-level stop risk, limit-down stress, hfq correlation matrix & clusters."""
    codes = parse_portfolio_codes(raw_codes)
    cutoff = parse_as_of_date(as_of_date)
    hist = is_historical_date(cutoff)

    cache_obj = getattr(client, "cache", None)
    sorted_key = ",".join(sorted(codes))
    cache_key = f"portfolio_risk_v1:{sorted_key}:{cutoff if hist else 'latest'}"
    if cache_obj is not None:
        cached = cache_obj.get(cache_key)
        if cached is not None:
            return _reorder_response(PortfolioRiskResponse(**cached), codes)

    warnings: list[str] = []
    if hist:
        warnings.append("历史复盘模式下，行业分类与 ST 状态使用当前映射，存在一定幸存者偏差")

    upstream_failed = False
    upstream_error: str | None = None
    try:
        weather: MarketWeather = build_market_weather(client, as_of_date=cutoff)
    except Exception as exc:
        logger.warning("Market weather fetch failed during portfolio risk check: %s", exc)
        upstream_failed = True
        upstream_error = f"大盘晴雨表获取失败：{exc}"
        warnings.append(f"大盘环境数据暂不可用（{exc}），各标的止损与相关性仍基于个股行情计算")
        weather = MarketWeather(
            as_of_date=cutoff,
            regime="caution",
            regime_label="数据受限",
            veto_active=False,
            veto_banner="",
            is_acute_crash_day=False,
            regime_position_cap_pct=15.0,
        )

    def _eval_code(code: str) -> tuple[PortfolioRiskItem, pd.DataFrame | None]:
        a_type: Literal["stock", "etf"] = "etf" if is_etf_code(code) else "stock"
        min_lot, step_lot = lot_rules_for_code(code, a_type)
        name = code
        try:
            _, resolved_name = client.resolve_ticker(code)
            if resolved_name:
                name = resolved_name
        except Exception:
            pass

        b_name, b_lim = asset_board_info(code, name, a_type)
        gap_loss = _gap_limit_down_pct(code, name, a_type, b_lim, cutoff)

        # Fetch industry classification (stocks via Eastmoney F10 boards; ETFs via cleaned ETF name)
        industry_name = _clean_etf_industry_label(name) if a_type == "etf" else ""
        if a_type == "stock":
            try:
                ind_boards, _ = client.fetch_stock_boards(code)
                if len(ind_boards) >= 2:
                    industry_name = str(ind_boards[1].get("name") or ind_boards[0].get("name") or "").strip()
                elif ind_boards:
                    industry_name = str(ind_boards[0].get("name") or "").strip()
            except Exception as exc:
                logger.info("Industry board fetch failed for %s: %s", code, exc)

        try:
            df_qfq, est_turn = client.fetch_daily_kline(code=code, as_of_date=cutoff, years=3, adjust="qfq")
            if df_qfq is None or df_qfq.empty or len(df_qfq) < 20:
                reason = f"截至 {cutoff} 前复权历史 K 线不足（需至少 20 个交易日）"
                return (
                    PortfolioRiskItem(
                        code=code,
                        name=name,
                        asset_type=a_type,
                        board_name=b_name,
                        board_limit_pct=b_lim,
                        min_lot_shares=min_lot,
                        lot_step_shares=step_lot,
                        industry_name=industry_name,
                        gap_limit_down_loss_pct=gap_loss,
                        data_ok=False,
                        error_reason=reason,
                    ),
                    None,
                )

            df_hfq: pd.DataFrame | None = None
            try:
                df_hfq, _ = client.fetch_daily_kline(code=code, as_of_date=cutoff, years=2, adjust="hfq")
            except Exception as hfq_exc:
                logger.warning("HFQ kline fetch failed for %s: %s", code, hfq_exc)

            price = round(float(df_qfq.iloc[-1]["close"]), 3 if a_type == "etf" else 2)
            qfq_last = str(df_qfq.iloc[-1]["date"])[:10]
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
            down_pct = rr.downside_pct if rr is not None else None
            eff_dist = ps.effective_risk_dist_pct if ps is not None else down_pct
            worst_slip = ps.empirical_worst_slippage_pct if ps is not None else None
            slip_basis = ps.slippage_basis if ps is not None else ""
            atr14 = rr.atr14_pct if rr is not None else None

            return (
                PortfolioRiskItem(
                    code=code,
                    name=name,
                    asset_type=a_type,
                    board_name=b_name,
                    board_limit_pct=b_lim,
                    min_lot_shares=min_lot,
                    lot_step_shares=step_lot,
                    price=price,
                    industry_name=industry_name or ("ETF" if a_type == "etf" else "未分类"),
                    stop_price=stop_px,
                    downside_pct=down_pct,
                    effective_risk_dist_pct=eff_dist,
                    empirical_worst_slippage_pct=worst_slip,
                    slippage_basis=slip_basis,
                    gap_limit_down_loss_pct=gap_loss,
                    overall_light=risk.overall_light,
                    structure_label=risk.pullback_vs_breakdown.verdict_label,
                    atr14_pct=atr14,
                    data_ok=True,
                    error_reason=None,
                ),
                df_hfq,
            )
        except Exception as exc:
            logger.warning("Portfolio risk eval failed for %s: %s", code, exc)
            return (
                PortfolioRiskItem(
                    code=code,
                    name=name,
                    asset_type=a_type,
                    board_name=b_name,
                    board_limit_pct=b_lim,
                    min_lot_shares=min_lot,
                    lot_step_shares=step_lot,
                    industry_name=industry_name,
                    gap_limit_down_loss_pct=gap_loss,
                    data_ok=False,
                    error_reason=f"行情或风险计算失败：{exc}",
                ),
                None,
            )

    item_by_code: dict[str, PortfolioRiskItem] = {}
    hfq_by_code: dict[str, pd.DataFrame | None] = {}
    with ThreadPoolExecutor(max_workers=min(6, len(codes))) as pool:
        futs = {pool.submit(_eval_code, c): c for c in codes}
        for fut in as_completed(futs):
            c = futs[fut]
            it, df_hfq = fut.result()
            item_by_code[c] = it
            hfq_by_code[c] = df_hfq

    items = [item_by_code[c] for c in codes]
    failed_items = [it for it in items if not it.data_ok]
    if failed_items:
        failed_list = "、".join(f"{it.code}({it.error_reason or '失败'})" for it in failed_items[:5])
        warnings.append(f"{len(codes)} 只标的中 {len(failed_items)} 只数据获取失败：{failed_list}")
        if len(failed_items) == len(codes):
            upstream_failed = True
            upstream_error = upstream_error or "全部标的均未能获取有效行情数据，请稍后重试"

    # Determine actual latest date across valid K-lines
    actual_dates = [
        str(hfq_by_code[c].iloc[-1]["date"])[:10]
        for c in codes
        if item_by_code[c].data_ok and hfq_by_code[c] is not None and not hfq_by_code[c].empty
    ]
    actual_as_of = max(actual_dates) if actual_dates else cutoff

    data_ok_map = {it.code: it.data_ok for it in items}
    corr_matrix = compute_portfolio_corr_matrix(
        codes=codes,
        hfq_by_code=hfq_by_code,
        data_ok_by_code=data_ok_map,
        min_overlap=60,
    )
    name_map = {it.code: it.name for it in items}
    clusters = find_corr_clusters(
        codes=codes,
        name_by_code=name_map,
        corr120=corr_matrix.corr120,
        threshold=corr_threshold,
    )

    resp = PortfolioRiskResponse(
        as_of_date=actual_as_of,
        is_historical=hist,
        codes=codes,
        items=items,
        corr_matrix=corr_matrix,
        clusters=clusters,
        corr_threshold=corr_threshold,
        upstream_failed=upstream_failed,
        upstream_error=upstream_error,
        warnings=warnings,
    )

    # Cache ONLY when upstream did not fail and at least one holding succeeded
    if cache_obj is not None and not upstream_failed and len(failed_items) < len(codes):
        ttl = _compute_cache_ttl(hist)
        cache_obj.set(cache_key, resp.model_dump(), ttl_seconds=ttl)

    return resp
