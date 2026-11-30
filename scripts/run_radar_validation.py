"""Reproducible CLI runner for Batch 4 empirical validation of radar signals.

Runs all 3 requested studies strictly using the Batch 1 PIT backtest engine (hfq,
monthly block bootstrap 95% CI, unconditional baseline diff, strict `oos_confirmed`):
1. Broad-based ETF single-day share surge (`510300 + 510310 + 510050` daily growth > prior-60d P95)
   -> CSI 300 (`000300`) forward 5d / 15d return (IS 2021-24 / OOS 2025-26).
2. CSI 300 top-10% 5-day main-force net inflow -> forward 5d / 15d return, explicitly split
   into `surged_ge_7pct` vs `not_surged_lt_7pct` (using Eastmoney max available ~120d history).
3. Daily late-session proxy across CSI 300 (hfq, IS 2021-24 / OOS 2025-26).

Saves structured results to `reports/radar_validation_results.json`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from renovate.analytics.backtest import (
    DEFAULT_EXEC_PARAMS,
    DEFAULT_RADAR_PARAMS,
    evaluate_broad_etf_surge_study,
    evaluate_daily_late_proxy_study,
    evaluate_main_fund_flow_rank_study,
)
from renovate.config import MARKET_TZ
from renovate.data.client import AShareDataClient

DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "radar_validation_results.json"


def _fetch_sse_day(client: AShareDataClient, dt: str) -> tuple[str, dict[str, float]]:
    day_map = client.fetch_sse_etf_shares_by_date(dt)
    if not day_map:
        return dt, {}
    target_codes = set(DEFAULT_RADAR_PARAMS.etf_codes)
    return dt, {c: day_map[c][1] for c in target_codes if c in day_map}


def _fetch_hfq_one(client: AShareDataClient, code: str, years: int) -> tuple[str, pd.DataFrame]:
    try:
        df, _ = client.fetch_daily_kline(code=code, years=years, adjust="hfq")
        return code, df
    except Exception:
        return code, pd.DataFrame()


def run_all(
    output_path: Path = DEFAULT_OUTPUT,
    sse_workers: int = 12,
    kline_workers: int = 12,
    cached_fflow_only: bool = False,
) -> dict:
    client = AShareDataClient()
    years = 6

    # 1. Fetch CSI 300 index K-line (exact trading calendar for SSE ETF shares + Study 1 target)
    print("[1/4] Fetching CSI 300 index (000300) K-line & historical SSE ETF share counts...", flush=True)
    csi_idx_df, _ = client.fetch_daily_kline(
        code="000300",
        years=years,
        is_index=True,
        tencent_symbol="sh000300",
        em_secid="1.000300",
        adjust="qfq",
    )
    csi_dates = [
        d for d in csi_idx_df["date"].astype(str).str.slice(0, 10).tolist()
        if d >= "2020-09-01"
    ]
    print(f"      querying {len(csi_dates)} SSE trading days ({sse_workers} workers, SQLite-cached)...", flush=True)
    sse_shares_by_date: dict[str, dict[str, float]] = {}
    with ThreadPoolExecutor(max_workers=sse_workers) as pool:
        futs = [pool.submit(_fetch_sse_day, client, d) for d in csi_dates]
        done = 0
        for fut in as_completed(futs):
            dt, smap = fut.result()
            done += 1
            if smap:
                sse_shares_by_date[dt] = smap
            if done % 250 == 0 or done == len(csi_dates):
                print(f"      SSE shares fetched {done}/{len(csi_dates)} (valid={len(sse_shares_by_date)})", flush=True)

    study1 = evaluate_broad_etf_surge_study(
        csi300_index_df=csi_idx_df,
        sse_shares_by_date=sse_shares_by_date,
        radar_params=DEFAULT_RADAR_PARAMS,
        exec_params=DEFAULT_EXEC_PARAMS,
    )

    # 2. Load 300 CSI 300 hfq K-lines (from SQLite cache!)
    members = client.fetch_csi300_constituents()
    print(f"[2/4] Loading {len(members)} CSI 300 constituents (hfq, {kline_workers} workers)...", flush=True)
    csi_dfs: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=kline_workers) as pool:
        futs = [pool.submit(_fetch_hfq_one, client, code, years) for code, _ in members]
        for fut in as_completed(futs):
            code, df = fut.result()
            if not df.empty and len(df) >= 120:
                csi_dfs[code] = df
    print(f"      loaded {len(csi_dfs)}/{len(members)} CSI 300 hfq series", flush=True)

    # 3. Study 3: Daily late-session proxy across CSI 300 (hfq, 2021-2026)
    print("[3/4] Running Study 3 (daily late-session proxy across CSI 300 hfq)...", flush=True)
    study3 = evaluate_daily_late_proxy_study(
        stock_dfs=csi_dfs,
        radar_params=DEFAULT_RADAR_PARAMS,
        exec_params=DEFAULT_EXEC_PARAMS,
    )

    # 4. Study 2: Eastmoney daily main-force fund-flow history across CSI 300 (throttled + deterministic shuffle)
    print(f"[4/4] Loading Eastmoney daily fund-flow history for {len(csi_dfs)} CSI 300 stocks (cached_only={cached_fflow_only})...", flush=True)
    import random as _rnd

    fflow_by_code: dict[str, list[tuple[str, float]]] = {}
    codes_order = sorted(csi_dfs.keys())
    _rnd.Random(20261129).shuffle(codes_order)
    for idx, code in enumerate(codes_order, 1):
        if cached_fflow_only:
            cached = client.cache.get(f"fflow_daily:{code}")
            rows = [(str(d), float(v)) for d, v in cached] if cached else []
        else:
            rows = client.fetch_daily_fund_flow_history(code)
        if rows:
            fflow_by_code[code] = rows
        if idx % 50 == 0 or idx == len(codes_order):
            print(f"      fflow loaded {idx}/{len(codes_order)} (valid={len(fflow_by_code)})", flush=True)

    study2 = evaluate_main_fund_flow_rank_study(
        stock_dfs=csi_dfs,
        fflow_by_code=fflow_by_code,
        radar_params=DEFAULT_RADAR_PARAMS,
        exec_params=DEFAULT_EXEC_PARAMS,
    )

    payload = {
        "generated_at": datetime.now(MARKET_TZ).strftime("%Y-%m-%d %H:%M:%S %z"),
        "price_adjustment": "hfq",
        "params": {
            "radar_params": asdict(DEFAULT_RADAR_PARAMS),
            "execution_params": asdict(DEFAULT_EXEC_PARAMS),
        },
        "study_1_broad_etf_surge": study1,
        "study_2_main_fund_flow_top10pct": study2,
        "study_3_daily_late_session_proxy": study3,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved radar validation results -> {output_path}", flush=True)
    return payload


def _fmt_row(label: str, entry: dict) -> str:
    p = entry["pattern"]
    b = entry["baseline"]
    d = entry["diff"]
    return (
        f"  {label:36s} | N={p['n']:4d} dates={p['distinct_signal_dates']:3d} top3m={p['top3_months_share_pct']}% | "
        f"win={p['win_rate_pct']}% CI={p['win_rate_ci95_range']} (base {b['win_rate_pct']}%) | "
        f"mean_diff={d['mean_pp']}pp med_diff={d['median_pp']}pp | confirmed={entry['statistically_confirmed']}"
    )


def _print_summary(payload: dict) -> None:
    print("\n================ STUDY 1: BROAD ETF SINGLE-DAY SHARE SURGE (>60d P95) ================")
    s1 = payload["study_1_broad_etf_surge"]
    print(f"ETFs={s1['etf_codes']}, days_loaded={s1['etf_share_days_loaded']}, oos_confirmed={s1['oos_confirmed']}")
    for sp in ("in_sample", "out_of_sample"):
        for h in ("5d", "15d"):
            print(_fmt_row(f"{sp} {h}", s1["splits"][sp]["horizons"][h]))

    print("\n================ STUDY 2: CSI 300 5D MAIN FUND-FLOW TOP 10% ================")
    s2 = payload["study_2_main_fund_flow_top10pct"]
    print(f"stocks={s2.get('stocks_with_fflow')}, range={s2.get('data_date_range')}, days={s2.get('trading_days_total')}, oos_confirmed={s2.get('oos_confirmed')}")
    for sp, sp_data in (s2.get("splits") or {}).items():
        for h in ("5d", "15d"):
            for grp in ("all_top10pct", "surged_ge_7pct", "not_surged_lt_7pct"):
                print(_fmt_row(f"{sp} {h} {grp}", sp_data["horizons"][h][grp]))

    print("\n================ STUDY 3: DAILY LATE-SESSION PROXY (CSI 300 hfq) ================")
    s3 = payload["study_3_daily_late_session_proxy"]
    print(f"stocks={s3['stock_count']}, oos_confirmed={s3['oos_confirmed']}")
    for sp in ("in_sample", "out_of_sample"):
        for h in ("5d", "15d"):
            print(_fmt_row(f"{sp} {h} hold", s3["splits"][sp]["horizons"][h]["hold"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Batch 4 empirical validation of radar signals.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sse-workers", type=int, default=12)
    parser.add_argument("--kline-workers", type=int, default=12)
    parser.add_argument("--cached-fflow-only", action="store_true")
    args = parser.parse_args()
    payload = run_all(
        output_path=args.output,
        sse_workers=args.sse_workers,
        kline_workers=args.kline_workers,
        cached_fflow_only=args.cached_fflow_only,
    )
    _print_summary(payload)


if __name__ == "__main__":
    main()
