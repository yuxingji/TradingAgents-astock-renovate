"""Reproducible CLI runner for v0.2 Batch 1 empirical backtests.

Runs:
1. Reference 3 stocks (胜宏科技 300476, 中芯国际 688981, 江波龙 301308):
   in-sample (2021-2024), out-of-sample (2025-2026), full, hold & stop-loss,
   with unconditional 10-day baseline & 20cm stop slippage diagnostics.
2. Current CSI 300 constituents (explicitly noting survivorship bias):
   in-sample vs out-of-sample aggregated stats + 10cm vs 20cm board breakdown.
3. Market Veto (`veto_active`) sensitivity test on CSI 300 (`000300`).

Saves structured JSON results to `renovate/data/backtest_results.json`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    DEFAULT_PATTERN_PARAMS,
    PATTERN_REGISTRY,
    evaluate_market_veto_sensitivity,
    evaluate_pattern_on_universe,
    evaluate_stock_full_report,
    export_params_metadata,
)
from renovate.config import MARKET_TZ
from renovate.data.client import AShareDataClient, MAJOR_INDICES

REFERENCE_STOCKS: tuple[tuple[str, str], ...] = (
    ("300476", "胜宏科技"),
    ("688981", "中芯国际"),
    ("301308", "江波龙"),
)

DEFAULT_OUTPUT = PROJECT_ROOT / "renovate" / "data" / "backtest_results.json"


def _fetch_one(client: AShareDataClient, code: str, years: int) -> tuple[str, pd.DataFrame]:
    try:
        df, _ = client.fetch_daily_kline(code=code, years=years)
        return code, df
    except Exception:
        return code, pd.DataFrame()


def run_all(output_path: Path = DEFAULT_OUTPUT, max_workers: int = 8, skip_csi300: bool = False) -> dict:
    client = AShareDataClient()
    years = 6  # covers 2021-01-01 through 2026-11-29 cleanly

    print("[1/3] Fetching 4 major indices for Market Veto sensitivity study...")
    index_dfs: dict[str, tuple[str, pd.DataFrame]] = {}
    for code, name, t_sym, em_secid in MAJOR_INDICES:
        df, _ = client.fetch_daily_kline(
            code=code,
            years=years,
            is_index=True,
            tencent_symbol=t_sym,
            em_secid=em_secid,
        )
        if not df.empty:
            index_dfs[code] = (name, df)
    veto_report = evaluate_market_veto_sensitivity(index_dfs, target_index_code="000300")

    print("[2/3] Evaluating 3 reference stocks (300476, 688981, 301308)...")
    ref_reports: dict[str, dict] = {}
    for code, name in REFERENCE_STOCKS:
        df, _ = client.fetch_daily_kline(code=code, years=years)
        if not df.empty:
            ref_reports[code] = evaluate_stock_full_report(code, name, df)

    csi300_report: dict | None = None
    if not skip_csi300:
        members = client.fetch_csi300_constituents()
        print(f"[3/3] Fetching {len(members)} current CSI 300 constituents ({max_workers} workers)...")
        csi_dfs: dict[str, pd.DataFrame] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_fetch_one, client, code, years) for code, _ in members]
            done = 0
            for fut in as_completed(futs):
                code, df = fut.result()
                done += 1
                if not df.empty and len(df) >= 120:
                    csi_dfs[code] = df
                if done % 50 == 0 or done == len(members):
                    print(f"      fetched {done}/{len(members)} (valid={len(csi_dfs)})")

        splits = {
            "in_sample": (DEFAULT_EXEC_PARAMS.in_sample_start, DEFAULT_EXEC_PARAMS.in_sample_end),
            "out_of_sample": (DEFAULT_EXEC_PARAMS.out_of_sample_start, DEFAULT_EXEC_PARAMS.out_of_sample_end),
            "full": (DEFAULT_EXEC_PARAMS.in_sample_start, DEFAULT_EXEC_PARAMS.out_of_sample_end),
        }
        csi_patterns: dict[str, dict] = {}
        for pkey in PATTERN_REGISTRY:
            csi_patterns[pkey] = {
                split_name: evaluate_pattern_on_universe(
                    stock_dfs=csi_dfs,
                    pattern_key=pkey,
                    date_start=ds,
                    date_end=de,
                    pattern_params=DEFAULT_PATTERN_PARAMS,
                    exec_params=DEFAULT_EXEC_PARAMS,
                    include_board_breakdown=True,
                )
                for split_name, (ds, de) in splits.items()
            }

        csi300_report = {
            "universe": "CSI300_CURRENT_CONSTITUENTS",
            "survivorship_bias_note": (
                "本统计使用当前沪深300成分股名单回溯 2021–2026 历史数据，存在幸存者偏差"
                "（历史上已被调出指数或退市的成分股未包含在样本中），结果应视为偏乐观上界。"
            ),
            "constituent_total": len(members),
            "constituent_loaded": len(csi_dfs),
            "patterns": csi_patterns,
        }

    payload = {
        "generated_at": datetime.now(MARKET_TZ).strftime("%Y-%m-%d %H:%M:%S %z"),
        "params": export_params_metadata(),
        "reference_stocks": ref_reports,
        "csi300_universe": csi300_report,
        "market_veto_sensitivity": veto_report,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved backtest results -> {output_path}")
    return payload


def _print_summary(payload: dict) -> None:
    print("\n================ REFERENCE STOCKS (FULL 2021-2026, HOLD vs BASELINE) ================")
    for code, rep in payload["reference_stocks"].items():
        print(f"\n{rep['name']} ({code}, {rep['board']}, range={rep['data_date_range']}):")
        for pkey in ("pattern_a", "pattern_b"):
            for split in ("in_sample", "out_of_sample", "full"):
                sp = rep["patterns"][pkey][split]["horizons"]
                h5 = sp["5d"]["hold"]
                h15 = sp["15d"]["hold"]
                s15 = sp["15d"]["stop_loss"]
                print(
                    f"  {pkey} [{split:13s}] "
                    f"5d: N={h5['pattern']['n']:2d} win={h5['pattern']['win_rate_pct']}%±{h5['pattern']['win_rate_ci95_pct']} "
                    f"(base {h5['baseline']['win_rate_pct']}%, diff {h5['diff']['win_rate_pp']}pp) | "
                    f"15d: win={h15['pattern']['win_rate_pct']}% (diff {h15['diff']['win_rate_pp']}pp, worst={h15['pattern']['worst_pct']}%) | "
                    f"15d-stop8%: win={s15['pattern']['win_rate_pct']}%, worst={s15['pattern']['worst_pct']}%, "
                    f"stop_slip_worst={s15['pattern']['worst_stop_slippage_pct']}%"
                )

    csi = payload.get("csi300_universe")
    if csi:
        print(f"\n================ CSI 300 ({csi['constituent_loaded']}/{csi['constituent_total']} loaded) ================")
        for pkey in ("pattern_a", "pattern_b"):
            for split in ("in_sample", "out_of_sample"):
                sp = csi["patterns"][pkey][split]["horizons"]
                h5 = sp["5d"]["hold"]
                h15 = sp["15d"]["hold"]
                s15 = sp["15d"]["stop_loss"]
                print(
                    f"  {pkey} [{split:13s}] "
                    f"5d: N={h5['pattern']['n']:4d} win={h5['pattern']['win_rate_pct']}%±{h5['pattern']['win_rate_ci95_pct']} "
                    f"(base {h5['baseline']['win_rate_pct']}%, diff {h5['diff']['win_rate_pp']}pp, med_diff {h5['diff']['median_pp']}pp) | "
                    f"15d: N={h15['pattern']['n']:4d} win={h15['pattern']['win_rate_pct']}%±{h15['pattern']['win_rate_ci95_pct']} "
                    f"(base {h15['baseline']['win_rate_pct']}%, diff {h15['diff']['win_rate_pp']}pp, p10={h15['pattern']['p10_pct']}%) | "
                    f"15d-stop8%: med={s15['pattern']['median_pct']}%, worst={s15['pattern']['worst_pct']}%"
                )

    veto = payload["market_veto_sensitivity"]
    print("\n================ MARKET VETO SENSITIVITY (CSI 300 000300) ================")
    for split in ("in_sample", "out_of_sample", "full"):
        sp = veto["splits"][split]
        h5 = sp["horizons"]["5d"]
        h15 = sp["horizons"]["15d"]
        print(
            f"  [{split:13s}] veto_days={sp['veto_active_days']}/{sp['total_trading_days']} ({sp['veto_active_pct']}%) | "
            f"5d veto={h5['veto_active']['win_rate_pct']}% (med {h5['veto_active']['median_pct']}%) vs normal={h5['veto_inactive']['win_rate_pct']}% (med {h5['veto_inactive']['median_pct']}%) | "
            f"15d veto={h15['veto_active']['win_rate_pct']}% (med {h15['veto_active']['median_pct']}%) vs normal={h15['veto_inactive']['win_rate_pct']}% (med {h15['veto_inactive']['median_pct']}%)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible v0.2 Batch 1 backtests.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-csi300", action="store_true")
    args = parser.parse_args()
    payload = run_all(output_path=args.output, max_workers=args.workers, skip_csi300=args.skip_csi300)
    _print_summary(payload)


if __name__ == "__main__":
    main()
