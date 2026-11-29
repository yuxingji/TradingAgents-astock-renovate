"""Reproducible CLI runner for v0.2 Batch 1.5 empirical backtests (back-adjusted hfq).

Runs on strictly positive back-adjusted (`hfq`) daily OHLCV to eliminate additive
forward-adjusted (`qfq`) return distortion on high-dividend stocks:
1. Reference 3 stocks (胜宏科技 300476, 中芯国际 688981, 江波龙 301308).
2. Current CSI 300 constituents (noting survivorship bias) with monthly block
   bootstrap 95% CIs and 10cm/20cm board slippage breakdowns.
3. Market Veto (`veto_active`) sensitivity study on CSI 300 (`000300`).

Saves structured JSON results to `reports/backtest_results.json`.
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

DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "backtest_results.json"


def _fetch_one_hfq(client: AShareDataClient, code: str, years: int) -> tuple[str, pd.DataFrame]:
    try:
        df, _ = client.fetch_daily_kline(code=code, years=years, adjust="hfq")
        return code, df
    except Exception:
        return code, pd.DataFrame()


def run_all(output_path: Path = DEFAULT_OUTPUT, max_workers: int = 12, skip_csi300: bool = False) -> dict:
    client = AShareDataClient()
    years = 6

    print("[1/3] Fetching 4 major indices for Market Veto sensitivity study...")
    index_dfs: dict[str, tuple[str, pd.DataFrame]] = {}
    for code, name, t_sym, em_secid in MAJOR_INDICES:
        df, _ = client.fetch_daily_kline(
            code=code,
            years=years,
            is_index=True,
            tencent_symbol=t_sym,
            em_secid=em_secid,
            adjust="qfq",  # indices have no dividends
        )
        if not df.empty:
            index_dfs[code] = (name, df)
    veto_report = evaluate_market_veto_sensitivity(index_dfs, target_index_code="000300")

    print("[2/3] Evaluating 3 reference stocks on back-adjusted (hfq) K-lines...")
    ref_reports: dict[str, dict] = {}
    for code, name in REFERENCE_STOCKS:
        df, _ = client.fetch_daily_kline(code=code, years=years, adjust="hfq")
        if not df.empty:
            ref_reports[code] = evaluate_stock_full_report(code, name, df)

    csi300_report: dict | None = None
    if not skip_csi300:
        members = client.fetch_csi300_constituents()
        print(f"[3/3] Fetching {len(members)} current CSI 300 constituents (hfq, {max_workers} workers)...")
        csi_dfs: dict[str, pd.DataFrame] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_fetch_one_hfq, client, code, years) for code, _ in members]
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

        # Aggregate empirical p95/avg/worst stop slippage by board from unbiased full-window
        # CSI 300 15d stop-loss baseline (all triggered stops across all 300 stocks, no pattern skew)
        board_slippage: dict[str, dict[str, float | int | str]] = {}
        ref_by_board = csi_patterns["pattern_a"]["full"]["horizons"]["15d"]["stop_loss"].get("by_board", {})
        for b_grp in ("10cm", "20cm"):
            b_entry = ref_by_board.get(b_grp)
            if b_entry and b_entry["baseline"]["stop_triggered_count"] > 0:
                b_stats = b_entry["baseline"]
                board_slippage[b_grp] = {
                    "p95_stop_slippage_pct": float(b_stats.get("p95_stop_slippage_pct", 0.0)),
                    "avg_stop_slippage_pct": float(b_stats.get("avg_stop_slippage_pct", 0.0)),
                    "worst_stop_slippage_pct": float(b_stats.get("worst_stop_slippage_pct", 0.0)),
                    "triggered_stop_count": int(b_stats.get("stop_triggered_count", 0)),
                    "source": "csi300_baseline_15d_stop8_full",
                }

        csi300_report = {
            "universe": "CSI300_CURRENT_CONSTITUENTS",
            "price_adjustment": "hfq",
            "survivorship_bias_note": (
                "本统计使用当前沪深300成分股名单回溯 2021–2026 后复权（hfq）历史数据，存在幸存者偏差"
                "（历史上已被调出指数或退市的成分股未包含在样本中），结果应视为偏乐观上界。"
            ),
            "constituent_total": len(members),
            "constituent_loaded": len(csi_dfs),
            "empirical_board_stop_slippage": board_slippage,
            "patterns": csi_patterns,
        }

    payload = {
        "generated_at": datetime.now(MARKET_TZ).strftime("%Y-%m-%d %H:%M:%S %z"),
        "price_adjustment": "hfq",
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
    csi = payload.get("csi300_universe")
    if csi:
        print(f"\n================ CSI 300 ({csi['constituent_loaded']}/{csi['constituent_total']} loaded, hfq) ================")
        print("Empirical board stop slippage:", csi.get("empirical_board_stop_slippage"))
        for pkey in ("pattern_a", "pattern_b"):
            for split in ("in_sample", "out_of_sample"):
                sp = csi["patterns"][pkey][split]["horizons"]
                h15 = sp["15d"]["hold"]
                s15 = sp["15d"]["stop_loss"]
                p = h15["pattern"]
                b = h15["baseline"]
                d = h15["diff"]
                print(
                    f"  {pkey} [{split:13s}] 15d-hold: N={p['n']} dates={p['distinct_signal_dates']} "
                    f"top3m={p['top3_months_share_pct']}% | win={p['win_rate_pct']}% CI={p['win_rate_ci95_range']} "
                    f"(base {b['win_rate_pct']}%) | mean_diff={d['mean_pp']:+.2f}pp med_diff={d['median_pp']:+.2f}pp "
                    f"date_eq_mean={p['date_equal_mean_pct']}% | confirmed={h15['statistically_confirmed']} | "
                    f"15d-stop8%: worst={s15['pattern']['worst_pct']}%, ld_blocked={s15['pattern']['limit_down_blocked_trades']}"
                )

    print("\n================ REFERENCE STOCKS (hfq, 15d hold & stop8%) ================")
    for code, rep in payload["reference_stocks"].items():
        print(f"{rep['name']} ({code}, {rep['board']}):")
        for pkey in ("pattern_a", "pattern_b"):
            for split in ("in_sample", "out_of_sample"):
                sp = rep["patterns"][pkey][split]["horizons"]
                h15 = sp["15d"]["hold"]
                s15 = sp["15d"]["stop_loss"]
                p = h15["pattern"]
                d = h15["diff"]
                print(
                    f"  {pkey} [{split:13s}] N={p['n']:2d} win={p['win_rate_pct']}% CI={p['win_rate_ci95_range']} "
                    f"mean_diff={d['mean_pp']}pp med_diff={d['median_pp']}pp | "
                    f"stop8% worst={s15['pattern']['worst_pct']}% slip_worst={s15['pattern']['worst_stop_slippage_pct']}%"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible v0.2 Batch 1.5 backtests (hfq).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--skip-csi300", action="store_true")
    args = parser.parse_args()
    payload = run_all(output_path=args.output, max_workers=args.workers, skip_csi300=args.skip_csi300)
    _print_summary(payload)


if __name__ == "__main__":
    main()
