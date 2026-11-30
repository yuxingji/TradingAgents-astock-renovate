"""Unit & API tests for Batch 6 PIT fundamentals, PE/PB valuation anchors & LLM numeric fact-checker."""

from __future__ import annotations

import json
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from renovate.ai.diagnosis import run_anti_sycophancy_diagnosis, verify_llm_numbers_against_payload
from renovate.analytics.valuation import build_valuation_analysis, evaluate_financial_red_flags
from renovate.api.app import create_app
from renovate.config import AppConfig
from renovate.data.models import (
    AnalysisResponse,
    ChipMigration,
    CyqSnapshot,
    CyqTimeframeResult,
    FinancialPeriodItem,
    MarketWeather,
    PositionAssessment,
    PositionSizingPlan,
    PullbackVsBreakdown,
    QuoteSnapshot,
    RiskDashboard,
    RiskRewardPlan,
    StockExtras,
)
from renovate.storage.journal import PaperTradeJournal


def _make_val_history(
    n_days: int = 200,
    pe_base: float = 20.0,
    pb_base: float = 3.0,
    close_end: float = 100.0,
    board_name: str = "白酒",
    end_date: str = "2026-11-30",
    latest_pe: float | None = None,
    latest_pb: float | None = None,
) -> list[dict]:
    dates = pd.bdate_range(end=end_date, periods=n_days)
    rows = []
    # Smoothly span multiples around base so percentiles are deterministic
    pe_grid = np.linspace(pe_base * 0.75, pe_base * 1.25, n_days)
    pb_grid = np.linspace(pb_base * 0.75, pb_base * 1.25, n_days)
    for i, d in enumerate(dates):
        pe_v = float(pe_grid[i])
        pb_v = float(pb_grid[i])
        if i == n_days - 1:
            if latest_pe is not None:
                pe_v = latest_pe
            if latest_pb is not None:
                pb_v = latest_pb
        rows.append(
            {
                "date": d.strftime("%Y-%m-%d"),
                "close": close_end,
                "pe_ttm": round(pe_v, 3),
                "pb_mrq": round(pb_v, 3),
                "ps_ttm": 5.2,
                "pcf_ocf_ttm": 18.5,
                "total_mcap_yi": 1500.0,
                "board_name": board_name,
            }
        )
    return rows


def _make_kline(close_end: float = 100.0, end_date: str = "2026-11-30", n: int = 80) -> pd.DataFrame:
    dates = pd.bdate_range(end=end_date, periods=n)
    return pd.DataFrame(
        {
            "date": [d.strftime("%Y-%m-%d") for d in dates],
            "open": [close_end] * n,
            "high": [close_end * 1.01] * n,
            "low": [close_end * 0.99] * n,
            "close": [close_end] * n,
            "volume": [100000.0] * n,
            "amount": [1e9] * n,
            "pct_chg": [0.0] * n,
            "turnover_pct": [1.2] * n,
        }
    )


class _ValStubClient:
    def __init__(
        self,
        code: str,
        name: str,
        fin_rows: list[dict],
        val_rows: list[dict],
        cons_data: dict | None = None,
        close_end: float = 100.0,
        end_date: str = "2026-11-30",
    ):
        self._code = code
        self._name = name
        self._fin_rows = fin_rows
        self._val_rows = val_rows
        self._cons_data = cons_data
        self._close_end = close_end
        self._end_date = end_date

    def resolve_ticker(self, user_input: str):
        if user_input == "510300":
            return "510300", "沪深300ETF"
        return self._code, self._name

    def fetch_daily_kline(self, code: str, as_of_date: str | None = None, years: int = 1, **kwargs):
        end = as_of_date or self._end_date
        return _make_kline(self._close_end, end_date=end), False

    def fetch_financial_statements(self, code: str, as_of_date: str | None = None, max_periods: int = 8):
        # Deliberately return unfiltered rows too to verify engine enforces NOTICE_DATE <= cutoff!
        return list(self._fin_rows)

    def fetch_valuation_history(self, code: str, as_of_date: str | None = None, years: int = 5):
        return list(self._val_rows)

    def fetch_consensus_eps(self, code: str, as_of_date: str | None = None):
        return self._cons_data

    def fetch_stock_boards(self, code: str):
        return [], []


def test_pit_alignment_filters_strictly_by_notice_date_not_report_date():
    fin_rows = [
        # Q3 report ended 2026-09-30, announced 2026-10-30 -> MUST NOT appear on 2026-10-20!
        {
            "report_date": "2026-09-30",
            "notice_date": "2026-10-30",
            "report_name": "2026三季报",
            "revenue_yi": 200.0,
            "revenue_yoy_pct": 18.0,
            "net_profit_yi": 45.0,
            "net_profit_yoy_pct": 20.0,
            "deduct_profit_yi": 44.0,
            "deduct_profit_yoy_pct": 19.0,
            "gross_margin_pct": 55.0,
            "net_margin_pct": 22.5,
            "roe_pct": 18.0,
            "ocf_yi": 40.0,
            "ocf_to_net_profit": 0.89,
            "debt_ratio_pct": 25.0,
            "eps": 3.5,
            "bps": 20.0,
        },
        # Missing notice_date -> MUST be skipped!
        {
            "report_date": "2026-06-30",
            "notice_date": "",
            "report_name": "2026中报(缺公告日)",
            "revenue_yi": 130.0,
            "net_profit_yi": 30.0,
        },
        # H1 report announced 2026-08-25 -> MUST appear on 2026-10-20!
        {
            "report_date": "2026-06-30",
            "notice_date": "2026-08-25",
            "report_name": "2026中报",
            "revenue_yi": 130.0,
            "revenue_yoy_pct": 12.0,
            "net_profit_yi": 30.0,
            "net_profit_yoy_pct": 15.0,
            "deduct_profit_yi": 29.0,
            "deduct_profit_yoy_pct": 14.0,
            "gross_margin_pct": 54.0,
            "net_margin_pct": 23.0,
            "roe_pct": 12.0,
            "ocf_yi": 28.0,
            "ocf_to_net_profit": 0.93,
            "debt_ratio_pct": 24.0,
            "eps": 2.3,
            "bps": 19.0,
        },
    ]
    val_rows = _make_val_history(200, pe_base=24.0, pb_base=6.0, close_end=1500.0, board_name="白酒", end_date="2026-11-30")
    cons = {"org_count": 30, "buy_count": 25, "add_count": 5, "neutral_count": 0, "items": [{"year": 2026, "year_mark": "E", "eps": 72.0}]}
    stub = _ValStubClient("600519", "贵州茅台", fin_rows, val_rows, cons_data=cons, close_end=1500.0)

    # On 2026-10-20 (before Q3 notice_date 2026-10-30), Q3 MUST NOT leak and consensus MUST be disabled!
    r_before = build_valuation_analysis(stub, "600519", as_of_date="2026-10-20")  # type: ignore[arg-type]
    assert r_before.is_historical is True
    assert r_before.latest_report_name == "2026中报"
    assert r_before.latest_notice_date == "2026-08-25"
    assert all(p.notice_date <= "2026-10-20" for p in r_before.financial_periods)
    assert len(r_before.financial_periods) == 1
    assert r_before.consensus.available is False
    assert r_before.consensus.items == []
    assert "历史回放日期" in r_before.consensus.note

    # On 2026-10-30 (on Q3 notice_date), Q3 appears cleanly!
    r_on = build_valuation_analysis(stub, "600519", as_of_date="2026-10-30")  # type: ignore[arg-type]
    assert r_on.latest_report_name == "2026三季报"
    assert r_on.latest_notice_date == "2026-10-30"
    assert len(r_on.financial_periods) == 2


def test_valuation_applicability_flags_high_growth_cyclical_loss_and_normal():
    # 1. High-growth stock (中际旭创 style: net profit YoY +215%) -> PE marked distorted_high_growth
    fin_growth = [
        {
            "report_date": "2026-09-30",
            "notice_date": "2026-10-30",
            "report_name": "2026三季报",
            "revenue_yi": 250.0,
            "revenue_yoy_pct": 115.0,
            "net_profit_yi": 65.0,
            "net_profit_yoy_pct": 215.0,
            "deduct_profit_yi": 64.0,
            "ocf_yi": 55.0,
            "ocf_to_net_profit": 0.85,
            "debt_ratio_pct": 23.5,
        }
    ]
    val_growth = _make_val_history(200, pe_base=30.0, pb_base=6.0, close_end=532.19, board_name="通信设备", latest_pe=24.20, latest_pb=6.64)
    cons_growth = {"org_count": 26, "buy_count": 21, "add_count": 5, "neutral_count": 0, "items": [{"year": 2026, "year_mark": "E", "eps": 29.15}]}
    r_g = build_valuation_analysis(_ValStubClient("300308", "中际旭创", fin_growth, val_growth, cons_growth, 532.19), "300308")  # type: ignore[arg-type]
    assert r_g.pe_anchor.applicability == "distorted_high_growth"
    assert r_g.pe_anchor.applicability_label == "高速成长失真"
    assert r_g.consensus.available is True
    assert r_g.consensus.org_count == 26
    assert r_g.consensus.items[0].implied_pe == round(532.19 / 29.15, 2)

    # 2. Cyclical stock (中国神华 style: 煤炭开采) -> PE marked distorted_cyclical & primary switches to PB_MRQ!
    fin_cyc = [
        {
            "report_date": "2026-09-30",
            "notice_date": "2026-10-28",
            "report_name": "2026三季报",
            "revenue_yi": 2500.0,
            "revenue_yoy_pct": -5.0,
            "net_profit_yi": 450.0,
            "net_profit_yoy_pct": -8.0,
            "deduct_profit_yi": 445.0,
            "ocf_yi": 600.0,
            "ocf_to_net_profit": 1.33,
            "debt_ratio_pct": 24.0,
        }
    ]
    val_cyc = _make_val_history(200, pe_base=14.0, pb_base=2.0, close_end=50.35, board_name="煤炭开采", latest_pe=20.05, latest_pb=2.46)
    r_c = build_valuation_analysis(_ValStubClient("601088", "中国神华", fin_cyc, val_cyc, None, 50.35), "601088")  # type: ignore[arg-type]
    assert r_c.is_cyclical_industry is True
    assert r_c.pe_anchor.applicability == "distorted_cyclical"
    assert r_c.primary_anchor_metric == "PB_MRQ"
    assert r_c.pb_anchor.implied_price_p50 is not None

    # 3. Loss-making stock (牧原股份 style: PE_TTM = -28.31) -> PE not_applicable_loss, implied prices None, primary PB_MRQ!
    fin_loss = [
        {
            "report_date": "2026-09-30",
            "notice_date": "2026-10-29",
            "report_name": "2026三季报",
            "revenue_yi": 900.0,
            "revenue_yoy_pct": -10.0,
            "net_profit_yi": -15.0,
            "net_profit_yoy_pct": -120.0,
            "deduct_profit_yi": -18.0,
            "debt_ratio_pct": 62.0,
        }
    ]
    val_loss = _make_val_history(200, pe_base=18.0, pb_base=3.0, close_end=42.22, board_name="养殖业", latest_pe=-28.31, latest_pb=3.19)
    r_l = build_valuation_analysis(_ValStubClient("002714", "牧原股份", fin_loss, val_loss, None, 42.22), "002714")  # type: ignore[arg-type]
    assert r_l.pe_anchor.applicability == "not_applicable_loss"
    assert r_l.pe_anchor.implied_price_p25 is None
    assert r_l.pe_anchor.implied_price_p50 is None
    assert r_l.pe_anchor.implied_price_p75 is None
    assert r_l.primary_anchor_metric == "PB_MRQ"
    assert any(f.code == "FIN_LOSS_MAKING" for f in r_l.financial_red_flags)

    # 4. Normal steady stock -> PE normal, primary PE_TTM, exact implied price math
    fin_norm = [
        {
            "report_date": "2026-09-30",
            "notice_date": "2026-10-25",
            "report_name": "2026三季报",
            "revenue_yi": 1200.0,
            "revenue_yoy_pct": 12.0,
            "net_profit_yi": 600.0,
            "net_profit_yoy_pct": 14.0,
            "deduct_profit_yi": 598.0,
            "ocf_yi": 580.0,
            "ocf_to_net_profit": 0.97,
            "debt_ratio_pct": 15.0,
        }
    ]
    val_norm = _make_val_history(200, pe_base=25.0, pb_base=8.0, close_end=1500.0, board_name="白酒", latest_pe=25.0, latest_pb=8.0)
    r_n = build_valuation_analysis(_ValStubClient("600519", "贵州茅台", fin_norm, val_norm, None, 1500.0), "600519")  # type: ignore[arg-type]
    assert r_n.pe_anchor.applicability == "normal"
    assert r_n.primary_anchor_metric == "PE_TTM"
    assert abs((r_n.pe_anchor.implied_price_p50 or 0.0) - 1500.0) < 10.0


def test_financial_red_flags_detects_weak_quality_and_exempts_banks_from_debt_ratio():
    bad_periods = [
        FinancialPeriodItem(
            report_date="2026-09-30",
            notice_date="2026-10-29",
            report_name="2026三季报",
            revenue_yi=50.0,
            revenue_yoy_pct=-25.0,
            net_profit_yi=5.0,
            net_profit_yoy_pct=-35.0,
            deduct_profit_yi=2.0,  # 40% < 70%
            gross_margin_pct=20.0,
            ocf_yi=1.0,
            ocf_to_net_profit=0.20,  # < 0.50
            debt_ratio_pct=82.5,  # >= 80%
        ),
        FinancialPeriodItem(
            report_date="2025-09-30",
            notice_date="2025-10-28",
            report_name="2025三季报",
            gross_margin_pct=28.0,  # -8pct drop!
        ),
    ]
    flags_ind = evaluate_financial_red_flags(bad_periods, industry_name="消费电子")
    codes_ind = {f.code for f in flags_ind}
    assert {
        "FIN_NON_RECURRING_PROFIT",
        "FIN_PROFIT_DROP_SHARP",
        "FIN_REVENUE_CONTRACTION",
        "FIN_WEAK_CASHFLOW",
        "FIN_HIGH_DEBT_RATIO",
        "FIN_MARGIN_COMPRESSION",
    }.issubset(codes_ind)

    # Bank MUST be exempted from debt ratio and OCF/net-profit ratio flags
    flags_bank = evaluate_financial_red_flags(bad_periods, industry_name="股份制银行")
    codes_bank = {f.code for f in flags_bank}
    assert "FIN_HIGH_DEBT_RATIO" not in codes_bank
    assert "FIN_WEAK_CASHFLOW" not in codes_bank


def test_api_valuation_standalone_endpoint_and_analyze_isolation(tmp_path: Path):
    fin_rows = [
        {
            "report_date": "2026-09-30",
            "notice_date": "2026-10-30",
            "report_name": "2026三季报",
            "revenue_yi": 250.0,
            "revenue_yoy_pct": 110.0,
            "net_profit_yi": 65.0,
            "net_profit_yoy_pct": 210.0,
            "deduct_profit_yi": 64.0,
            "ocf_yi": 58.0,
            "ocf_to_net_profit": 0.89,
            "debt_ratio_pct": 23.5,
        }
    ]
    val_rows = _make_val_history(200, pe_base=30.0, pb_base=6.0, close_end=532.19, board_name="通信设备", latest_pe=24.20, latest_pb=6.64)
    stub = _ValStubClient("300308", "中际旭创", fin_rows, val_rows, None, 532.19)
    cfg = AppConfig(cache_db_path=tmp_path / "c.sqlite3", journal_db_path=tmp_path / "j.sqlite3")
    app = create_app(config=cfg, data_client=stub, journal=PaperTradeJournal(cfg.journal_db_path))  # type: ignore[arg-type]
    tc = TestClient(app)

    r_ok = tc.get("/api/valuation?ticker=300308")
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["code"] == "300308"
    assert body["pe_anchor"]["applicability"] == "distorted_high_growth"
    assert "推荐" not in r_ok.text
    emoji_re = re.compile(r"[\U0001F000-\U0001FAFF\u2300-\u23FF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]")
    assert not emoji_re.search(r_ok.text)

    # ETF rejected cleanly with 400
    r_etf = tc.get("/api/valuation?ticker=510300")
    assert r_etf.status_code == 400

    # Confirm AnalysisResponse schema was NOT polluted with valuation anchors
    assert "pe_anchor" not in AnalysisResponse.model_fields
    assert "valuation" not in AnalysisResponse.model_fields


def test_llm_numeric_fact_checker_catches_hallucinations_and_passes_grounded_numbers():
    payload = {
        "stock": {"code": "300308", "name": "中际旭创", "as_of_date": "2026-11-30"},
        "risk_dashboard": {
            "invalidation_price": 465.10,
            "risk_reward": {"risk_reward_ratio": 1.85, "stop_price": 465.10, "target_1": 620.00},
            "position_sizing": {"max_position_pct": 7.0},
        },
        "fundamentals_and_valuation": {
            "current_price": 532.19,
            "pe_anchor": {"current_multiple": 24.20, "p50_multiple": 31.50, "implied_price_p50": 692.73},
            "consensus_separate": {"org_count": 26, "items": [{"year": 2026, "eps": 29.15, "implied_pe": 18.26}]},
        },
    }

    # 1. Grounded text with dates, indicator labels, timeframes & rounded payload numbers -> 0 unverified!
    grounded = (
        "300308 在 2026-11-30 收盘 532.2 元，位于 MA20 上方；按 1倍ATR 止损位 465.10 元计算，"
        "盈亏比 1.85，仓位上限 7.0%。近 3-5年 历史 PE-TTM 为 24.2 倍（50%分位 31.5 倍），"
        "2026年 卖方一致预期 EPS 29.15 元（对应 PE 18.26 倍）。"
    )
    checked_ok, bad_ok = verify_llm_numbers_against_payload(grounded, payload)
    assert bad_ok == []
    assert "[未核验]" not in checked_ok

    # 2. Text containing fabricated target price (888 元), fake win rate (78.5%) & fake EPS (45.6 元) -> ALL caught!
    hallucinated = (
        "综合判断目标价 888 元，历史胜率高达 78.5%，预计明年 EPS 达到 45.6 元，"
        "而事实止损价为 465.10 元。"
    )
    checked_bad, bad_list = verify_llm_numbers_against_payload(hallucinated, payload)
    assert "888 元" in bad_list
    assert "78.5%" in bad_list
    assert "45.6 元" in bad_list
    assert "465.10 元" not in bad_list
    assert "888 元[未核验]" in checked_bad
    assert "78.5%[未核验]" in checked_bad
    assert "45.6 元[未核验]" in checked_bad
    assert "465.10 元[未核验]" not in checked_bad


def test_run_anti_sycophancy_diagnosis_flags_unverified_numbers_end_to_end():
    snap = CyqSnapshot(
        date="2026-11-30",
        close=532.19,
        profit_ratio=62.5,
        avg_cost=495.0,
        main_peak_price=500.0,
        concentration_90=18.2,
        concentration_70=12.0,
        p5=420.0,
        p15=450.0,
        p50=495.0,
        p85=540.0,
        p95=560.0,
        upper_trap_ratio=12.4,
        lower_support_ratio=45.0,
        bins=[],
    )
    cyq_res = CyqTimeframeResult(
        key="mid",
        label="中期(1年)",
        window_bars=250,
        decay_factor=0.985,
        price_grid=[],
        latest=snap,
        peak_zones=[],
        migration=ChipMigration(
            lookback_days=20,
            low_zone_prev_pct=40.0,
            low_zone_curr_pct=42.0,
            low_zone_delta_pct=2.0,
            high_zone_prev_pct=15.0,
            high_zone_curr_pct=14.0,
            high_zone_delta_pct=-1.0,
            status="neutral",
            summary="筹码温和换手",
        ),
        history_snapshots=[],
    )
    analysis = AnalysisResponse(
        code="300308",
        name="中际旭创",
        as_of_date="2026-11-30",
        is_historical=False,
        quote=QuoteSnapshot(code="300308", name="中际旭创", price=532.19),
        market_weather=MarketWeather(
            as_of_date="2026-11-30",
            regime="caution",
            regime_label="震荡中性",
            veto_active=False,
            veto_banner="",
            is_acute_crash_day=False,
            regime_position_cap_pct=15.0,
        ),
        extras=StockExtras(),
        kline=[],
        cyq={"mid_1y": cyq_res},
        risk=RiskDashboard(
            overall_light="yellow",
            overall_label="中性观察",
            overall_headline="箱体震荡观察",
            left_side_blocked=False,
            right_side_conditions=[],
            pullback_vs_breakdown=PullbackVsBreakdown(
                verdict="neutral_consolidation",
                verdict_label="震荡整理",
                risk_level="yellow",
                summary="箱体震荡",
                checklist=[],
            ),
            hard_warnings=[],
            invalidation_price=465.10,
            risk_reward=RiskRewardPlan(
                current_price=532.19,
                stop_price=465.10,
                atr14_pct=6.3,
                target_1=620.00,
                upside_pct=16.5,
                downside_pct=12.6,
                risk_reward_ratio=1.31,
            ),
            position_sizing=PositionSizingPlan(
                max_position_pct=7.0,
                market_regime_cap_pct=15.0,
                risk_budget_cap_pct=7.0,
                effective_risk_dist_pct=13.6,
                board_name="创业板",
                board_group="20cm",
                board_limit_pct=20,
                binding_constraint="risk_budget",
            ),
            position_assessment=PositionAssessment(
                holding_status="watching",
                zone_description="震荡区间",
                action_rule="严控仓位",
            ),
        ),
        llm_configured=True,
    )

    fake_llm_json = json.dumps(
        {
            "red_team_risks": [
                "跌破 465.10 元止损位将触发下行风险",
                "历史回测胜率仅 77.7%（编造数字）",
                "上方套牢筹码 12.4%",
            ],
            "chip_interpretation": "当前获利盘 62.5%，筹码均价 495.0 元。",
            "valuation_interpretation": "未提供财报与估值数据",
            "invalidation_rule": "跌破 465.10 元必须认错止损。",
            "action_plan": "目标先看 999 元，仓位不超过 7.0%。",
        },
        ensure_ascii=False,
    )
    fake_resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=fake_llm_json))])

    with patch("renovate.ai.diagnosis.OpenAI") as mock_oai:
        mock_oai.return_value.chat.completions.create.return_value = fake_resp
        res = run_anti_sycophancy_diagnosis(
            analysis=analysis,
            config=AppConfig(llm_api_key="test-key"),
        )

    assert "77.7%" in res.unverified_numbers
    assert "999 元" in res.unverified_numbers
    assert "465.10 元" not in res.unverified_numbers
    assert "77.7%[未核验]" in res.red_team_risks[1]
    assert "999 元[未核验]" in res.action_plan
    assert "【数字核验提示】" in res.action_plan


def test_fact_checker_typed_buckets_block_cross_unit_and_random_1000_false_pass_under_5pct():
    # Realistic full blind payload with ~120+ values across all categories + verbose prose strings
    full_payload = {
        "stock": {"code": "300308", "name": "中际旭创", "as_of_date": "2026-11-30"},
        "market_weather": {
            "regime": "caution",
            "regime_position_cap_pct": 10.0,
            "advance_ratio_pct": 48.3,
            "signals": ["沪深300跌破20日均线，上方15%阻力明显，过去5年胜率仅42%"],
        },
        "cyq_summary": {
            "mid": {
                "close": 532.19,
                "profit_ratio_pct": 62.5,
                "avg_cost": 495.40,
                "main_peak_price": 500.20,
                "concentration_90_pct": 18.2,
                "upper_trap_15pct_ratio": 12.4,
                "lower_support_15pct_ratio": 45.1,
                "migration_summary": "近20日低位筹码变动+3.7%，高位筹码增加+8.9%",
            }
        },
        "risk_dashboard": {
            "invalidation_price": 461.66,
            "support_zone": [455.0, 470.0],
            "resistance_zone": [608.76, 645.20],
            "risk_reward": {
                "current_price": 532.19,
                "stop_price": 461.66,
                "target_1": 608.76,
                "upside_pct": 14.39,
                "downside_pct": 13.25,
                "risk_reward_ratio": 1.09,
                "atr14_pct": 6.42,
            },
            "position_sizing": {
                "max_position_pct": 7.0,
                "market_regime_cap_pct": 10.0,
                "risk_budget_cap_pct": 7.0,
                "effective_risk_dist_pct": 14.29,
                "empirical_p95_slippage_pct": 1.04,
            },
            "hard_warnings": [
                {"severity": "yellow", "title": "现金流偏弱", "metric": "现金流/净利 0.36x", "detail": "低于 0.50 倍"}
            ],
        },
        "fundamentals_and_valuation": {
            "current_price": 532.19,
            "total_market_cap_yi": 6268.72,
            "float_market_cap_a_yi": 5906.97,
            "pe_anchor": {
                "current_multiple": 24.20,
                "current_percentile_pct": 18.9,
                "p25_multiple": 26.95,
                "p50_multiple": 43.61,
                "p75_multiple": 62.08,
                "implied_price_p25": 592.67,
                "implied_price_p50": 959.04,
                "implied_price_p75": 1365.22,
            },
            "pb_anchor": {
                "current_multiple": 6.64,
                "current_percentile_pct": 45.6,
                "p25_multiple": 3.61,
                "p50_multiple": 7.01,
                "p75_multiple": 10.19,
                "implied_price_p25": 289.34,
                "implied_price_p50": 561.85,
                "implied_price_p75": 816.72,
            },
            "ps_ttm": 7.57,
            "pcf_ocf_ttm": 46.61,
            "financial_periods_recent": [
                {
                    "revenue_yi": 412.50,
                    "revenue_yoy_pct": 115.20,
                    "net_profit_yi": 222.38,
                    "net_profit_yoy_pct": 211.81,
                    "gross_margin_pct": 38.45,
                    "net_margin_pct": 53.91,
                    "roe_pct": 44.26,
                    "roe_ttm_pct": 37.85,
                    "roe_single_q_pct": 11.98,
                    "debt_ratio_pct": 23.46,
                    "eps": 19.12,
                    "bps": 80.11,
                }
            ],
            "consensus_separate": {
                "org_count": 26,
                "items": [{"year": 2026, "eps": 29.152, "implied_pe": 18.26}],
            },
        },
    }

    # 1. Specific regression checks from Claude review:
    # - Fabricated "ROE 52%", "1200 元", "35 倍", "999 亿" MUST all be caught!
    # - Cross-unit leak: PE=24.20 is in `multiple`, so "ROE 24.2%" and "24.2 元" MUST be caught!
    # - Prose number "42%" inside `signals` MUST NOT pollute `pct` bucket!
    for bad_phrase in ("ROE 52%", "目标价 1200 元", "估值 35 倍", "营收 999 亿", "ROE 24.2%", "支撑价 24.2 元", "胜率 42%"):
        _, bad = verify_llm_numbers_against_payload(bad_phrase, full_payload)
        assert len(bad) == 1, f"Expected fabricated phrase `{bad_phrase}` to be flagged, got {bad}"

    # 2. Untyped small integer < 10 and year pass cleanly; grounded typed numbers (incl. symmetric "PE 24 倍") pass cleanly
    _, ok_bad = verify_llm_numbers_against_payload(
        "共 3 项风险，当前 PE 24 倍，2026 年一致预期 EPS 29.15 元（对应 PE 18.26 倍），A股流通市值 5907 亿，ROE 44.26%，止损 461.66 元。",
        full_payload,
    )
    assert ok_bad == []

    # 3. Monte Carlo test: 1,000 random numbers across %, 元, 倍, 亿, and untyped (>= 10) -> false pass rate MUST be < 5%!
    rng = np.random.default_rng(20261201)
    false_passes = 0
    total = 1000
    for i in range(total):
        bucket = i % 5
        if bucket == 0:  # % (mix of integers & 1-decimal)
            v = int(rng.integers(1, 150)) if (i % 2 == 0) else round(float(rng.uniform(0.5, 150.0)), 1)
            phrase = f"指标变化 {v}%"
        elif bucket == 1:  # 元 price
            v = round(float(rng.uniform(10.0, 1500.0)), 2)
            phrase = f"参考价 {v} 元"
        elif bucket == 2:  # 倍 multiple
            v = round(float(rng.uniform(1.5, 100.0)), 1)
            phrase = f"估值倍数 {v} 倍"
        elif bucket == 3:  # 亿 amount
            v = round(float(rng.uniform(5.0, 8000.0)), 1)
            phrase = f"资金规模 {v} 亿"
        else:  # untyped >= 10
            v = round(float(rng.uniform(10.5, 999.9)), 1)
            phrase = f"测算值 {v}"
        _, bad = verify_llm_numbers_against_payload(phrase, full_payload)
        if not bad:
            false_passes += 1

    false_pass_rate = false_passes / total
    assert false_pass_rate < 0.05, f"False pass rate {false_pass_rate:.2%} ({false_passes}/{total}) exceeded 5%!"

    # 4. Dedicated integer-multiple check (5..80): ONLY current PE/PB allow int rounding -> false pass MUST be < 5%!
    #    - "PE 24 倍" (current_multiple=24.20) MUST pass
    #    - "44 倍" (near p50_multiple=43.61) and "18 倍" (near consensus implied_pe=18.26) MUST be flagged!
    _, ok_cur_pe = verify_llm_numbers_against_payload("当前 PE 24 倍", full_payload)
    assert ok_cur_pe == []
    for bad_int_mult in ("历史中位 44 倍", "一致预期 18 倍", "估值 35 倍"):
        _, bad_m = verify_llm_numbers_against_payload(bad_int_mult, full_payload)
        assert len(bad_m) == 1, f"Expected `{bad_int_mult}` to be flagged, got {bad_m}"

    int_mult_fp = 0
    for _ in range(1000):
        v_int = int(rng.integers(5, 81))
        _, bad_m = verify_llm_numbers_against_payload(f"估值 {v_int} 倍", full_payload)
        if not bad_m:
            int_mult_fp += 1
    assert int_mult_fp / 1000 < 0.05, f"Integer multiple false-pass {int_mult_fp}/1000 exceeded 5%!"


def test_bps_jump_note_cyclical_keywords_market_cap_scope_and_roe_ttm(tmp_path: Path):
    from renovate.analytics.valuation import is_cyclical_industry
    from renovate.data.client import AShareDataClient

    # 1. Expanded cyclical keywords (without needing a loss-making period!)
    for ind in ("养殖业", "生猪养殖", "基础化工", "铜", "锂", "稀土", "小金属", "能源金属"):
        assert is_cyclical_industry(ind), f"{ind} should be classified as cyclical"

    # 2. BPS jump (35.74 -> 80.11, +124.1%) emits explicit warning in pb_anchor.applicability_note & float_market_cap_a_yi
    fin_jump = [
        {
            "report_date": "2026-09-30",
            "notice_date": "2026-10-30",
            "report_name": "2026三季报",
            "revenue_yi": 412.5,
            "revenue_yoy_pct": 115.0,
            "net_profit_yi": 222.38,
            "net_profit_yoy_pct": 211.8,
            "deduct_profit_yi": 220.0,
            "bps": 80.11,
            "roe_pct": 44.26,
            "roe_ttm_pct": 37.85,
            "roe_single_q_pct": 11.98,
        },
        {
            "report_date": "2026-06-30",
            "notice_date": "2026-08-22",
            "report_name": "2026中报",
            "revenue_yi": 250.0,
            "net_profit_yi": 136.51,
            "bps": 35.74,
            "roe_pct": 37.62,
        },
    ]
    val_rows = _make_val_history(200, pe_base=30.0, pb_base=6.0, close_end=532.19, board_name="通信设备", latest_pe=24.20, latest_pb=6.64)
    val_rows[-1]["total_mcap_yi"] = 6268.72
    val_rows[-1]["float_mcap_a_yi"] = 5906.97
    res = build_valuation_analysis(_ValStubClient("300308", "中际旭创", fin_jump, val_rows, None, 532.19), "300308")  # type: ignore[arg-type]
    assert res.pe_anchor.applicability == "distorted_high_growth"
    assert res.pb_anchor.applicability == "distorted_equity_change"
    assert res.pb_anchor.applicability_label == "股本变动失真"
    assert res.primary_anchor_metric == "PE_TTM"
    assert "两个历史估值锚当前均不可靠" in res.anchor_applicability_summary
    assert "另：注意" not in res.anchor_applicability_summary
    assert "BPS" in res.pb_anchor.applicability_note and "80.11" in res.pb_anchor.applicability_note
    assert "35.74" in res.pb_anchor.applicability_note
    assert res.total_market_cap_yi == 6268.72
    assert res.float_market_cap_a_yi == 5906.97
    assert "A 股流通市值" in res.market_cap_scope

    # 3. PIT-safe ROE_TTM & single-quarter ROE math in AShareDataClient.fetch_financial_statements
    client = AShareDataClient(AppConfig(cache_db_path=tmp_path / "roe_cache.sqlite3"))
    fake_main = [
        {"REPORT_DATE": "2026-09-30", "NOTICE_DATE": "2026-10-30", "REPORT_DATE_NAME": "2026三季报", "PARENTNETPROFIT": 90e8, "ROEJQ": 22.0},
        {"REPORT_DATE": "2026-06-30", "NOTICE_DATE": "2026-08-25", "REPORT_DATE_NAME": "2026中报", "PARENTNETPROFIT": 50e8, "ROEJQ": 13.0},
        {"REPORT_DATE": "2026-03-31", "NOTICE_DATE": "2026-04-20", "REPORT_DATE_NAME": "2026一季报", "PARENTNETPROFIT": 20e8, "ROEJQ": 5.5},
        {"REPORT_DATE": "2025-12-31", "NOTICE_DATE": "2026-03-25", "REPORT_DATE_NAME": "2025年报", "PARENTNETPROFIT": 80e8, "ROEJQ": 21.5},
        {"REPORT_DATE": "2025-09-30", "NOTICE_DATE": "2025-10-28", "REPORT_DATE_NAME": "2025三季报", "PARENTNETPROFIT": 60e8, "ROEJQ": 16.0},
    ]
    fake_bal = [
        {"REPORT_DATE": "2026-09-30", "NOTICE_DATE": "2026-10-30", "TOTAL_EQUITY": 440e8},
        {"REPORT_DATE": "2026-06-30", "NOTICE_DATE": "2026-08-25", "TOTAL_EQUITY": 360e8},
        {"REPORT_DATE": "2026-03-31", "NOTICE_DATE": "2026-04-20", "TOTAL_EQUITY": 340e8},
        {"REPORT_DATE": "2025-12-31", "NOTICE_DATE": "2026-03-25", "TOTAL_EQUITY": 320e8},
        {"REPORT_DATE": "2025-09-30", "NOTICE_DATE": "2025-10-28", "TOTAL_EQUITY": 360e8},
    ]

    def _fake_dc(report_name, code, **kwargs):
        if report_name == "RPT_F10_FINANCE_MAINFINADATA":
            return {"result": {"data": fake_main}}
        if report_name == "RPT_DMSK_FN_BALANCE":
            return {"result": {"data": fake_bal}}
        return {"result": {"data": []}}

    with patch.object(client, "_query_datacenter", side_effect=_fake_dc):
        periods = client.fetch_financial_statements("300308", as_of_date="2026-11-30", max_periods=8)

    q3 = periods[0]
    # NP_TTM = 90 + 80 - 60 = 110; avg_eq(2026Q3=440, 2025Q3=360) = 400 -> ROE_TTM = 110 / 400 = 27.50%
    assert q3["roe_ttm_pct"] == 27.5
    # Single-quarter Q3: NP_Q3 = 90 - 50 = 40; avg_eq(440, 360) = 400 -> ROE_Q3 = 40 / 400 = 10.00%
    assert q3["roe_single_q_pct"] == 10.0
    # Annual 2025 uses ROEJQ directly (21.5%)
    ann25 = next(p for p in periods if p["report_date"] == "2025-12-31")
    assert ann25["roe_ttm_pct"] == 21.5
