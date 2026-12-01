"""FastAPI application exposing CYQ analysis, market weather, AI diagnosis & journal."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from renovate import __version__
from renovate.ai.diagnosis import run_anti_sycophancy_diagnosis
from renovate.analytics.cyq import compute_multi_timeframe_cyq
from renovate.analytics.market_weather import build_market_weather
from renovate.analytics.portfolio_risk import build_portfolio_risk
from renovate.analytics.radar import build_fund_flow_radar, build_speculative_radar
from renovate.analytics.substitutes import build_substitutes
from renovate.analytics.valuation import build_valuation_analysis
from renovate.analytics.warning_engine import evaluate_risk_dashboard
from renovate.analytics.watchlist_scan import build_watchlist_scan
from renovate.config import AppConfig
from renovate.data.client import AShareDataClient, is_historical_date, parse_as_of_date
from renovate.data.models import (
    AnalysisResponse,
    DiagnoseRequest,
    DiagnoseResponse,
    FundFlowRadarResponse,
    MarketWeather,
    PaperTradeCreate,
    PaperTradeEntry,
    PortfolioRiskResponse,
    SearchResult,
    SpeculativeRadarResponse,
    SubstitutesResponse,
    ValuationAnalysisResponse,
    WatchlistScanResponse,
)
from renovate.storage.journal import PaperTradeJournal

logger = logging.getLogger(__name__)
WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def _build_weekly_kline(df, max_weeks: int = 265) -> list[dict]:
    """Resample PIT-truncated daily OHLCV into ISO-week bars keyed by each week's last trading date."""
    if df is None or df.empty:
        return []
    import pandas as pd

    tmp = df.copy()
    iso = pd.to_datetime(tmp["date"]).dt.isocalendar()
    tmp["_wk"] = iso.year.astype(str) + "-W" + iso.week.astype(str).str.zfill(2)
    weekly = (
        tmp.groupby("_wk", sort=False)
        .agg(
            date=("date", "last"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            turnover_pct=("turnover_pct", "sum"),
        )
        .reset_index(drop=True)
    )
    weekly["pct_chg"] = (weekly["close"].pct_change().fillna(0.0) * 100.0).round(2)
    weekly["ma20"] = weekly["close"].rolling(20, min_periods=1).mean().round(2)
    weekly["ma60"] = weekly["close"].rolling(60, min_periods=1).mean().round(2)
    return [
        {
            "date": str(r["date"])[:10],
            "open": round(float(r["open"]), 2),
            "close": round(float(r["close"]), 2),
            "low": round(float(r["low"]), 2),
            "high": round(float(r["high"]), 2),
            "volume": round(float(r["volume"]), 1),
            "pct_chg": round(float(r["pct_chg"]), 2),
            "turnover_pct": round(float(r["turnover_pct"]), 2),
            "ma20": round(float(r["ma20"]), 2),
            "ma60": round(float(r["ma60"]), 2),
        }
        for _, r in weekly.tail(max_weeks).iterrows()
    ]


def create_app(
    config: AppConfig | None = None,
    data_client: AShareDataClient | None = None,
    journal: PaperTradeJournal | None = None,
) -> FastAPI:
    cfg = config or AppConfig.from_env()
    client = data_client or AShareDataClient(cfg)
    trade_journal = journal or PaperTradeJournal(cfg.journal_db_path)

    app = FastAPI(
        title="TradingAgents-astock Renovate · 大A筹码分析预警助手",
        version=__version__,
    )
    # Intentionally NO wildcard CORS middleware: the frontend is served same-origin
    # by FastAPI, preventing untrusted browser tabs from querying localhost APIs
    # or mutating the local paper-trade journal.

    def _run_full_analysis(
        ticker: str,
        as_of_date: str | None = None,
        holding_status: Literal["watching", "holding"] = "watching",
        user_cost: float | None = None,
        position_pct: float | None = None,
    ) -> AnalysisResponse:
        cutoff = parse_as_of_date(as_of_date)
        hist = is_historical_date(cutoff)
        code, resolved_name = client.resolve_ticker(ticker)

        df, turnover_estimated = client.fetch_daily_kline(code=code, as_of_date=cutoff, years=6)
        if df.empty or len(df) < 10:
            raise ValueError(f"未能获取到 {code} ({resolved_name}) 截至 {cutoff} 的足够历史 K 线数据。")

        quote = client.fetch_quote(code, as_of_date=cutoff)
        display_name = quote.name if quote.name and quote.name != code else resolved_name

        # If historical replay, align quote displayed price with cutoff bar close (no look-ahead)
        last_bar = df.iloc[-1]
        actual_date = str(last_bar["date"])[:10]
        if hist or quote.price <= 0:
            quote = quote.model_copy(
                update={
                    "name": display_name,
                    "price": round(float(last_bar["close"]), 2),
                    "open": round(float(last_bar["open"]), 2),
                    "high": round(float(last_bar["high"]), 2),
                    "low": round(float(last_bar["low"]), 2),
                    "change_pct": round(float(last_bar.get("pct_chg", 0.0)), 2),
                    "turnover_pct": round(float(last_bar.get("turnover_pct", 0.0)), 2),
                }
            )

        weather = build_market_weather(client, as_of_date=cutoff)
        extras = client.fetch_stock_extras(code, as_of_date=cutoff)
        cyq_map = compute_multi_timeframe_cyq(df, turnover_estimated=turnover_estimated)

        # Fetch back-adjusted (hfq) K-line for live pattern detection so it matches
        # the hfq backtest price basis (reuses the SQLite cache cleanly).
        # NEVER fall back to qfq when hfq fetch fails or its latest date mismatches qfq.
        pattern_df = None
        pattern_unavailable_reason: str | None = None
        try:
            hfq_df, _ = client.fetch_daily_kline(code=code, as_of_date=cutoff, years=6, adjust="hfq")
            if hfq_df is None or len(hfq_df) < 10:
                pattern_unavailable_reason = "后复权数据不可用，本次不做形态判定"
            else:
                hfq_last_date = str(hfq_df.iloc[-1]["date"])[:10]
                if hfq_last_date != actual_date:
                    logger.warning(
                        "hfq last date (%s) mismatches qfq last date (%s) for %s; skipping pattern detection",
                        hfq_last_date,
                        actual_date,
                        code,
                    )
                    pattern_unavailable_reason = "后复权数据不可用，本次不做形态判定"
                else:
                    pattern_df = hfq_df
        except Exception as exc:
            logger.warning("Failed to fetch hfq kline for %s pattern check; skipping pattern detection: %s", code, exc)
            pattern_unavailable_reason = "后复权数据不可用，本次不做形态判定"

        risk = evaluate_risk_dashboard(
            df=df,
            market_weather=weather,
            cyq_map=cyq_map,
            extras=extras,
            holding_status=holding_status,
            user_cost=user_cost,
            position_pct=position_pct,
            code=code,
            pattern_df=pattern_df,
            pattern_df_unavailable_reason=pattern_unavailable_reason,
        )

        # Prepare last 180 daily bars + up to 5 years (~265 weeks) of weekly bars (strictly PIT-safe)
        chart_df = df.copy()
        chart_df["ma20"] = chart_df["close"].rolling(20, min_periods=1).mean().round(2)
        chart_df["ma60"] = chart_df["close"].rolling(60, min_periods=1).mean().round(2)
        chart_df["ma120"] = chart_df["close"].rolling(120, min_periods=1).mean().round(2)
        kline_rows = [
            {
                "date": str(r["date"])[:10],
                "open": round(float(r["open"]), 2),
                "close": round(float(r["close"]), 2),
                "low": round(float(r["low"]), 2),
                "high": round(float(r["high"]), 2),
                "volume": round(float(r["volume"]), 1),
                "pct_chg": round(float(r.get("pct_chg", 0.0)), 2),
                "turnover_pct": round(float(r.get("turnover_pct", 0.0)), 2),
                "ma20": round(float(r["ma20"]), 2),
                "ma60": round(float(r["ma60"]), 2),
                "ma120": round(float(r["ma120"]), 2),
            }
            for _, r in chart_df.tail(180).iterrows()
        ]

        kline_weekly_rows = _build_weekly_kline(df, max_weeks=265)

        return AnalysisResponse(
            code=code,
            name=display_name,
            as_of_date=actual_date,
            is_historical=hist,
            quote=quote,
            market_weather=weather,
            extras=extras,
            kline=kline_rows,
            kline_weekly=kline_weekly_rows,
            cyq=cyq_map,
            risk=risk,
            llm_configured=bool(cfg.llm_api_key),
        )

    @app.get("/api/health")
    def health() -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "llm_configured": bool(cfg.llm_api_key),
            "default_llm_base_url": cfg.llm_base_url,
            "default_llm_model": cfg.llm_model,
        }

    @app.get("/api/search", response_model=list[SearchResult])
    def search(q: str = Query(..., min_length=1, max_length=32)) -> list[SearchResult]:
        return client.search_stocks(q, limit=8)

    @app.get("/api/market-weather", response_model=MarketWeather)
    def market_weather(as_of_date: str | None = None) -> MarketWeather:
        try:
            return build_market_weather(client, as_of_date=as_of_date)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/radar", response_model=FundFlowRadarResponse)
    def radar(
        universe: Literal["csi300", "sse50", "all"] = "csi300",
        sort_by: Literal["net_inflow_5d", "net_inflow_1d", "inflow_ratio_5d", "quiet_accumulation"] = "net_inflow_5d",
        limit: int = Query(default=20, ge=5, le=50),
        include_late_volume: bool = True,
    ) -> FundFlowRadarResponse:
        try:
            return build_fund_flow_radar(
                client=client,
                universe=universe,
                sort_by=sort_by,
                limit=limit,
                include_late_volume=include_late_volume,
            )
        except Exception as exc:
            logger.exception("Capital flow radar failed")
            raise HTTPException(status_code=502, detail=f"资金流向雷达拉取失败：{exc}") from exc

    @app.get("/api/radar/speculative", response_model=SpeculativeRadarResponse)
    def radar_speculative(
        limit: int = Query(default=20, ge=5, le=50),
        exclude_heavyweights: bool = True,
        include_late_volume: bool = False,
    ) -> SpeculativeRadarResponse:
        try:
            return build_speculative_radar(
                client=client,
                limit=limit,
                exclude_heavyweights=exclude_heavyweights,
                include_late_volume=include_late_volume,
            )
        except Exception as exc:
            logger.exception("Speculative radar failed")
            raise HTTPException(status_code=502, detail=f"活跃异动标的拉取失败：{exc}") from exc

    @app.get("/api/substitutes", response_model=SubstitutesResponse)
    def substitutes(
        ticker: str = Query(..., min_length=1, max_length=32),
        as_of_date: str | None = None,
        limit: int = Query(default=12, ge=3, le=30),
        sort_by: Literal["corr120", "min_lot_cost", "risk_reward"] = "corr120",
        only_cheaper: bool = False,
    ) -> SubstitutesResponse:
        try:
            return build_substitutes(
                client=client,
                ticker=ticker,
                as_of_date=as_of_date,
                limit=limit,
                sort_by=sort_by,
                only_cheaper=only_cheaper,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Substitutes search failed for %s", ticker)
            raise HTTPException(status_code=502, detail=f"同板块平替检索失败：{exc}") from exc

    @app.get("/api/valuation", response_model=ValuationAnalysisResponse)
    def valuation(
        ticker: str = Query(..., min_length=1, max_length=32),
        as_of_date: str | None = None,
        history_years: int = Query(default=5, ge=3, le=5),
    ) -> ValuationAnalysisResponse:
        try:
            return build_valuation_analysis(
                client=client,
                ticker=ticker,
                as_of_date=as_of_date,
                history_years=history_years,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Valuation analysis failed for %s", ticker)
            raise HTTPException(status_code=502, detail=f"财报与估值锚计算失败：{exc}") from exc

    @app.get("/api/portfolio-risk", response_model=PortfolioRiskResponse)
    def portfolio_risk(
        codes: str = Query(..., min_length=1, max_length=256),
        as_of_date: str | None = None,
    ) -> PortfolioRiskResponse:
        try:
            return build_portfolio_risk(
                client=client,
                raw_codes=codes,
                as_of_date=as_of_date,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Portfolio risk check failed for %s", codes)
            raise HTTPException(status_code=502, detail=f"组合风险体检计算失败：{exc}") from exc

    @app.get("/api/watchlist-scan", response_model=WatchlistScanResponse)
    def watchlist_scan(
        codes: str = Query(..., min_length=1, max_length=384),
        as_of_date: str | None = None,
    ) -> WatchlistScanResponse:
        try:
            return build_watchlist_scan(
                client=client,
                raw_codes=codes,
                as_of_date=as_of_date,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Watchlist scan failed for %s", codes)
            raise HTTPException(status_code=502, detail=f"自选股批量扫描失败：{exc}") from exc

    @app.get("/api/analyze", response_model=AnalysisResponse)
    def analyze(
        ticker: str = Query(..., min_length=1, max_length=32),
        as_of_date: str | None = None,
        holding_status: Literal["watching", "holding"] = "watching",
        user_cost: float | None = Query(default=None, gt=0),
        position_pct: float | None = Query(default=None, ge=0, le=100),
    ) -> AnalysisResponse:
        try:
            return _run_full_analysis(
                ticker=ticker,
                as_of_date=as_of_date,
                holding_status=holding_status,
                user_cost=user_cost,
                position_pct=position_pct,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Analyze failed for %s", ticker)
            raise HTTPException(status_code=502, detail=f"获取或计算数据失败：{exc}") from exc

    @app.post("/api/diagnose", response_model=DiagnoseResponse)
    def diagnose(req: DiagnoseRequest) -> DiagnoseResponse:
        try:
            analysis = _run_full_analysis(
                ticker=req.ticker,
                as_of_date=req.as_of_date,
                holding_status=req.holding_status,
                user_cost=req.user_cost,
                position_pct=req.position_pct,
            )
            val_data: ValuationAnalysisResponse | None = None
            if req.include_valuation:
                try:
                    val_data = build_valuation_analysis(
                        client=client,
                        ticker=req.ticker,
                        as_of_date=req.as_of_date,
                    )
                except Exception as val_exc:
                    logger.info("Optional valuation context skipped for %s: %s", req.ticker, val_exc)
            return run_anti_sycophancy_diagnosis(
                analysis=analysis,
                config=cfg,
                override_base_url=req.llm_base_url,
                override_model=req.llm_model,
                override_api_key=req.llm_api_key,
                valuation=val_data,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("LLM diagnosis failed for %s", req.ticker)
            raise HTTPException(status_code=502, detail=f"AI 诊断调用失败：{exc}") from exc

    @app.get("/api/journal", response_model=list[PaperTradeEntry])
    def list_journal() -> list[PaperTradeEntry]:
        entries = trade_journal.list_trades()
        settled: list[PaperTradeEntry] = []
        kline_memo: dict[str, object] = {}
        for item in entries:
            if item.code not in kline_memo:
                try:
                    df, _ = client.fetch_daily_kline(code=item.code, years=2)
                    kline_memo[item.code] = df
                except Exception:
                    kline_memo[item.code] = None
            df = kline_memo[item.code]
            settled.append(trade_journal.settle_entry(item, df) if df is not None else item)
        return settled

    @app.post("/api/journal", response_model=PaperTradeEntry)
    def create_journal(item: PaperTradeCreate) -> PaperTradeEntry:
        entry = trade_journal.add_trade(item)
        try:
            df, _ = client.fetch_daily_kline(code=entry.code, years=2)
            return trade_journal.settle_entry(entry, df)
        except Exception:
            return entry

    @app.delete("/api/journal/{trade_id}")
    def delete_journal(trade_id: int) -> dict:
        deleted = trade_journal.delete_trade(trade_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="记录不存在")
        return {"deleted": True, "id": trade_id}

    if WEB_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(WEB_DIR / "index.html")

    return app


app = create_app()
