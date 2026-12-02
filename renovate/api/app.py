"""FastAPI application exposing CYQ analysis, market weather, AI diagnosis & journal."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from renovate import __version__
from renovate.ai.diagnosis import run_anti_sycophancy_diagnosis
from renovate.analytics.code_risk import compute_code_risk
from renovate.analytics.market_weather import build_market_weather
from renovate.analytics.portfolio_risk import build_portfolio_risk, is_etf_code
from renovate.analytics.radar import build_fund_flow_radar, build_speculative_radar
from renovate.analytics.scheduler import WatchlistScheduler
from renovate.analytics.substitutes import build_substitutes
from renovate.analytics.valuation import build_valuation_analysis
from renovate.analytics.watchlist_diff import compute_watchlist_diff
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
    WatchlistConfigResponse,
    WatchlistConfigUpdate,
    WatchlistLatestSnapshotResponse,
    WatchlistRunTriggerResponse,
    WatchlistScanResponse,
    WatchlistSchedulerStatus,
    WatchlistSnapshotSummary,
)
from renovate.storage.journal import PaperTradeJournal
from renovate.storage.watchlist_store import WatchlistStore

logger = logging.getLogger(__name__)
WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def _build_weekly_kline(df, max_weeks: int = 265, price_decimals: int = 2) -> list[dict]:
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
    weekly["ma20"] = weekly["close"].rolling(20, min_periods=1).mean().round(price_decimals)
    weekly["ma60"] = weekly["close"].rolling(60, min_periods=1).mean().round(price_decimals)
    return [
        {
            "date": str(r["date"])[:10],
            "open": round(float(r["open"]), price_decimals),
            "close": round(float(r["close"]), price_decimals),
            "low": round(float(r["low"]), price_decimals),
            "high": round(float(r["high"]), price_decimals),
            "volume": round(float(r["volume"]), 1),
            "pct_chg": round(float(r["pct_chg"]), 2),
            "turnover_pct": round(float(r["turnover_pct"]), 2),
            "ma20": round(float(r["ma20"]), price_decimals),
            "ma60": round(float(r["ma60"]), price_decimals),
        }
        for _, r in weekly.tail(max_weeks).iterrows()
    ]


def create_app(
    config: AppConfig | None = None,
    data_client: AShareDataClient | None = None,
    journal: PaperTradeJournal | None = None,
    watchlist_store: WatchlistStore | None = None,
) -> FastAPI:
    cfg = config or AppConfig.from_env()
    client = data_client or AShareDataClient(cfg)
    trade_journal = journal or PaperTradeJournal(cfg.journal_db_path)
    wl_store = watchlist_store or WatchlistStore(cfg.watchlist_db_path)
    wl_scheduler = WatchlistScheduler(client=client, store=wl_store)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if cfg.enable_scheduler:
            wl_scheduler.start()
        try:
            yield
        finally:
            wl_scheduler.stop()

    app = FastAPI(
        title="TradingAgents-astock Renovate · 大A筹码分析预警助手",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.watchlist_store = wl_store
    app.state.watchlist_scheduler = wl_scheduler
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
        price_decimals = 3 if is_etf_code(code) else 2

        weather = build_market_weather(client, as_of_date=cutoff)
        try:
            res = compute_code_risk(
                client=client,
                code=code,
                cutoff=cutoff,
                weather=weather,
                holding_status=holding_status,
                user_cost=user_cost,
                position_pct=position_pct,
                include_dragon_tiger=True,
                min_bars=10,
            )
        except ValueError as exc:
            raise ValueError(f"未能获取到 {code} ({resolved_name}) 截至 {cutoff} 的足够历史 K 线数据。") from exc

        df = res.df_qfq
        actual_date = res.as_of_date
        extras = res.extras
        cyq_map = res.cyq_map
        risk = res.risk

        quote = client.fetch_quote(code, as_of_date=cutoff)
        display_name = quote.name if quote.name and quote.name != code else resolved_name

        # If historical replay, align quote displayed price with cutoff bar close (no look-ahead)
        last_bar = df.iloc[-1]
        if hist or quote.price <= 0:
            quote = quote.model_copy(
                update={
                    "name": display_name,
                    "price": round(float(last_bar["close"]), price_decimals),
                    "open": round(float(last_bar["open"]), price_decimals),
                    "high": round(float(last_bar["high"]), price_decimals),
                    "low": round(float(last_bar["low"]), price_decimals),
                    "change_pct": round(float(last_bar.get("pct_chg", 0.0)), 2),
                    "turnover_pct": round(float(last_bar.get("turnover_pct", 0.0)), 2),
                }
            )

        # Prepare last 180 daily bars + up to 5 years (~265 weeks) of weekly bars (strictly PIT-safe)
        chart_df = df.copy()
        chart_df["ma20"] = chart_df["close"].rolling(20, min_periods=1).mean().round(price_decimals)
        chart_df["ma60"] = chart_df["close"].rolling(60, min_periods=1).mean().round(price_decimals)
        chart_df["ma120"] = chart_df["close"].rolling(120, min_periods=1).mean().round(price_decimals)
        kline_rows = [
            {
                "date": str(r["date"])[:10],
                "open": round(float(r["open"]), price_decimals),
                "close": round(float(r["close"]), price_decimals),
                "low": round(float(r["low"]), price_decimals),
                "high": round(float(r["high"]), price_decimals),
                "volume": round(float(r["volume"]), 1),
                "pct_chg": round(float(r.get("pct_chg", 0.0)), 2),
                "turnover_pct": round(float(r.get("turnover_pct", 0.0)), 2),
                "ma20": round(float(r["ma20"]), price_decimals),
                "ma60": round(float(r["ma60"]), price_decimals),
                "ma120": round(float(r["ma120"]), price_decimals),
            }
            for _, r in chart_df.tail(180).iterrows()
        ]

        kline_weekly_rows = _build_weekly_kline(df, max_weeks=265, price_decimals=price_decimals)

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
            resp = build_watchlist_scan(
                client=client,
                raw_codes=codes,
                as_of_date=as_of_date,
            )
            if not resp.is_historical and not resp.upstream_failed and resp.failed_count == 0:
                saved_cfg = wl_store.get_config()
                if saved_cfg.codes and set(saved_cfg.codes) == set(resp.codes):
                    wl_store.save_snapshot(resp, source="manual_scan")
            return resp
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Watchlist scan failed for %s", codes)
            raise HTTPException(status_code=502, detail=f"自选股批量扫描失败：{exc}") from exc

    @app.get("/api/watchlist", response_model=WatchlistConfigResponse)
    def get_watchlist_config() -> WatchlistConfigResponse:
        rec = wl_store.get_config()
        latest = wl_store.get_latest_snapshot()
        return WatchlistConfigResponse(
            codes=rec.codes,
            schedule_enabled=rec.schedule_enabled,
            schedule_time=rec.schedule_time,
            updated_at=rec.updated_at,
            latest_snapshot_date=latest.as_of_date if latest is not None else None,
            scheduler=wl_scheduler.get_status(),
        )

    @app.put("/api/watchlist", response_model=WatchlistConfigResponse)
    def update_watchlist_config(req: WatchlistConfigUpdate) -> WatchlistConfigResponse:
        try:
            rec = wl_store.save_config(
                codes=req.codes,
                schedule_enabled=req.schedule_enabled,
                schedule_time=req.schedule_time,
            )
            latest = wl_store.get_latest_snapshot()
            return WatchlistConfigResponse(
                codes=rec.codes,
                schedule_enabled=rec.schedule_enabled,
                schedule_time=rec.schedule_time,
                updated_at=rec.updated_at,
                latest_snapshot_date=latest.as_of_date if latest is not None else None,
                scheduler=wl_scheduler.get_status(),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/watchlist/snapshots", response_model=list[WatchlistSnapshotSummary])
    def list_watchlist_snapshots(limit: int = Query(default=15, ge=1, le=90)) -> list[WatchlistSnapshotSummary]:
        return wl_store.list_snapshots(limit=limit)

    @app.get("/api/watchlist/snapshots/latest", response_model=WatchlistLatestSnapshotResponse)
    def get_latest_watchlist_snapshot() -> WatchlistLatestSnapshotResponse:
        latest = wl_store.get_latest_snapshot()
        status = wl_scheduler.get_status()
        if latest is None:
            return WatchlistLatestSnapshotResponse(has_snapshot=False, scheduler=status)
        prev = wl_store.get_previous_snapshot(latest.as_of_date)
        diff = compute_watchlist_diff(latest.response, prev.response if prev is not None else None)
        return WatchlistLatestSnapshotResponse(
            has_snapshot=True,
            snapshot=latest.response,
            snapshot_source=latest.source,
            snapshot_created_at=latest.created_at,
            previous_as_of_date=prev.as_of_date if prev is not None else None,
            diff=diff,
            scheduler=status,
        )

    @app.get("/api/watchlist/snapshots/{as_of_date}", response_model=WatchlistLatestSnapshotResponse)
    def get_watchlist_snapshot_by_date(as_of_date: str) -> WatchlistLatestSnapshotResponse:
        snap = wl_store.get_snapshot(as_of_date)
        if snap is None:
            raise HTTPException(status_code=404, detail=f"未找到 {as_of_date} 的自选股扫描快照")
        prev = wl_store.get_previous_snapshot(snap.as_of_date)
        diff = compute_watchlist_diff(snap.response, prev.response if prev is not None else None)
        return WatchlistLatestSnapshotResponse(
            has_snapshot=True,
            snapshot=snap.response,
            snapshot_source=snap.source,
            snapshot_created_at=snap.created_at,
            previous_as_of_date=prev.as_of_date if prev is not None else None,
            diff=diff,
            scheduler=wl_scheduler.get_status(),
        )

    @app.post("/api/watchlist/schedule/run-now", response_model=WatchlistRunTriggerResponse)
    def run_watchlist_prewarm_now() -> WatchlistRunTriggerResponse:
        try:
            triggered, msg, status = wl_scheduler.trigger_now(source="manual_trigger")
            return WatchlistRunTriggerResponse(triggered=triggered, message=msg, scheduler=status)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/watchlist/schedule/status", response_model=WatchlistSchedulerStatus)
    def get_watchlist_schedule_status() -> WatchlistSchedulerStatus:
        return wl_scheduler.get_status()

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
