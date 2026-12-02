"""Background After-Close Watchlist Pre-Warm Scheduler (v0.3 Batch 9).

Runs a lightweight zero-dependency daemon thread inside the FastAPI process:
- On weekdays (Mon-Fri, Beijing UTC+8) at or after the user's configured `schedule_time`
  (default `15:20`, 20 minutes after A-share market close), automatically executes
  `build_watchlist_scan` for the saved watchlist codes and persists the snapshot into
  `WatchlistStore`.
- Pre-warms K-line, daily extras, PIT financial red flags, and watchlist response caches
  through next trading day `09:15`, making next-morning page loads instant.
- Handles weekday public holidays cleanly without re-running in a loop.
- Retries at most once (10 minutes later) if a scheduled run ends with partial failures.
- Exposes non-blocking manual trigger (`trigger_now`) and live runtime status (`get_status`).
"""

from __future__ import annotations

from datetime import datetime, timedelta
import logging
import threading
import time
from typing import Callable

from renovate.analytics.watchlist_scan import build_watchlist_scan
from renovate.config import MARKET_TZ
from renovate.data.client import AShareDataClient
from renovate.data.models import WatchlistScanResponse, WatchlistSchedulerStatus
from renovate.storage.watchlist_store import WatchlistStore

logger = logging.getLogger(__name__)


def compute_next_run_at(
    now: datetime,
    schedule_time: str,
    already_ran_today: bool = False,
) -> datetime:
    """Compute the next weekday Beijing-time datetime for `schedule_time` (`HH:MM`)."""
    parts = str(schedule_time or "15:20").split(":")
    hh = int(parts[0])
    mm = int(parts[1]) if len(parts) > 1 else 20

    candidate = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if now.weekday() >= 5 or already_ran_today or now >= candidate:
        candidate = candidate + timedelta(days=1)
        while candidate.weekday() >= 5:
            candidate = candidate + timedelta(days=1)
    return candidate


class WatchlistScheduler:
    """Thread-safe after-close pre-warm scheduler for the saved watchlist."""

    def __init__(
        self,
        client: AShareDataClient,
        store: WatchlistStore,
        poll_interval_sec: float = 30.0,
        startup_delay_sec: float = 5.0,
        retry_delay_sec: float = 600.0,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.client = client
        self.store = store
        self.poll_interval_sec = max(0.05, float(poll_interval_sec))
        self.startup_delay_sec = max(0.0, float(startup_delay_sec))
        self.retry_delay_sec = max(1.0, float(retry_delay_sec))
        self._now_fn = now_fn or (lambda: datetime.now(MARKET_TZ))

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._run_lock = threading.Lock()
        self._state_lock = threading.Lock()

        # Live runtime state
        self._is_running = False
        self._started_at: str | None = None
        self._last_run_at: str | None = None
        self._last_run_as_of_date: str | None = None
        self._last_run_source: str | None = None
        self._last_run_status: str = "idle"
        self._last_run_duration_sec: float | None = None
        self._last_run_scanned: int = 0
        self._last_run_failed: int = 0
        self._last_error: str | None = None

        # Per-wall-date deduplication & single-retry tracking
        self._completed_wall_date: str | None = None
        self._last_attempt_wall_date: str | None = None
        self._last_attempt_dt: datetime | None = None
        self._last_run_had_partial_failure: bool = False
        self._retry_used_wall_date: str | None = None

        # Hydrate last snapshot info from disk on startup
        latest = self.store.get_latest_snapshot()
        if latest is not None:
            self._last_run_at = latest.created_at
            self._last_run_as_of_date = latest.as_of_date
            self._last_run_source = latest.source
            self._last_run_scanned = latest.response.scanned_count
            self._last_run_failed = latest.response.failed_count
            self._last_run_status = "ok" if latest.response.failed_count == 0 else "partial"

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name="watchlist-after-close-scheduler",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)
        self._thread = None

    def _has_clean_snapshot_for_today(self, today_str: str, codes: list[str]) -> bool:
        snap = self.store.get_snapshot(today_str)
        if snap is None:
            return False
        return (
            snap.response.failed_count == 0
            and not snap.response.upstream_failed
            and set(snap.response.codes) == set(codes)
        )

    def should_run_scheduled(self, now: datetime | None = None) -> tuple[bool, bool]:
        """Return `(should_run, is_retry)` for the current Beijing timestamp."""
        cur = now or self._now_fn()
        cfg = self.store.get_config()
        if not cfg.schedule_enabled or not cfg.codes:
            return False, False
        if cur.weekday() >= 5:
            return False, False
        if cur.strftime("%H:%M") < cfg.schedule_time:
            return False, False

        today_str = cur.strftime("%Y-%m-%d")
        with self._state_lock:
            if self._is_running:
                return False, False
            if self._completed_wall_date == today_str:
                return False, False
            if self._has_clean_snapshot_for_today(today_str, cfg.codes):
                self._completed_wall_date = today_str
                return False, False
            if self._last_attempt_wall_date == today_str:
                if (
                    self._last_run_had_partial_failure
                    and self._retry_used_wall_date != today_str
                    and self._last_attempt_dt is not None
                    and (cur - self._last_attempt_dt).total_seconds() >= self.retry_delay_sec
                ):
                    return True, True
                return False, False
        return True, False

    def _loop(self) -> None:
        if self.startup_delay_sec > 0 and self._stop_event.wait(self.startup_delay_sec):
            return
        while not self._stop_event.is_set():
            try:
                should_run, is_retry = self.should_run_scheduled()
                if should_run:
                    self.run_once(source="scheduled_retry" if is_retry else "scheduled", is_retry=is_retry)
            except Exception as exc:
                logger.exception("Watchlist scheduler loop error: %s", exc)
            if self._stop_event.wait(self.poll_interval_sec):
                break

    def run_once(
        self,
        source: str = "scheduled",
        is_retry: bool = False,
    ) -> WatchlistScanResponse | None:
        """Execute one synchronous scan of the saved watchlist, pre-warming cache & saving snapshot."""
        if not self._run_lock.acquire(blocking=False):
            return None

        cur_start = self._now_fn()
        today_str = cur_start.strftime("%Y-%m-%d")
        t0 = time.perf_counter()
        try:
            cfg = self.store.get_config()
            if not cfg.codes:
                return None

            with self._state_lock:
                self._is_running = True
                self._started_at = cur_start.strftime("%Y-%m-%d %H:%M:%S")
                self._last_run_status = "running"
                self._last_error = None
                if source.startswith("scheduled"):
                    self._last_attempt_wall_date = today_str
                    self._last_attempt_dt = cur_start
                    if is_retry:
                        self._retry_used_wall_date = today_str

            resp = build_watchlist_scan(client=self.client, raw_codes=cfg.codes)
            self.store.save_snapshot(resp, source=source)

            elapsed = round(time.perf_counter() - t0, 1)
            fin_time = self._now_fn().strftime("%Y-%m-%d %H:%M:%S")
            if resp.upstream_failed or resp.failed_count >= resp.scanned_count:
                status = "failed"
                had_partial = True
            elif resp.failed_count > 0:
                status = "partial"
                had_partial = True
            else:
                status = "ok"
                had_partial = False

            with self._state_lock:
                self._last_run_at = fin_time
                self._last_run_as_of_date = resp.as_of_date
                self._last_run_source = source
                self._last_run_status = status
                self._last_run_duration_sec = elapsed
                self._last_run_scanned = resp.scanned_count
                self._last_run_failed = resp.failed_count
                self._last_error = resp.upstream_error
                self._last_run_had_partial_failure = had_partial
                if not had_partial:
                    self._completed_wall_date = today_str

            logger.info(
                "Watchlist pre-warm scan (%s) finished in %.1fs: %d/%d ok (as_of=%s)",
                source,
                elapsed,
                resp.scanned_count - resp.failed_count,
                resp.scanned_count,
                resp.as_of_date,
            )
            return resp
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 1)
            fin_time = self._now_fn().strftime("%Y-%m-%d %H:%M:%S")
            logger.exception("Watchlist pre-warm scan (%s) failed: %s", source, exc)
            with self._state_lock:
                self._last_run_at = fin_time
                self._last_run_source = source
                self._last_run_status = "failed"
                self._last_run_duration_sec = elapsed
                self._last_error = str(exc)
                self._last_run_had_partial_failure = True
            return None
        finally:
            with self._state_lock:
                self._is_running = False
                self._started_at = None
            self._run_lock.release()

    def trigger_now(self, source: str = "manual_trigger") -> tuple[bool, str, WatchlistSchedulerStatus]:
        """Trigger an immediate non-blocking background pre-warm scan of the saved watchlist."""
        cfg = self.store.get_config()
        if not cfg.codes:
            raise ValueError("当前未保存自选股代码，请先保存至少 1 个自选股或 ETF 代码。")

        with self._state_lock:
            already_running = self._is_running
        if already_running:
            return False, "已有预热扫描任务正在运行，请稍候查看结果。", self.get_status()

        t = threading.Thread(
            target=self.run_once,
            kwargs={"source": source, "is_retry": False},
            name="watchlist-manual-prewarm",
            daemon=True,
        )
        t.start()
        # Give worker thread a brief slice to mark `_is_running=True`
        time.sleep(0.02)
        return True, f"已启动后台预热扫描（共 {len(cfg.codes)} 只标的），完成后将自动写入当日快照。", self.get_status()

    def get_status(self) -> WatchlistSchedulerStatus:
        cfg = self.store.get_config()
        now = self._now_fn()
        today_str = now.strftime("%Y-%m-%d")
        with self._state_lock:
            already_ran = (
                self._completed_wall_date == today_str
                or self._last_attempt_wall_date == today_str
                or (bool(cfg.codes) and self._has_clean_snapshot_for_today(today_str, cfg.codes))
            )
            next_dt = (
                compute_next_run_at(now, cfg.schedule_time, already_ran_today=already_ran)
                if (cfg.schedule_enabled and cfg.codes)
                else None
            )
            return WatchlistSchedulerStatus(
                enabled=cfg.schedule_enabled,
                schedule_time=cfg.schedule_time,
                is_running=self._is_running,
                started_at=self._started_at,
                last_run_at=self._last_run_at,
                last_run_as_of_date=self._last_run_as_of_date,
                last_run_source=self._last_run_source,
                last_run_status=self._last_run_status,  # type: ignore[arg-type]
                last_run_duration_sec=self._last_run_duration_sec,
                last_run_scanned=self._last_run_scanned,
                last_run_failed=self._last_run_failed,
                last_error=self._last_error,
                next_run_at=next_dt.strftime("%Y-%m-%d %H:%M") if next_dt is not None else None,
            )
