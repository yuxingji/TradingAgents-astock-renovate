"""Background After-Close & Morning Catch-Up Watchlist Pre-Warm Scheduler (v0.3 Batch 9.5).

Runs a lightweight zero-dependency daemon thread inside the FastAPI process:
- After-close window (Mon-Fri, Beijing UTC+8, >= `schedule_time`, default `15:30`):
  automatically executes `build_watchlist_scan` for the saved watchlist codes and persists
  the snapshot into `WatchlistStore`.
- Morning pre-open catch-up window (Mon-Fri, `00:00`–`09:15` Beijing time):
  if the previous closed trading day (`previous_weekday`) does not yet have a clean
  snapshot for the saved watchlist (e.g. PC was powered off all evening), runs one catch-up
  scan so opening the app in the morning is warm without blocking the same day's after-close run.
- Handles weekday public holidays cleanly via `as_of_date` + per-slot deduplication (no holiday table).
- Retries at most once (10 minutes later) if a scheduled run ends with partial failures.
- Exposes non-blocking manual trigger (`trigger_now`) and live runtime status (`get_status`).
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import logging
import threading
import time
from typing import Callable

from renovate.analytics.watchlist_scan import build_watchlist_scan
from renovate.config import MARKET_TZ
from renovate.data.client import AShareDataClient
from renovate.data.models import WatchlistScanResponse, WatchlistSchedulerStatus
from renovate.storage.watchlist_store import DEFAULT_SCHEDULE_TIME, WatchlistStore, clamp_schedule_time

logger = logging.getLogger(__name__)


def previous_weekday(d: date) -> date:
    """Return the most recent Mon-Fri calendar date strictly before `d`."""
    prev = d - timedelta(days=1)
    while prev.weekday() >= 5:
        prev = prev - timedelta(days=1)
    return prev


def compute_next_run_at(
    now: datetime,
    schedule_time: str,
    already_ran_today: bool = False,
) -> datetime:
    """Compute the next weekday Beijing-time datetime for effective `max(schedule_time, '15:30')`."""
    eff_time = clamp_schedule_time(schedule_time)
    parts = eff_time.split(":")
    hh = int(parts[0])
    mm = int(parts[1]) if len(parts) > 1 else 30

    candidate = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if now.weekday() >= 5 or already_ran_today or now >= candidate:
        candidate = candidate + timedelta(days=1)
        while candidate.weekday() >= 5:
            candidate = candidate + timedelta(days=1)
    return candidate


class WatchlistScheduler:
    """Thread-safe after-close & morning catch-up pre-warm scheduler for the saved watchlist."""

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

        # Per-(wall_date, slot) deduplication & single-retry tracking
        # Slots: "morning" (00:00..09:15 catch-up for prev trading day) vs "after_close" (>= schedule_time)
        self._completed_slots: set[tuple[str, str]] = set()
        self._last_attempt_slot: tuple[str, str] | None = None
        self._last_attempt_dt: datetime | None = None
        self._last_run_had_partial_failure: bool = False
        self._retry_used_slots: set[tuple[str, str]] = set()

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

    def _has_clean_snapshot_covering(self, min_as_of_date: str, codes: list[str]) -> bool:
        latest = self.store.get_latest_snapshot()
        if latest is None:
            return False
        return (
            latest.as_of_date >= min_as_of_date
            and latest.response.failed_count == 0
            and not latest.response.upstream_failed
            and set(latest.response.codes) == set(codes)
        )

    @staticmethod
    def _active_slot(now: datetime, schedule_time: str) -> tuple[str | None, str | None]:
        """Return `(slot, expected_closed_date_str)` for `now`, or `(None, None)` during trading hours."""
        if now.weekday() >= 5:
            return None, None
        eff_time = clamp_schedule_time(schedule_time)
        hhmm = now.strftime("%H:%M")
        if hhmm < "09:15":
            return "morning", previous_weekday(now.date()).strftime("%Y-%m-%d")
        if hhmm >= eff_time:
            return "after_close", now.strftime("%Y-%m-%d")
        return None, None

    def should_run_scheduled(self, now: datetime | None = None) -> tuple[bool, bool]:
        """Return `(should_run, is_retry)` for the current Beijing timestamp."""
        cur = now or self._now_fn()
        cfg = self.store.get_config()
        if not cfg.schedule_enabled or not cfg.codes:
            return False, False

        slot, expected_date = self._active_slot(cur, cfg.schedule_time)
        if slot is None or expected_date is None:
            return False, False

        today_str = cur.strftime("%Y-%m-%d")
        slot_key = (today_str, slot)
        with self._state_lock:
            if self._is_running:
                return False, False
            if slot_key in self._completed_slots:
                return False, False
            if self._has_clean_snapshot_covering(expected_date, cfg.codes):
                self._completed_slots.add(slot_key)
                return False, False
            if self._last_attempt_slot == slot_key:
                if (
                    self._last_run_had_partial_failure
                    and slot_key not in self._retry_used_slots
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
                cur = self._now_fn()
                should_run, is_retry = self.should_run_scheduled(cur)
                if should_run:
                    cfg = self.store.get_config()
                    slot, _ = self._active_slot(cur, cfg.schedule_time)
                    if slot == "morning":
                        src = "scheduled_morning_retry" if is_retry else "scheduled_morning"
                    else:
                        src = "scheduled_retry" if is_retry else "scheduled"
                    self.run_once(source=src, is_retry=is_retry)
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
        slot = "morning" if (source.startswith("scheduled_morning") or cur_start.strftime("%H:%M") < "09:15") else "after_close"
        slot_key = (today_str, slot)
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
                    self._last_attempt_slot = slot_key
                    self._last_attempt_dt = cur_start
                    if is_retry:
                        self._retry_used_slots.add(slot_key)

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
                    # Prune stale wall-dates to keep set tiny
                    self._completed_slots = {k for k in self._completed_slots if k[0] == today_str}
                    self._completed_slots.add(slot_key)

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
        eff_time = clamp_schedule_time(cfg.schedule_time)
        now = self._now_fn()
        today_str = now.strftime("%Y-%m-%d")
        after_close_key = (today_str, "after_close")
        with self._state_lock:
            already_ran_after_close = (
                after_close_key in self._completed_slots
                or self._last_attempt_slot == after_close_key
                or (bool(cfg.codes) and self._has_clean_snapshot_covering(today_str, cfg.codes))
            )
            next_dt = (
                compute_next_run_at(now, eff_time, already_ran_today=already_ran_after_close)
                if (cfg.schedule_enabled and cfg.codes)
                else None
            )
            return WatchlistSchedulerStatus(
                enabled=cfg.schedule_enabled,
                schedule_time=eff_time,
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
