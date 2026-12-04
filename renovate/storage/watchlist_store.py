"""SQLite-backed Watchlist Configuration & Daily Scan Snapshot Store (v0.3 Batch 9).

Privacy & integrity invariants:
1. Persists ONLY the user's watchlist stock/ETF codes (0..30 deduplicated 6-digit codes),
   after-close schedule settings (`schedule_enabled`, `schedule_time`), and objective daily
   market scan snapshots (`WatchlistScanResponse`). NEVER stores share counts, cost basis,
   or account capital.
2. Snapshots are keyed by the actual market trading date `as_of_date` (`YYYY-MM-DD`), so
   weekday public holidays never overwrite or duplicate a trading day with bogus diffs.
3. Quality-preserving upsert: a complete snapshot (`failed_count == 0`) is never overwritten
   by a degraded/partial snapshot (`failed_count > 0`) for the same trading date.
4. Auto-prunes snapshots beyond the most recent 90 trading days to keep storage compact.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import re
import sqlite3
import threading

from renovate.analytics.watchlist_scan import MAX_WATCHLIST_CODES
from renovate.config import MARKET_TZ
from renovate.data.client import normalize_a_share_code
from renovate.data.models import WatchlistScanResponse, WatchlistSnapshotSummary

_TIME_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
MIN_SCHEDULE_TIME = "15:30"
DEFAULT_SCHEDULE_TIME = "15:30"
MAX_SNAPSHOT_RETENTION = 90
# Official A-share stock prefixes (SH 60/68, SZ 00/30, BJ 8/4/92) & on-exchange ETF prefixes (51/56/58/15/16)
_VALID_A_SHARE_AND_ETF_PREFIXES: tuple[str, ...] = (
    "60", "68", "00", "30", "8", "4", "92",
    "51", "56", "58", "15", "16",
)


def is_valid_a_share_or_etf_code(code: str) -> bool:
    """Return True iff `code` is a 6-digit code in valid A-share stock or ETF prefix ranges."""
    c = str(code or "").strip()
    return c.isdigit() and len(c) == 6 and c.startswith(_VALID_A_SHARE_AND_ETF_PREFIXES)


@dataclass(frozen=True)
class WatchlistConfigRecord:
    codes: list[str]
    schedule_enabled: bool
    schedule_time: str
    updated_at: str | None


@dataclass(frozen=True)
class StoredSnapshot:
    as_of_date: str
    response: WatchlistScanResponse
    source: str
    created_at: str


def validate_schedule_time(raw: str) -> str:
    """Validate Beijing-time after-close HH:MM schedule (allowed range: 15:30..23:59)."""
    text = str(raw or "").strip()
    m = _TIME_RE.match(text)
    if not m:
        raise ValueError("定时扫描时间格式须为 HH:MM（如 15:30）。")
    hh, mm = int(m.group(1)), int(m.group(2))
    hhmm = hh * 100 + mm
    if hhmm < 1530 or hhmm > 2359:
        raise ValueError("盘后定时扫描时间须设置在 15:30 至 23:59 之间（等待 15:00 收盘后数据最终定稿）。")
    return f"{hh:02d}:{mm:02d}"


def clamp_schedule_time(raw: str | None) -> str:
    """Clamp any schedule time earlier than 15:30 (or malformed) up to 15:30."""
    text = str(raw or "").strip()
    m = _TIME_RE.match(text)
    if not m:
        return DEFAULT_SCHEDULE_TIME
    norm = f"{int(m.group(1)):02d}:{int(m.group(2)):02d}"
    return norm if norm >= MIN_SCHEDULE_TIME else MIN_SCHEDULE_TIME


def normalize_watchlist_code_list(raw_codes: list[str]) -> list[str]:
    """Validate and deduplicate 0..30 A-share stock/ETF codes (empty list allowed to clear).

    Rejects out-of-range 6-digit codes (such as `999999`, B-shares, or convertible bonds)
    and lists every invalid entry explicitly in the error message.
    """
    dedup: list[str] = []
    seen: set[str] = set()
    invalid: list[str] = []
    for raw in raw_codes:
        tok = str(raw or "").strip()
        if not tok:
            continue
        try:
            norm = normalize_a_share_code(tok)
        except ValueError:
            if tok not in invalid:
                invalid.append(tok)
            continue
        if not is_valid_a_share_or_etf_code(norm):
            if tok not in invalid:
                invalid.append(tok)
            continue
        if norm not in seen:
            seen.add(norm)
            dedup.append(norm)
    if invalid:
        raise ValueError(
            f"包含无效的 A 股或 ETF 代码：{'、'.join(invalid)}"
            "（仅支持沪深北个股 60/68/00/30/8/4/92 开头及场内 ETF 51/56/58/15/16 开头）。"
        )
    if len(dedup) > MAX_WATCHLIST_CODES:
        raise ValueError(f"自选股列表最多支持 {MAX_WATCHLIST_CODES} 个代码（当前提交 {len(dedup)} 个）。")
    return dedup


class WatchlistStore:
    """Thread-safe local SQLite store for saved watchlist codes and daily scan snapshots."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS watchlist_config (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        codes_json TEXT NOT NULL,
                        schedule_enabled INTEGER NOT NULL DEFAULT 1,
                        schedule_time TEXT NOT NULL DEFAULT '15:30',
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS watchlist_snapshots (
                        as_of_date TEXT PRIMARY KEY,
                        codes_json TEXT NOT NULL,
                        response_json TEXT NOT NULL,
                        market_weather_regime TEXT NOT NULL DEFAULT '',
                        market_weather_label TEXT NOT NULL DEFAULT '',
                        scanned_count INTEGER NOT NULL DEFAULT 0,
                        failed_count INTEGER NOT NULL DEFAULT 0,
                        source TEXT NOT NULL DEFAULT 'scheduled',
                        created_at TEXT NOT NULL
                    )
                    """
                )

                # Migrate legacy configs with schedule_time earlier than 15:30 (or malformed) to 15:30
                row = conn.execute("SELECT schedule_time FROM watchlist_config WHERE id = 1").fetchone()
                if row is not None:
                    raw_t = str(row["schedule_time"] or "").strip()
                    clamped_t = clamp_schedule_time(raw_t)
                    if clamped_t != raw_t:
                        conn.execute(
                            "UPDATE watchlist_config SET schedule_time = ? WHERE id = 1",
                            (clamped_t,),
                        )

    def get_config(self) -> WatchlistConfigRecord:
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM watchlist_config WHERE id = 1").fetchone()
        if row is None:
            return WatchlistConfigRecord(
                codes=[],
                schedule_enabled=True,
                schedule_time=DEFAULT_SCHEDULE_TIME,
                updated_at=None,
            )
        try:
            codes = [str(c) for c in json.loads(row["codes_json"]) if str(c).strip()]
        except Exception:
            codes = []
        return WatchlistConfigRecord(
            codes=codes,
            schedule_enabled=bool(int(row["schedule_enabled"])),
            schedule_time=clamp_schedule_time(row["schedule_time"]),
            updated_at=str(row["updated_at"]),
        )

    def save_config(
        self,
        codes: list[str],
        schedule_enabled: bool | None = None,
        schedule_time: str | None = None,
    ) -> WatchlistConfigRecord:
        norm_codes = normalize_watchlist_code_list(codes)
        current = self.get_config()
        enabled_val = current.schedule_enabled if schedule_enabled is None else bool(schedule_enabled)
        time_val = current.schedule_time if schedule_time is None else validate_schedule_time(schedule_time)
        now_str = datetime.now(MARKET_TZ).strftime("%Y-%m-%d %H:%M:%S")
        codes_json = json.dumps(norm_codes, ensure_ascii=False)

        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO watchlist_config (id, codes_json, schedule_enabled, schedule_time, updated_at)
                    VALUES (1, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        codes_json = excluded.codes_json,
                        schedule_enabled = excluded.schedule_enabled,
                        schedule_time = excluded.schedule_time,
                        updated_at = excluded.updated_at
                    """,
                    (codes_json, 1 if enabled_val else 0, time_val, now_str),
                )
        return WatchlistConfigRecord(
            codes=norm_codes,
            schedule_enabled=enabled_val,
            schedule_time=time_val,
            updated_at=now_str,
        )

    def save_snapshot(
        self,
        resp: WatchlistScanResponse,
        source: str = "scheduled",
    ) -> bool:
        """Persist a daily snapshot keyed by `resp.as_of_date`.

        Returns True if saved/updated, False if skipped (e.g. total failure or would
        downgrade an existing cleaner snapshot for the same trading date & code set).
        """
        if resp.upstream_failed or resp.scanned_count <= 0 or resp.failed_count >= resp.scanned_count:
            return False

        as_of = str(resp.as_of_date)[:10]
        if not as_of:
            return False

        now_str = datetime.now(MARKET_TZ).strftime("%Y-%m-%d %H:%M:%S")
        codes_json = json.dumps(resp.codes, ensure_ascii=False)
        resp_json = json.dumps(resp.model_dump(), ensure_ascii=False)

        with self._lock, closing(self._connect()) as conn:
            with conn:
                existing = conn.execute(
                    "SELECT codes_json, failed_count FROM watchlist_snapshots WHERE as_of_date = ?",
                    (as_of,),
                ).fetchone()
                if existing is not None:
                    try:
                        prev_codes = set(json.loads(existing["codes_json"]))
                    except Exception:
                        prev_codes = set()
                    prev_failed = int(existing["failed_count"])
                    # Never downgrade a clean snapshot for the same code set with a partial failure
                    if prev_codes == set(resp.codes) and prev_failed == 0 and resp.failed_count > 0:
                        return False

                conn.execute(
                    """
                    INSERT INTO watchlist_snapshots (
                        as_of_date, codes_json, response_json,
                        market_weather_regime, market_weather_label,
                        scanned_count, failed_count, source, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(as_of_date) DO UPDATE SET
                        codes_json = excluded.codes_json,
                        response_json = excluded.response_json,
                        market_weather_regime = excluded.market_weather_regime,
                        market_weather_label = excluded.market_weather_label,
                        scanned_count = excluded.scanned_count,
                        failed_count = excluded.failed_count,
                        source = excluded.source,
                        created_at = excluded.created_at
                    """,
                    (
                        as_of,
                        codes_json,
                        resp_json,
                        resp.market_weather_regime,
                        resp.market_weather_label,
                        resp.scanned_count,
                        resp.failed_count,
                        source,
                        now_str,
                    ),
                )
                # Keep only the most recent MAX_SNAPSHOT_RETENTION trading days
                conn.execute(
                    """
                    DELETE FROM watchlist_snapshots
                    WHERE as_of_date NOT IN (
                        SELECT as_of_date FROM watchlist_snapshots
                        ORDER BY as_of_date DESC
                        LIMIT ?
                    )
                    """,
                    (MAX_SNAPSHOT_RETENTION,),
                )
        return True

    def list_snapshots(self, limit: int = 15) -> list[WatchlistSnapshotSummary]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT as_of_date, codes_json, scanned_count, failed_count,
                       market_weather_regime, market_weather_label, source, created_at
                FROM watchlist_snapshots
                ORDER BY as_of_date DESC
                LIMIT ?
                """,
                (max(1, min(int(limit), MAX_SNAPSHOT_RETENTION)),),
            ).fetchall()
        out: list[WatchlistSnapshotSummary] = []
        for r in rows:
            try:
                codes_cnt = len(json.loads(r["codes_json"]))
            except Exception:
                codes_cnt = int(r["scanned_count"])
            out.append(
                WatchlistSnapshotSummary(
                    as_of_date=str(r["as_of_date"]),
                    codes_count=codes_cnt,
                    scanned_count=int(r["scanned_count"]),
                    failed_count=int(r["failed_count"]),
                    market_weather_regime=str(r["market_weather_regime"]),
                    market_weather_label=str(r["market_weather_label"]),
                    source=str(r["source"]),
                    created_at=str(r["created_at"]),
                )
            )
        return out

    def get_snapshot(self, as_of_date: str) -> StoredSnapshot | None:
        key = str(as_of_date or "").strip()[:10]
        if not key:
            return None
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT as_of_date, response_json, source, created_at FROM watchlist_snapshots WHERE as_of_date = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        return StoredSnapshot(
            as_of_date=str(row["as_of_date"]),
            response=WatchlistScanResponse(**json.loads(row["response_json"])),
            source=str(row["source"]),
            created_at=str(row["created_at"]),
        )

    def get_latest_snapshot(self) -> StoredSnapshot | None:
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT as_of_date, response_json, source, created_at
                FROM watchlist_snapshots
                ORDER BY as_of_date DESC
                LIMIT 1
                """
            ).fetchone()
        if row is None:
            return None
        return StoredSnapshot(
            as_of_date=str(row["as_of_date"]),
            response=WatchlistScanResponse(**json.loads(row["response_json"])),
            source=str(row["source"]),
            created_at=str(row["created_at"]),
        )

    def get_previous_snapshot(self, before_as_of_date: str) -> StoredSnapshot | None:
        key = str(before_as_of_date or "").strip()[:10]
        if not key:
            return None
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT as_of_date, response_json, source, created_at
                FROM watchlist_snapshots
                WHERE as_of_date < ?
                ORDER BY as_of_date DESC
                LIMIT 1
                """,
                (key,),
            ).fetchone()
        if row is None:
            return None
        return StoredSnapshot(
            as_of_date=str(row["as_of_date"]),
            response=WatchlistScanResponse(**json.loads(row["response_json"])),
            source=str(row["source"]),
            created_at=str(row["created_at"]),
        )
