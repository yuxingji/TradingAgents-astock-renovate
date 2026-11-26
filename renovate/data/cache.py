"""Lightweight SQLite TTL cache to keep external API calls fast and polite."""

from __future__ import annotations

from contextlib import closing
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class SqliteTTLCache:
    """Thread-safe key-value JSON cache backed by local SQLite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS kv_cache (
                        cache_key TEXT PRIMARY KEY,
                        payload TEXT NOT NULL,
                        expires_at REAL NOT NULL
                    )
                    """
                )

    def get(self, key: str) -> Any | None:
        now = time.time()
        with self._lock, closing(self._connect()) as conn:
            with conn:
                row = conn.execute(
                    "SELECT payload, expires_at FROM kv_cache WHERE cache_key = ?",
                    (key,),
                ).fetchone()
                if not row:
                    return None
                payload, expires_at = row
                if expires_at < now:
                    conn.execute("DELETE FROM kv_cache WHERE cache_key = ?", (key,))
                    return None
                return json.loads(payload)

    def set(self, key: str, value: Any, ttl_seconds: int) -> None:
        expires_at = time.time() + max(1, ttl_seconds)
        serialized = json.dumps(value, ensure_ascii=False)
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO kv_cache (cache_key, payload, expires_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        payload = excluded.payload,
                        expires_at = excluded.expires_at
                    """,
                    (key, serialized, expires_at),
                )
