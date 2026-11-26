"""SQLite-backed Paper Bottom-Fish Journal (手痒模拟抄底本 & 躲坑复盘账本).

Lets impulsive retail investors log a virtual 100k RMB bottom-fishing trade
instead of risking real capital, then automatically settles 5-day, 15-day,
and latest real returns from actual A-share K-lines on a consistent
forward-adjusted (ex-dividend aligned) basis.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
from pathlib import Path
import sqlite3
import threading

import pandas as pd

from renovate.config import MARKET_TZ
from renovate.data.models import PaperTradeCreate, PaperTradeEntry


class PaperTradeJournal:
    """Thread-safe local SQLite store for virtual bottom-fishing trades."""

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
                    CREATE TABLE IF NOT EXISTS paper_trades (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        code TEXT NOT NULL,
                        name TEXT NOT NULL,
                        entry_date TEXT NOT NULL,
                        entry_price REAL NOT NULL,
                        amount_yuan REAL NOT NULL,
                        market_regime TEXT NOT NULL DEFAULT '',
                        overall_light TEXT NOT NULL DEFAULT 'red',
                        note TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL
                    )
                    """
                )

    def add_trade(self, item: PaperTradeCreate) -> PaperTradeEntry:
        now_str = datetime.now(MARKET_TZ).strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, closing(self._connect()) as conn:
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO paper_trades
                        (code, name, entry_date, entry_price, amount_yuan, market_regime, overall_light, note, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item.code,
                        item.name,
                        item.entry_date[:10],
                        float(item.entry_price),
                        float(item.amount_yuan),
                        item.market_regime,
                        item.overall_light,
                        item.note,
                        now_str,
                    ),
                )
                row_id = int(cur.lastrowid)
        return PaperTradeEntry(
            id=row_id,
            code=item.code,
            name=item.name,
            entry_date=item.entry_date[:10],
            entry_price=round(float(item.entry_price), 2),
            amount_yuan=round(float(item.amount_yuan), 2),
            market_regime=item.market_regime,
            overall_light=item.overall_light,
            note=item.note,
            created_at=now_str,
        )

    def list_trades(self) -> list[PaperTradeEntry]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM paper_trades ORDER BY id DESC").fetchall()
        return [
            PaperTradeEntry(
                id=int(r["id"]),
                code=str(r["code"]),
                name=str(r["name"]),
                entry_date=str(r["entry_date"]),
                entry_price=float(r["entry_price"]),
                amount_yuan=float(r["amount_yuan"]),
                market_regime=str(r["market_regime"]),
                overall_light=str(r["overall_light"]),
                note=str(r["note"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def delete_trade(self, trade_id: int) -> bool:
        with self._lock, closing(self._connect()) as conn:
            with conn:
                cur = conn.execute("DELETE FROM paper_trades WHERE id = ?", (trade_id,))
                return cur.rowcount > 0

    @staticmethod
    def settle_entry(entry: PaperTradeEntry, kline_df: pd.DataFrame) -> PaperTradeEntry:
        """Populate latest, +5 trading day, and +15 trading day realized returns.

        Ex-dividend / split safety: when `kline_df` contains a forward-adjusted bar
        on or immediately preceding `entry_date`, use that bar's close as the
        baseline so subsequent splits/dividends never create fake -50% losses.
        """
        if kline_df is None or kline_df.empty or entry.entry_price <= 0:
            return entry

        on_or_before = kline_df[kline_df["date"] <= entry.entry_date]
        if not on_or_before.empty:
            base_price = float(on_or_before.iloc[-1]["close"])
        else:
            base_price = float(entry.entry_price)

        if base_price <= 0:
            return entry

        after = kline_df[kline_df["date"] > entry.entry_date].reset_index(drop=True)
        latest_row = kline_df.iloc[-1]
        latest_price = float(latest_row["close"])
        ret_latest = round((latest_price / base_price - 1.0) * 100.0, 2)
        pnl_yuan = round(entry.amount_yuan * (ret_latest / 100.0), 0)

        ret_5d = None
        if len(after) >= 5:
            p5 = float(after.iloc[4]["close"])
            ret_5d = round((p5 / base_price - 1.0) * 100.0, 2)

        ret_15d = None
        if len(after) >= 15:
            p15 = float(after.iloc[14]["close"])
            ret_15d = round((p15 / base_price - 1.0) * 100.0, 2)

        return entry.model_copy(
            update={
                "latest_price": round(latest_price, 2),
                "latest_date": str(latest_row["date"])[:10],
                "return_pct": ret_latest,
                "pnl_yuan": pnl_yuan,
                "return_5d_pct": ret_5d,
                "return_15d_pct": ret_15d,
            }
        )
