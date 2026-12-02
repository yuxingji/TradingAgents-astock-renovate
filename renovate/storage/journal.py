"""SQLite-backed Paper Bottom-Fish & Discipline Review Journal (模拟单与纪律复盘账本).

Persists virtual trades along with their entry-plan snapshot (stop, stop distance,
target_1, R:R, position cap, planned weight_pct, acute_crash_day, structure_label —
never storing user account capital), and settles realized returns, MAE/MFE, and
path-dependent stop execution (`stop_hit_date`, `exit_if_stopped_pct`) on a
forward-adjusted (ex-dividend aligned) basis respecting A-share T+1 rules.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
from pathlib import Path
import sqlite3
import threading
from typing import Any

import pandas as pd

from renovate.config import MARKET_TZ
from renovate.data.models import PaperTradeCreate, PaperTradeEntry

_ENTRY_PLAN_COLUMNS: tuple[tuple[str, str], ...] = (
    ("stop_price", "REAL"),
    ("stop_dist_pct", "REAL"),
    ("target_1", "REAL"),
    ("risk_reward_ratio", "REAL"),
    ("cap_pct", "REAL"),
    ("weight_pct", "REAL"),
    ("acute_crash_day", "INTEGER"),
    ("structure_label", "TEXT"),
)


def _opt_float(val: Any, ndigits: int | None = None) -> float | None:
    if val is None:
        return None
    f = float(val)
    return round(f, ndigits) if ndigits is not None else f


def _opt_bool(val: Any) -> bool | None:
    if val is None:
        return None
    return bool(int(val))


class PaperTradeJournal:
    """Thread-safe local SQLite store for virtual trades and entry-plan snapshots."""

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
                        created_at TEXT NOT NULL,
                        stop_price REAL,
                        stop_dist_pct REAL,
                        target_1 REAL,
                        risk_reward_ratio REAL,
                        cap_pct REAL,
                        weight_pct REAL,
                        acute_crash_day INTEGER,
                        structure_label TEXT
                    )
                    """
                )
                # Safe non-destructive migration for pre-Batch-8 SQLite files
                existing_cols = {
                    str(r["name"])
                    for r in conn.execute("PRAGMA table_info(paper_trades)").fetchall()
                }
                for col_name, col_type in _ENTRY_PLAN_COLUMNS:
                    if col_name not in existing_cols:
                        conn.execute(f"ALTER TABLE paper_trades ADD COLUMN {col_name} {col_type}")

    def add_trade(self, item: PaperTradeCreate) -> PaperTradeEntry:
        now_str = datetime.now(MARKET_TZ).strftime("%Y-%m-%d %H:%M:%S")
        crash_int = None if item.acute_crash_day is None else (1 if item.acute_crash_day else 0)
        with self._lock, closing(self._connect()) as conn:
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO paper_trades (
                        code, name, entry_date, entry_price, amount_yuan,
                        market_regime, overall_light, note, created_at,
                        stop_price, stop_dist_pct, target_1, risk_reward_ratio,
                        cap_pct, weight_pct, acute_crash_day, structure_label
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        _opt_float(item.stop_price),
                        _opt_float(item.stop_dist_pct),
                        _opt_float(item.target_1),
                        _opt_float(item.risk_reward_ratio),
                        _opt_float(item.cap_pct),
                        _opt_float(item.weight_pct),
                        crash_int,
                        item.structure_label,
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
            stop_price=_opt_float(item.stop_price, 3),
            stop_dist_pct=_opt_float(item.stop_dist_pct, 2),
            target_1=_opt_float(item.target_1, 3),
            risk_reward_ratio=_opt_float(item.risk_reward_ratio, 2),
            cap_pct=_opt_float(item.cap_pct, 2),
            weight_pct=_opt_float(item.weight_pct, 2),
            acute_crash_day=item.acute_crash_day,
            structure_label=item.structure_label,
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
                stop_price=_opt_float(r["stop_price"], 3),
                stop_dist_pct=_opt_float(r["stop_dist_pct"], 2),
                target_1=_opt_float(r["target_1"], 3),
                risk_reward_ratio=_opt_float(r["risk_reward_ratio"], 2),
                cap_pct=_opt_float(r["cap_pct"], 2),
                weight_pct=_opt_float(r["weight_pct"], 2),
                acute_crash_day=_opt_bool(r["acute_crash_day"]),
                structure_label=str(r["structure_label"]) if r["structure_label"] is not None else None,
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
        """Populate realized returns, MAE/MFE, and path-dependent T+1 stop execution.

        Ex-dividend / split safety: aligns `base_price` to the forward-adjusted close
        on or immediately preceding `entry_date`, and scales `stop_price` by the same
        adjustment ratio so subsequent splits/dividends never fabricate fake losses or
        bogus stop triggers.
        """
        if kline_df is None or kline_df.empty or entry.entry_price <= 0:
            return entry

        df = kline_df.sort_values("date").reset_index(drop=True)
        on_or_before = df[df["date"] <= entry.entry_date]
        if not on_or_before.empty:
            base_price = float(on_or_before.iloc[-1]["close"])
        else:
            base_price = float(entry.entry_price)

        if base_price <= 0:
            return entry

        after = df[df["date"] > entry.entry_date].reset_index(drop=True)
        latest_row = df.iloc[-1]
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

        # Path-dependent MAE/MFE & T+1 stop trigger detection strictly after entry_date
        min_low: float | None = None
        max_high: float | None = None
        mae_pct: float | None = None
        mfe_pct: float | None = None
        stop_hit_date: str | None = None
        exit_if_stopped_pct: float | None = None

        if not after.empty:
            low_col = after["low"].astype(float) if "low" in after.columns else after["close"].astype(float)
            high_col = after["high"].astype(float) if "high" in after.columns else after["close"].astype(float)
            open_col = after["open"].astype(float) if "open" in after.columns else after["close"].astype(float)
            adj_scale = base_price / float(entry.entry_price)
            min_low_qfq = float(low_col.min())
            max_high_qfq = float(high_col.max())
            # Convert qfq extrema back to raw entry-price scale so they remain directly
            # comparable with `entry_price` and `stop_price` even after ex-dividend/splits.
            min_low_entry = min_low_qfq / adj_scale
            max_high_entry = max_high_qfq / adj_scale
            min_low = round(min_low_entry, 3 if min_low_entry < 10 else 2)
            max_high = round(max_high_entry, 3 if max_high_entry < 10 else 2)
            mae_pct = round((min_low_qfq / base_price - 1.0) * 100.0, 2)
            mfe_pct = round((max_high_qfq / base_price - 1.0) * 100.0, 2)

            if entry.stop_price is not None and entry.stop_price > 0:
                eff_stop = float(entry.stop_price) * adj_scale
                for idx, bar in after.iterrows():
                    bar_open = float(open_col.iloc[idx])
                    bar_low = float(low_col.iloc[idx])
                    if bar_low <= eff_stop or bar_open <= eff_stop:
                        stop_hit_date = str(bar["date"])[:10]
                        # Gap-down / one-word limit-down opening below stop fills at open;
                        # intraday breach fills at the stop price.
                        fill_price = min(eff_stop, bar_open)
                        exit_if_stopped_pct = round((fill_price / base_price - 1.0) * 100.0, 2)
                        break

        return entry.model_copy(
            update={
                "latest_price": round(latest_price, 3 if latest_price < 10 else 2),
                "latest_date": str(latest_row["date"])[:10],
                "return_pct": ret_latest,
                "pnl_yuan": pnl_yuan,
                "return_5d_pct": ret_5d,
                "return_15d_pct": ret_15d,
                "min_low_since_entry": min_low,
                "max_high_since_entry": max_high,
                "mae_pct": mae_pct,
                "mfe_pct": mfe_pct,
                "stop_hit_date": stop_hit_date,
                "exit_if_stopped_pct": exit_if_stopped_pct,
            }
        )
