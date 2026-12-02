"""Unit tests for the SQLite Paper Bottom-Fish Journal."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from renovate.data.models import PaperTradeCreate
from renovate.storage.journal import PaperTradeJournal


def test_journal_crud_and_settlement(tmp_path: Path):
    journal = PaperTradeJournal(tmp_path / "journal.sqlite3")
    created = journal.add_trade(
        PaperTradeCreate(
            code="600519",
            name="贵州茅台",
            entry_date="2026-07-15",
            entry_price=1500.0,
            amount_yuan=100000.0,
            market_regime="bear_veto",
            overall_light="red",
        )
    )
    assert created.id > 0
    assert len(journal.list_trades()) == 1

    # Simulate subsequent price drop after impulsive bottom-fishing
    dates = pd.bdate_range("2026-07-15", periods=20)
    prices = [1500.0] + [1500.0 - 15.0 * i for i in range(1, 20)]
    df = pd.DataFrame({"date": [d.strftime("%Y-%m-%d") for d in dates], "close": prices})

    settled = journal.settle_entry(created, df)
    assert settled.return_5d_pct == round((prices[5] / 1500.0 - 1.0) * 100.0, 2)
    assert settled.return_15d_pct == round((prices[15] / 1500.0 - 1.0) * 100.0, 2)
    assert settled.pnl_yuan is not None and settled.pnl_yuan < 0

    assert journal.delete_trade(created.id) is True
    assert journal.list_trades() == []


def test_journal_settlement_handles_ex_dividend_split_without_fake_loss(tmp_path: Path):
    # Regression #5: User recorded entry_price=100.0 before a 10-for-10 split.
    # After the split, the forward-adjusted K-line shows entry_date close=50.0
    # and latest close=55.0 (true +10% gain, NOT a fake -45% loss!).
    journal = PaperTradeJournal(tmp_path / "journal.sqlite3")
    entry = journal.add_trade(
        PaperTradeCreate(
            code="600519",
            name="贵州茅台",
            entry_date="2026-06-01",
            entry_price=100.0,
            amount_yuan=100000.0,
        )
    )
    dates = pd.bdate_range("2026-06-01", periods=10)
    # Forward-adjusted prices post-split: 50.0 -> 55.0 (+10%)
    qfq_prices = [50.0, 50.5, 51.0, 51.5, 52.0, 52.5, 53.0, 53.5, 54.0, 55.0]
    df = pd.DataFrame({"date": [d.strftime("%Y-%m-%d") for d in dates], "close": qfq_prices})

    settled = journal.settle_entry(entry, df)
    assert settled.return_pct == 10.0
    assert settled.pnl_yuan == 10000.0
    assert settled.return_5d_pct == 5.0


def test_journal_entry_plan_persistence_and_legacy_sqlite_migration(tmp_path: Path):
    import sqlite3

    db_path = tmp_path / "legacy_journal.sqlite3"
    # Create a pre-Batch-8 legacy schema with 1 existing row
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE paper_trades (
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
        conn.execute(
            """
            INSERT INTO paper_trades
                (code, name, entry_date, entry_price, amount_yuan, market_regime, overall_light, note, created_at)
            VALUES ('002594', '比亚迪', '2026-11-20', 260.0, 100000.0, 'bear_veto', 'red', '旧记录', '2026-11-20 15:00:00')
            """
        )

    # Opening PaperTradeJournal MUST safely migrate existing DB without losing legacy row
    journal = PaperTradeJournal(db_path)
    created = journal.add_trade(
        PaperTradeCreate(
            code="300308",
            name="中际旭创",
            entry_date="2026-11-25",
            entry_price=500.0,
            amount_yuan=50000.0,
            market_regime="caution",
            overall_light="yellow",
            note="带计划记录",
            stop_price=450.0,
            stop_dist_pct=11.04,
            target_1=610.0,
            risk_reward_ratio=2.2,
            cap_pct=9.1,
            weight_pct=8.5,
            acute_crash_day=False,
            structure_label="震荡整理",
        )
    )
    trades = journal.list_trades()
    assert len(trades) == 2

    new_t = next(t for t in trades if t.code == "300308")
    assert new_t.id == created.id
    assert new_t.stop_price == 450.0
    assert new_t.stop_dist_pct == 11.04
    assert new_t.target_1 == 610.0
    assert new_t.risk_reward_ratio == 2.2
    assert new_t.cap_pct == 9.1
    assert new_t.weight_pct == 8.5
    assert new_t.acute_crash_day is False
    assert new_t.structure_label == "震荡整理"

    # Legacy row preserves all new fields as None
    old_t = next(t for t in trades if t.code == "002594")
    assert old_t.stop_price is None
    assert old_t.cap_pct is None
    assert old_t.weight_pct is None
    assert old_t.acute_crash_day is None
    assert old_t.structure_label is None


def test_journal_settlement_intraday_stop_breach_then_recovery(tmp_path: Path):
    """Case 1: Intraday low <= stop_price then rebounds to close above entry -> stop MUST trigger at stop_price."""
    journal = PaperTradeJournal(tmp_path / "j1.sqlite3")
    entry = journal.add_trade(
        PaperTradeCreate(
            code="300308",
            name="中际旭创",
            entry_date="2026-11-10",
            entry_price=100.0,
            stop_price=92.0,
        )
    )
    df = pd.DataFrame(
        [
            {"date": "2026-11-10", "open": 100.0, "high": 101.0, "low": 90.0, "close": 100.0},  # T+0 entry day: ignore!
            {"date": "2026-11-11", "open": 99.0, "high": 102.0, "low": 95.0, "close": 101.0},   # T+1 safe
            {"date": "2026-11-12", "open": 98.0, "high": 104.0, "low": 91.5, "close": 103.0},   # Intraday breach (91.5<=92) then recovered to 103!
            {"date": "2026-11-13", "open": 103.0, "high": 108.0, "low": 102.0, "close": 107.0},
        ]
    )
    s = journal.settle_entry(entry, df)
    assert s.stop_hit_date == "2026-11-12"
    assert s.exit_if_stopped_pct == -8.0  # Filled at stop_price 92.0 (-8.0%), NOT close 103!
    assert s.return_pct == 7.0  # Hold-to-latest return is +7.0%
    assert s.min_low_since_entry == 91.5
    assert s.max_high_since_entry == 108.0
    assert s.mae_pct == -8.5
    assert s.mfe_pct == 8.0


def test_journal_settlement_gap_down_through_stop_fills_at_open(tmp_path: Path):
    """Case 2: Overnight gap-down (or one-word limit-down) opens below stop_price -> fills at open."""
    journal = PaperTradeJournal(tmp_path / "j2.sqlite3")
    entry = journal.add_trade(
        PaperTradeCreate(
            code="300308",
            name="中际旭创",
            entry_date="2026-11-10",
            entry_price=100.0,
            stop_price=92.0,
        )
    )
    df = pd.DataFrame(
        [
            {"date": "2026-11-10", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0},
            {"date": "2026-11-11", "open": 99.0, "high": 101.0, "low": 96.0, "close": 97.0},
            {"date": "2026-11-12", "open": 85.0, "high": 85.0, "low": 85.0, "close": 85.0},  # Gap/one-word below 92!
            {"date": "2026-11-13", "open": 86.0, "high": 90.0, "low": 84.0, "close": 89.0},
        ]
    )
    s = journal.settle_entry(entry, df)
    assert s.stop_hit_date == "2026-11-12"
    assert s.exit_if_stopped_pct == -15.0  # Filled at gap open 85.0 (-15.0%), NOT stop 92.0!
    assert s.min_low_since_entry == 84.0
    assert s.max_high_since_entry == 101.0
    assert s.mae_pct == -16.0
    assert s.mfe_pct == 1.0


def test_journal_settlement_never_hits_stop_and_same_day_entry(tmp_path: Path):
    """Case 3: Never hits stop -> stop_hit_date & exit_if_stopped_pct are None, MAE/MFE still tracked."""
    journal = PaperTradeJournal(tmp_path / "j3.sqlite3")
    entry = journal.add_trade(
        PaperTradeCreate(
            code="600519",
            name="贵州茅台",
            entry_date="2026-11-10",
            entry_price=100.0,
            stop_price=92.0,
        )
    )
    # 3a. Same-day entry (no subsequent bars yet)
    df_same = pd.DataFrame([{"date": "2026-11-10", "open": 100.0, "high": 102.0, "low": 91.0, "close": 100.0}])
    s_same = journal.settle_entry(entry, df_same)
    assert s_same.min_low_since_entry is None
    assert s_same.stop_hit_date is None
    assert s_same.exit_if_stopped_pct is None

    # 3b. Subsequent bars stay strictly above 92.0
    df = pd.DataFrame(
        [
            {"date": "2026-11-10", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0},
            {"date": "2026-11-11", "open": 100.5, "high": 105.0, "low": 95.0, "close": 104.0},
            {"date": "2026-11-12", "open": 104.0, "high": 112.0, "low": 103.0, "close": 110.0},
        ]
    )
    s = journal.settle_entry(entry, df)
    assert s.stop_hit_date is None
    assert s.exit_if_stopped_pct is None
    assert s.min_low_since_entry == 95.0
    assert s.max_high_since_entry == 112.0
    assert s.mae_pct == -5.0
    assert s.mfe_pct == 12.0


def test_journal_min_low_max_high_converted_back_to_entry_price_basis_after_split(tmp_path: Path):
    """After a 2-for-1 ex-split (qfq halves historical prices), min_low/max_high must match entry_price/stop_price scale."""
    journal = PaperTradeJournal(tmp_path / "j_split.sqlite3")
    entry = journal.add_trade(
        PaperTradeCreate(
            code="300308",
            name="中际旭创",
            entry_date="2026-11-10",
            entry_price=100.0,
            stop_price=90.0,
        )
    )
    # Forward-adjusted (qfq) series after 2-for-1 split: entry bar close=50.0 -> adj_scale = 0.5
    df_qfq = pd.DataFrame(
        [
            {"date": "2026-11-10", "open": 50.0, "high": 50.5, "low": 49.5, "close": 50.0},
            {"date": "2026-11-11", "open": 49.0, "high": 58.0, "low": 44.0, "close": 55.0},  # qfq low 44.0 == entry-basis 88.0 (< 90.0 stop!)
        ]
    )
    s = journal.settle_entry(entry, df_qfq)
    assert s.min_low_since_entry == 88.0  # Directly comparable with stop_price=90.0
    assert s.max_high_since_entry == 116.0
    assert s.mae_pct == -12.0
    assert s.mfe_pct == 16.0
    assert s.stop_hit_date == "2026-11-11"
    assert s.exit_if_stopped_pct == -10.0
