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
