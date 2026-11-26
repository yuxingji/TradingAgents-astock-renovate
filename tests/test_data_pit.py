"""Unit tests for A-share ticker normalization and point-in-time safety."""

from __future__ import annotations

import pytest

from renovate.data.client import get_em_secid, get_market_prefix, is_historical_date, normalize_a_share_code


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("600519", "600519"),
        ("SH600519", "600519"),
        ("600519.SH", "600519"),
        ("sz000001", "000001"),
        ("300750.sz", "300750"),
        ("920001", "920001"),
        ("BJ920001", "920001"),
    ],
)
def test_normalize_valid_a_share_codes(raw: str, expected: str):
    assert normalize_a_share_code(raw) == expected


@pytest.mark.parametrize("bad", ["00700", "0700.HK", "AAPL", "TSLA", "", "123"])
def test_reject_non_a_share_codes(bad: str):
    with pytest.raises(ValueError):
        normalize_a_share_code(bad)


def test_beijing_920_prefix_and_secid():
    assert get_market_prefix("920001") == "bj"
    assert get_market_prefix("600519") == "sh"
    assert get_market_prefix("000001") == "sz"
    assert get_em_secid("600519") == "1.600519"
    assert get_em_secid("000001") == "0.000001"
    assert get_em_secid("920001") == "0.920001"


def test_historical_date_detection():
    assert is_historical_date("2025-07-15") is True
    assert is_historical_date(None) is False
    with pytest.raises(ValueError):
        is_historical_date("not-a-date")
