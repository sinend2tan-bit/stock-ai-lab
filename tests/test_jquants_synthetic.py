"""jquants_lab.synthetic の境界 fail-closed 回帰テスト (合成のみ)。"""

from datetime import date, datetime

import pytest

from jquants_lab.synthetic import (
    business_days,
    make_daily_bars,
    make_financials,
    make_master,
)


def test_normal_output_unchanged_shape_and_determinism():
    bars = make_daily_bars(codes=("7203",), days=3, seed=42)
    assert [b["Date"] for b in bars] == ["2024-01-09", "2024-01-10", "2024-01-11"]
    assert bars == make_daily_bars(codes=("7203",), days=3, seed=42)
    assert make_master(codes=("7203",))[0]["Date"] == "2024-01-09"
    assert make_financials(codes=("7203",))[0]["DisclosureNumber"] == "SYN-7203-001"


def test_alphanumeric_code_does_not_crash():
    bars = make_daily_bars(codes=("130A",), days=2)
    assert len(bars) == 2 and bars[0]["Code"] == "130A"


@pytest.mark.parametrize("bad_count", [-1, True, 2.5, "3", None, 100_001])
def test_business_days_rejects_bad_count(bad_count):
    with pytest.raises(ValueError):
        business_days(date(2024, 1, 9), bad_count)


@pytest.mark.parametrize("bad_start", ["2024-01-09", datetime(2024, 1, 9, 12, 0), None])
def test_business_days_rejects_bad_start(bad_start):
    with pytest.raises(ValueError):
        business_days(bad_start, 2)


def test_business_days_overflow_is_value_error():
    with pytest.raises(ValueError):
        business_days(date(9999, 12, 31), 3)


@pytest.mark.parametrize(
    "bad_codes",
    ["7203", (7203,), (" 7203",), ("",), ("7203", "7203"), None, 7203],
)
def test_codes_rejected(bad_codes):
    with pytest.raises(ValueError):
        make_daily_bars(codes=bad_codes, days=1)
    with pytest.raises(ValueError):
        make_master(codes=bad_codes)
    with pytest.raises(ValueError):
        make_financials(codes=bad_codes)


@pytest.mark.parametrize("bad_seed", [None, True, 1.5, "42", [1]])
def test_seed_must_be_int(bad_seed):
    with pytest.raises(ValueError):
        make_daily_bars(days=1, seed=bad_seed)


def test_datetime_rejected_in_master_and_financials():
    with pytest.raises(ValueError):
        make_master(on=datetime(2024, 1, 9, 12, 0))
    with pytest.raises(ValueError):
        make_financials(disclosed=datetime(2024, 2, 9, 12, 0))


def test_zero_days_and_empty_codes_stay_empty():
    assert business_days(date(2024, 1, 9), 0) == []
    assert make_daily_bars(codes=(), days=2) == []
    assert make_daily_bars(days=0) == []
