"""jquants_lab.market_data の純粋関数テスト。ネットワーク・実データなし。"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jquants_lab.market_data import (
    ADJUSTMENT_SCOPE,
    normalize_daily_bars,
)
from jquants_lab.synthetic import make_daily_bars


def test_raw_basis_maps_only_unadjusted_fields():
    records = make_daily_bars(codes=("7203",), days=2)
    records[0]["AdjustmentClose"] = 99999.0
    rows = normalize_daily_bars(records, price_basis="raw")
    assert len(rows) == 2
    assert rows[0]["Close"] == records[0]["Close"]
    assert rows[0]["PriceBasis"] == "raw"
    assert rows[0]["AdjustmentScope"] == "none"


def test_adjusted_basis_uses_adjusted_fields_and_marks_scope():
    records = make_daily_bars(codes=("7203",), days=2)
    records[0]["AdjustmentOpen"] = 100000.0
    records[0]["AdjustmentHigh"] = 105000.0
    records[0]["AdjustmentLow"] = 99000.0
    records[0]["AdjustmentClose"] = 99999.0
    records[0]["AdjustmentVolume"] = records[0]["Volume"]
    rows = normalize_daily_bars(records, price_basis="split_rights_adjusted")
    assert rows[0]["Close"] == 99999.0
    assert rows[0]["PriceBasis"] == "split_rights_adjusted"
    assert rows[0]["AdjustmentScope"] == ADJUSTMENT_SCOPE


def test_adjusted_basis_does_not_fallback_to_raw_when_missing():
    record = make_daily_bars(codes=("7203",), days=1)[0]
    for name in ("AdjustmentOpen", "AdjustmentHigh", "AdjustmentLow", "AdjustmentClose"):
        record.pop(name)
    with pytest.raises(ValueError, match="missing split_rights_adjusted OHLC"):
        normalize_daily_bars([record], price_basis="split_rights_adjusted")


def test_no_trade_all_null_row_is_skipped_but_partial_null_is_rejected():
    record = make_daily_bars(codes=("7203",), days=1)[0]
    no_trade = {
        "Date": "2024-01-10", "Code": "7203",
        "Open": None, "High": None, "Low": None, "Close": None, "Volume": None,
    }
    assert normalize_daily_bars([no_trade]) == []
    partial = dict(record, Close=None)
    with pytest.raises(ValueError, match="partially missing"):
        normalize_daily_bars([partial])


def test_duplicate_keys_are_rejected_not_silently_deduped():
    record = make_daily_bars(codes=("7203",), days=1)[0]
    with pytest.raises(ValueError, match="duplicate daily bar"):
        normalize_daily_bars([record, dict(record)])


def test_invalid_ohlc_and_volume_are_rejected():
    record = make_daily_bars(codes=("7203",), days=1)[0]
    with pytest.raises(ValueError, match="inconsistent OHLC"):
        normalize_daily_bars([dict(record, High=1.0)])
    with pytest.raises(ValueError, match="negative volume"):
        normalize_daily_bars([dict(record, Volume=-1)])


def test_records_are_sorted_by_code_then_date():
    records = make_daily_bars(codes=("7203", "6758"), days=2)
    reversed_records = list(reversed(records))
    rows = normalize_daily_bars(reversed_records)
    keys = [(row["Code"], row["Date"]) for row in rows]
    assert keys == sorted(keys)


def test_unknown_price_basis_is_rejected():
    with pytest.raises(ValueError, match="price_basis"):
        normalize_daily_bars([], price_basis="auto_adjust")
