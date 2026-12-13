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
    assert rows[0]["AdjustmentFactor"] == records[0]["AdjustmentFactor"]


def test_adjusted_basis_uses_adjusted_fields_and_marks_scope():
    records = make_daily_bars(codes=("7203",), days=2)
    for record in records:
        record["AdjustmentOpen"] = 100000.0
        record["AdjustmentHigh"] = 105000.0
        record["AdjustmentLow"] = 99000.0
        record["AdjustmentClose"] = 99999.0
        record["AdjustmentVolume"] = record["Volume"]
    rows = normalize_daily_bars(records, price_basis="split_rights_adjusted")
    assert rows[0]["Close"] == 99999.0
    assert rows[0]["PriceBasis"] == "split_rights_adjusted"
    assert rows[0]["AdjustmentScope"] == ADJUSTMENT_SCOPE
    assert rows[0]["AdjustmentFactor"] == records[0]["AdjustmentFactor"]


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
    with pytest.raises(ValueError, match="incomplete raw OHLC/Volume"):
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


def test_traded_rows_require_volume_for_selected_basis():
    record = make_daily_bars(codes=("7203",), days=1)[0]
    with pytest.raises(ValueError, match="incomplete raw OHLC/Volume"):
        normalize_daily_bars([dict(record, Volume=None)])
    adjusted = dict(record, AdjustmentOpen=100.0, AdjustmentHigh=105.0,
                    AdjustmentLow=99.0, AdjustmentClose=103.0,
                    AdjustmentVolume=None)
    with pytest.raises(ValueError, match="missing split_rights_adjusted Volume"):
        normalize_daily_bars([adjusted], price_basis="split_rights_adjusted")



def test_adjustment_factor_is_required_finite_positive_and_preserved():
    record = make_daily_bars(codes=("7203",), days=1)[0]
    for invalid in (None, 0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="AdjustmentFactor"):
            normalize_daily_bars([dict(record, AdjustmentFactor=invalid)])

    missing = dict(record)
    missing.pop("AdjustmentFactor")
    with pytest.raises(ValueError, match="AdjustmentFactor"):
        normalize_daily_bars([missing])


def test_no_trade_row_with_adjusted_values_is_rejected():
    no_trade = {
        "Date": "2024-01-10", "Code": "7203",
        "Open": None, "High": None, "Low": None, "Close": None, "Volume": None,
        "AdjustmentOpen": 10.0, "AdjustmentHigh": 11.0,
        "AdjustmentLow": 9.0, "AdjustmentClose": 10.0,
        "AdjustmentVolume": None,
    }
    with pytest.raises(ValueError, match="adjusted values on a no-trade row"):
        normalize_daily_bars([no_trade], price_basis="split_rights_adjusted")
