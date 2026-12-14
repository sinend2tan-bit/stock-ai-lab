"""jquants_lab.market_data の純粋関数テスト。ネットワーク・実データなし。"""
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jquants_lab.market_data import (
    ADJUSTMENT_SCOPE,
    extract_adjustment_events,
    normalize_daily_bars,
    normalize_daily_bars_with_events,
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
        "AdjustmentFactor": 1.0,
    }
    assert normalize_daily_bars([no_trade]) == []
    with pytest.raises(ValueError, match="TurnoverValue on a no-trade row"):
        normalize_daily_bars([dict(no_trade, TurnoverValue=0.0)])
    with pytest.raises(ValueError, match="TurnoverValue on a no-trade row"):
        normalize_daily_bars([dict(no_trade, Va=0.0)])
    missing_factor = dict(no_trade)
    missing_factor.pop("AdjustmentFactor")
    with pytest.raises(ValueError, match="AdjustmentFactor"):
        normalize_daily_bars([missing_factor])
    unknown_event = dict(no_trade, ExRT="4")
    with pytest.raises(ValueError, match="invalid ExRightsType"):
        normalize_daily_bars([unknown_event])
    ambiguous_event = dict(no_trade, AdjustmentFactor=Decimal("0.5"))
    with pytest.raises(ValueError, match="without ExRightsType"):
        normalize_daily_bars([ambiguous_event])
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
        "AdjustmentFactor": 1.0,
        "AdjustmentOpen": 10.0, "AdjustmentHigh": 11.0,
        "AdjustmentLow": 9.0, "AdjustmentClose": 10.0,
        "AdjustmentVolume": None,
    }
    with pytest.raises(ValueError, match="adjusted values on a no-trade row"):
        normalize_daily_bars([no_trade], price_basis="split_rights_adjusted")

def test_normalizer_preserves_ex_rights_type_and_requires_it_for_non_unit_factor():
    record = make_daily_bars(codes=("7203",), days=1)[0]
    record["AdjustmentFactor"] = Decimal("0.5")
    record["ExRT"] = "1"
    row = normalize_daily_bars([record])[0]
    assert row["AdjustmentFactor"] == 0.5
    assert row["ExRightsType"] == "1"

    missing_type = dict(record)
    missing_type.pop("ExRT")
    with pytest.raises(ValueError, match="without ExRightsType"):
        normalize_daily_bars([missing_type])


def test_extract_adjustment_events_preserves_no_trade_event_rows():
    ordinary = make_daily_bars(codes=("7203",), days=1)[0]
    no_trade_event = {
        "Date": "2024-01-10", "Code": "7203",
        "Open": None, "High": None, "Low": None, "Close": None, "Volume": None,
        "AdjustmentFactor": Decimal("0.5"), "ExRT": "3",
    }
    rows = [ordinary, no_trade_event]
    events = extract_adjustment_events(rows)
    assert events == [{
        "Date": "2024-01-10", "Code": "7203",
        "AdjustmentFactor": 0.5, "AdjustmentFactorExact": "0.5", "ExRightsType": "3",
    }]
    # Normal bar output still excludes the no-trade OHLCV row, but calling
    # the normalizer alone must not silently lose the event: it stops unless
    # extraction is explicitly acknowledged.
    with pytest.raises(ValueError, match="no-trade row carrying"):
        normalize_daily_bars(rows)
    assert len(normalize_daily_bars(rows, events_extracted=True)) == 1
    bars, combined_events = normalize_daily_bars_with_events(rows)
    assert len(bars) == 1
    assert combined_events == events


def test_extract_adjustment_events_ignores_no_action_rows():
    record = make_daily_bars(codes=("7203",), days=1)[0]
    assert extract_adjustment_events([record]) == []


def test_extract_adjustment_events_rejects_missing_factor_even_without_event_type():
    no_trade = {
        "Date": "2024-01-10", "Code": "7203",
        "Open": None, "High": None, "Low": None, "Close": None, "Volume": None,
    }
    with pytest.raises(ValueError, match="missing AdjustmentFactor"):
        extract_adjustment_events([no_trade])


@pytest.mark.parametrize("bad_type", ["0", "4", 1, True, "split"])
def test_extract_adjustment_events_rejects_unknown_ex_rights_type(bad_type):
    record = make_daily_bars(codes=("7203",), days=1)[0]
    record["ExRT"] = bad_type
    with pytest.raises(ValueError, match="invalid ExRightsType"):
        extract_adjustment_events([record])


def test_raw_and_canonical_event_aliases_must_agree():
    record = make_daily_bars(codes=("7203",), days=1)[0]
    record["AdjFactor"] = 0.5
    with pytest.raises(ValueError, match="conflicting AdjustmentFactor/AdjFactor"):
        extract_adjustment_events([record])
    with pytest.raises(ValueError, match="conflicting AdjustmentFactor/AdjFactor"):
        normalize_daily_bars([record])

    factor_conflict = make_daily_bars(codes=("7203",), days=1)[0]
    factor_conflict["AdjustmentFactor"] = Decimal("0.5")
    factor_conflict["AdjFactor"] = Decimal("0.5")
    factor_conflict["ExRightsType"] = "1"
    factor_conflict["ExRT"] = "2"
    with pytest.raises(ValueError, match="conflicting ExRightsType/ExRT"):
        extract_adjustment_events([factor_conflict])
    with pytest.raises(ValueError, match="conflicting ExRightsType/ExRT"):
        normalize_daily_bars([factor_conflict])


def test_matching_raw_and_canonical_event_aliases_are_accepted():
    record = make_daily_bars(codes=("7203",), days=1)[0]
    record["AdjFactor"] = record["AdjustmentFactor"]
    record["ExRT"] = record.get("ExRightsType")
    assert extract_adjustment_events([record]) == []
    assert normalize_daily_bars([record])[0]["AdjustmentFactor"] == 1.0


def test_extract_adjustment_events_rejects_ambiguous_factor_and_duplicate_rows():
    record = make_daily_bars(codes=("7203",), days=1)[0]
    missing_type = dict(record, AdjustmentFactor=Decimal("0.5"))
    with pytest.raises(ValueError, match="without ExRightsType"):
        extract_adjustment_events([missing_type])

    missing_factor = dict(record, ExRT="1")
    missing_factor.pop("AdjustmentFactor")
    with pytest.raises(ValueError, match="without AdjustmentFactor"):
        extract_adjustment_events([missing_factor])

    with pytest.raises(ValueError, match="duplicate daily bar"):
        extract_adjustment_events([record, dict(record)])



def test_normalize_rejects_non_bool_events_extracted_flag():
    with pytest.raises(ValueError, match="events_extracted must be a bool"):
        normalize_daily_bars([], events_extracted="yes")


@pytest.mark.parametrize(
    "bad_records",
    [None, "records", b"records", 42, 1.5, object()],
    ids=["none", "str", "bytes", "int", "float", "object"],
)
def test_normalize_daily_bars_with_events_rejects_non_sequence_inputs(bad_records):
    with pytest.raises(ValueError, match="records must be a sequence of mappings"):
        normalize_daily_bars_with_events(bad_records)


def test_normalize_daily_bars_with_events_accepts_tuple_input():
    records = tuple(make_daily_bars(codes=("7203",), days=1))
    bars, events = normalize_daily_bars_with_events(records)
    assert len(bars) == 1
    assert events == []



def test_adjustment_factor_exact_decimal_survives_float_compatibility_field():
    from decimal import Decimal

    record = make_daily_bars(codes=("7203",), days=1)[0]
    record["AdjustmentFactor"] = Decimal("0.12345678901234567890123456789")
    record["ExRT"] = "1"

    event = extract_adjustment_events([record])[0]
    row = normalize_daily_bars([record])[0]

    assert event["AdjustmentFactorExact"] == "0.12345678901234567890123456789"
    assert row["AdjustmentFactorExact"] == "0.12345678901234567890123456789"
    assert isinstance(event["AdjustmentFactor"], float)
    assert Decimal(event["AdjustmentFactor"]) != Decimal(event["AdjustmentFactorExact"])


def test_adjustment_factor_exact_rejects_nonfinite_decimal_values():
    from decimal import Decimal

    record = make_daily_bars(codes=("7203",), days=1)[0]
    for value in (Decimal("NaN"), Decimal("Infinity"), Decimal("0"), Decimal("-0.1")):
        with pytest.raises(ValueError, match="finite positive decimal"):
            extract_adjustment_events([dict(record, AdjustmentFactor=value)])


def test_adjustment_factor_near_one_is_not_rounded_to_unit_event():
    from decimal import Decimal

    record = make_daily_bars(codes=("7203",), days=1)[0]
    record["AdjustmentFactor"] = Decimal("1.0000000000000000001")
    record["ExRT"] = "1"

    event = extract_adjustment_events([record])[0]
    row = normalize_daily_bars([record])[0]

    assert event["AdjustmentFactorExact"] == "1.0000000000000000001"
    assert row["AdjustmentFactorExact"] == "1.0000000000000000001"


def test_canonical_exact_factor_survives_renormalization():
    record = make_daily_bars(codes=("7203",), days=1)[0]
    record["AdjustmentFactor"] = 0.12345678901234568
    record["AdjustmentFactorExact"] = "0.12345678901234567890123456789"
    record["ExRT"] = "1"

    event = extract_adjustment_events([record])[0]
    row = normalize_daily_bars([record])[0]

    assert event["AdjustmentFactorExact"] == "0.12345678901234567890123456789"
    assert row["AdjustmentFactorExact"] == "0.12345678901234567890123456789"


@pytest.mark.parametrize(
    "factor,exact",
    [
        (0.5, "999"),
        (0.5, "0.25"),
        ("0.5", "0.25"),
        (1, "2"),
    ],
)
def test_contradictory_exact_factor_fails_closed(factor, exact):
    record = make_daily_bars(codes=("7203",), days=1)[0]
    record["AdjustmentFactor"] = factor
    record["AdjustmentFactorExact"] = exact
    record["ExRT"] = "1"

    with pytest.raises(ValueError, match="conflicting AdjustmentFactor"):
        extract_adjustment_events([record])
    with pytest.raises(ValueError, match="conflicting AdjustmentFactor"):
        normalize_daily_bars([record])


@pytest.mark.parametrize("exact", [0.5, None, True, "0", "-0.5", "NaN"])
def test_invalid_exact_factor_field_fails_closed(exact):
    from decimal import Decimal

    record = make_daily_bars(codes=("7203",), days=1)[0]
    record["AdjustmentFactor"] = Decimal("0.5")
    record["AdjustmentFactorExact"] = exact
    record["ExRT"] = "1"

    with pytest.raises(ValueError, match="AdjustmentFactorExact"):
        extract_adjustment_events([record])
    with pytest.raises(ValueError, match="AdjustmentFactorExact"):
        normalize_daily_bars([record])


def test_adjustment_factor_exact_rejects_non_unit_float_before_emitting_marker():
    record = make_daily_bars(codes=("7203",), days=1)[0]
    record["AdjustmentFactor"] = 0.12345678901234568
    record["ExRT"] = "1"

    with pytest.raises(ValueError, match="finite positive decimal"):
        extract_adjustment_events([record])
    with pytest.raises(ValueError, match="finite positive decimal"):
        normalize_daily_bars([record])


def test_adjustment_factor_exact_accepts_only_builtin_unit_float_compatibility():
    record = make_daily_bars(codes=("7203",), days=1)[0]
    record["AdjustmentFactor"] = 1.0
    assert normalize_daily_bars([record])[0]["AdjustmentFactorExact"] == "1"

    class FloatSubclass(float):
        pass

    record["AdjustmentFactor"] = FloatSubclass(1.0)
    with pytest.raises(ValueError, match="finite positive decimal"):
        extract_adjustment_events([record])


@pytest.mark.parametrize(
    "factor, expected",
    [
        (2, "2"),
        ("0.125", "0.125"),
    ],
)
def test_adjustment_factor_exact_accepts_validated_integer_and_decimal_string(factor, expected):
    record = make_daily_bars(codes=("7203",), days=1)[0]
    record["AdjustmentFactor"] = factor
    record["ExRT"] = "1"

    event = extract_adjustment_events([record])[0]
    row = normalize_daily_bars([record])[0]

    assert event["AdjustmentFactorExact"] == expected
    assert row["AdjustmentFactorExact"] == expected


def test_canonical_exact_factor_rejects_float_underflow_to_zero():
    record = make_daily_bars(codes=("7203",), days=1)[0]
    record["AdjustmentFactor"] = 0.0
    record["AdjustmentFactorExact"] = "1e-10000"
    record["ExRT"] = "1"

    with pytest.raises(ValueError, match="conflicting AdjustmentFactor"):
        extract_adjustment_events([record])
    with pytest.raises(ValueError, match="conflicting AdjustmentFactor"):
        normalize_daily_bars([record])


@pytest.mark.parametrize(
    "factor",
    [Decimal("1e-10000"), "1e-10000"],
    ids=["decimal-underflow", "string-underflow"],
)
def test_adjustment_factor_rejects_positive_exact_values_not_representable_as_float(factor):
    record = make_daily_bars(codes=("7203",), days=1)[0]
    record["AdjustmentFactor"] = factor
    record["ExRT"] = "1"

    with pytest.raises(ValueError, match="cannot be represented as a positive float"):
        extract_adjustment_events([record])
    with pytest.raises(ValueError, match="cannot be represented as a positive float"):
        normalize_daily_bars([record])
