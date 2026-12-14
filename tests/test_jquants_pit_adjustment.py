"""Synthetic-only tests for point-in-time J-Quants adjustment reconstruction."""
import sys
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jquants_lab.pit_adjustment import reconstruct_point_in_time_ohlcv


def bar(day, *, close="100", volume="1000", factor="1", event=None):
    row = {
        "Date": day, "Code": "7203",
        "Open": close, "High": close, "Low": close, "Close": close,
        "Volume": volume, "AdjFactor": Decimal(factor),
    }
    if event is not None:
        row["ExRT"] = event
    return row


def test_split_factor_applies_only_to_older_rows_and_volume_inversely():
    records = [
        bar("2024-01-10", close="980", volume="1100"),
        bar("2024-01-11", close="480", volume="2400", factor="0.5", event="1"),
        bar("2024-01-12", close="500", volume="1200"),
    ]
    rows = reconstruct_point_in_time_ohlcv(records, as_of_date="2024-01-12")
    oldest, event_day, newest = rows
    assert oldest["PITClose"] == 490.0
    assert oldest["PITVolume"] == 2200.0
    assert oldest["PITPriceCumFactor"] == "1/2"
    assert oldest["PITVolumeCumFactor"] == "1/2"
    assert event_day["PITClose"] == 480.0
    assert newest["PITClose"] == 500.0


def test_rights_issue_factor_adjusts_price_but_not_volume():
    records = [
        bar("2024-01-10", close="100", volume="1000"),
        bar("2024-01-11", close="80", volume="2000", factor="0.8", event="3"),
    ]
    rows = reconstruct_point_in_time_ohlcv(records, as_of_date="2024-01-11")
    assert rows[0]["PITClose"] == 80.0
    assert rows[0]["PITVolume"] == 1000.0
    assert rows[0]["PITPriceCumFactor"] == "4/5"
    assert rows[0]["PITVolumeCumFactor"] == "1/1"


def test_as_of_date_uses_only_the_available_snapshot():
    records = [bar("2024-01-10", close="100", volume="1000")]
    rows = reconstruct_point_in_time_ohlcv(records, as_of_date="2024-01-10")
    assert len(rows) == 1
    assert rows[0]["PITClose"] == 100.0
    assert rows[0]["PITVolume"] == 1000.0

    future_event = bar("2024-01-11", close="50", volume="2000", factor="0.5", event="1")
    with pytest.raises(ValueError, match="later than as_of_date"):
        reconstruct_point_in_time_ohlcv(
            records + [future_event], as_of_date="2024-01-10"
        )


def test_multiple_events_accumulate_independently_for_price_and_volume():
    records = [
        bar("2024-01-10", close="100", volume="1000"),
        bar("2024-01-11", close="50", volume="2000", factor="0.5", event="1"),
        bar("2024-01-12", close="40", volume="2500", factor="0.8", event="2"),
    ]
    rows = reconstruct_point_in_time_ohlcv(records, as_of_date="2024-01-12")
    assert rows[0]["PITClose"] == 40.0
    assert rows[0]["PITVolume"] == 2500.0
    assert rows[0]["PITPriceCumFactor"] == "2/5"
    assert rows[0]["PITVolumeCumFactor"] == "2/5"
    assert rows[1]["PITClose"] == 40.0
    assert rows[1]["PITVolume"] == 2500.0


def test_no_trade_event_row_still_adjusts_older_bars():
    event = {
        "Date": "2024-01-11", "Code": "7203",
        "Open": None, "High": None, "Low": None, "Close": None,
        "Volume": None, "AdjFactor": Decimal("0.5"), "ExRT": "1",
    }
    rows = reconstruct_point_in_time_ohlcv(
        [bar("2024-01-10"), event], as_of_date="2024-01-11"
    )
    assert len(rows) == 1
    assert rows[0]["PITClose"] == 50.0


def test_rounding_is_half_up_only_at_the_final_result():
    records = [bar("2024-01-10", close="1.05", volume="1.05")]
    rows = reconstruct_point_in_time_ohlcv(records, as_of_date="2024-01-10")
    assert rows[0]["PITClose"] == 1.1
    assert rows[0]["PITVolume"] == 1.1


def test_exact_decimal_factor_is_used_not_float_compatibility_value():
    from fractions import Fraction

    old = bar("2024-01-10", close="10")
    event = bar("2024-01-11", close="8", factor="0.12345678901234567890123456789", event="1")
    event["AdjustmentFactor"] = 0.12345678901234568
    event["AdjustmentFactorExact"] = "0.12345678901234567890123456789"
    rows = reconstruct_point_in_time_ohlcv([old, event], as_of_date="2024-01-11")
    expected = Fraction(Decimal("0.12345678901234567890123456789"))
    assert rows[0]["PITPriceCumFactor"] == f"{expected.numerator}/{expected.denominator}"
    assert rows[1]["PITPriceCumFactor"] == "1/1"


def test_exact_decimal_must_agree_with_any_decimal_source_alias():
    event = bar("2024-01-11", close="8", factor="0.5", event="1")
    event["AdjustmentFactorExact"] = "0.5000000000000000001"
    with pytest.raises(ValueError, match="conflicting exact and AdjFactor"):
        reconstruct_point_in_time_ohlcv([event], as_of_date="2024-01-11")

    event["AdjFactor"] = 0.5
    assert reconstruct_point_in_time_ohlcv(
        [event], as_of_date="2024-01-11"
    )[0]["PITClose"] == 8.0


def test_exact_factor_wins_over_lossy_float_alias_when_decimal_source_agrees():
    event = bar("2024-01-11", close="8", factor="0.12345678901234567890123456789", event="1")
    event["AdjustmentFactor"] = 0.12345678901234568
    event["AdjustmentFactorExact"] = "0.12345678901234567890123456789"
    rows = reconstruct_point_in_time_ohlcv(
        [event], as_of_date="2024-01-11"
    )
    assert rows[0]["PITPriceCumFactor"] == "1/1"


@pytest.mark.parametrize("bad", [
    None, Decimal("NaN"), Decimal("Infinity"), Decimal("0"), Decimal("-0.1"),
    Decimal("1e1000000"), Decimal("1e-1000000"),
    Decimal("12345678901234567890123456789012345678901234567890123456789012345"),
])
def test_invalid_adjustment_factors_fail_closed(bad):
    record = bar("2024-01-10")
    record["AdjFactor"] = bad
    with pytest.raises(ValueError, match="AdjustmentFactor"):
        reconstruct_point_in_time_ohlcv([record], as_of_date="2024-01-10")


def test_cumulative_factor_size_is_bounded():
    start = date(2024, 1, 1)
    records = [
        bar((start + timedelta(days=offset)).isoformat(), factor="1e60", event="1")
        for offset in range(100)
    ]
    with pytest.raises(ValueError, match="cumulative factor exceeds"):
        reconstruct_point_in_time_ohlcv(
            records, as_of_date=(start + timedelta(days=99)).isoformat()
        )


def test_non_unit_factor_requires_valid_event_type():
    record = bar("2024-01-10", factor="0.5")
    with pytest.raises(ValueError, match="without ExRightsType"):
        reconstruct_point_in_time_ohlcv([record], as_of_date="2024-01-10")


def test_duplicate_code_date_and_rows_after_as_of_are_rejected():
    record = bar("2024-01-10")
    with pytest.raises(ValueError, match="duplicate"):
        reconstruct_point_in_time_ohlcv([record, dict(record)], as_of_date="2024-01-10")
    with pytest.raises(ValueError, match="later than as_of_date"):
        reconstruct_point_in_time_ohlcv([bar("2024-01-11")], as_of_date="2024-01-10")


def test_event_factors_are_isolated_by_security_code():
    first = bar("2024-01-10", close="100", volume="1000")
    second = dict(first, Code="6758")
    event = bar("2024-01-11", close="50", volume="2000", factor="0.5", event="1")
    rows = reconstruct_point_in_time_ohlcv(
        [first, second, event], as_of_date="2024-01-11"
    )
    by_code = {(row["Code"], row["Date"]): row for row in rows}
    assert by_code[("7203", "2024-01-10")]["PITClose"] == 50.0
    assert by_code[("6758", "2024-01-10")]["PITClose"] == 100.0


def test_unsorted_multi_security_history_matches_expected_suffix_products():
    first = bar("2024-01-10", close="100", volume="1000")
    split = bar("2024-01-12", close="50", volume="2000", factor="0.5", event="1")
    middle = bar("2024-01-11", close="90", volume="1100")
    other = dict(first, Code="6758")
    rows = reconstruct_point_in_time_ohlcv(
        [split, other, middle, first], as_of_date="2024-01-12"
    )
    by_key = {(row["Code"], row["Date"]): row for row in rows}
    assert by_key[("7203", "2024-01-10")]["PITClose"] == 50.0
    assert by_key[("7203", "2024-01-11")]["PITClose"] == 45.0
    assert by_key[("6758", "2024-01-10")]["PITClose"] == 100.0


def test_invalid_event_alias_and_non_exact_float_factor_fail_closed():
    record = bar("2024-01-11", factor="0.5", event="1")
    record["ExRightsType"] = "2"
    with pytest.raises(ValueError, match="conflicting ExRightsType/ExRT"):
        reconstruct_point_in_time_ohlcv([record], as_of_date="2024-01-11")

    record = bar("2024-01-11", factor="0.5", event="1")
    record["AdjFactor"] = 0.5
    with pytest.raises(ValueError, match="exact Decimal/string"):
        reconstruct_point_in_time_ohlcv([record], as_of_date="2024-01-11")


def test_invalid_ohlc_and_negative_volume_fail_closed():
    bad_ohlc = bar("2024-01-10", close="100")
    bad_ohlc["High"] = "90"
    with pytest.raises(ValueError, match="inconsistent OHLC"):
        reconstruct_point_in_time_ohlcv([bad_ohlc], as_of_date="2024-01-10")

    bad_volume = bar("2024-01-10", close="100", volume="-1")
    with pytest.raises(ValueError, match="negative Volume"):
        reconstruct_point_in_time_ohlcv([bad_volume], as_of_date="2024-01-10")


def test_rounded_output_outside_finite_float_range_fails_closed():
    start = date(2024, 1, 1)
    records = [bar(start.isoformat(), close="1e64", volume="1")]
    for offset in range(1, 7):
        day = (start + timedelta(days=offset)).isoformat()
        records.append(bar(day, factor="1e64", event="1"))
    with pytest.raises(ValueError, match="exceeds finite float range"):
        reconstruct_point_in_time_ohlcv(
            records, as_of_date=(start + timedelta(days=6)).isoformat()
        )


def test_linear_suffix_precomputation_handles_long_single_security_history():
    start = date(2020, 1, 1)
    records = []
    for offset in range(900):
        day = (start + timedelta(days=offset)).isoformat()
        records.append(bar(day, factor="0.999", event="1"))
    rows = reconstruct_point_in_time_ohlcv(
        records, as_of_date=(start + timedelta(days=899)).isoformat()
    )
    assert len(rows) == 900
    assert rows[0]["PITPriceCumFactor"] != "1/1"
    assert rows[-1]["PITPriceCumFactor"] == "1/1"


def test_float_exact_factor_is_rejected():
    record = bar("2024-01-11", factor="0.5", event="1")
    record["AdjustmentFactorExact"] = 0.5
    with pytest.raises(ValueError, match="AdjustmentFactorExact.*not float"):
        reconstruct_point_in_time_ohlcv([record], as_of_date="2024-01-11")


@pytest.mark.parametrize("alias", [999.0, float("nan"), float("inf"), -0.5, 0.0])
def test_float_alias_contradicting_exact_factor_fails_closed(alias):
    record = bar("2024-01-11", factor="0.5", event="1")
    record["AdjustmentFactorExact"] = "0.5"
    record["AdjustmentFactor"] = alias
    with pytest.raises(ValueError, match="conflicting exact and AdjustmentFactor"):
        reconstruct_point_in_time_ohlcv([record], as_of_date="2024-01-11")


def test_float_and_decimal_alias_order_does_not_change_result():
    float_first = bar("2024-01-11", factor="0.5", event="1")
    float_first["AdjustmentFactor"] = 0.5
    decimal_first = bar("2024-01-11", factor="0.5", event="1")
    decimal_first["AdjustmentFactor"] = Decimal("0.5")
    decimal_first["AdjFactor"] = 0.5
    for record in (float_first, decimal_first):
        rows = reconstruct_point_in_time_ohlcv([record], as_of_date="2024-01-11")
        assert rows[0]["PITClose"] == 100.0


def test_float_alias_contradicting_decimal_alias_fails_closed():
    record = bar("2024-01-11", factor="0.5", event="1")
    record["AdjustmentFactor"] = 999.0
    with pytest.raises(ValueError, match="conflicting AdjFactor|conflicting AdjustmentFactor"):
        reconstruct_point_in_time_ohlcv([record], as_of_date="2024-01-11")
