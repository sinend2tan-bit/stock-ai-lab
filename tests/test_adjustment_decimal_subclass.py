"""Regression tests for exact adjustment-factor input type boundaries."""
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jquants_lab.market_data import extract_adjustment_events, normalize_daily_bars
from jquants_lab.synthetic import make_daily_bars


def test_adjustment_factor_rejects_decimal_subclass_with_overridden_validators():
    class SpoofDecimal(Decimal):
        def is_finite(self):
            return True

        def __le__(self, other):
            return False

        def __float__(self):
            return 0.5

        def __str__(self):
            return "0.5"

    record = make_daily_bars(codes=("7203",), days=1)[0]
    record["AdjustmentFactor"] = SpoofDecimal("NaN")
    record["ExRT"] = "1"

    with pytest.raises(ValueError, match="finite positive decimal|invalid AdjustmentFactor"):
        extract_adjustment_events([record])
    with pytest.raises(ValueError, match="finite positive decimal|invalid AdjustmentFactor"):
        normalize_daily_bars([record])


def test_adjustment_factor_still_accepts_builtin_decimal():
    record = make_daily_bars(codes=("7203",), days=1)[0]
    record["AdjustmentFactor"] = Decimal("0.5")
    record["ExRT"] = "1"

    event = extract_adjustment_events([record])[0]
    row = normalize_daily_bars([record])[0]

    assert event["AdjustmentFactorExact"] == "0.5"
    assert row["AdjustmentFactorExact"] == "0.5"


def test_adjustment_factor_rejects_decimal_subclass_in_exact_companion():
    class SpoofDecimal(Decimal):
        def is_finite(self):
            return True

        def __le__(self, other):
            return False

        def __float__(self):
            return 0.5

        def __str__(self):
            return "0.5"

    record = make_daily_bars(codes=("7203",), days=1)[0]
    record["AdjustmentFactor"] = 0.5
    record["AdjustmentFactorExact"] = SpoofDecimal("NaN")
    record["ExRT"] = "1"

    with pytest.raises(ValueError, match="finite positive decimal|invalid AdjustmentFactor"):
        extract_adjustment_events([record])
    with pytest.raises(ValueError, match="finite positive decimal|invalid AdjustmentFactor"):
        normalize_daily_bars([record])


def test_adjustment_factor_rejects_decimal_subclass_with_exact_companion():
    class SpoofDecimal(Decimal):
        def is_finite(self):
            return True

        def __le__(self, other):
            return False

        def __float__(self):
            return 0.5

        def __str__(self):
            return "0.5"

    record = make_daily_bars(codes=("7203",), days=1)[0]
    record["AdjustmentFactor"] = SpoofDecimal("NaN")
    record["AdjustmentFactorExact"] = "0.5"
    record["ExRT"] = "1"

    with pytest.raises(ValueError, match="finite positive decimal|invalid AdjustmentFactor"):
        extract_adjustment_events([record])
    with pytest.raises(ValueError, match="finite positive decimal|invalid AdjustmentFactor"):
        normalize_daily_bars([record])
