"""risk_calculator.py の独立した合成データ単体テスト。"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from risk_calculator import calculate_position_size


def test_japan_uses_100_share_units_and_risk_limit():
    result = calculate_position_size("JP", 1_000_000, "amount", 20_000, 1_000, 900)
    assert result["unit_shares"] == 100
    assert result["shares"] == 200
    assert result["purchase_cost"] == 200_000
    assert result["expected_max_loss"] == 20_000


def test_us_uses_one_share_units():
    result = calculate_position_size("US", 10_000, "amount", 250, 100, 90)
    assert result["unit_shares"] == 1
    assert result["shares"] == 25
    assert result["currency"] == "USD"
    assert result["purchase_cost"] == 2_500
    assert result["expected_max_loss"] == 250


def test_capital_limits_shares_when_risk_budget_is_larger():
    result = calculate_position_size("US", 1_000, "amount", 500, 100, 90)
    assert result["risk_limited_shares"] == 50
    assert result["capital_limited_shares"] == 10
    assert result["shares"] == 10
    assert result["limiting_factor"] == "運用資金"


def test_percentage_mode_calculates_risk_budget():
    result = calculate_position_size("US", 10_000, "percent", 1.5, 100, 95)
    assert result["risk_budget"] == 150
    assert result["shares"] == 30
    assert result["expected_max_loss"] == 150


def test_risk_limit_binds_when_lower_than_capital_limit():
    result = calculate_position_size("US", 100_000, "amount", 100, 100, 90)
    assert result["shares"] == 10
    assert result["limiting_factor"] == "許容損失"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"market": "FX"},
        {"risk_mode": "leverage"},
        {"capital": 0},
        {"capital": -1},
        {"risk_value": 0},
        {"risk_value": -1},
        {"entry_price": 0},
        {"entry_price": -1},
        {"stop_price": 0},
        {"stop_price": -1},
        {"stop_price": 100},
        {"risk_value": 101, "risk_mode": "percent"},
        {"risk_value": 100_001, "risk_mode": "amount", "capital": 100_000},
        {"entry_price": float("nan")},
        {"stop_price": float("inf")},
    ],
)
def test_invalid_inputs_fail_closed(kwargs):
    values = {
        "market": "US",
        "capital": 10_000,
        "risk_mode": "amount",
        "risk_value": 100,
        "entry_price": 100,
        "stop_price": 90,
    }
    values.update(kwargs)
    with pytest.raises(ValueError):
        calculate_position_size(**values)


def test_zero_eligible_shares_fail_closed():
    with pytest.raises(ValueError, match="購入単位"):
        calculate_position_size("JP", 50_000, "amount", 500, 1_000, 900)


def test_japan_capital_limit_rounds_down_to_lot():
    result = calculate_position_size("JP", 199_999, "amount", 10_000, 1_000, 900)
    assert result["shares"] == 100
    assert result["purchase_cost"] == 100_000
    assert result["expected_max_loss"] == 10_000
