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


def test_percent_mode_allows_exactly_100_percent():
    result = calculate_position_size("US", 10_000, "percent", 100, 100, 90)
    assert result["risk_budget"] == 10_000
    assert result["shares"] == 100
    assert result["limiting_factor"] == "運用資金"


def test_both_limits_binding_is_reported():
    result = calculate_position_size("US", 1_000, "amount", 100, 100, 90)
    assert result["risk_limited_shares"] == 10
    assert result["capital_limited_shares"] == 10
    assert result["limiting_factor"] == "許容損失・運用資金"


def test_japan_fractional_prices_round_down_to_lot():
    # 1株あたりリスク32.5円、許容損失3,250円でちょうど100株。
    # 資金100,000円でも200株（142,500円）は買えないため両制約が一致する。
    result = calculate_position_size("JP", 100_000, "amount", 3_250, 712.5, 680)
    assert result["shares"] == 100
    assert result["purchase_cost"] == 71_250
    assert result["expected_max_loss"] == 3_250
    assert result["limiting_factor"] == "許容損失・運用資金"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"capital": True},
        {"capital": None},
        {"capital": "abc"},
        {"capital": ""},
        {"entry_price": None},
        {"stop_price": 110},  # 損切りがエントリーより高い（方向不整合）
    ],
)
def test_non_numeric_and_direction_inputs_fail_closed(kwargs):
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


def test_out_of_float_range_input_fails_closed_not_inf():
    # floatへ変換できない大きさの入力でinfを返さず中止する。
    with pytest.raises(ValueError, match="範囲"):
        calculate_position_size("US", "1e400", "percent", 100, 100, 90)


def test_underflowing_per_share_risk_fails_closed_not_zero():
    # 1株あたりリスクがfloatで0に潰れる入力は中止する。
    with pytest.raises(ValueError, match="範囲"):
        calculate_position_size("US", 1, "amount", 1, "1e-400", "5e-401")


@pytest.mark.parametrize("market", [[], {}, None, 123, b"JP", "jp", ""])
def test_non_string_or_unknown_market_fails_closed_with_value_error(market):
    # unhashableなmarketでTypeErrorではなくValueErrorになること。
    with pytest.raises(ValueError, match="市場"):
        calculate_position_size(market, 100_000, "amount", 2_000, 700, 680)


@pytest.mark.parametrize("risk_mode", [[], {}, None, 123, b"amount", "AMOUNT", ""])
def test_non_string_or_unknown_risk_mode_fails_closed_with_value_error(risk_mode):
    with pytest.raises(ValueError, match="指定方法"):
        calculate_position_size("JP", 100_000, risk_mode, 2_000, 700, 680)


@pytest.mark.parametrize("capital", ["1e999999", "1e1000000", "1e999999999"])
def test_decimal_overflow_input_fails_closed_with_value_error(capital):
    # Decimal演算のOverflowを漏らさずValueErrorで中止すること。
    with pytest.raises(ValueError, match="範囲"):
        calculate_position_size("JP", capital, "percent", 10, 100, 90)


def test_huge_share_quotient_fails_closed_before_int_conversion():
    # 株数商が上限を超える入力は巨大int生成前に中止すること。
    with pytest.raises(ValueError, match="範囲"):
        calculate_position_size("US", "1e18", "amount", "1e18", "1e-10", "5e-11")


@pytest.mark.parametrize(
    ("market", "capital", "risk_value", "entry_price", "stop_price", "expected_shares", "limiting"),
    [
        # 米国株：許容損失側だけが巨大。資金側の100株で安全に拘束される。
        ("US", 100, 100, 1, "0.99999999999999999999", 100, "運用資金"),
        # 米国株：運用資金側だけが巨大。許容損失側の20株で安全に拘束される。
        ("US", 1_000_000, "1e-12", "1e-13", "5e-14", 20, "許容損失"),
        # 米国株：非拘束側が非常に大きくても、購入資金側の上限は999株。
        ("US", 1_000, 10, "1.0000000000000000000000000001", 1, 999, "運用資金"),
        # 日本株：許容損失側だけが巨大でも100株単位の資金上限を適用。
        ("JP", 100_000, 100_000, 100, "99.99999999999999999999", 1_000, "運用資金"),
        # 日本株：資金側だけが巨大でも100株単位の許容損失上限を適用。
        ("JP", "1e21", 1_000, 100, 90, 100, "許容損失"),
    ],
)
def test_nonbinding_huge_share_quotient_does_not_block_safe_result(
    market, capital, risk_value, entry_price, stop_price, expected_shares, limiting
):
    result = calculate_position_size(
        market, capital, "amount", risk_value, entry_price, stop_price
    )
    assert result["shares"] == expected_shares
    assert result["limiting_factor"] == limiting
    if limiting == "運用資金":
        assert result["risk_limited_shares"] > result["capital_limited_shares"]
    else:
        assert result["capital_limited_shares"] > result["risk_limited_shares"]


def test_both_binding_quotients_above_safe_limit_still_fail_closed():
    with pytest.raises(ValueError, match="範囲"):
        calculate_position_size(
            "US", "1e18", "amount", "1e18", "1e-10", "5e-11"
        )


def test_reported_share_limits_are_always_int_and_json_serializable():
    import json

    # 通常範囲: 両側とも正確なintで、頭打ちなし。
    normal = calculate_position_size("JP", 1_000_000, "amount", 20_000, 1_000, 900)
    assert type(normal["risk_limited_shares"]) is int
    assert type(normal["capital_limited_shares"]) is int
    assert normal["risk_limited_shares_capped"] is False
    assert normal["capital_limited_shares_capped"] is False
    json.dumps(normal)

    # 許容損失側だけが巨大: int上限で頭打ちし、cappedで明示する。
    risk_huge = calculate_position_size(
        "US", 100, "amount", 100, 1, "0.99999999999999999999"
    )
    assert risk_huge["shares"] == 100
    assert type(risk_huge["risk_limited_shares"]) is int
    assert risk_huge["risk_limited_shares"] == 10**18
    assert risk_huge["risk_limited_shares_capped"] is True
    assert risk_huge["capital_limited_shares"] == 100
    assert risk_huge["capital_limited_shares_capped"] is False
    json.dumps(risk_huge)

    # 運用資金側だけが巨大（日本株100株単位）: 同様に頭打ちを明示する。
    capital_huge = calculate_position_size("JP", "1e21", "amount", 1_000, 100, 90)
    assert capital_huge["shares"] == 100
    assert type(capital_huge["capital_limited_shares"]) is int
    assert capital_huge["capital_limited_shares"] == 10**18
    assert capital_huge["capital_limited_shares_capped"] is True
    assert capital_huge["risk_limited_shares_capped"] is False
    json.dumps(capital_huge)
