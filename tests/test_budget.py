"""budget.py（表示専用の予算計算）の単体テスト。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import budget


def test_unit_cost_jp_is_close_times_100():
    assert budget.unit_cost_jp(110.0) == 11_000.0
    assert budget.unit_cost_jp(697.6) == 69_760.0
    assert budget.unit_cost_jp("250") == 25_000.0


def test_unit_cost_jp_rejects_invalid_close():
    assert budget.unit_cost_jp(None) is None
    assert budget.unit_cost_jp(0) is None
    assert budget.unit_cost_jp(-5) is None
    assert budget.unit_cost_jp(float("nan")) is None
    assert budget.unit_cost_jp(float("inf")) is None
    assert budget.unit_cost_jp("abc") is None


def test_affordable_units_floors():
    assert budget.affordable_units(100_000, 110.0) == 9
    assert budget.affordable_units(11_000, 110.0) == 1
    assert budget.affordable_units(10_999, 110.0) == 0
    assert budget.affordable_units(0, 110.0) == 0


def test_affordable_units_rejects_invalid_inputs():
    assert budget.affordable_units(100_000, None) is None
    assert budget.affordable_units(None, 110.0) is None
    assert budget.affordable_units(-1, 110.0) is None
    assert budget.affordable_units(100_000, 0) is None


def test_within_budget():
    assert budget.within_budget(100_000, 110.0) is True
    assert budget.within_budget(100_000, 2_500.0) is False
    assert budget.within_budget(100_000, None) is None


def test_with_budget_columns_adds_columns_without_mutating_rows():
    rows = [
        {"コード": "1000.T", "終値": 110.0},
        {"コード": "2000.T", "終値": 2_500.0},
        {"コード": "3000.T", "終値": None},
    ]
    enriched = budget.with_budget_columns(rows, 100_000)
    assert enriched[0][budget.COLUMN_UNIT_COST] == 11_000.0
    assert enriched[0][budget.COLUMN_WITHIN] == "○"
    assert enriched[0][budget.COLUMN_UNITS] == 9
    assert enriched[1][budget.COLUMN_UNIT_COST] == 250_000.0
    assert enriched[1][budget.COLUMN_WITHIN] == "―"
    assert enriched[1][budget.COLUMN_UNITS] == 0
    assert enriched[2][budget.COLUMN_UNIT_COST] is None
    assert enriched[2][budget.COLUMN_WITHIN] is None
    assert enriched[2][budget.COLUMN_UNITS] is None
    # 元の行は変更しない
    assert budget.COLUMN_UNIT_COST not in rows[0]


def test_count_within_budget():
    rows = [
        {"終値": 110.0},
        {"終値": 2_500.0},
        {"終値": None},
        {"終値": 900.0},
    ]
    assert budget.count_within_budget(rows, 100_000) == 2
    assert budget.count_within_budget([], 100_000) == 0


def test_top_affordable_keeps_rank_order_and_limit():
    rows = [
        {"順位": 1, "コード": "1000.T", "終値": 110.0},
        {"順位": 2, "コード": "2000.T", "終値": 2_500.0},
        {"順位": 3, "コード": "3000.T", "終値": 900.0},
        {"順位": 4, "コード": "4000.T", "終値": None},
        {"順位": 5, "コード": "5000.T", "終値": 500.0},
        {"順位": 6, "コード": "6000.T", "終値": 100.0},
        {"順位": 7, "コード": "7000.T", "終値": 200.0},
    ]
    top = budget.top_affordable(rows, 100_000, limit=5)
    # 予算外（2000.T）と終値なし（4000.T）を除き、順位順のまま最大5件
    assert [r["コード"] for r in top] == [
        "1000.T", "3000.T", "5000.T", "6000.T", "7000.T",
    ]
    assert top[0][budget.COLUMN_UNIT_COST] == 11_000.0
    assert top[0][budget.COLUMN_WITHIN] == "○"
    # 元の行は変更しない
    assert budget.COLUMN_UNIT_COST not in rows[0]


def test_top_affordable_empty_when_none_affordable():
    rows = [
        {"順位": 1, "コード": "2000.T", "終値": 2_500.0},
        {"順位": 2, "コード": "4000.T", "終値": None},
    ]
    assert budget.top_affordable(rows, 100_000) == []
    assert budget.top_affordable([], 100_000) == []


def test_budget_rejects_bool_and_huge_int_without_raising():
    # boolは数値として扱わない（risk_calculatorと同じ型契約）
    assert budget.unit_cost_jp(True) is None
    assert budget.affordable_units(True, 110.0) is None
    assert budget.affordable_units(100_000, True) is None
    # floatへ変換できない巨大intは例外でなくNone
    assert budget.unit_cost_jp(10**10000) is None
    assert budget.affordable_units(10**10000, 110.0) is None


def test_unit_cost_jp_never_returns_inf():
    # 有限な終値でも100倍でinfになる場合はNone
    assert budget.unit_cost_jp(1e308) is None
    assert budget.within_budget(100_000, 1e308) is None
    rows = budget.with_budget_columns([{"終値": 1e308}], 100_000)
    assert rows[0][budget.COLUMN_UNIT_COST] is None
    assert rows[0][budget.COLUMN_UNITS] is None
    assert rows[0][budget.COLUMN_WITHIN] is None


def test_affordable_units_huge_quotient_is_none_not_exception():
    # 商がinfになる組み合わせでもOverflowErrorにしない
    assert budget.affordable_units(1e308, 1e-300) is None
    # 上限（1e18単元）を超える商は巨大intでなくNone、境界内は通常どおり
    assert budget.affordable_units(1e308, 100.0) is None
    assert budget.affordable_units(10**20, 100.0) == 10**16


def test_top_affordable_rejects_invalid_limit():
    rows = [{"終値": 100.0}] * 5
    assert budget.top_affordable(rows, 100_000, limit=-1) == []
    assert budget.top_affordable(rows, 100_000, limit=2.5) == []
    assert budget.top_affordable(rows, 100_000, limit=True) == []
    assert budget.top_affordable(rows, 100_000, limit=None) == []
    assert budget.top_affordable(rows, 100_000, limit=0) == []
    assert len(budget.top_affordable(rows, 100_000, limit=2)) == 2


def test_within_budget_is_independent_of_unit_count_display_cap():
    # 買える単元数の商はinfで表示できないが、1単元の金額自体は有限で
    # 予算内なので、予算内判定はTrueのまま維持する。
    amount = 1e308
    close = 1e-300
    assert budget.unit_cost_jp(close) is not None
    assert budget.affordable_units(amount, close) is None
    assert budget.within_budget(amount, close) is True

    rows = [{"コード": "SYNTH", "終値": close}]
    enriched = budget.with_budget_columns(rows, amount)
    assert enriched[0][budget.COLUMN_UNITS] is None
    assert enriched[0][budget.COLUMN_WITHIN] == "○"
    assert budget.count_within_budget(rows, amount) == 1
    top = budget.top_affordable(rows, amount)
    assert [row["コード"] for row in top] == ["SYNTH"]


def test_decimal_price_boundaries_do_not_understate_affordability():
    # 二進floatでは1.1 * 100が110.00000000000001となり、
    # 予算110円でも1単元不可と誤判定されることがある。
    for close, unit_cost in [(1.1, 110), (0.07, 7), (1.09, 109), (2.18, 218)]:
        assert budget.unit_cost_jp(close) == float(unit_cost)
        assert budget.affordable_units(unit_cost, close) == 1
        assert budget.within_budget(unit_cost, close) is True
        assert budget.within_budget(unit_cost - 1, close) is False

    rows = [{"コード": "SYNTH", "終値": 1.1}]
    enriched = budget.with_budget_columns(rows, 110)
    assert enriched[0][budget.COLUMN_UNITS] == 1
    assert enriched[0][budget.COLUMN_WITHIN] == "○"
    assert [row["コード"] for row in budget.top_affordable(rows, 110)] == ["SYNTH"]

def test_decimal_and_integer_inputs_keep_their_original_precision():
    from decimal import Decimal

    close = Decimal("1.234567890123456789")
    unit_cost = close * 100
    just_below = unit_cost - Decimal("0.000000000000000001")

    assert budget.affordable_units(unit_cost, close) == 1
    assert budget.within_budget(unit_cost, close) is True
    assert budget.affordable_units(just_below, close) == 0
    assert budget.within_budget(just_below, close) is False

    # A binary float conversion rounds this integer down by one.
    exact_budget = 10**16 + 1
    assert budget.affordable_units(exact_budget, 0.01) == exact_budget
    assert budget.within_budget(exact_budget, 0.01) is True

def test_long_decimal_prices_are_not_rounded_by_decimal_context():
    from decimal import Decimal, localcontext

    close = Decimal("1.1234567890123456789012345678901234567890")
    exact_cost = Decimal("112.34567890123456789012345678901234567890")
    # Keep the fixture itself exact; the default Decimal precision is 28.
    with localcontext() as context:
        context.prec = 60
        just_below = exact_cost - Decimal(
            "0.00000000000000000000000000000000000001"
        )

    assert budget.affordable_units(exact_cost, close) == 1
    assert budget.within_budget(exact_cost, close) is True
    assert budget.affordable_units(just_below, close) == 0
    assert budget.within_budget(just_below, close) is False

def test_positive_decimal_price_that_underflows_to_zero_is_unrepresentable():
    from decimal import Decimal

    tiny_close = Decimal("1e-400")
    assert budget.unit_cost_jp(tiny_close) is None
    assert budget.affordable_units(100, tiny_close) is None
    assert budget.within_budget(100, tiny_close) is None
