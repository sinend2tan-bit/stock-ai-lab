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
