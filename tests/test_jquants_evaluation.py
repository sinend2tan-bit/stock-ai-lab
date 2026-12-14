"""jquants_lab.evaluation の単体テスト。合成データのみ。評価の準備機能を検証する。"""

import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jquants_lab.evaluation import (
    EvaluationResult,
    assert_point_in_time,
    chronological_split,
    classification_metrics,
    compare_evaluations,
    forward_returns,
)
from jquants_lab.synthetic import business_days, make_daily_bars


def _dated_items():
    days = business_days(date(2024, 1, 9), 30)
    return [{"date": d, "value": i} for i, d in enumerate(days)]


def test_chronological_split_is_disjoint_and_ordered():
    items = _dated_items()
    train, validation, test = chronological_split(
        items,
        date_of=lambda item: item["date"],
        train_until=date(2024, 1, 19),
        validation_until=date(2024, 1, 29),
    )
    assert train and validation and test
    assert max(i["date"] for i in train) <= date(2024, 1, 19)
    assert all(date(2024, 1, 19) < i["date"] <= date(2024, 1, 29) for i in validation)
    assert min(i["date"] for i in test) > date(2024, 1, 29)
    total = [i["value"] for i in train + validation + test]
    assert sorted(total) == list(range(30))


def test_chronological_split_embargo_drops_boundary_items():
    items = _dated_items()
    train, validation, test = chronological_split(
        items,
        date_of=lambda item: item["date"],
        train_until=date(2024, 1, 19),
        validation_until=date(2024, 1, 29),
        embargo_days=3,
    )
    assert all(i["date"] > date(2024, 1, 22) for i in validation)
    assert all(i["date"] > date(2024, 2, 1) for i in test)
    assert train  # train 側は embargo の影響を受けない


def test_chronological_split_rejects_missing_label_end_date():
    items = [{"date": date(2024, 1, 17), "label_end": None}]
    with pytest.raises(ValueError, match="label_end_date_of must return a date"):
        chronological_split(
            items,
            date_of=lambda item: item["date"],
            label_end_date_of=lambda item: item["label_end"],
            train_until=date(2024, 1, 19),
            validation_until=date(2024, 1, 29),
        )


def test_chronological_split_rejects_reversed_bounds():
    with pytest.raises(ValueError):
        chronological_split(
            _dated_items(),
            date_of=lambda item: item["date"],
            train_until=date(2024, 1, 29),
            validation_until=date(2024, 1, 19),
        )


def test_chronological_split_purges_label_windows_crossing_boundaries():
    items = [
        {"date": date(2024, 1, 17), "label_end": date(2024, 1, 21), "name": "train_crosses"},
        {"date": date(2024, 1, 18), "label_end": date(2024, 1, 19), "name": "train_safe"},
        {"date": date(2024, 1, 22), "label_end": date(2024, 1, 28), "name": "validation_safe"},
        {"date": date(2024, 1, 25), "label_end": date(2024, 2, 1), "name": "validation_crosses"},
        {"date": date(2024, 1, 30), "label_end": date(2024, 2, 5), "name": "test"},
    ]
    train, validation, test = chronological_split(
        items,
        date_of=lambda item: item["date"],
        label_end_date_of=lambda item: item["label_end"],
        train_until=date(2024, 1, 19),
        validation_until=date(2024, 1, 29),
    )
    assert [item["name"] for item in train] == ["train_safe"]
    assert [item["name"] for item in validation] == ["validation_safe"]
    assert [item["name"] for item in test] == ["test"]


def test_point_in_time_assertion():
    assert_point_in_time([date(2024, 2, 9)], date(2024, 2, 13))  # 開示後はOK
    with pytest.raises(ValueError):
        # 開示日より前の予測日に財務を使うのはリーク
        assert_point_in_time([date(2024, 2, 9)], date(2024, 2, 8))


def test_forward_returns_next_open_entry():
    bars = [
        {"Date": "2024-01-09", "Open": 100.0, "Close": 100.0},
        {"Date": "2024-01-10", "Open": 110.0, "Close": 120.0},
        {"Date": "2024-01-11", "Open": 120.0, "Close": 132.0},
    ]
    results = forward_returns(bars, horizon=1)
    assert len(results) == 2
    first = results[0]
    assert first["entry_date"] == "2024-01-10"
    assert first["entry_price"] == 110.0
    assert first["exit_price"] == 120.0
    assert first["forward_return"] == pytest.approx(120.0 / 110.0 - 1.0)


def test_forward_returns_on_synthetic_bars():
    bars = [
        record
        for record in make_daily_bars(codes=("7203",), days=10)
    ]
    results = forward_returns(bars, horizon=5)
    assert len(results) == 10 - 5
    assert all("forward_return" in row for row in results)


def test_forward_returns_does_not_substitute_close_when_open_missing():
    bars = [
        {"Date": "2024-01-09", "Open": 100.0, "Close": 100.0},
        {"Date": "2024-01-10", "Open": None, "Close": 120.0},
        {"Date": "2024-01-11", "Open": 130.0, "Close": 132.0},
    ]
    results = forward_returns(bars, horizon=1)
    assert len(results) == 1
    assert results[0]["date"] == "2024-01-10"
    assert results[0]["entry_price"] == 130.0


def test_forward_returns_rejects_unsorted_or_duplicate_dates():
    bars = [
        {"Date": "2024-01-10", "Open": 100.0, "Close": 100.0},
        {"Date": "2024-01-09", "Open": 110.0, "Close": 120.0},
    ]
    with pytest.raises(ValueError, match="strictly increasing"):
        forward_returns(bars, horizon=1)


def test_classification_metrics_known_values():
    y_true = [1, 1, 0, -1, -1, 0]
    y_pred = [1, 0, 0, -1, 1, 0]
    metrics = classification_metrics(y_true, y_pred)
    assert metrics["n"] == 6
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    # recalls: label 1 -> 1/2, label 0 -> 2/2, label -1 -> 1/2
    assert metrics["balanced_accuracy"] == pytest.approx((0.5 + 1.0 + 0.5) / 3)


def test_compare_evaluations_returns_deltas_only_for_shared_metrics():
    baseline = EvaluationResult("fixed", {"balanced_accuracy": 0.40, "n": 100.0}, n_evaluated=100)
    candidate = EvaluationResult("candidate", {"balanced_accuracy": 0.45}, n_evaluated=100)
    deltas = compare_evaluations(baseline, candidate)
    assert deltas == {"balanced_accuracy": pytest.approx(0.05)}


def test_forward_returns_rejects_bad_horizon_bool_price_and_overflow():
    bars = [
        {"Date": "2024-01-09", "Open": 100.0, "Close": 100.0},
        {"Date": "2024-01-10", "Open": True, "Close": 2.0},
    ]
    assert forward_returns(bars, horizon=1) == []
    bars[1] = {"Date": "2024-01-10", "Open": 5e-324, "Close": 1e308}
    assert forward_returns(bars, horizon=1) == []
    for bad in (True, 1.5, "1", 0):
        with pytest.raises(ValueError):
            forward_returns(bars, horizon=bad)


def test_split_and_point_in_time_reject_datetime_and_huge_embargo():
    from datetime import datetime

    with pytest.raises(ValueError):
        chronological_split(
            [],
            date_of=lambda item: item,
            train_until=datetime(2024, 1, 19),
            validation_until=date(2024, 1, 29),
        )
    with pytest.raises(ValueError):
        chronological_split(
            [],
            date_of=lambda item: item,
            train_until=date(2024, 1, 19),
            validation_until=date(2024, 1, 29),
            embargo_days=10**12,
        )
    with pytest.raises(ValueError):
        assert_point_in_time(["2024-02-09"], date(2024, 2, 13))


def test_classification_metrics_dedupes_labels_and_rejects_unhashable():
    metrics = classification_metrics([1], [1], labels=(1, 1))
    assert metrics["balanced_accuracy"] == 1.0
    assert list(metrics["per_label"]) == [1]
    with pytest.raises(ValueError):
        classification_metrics([1], [1], labels=([1],))


def test_classification_metrics_rejects_misleading_inputs():
    # 未知ラベルだけでも accuracy=1.0 になる旧挙動を防ぐ。
    for y_true, y_pred, labels in (
        ([2, 2], [2, 2], (-1, 0, 1)),
        ([], [], (-1, 0, 1)),
        ([1], [1], ()),
        ([True], [1], (1,)),
        ([1.0], [1], (1,)),
        ("11", "11", ("1",)),
        ([float("nan")], [float("nan")], (float("nan"),)),
    ):
        with pytest.raises(ValueError):
            classification_metrics(y_true, y_pred, labels=labels)


def test_compare_evaluations_rejects_misleading_comparisons():
    good = EvaluationResult("fixed", {"balanced_accuracy": 0.40}, n_evaluated=100)
    for candidate in (
        EvaluationResult("cand", {"balanced_accuracy": 0.90}, n_evaluated=3),
        EvaluationResult("cand", {"other": 0.90}, n_evaluated=100),
        EvaluationResult("cand", {"balanced_accuracy": float("nan")}, n_evaluated=100),
        EvaluationResult("cand", {"balanced_accuracy": float("inf")}, n_evaluated=100),
        EvaluationResult("cand", {"balanced_accuracy": True}, n_evaluated=100),
        EvaluationResult("cand", {"balanced_accuracy": "0.90"}, n_evaluated=100),
        EvaluationResult("cand", {"balanced_accuracy": 0.90}, n_evaluated=0),
    ):
        with pytest.raises(ValueError):
            compare_evaluations(good, candidate)


def test_chronological_split_embargo_overflow_at_date_max():
    train, validation, test = chronological_split(
        [date(9999, 12, 31)],
        date_of=lambda item: item,
        train_until=date(9999, 12, 30),
        validation_until=date(9999, 12, 31),
        embargo_days=10,
    )
    assert train == [] and validation == [] and test == []


def test_classification_metrics_rejects_distinct_typed_labels_that_collide_as_dict_keys():
    # The metric logic distinguishes int 1 from float 1.0, but a plain dict
    # cannot represent both as separate per_label keys (1 == 1.0).
    with pytest.raises(ValueError, match="compare equal as mapping keys"):
        classification_metrics([1, 1.0], [1, 1.0], labels=(1, 1.0))


def test_classification_metrics_preserves_single_float_label_mapping_key():
    metrics = classification_metrics([1.0, 1.0], [1.0, 1.0], labels=(1.0,))
    assert list(metrics["per_label"]) == [1.0]
    assert metrics["per_label"][1.0]["support"] == 2


def test_classification_metrics_rejects_non_finite_decimal_labels():
    from decimal import Decimal

    for bad in (
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ):
        with pytest.raises(ValueError, match="non-finite"):
            classification_metrics([bad], [bad], labels=(bad,))
        with pytest.raises(ValueError, match="non-finite"):
            classification_metrics([bad], [0], labels=(bad,))
        with pytest.raises(ValueError, match="non-finite"):
            classification_metrics([0], [bad], labels=(bad,))


def test_classification_metrics_accepts_finite_decimal_label():
    from decimal import Decimal

    label = Decimal("1.25")
    metrics = classification_metrics([label, label], [label, label], labels=(label,))
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["per_label"][label]["support"] == 2


def test_classification_metrics_accepts_huge_finite_real_labels():
    from fractions import Fraction

    for label in (10**400, Fraction(10**400, 1)):
        metrics = classification_metrics([label, label], [label, label], labels=(label,))
        assert metrics["balanced_accuracy"] == 1.0
        assert metrics["per_label"][label]["support"] == 2
