"""時系列評価の準備モジュール（準備段階・評価の実行はしない）。

- 時系列順の学習/検証/最終テスト分割 (ランダム分割はしない)。
- point-in-time 検査: 予測日より後に利用可能になった情報を特徴量に
  含めていないことを assert する。
- 前方リターンの足場: エントリーは翌営業日の始値、出口は保有期間後の
  終値という前提を明記した純粋関数。
- 分類指標 (バランス精度・クラス別 precision/recall) と、
  固定モデル vs 候補モデルの比較インターフェース。

いずれも合成データで検証するための準備であり、実データでの学習・評価は
別工程 (データ取得と品質確認の後、別途承認) とする。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from numbers import Real
from typing import Any, Callable, Mapping, Optional, Sequence


def chronological_split(
    items: Sequence[Any],
    date_of: Callable[[Any], date],
    train_until: date,
    validation_until: date,
    embargo_days: int = 0,
    label_end_date_of: Optional[Callable[[Any], date]] = None,
) -> tuple[list[Any], list[Any], list[Any]]:
    """日付順に train / validation / test へ分割する。

    embargo_days は各境界直後の暦日バッファを除外する。
    予測ラベルが将来期間を使う場合は label_end_date_of を必ず渡す。
    その場合、train のラベル終了日は train_until 以前、validation の
    ラベル終了日は validation_until 以前でなければ採用しない（境界跨ぎをpurge）。
    label_end_date_of を省略した場合、これは暦日ギャップ付き分割であり、
    ラベル期間の重複をpurgeするものではない。
    元の並び順を保ち、入力日付が逆行する場合は停止する。
    """
    if type(train_until) is not date or type(validation_until) is not date:
        raise ValueError("train_until and validation_until must be dates")
    if validation_until <= train_until:
        raise ValueError("validation_until must be after train_until")
    if not isinstance(embargo_days, int) or isinstance(embargo_days, bool) or embargo_days < 0:
        raise ValueError("embargo_days must be a non-negative integer")
    try:
        embargo = timedelta(days=embargo_days)
    except OverflowError as exc:
        raise ValueError("embargo_days is too large") from exc
    # embargo 加算が date 範囲を超える場合、その境界より後の日付は
    # 存在しないため、該当分割には何も入らない (OverflowError にしない)。
    def _after_embargo(boundary: date) -> Optional[date]:
        try:
            return boundary + embargo
        except OverflowError:
            return None

    validation_after = _after_embargo(train_until)
    test_after = _after_embargo(validation_until)
    train: list[Any] = []
    validation: list[Any] = []
    test: list[Any] = []
    previous_day: Optional[date] = None
    for item in items:
        day = date_of(item)
        if type(day) is not date:
            raise ValueError("date_of must return a date for every item")
        if previous_day is not None and day < previous_day:
            raise ValueError("items must be ordered by nondecreasing date")
        previous_day = day
        label_end = label_end_date_of(item) if label_end_date_of is not None else None
        if label_end_date_of is not None and type(label_end) is not date:
            raise ValueError("label_end_date_of must return a date for every item")
        if label_end is not None and label_end < day:
            raise ValueError("label end date cannot precede prediction date")
        if day <= train_until:
            if label_end is None or label_end <= train_until:
                train.append(item)
        elif day <= validation_until:
            if (
                validation_after is not None
                and day > validation_after
                and (label_end is None or label_end <= validation_until)
            ):
                validation.append(item)
        elif test_after is not None and day > test_after:
            test.append(item)
    return train, validation, test


def assert_point_in_time(
    available_dates: Sequence[date],
    prediction_date: date,
) -> None:
    """特徴量の利用可能日がすべて予測日以前であることを assert する。

    財務データでは開示日 (DisclosedDate) を available date として渡すこと。
    後日修正された値を「当時知っていた」ことにしないための検査。
    """
    if type(prediction_date) is not date or any(
        type(d) is not date for d in available_dates
    ):
        raise ValueError("available_dates and prediction_date must be dates")
    future = [d for d in available_dates if d > prediction_date]
    if future:
        raise ValueError(
            f"point-in-time violation: {len(future)} feature(s) available after "
            f"prediction date {prediction_date.isoformat()} "
            f"(earliest: {min(future).isoformat()})"
        )


def forward_returns(
    bars: Sequence[Mapping[str, Any]],
    horizon: int,
) -> list[dict[str, Any]]:
    """単一銘柄の日足 (日付昇順) から前方リターンを計算する足場。

    前提:
    - エントリー: 予測日の翌営業日の始値 (Open)。Open欠損時は代替せず評価不能。
    - 出口: エントリー日を 1 日目として horizon 営業日目の終値。
    - 価格は呼び出し側が選んだ系列 (生 or 調整済み) をそのまま使う。
    日付は一意・昇順、価格は正の有限値でなければならない。
    期間不足や無効価格のサンプルは結果に含めない。
    """
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if isinstance(bars, (str, bytes)) or not isinstance(bars, Sequence):
        raise ValueError("bars must be a sequence of mappings")
    if any(not isinstance(bar, Mapping) for bar in bars):
        raise ValueError("bars must be a sequence of mappings")

    previous_day: Optional[date] = None
    for bar in bars:
        raw_day = bar.get("Date")
        try:
            day = date.fromisoformat(raw_day) if isinstance(raw_day, str) else raw_day
        except ValueError as exc:
            raise ValueError("bars must contain valid ISO dates in ascending order") from exc
        if type(day) is not date:
            raise ValueError("bars must contain valid ISO dates in ascending order")
        if previous_day is not None and day <= previous_day:
            raise ValueError("bars dates must be unique and strictly increasing")
        previous_day = day

    def positive_finite_price(value: Any) -> Optional[float]:
        if isinstance(value, bool):
            return None
        try:
            price = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return price if math.isfinite(price) and price > 0 else None

    results: list[dict[str, Any]] = []
    for index in range(len(bars)):
        entry_index = index + 1
        exit_index = entry_index + horizon - 1
        if exit_index >= len(bars):
            break
        entry_bar = bars[entry_index]
        entry_price = positive_finite_price(entry_bar.get("Open"))
        exit_price = positive_finite_price(bars[exit_index].get("Close"))
        if entry_price is None or exit_price is None:
            continue
        forward_return = exit_price / entry_price - 1.0
        if not math.isfinite(forward_return):
            continue
        results.append(
            {
                "date": bars[index].get("Date"),
                "entry_date": entry_bar.get("Date"),
                "exit_date": bars[exit_index].get("Date"),
                "entry_price": entry_price,
                "exit_price": exit_price,
                "forward_return": forward_return,
            }
        )
    return results


def _label_key(value: Any) -> tuple[type, Any]:
    """型まで含めたラベル同一性。True と 1、1 と 1.0 を同一視しない。"""
    return (type(value), value)


def _validate_label(value: Any, field: str) -> None:
    if isinstance(value, bool):
        raise ValueError(f"{field} must not contain bool labels")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"{field} must not contain non-finite labels")
    if isinstance(value, Real):
        try:
            finite = math.isfinite(value)
        except OverflowError:
            # int/Fraction等の有限な巨大値はfloat変換で溢れるだけであり、
            # 非有限ではないため受理する（PR #84の回帰修正）。
            finite = True
        if not finite:
            raise ValueError(f"{field} must not contain non-finite labels")
    try:
        hash(value)
    except TypeError as exc:
        raise ValueError(f"{field} labels must be hashable") from exc


def classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    labels: Sequence[Any] = (-1, 0, 1),
) -> dict[str, Any]:
    """バランス精度とクラス別 precision/recall を計算する (sklearn 不要)。

    入力境界は fail-closed: 空入力・未知ラベル・bool/非有限ラベル・
    文字列の y は、誤解を招く指標 (未知ラベルだけでも accuracy=1.0 等)
    を返さず ValueError で中止する。ラベルの同一性は型まで含める。
    """
    for field, values in (("y_true", y_true), ("y_pred", y_pred), ("labels", labels)):
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise ValueError(f"{field} must be a sequence")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if len(y_true) == 0:
        raise ValueError("y_true and y_pred must not be empty")
    unique_labels: list[Any] = []
    seen: set[tuple[type, Any]] = set()
    # per_label is a normal Python mapping: distinct typed labels such as
    # 1 and 1.0 cannot both be represented as separate keys because Python
    # considers them equal and gives them the same hash. Reject that schema
    # rather than silently overwriting one class's metrics.
    mapping_key_identity: dict[Any, tuple[type, Any]] = {}
    for label in labels:
        _validate_label(label, "labels")
        key = _label_key(label)
        if key not in seen:
            try:
                prior_key = mapping_key_identity.get(label)
            except Exception as exc:
                raise ValueError("labels must be usable as distinct mapping keys") from exc
            if prior_key is not None and prior_key != key:
                raise ValueError(
                    "labels that compare equal as mapping keys must not have different types"
                )
            mapping_key_identity[label] = key
            seen.add(key)
            unique_labels.append(label)
    if not unique_labels:
        raise ValueError("labels must not be empty")
    for field, values in (("y_true", y_true), ("y_pred", y_pred)):
        for value in values:
            _validate_label(value, field)
            if _label_key(value) not in seen:
                raise ValueError(f"{field} contains a value outside labels: {value!r}")
    per_label: dict[Any, dict[str, float]] = {}
    recalls: list[float] = []
    for label in unique_labels:
        key = _label_key(label)
        tp = sum(
            1
            for t, p in zip(y_true, y_pred)
            if _label_key(t) == key and _label_key(p) == key
        )
        fp = sum(
            1
            for t, p in zip(y_true, y_pred)
            if _label_key(t) != key and _label_key(p) == key
        )
        fn = sum(
            1
            for t, p in zip(y_true, y_pred)
            if _label_key(t) == key and _label_key(p) != key
        )
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        per_label[label] = {"precision": precision, "recall": recall, "support": tp + fn}
        recalls.append(recall)
    balanced_accuracy = sum(recalls) / len(recalls)
    accuracy = (
        sum(1 for t, p in zip(y_true, y_pred) if _label_key(t) == _label_key(p))
        / len(y_true)
    )
    return {
        "n": len(y_true),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "per_label": per_label,
    }


@dataclass
class EvaluationResult:
    """1モデルの評価結果を保持するインターフェース (準備段階)。"""

    model_name: str
    metrics: Mapping[str, float] = field(default_factory=dict)
    n_evaluated: int = 0
    note: str = ""


def _finite_metric(value: Any, field: str) -> float:
    if isinstance(value, bool) or isinstance(value, (str, bytes)):
        raise ValueError(f"{field} must be a finite number")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{field} must be a finite number")
    return numeric


def compare_evaluations(
    baseline: EvaluationResult,
    candidate: EvaluationResult,
) -> dict[str, float]:
    """固定モデル (baseline) と候補モデルの共通指標の差分を返す。

    採用判断そのものは行わない。未使用期間での比較と別途承認が前提。
    入力境界は fail-closed: 評価件数 (n_evaluated) が一致しない比較、
    共通指標のない比較、bool/文字列/非有限の指標値は、誤解を招く差分
    (NaN 差分や件数の違う同士の改善幅等) を返さず ValueError で中止する。
    """
    for field, result in (("baseline", baseline), ("candidate", candidate)):
        if not isinstance(result, EvaluationResult):
            raise ValueError(f"{field} must be an EvaluationResult")
        if not isinstance(result.model_name, str) or not result.model_name.strip():
            raise ValueError(f"{field}.model_name must be a non-empty string")
        if not isinstance(result.metrics, Mapping):
            raise ValueError(f"{field}.metrics must be a mapping")
        if (
            isinstance(result.n_evaluated, bool)
            or not isinstance(result.n_evaluated, int)
            or result.n_evaluated <= 0
        ):
            raise ValueError(f"{field}.n_evaluated must be a positive integer")
    if baseline.n_evaluated != candidate.n_evaluated:
        raise ValueError(
            "baseline and candidate must be evaluated on the same number "
            f"of samples ({baseline.n_evaluated} != {candidate.n_evaluated})"
        )
    shared = [name for name in baseline.metrics if name in candidate.metrics]
    if not shared:
        raise ValueError("baseline and candidate share no metrics to compare")
    deltas: dict[str, float] = {}
    for name in shared:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("metric names must be non-empty strings")
        base_value = _finite_metric(baseline.metrics[name], f"baseline metric {name!r}")
        candidate_value = _finite_metric(
            candidate.metrics[name], f"candidate metric {name!r}"
        )
        delta = candidate_value - base_value
        if not math.isfinite(delta):
            raise ValueError(f"metric {name!r} delta is not finite")
        deltas[name] = delta
    return deltas
