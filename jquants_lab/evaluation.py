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
                day > train_until + embargo
                and (label_end is None or label_end <= validation_until)
            ):
                validation.append(item)
        elif day > validation_until + embargo:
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


def classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    labels: Sequence[Any] = (-1, 0, 1),
) -> dict[str, Any]:
    """バランス精度とクラス別 precision/recall を計算する (sklearn 不要)。"""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    try:
        unique_labels = list(dict.fromkeys(labels))
    except TypeError as exc:
        raise ValueError("labels must be hashable") from exc
    labels = unique_labels
    per_label: dict[Any, dict[str, float]] = {}
    recalls: list[float] = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        per_label[label] = {"precision": precision, "recall": recall, "support": tp + fn}
        recalls.append(recall)
    balanced_accuracy = sum(recalls) / len(recalls) if recalls else 0.0
    accuracy = (
        sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)
        if y_true
        else 0.0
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


def compare_evaluations(
    baseline: EvaluationResult,
    candidate: EvaluationResult,
) -> dict[str, float]:
    """固定モデル (baseline) と候補モデルの共通指標の差分を返す。

    採用判断そのものは行わない。未使用期間での比較と別途承認が前提。
    """
    deltas: dict[str, float] = {}
    for name, base_value in baseline.metrics.items():
        if name in candidate.metrics:
            deltas[name] = candidate.metrics[name] - base_value
    return deltas
