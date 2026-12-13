"""J-Quants 形式レコードのデータ品質検証ヘルパー（準備段階）。

合成データに対しても実データに対しても使える純粋関数群。
ネットワークアクセスはしない。価格の生系列 (Open/High/Low/Close) と
調整済み系列 (AdjustmentOpen/...) は区別して報告する。
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Mapping, Sequence


def _require_records(records: Any) -> list[Mapping[str, Any]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise ValueError("records must be a sequence of mappings")
    checked = list(records)
    if any(not isinstance(record, Mapping) for record in checked):
        raise ValueError("records must be a sequence of mappings")
    return checked


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return numeric if math.isfinite(numeric) else None

RAW_PRICE_FIELDS = ("Open", "High", "Low", "Close")
ADJUSTED_PRICE_FIELDS = (
    "AdjustmentOpen",
    "AdjustmentHigh",
    "AdjustmentLow",
    "AdjustmentClose",
)
BAR_REQUIRED_FIELDS = ("Date", "Code")


@dataclass
class BarsQualityReport:
    total_records: int = 0
    duplicate_count: int = 0
    missing_field_counts: dict[str, int] = field(default_factory=dict)
    null_value_counts: dict[str, int] = field(default_factory=dict)
    invalid_date_count: int = 0
    nonpositive_close_count: int = 0
    invalid_numeric_count: int = 0
    inconsistent_ohlc_count: int = 0
    out_of_order_count: int = 0
    # {"code": ..., "from": ..., "to": ..., "gap_days": ...}
    date_gaps: list[dict[str, Any]] = field(default_factory=list)
    has_raw_series: bool = False
    has_adjusted_series: bool = False

    @property
    def is_clean(self) -> bool:
        return (
            self.total_records > 0
            and self.has_raw_series
            and self.duplicate_count == 0
            and self.invalid_date_count == 0
            and self.nonpositive_close_count == 0
            and self.invalid_numeric_count == 0
            and self.inconsistent_ohlc_count == 0
            and self.out_of_order_count == 0
            and not self.missing_field_counts
            and not self.null_value_counts
            and not self.date_gaps
        )


def _has_value(value: Any) -> bool:
    return value is not None and not (
        isinstance(value, str) and not value.strip()
    )


def _parse_date(value: Any) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def validate_bars(
    records: Sequence[Mapping[str, Any]],
    max_gap_days: int = 5,
) -> BarsQualityReport:
    """日足レコードの検証。

    max_gap_days: 同一銘柄でこの日数を超える日付間隔を gap として報告する
    (週末+祝日程度は通常範囲として既定 5 日)。
    """
    if (
        not isinstance(max_gap_days, int)
        or isinstance(max_gap_days, bool)
        or max_gap_days < 0
    ):
        raise ValueError("max_gap_days must be a non-negative integer")
    records = _require_records(records)
    report = BarsQualityReport(total_records=len(records))
    key_counter: Counter[str] = Counter()
    dates_by_code: dict[str, list[date]] = {}

    for record in records:
        for name in BAR_REQUIRED_FIELDS + RAW_PRICE_FIELDS:
            if name not in record or not _has_value(record.get(name)):
                report.missing_field_counts[name] = (
                    report.missing_field_counts.get(name, 0) + 1
                )
        for name in RAW_PRICE_FIELDS + ADJUSTED_PRICE_FIELDS + ("Volume",):
            if name in record and record.get(name) is None:
                report.null_value_counts[name] = (
                    report.null_value_counts.get(name, 0) + 1
                )
        if all(_has_value(record.get(name)) for name in RAW_PRICE_FIELDS):
            report.has_raw_series = True
        adjusted_values = [
            _finite_number(record.get(name)) for name in ADJUSTED_PRICE_FIELDS
        ]
        if all(
            value is not None and value > 0 for value in adjusted_values
        ):
            report.has_adjusted_series = True
        for name, value in zip(ADJUSTED_PRICE_FIELDS, adjusted_values):
            if (
                name in record
                and record.get(name) is not None
                and _has_value(record.get(name))
                and (value is None or value <= 0)
            ):
                report.invalid_numeric_count += 1
        if "Volume" in record and record.get("Volume") is not None:
            volume = _finite_number(record.get("Volume"))
            if volume is None or volume < 0:
                report.invalid_numeric_count += 1

        code = record.get("Code")
        if code is not None and not isinstance(code, str):
            report.missing_field_counts["Code"] = (
                report.missing_field_counts.get("Code", 0) + 1
            )
        day = _parse_date(record.get("Date"))
        if record.get("Date") is not None and day is None:
            report.invalid_date_count += 1
        if isinstance(code, str) and code.strip() and day is not None:
            key_counter[(day.isoformat(), code)] += 1
            dates_by_code.setdefault(code, []).append(day)

        numeric_values: dict[str, float] = {}
        for name in RAW_PRICE_FIELDS:
            value = record.get(name)
            if value is None:
                continue
            numeric = _finite_number(value)
            if numeric is None:
                report.invalid_numeric_count += 1
                continue
            numeric_values[name] = numeric

        close = numeric_values.get("Close")
        if close is not None and close <= 0:
            report.nonpositive_close_count += 1
        if len(numeric_values) == len(RAW_PRICE_FIELDS):
            open_, high, low, close = (
                numeric_values["Open"],
                numeric_values["High"],
                numeric_values["Low"],
                numeric_values["Close"],
            )
            if (
                any(value <= 0 for value in numeric_values.values())
                or high < low
                or not (low <= close <= high)
                or not (low <= open_ <= high)
            ):
                report.inconsistent_ohlc_count += 1

    report.duplicate_count = sum(
        count - 1 for count in key_counter.values() if count > 1
    )

    for code, days in dates_by_code.items():
        for previous, current in zip(days, days[1:]):
            if current < previous:
                report.out_of_order_count += 1
        ordered = sorted(days)
        for previous, current in zip(ordered, ordered[1:]):
            gap = (current - previous).days
            if gap > max_gap_days:
                report.date_gaps.append(
                    {
                        "code": code,
                        "from": previous.isoformat(),
                        "to": current.isoformat(),
                        "gap_days": gap,
                    }
                )
    return report


@dataclass
class FinancialsQualityReport:
    total_records: int = 0
    duplicate_count: int = 0
    missing_disclosure_date_count: int = 0
    invalid_disclosure_date_count: int = 0
    missing_code_count: int = 0

    @property
    def is_point_in_time_safe(self) -> bool:
        """開示日が欠落・不正な行は利用可能時点を再現できないため安全でない。"""
        return (
            self.total_records > 0
            and self.missing_disclosure_date_count == 0
            and self.invalid_disclosure_date_count == 0
            and self.missing_code_count == 0
        )


def validate_financials(
    records: Sequence[Mapping[str, Any]],
) -> FinancialsQualityReport:
    """財務レコードの検証。開示日基準 (point-in-time) の前提をチェックする。

    注意: J-Quants の財務数値には四半期累計値が含まれる。ここでは累計値と
    単四半期値を混同しないよう、値そのものの解釈は行わず、開示日と銘柄の
    欠落・重複だけを数える。
    """
    records = _require_records(records)
    report = FinancialsQualityReport(total_records=len(records))
    counter: Counter[str] = Counter()
    for record in records:
        disclosed_date = record.get("DisclosedDate")
        if not _has_value(disclosed_date):
            report.missing_disclosure_date_count += 1
        elif _parse_date(disclosed_date) is None:
            report.invalid_disclosure_date_count += 1
        code = record.get("Code")
        if not (isinstance(code, str) and code.strip()):
            report.missing_code_count += 1
        number = record.get("DisclosureNumber")
        if _has_value(number) and not isinstance(number, bool):
            counter[str(number)] += 1
    report.duplicate_count = sum(
        count - 1 for count in counter.values() if count > 1
    )
    return report
