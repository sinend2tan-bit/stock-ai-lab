"""J-Quants日足レコードを個人研究用のcanonical rowsへ変換する純粋関数。

ネットワーク・環境変数・APIキー・ファイルI/Oは使用しない。
raw と split/rights-adjusted を明示的に選択し、暗黙fallbackを行わない。
J-Quantsの調整済み系列は現金配当調整を含まないため、Yahoo auto_adjustと
同一の価格系列とは扱わない。
"""
from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation
from datetime import date
from typing import Any, Mapping, Sequence

RAW_FIELDS = ("Open", "High", "Low", "Close")
ADJUSTED_FIELDS = (
    "AdjustmentOpen",
    "AdjustmentHigh",
    "AdjustmentLow",
    "AdjustmentClose",
)
ADJUSTMENT_SCOPE = "splits_reverse_splits_rights_issues_excludes_cash_dividends"
EX_RIGHTS_TYPES = {"1", "2", "3"}


def _field_with_alias(
    record: Mapping[str, Any],
    canonical_name: str,
    source_name: str,
    index: int,
) -> Any:
    """Canonical/source aliases must agree when both are present."""
    if canonical_name in record and source_name in record:
        if record[canonical_name] != record[source_name]:
            raise ValueError(
                f"record[{index}] has conflicting {canonical_name}/{source_name}"
            )
        return record[canonical_name]
    if canonical_name in record:
        return record[canonical_name]
    return record.get(source_name)


def _exact_adjustment_factor(value: Any, field: str = "AdjustmentFactor") -> Decimal:
    """Return a finite positive Decimal from an explicitly exact input type.

    Exact built-in Decimal values, built-in integers, and unpadded decimal
    strings are accepted. Decimal subclasses are rejected because they can
    override numeric validation methods. A built-in float is accepted only for
    1.0, which is exactly representable and denotes the no-adjustment baseline;
    non-unit floats and
    float subclasses are rejected because their original decimal token cannot
    be recovered. Other numeric-like objects (including NumPy scalars) are
    rejected rather than being stringified into an exact-looking marker.
    """
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a finite positive decimal")
    try:
        if type(value) is Decimal:
            result = value
        elif type(value) is int:
            result = Decimal(value)
        elif type(value) is str and value and value == value.strip():
            result = Decimal(value)
        elif type(value) is float and value == 1.0:
            result = Decimal("1")
        else:
            raise ValueError(f"{field} must be a finite positive decimal")
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite positive decimal") from exc
    if not result.is_finite() or result <= 0:
        raise ValueError(f"{field} must be a finite positive decimal")
    return result


def _resolve_exact_adjustment_factor(
    record: Mapping[str, Any], factor_raw: Any, index: int
) -> Decimal:
    """Resolve the exact factor, validating any canonical exact companion.

    A canonical row carries a float compatibility field and an exact
    companion. When the companion exists, validate it first and require the
    float field to equal its compatibility rounding; this preserves exact
    precision during re-normalization. Without the companion, only explicitly
    exact input types (plus built-in 1.0) are accepted.
    """
    if "AdjustmentFactorExact" not in record:
        return _exact_adjustment_factor(factor_raw)

    exact_raw = record["AdjustmentFactorExact"]
    if isinstance(exact_raw, float):
        raise ValueError(
            f"record[{index}].AdjustmentFactorExact must be exact "
            "Decimal/string, not float"
        )
    exact = _exact_adjustment_factor(
        exact_raw, f"record[{index}].AdjustmentFactorExact"
    )
    if type(factor_raw) is float:
        try:
            rounded_exact = float(exact)
        except (OverflowError, ValueError):
            rounded_exact = math.inf
        consistent = (
            math.isfinite(factor_raw)
            and math.isfinite(rounded_exact)
            and rounded_exact > 0.0
            and factor_raw == rounded_exact
        )
    else:
        try:
            factor_value = _exact_adjustment_factor(factor_raw)
        except ValueError as exc:
            raise ValueError(
                f"record[{index}] has invalid AdjustmentFactor alongside "
                "AdjustmentFactorExact"
            ) from exc
        consistent = factor_value == exact
    if not consistent:
        raise ValueError(
            f"record[{index}] has conflicting AdjustmentFactor/"
            "AdjustmentFactorExact factors"
        )
    return exact


def extract_adjustment_events(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Extract corporate-action factors before no-trade rows are discarded.

    Call this on original API records before normalize_daily_bars(). A
    no-trade row can still carry an ex-rights factor needed for point-in-time
    reconstruction, even though the normalizer omits its OHLCV row.

    Duplicate/conflict checks cover this input batch only. Cross-request and
    cross-retrieval revisions require an append-only persistence layer with
    retrieval/snapshot identity; this function does not provide that layer.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise ValueError("records must be a sequence of mappings")

    events: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record[{index}] must be a mapping")
        raw_day = record.get("Date")
        if not isinstance(raw_day, str):
            raise ValueError(f"record[{index}].Date must be an ISO date")
        try:
            day = date.fromisoformat(raw_day)
        except ValueError as exc:
            raise ValueError(f"record[{index}].Date must be a valid ISO date") from exc
        if day.isoformat() != raw_day:
            raise ValueError(f"record[{index}].Date must use YYYY-MM-DD")
        code = record.get("Code")
        if not isinstance(code, str) or not code or code != code.strip():
            raise ValueError(f"record[{index}].Code must be a non-empty string")
        key = (day.isoformat(), code)
        if key in seen:
            raise ValueError(f"duplicate daily bar: {key}")
        seen.add(key)

        ex_rights_type = _field_with_alias(record, "ExRightsType", "ExRT", index)
        if ex_rights_type is not None and (
            not isinstance(ex_rights_type, str)
            or ex_rights_type not in EX_RIGHTS_TYPES
        ):
            raise ValueError(f"record[{index}] has invalid ExRightsType")

        factor_raw = _field_with_alias(record, "AdjustmentFactor", "AdjFactor", index)
        if factor_raw is None:
            if ex_rights_type is not None:
                raise ValueError(f"record[{index}] has ExRightsType without AdjustmentFactor")
            raise ValueError(f"record[{index}] is missing AdjustmentFactor")
        factor_exact = _resolve_exact_adjustment_factor(record, factor_raw, index)
        factor = _number(factor_raw, "AdjustmentFactor")
        if factor is None or factor <= 0:
            raise ValueError(
                f"record[{index}].AdjustmentFactor cannot be represented "
                "as a positive float"
            )
        if factor_exact != Decimal("1") and ex_rights_type is None:
            raise ValueError(f"record[{index}] has AdjustmentFactor without ExRightsType")
        if ex_rights_type is not None:
            events.append({
                "Date": day.isoformat(),
                "Code": code,
                "AdjustmentFactor": factor,
                "AdjustmentFactorExact": str(factor_exact),
                "ExRightsType": ex_rights_type,
            })

    events.sort(key=lambda row: (row["Code"], row["Date"]))
    return events




def _number(value: Any, field: str, *, allow_none: bool = False) -> float | None:
    if value is None and allow_none:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field} must be a finite number")
    return result


def normalize_daily_bars(
    records: Sequence[Mapping[str, Any]],
    *,
    price_basis: str = "raw",
    events_extracted: bool = False,
) -> list[dict[str, Any]]:
    """J-Quants canonical fieldsを昇順の標準OHLCV行へ変換する。

    price_basis:
      - "raw": 未調整O/H/L/C/Vo
      - "split_rights_adjusted": 分割・併合・ライツイシュー調整済み系列
        （現金配当調整を含まない）。調整価格が欠ける場合にrawへfallbackしない。

    取引なしを示す全OHLC+Volume NULL行だけを除外する。取引行の部分欠損、
    重複、不正な日付・価格・OHLC関係は停止する。AdjustmentFactorは必須・
    有限・正数として保持し、point-in-time再構成に必要な履歴を失わない。

    取引なし行が権利落ちイベント（ExRightsType）を持つ場合、そのイベントは
    OHLCV行には残らない。extract_adjustment_events() で先に抽出済みである
    ことを events_extracted=True で明示しない限り、無言消失を防ぐため停止
    する。両方を一度に行う場合は normalize_daily_bars_with_events() を使う。
    """
    if not isinstance(events_extracted, bool):
        raise ValueError("events_extracted must be a bool")
    if price_basis not in ("raw", "split_rights_adjusted"):
        raise ValueError("price_basis must be 'raw' or 'split_rights_adjusted'")
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise ValueError("records must be a sequence of mappings")

    price_fields = RAW_FIELDS if price_basis == "raw" else ADJUSTED_FIELDS
    volume_field = "Volume" if price_basis == "raw" else "AdjustmentVolume"
    normalized: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record[{index}] must be a mapping")
        raw_day = record.get("Date")
        if not isinstance(raw_day, str):
            raise ValueError(f"record[{index}].Date must be an ISO date")
        try:
            day = date.fromisoformat(raw_day)
        except ValueError as exc:
            raise ValueError(f"record[{index}].Date must be a valid ISO date") from exc
        if day.isoformat() != raw_day:
            raise ValueError(f"record[{index}].Date must use YYYY-MM-DD")
        code = record.get("Code")
        if not isinstance(code, str) or not code or code != code.strip():
            raise ValueError(f"record[{index}].Code must be a non-empty string")

        key = (day.isoformat(), code)
        if key in seen:
            raise ValueError(f"duplicate daily bar: {key}")
        seen.add(key)

        # Validate event metadata before dropping a no-trade OHLCV row.
        # A no-trade row may still carry a corporate-action event, and a
        # missing/invalid factor must not be silently treated as "no event".
        factor_raw = _field_with_alias(record, "AdjustmentFactor", "AdjFactor", index)
        adjustment_factor_exact = _resolve_exact_adjustment_factor(
            record, factor_raw, index
        )
        adjustment_factor = _number(factor_raw, "AdjustmentFactor")
        if adjustment_factor is None or adjustment_factor <= 0:
            raise ValueError(
                f"record[{index}].AdjustmentFactor cannot be represented "
                "as a positive float"
            )
        ex_rights_type = _field_with_alias(record, "ExRightsType", "ExRT", index)
        if ex_rights_type is not None and (
            not isinstance(ex_rights_type, str)
            or ex_rights_type not in EX_RIGHTS_TYPES
        ):
            raise ValueError(f"record[{index}] has invalid ExRightsType")
        if adjustment_factor_exact != Decimal("1") and ex_rights_type is None:
            raise ValueError(f"record[{index}] has AdjustmentFactor without ExRightsType")

        raw_ohlc = [record.get(name) for name in RAW_FIELDS]
        source_volume = record.get("Volume")
        turnover_value = _field_with_alias(record, "TurnoverValue", "Va", index)
        raw_volume = record.get(volume_field)
        # The API contract says a no-trade row has all raw OHLC/Vo and
        # corresponding adjusted fields NULL. Do not hide inconsistent rows.
        if all(value is None for value in raw_ohlc) and source_volume is None:
            if turnover_value is not None:
                raise ValueError(f"record[{index}] has TurnoverValue on a no-trade row")
            if any(record.get(name) is not None for name in ADJUSTED_FIELDS) or record.get("AdjustmentVolume") is not None:
                raise ValueError(f"record[{index}] has adjusted values on a no-trade row")
            if ex_rights_type is not None and not events_extracted:
                raise ValueError(
                    f"record[{index}] is a no-trade row carrying an "
                    "ExRightsType event; call extract_adjustment_events() "
                    "first and pass events_extracted=True, or use "
                    "normalize_daily_bars_with_events()"
                )
            continue
        if any(value is None for value in raw_ohlc) or source_volume is None:
            raise ValueError(f"record[{index}] has incomplete raw OHLC/Volume")

        raw_prices = [record.get(name) for name in price_fields]
        if any(value is None for value in raw_prices):
            raise ValueError(f"record[{index}] has missing {price_basis} OHLC")
        if raw_volume is None:
            raise ValueError(f"record[{index}] has missing {price_basis} Volume")

        open_, high, low, close = [
            _number(value, field) for value, field in zip(raw_prices, price_fields)
        ]
        if any(value is None or value <= 0 for value in (open_, high, low, close)):
            raise ValueError(f"record[{index}] has non-positive OHLC")
        if high < low or not (low <= open_ <= high) or not (low <= close <= high):
            raise ValueError(f"record[{index}] has inconsistent OHLC")

        volume = _number(raw_volume, volume_field, allow_none=True)
        if volume is not None and volume < 0:
            raise ValueError(f"record[{index}] has negative volume")

        normalized.append({
            "Date": day.isoformat(),
            "Code": code,
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
            "AdjustmentFactor": adjustment_factor,
            "AdjustmentFactorExact": str(adjustment_factor_exact),
            "ExRightsType": ex_rights_type,
            "Provider": "J-Quants",
            "PriceBasis": price_basis,
            "AdjustmentScope": (
                ADJUSTMENT_SCOPE if price_basis == "split_rights_adjusted" else "none"
            ),
        })

    normalized.sort(key=lambda row: (row["Code"], row["Date"]))
    return normalized


def normalize_daily_bars_with_events(
    records: Sequence[Mapping[str, Any]],
    *,
    price_basis: str = "raw",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (bars, adjustment_events) without losing no-trade events.

    Events are extracted from the original records first, so a corporate
    action carried only by a no-trade row survives in the event stream even
    though its OHLCV row is omitted from the bars.
    """
    # Match the input contract of the two underlying normalizers before
    # materialising. In particular, None must fail closed with ValueError
    # rather than leaking TypeError from list(None).
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise ValueError("records must be a sequence of mappings")
    # Materialise once so one-shot-compatible Sequence implementations are
    # traversed only once by each downstream operation.
    materialised = list(records)
    events = extract_adjustment_events(materialised)  # type: ignore[arg-type]
    bars = normalize_daily_bars(
        materialised,  # type: ignore[arg-type]
        price_basis=price_basis,
        events_extracted=True,
    )
    return bars, events
