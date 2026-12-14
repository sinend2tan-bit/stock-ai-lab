"""Exact point-in-time reconstruction of J-Quants split/rights-adjusted OHLCV.

Pure functions only: no network, credentials, filesystem, or market-data access.
Requires the original, unadjusted OHLCV and exact ex-date adjustment factors.
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import math
from typing import Any, Mapping, Sequence

_EVENT_TYPES = {"1", "2", "3"}
_PRICE_FIELDS = ("Open", "High", "Low", "Close")
_MAX_DECIMAL_DIGITS = 64
_MAX_DECIMAL_EXPONENT = 64
_MAX_CUMULATIVE_BITS = 16_384


def _day(value: Any, field: str) -> date:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be YYYY-MM-DD")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be YYYY-MM-DD") from exc
    if parsed.isoformat() != value:
        raise ValueError(f"{field} must be YYYY-MM-DD")
    return parsed


def _decimal(value: Any, field: str, *, positive: bool = False) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{field} must be a finite decimal")
    try:
        result = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite decimal") from exc
    if not result.is_finite() or (positive and result <= 0):
        raise ValueError(f"{field} must be a finite {'positive ' if positive else ''}decimal")
    sign, digits, exponent = result.as_tuple()
    if len(digits) > _MAX_DECIMAL_DIGITS or abs(exponent) > _MAX_DECIMAL_EXPONENT:
        raise ValueError(f"{field} exceeds the supported decimal precision/exponent limits")
    if result != 0 and abs(result.adjusted()) > _MAX_DECIMAL_EXPONENT:
        raise ValueError(f"{field} exceeds the supported decimal magnitude")
    return result


def _fraction(value: Any, field: str, *, positive: bool = False) -> Fraction:
    return Fraction(_decimal(value, field, positive=positive))


def _checked_product(left: Fraction, right: Fraction, field: str) -> Fraction:
    product = left * right
    if (product.numerator.bit_length() > _MAX_CUMULATIVE_BITS
            or product.denominator.bit_length() > _MAX_CUMULATIVE_BITS):
        raise ValueError(f"{field} cumulative factor exceeds the supported size limit")
    return product


def _round_half_up_tenth(value: Fraction) -> float:
    """Round a non-negative rational to one decimal, exactly, half-up."""
    if value < 0:
        raise ValueError("rounding input must be non-negative")
    scaled = value * 10
    quotient, remainder = divmod(scaled.numerator, scaled.denominator)
    if remainder * 2 >= scaled.denominator:
        quotient += 1
    try:
        rounded = quotient / 10.0
    except OverflowError as exc:
        raise ValueError("rounded output exceeds finite float range") from exc
    if not math.isfinite(rounded):
        raise ValueError("rounded output exceeds finite float range")
    return rounded


def reconstruct_point_in_time_ohlcv(
    records: Sequence[Mapping[str, Any]],
    *,
    as_of_date: str,
) -> list[dict[str, Any]]:
    """Rebuild adjusted bars as they would have been known on as_of_date.

    For each target bar, multiply factors on strictly newer ex-dates no later
    than as_of_date. Apply all event factors to OHLC. For volume, treat ExRT=3
    rights-issue factors as 1, then divide raw volume by the volume factor.

    records must contain unadjusted Open/High/Low/Close/Volume and the
    exact original factor (Decimal in AdjFactor/AdjustmentFactor, or a
    Decimal-compatible AdjustmentFactorExact string). No-trade event rows
    with all OHLCV fields null are allowed and still contribute events.
    Rows after as_of_date, duplicate Code/Date keys, missing factors, invalid
    event types, and ambiguous factors fail closed.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise ValueError("records must be a sequence of mappings")
    as_of = _day(as_of_date, "as_of_date")
    materialized = list(records)

    rows: list[tuple[date, str, Mapping[str, Any], Fraction, str | None]] = []
    seen: set[tuple[str, str]] = set()
    for index, record in enumerate(materialized):
        if not isinstance(record, Mapping):
            raise ValueError(f"record[{index}] must be a mapping")
        day = _day(record.get("Date"), f"record[{index}].Date")
        if day > as_of:
            raise ValueError(f"record[{index}] is later than as_of_date")
        code = record.get("Code")
        if not isinstance(code, str) or not code or code != code.strip():
            raise ValueError(f"record[{index}].Code must be a non-empty string")
        key = (day.isoformat(), code)
        if key in seen:
            raise ValueError(f"duplicate daily bar: {key}")
        seen.add(key)

        aliases = [(name, record[name]) for name in ("AdjustmentFactor", "AdjFactor")
                   if name in record and record[name] is not None]

        def check_aliases(exact_decimal: Decimal, *, exact_field: bool) -> None:
            for alias_name, alias in aliases:
                if isinstance(alias, float):
                    # A float alias is only a lossy compatibility
                    # representation: it must be finite and exactly the
                    # float rounding of the exact factor.
                    if not math.isfinite(alias) or alias != float(exact_decimal):
                        label = "exact and " if exact_field else ""
                        raise ValueError(
                            f"record[{index}] has conflicting {label}{alias_name} factors"
                        )
                elif _decimal(alias, f"record[{index}].{alias_name}", positive=True) != exact_decimal:
                    label = "exact and " if exact_field else ""
                    raise ValueError(
                        f"record[{index}] has conflicting {label}{alias_name} factors"
                    )

        if "AdjustmentFactorExact" in record:
            exact_value = record["AdjustmentFactorExact"]
            if isinstance(exact_value, float):
                raise ValueError(
                    f"record[{index}].AdjustmentFactorExact must be exact Decimal/string, not float"
                )
            exact_decimal = _decimal(exact_value, f"record[{index}].AdjustmentFactorExact", positive=True)
            check_aliases(exact_decimal, exact_field=True)
            raw_factor = exact_decimal
        elif aliases:
            non_float = [value for _, value in aliases if not isinstance(value, float)]
            if non_float:
                # Prefer the exact representation regardless of alias order;
                # a float alias is validated as its lossy rounding.
                exact_decimal = _decimal(
                    non_float[0], f"record[{index}].AdjustmentFactor", positive=True
                )
                check_aliases(exact_decimal, exact_field=False)
                raw_factor = exact_decimal
            else:
                raw_factor = aliases[0][1]
        else:
            raw_factor = None
        if isinstance(raw_factor, float):
            raise ValueError(
                f"record[{index}].AdjustmentFactor must be exact Decimal/string, not float"
            )
        factor = _fraction(raw_factor, f"record[{index}].AdjustmentFactor", positive=True)

        if "ExRightsType" in record and "ExRT" in record:
            if record["ExRightsType"] != record["ExRT"]:
                raise ValueError(f"record[{index}] has conflicting ExRightsType/ExRT")
        event_type = record.get("ExRightsType", record.get("ExRT"))
        if event_type is not None and (
            not isinstance(event_type, str) or event_type not in _EVENT_TYPES
        ):
            raise ValueError(f"record[{index}] has invalid ExRightsType")
        if factor != 1 and event_type is None:
            raise ValueError(f"record[{index}] has a non-unit factor without ExRightsType")

        rows.append((day, code, record, factor, event_type))

    # Sort once and build strict-newer suffix products per security. Each
    # event is multiplied once, rather than rescanning every input row for
    # every target bar (the previous implementation was O(N^2)).
    by_code: dict[str, list[tuple[date, str, Mapping[str, Any], Fraction, str | None]]] = {}
    for row in rows:
        by_code.setdefault(row[1], []).append(row)

    cumulative_by_key: dict[tuple[str, str], tuple[Fraction, Fraction]] = {}
    for code, code_rows in by_code.items():
        code_rows.sort(key=lambda row: row[0])
        price_cum = Fraction(1, 1)
        volume_cum = Fraction(1, 1)
        for day, _, _, factor, event_type in reversed(code_rows):
            # Capture before incorporating this day's event: only strictly
            # newer event dates adjust the current target bar.
            cumulative_by_key[(code, day.isoformat())] = (price_cum, volume_cum)
            price_cum = _checked_product(price_cum, factor, "price")
            if event_type != "3":
                volume_cum = _checked_product(volume_cum, factor, "volume")

    result: list[dict[str, Any]] = []
    for day, code, record, _factor, _event_type in rows:
        price_cum, volume_cum = cumulative_by_key[(code, day.isoformat())]
        raw_values = [record.get(name) for name in _PRICE_FIELDS]
        raw_volume = record.get("Volume")
        if all(value is None for value in raw_values) and raw_volume is None:
            continue
        if any(value is None for value in raw_values) or raw_volume is None:
            raise ValueError(f"{code} {day.isoformat()} has incomplete raw OHLCV")

        raw_prices = {
            name: _fraction(record[name], name, positive=True)
            for name in _PRICE_FIELDS
        }
        if (
            raw_prices["High"] < raw_prices["Low"]
            or not raw_prices["Low"] <= raw_prices["Open"] <= raw_prices["High"]
            or not raw_prices["Low"] <= raw_prices["Close"] <= raw_prices["High"]
        ):
            raise ValueError(f"{code} {day.isoformat()} has inconsistent OHLC")
        raw_volume_fraction = _fraction(raw_volume, "Volume")
        if raw_volume_fraction < 0:
            raise ValueError(f"{code} {day.isoformat()} has negative Volume")
        prices = {
            name: _round_half_up_tenth(value * price_cum)
            for name, value in raw_prices.items()
        }
        volume = _round_half_up_tenth(raw_volume_fraction / volume_cum)
        row = {
            "Date": day.isoformat(),
            "Code": code,
            **{f"PIT{name}": value for name, value in prices.items()},
            "PITVolume": volume,
            "PITPriceCumFactor": f"{price_cum.numerator}/{price_cum.denominator}",
            "PITVolumeCumFactor": f"{volume_cum.numerator}/{volume_cum.denominator}",
            "PITAsOfDate": as_of.isoformat(),
            "AdjustmentScope": "splits_reverse_splits_rights_issues_excludes_cash_dividends",
        }
        result.append(row)

    result.sort(key=lambda row: (row["Code"], row["Date"]))
    return result
