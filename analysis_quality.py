"""Shared fail-closed quality assessment for user-facing stock analysis."""

from __future__ import annotations

import analysis
import data_quality
import numpy as np
import pandas as pd


def assess(raw, symbol):
    """Return (report, blocking_reasons, diagnostic_error).

    Diagnostic failure is distinct from a clean report and must never be treated
    as permission to publish a score.
    """
    if raw is None:
        return None, [], "取得データがありません"
    if not isinstance(raw, pd.DataFrame):
        return None, [], "取得データがDataFrameではありません"
    if not isinstance(raw.index, pd.DatetimeIndex):
        return None, [], "日付indexがDatetimeIndexではありません"
    if raw.empty:
        return None, [], "取得データが空です"
    if raw.columns.duplicated().any():
        return None, [], "取得データに重複列があります"
    try:
        market = analysis.market_of(symbol)
        report = data_quality.diagnose_history(
            raw,
            market=market,
            holidays_by_year=analysis.MARKET_HOLIDAYS.get(market),
        )
        reasons = list(report.blocking_reasons())
        # Historical isolated OHLC NA rows are warnings and are excluded from
        # indicator input; latest-row missing price and structural defects block.
        return report, list(dict.fromkeys(reasons)), None
    except Exception as exc:
        return None, [], f"{type(exc).__name__}: {str(exc)[:120]}"

def scoring_frame(raw):
    """Build indicator input from valid OHLC rows while preserving Volume NA."""
    price_columns = ["Open", "High", "Low", "Close"]
    output_columns = price_columns + ["Volume"]
    if not isinstance(raw, pd.DataFrame) or raw.empty:
        return pd.DataFrame(columns=output_columns)
    if raw.columns.duplicated().any() or any(col not in raw.columns for col in price_columns):
        return pd.DataFrame(columns=output_columns)
    # Indicator windows assume one bar per session in chronological order.
    # A non-datetime, NaT, duplicated or out-of-order index cannot be repaired
    # here without inventing sessions, so fail closed with an empty frame.
    if (
        not isinstance(raw.index, pd.DatetimeIndex)
        or raw.index.hasnans
        or not raw.index.is_unique
        or not raw.index.is_monotonic_increasing
    ):
        return pd.DataFrame(columns=output_columns)
    numeric = raw[price_columns].apply(pd.to_numeric, errors="coerce")
    valid = numeric.notna().all(axis=1) & np.isfinite(numeric).all(axis=1)
    valid &= (numeric > 0).all(axis=1)
    # bool is not a price (True would coerce to 1.0), and a bar whose High/Low
    # does not bracket Open/Close is structurally impossible. Treat both like
    # a missing OHLC row: the contiguous-segment rule below restarts after it.
    for column in price_columns:
        series = raw[column]
        if series.dtype == bool:
            valid &= False
        elif series.dtype == object:
            valid &= ~series.map(lambda value: isinstance(value, (bool, np.bool_)))
    valid &= numeric["High"] >= numeric[["Open", "Close", "Low"]].max(axis=1)
    valid &= numeric["Low"] <= numeric[["Open", "Close", "High"]].min(axis=1)
    # Never compress time across an interior invalid OHLC row. Indicators after
    # the latest gap must be calculated only from the contiguous valid segment
    # that follows it; otherwise pct_change/EMA windows silently bridge sessions.
    invalid_positions = np.flatnonzero(~valid.to_numpy())
    start = int(invalid_positions[-1] + 1) if len(invalid_positions) else 0
    retained_positions = np.flatnonzero(valid.to_numpy()[start:]) + start
    frame = raw.iloc[retained_positions].copy()
    for column in price_columns:
        frame[column] = numeric.iloc[retained_positions][column].to_numpy()
    # Volume is not used by the current price-only indicator/score set.
    # Preserve values if available; an absent column stays unknown, never zero.
    if "Volume" in frame.columns:
        volume = frame["Volume"]
        if volume.dtype == bool:
            volume = pd.Series(np.nan, index=frame.index)
        elif volume.dtype == object:
            volume = volume.mask(
                volume.map(lambda value: isinstance(value, (bool, np.bool_)))
            )
        volume = pd.to_numeric(volume, errors="coerce")
        # Negative or infinite volume is unknown, never a usable quantity.
        frame["Volume"] = volume.where(np.isfinite(volume) & (volume >= 0))
    else:
        frame["Volume"] = np.nan
    return frame[output_columns]
