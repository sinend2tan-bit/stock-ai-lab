"""合成データ生成器 (テスト・検証専用)。

実データではない。J-Quants の日足・銘柄一覧・財務サマリーの
フィールド形状だけを模した、決定的 (seed 固定) なダミーデータを作る。

入力境界は fail-closed: 型違い・重複・範囲外は黙って空/部分結果を
返さず ValueError で中止する。正常入力の出力は従来と同一。
"""

from __future__ import annotations

import random
import zlib
from datetime import date, datetime, timedelta
from typing import Any

DEFAULT_CODES = ("7203", "6758", "8306", "9984", "5401")

# テスト専用生成器としての上限。巨大入力による停滞・メモリ枯渇を防ぐ。
_MAX_DAYS = 100_000
_MAX_CODES = 10_000


def _validate_date(value: Any, field: str) -> date:
    # datetime は date のサブクラスだが、isoformat() に時刻が混入して
    # Date フィールド形状 (YYYY-MM-DD) を壊すため明示的に拒否する。
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError(f"{field}はdatetimeではないdateで指定してください。")
    return value


def _validate_count(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field}は整数で指定してください。")
    if value < 0 or value > _MAX_DAYS:
        raise ValueError(f"{field}は0以上{_MAX_DAYS}以下で指定してください。")
    return value


def _validate_codes(codes: Any) -> tuple[str, ...]:
    # 文字列をそのまま渡すと1文字ずつ銘柄として展開されてしまうため拒否。
    if isinstance(codes, (str, bytes)) or not isinstance(codes, (tuple, list)):
        raise ValueError("codesは銘柄コード文字列のtuple/listで指定してください。")
    if len(codes) > _MAX_CODES:
        raise ValueError(f"codesは{_MAX_CODES}件以下で指定してください。")
    seen: set[str] = set()
    for code in codes:
        if not isinstance(code, str) or not code or code != code.strip():
            raise ValueError("銘柄コードは前後空白のない空でない文字列で指定してください。")
        if code in seen:
            # 重複は同一 (Date, Code) レコードや同一 DisclosureNumber を生む。
            raise ValueError(f"銘柄コードが重複しています: {code}")
        seen.add(code)
    return tuple(codes)


def _base_price(code: str) -> float:
    # 数字コードは従来式を維持。英字混じりコード (例: 130A) は
    # int() で落ちず、決定的な crc32 で同じ範囲へ写す。
    if code.isdigit():
        return 1000.0 + (int(code) % 500)
    return 1000.0 + (zlib.crc32(code.encode("utf-8")) % 500)


def business_days(start: date, count: int) -> list[date]:
    start = _validate_date(start, "start")
    count = _validate_count(count, "count")
    days: list[date] = []
    current = start
    try:
        while len(days) < count:
            if current.weekday() < 5:
                days.append(current)
            current += timedelta(days=1)
    except OverflowError:
        raise ValueError("startとcountの組み合わせがdateの範囲を超えています。") from None
    return days


def make_daily_bars(
    codes: tuple[str, ...] = DEFAULT_CODES,
    start: date = date(2024, 1, 9),
    days: int = 20,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """銘柄×営業日の日足ダミー。調整済み系列は生系列と同値 (分割なし前提)。"""
    codes = _validate_codes(codes)
    if isinstance(seed, bool) or not isinstance(seed, int):
        # seed=None 等は非決定的になるため、決定的生成器として拒否する。
        raise ValueError("seedは整数で指定してください。")
    rng = random.Random(seed)
    trading_days = business_days(start, days)
    records: list[dict[str, Any]] = []
    for code in codes:
        price = _base_price(code)
        for day in trading_days:
            drift = rng.uniform(-0.02, 0.02)
            open_price = price
            close_price = max(10.0, price * (1 + drift))
            high = max(open_price, close_price) * 1.005
            low = min(open_price, close_price) * 0.995
            records.append(
                {
                    "Date": day.isoformat(),
                    "Code": code,
                    "Open": round(open_price, 1),
                    "High": round(high, 1),
                    "Low": round(low, 1),
                    "Close": round(close_price, 1),
                    "Volume": rng.randint(10000, 500000),
                    "AdjustmentFactor": 1.0,
                    "AdjustmentOpen": round(open_price, 1),
                    "AdjustmentHigh": round(high, 1),
                    "AdjustmentLow": round(low, 1),
                    "AdjustmentClose": round(close_price, 1),
                }
            )
            price = close_price
    return records


def make_master(
    codes: tuple[str, ...] = DEFAULT_CODES,
    on: date = date(2024, 1, 9),
) -> list[dict[str, Any]]:
    codes = _validate_codes(codes)
    on = _validate_date(on, "on")
    return [
        {
            "Date": on.isoformat(),
            "Code": code,
            "CompanyName": f"Synthetic {code}",
            "Market": "Prime",
        }
        for code in codes
    ]


def make_financials(
    codes: tuple[str, ...] = DEFAULT_CODES,
    disclosed: date = date(2024, 2, 9),
) -> list[dict[str, Any]]:
    """財務サマリーダミー。数値は四半期累計を模した合成値。"""
    codes = _validate_codes(codes)
    disclosed = _validate_date(disclosed, "disclosed")
    return [
        {
            "Code": code,
            "DisclosedDate": disclosed.isoformat(),
            "DisclosureNumber": f"SYN-{code}-001",
            "TypeOfDocument": "3Q Financial Results",
            # 累計値の形を模した合成数値。単四半期値ではない。
            "NetSales": 1000000000 * (index + 1),
            "OperatingProfit": 50000000 * (index + 1),
        }
        for index, code in enumerate(codes)
    ]
