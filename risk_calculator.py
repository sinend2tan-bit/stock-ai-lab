"""現物株の許容損失額に基づくポジションサイズ計算。

分析スコア・ランキング・候補選定には接続しない独立した純粋関数。
手数料・税金・スリッページ・為替換算は含めない。
"""

import math
from decimal import Decimal, DecimalException, InvalidOperation, ROUND_FLOOR


_UNIT_SHARES = {"JP": 100, "US": 1}


def _decimal(value, field):
    if value is None or isinstance(value, bool):
        raise ValueError(f"{field}を正しく入力してください。")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise ValueError(f"{field}を数値で入力してください。") from None
    if not number.is_finite():
        raise ValueError(f"{field}は有限の数値で入力してください。")
    return number


def _finite_float(value, field):
    """Decimalをfloatへ変換する。範囲外（inf）・underflow（0化）は中止する。

    呼び出し側はValueErrorだけを想定しているため、変換不能な大きさの
    入力をinfや0として返さず、fail-closedで例外にする。
    """
    converted = float(value)
    if not math.isfinite(converted) or (value != 0 and converted == 0):
        raise ValueError(
            f"{field}が計算可能な範囲を超えているため計算を中止しました。"
            "入力値を見直してください。"
        )
    return converted


# int変換前に株数商の大きさを制限する。これを超える商は現実の注文単位を
# 大きく超えており、巨大int生成による停滞を避けるため中止する。
_MAX_QUANTITY = Decimal("1e18")


def _floor_to_unit(quantity, unit):
    """購入単位で切り下げた株数上限をDecimalのまま保持する。

    非拘束側の商が非常に大きくても、intへ巨大変換せずに比較できる。
    最終的に採用する拘束側の株数だけを上限検査してintへ変換する。
    """
    if quantity <= 0:
        return Decimal(0)
    return (
        (quantity / Decimal(unit)).to_integral_value(rounding=ROUND_FLOOR)
        * Decimal(unit)
    )


def _reported_share_limit(value):
    """報告用の株数上限を常にintで返し、頭打ちしたかどうかも返す。

    非拘束側の商が上限を超える場合、正確値をDecimalで返すと通常値の
    intと型が混在し、結果dict全体がJSON化できなくなる。巨大intへの
    変換も避けるため、上限値で頭打ちにして capped=True で明示する。
    拘束側（実際に採用する株数）は上限以下であることが別途保証される
    ため、頭打ちが起きるのは非拘束側の報告値だけである。
    """
    if value <= _MAX_QUANTITY:
        return int(value), False
    return int(_MAX_QUANTITY), True


def calculate_position_size(
    market,
    capital,
    risk_mode,
    risk_value,
    entry_price,
    stop_price,
):
    """現物買い専用の株数・購入額・想定最大損失を計算する。

    market: "JP"（100株単位）または "US"（1株単位）
    risk_mode: "amount"（許容損失額）または "percent"（資金に対する割合）
    risk_value: risk_modeに応じた金額または百分率
    すべての金額は市場の現地通貨建て。通貨換算は行わない。

    返却dictの値はすべてJSON化可能な型（str/int/float/bool）で返す。
    risk_limited_shares / capital_limited_shares は常にintであり、
    非拘束側の正確値が上限（1e18）を超える場合は上限値で頭打ちにし、
    対応する *_capped が True になる（拘束側では起こらない）。
    """
    # 型検査を先に行う。unhashableな値（list/dict等）を辞書membershipで
    # 判定するとTypeErrorになり、呼び出し側が想定するValueErrorにならない。
    if not isinstance(market, str) or market not in _UNIT_SHARES:
        raise ValueError("市場はJPまたはUSを指定してください。")
    if not isinstance(risk_mode, str) or risk_mode not in ("amount", "percent"):
        raise ValueError("許容損失の指定方法が不正です。")

    capital_d = _decimal(capital, "運用資金")
    risk_d = _decimal(risk_value, "許容損失")
    entry_d = _decimal(entry_price, "エントリー価格")
    stop_d = _decimal(stop_price, "損切り価格")

    if capital_d <= 0:
        raise ValueError("運用資金は0より大きくしてください。")
    if entry_d <= 0 or stop_d <= 0:
        raise ValueError("エントリー価格と損切り価格は0より大きくしてください。")
    if stop_d >= entry_d:
        raise ValueError("現物買いでは損切り価格をエントリー価格より低くしてください。")

    try:
        if risk_mode == "amount":
            risk_budget = risk_d
            if risk_budget <= 0:
                raise ValueError("許容損失額は0より大きくしてください。")
            if risk_budget > capital_d:
                raise ValueError("許容損失額が運用資金を超えています。")
        else:
            if risk_d <= 0 or risk_d > 100:
                raise ValueError("許容損失率は0%より大きく100%以下にしてください。")
            risk_budget = capital_d * risk_d / Decimal("100")

        per_share_risk = entry_d - stop_d
        unit = _UNIT_SHARES[market]
        risk_limited_shares = _floor_to_unit(risk_budget / per_share_risk, unit)
        capital_limited_shares = _floor_to_unit(capital_d / entry_d, unit)
        shares_decimal = min(risk_limited_shares, capital_limited_shares)

        # 上限は実際に採用する拘束側の株数にだけ適用する。
        # 非拘束側の巨大な商はDecimalのまま保持し、巨大intを生成しない。
        if shares_decimal > _MAX_QUANTITY:
            raise ValueError(
                "計算可能な範囲を超えているため計算を中止しました。"
                "入力値を見直してください。"
            )
        shares = int(shares_decimal)

        if shares <= 0:
            raise ValueError(
                "許容損失額または運用資金では購入単位を確保できません。"
                "入力値を見直してください。"
            )

        purchase_cost = entry_d * shares
        expected_max_loss = per_share_risk * shares
        if purchase_cost > capital_d or expected_max_loss > risk_budget:
            raise ValueError("安全条件を満たさないため計算を中止しました。")

        if risk_limited_shares < capital_limited_shares:
            limiting_factor = "許容損失"
        elif capital_limited_shares < risk_limited_shares:
            limiting_factor = "運用資金"
        else:
            limiting_factor = "許容損失・運用資金"

        risk_reported, risk_capped = _reported_share_limit(risk_limited_shares)
        capital_reported, capital_capped = _reported_share_limit(
            capital_limited_shares
        )
        return {
            "market": market,
            "currency": "JPY" if market == "JP" else "USD",
            "unit_shares": unit,
            "risk_budget": _finite_float(risk_budget, "許容損失"),
            "per_share_risk": _finite_float(per_share_risk, "1株あたりリスク"),
            "risk_limited_shares": risk_reported,
            "risk_limited_shares_capped": risk_capped,
            "capital_limited_shares": capital_reported,
            "capital_limited_shares_capped": capital_capped,
            "shares": shares,
            "purchase_cost": _finite_float(purchase_cost, "必要購入資金"),
            "expected_max_loss": _finite_float(expected_max_loss, "想定最大損失"),
            "limiting_factor": limiting_factor,
        }
    except DecimalException:
        # Overflow等のDecimal例外を呼び出し側が想定するValueErrorへ変換し、
        # 異常入力をfail-closedで中止する。
        raise ValueError(
            "計算可能な範囲を超えているため計算を中止しました。"
            "入力値を見直してください。"
        ) from None
