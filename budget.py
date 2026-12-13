"""運用資金（予算）に関する、表示専用の計算。

副作用のない純粋関数だけを置く。分析・スコア計算には使わない。
日本株の1単元は100株として、終値から「1単元の目安金額」「予算内か」
「買える単元数」を出す。手数料は含まない。
"""

import math
from decimal import Decimal, InvalidOperation, localcontext
from numbers import Integral

# 日本株の1単元あたりの株数
UNIT_SHARES_JP = 100

# 買える単元数の報告上限。これを超える商は表示用計算の範囲外として
# None（計算できない）にし、巨大intやinfを返さない。
_MAX_UNITS = 10**18

# スキャン表に追加する予算列の名前
COLUMN_UNIT_COST = "1単元（100株）"
COLUMN_WITHIN = "予算内"
COLUMN_UNITS = "買える単元数"


def _as_finite_float(value):
    """数値として解釈できて有限なら float、そうでなければ None を返す。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _as_finite_decimal(value):
    """有限な数値を、入力精度を失わずに Decimal にする。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        if isinstance(value, Decimal):
            number = value
        elif isinstance(value, Integral):
            number = Decimal(int(value))
        else:
            # floatはstr経由で人間向けの十進表現を保ち、
            # str/int/NumPy等も入力文字列表現から正確に取り込む。
            number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError, OverflowError):
        return None
    if not number.is_finite():
        return None
    return number


def _unit_cost_decimal(close):
    """丸め誤差を避けた日本株1単元（100株）の金額。"""
    price = _as_finite_decimal(close)
    if price is None or price <= 0:
        return None
    return price * UNIT_SHARES_JP


def unit_cost_jp(close):
    """日本株1単元（100株）の目安金額。終値が不正なら None。"""
    cost = _unit_cost_decimal(close)
    if cost is None:
        return None
    try:
        result = float(cost)
    except (OverflowError, ValueError):
        return None
    # 有限な終値でも100倍でfloatのinfになる場合はNone。
    if not math.isfinite(result):
        return None
    return result


def affordable_units(budget, close):
    """予算で買える単元数（切り捨て）。計算できない場合は None。"""
    cost = _unit_cost_decimal(close)
    amount = _as_finite_decimal(budget)
    if cost is None or unit_cost_jp(close) is None or amount is None or amount < 0:
        return None
    # 先に上限と比較し、極端に大きな商を計算しない。
    # Decimalで計算することで、1.1円×100株=110円などの境界を
    # floatの二進丸め誤差で誤って予算外にしない。
    with localcontext() as context:
        context.prec = 50
        if amount > cost * Decimal(_MAX_UNITS):
            return None
        units = amount // cost
        if units > _MAX_UNITS:
            return None
        return int(units)


def within_budget(budget, close):
    """1単元が予算以下なら True、超えるなら False。計算不能なら None。"""
    cost = _unit_cost_decimal(close)
    amount = _as_finite_decimal(budget)
    # 表示用の1単元金額がfloatで表現できない場合は、予算判定も
    # 計算不能として扱い、表示列間で矛盾を作らない。
    if cost is None or unit_cost_jp(close) is None or amount is None or amount < 0:
        return None
    return amount >= cost


def with_budget_columns(rows, budget):
    """行（dict）のリストに予算列を付けた、新しいリストを返す。

    元の行は変更しない。「予算内」は表示用に ○（予算内）／―（予算外）とし、
    計算できない行は None のままにする。
    """
    enriched = []
    for row in rows:
        new_row = dict(row)
        close = row.get("終値")
        units = affordable_units(budget, close)
        new_row[COLUMN_UNIT_COST] = unit_cost_jp(close)
        new_row[COLUMN_UNITS] = units
        within = within_budget(budget, close)
        if within is None:
            new_row[COLUMN_WITHIN] = None
        else:
            new_row[COLUMN_WITHIN] = "○" if within else "―"
        enriched.append(new_row)
    return enriched


def count_within_budget(rows, budget):
    """予算内で買える行の件数。"""
    return sum(1 for row in rows if within_budget(budget, row.get("終値")))


# 監視リストに表示する最大件数
WATCHLIST_LIMIT = 5


def top_affordable(rows, budget, limit=WATCHLIST_LIMIT):
    """予算内で買える行を、渡された順序のまま最大 limit 件返す。

    予算列を付けた新しい行のリストを返す。元の行は変更しない。
    順位付けは呼び出し側の順序（スキャンのランキング順）のままで、
    ここで並べ替えはしない。limitが0以上の整数でない場合は空リスト。
    """
    if isinstance(limit, bool) or not isinstance(limit, Integral) or limit < 0:
        return []
    enriched = with_budget_columns(rows, budget)
    affordable = [row for row in enriched if row.get(COLUMN_WITHIN) == "○"]
    return affordable[:limit]
