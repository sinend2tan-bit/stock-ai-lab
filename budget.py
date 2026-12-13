"""運用資金（予算）に関する、表示専用の計算。

副作用のない純粋関数だけを置く。分析・スコア計算には使わない。
日本株の1単元は100株として、終値から「1単元の目安金額」「予算内か」
「買える単元数」を出す。手数料は含まない。
"""

import math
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


def unit_cost_jp(close):
    """日本株1単元（100株）の目安金額。終値が不正なら None。"""
    price = _as_finite_float(close)
    if price is None or price <= 0:
        return None
    cost = price * UNIT_SHARES_JP
    # 有限な終値でも100倍でinfになり得る。infを表示・保存へ渡さない。
    if not math.isfinite(cost):
        return None
    return cost


def affordable_units(budget, close):
    """予算で買える単元数（切り捨て）。計算できない場合は None。"""
    cost = unit_cost_jp(close)
    amount = _as_finite_float(budget)
    if cost is None or amount is None or amount < 0:
        return None
    units = amount // cost
    # 商がinf（int変換で例外）や上限超（巨大int）になる場合は
    # 頭打ちで誤表示せず、計算できないものとしてNoneにする。
    if not math.isfinite(units) or units > _MAX_UNITS:
        return None
    return int(units)


def within_budget(budget, close):
    """1単元が予算以下なら True、超えるなら False。計算不能なら None。"""
    cost = unit_cost_jp(close)
    amount = _as_finite_float(budget)
    if cost is None or amount is None or amount < 0:
        return None
    # 単元数の表示上限とは独立して、1単元を買えるかだけを判定する。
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
