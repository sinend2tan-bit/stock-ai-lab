"""Stock AI Lab の分析ロジック（UIから分離した純粋な計算部分）。

- 売買判定ではなく、テクニカル条件の一致度をルールベースで評価する。
- スコアは条件の一致度であり、利益や将来価格の予測確率ではない。
- データ取得は無料の yfinance のみ。取得できない場合は失敗を明示する。
"""

from datetime import date, datetime, timezone, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf
import exchange_calendars as xcals

# 市場ごとのタイムゾーン。新旧判定の「今日」は市場の現地日付で数える。
MARKET_TIMEZONES = {
    "JP": ZoneInfo("Asia/Tokyo"),
    "US": ZoneInfo("America/New_York"),
}

_MARKET_CALENDAR_ERRORS = {}

NO_DATA_ERROR_PREFIX = "データが取得できませんでした。"


def is_no_data_error(error):
    """Return True only for a successful empty response, not a transport/provider exception."""
    return isinstance(error, str) and error.startswith(NO_DATA_ERROR_PREFIX)


def _exchange_holidays(calendar_name, start_year, end_year):
    """Build weekday closures from the pinned exchange_calendars session schedule.

    Only dates in the requested calendar's covered range are returned. If the
    package/calendar cannot supply a complete range, return no entries so the
    quality gate reports the uncovered years as unverified rather than guessing.
    """
    start = f"{start_year}-01-01"
    end = f"{end_year}-12-31"
    try:
        # The package defaults to a rolling ~20-year range. Request the
        # exact years explicitly; otherwise historical years can be outside
        # the default bounds and future years can be omitted silently.
        calendar = xcals.get_calendar(calendar_name, start=start, end=end)
        # The calendar factory already trims non-session boundary dates
        # (e.g. Jan 1) to first_session / last_session. sessions_in_range()
        # requires session labels and would reject those original boundaries.
        sessions = {
            pd.Timestamp(session).date()
            for session in calendar.sessions
        }
    except Exception as exc:
        # Keep missing years absent: callers will report gaps as unverified.
        _MARKET_CALENDAR_ERRORS[calendar_name] = f"{type(exc).__name__}: {str(exc)[:160]}"
        return {}
    if not sessions:
        _MARKET_CALENDAR_ERRORS[calendar_name] = "empty session schedule"
        return {}
    result = {}
    for year in range(start_year, end_year + 1):
        weekdays = pd.bdate_range(f"{year}-01-01", f"{year}-12-31")
        result[year] = frozenset(
            day.date() for day in weekdays if day.date() not in sessions
        )
    return result


# 2021–2025: pinned exchange_calendars session schedules (XTKS / XNYS).
# 2026–2027: manually maintained closure sets, retained unchanged for this PR.
# Saturdays/Sundays are excluded separately; early closes remain sessions.
_HISTORICAL_JP_HOLIDAYS = _exchange_holidays("XTKS", 2021, 2025)
_HISTORICAL_US_HOLIDAYS = _exchange_holidays("XNYS", 2021, 2025)

MARKET_HOLIDAYS = {
    "JP": {
        **_HISTORICAL_JP_HOLIDAYS,
        2026: frozenset(date.fromisoformat(x) for x in (
            "2026-01-01", "2026-01-02", "2026-01-12", "2026-02-11",
            "2026-02-23", "2026-03-20", "2026-04-29", "2026-05-03",
            "2026-05-04", "2026-05-05", "2026-05-06", "2026-07-20",
            "2026-08-11", "2026-09-21", "2026-09-22", "2026-09-23",
            "2026-10-12", "2026-11-03", "2026-11-23", "2026-12-31",
        )),
        2027: frozenset(date.fromisoformat(x) for x in (
            "2027-01-01", "2027-01-02", "2027-01-11", "2027-02-11",
            "2027-02-23", "2027-03-21", "2027-03-22", "2027-04-29",
            "2027-05-03", "2027-05-04", "2027-05-05", "2027-07-19",
            "2027-08-11", "2027-09-20", "2027-09-23", "2027-10-11",
            "2027-11-03", "2027-11-23", "2027-12-31",
        )),
    },
    "US": {
        **_HISTORICAL_US_HOLIDAYS,
        2026: frozenset(date.fromisoformat(x) for x in (
            "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03",
            "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07",
            "2026-11-26", "2026-12-25",
        )),
        2027: frozenset(date.fromisoformat(x) for x in (
            "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26",
            "2027-05-31", "2027-06-18", "2027-07-05", "2027-09-06",
            "2027-11-25", "2027-12-24",
        )),
    },
}
MARKET_CALENDAR_NAMES = {
    "JP": "JPX現物 / exchange_calendars XTKS（2021–2025）+ 手動確認（2026–2027）",
    "US": "exchange_calendars XNYS（2021–2025）+ 手動確認（2026–2027）",
}

# 区分ごとの最低データ本数（初期の運用基準。精度を保証する数字ではない）
MIN_BARS_SHORT = 30
MIN_BARS_MID = 80
MIN_BARS_LONG = 250

# スコア計算仕様の版数。スコアの条件を変える場合は必ず上げること。
# フォワード登録（forward.py）の記録に刻まれ、版数の異なる記録を
# 混ぜて評価しないための目印。定数の追加自体は条件を変えない。
SCORING_VERSION = 1

NEEDED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

# 初期銘柄の会社名（表示専用）。これ以外の銘柄は画面側でYahooから取得を試み、
# 取得できなければコードのみ表示する。分析ロジックには一切使わない。
KNOWN_NAMES = {
    "7203.T": "トヨタ自動車",
    "6758.T": "ソニーグループ",
    "8306.T": "三菱UFJフィナンシャル・グループ",
    "9984.T": "ソフトバンクグループ",
    "5401.T": "日本製鉄",
    "8766.T": "東京海上ホールディングス",
    "4689.T": "LINEヤフー",
    "3661.T": "エムアップホールディングス",
    "3556.T": "リネットジャパングループ",
    "5246.T": "ELEMENTS",
    "5955.T": "ワイズホールディングス",
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA",
    "SPY": "SPDR S&P 500 ETF",
}


def resolve_company_name(symbol, fetched_name=""):
    """表示用の会社名を決める。内蔵の対応表を優先し、次に取得した名前を使う。"""
    if symbol in KNOWN_NAMES:
        return KNOWN_NAMES[symbol]
    return fetched_name or ""


def display_label(symbol, name=""):
    """「7203.T トヨタ自動車」のような表示ラベルを作る。名前が無ければコードのみ。"""
    return f"{symbol} {name}" if name else symbol


def select_label(symbol, name=""):
    """選択欄用に「トヨタ自動車（7203.T）」のような表示を作る。名前が無ければコードのみ。"""
    return f"{name}（{symbol}）" if name else symbol


# 取得に失敗したとき、短い間隔を置いて1回だけ再試行するまでの待ち時間（秒）。
# 無料データの一時的な取得制限（レート制限）で、銘柄ごとに失敗と表示される
# ケースを減らすため。再試行しても取得できなければ、失敗として明示する。
FETCH_RETRY_WAIT_SECONDS = 3.0


def _download_history(symbol, period):
    """yf.download を再試行付きで呼ぶ。(df, last_error) を返す。

    通信エラーや空の結果の場合は、短い間隔を置いて1回だけ再試行する
    （一時的な取得制限への対策。再試行は最大で合計2回まで）。
    取得できた場合は (df, None)、例外が続いた場合は (None, 理由)。
    空の結果が続いた場合は (空のDataFrame, None) で、呼び出し側が扱う。
    """
    import time

    df = None
    last_error = None
    for attempt in range(2):
        last_error = None
        try:
            df = yf.download(
                symbol, period=period, auto_adjust=True, progress=False, threads=False
            )
        except Exception as exc:  # 通信エラー・取得制限など
            last_error = f"データ取得でエラーが発生しました（{type(exc).__name__}: {str(exc)[:120]}）"
            df = None
        if df is not None and not df.empty:
            break
        if attempt == 0:
            time.sleep(FETCH_RETRY_WAIT_SECONDS)
    return df, last_error


def _split_raw_clean(df, symbol=None):
    """取得直後データから (raw, clean, error) を作る。引数の df は変更しない。

    yfinance の MultiIndex は Price/Ticker の順序が一定とは限らない。
    OHLCV名を含むレベルを価格レベルとして特定し、symbol が指定されて
    いれば該当Ticker列だけを選ぶ。重複列を黙って分析に流さない。
    """
    try:
        work = df.copy()
        if isinstance(work.columns, pd.MultiIndex):
            levels = range(work.columns.nlevels)
            level_scores = {
                level: sum(
                    value in NEEDED_COLUMNS
                    for value in work.columns.get_level_values(level)
                )
                for level in levels
            }
            best_score = max(level_scores.values(), default=0)
            best_levels = [
                level for level, score in level_scores.items()
                if score == best_score and score > 0
            ]
            if len(best_levels) != 1:
                raise ValueError(
                    "価格列（OHLCV）を含むMultiIndexの階層を一意に特定できません"
                )
            price_level = best_levels[0]
            normalized = {}
            ticker_levels = [level for level in levels if level != price_level]
            if symbol and ticker_levels:
                wanted = str(symbol).strip().upper()
                symbol_found = any(
                    str(value).strip().upper() == wanted
                    for ticker_level in ticker_levels
                    for value in work.columns.get_level_values(ticker_level)
                )
                if not symbol_found:
                    raise ValueError(f"対象銘柄 {symbol} が取得データにありません")
            for field in NEEDED_COLUMNS:
                positions = [
                    pos for pos, column in enumerate(work.columns)
                    if column[price_level] == field
                ]
                if symbol and ticker_levels:
                    wanted = str(symbol).strip().upper()
                    matched = False
                    for ticker_level in ticker_levels:
                        matches = [
                            pos for pos in positions
                            if str(work.columns[pos][ticker_level]).strip().upper() == wanted
                        ]
                        if matches:
                            positions = matches
                            matched = True
                            break
                    if not matched:
                        # Never borrow a field from another ticker merely because
                        # the requested ticker's corresponding column is absent.
                        positions = []
                if len(positions) == 1:
                    normalized[field] = work.iloc[:, positions[0]]
                elif len(positions) > 1:
                    raise ValueError(
                        f"{field}列が複数銘柄分あり、対象銘柄 {symbol or '未指定'} を一意に選べません"
                    )
            raw = pd.DataFrame(normalized, index=work.index)
        else:
            present = [c for c in NEEDED_COLUMNS if c in work.columns]
            raw = work[present].copy()
            duplicates = [
                field for field in present
                if int((work.columns == field).sum()) > 1
            ]
            if duplicates:
                raise ValueError("取得データに重複した価格列があります: " + ", ".join(duplicates))
        present = [c for c in NEEDED_COLUMNS if c in raw.columns]
        raw = raw[present].copy()
        if len(present) < len(NEEDED_COLUMNS):
            return raw, pd.DataFrame(), "取得したデータに必要な列（始値・高値・安値・終値・出来高）がそろっていません。"
        clean = raw.dropna().copy()
        # Keep the legacy analysis rows unchanged while carrying the number of
        # rows omitted by dropna for read-only scan diagnostics.
        clean.attrs["rows_dropped_by_dropna"] = int(raw.isna().any(axis=1).sum())
        clean.attrs["raw_row_count"] = len(raw)
        clean.attrs["_quality_raw"] = raw.copy()
    except Exception as exc:
        return pd.DataFrame(), pd.DataFrame(), f"取得データの整形でエラーが発生しました（{type(exc).__name__}: {str(exc)[:120]}）"
    if clean.empty:
        return raw, clean, "取得したデータが空でした（欠損のみ）。"
    return raw, clean, None


def fetch_history_bundle(symbol, period="2y"):
    """株価の日足を、取得直後（raw）と分析用（clean）に分けて取得する。

    戻り値: (raw, clean, error_message)
    - 成功時は (raw, clean, None)。raw は欠損行を保持し、clean は
      従来の fetch_history() と同じ dropna() 済みデータ。
    - 取得失敗時は (空, 空, 理由)。
    - 必要列欠落、または欠損のみで clean が作れない場合は (raw, 空, 理由)。
      raw は品質診断に使えるため、呼び出し側で診断結果と分析不可を
      あわせて表示できる。
    例外は外に出さず、画面全体が止まらないようにする。
    """
    df, last_error = _download_history(symbol, period)
    if last_error is not None:
        return pd.DataFrame(), pd.DataFrame(), last_error
    if df is None or df.empty:
        return (
            pd.DataFrame(),
            pd.DataFrame(),
            NO_DATA_ERROR_PREFIX + "銘柄コードの誤り、または提供側でデータがない可能性があります。",
        )
    return _split_raw_clean(df, symbol=symbol)


def fetch_history(symbol, period="2y"):
    """株価の日足を取得する。

    戻り値: (DataFrame, error_message)
    成功時は (データ, None)、失敗時は (空のDataFrame, 理由の説明)。
    例外は外に出さず、画面全体が止まらないようにする。
    通信エラーや空の結果の場合は、短い間隔を置いて1回だけ再試行する
    （一時的な取得制限への対策。再試行は最大で合計2回まで）。
    """
    _, clean, error = fetch_history_bundle(symbol, period)
    if error is not None:
        # Keep metadata on an empty result too, so callers can explain when
        # every downloaded row was excluded by the existing dropna() step.
        return clean, error
    return clean, None


def add_indicators(df):
    """テクニカル指標を付ける。EMA200は200本そろうまで NaN（有効でない）とする。"""
    x = df.copy()
    x["EMA5"] = x["Close"].ewm(span=5, adjust=False).mean()
    x["EMA20"] = x["Close"].ewm(span=20, adjust=False).mean()
    x["EMA50"] = x["Close"].ewm(span=50, adjust=False).mean()
    # min_periods=200: 200本未満では EMA200 を出さない（育っていない値を判定に使わない）
    x["EMA200"] = x["Close"].ewm(span=200, adjust=False, min_periods=200).mean()
    delta = x["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    # RSIのゼロケースを明示する：
    # - 平均損失が0で平均上昇が正（上昇のみ）→ RSIは100
    # - 平均上昇が0で平均損失が正（下落のみ）→ RSIは0
    # - 値動きがまったくない（両方0）→ 勢いを判断できないため欠損（NaN）とし、
    #   スコアには反映しない（assess_short は NaN のときRSIを評価しない）
    rs = gain / loss.where(loss > 0)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.where(~((loss == 0) & (gain > 0)), 100.0)
    rsi = rsi.where(~((gain == 0) & (loss > 0)), 0.0)
    rsi = rsi.where(~((gain == 0) & (loss == 0)), np.nan)
    x["RSI14"] = rsi
    ema12 = x["Close"].ewm(span=12, adjust=False).mean()
    ema26 = x["Close"].ewm(span=26, adjust=False).mean()
    x["MACD"] = ema12 - ema26
    x["MACD_Signal"] = x["MACD"].ewm(span=9, adjust=False).mean()
    x["Return_1d_pct"] = x["Close"].pct_change() * 100
    x["Volatility20_pct"] = x["Return_1d_pct"].rolling(20).std()
    x["Volume_MA20"] = x["Volume"].rolling(20).mean()
    return x


def _return_pct(df, bars):
    """直近 bars 営業日の騰落率（%）。本数が足りなければ None。"""
    if len(df) <= bars:
        return None
    base = df["Close"].iloc[-bars - 1]
    last = df["Close"].iloc[-1]
    if base == 0 or pd.isna(base) or pd.isna(last):
        return None
    return (last / base - 1.0) * 100.0


def _label_from_score(score):
    if score >= 2:
        return "上向き条件が多い"
    if score <= -2:
        return "下向き条件が多い"
    return "混在・中立"


def _unavailable(horizon, needed, actual):
    return {
        "horizon": horizon,
        "available": False,
        "score": None,
        "label": "判定保留（データ不足）",
        "reasons": [f"{horizon}の判定には最低{needed}本のデータが必要です（現在{actual}本）。"],
        "warnings": [],
    }


def assess_short(df):
    """短期：EMA5とEMA20の位置関係、直近5営業日の値動き、RSI14の勢い。"""
    horizon = "短期"
    if len(df) < MIN_BARS_SHORT:
        return _unavailable(horizon, MIN_BARS_SHORT, len(df))
    last = df.iloc[-1]
    score = 0
    reasons = []
    warnings = []

    if last["EMA5"] > last["EMA20"]:
        score += 1
        reasons.append("EMA5がEMA20より上（短期の勢いは上向き）")
    elif last["EMA5"] < last["EMA20"]:
        score -= 1
        reasons.append("EMA5がEMA20より下（短期の勢いは下向き）")
    else:
        reasons.append("EMA5とEMA20がほぼ同じ水準")

    r5 = _return_pct(df, 5)
    if r5 is not None:
        if r5 > 1.0:
            score += 1
            reasons.append(f"直近5営業日で {r5:+.1f}% 上昇")
        elif r5 < -1.0:
            score -= 1
            reasons.append(f"直近5営業日で {r5:+.1f}% 下落")
        else:
            reasons.append(f"直近5営業日は {r5:+.1f}% と小動き")

    rsi = last["RSI14"]
    if pd.notna(rsi):
        if 50 <= rsi <= 70:
            score += 1
            reasons.append(f"RSI14は {rsi:.0f}（上昇モメンタムの範囲）")
        elif rsi > 75:
            score -= 1
            reasons.append(f"RSI14は {rsi:.0f}（高水準）")
            warnings.append("RSIが高く、買われ過ぎによる反落の可能性があります。")
        elif rsi > 70:
            reasons.append(f"RSI14は {rsi:.0f}（やや高め）")
            warnings.append("RSIが70を超えています。過熱に注意してください。")
        elif rsi < 30:
            reasons.append(f"RSI14は {rsi:.0f}（低水準）")
            warnings.append("RSIが低く売られ過ぎの水準です。ただし反発を保証するものではありません。")
        else:
            reasons.append(f"RSI14は {rsi:.0f}（中立〜弱め）")

    return {
        "horizon": horizon, "available": True, "score": score,
        "label": _label_from_score(score), "reasons": reasons, "warnings": warnings,
    }


def assess_mid(df):
    """中期：EMA20とEMA50の位置関係、株価とEMA20、直近20・60営業日の値動き。"""
    horizon = "中期"
    if len(df) < MIN_BARS_MID:
        return _unavailable(horizon, MIN_BARS_MID, len(df))
    last = df.iloc[-1]
    score = 0
    reasons = []
    warnings = []

    trend_up = last["EMA20"] > last["EMA50"]
    if trend_up:
        score += 1
        reasons.append("EMA20がEMA50より上（中期トレンドは上向き）")
    elif last["EMA20"] < last["EMA50"]:
        score -= 1
        reasons.append("EMA20がEMA50より下（中期トレンドは下向き）")
    else:
        reasons.append("EMA20とEMA50がほぼ同じ水準")

    if last["Close"] > last["EMA20"]:
        score += 1
        reasons.append("終値がEMA20より上")
    elif last["Close"] < last["EMA20"]:
        score -= 1
        reasons.append("終値がEMA20より下")
    else:
        reasons.append("終値がEMA20とほぼ同じ水準")

    r20 = _return_pct(df, 20)
    if r20 is not None:
        if r20 > 2.0:
            score += 1
            reasons.append(f"直近20営業日で {r20:+.1f}% 上昇")
        elif r20 < -2.0:
            score -= 1
            reasons.append(f"直近20営業日で {r20:+.1f}% 下落")
        else:
            reasons.append(f"直近20営業日は {r20:+.1f}%")

    r60 = _return_pct(df, 60)
    if r60 is not None:
        if r60 > 3.0:
            score += 1
            reasons.append(f"直近60営業日で {r60:+.1f}% 上昇")
        elif r60 < -3.0:
            score -= 1
            reasons.append(f"直近60営業日で {r60:+.1f}% 下落")
        else:
            reasons.append(f"直近60営業日は {r60:+.1f}%")

    # 押し目・戻りの参考情報（スコアには入れない）
    r5 = _return_pct(df, 5)
    if r5 is not None:
        if trend_up and r5 < -1.0:
            reasons.append("参考：中期トレンドは上向きですが直近5日は下げており、押し目の可能性があります（断定ではありません）")
        elif not trend_up and last["EMA20"] < last["EMA50"] and r5 > 1.0:
            reasons.append("参考：中期トレンドは下向きですが直近5日は戻しており、戻りの可能性があります（断定ではありません）")

    return {
        "horizon": horizon, "available": True, "score": score,
        "label": _label_from_score(score), "reasons": reasons, "warnings": warnings,
    }


def assess_long(df):
    """長期：EMA50とEMA200の位置関係、株価とEMA200、直近60・120営業日の値動き。

    日足250本以上があり、EMA200が有効な値（NaNでない）場合のみ判定する。
    """
    horizon = "長期"
    if len(df) < MIN_BARS_LONG:
        result = _unavailable(horizon, MIN_BARS_LONG, len(df))
        result["label"] = "データ不足のため長期判定不可"
        return result
    last = df.iloc[-1]
    if pd.isna(last["EMA200"]):
        return {
            "horizon": horizon, "available": False, "score": None,
            "label": "データ不足のため長期判定不可",
            "reasons": ["EMA200の計算に必要な履歴（200本以上）がそろっていません。"],
            "warnings": [],
        }
    score = 0
    reasons = []
    warnings = []

    if last["EMA50"] > last["EMA200"]:
        score += 1
        reasons.append("EMA50がEMA200より上（長期トレンドは上向き）")
    elif last["EMA50"] < last["EMA200"]:
        score -= 1
        reasons.append("EMA50がEMA200より下（長期トレンドは下向き）")
    else:
        reasons.append("EMA50とEMA200がほぼ同じ水準")

    if last["Close"] > last["EMA200"]:
        score += 1
        reasons.append("終値がEMA200より上")
    elif last["Close"] < last["EMA200"]:
        score -= 1
        reasons.append("終値がEMA200より下")

    r60 = _return_pct(df, 60)
    if r60 is not None:
        if r60 > 3.0:
            score += 1
            reasons.append(f"直近60営業日で {r60:+.1f}% 上昇")
        elif r60 < -3.0:
            score -= 1
            reasons.append(f"直近60営業日で {r60:+.1f}% 下落")
        else:
            reasons.append(f"直近60営業日は {r60:+.1f}%")

    r120 = _return_pct(df, 120)
    if r120 is not None:
        if r120 > 5.0:
            score += 1
            reasons.append(f"直近120営業日で {r120:+.1f}% 上昇")
        elif r120 < -5.0:
            score -= 1
            reasons.append(f"直近120営業日で {r120:+.1f}% 下落")
        else:
            reasons.append(f"直近120営業日は {r120:+.1f}%")

    label = _label_from_score(score)
    if score >= 2:
        label = "長期トレンドは上向き（条件一致が多い）"
    elif score <= -2:
        label = "長期トレンドは下向き（条件一致が多い）"
    return {
        "horizon": horizon, "available": True, "score": score,
        "label": label, "reasons": reasons, "warnings": warnings,
    }


def assess_all(df):
    """短期・中期・長期の評価をまとめて返す。"""
    return {
        "短期": assess_short(df),
        "中期": assess_mid(df),
        "長期": assess_long(df),
    }


def market_of(symbol):
    """銘柄コードから市場を推定する（.T は日本、それ以外は米国として扱う）。"""
    return "JP" if str(symbol).upper().endswith(".T") else "US"


def market_today(symbol, now_utc=None):
    """市場の現地タイムゾーンでの「今日」の日付を返す。

    実行環境の日付（サーバーのタイムゾーン）ではなく、市場の日付で数える。
    日本株は Asia/Tokyo、米国株は America/New_York を使う。
    now_utc を渡すと、その時刻（UTC）から市場日付を求める（テスト用）。
    """
    tz = MARKET_TIMEZONES[market_of(symbol)]
    if now_utc is None:
        return datetime.now(tz).date()
    # now_utc はUTC基準の入力契約。naive datetime の astimezone() は
    # 実行環境のローカルTZに依存するため、UTCを明示してから変換する。
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    else:
        now_utc = now_utc.astimezone(timezone.utc)
    return now_utc.astimezone(tz).date()


def _business_days_elapsed(market, last_date, today):
    """登録済みの公式休業日を使い、最終データ日後の営業日数を数える。

    対象年のカレンダーが一つでも未登録なら None を返し、推測しない。
    today は市場現地日付。today 当日の取引日も経過営業日に含める。
    """
    calendars = MARKET_HOLIDAYS.get(market, {})
    years = range(last_date.year, today.year + 1)
    if any(year not in calendars for year in years):
        return None
    holidays = set().union(*(calendars[year] for year in years))
    count = 0
    current = last_date + timedelta(days=1)
    while current <= today:
        if current.weekday() < 5 and current not in holidays:
            count += 1
        current += timedelta(days=1)
    return count


def freshness_status_label(status):
    """Return a concise display label for the existing freshness status.

    Presentation only: this does not change freshness classification, scoring,
    or ranking eligibility.
    """
    return {
        "fresh": "取得成功",
        "check": "間隔確認",
        "stale": "鮮度注意",
        "no_data": "データなし",
    }.get(status, "鮮度不明")


def freshness_check(df, symbol, today=None):
    """データの新しさを市場営業日ベースで暫定判定する。

    日付indexの欠損・重複・逆順・未来日付は、鮮度判定不能として stale にする。
    これらのデータはスキャンランキングへ入れない。価格・スコア計算は変更しない。
    """
    if df is None or df.empty:
        return {
            "status": "no_data", "last_date": None, "rows": 0,
            "age_days": None, "age_trading_days": None,
            "message": "データがありません。",
            "note": "データがないため新旧判定はできません。",
        }
    if today is None:
        today = market_today(symbol)

    index = df.index
    if not isinstance(index, pd.DatetimeIndex):
        return {
            "status": "stale", "last_date": None, "rows": len(df),
            "age_days": None, "age_trading_days": None,
            "message": "日付indexを日時として確認できないため、ランキング対象外にしました。",
            "note": "日付indexの形式が不正または未対応です。",
        }
    if index.hasnans:
        return {
            "status": "stale", "last_date": None, "rows": len(df),
            "age_days": None, "age_trading_days": None,
            "message": "日付indexに解釈できない日付（NaT）があるため、ランキング対象外にしました。",
            "note": "日付indexの欠損は鮮度判定を妨げます。",
        }
    if index.has_duplicates:
        return {
            "status": "stale", "last_date": index[-1].date(), "rows": len(df),
            "age_days": None, "age_trading_days": None,
            "message": "日付indexに重複日があるため、ランキング対象外にしました。",
            "note": "同一日の重複データは鮮度判定を妨げます。",
        }
    if not index.is_monotonic_increasing:
        return {
            "status": "stale", "last_date": index[-1].date(), "rows": len(df),
            "age_days": None, "age_trading_days": None,
            "message": "日付indexが古い順に並んでいないため、ランキング対象外にしました。",
            "note": "日付indexの順序が不正です。元データを確認してください。",
        }

    last_date = index[-1].date()
    age = (today - last_date).days
    if age < 0:
        return {
            "status": "stale", "last_date": last_date, "rows": len(df),
            "age_days": age, "age_trading_days": None,
            "message": f"データ最終日 {last_date} が市場現地日付 {today} より未来です。未来日付を含むためランキング対象外にしました。",
            "note": "未来日付のデータは鮮度を確認できません。データ提供元・時刻変換を確認してください。",
        }

    market = market_of(symbol)
    trading_age = _business_days_elapsed(market, last_date, today)
    if trading_age is None:
        note = (
            "対象年の公式休業日カレンダーが未登録のため、暦日による"
            "保守的な暫定判定に戻しています。営業日カレンダーではなく、従来の暦日基準をそのまま適用しています。"
        )
        if age <= 1:
            status = "fresh"
            message = f"データ最終日は {last_date} です（本日から{age}暦日前）。"
        elif age <= 3:
            status = "check"
            message = f"データ最終日は {last_date} です（本日から{age}暦日前）。間隔を確認してください。"
        else:
            status = "stale"
            message = (
                f"データ最終日は {last_date} で、本日から{age}暦日経っています。"
                "データが古い可能性があります。このデータによる分析は慎重に扱ってください。"
            )
    else:
        note = (
            f"{MARKET_CALENDAR_NAMES[market]}の登録済み休業日カレンダーを使った"
            "営業日ベースの暫定判定です。臨時休場・未公表変更は自動反映されません。"
        )
        if trading_age > 3:
            status = "stale"
            message = (
                f"データ最終日は {last_date} です（{age}暦日・{trading_age}営業日経過）。"
                "市場営業日ベースでも間隔が長く、データが古い可能性があります。"
                "このデータによる分析は慎重に扱ってください。"
            )
        elif age <= 1:
            status = "fresh"
            message = f"データ最終日は {last_date} です（{age}暦日・{trading_age}営業日経過）。"
        else:
            status = "check"
            message = (
                f"データ最終日は {last_date} です（{age}暦日・{trading_age}営業日経過）。"
                "週末・祝日を挟んだ可能性があります。"
            )
    return {
        "status": status, "last_date": last_date, "rows": len(df),
        "age_days": age, "age_trading_days": trading_age,
        "message": message, "note": note,
    }
