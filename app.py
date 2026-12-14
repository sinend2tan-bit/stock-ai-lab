import hashlib
import io
import zipfile
from datetime import datetime

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

import analysis
import analysis_quality
import budget
import risk_calculator
import data_quality
import forward
import scan
import scoring_v2
import verify

st.set_page_config(page_title="Stock AI Lab", page_icon="📈", layout="wide")

st.title("Stock AI Lab | 株式分析・検証ツール")
st.caption("日本株・米国株 / 短期・中期・長期の比較 / 自動発注なし")

st.markdown(
    "**このツールについて**：入力した資金の範囲で買える日本の株式を、"
    "決まった条件で絞り込み、監視する候補を示すための道具です。"
    "個別の銘柄の分析や、過去のデータでの検証もできます。"
    "表示されるスコアは条件への一致度で、値上がりの予測ではありません"
    "（まだ検証されていません）。このツールから株の注文は行いません。"
)

st.warning(
    "試作版です。投資の助言や利益の予測をするものではありません"
    "（詳しい注意は「使い方・注意」タブにあります）。"
)

DEFAULT_US = "AAPL, MSFT, NVDA, SPY"
WATCHLIST_JP = "5401.T, 3661.T, 5246.T, 5955.T"
PRESETS_JP = {
    "監視銘柄": WATCHLIST_JP,
}


def _apply_symbols_preset(preset_text, market):
    """プリセットボタン用コールバック。銘柄コード欄の内容を置き換える。"""
    st.session_state[f"symbols_text_{market}"] = preset_text


# スキャン表の既定表示列（全列はチェックボックスで切り替える）
SCAN_MAIN_COLUMNS = [
    "順位", "コード", "会社名", "中期スコア", "中期ラベル", "終値",
    budget.COLUMN_UNIT_COST, budget.COLUMN_WITHIN, "データ最終日",
]
SCAN_EXCLUDED_COLUMNS = ["コード", "会社名", "終値", "データ最終日", "警告・理由"]


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_company_name(symbol):
    """会社名を表示専用に取得する（1日キャッシュ）。失敗したら空文字を返し、
    コードのみの表示に切り替える。分析には使わない。"""
    try:
        import yfinance as yf

        info = yf.Ticker(symbol).info
        if isinstance(info, dict):
            return info.get("shortName") or info.get("longName") or ""
    except Exception:
        pass
    return ""


def company_name(symbol):
    """会社名を返す。初期銘柄は内蔵の対応表を使い、余計な通信をしない。"""
    name = analysis.resolve_company_name(symbol)
    if name:
        return name
    return analysis.resolve_company_name(symbol, fetch_company_name(symbol))

def _save_risk_inputs_before_market_change():
    """市場切替前に、現在市場のリスク入力を非ウィジェット状態へ退避する。"""
    previous_market = st.session_state.get("_risk_active_market", "JP")
    for field in ("capital", "amount", "percent", "entry", "stop"):
        widget_key = f"risk_{field}_input_{previous_market}"
        if widget_key in st.session_state:
            st.session_state[f"_risk_saved_{widget_key}"] = st.session_state[widget_key]
    mode_key = f"risk_mode_choice_{previous_market}"
    if mode_key in st.session_state:
        st.session_state[f"_risk_saved_{mode_key}"] = st.session_state[mode_key]

    selected_market = st.session_state.get("market_selector", "日本株")
    st.session_state["_risk_active_market"] = (
        "JP" if selected_market == "日本株" else "US"
    )


def _apply_pending_detail_symbol():
    """スキャン表で選んだ銘柄を、サイドバーの分析対象へ反映する。

    ウィジェット生成後にその状態は変えられないため、選択は一度 pending
    として積み、次の実行のサイドバー生成前にここで適用する。
    スキャンは日本株専用なので、反映先は日本株の設定にする。
    """
    pending = st.session_state.pop("pending_detail_symbol", None)
    if not pending:
        return
    text_key = "symbols_text_日本株"
    current = st.session_state.get(text_key, WATCHLIST_JP)
    codes = [s.strip().upper() for s in current.split(",") if s.strip()]
    if pending not in codes:
        codes.append(pending)
        st.session_state[text_key] = ", ".join(codes)
    st.session_state["selected_symbol_日本株"] = pending


_apply_pending_detail_symbol()

with st.sidebar:
    st.header("設定")
    budget_jpy = st.number_input(
        "運用資金（円）",
        min_value=0,
        value=100_000,
        step=1_000,
        key="budget_jpy",
        help=(
            "スキャン表の「予算内」表示と、画面上の要約に使う金額です。"
            "この画面を開いている間だけ有効で、アプリを再起動すると"
            "初期値（10万円）に戻ります。証券口座とは連動しません。"
        ),
    )
    market = st.selectbox(
        "市場", ["日本株", "米国株"], key="market_selector",
        on_change=_save_risk_inputs_before_market_change,
    )
    default_symbols = WATCHLIST_JP if market == "日本株" else DEFAULT_US
    if market == "日本株":
        st.caption("銘柄プリセット（押すと銘柄コード欄が置き換わります）")
        preset_cols = st.columns(len(PRESETS_JP))
        for col, (label, preset_text) in zip(preset_cols, PRESETS_JP.items()):
            col.button(
                label, key=f"preset_sidebar_{label}",
                on_click=_apply_symbols_preset, args=(preset_text, market),
            )
    symbols_key = f"symbols_text_{market}"
    if symbols_key not in st.session_state:
        # 初期値は Session State に入れておく（プリセットやスキャン連動で
        # APIから値を差し替えるため、value= との併用警告を避ける）。
        st.session_state[symbols_key] = default_symbols
    symbols_text = st.text_area(
        "銘柄コード（カンマ区切り）",
        key=symbols_key,
        help="日本株は例：7203.T、米国株は例：AAPL。銘柄コードはご自身でも確認してください。",
    )
    sidebar_symbols = list(dict.fromkeys(
        [s.strip().upper() for s in symbols_text.split(",") if s.strip()]
    ))
    if sidebar_symbols:
        selected_symbol = st.selectbox(
            "詳しく分析する銘柄",
            sidebar_symbols,
            key=f"selected_symbol_{market}",
            format_func=lambda s: analysis.select_label(s, company_name(s)),
        )
    else:
        selected_symbol = ""
        st.caption("詳しく分析する銘柄は、銘柄コードを入力すると選べます。")
    period = st.selectbox(
        "取得期間", ["2y", "1y", "5y"], index=0,
        help="「個別分析」タブで使うデータの期間です。長期の分析には2年分（2y）が必要です（日足250本以上）。",
    )
    st.caption("この期間は「個別分析」タブだけの設定です。「スキャン」タブは常に2年分で固定です。")
    refresh = st.button("データを取得・更新", type="primary")
    st.caption("無料データ取得は制限・仕様変更により動かない場合があります。")

symbols = list(dict.fromkeys([s.strip().upper() for s in symbols_text.split(",") if s.strip()]))


@st.cache_data(ttl=900, show_spinner=False)
def get_history(symbol, period):
    """取得結果（データとエラー）を15分キャッシュする。更新ボタンで消去できる。"""
    return analysis.fetch_history(symbol, period)


@st.cache_data(ttl=900, show_spinner=False)
def get_history_bundle(symbol, period):
    """取得直後データ（raw）と分析用データ（clean）を15分キャッシュする。

    個別分析タブ専用。raw は品質診断、clean は指標計算・チャート・スコアに使う。
    1銘柄・1期間あたりの外部データ取得は、この1回だけにする。
    """
    return analysis.fetch_history_bundle(symbol, period)


def fetch_verification_history(symbol):
    """Return raw OHLCV for verification so missing rows remain observable."""
    raw, _clean, error = analysis.fetch_history_bundle(symbol, verify.FETCH_PERIOD)
    return raw, error


if refresh:
    # 更新で消すのは価格データのキャッシュだけに絞る
    # （会社名の表示用キャッシュは再取得不要なので残す）。
    get_history.clear()
    get_history_bundle.clear()


def show_freshness(df, symbol):
    """データの最終日・本数・新旧の暫定判定を表示する。古い場合は目立つ警告にする。"""
    fresh = analysis.freshness_check(df, symbol)
    st.write(f"データ最終日：{fresh['last_date']} / 取得本数：{fresh['rows']}本")
    if fresh["status"] == "stale":
        st.error("注意：" + fresh["message"])
    elif fresh["status"] == "check":
        st.warning(fresh["message"])
    else:
        st.success(fresh["message"])
    st.caption(fresh["note"])
    return fresh


# 診断詳細の表示名（data_quality の項目キーに対応する読みやすい表記）
_PRICE_ISSUE_LABELS = {
    "non_finite": "価格の非有限値（NaN・inf）",
    "non_positive": "価格が0以下",
    "high_below_open_close": "高値が始値・終値より低い",
    "low_above_open_close": "安値が始値・終値より高い",
    "high_below_low": "高値が安値より低い",
}
_VOLUME_ISSUE_LABELS = {
    "zero": "出来高ゼロ（警告候補）",
    "negative": "出来高の負値",
    "non_finite": "出来高の非有限値（NaN・inf）",
}


def show_data_quality(raw, symbol):
    """取得直後データ（raw）の品質診断を表示し、スコア公開可否にも使う。

    blocking理由がある場合、または診断不能の場合はスコア・ランキングを
    保留する。warning-onlyの項目はスコア式を変更しない。価格データの
    自動補正は行わない。日付間隔は休場等の可能性があるため「要確認」とし、
    異常とは断定しない。
    """
    st.markdown("**データ品質診断（取得直後データ）**")
    quality_note = (
        "診断は売買シグナルではありません。価格データの自動補正は行いません。"
        "blocking理由がある場合や診断不能の場合は、スコア・ランキングを保留します。"
        "警告のみの場合はスコア式を変更しません。診断で問題がなくても、"
        "データの正確性を保証するものではありません。"
    )
    quality_report, blocking_reasons, diagnostic_error = analysis_quality.assess(
        raw, symbol
    )
    if diagnostic_error:
        st.warning(
            "品質診断を実施できませんでした（診断不能："
            f"{diagnostic_error}）。診断不能のためスコア判定は保留します。"
        )
        return None, ["品質診断不能"]
    report = quality_report.to_dict()
    # Diagnose the normalized report, not the raw column index: yfinance may
    # return a one-ticker MultiIndex even after the data is logically single-symbol.
    if "Volume" in report["missing_columns"]:
        st.warning(
            "出来高列が欠落しています。現在の条件スコアはOHLC価格ベースのため、"
            "価格分析は継続します。出来高に関する診断は利用できません。"
        )
    if blocking_reasons:
        st.error("品質上の問題があるため、このデータのスコア判定は保留します。")
        for reason in blocking_reasons:
            st.write(f"• {reason}")
    summary_line = (
        f"取得本数：{report['row_count']}本 / "
        f"欠損行（dropna除外候補）：{report['rows_dropped_by_dropna']}行 / "
        f"異常候補：{report['anomaly_count']}件 / "
        f"警告候補：{report['warning_count']}件 / "
        f"日付間隔の要確認：{report['review_count']}件 / "
        f"休場日カレンダー不足で判定不能：{report['unverified_gap_count']}件"
    )
    is_clean = (
        not blocking_reasons
        and report["anomaly_count"] == 0
        and report["warning_count"] == 0
        and report["review_count"] == 0
        and report["unverified_gap_count"] == 0
        and not report["missing_columns"]
    )
    if is_clean:
        # 正常時は1行だけにし、説明と数値の内訳は折りたたみ側に寄せる。
        st.success("異常候補・警告候補・要確認はありませんでした。")
    else:
        st.write(summary_line)
        if report["anomaly_count"] > 0:
            st.warning(
                f"異常候補が {report['anomaly_count']} 件あります。"
                "詳細を確認し、このデータによる分析は慎重に扱ってください。"
            )
        elif (
            report["warning_count"] > 0
            or report["review_count"] > 0
            or report["unverified_gap_count"] > 0
        ):
            st.info(
                "異常候補はありませんが、警告候補・要確認・カレンダー不足による判定不能があります。"
                "詳細を確認してください。"
            )
    with st.expander("診断の詳細"):
        st.caption(quality_note)
        if is_clean:
            st.write(summary_line)
        if report["missing_columns"]:
            st.write("• 必須列の欠落：" + "、".join(report["missing_columns"]))
        if report["nat_count"]:
            st.write(f"• 日付として解釈できない行：{report['nat_count']}件")
        for dup in report["duplicate_dates"]:
            st.write(f"• 重複日付：{dup['date']}（{dup['count']}行）")
        for item in report["out_of_order"]:
            st.write(
                f"• 日付順序違反：{item['date']}（直前の有効日付 {item['previous_date']} より前）"
            )
        for item in report["future_dates"]:
            st.write(f"• 未来日付：{item['date']}")
        for kind, label in _PRICE_ISSUE_LABELS.items():
            for item in report["price_issues"].get(kind, []):
                st.write(f"• 価格の整合性（{label}）：{item['date']} {item['column']} {item['detail']}")
        for kind, label in _VOLUME_ISSUE_LABELS.items():
            for item in report["volume_issues"].get(kind, []):
                st.write(f"• 出来高（{label}）：{item['date']} {item['detail']}")
        missing_cols = [
            f"{col} {count}件"
            for col, count in report["missing_per_column"].items()
            if count
        ]
        if missing_cols:
            st.write("• 列ごとの欠損：" + "、".join(missing_cols))
        for run in report["consecutive_missing_runs"]:
            st.write(
                f"• 欠損の連続：{run['start_row']}行目から{run['length']}行"
            )
        if report["last_row_missing"]:
            st.write("• 最新行に欠損があります")
        for gap in report["review_gaps"]:
            st.write(
                f"• 日付間隔の要確認：{gap['from_date']} → {gap['to_date']}"
                f"（市場営業日 {gap['skipped_trading_days']} 日分）。"
                "公式カレンダー上、営業日データが欠けている可能性があります。"
            )
        for gap in report["unverified_gaps"]:
            years = "、".join(str(year) for year in gap["calendar_years_missing"])
            st.write(
                f"• 日付間隔は判定不能：{gap['from_date']} → {gap['to_date']}。"
                f"休場日カレンダー未登録年（{years}）を含むため、営業日欠損とは判定していません。"
            )
        if (
            report["anomaly_count"] == 0
            and report["warning_count"] == 0
            and report["review_count"] == 0
            and report["unverified_gap_count"] == 0
            and not report["missing_columns"]
        ):
            st.write("詳細に表示する項目はありません。")
    return quality_report, blocking_reasons


def _regime_at(indicators, base_date):
    """基準日時点の指数の地合いを返す（V1・V2比較の採用ゲート用）。

    判定（固定）：基準日に終値がEMA200以上かつ直近60営業日の騰落が
    0%以上なら「上昇相場」、それ以外は「非上昇相場」。
    EMA200がまだ無い、または基準日の行が無い場合は None（未判定）。
    """
    if indicators is None or indicators.empty or not base_date:
        return None
    dates = [d.date().isoformat() for d in indicators.index]
    if base_date not in dates:
        return None
    pos = dates.index(base_date)
    if pos < 60:
        return None
    row = indicators.iloc[pos]
    ema200 = row.get("EMA200")
    close = row.get("Close")
    if ema200 is None or pd.isna(ema200) or close is None or pd.isna(close):
        return None
    past_close = indicators["Close"].iloc[pos - 60]
    if past_close is None or pd.isna(past_close) or float(past_close) == 0:
        return None
    ret60 = (float(close) / float(past_close) - 1.0) * 100.0
    return "上昇相場" if (float(close) >= float(ema200) and ret60 >= 0) else "非上昇相場"


def _format_gate_actual(actual):
    """採用ゲート表の「実績」表示用。未評価のタプル (None, None) を「－」にする。

    的中率の項目は (V1, V2)・(V1, V2, 常時上昇) のタプルで返る。評価済みが
    まだ無いと要素がすべて None になり、表に "(None, None)" と出てしまう
    ため、その場合だけ「－」に置き換える。数値が入っている場合は表示を
    変えない。forward.py の計算値は変えない（表示だけの修正）。
    """
    if isinstance(actual, tuple) and all(v is None for v in actual):
        return "－"
    return actual


def _scan_rows_from_csv(data_bytes):
    """保存したスキャン結果CSV（scan.scan_to_csv の出力）を読み戻す。

    形式が違う場合は None を返す（呼び出し側は記録を変更しない）。
    復元した結果には取得時のデータフレームが残っていないため、
    フォワード登録時の V2 計算は既存の再取得フォールバックで処理される。
    """
    try:
        frame = pd.read_csv(io.BytesIO(data_bytes), encoding="utf-8-sig", dtype=str)
    except Exception:
        return None
    if not set(scan.SCAN_COLUMNS).issubset(frame.columns):
        return None
    frame = frame.fillna("")
    int_cols = {"順位", "中期スコア", "短期スコア", "長期スコア", "本数"}
    ranked, excluded = [], []
    for record in frame.to_dict("records"):
        row = {}
        for col in scan.SCAN_COLUMNS:
            value = record[col]
            if col in int_cols:
                try:
                    row[col] = int(float(value)) if value != "" else None
                except (TypeError, ValueError):
                    row[col] = None
            elif col == "終値":
                try:
                    row[col] = float(value) if value != "" else None
                except (TypeError, ValueError):
                    row[col] = None
            else:
                row[col] = value
        (ranked if row["区分"] == "ランキング" else excluded).append(row)
    if not ranked and not excluded:
        return None
    run_at = ranked[0]["取得日時"] if ranked else excluded[0]["取得日時"]
    meta = {
        "実行日時": run_at,
        "対象銘柄数": len(ranked) + len(excluded),
        "ランキング件数": len(ranked),
        "参考外件数": len(excluded),
        "取得期間": "保存CSVから復元",
    }
    return ranked, excluded, meta


# 画面冒頭の要約表示。新しいデータ取得は行わず、既存の状態だけから作る。
# 未実行のものは「0」と偽らず、「未実行／―」と表示する。
st.markdown("#### 現在の状態")
# iPad縦画面でも読みやすいよう、概要カードは2列×2行に分ける。
_summary_row1 = st.columns(2)
_summary_row2 = st.columns(2)
_summary_cols = _summary_row1 + _summary_row2
_summary_meta = st.session_state.get("scan_meta")
_summary_ranked = st.session_state.get("scan_ranked") or []
if _summary_meta:
    _summary_cols[0].metric(
        "スキャン最終実行",
        str(_summary_meta.get("実行日時", "―")),
        help=f"ランキング {_summary_meta.get('ランキング件数', 0)} 件",
    )
else:
    _summary_cols[0].metric("スキャン最終実行", "未実行")
if _summary_ranked:
    _summary_cols[1].metric(
        "予算内で買える銘柄",
        f"{budget.count_within_budget(_summary_ranked, budget_jpy)} 件",
        help="最新のスキャンのランキングのうち、1単元が運用資金以下の件数です。",
    )
else:
    _summary_cols[1].metric("予算内で買える銘柄", "―")
_summary_cols[2].metric(
    "フォワード登録", f"{len(st.session_state.get('fwd_records') or [])} 件"
)
_summary_cols[3].metric(
    "検証記録", f"{len(st.session_state.get('verify_records') or [])} 件"
)
st.caption(
    "次に見るもの：下の「スキャン」タブで候補を確認し、"
    "気になる銘柄は「個別分析」タブで詳しく見ます。"
)

tab_scan, tab_overview, tab_detail, tab_journal, tab_verify, tab_notes = st.tabs(
    ["スキャン", "銘柄一覧", "個別分析", "仮想売買メモ", "検証", "使い方・注意"]
)

with tab_overview:
    st.subheader("ウォッチリスト")
    st.write("入力した銘柄を一覧で比べる画面です。評価は条件への一致度で、当たる確率ではありません。条件がそろわない銘柄は「中立」または「判定保留」と表示されます。")
    if market == "日本株":
        st.caption("銘柄プリセット（サイドバーの銘柄コード欄にも反映されます）")
        preset_cols = st.columns(len(PRESETS_JP))
        for col, (label, preset_text) in zip(preset_cols, PRESETS_JP.items()):
            col.button(
                label, key=f"preset_main_{label}",
                on_click=_apply_symbols_preset, args=(preset_text, market),
            )
    if not symbols:
        st.info("左側で銘柄コードを入力してください。")
    else:
        rows = []
        progress = st.progress(0)
        status = st.empty()
        for i, sym in enumerate(symbols):
            status.write(f"取得中：{sym}")
            raw_hist, clean_hist, err = get_history_bundle(sym, period)
            indicator_input = analysis_quality.scoring_frame(raw_hist)
            if raw_hist is None or raw_hist.empty or indicator_input.empty:
                if raw_hist is not None and raw_hist.empty and analysis.is_no_data_error(err):
                    state = analysis.freshness_status_label("no_data")
                elif raw_hist is not None and not raw_hist.empty:
                    state = "品質保留"
                else:
                    state = "取得失敗"
                rows.append({
                    "銘柄": sym, "会社名": company_name(sym),
                    "状態": state,
                    "終値": None, "データ最終日": None, "本数": 0,
                    "短期": "判定保留（データ品質）", "中期": "判定保留（データ品質）",
                    "長期": "判定保留（データ品質）",
                    "備考": err or "有効なOHLC価格行がありません",
                })
            else:
                quality_report, quality_blocks, quality_error = analysis_quality.assess(
                    raw_hist, sym
                )
                df = analysis.add_indicators(indicator_input)
                note = ""
                if "Volume" not in raw_hist.columns:
                    note = "出来高列なし（価格ベース判定は継続、出来高診断は利用不可）"
                if quality_error:
                    quality_blocks = [f"品質診断不能：{quality_error}"]
                if df.empty:
                    quality_blocks = list(quality_blocks or [])
                    quality_blocks.append("有効なOHLC価格行がありません")
                    fresh = {"status": "check", "last_date": None, "rows": 0}
                else:
                    fresh = analysis.freshness_check(df, sym)
                if quality_blocks or df.empty:
                    state = "品質保留"
                    note = (note + " / " if note else "") + " / ".join(quality_blocks)
                    labels = {h: "判定保留（データ品質）" for h in ["短期", "中期", "長期"]}
                else:
                    state = analysis.freshness_status_label(fresh["status"])
                    results = analysis.assess_all(df)
                    labels = {
                        "短期": results["短期"]["label"] if results["短期"]["available"] else "判定保留",
                        "中期": results["中期"]["label"] if results["中期"]["available"] else "判定保留",
                        "長期": results["長期"]["label"] if results["長期"]["available"] else "判定不可",
                    }
                if fresh["status"] == "stale":
                    note = (note + " / " if note else "") + "データが古い可能性あり"
                elif fresh["status"] == "check":
                    note = (note + " / " if note else "") + "最終日から間隔あり"
                rows.append({
                    "銘柄": sym, "会社名": company_name(sym), "状態": state,
                    "終値": round(float(df["Close"].iloc[-1]), 3) if not df.empty else None,
                    "データ最終日": str(fresh["last_date"]) if fresh["last_date"] is not None else None,
                    "本数": fresh["rows"],
                    "短期": labels["短期"], "中期": labels["中期"], "長期": labels["長期"],
                    "備考": note,
                })
            progress.progress((i + 1) / len(symbols))
        status.empty()
        progress.empty()
        # 表示専用の予算列。日本株は終値から計算し、米国株は通貨が
        # 違うため「―」とする。分析・スコアには使わない。
        for row in rows:
            if market == "日本株":
                close = row.get("終値")
                row[budget.COLUMN_UNIT_COST] = budget.unit_cost_jp(close)
                units = budget.affordable_units(budget_jpy, close)
                row[budget.COLUMN_WITHIN] = (
                    None if units is None else ("○" if units >= 1 else "―")
                )
            else:
                row[budget.COLUMN_UNIT_COST] = "―"
                row[budget.COLUMN_WITHIN] = "―"
        table = pd.DataFrame(rows)
        _watch_order = [
            "銘柄", "会社名", "状態", "終値",
            budget.COLUMN_UNIT_COST, budget.COLUMN_WITHIN,
            "データ最終日", "本数", "短期", "中期", "長期", "備考",
        ]
        table = table.reindex(
            columns=[c for c in _watch_order if c in table.columns]
        )
        show_all_watch = st.checkbox("一覧の全列を表示（本数を含む）", key="watchlist_show_all")
        display_table = table if show_all_watch else table.drop(columns=["本数"])
        watch_view = st.radio(
            "ウォッチリストの表示形式", ["表", "カード"],
            horizontal=True, key="watchlist_view_mode",
            help="カード表示は1銘柄ずつ縦に並べます（iPad縦画面向け）。表示する値は表と同じです。",
        )
        if watch_view == "カード":
            for _, row in display_table.iterrows():
                with st.container(border=True):
                    st.markdown(
                        f"**{row.get('銘柄', '')} {row.get('会社名') or ''}**"
                        f"（状態：{row.get('状態', '―')}）"
                    )
                    _card_cols = st.columns(2)
                    _close = row.get("終値")
                    _card_cols[0].metric(
                        "終値", "―" if _close is None else f"{float(_close):,.3f}"
                    )
                    _card_cols[1].metric(
                        budget.COLUMN_WITHIN, str(row.get(budget.COLUMN_WITHIN) or "―"),
                        help="1単元が運用資金以内なら「○」です（日本株のみ）。",
                    )
                    st.write(
                        f"データ最終日：{row.get('データ最終日') or '―'}"
                        f" / 1単元：{row.get(budget.COLUMN_UNIT_COST)}"
                    )
                    st.write(
                        f"短期：{row.get('短期', '―')} / 中期：{row.get('中期', '―')}"
                        f" / 長期：{row.get('長期', '―')}"
                    )
                    if row.get("備考"):
                        st.caption(str(row["備考"]))
        else:
            st.dataframe(display_table, width="stretch", hide_index=True)
        st.download_button(
            "一覧をCSVで保存",
            data=table.to_csv(index=False).encode("utf-8-sig"),
            file_name="stock_ai_watchlist.csv",
            mime="text/csv",
        )
        st.caption("データの新旧は、登録済みの公式休業日を除いた営業日で暫定的に判定します。臨時の休場や未登録の年は反映できない場合があります。詳しくは「個別分析」タブで確認してください。")

with tab_detail:
    st.subheader("個別銘柄のテクニカル分析")
    if not selected_symbol:
        st.info("左側に銘柄コードを入力してください。")
    else:
        st.markdown(f"**対象銘柄：{analysis.display_label(selected_symbol, company_name(selected_symbol))}**")
        raw_hist, clean_hist, err = get_history_bundle(selected_symbol, period)
        indicator_input = analysis_quality.scoring_frame(raw_hist)
        if raw_hist is None or raw_hist.empty or indicator_input.empty:
            st.error("有効なOHLC価格行がないため、分析を保留します。" + (err or ""))
            st.write("データ取得状態と品質診断を確認してください。")
            if raw_hist is not None and not raw_hist.empty:
                show_data_quality(raw_hist, selected_symbol)
        else:
            df = analysis.add_indicators(indicator_input)
            quality_report, quality_blocks = show_data_quality(raw_hist, selected_symbol)
            if df.empty:
                st.error("有効なOHLC価格行がないため、チャート・指標・スコアを表示できません。")
                for reason in quality_blocks or ["有効なOHLC価格行がありません"]:
                    st.write(f"• {reason}")
            else:
                show_freshness(df, selected_symbol)
                latest = df.iloc[-1]
                # 主要数値は2列×2行（iPad縦画面で詰め込まない）。
                _m_row1 = st.columns(2)
                _m_row2 = st.columns(2)
                _m_row1[0].metric("最新終値（調整後）", f"{latest['Close']:.3f}")
                _m_row1[1].metric("データ最終日", str(df.index[-1].date()))
                _m_row2[0].metric(
                    "RSI(14)",
                    "—" if pd.isna(latest["RSI14"]) else f"{latest['RSI14']:.1f}",
                )
                _macd = latest.get("MACD")
                _macd_sig = latest.get("MACD_Signal")
                _m_row2[1].metric(
                    "MACD / Signal",
                    "—" if _macd is None or pd.isna(_macd) else (
                        f"{float(_macd):.3f} / "
                        + ("—" if _macd_sig is None or pd.isna(_macd_sig)
                           else f"{float(_macd_sig):.3f}")
                    ),
                )
                st.caption(
                    f"EMA5 {latest['EMA5']:.3f} / EMA20 {latest['EMA20']:.3f}"
                    f" / EMA50 {latest['EMA50']:.3f} / EMA200 {latest['EMA200']:.3f}"
                    "（計算済み指標の表示のみで、判定条件は変わりません）"
                )
                _chart_cols = st.columns(2)
                show_ema = _chart_cols[0].checkbox(
                    "EMAを表示", value=True, key="detail_show_ema"
                )
                show_sub = _chart_cols[1].checkbox(
                    "RSI・MACDを表示", value=True, key="detail_show_subcharts"
                )
                if show_sub:
                    from plotly.subplots import make_subplots

                    fig = make_subplots(
                        rows=3, cols=1, shared_xaxes=True,
                        row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.04,
                        subplot_titles=("価格", "RSI(14)", "MACD"),
                    )
                    fig.add_trace(go.Candlestick(
                        x=df.index, open=df["Open"], high=df["High"],
                        low=df["Low"], close=df["Close"], name="価格",
                    ), row=1, col=1)
                    if show_ema:
                        for _ema in ("EMA20", "EMA50", "EMA200"):
                            fig.add_trace(go.Scatter(
                                x=df.index, y=df[_ema], name=_ema,
                            ), row=1, col=1)
                    fig.add_trace(go.Scatter(
                        x=df.index, y=df["RSI14"], name="RSI14",
                    ), row=2, col=1)
                    fig.add_hline(y=70, line_dash="dot", row=2, col=1)
                    fig.add_hline(y=30, line_dash="dot", row=2, col=1)
                    fig.add_trace(go.Scatter(
                        x=df.index, y=df["MACD"], name="MACD",
                    ), row=3, col=1)
                    fig.add_trace(go.Scatter(
                        x=df.index, y=df["MACD_Signal"], name="MACD Signal",
                    ), row=3, col=1)
                    fig.update_layout(
                        height=700, xaxis_rangeslider_visible=False,
                        margin=dict(l=10, r=10, t=40, b=10),
                    )
                else:
                    fig = go.Figure()
                    fig.add_trace(go.Candlestick(
                        x=df.index, open=df["Open"], high=df["High"],
                        low=df["Low"], close=df["Close"], name="価格",
                    ))
                    if show_ema:
                        for _ema in ("EMA20", "EMA50", "EMA200"):
                            fig.add_trace(go.Scatter(
                                x=df.index, y=df[_ema], name=_ema,
                            ))
                    fig.update_layout(
                        height=500, xaxis_rangeslider_visible=False,
                        margin=dict(l=10, r=10, t=30, b=10),
                    )
                st.plotly_chart(fig, width="stretch")
                if quality_blocks:
                    st.error("データ品質の問題があるため、短期・中期・長期のスコア判定を保留しています。")
                    for reason in quality_blocks:
                        st.write(f"• {reason}")
                else:
                    results = analysis.assess_all(df)
                    # 条件評価は時間軸ごとに縦に積む（iPad縦画面向け）。
                    for horizon in ["短期", "中期", "長期"]:
                        result = results[horizon]
                        with st.container(border=True):
                            st.markdown(f"**{horizon}の条件評価**")
                            if result["available"]:
                                st.metric("条件スコア", result["score"])
                            else:
                                st.metric("条件スコア", "—")
                            st.write(result["label"])
                            for reason in result["reasons"]:
                                st.write(f"• {reason}")
                            for warning in result["warnings"]:
                                st.warning(warning)
                st.download_button(
                    "分析データをCSVで保存",
                    data=df.to_csv(index=True).encode("utf-8-sig"),
                    file_name=f"{selected_symbol.replace('.', '_')}_analysis.csv",
                    mime="text/csv",
                )
                st.caption("短期の判定も日足（1日単位）のデータで計算しています。分単位のリアルタイム判定ではありません。")

with tab_journal:
    st.subheader("仮想売買メモ")

    st.markdown("#### 売買リスク計算（現物買い専用）")
    _risk_market = "JP" if market == "日本株" else "US"
    # 市場切替で非表示になったウィジェットはStreamlitによりstateから
    # 消去されるため、切替コールバックで退避した値を再表示前に復元する。
    for _field in ("capital", "amount", "percent", "entry", "stop"):
        _widget_key = f"risk_{_field}_input_{_risk_market}"
        _saved_key = f"_risk_saved_{_widget_key}"
        if _widget_key not in st.session_state and _saved_key in st.session_state:
            st.session_state[_widget_key] = st.session_state[_saved_key]
    _mode_key = f"risk_mode_choice_{_risk_market}"
    _saved_mode_key = f"_risk_saved_{_mode_key}"
    if _mode_key not in st.session_state and _saved_mode_key in st.session_state:
        st.session_state[_mode_key] = st.session_state[_saved_mode_key]
    _risk_currency = "円" if _risk_market == "JP" else "米ドル"
    st.caption(
        f"市場設定に合わせた{_risk_currency}建てで計算します。"
        "日本株は100株単位、米国株は1株単位です。信用取引・空売り・レバレッジ・"
        "為替換算は対象外です。証券口座や注文とは連動しません。"
    )
    _risk_capital = st.number_input(
        f"運用資金（{_risk_currency}）",
        min_value=0.0,
        value=float(budget_jpy) if _risk_market == "JP" else 0.0,
        step=1000.0 if _risk_market == "JP" else 10.0,
        key=f"risk_capital_input_{_risk_market}",
    )
    _risk_mode_label = st.radio(
        "許容損失の指定方法", ["金額", "資金に対する割合"],
        horizontal=True, key=f"risk_mode_choice_{_risk_market}",
    )
    if _risk_mode_label == "金額":
        _risk_value = st.number_input(
            f"1回の許容損失額（{_risk_currency}）",
            min_value=0.0, value=0.0, step=100.0,
            key=f"risk_amount_input_{_risk_market}",
        )
        _risk_mode = "amount"
    else:
        _risk_value = st.number_input(
            "1回の許容損失率（%）",
            min_value=0.0, max_value=100.0, value=1.0, step=0.1,
            key=f"risk_percent_input_{_risk_market}",
        )
        _risk_mode = "percent"
    _risk_entry = st.number_input(
        f"想定エントリー価格（{_risk_currency}）",
        min_value=0.0, value=0.0, step=0.1, format="%.3f",
        key=f"risk_entry_input_{_risk_market}",
    )
    _risk_stop = st.number_input(
        f"想定損切り価格（{_risk_currency}）",
        min_value=0.0, value=0.0, step=0.1, format="%.3f",
        key=f"risk_stop_input_{_risk_market}",
    )
    _risk_submitted = st.button(
        "購入可能株数を計算", key=f"risk_calculate_{_risk_market}"
    )
    if _risk_submitted:
        try:
            _risk_result = risk_calculator.calculate_position_size(
                market=_risk_market,
                capital=_risk_capital,
                risk_mode=_risk_mode,
                risk_value=_risk_value,
                entry_price=_risk_entry,
                stop_price=_risk_stop,
            )
        except ValueError as _risk_error:
            st.error(str(_risk_error))
        else:
            st.metric("計算上の最大購入株数", f"{_risk_result['shares']:,} 株")
            _risk_cols = st.columns(2)
            _risk_cols[0].metric(
                f"必要購入資金（{_risk_currency}）",
                f"{_risk_result['purchase_cost']:,.2f}",
            )
            _risk_cols[1].metric(
                f"想定最大損失（{_risk_currency}）",
                f"{_risk_result['expected_max_loss']:,.2f}",
            )
            st.caption(
                f"1株あたりリスク：{_risk_result['per_share_risk']:,.3f} "
                f"{_risk_currency} / 計算上の許容損失："
                f"{_risk_result['risk_budget']:,.2f} {_risk_currency} / "
                f"制約要因：{_risk_result['limiting_factor']}"
            )
    st.caption(
        "注意：手数料・税金・スリッページ・為替変動は含みません。"
        "損切り価格で必ず約定する保証はなく、実際の損失は計算値を超える可能性があります。"
        "計算結果は参考値であり、注文は行いません。"
    )

    st.write("仮想の売買を記録するメモです（実際の注文はしません）。メモはこの画面を開いている間だけ保持され、画面を閉じると消えます。CSVで保存してください。")
    if "journal" not in st.session_state:
        st.session_state.journal = pd.DataFrame(columns=[
            "日時", "銘柄", "スタイル", "方向", "想定エントリー", "想定損切り",
            "想定利確", "終了価格", "メモ", "結果"
        ])
    with st.form("journal_form"):
        j1, j2 = st.columns(2)
        symbol = j1.text_input("銘柄コード", value=selected_symbol or "AAPL")
        style = j2.selectbox("スタイル", ["短期", "中期", "長期"])
        direction = j1.selectbox("方向", ["買い", "売り", "見送り"])
        entry = j2.number_input("想定エントリー価格", min_value=0.0, value=0.0, step=0.1, format="%.3f")
        stop = j1.number_input("想定損切り価格", min_value=0.0, value=0.0, step=0.1, format="%.3f")
        target = j2.number_input("想定利確価格", min_value=0.0, value=0.0, step=0.1, format="%.3f")
        exit_price = j1.number_input("終了価格（未確定なら0）", min_value=0.0, value=0.0, step=0.1, format="%.3f")
        note = st.text_area("判断理由・後から分かったこと")
        submitted = st.form_submit_button("メモを追加")
    if submitted:
        result = ""
        if entry > 0 and exit_price > 0 and direction in ["買い", "売り"]:
            pnl = (exit_price - entry) if direction == "買い" else (entry - exit_price)
            result = f"価格差 {pnl:.3f}（コスト除外）"
        new_row = {
            "日時": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S"),
            "銘柄": symbol, "スタイル": style, "方向": direction,
            "想定エントリー": entry, "想定損切り": stop, "想定利確": target,
            "終了価格": exit_price, "メモ": note, "結果": result
        }
        new_df = pd.DataFrame([new_row])
        if st.session_state.journal.empty:
            # 空のメモ帳への concat は pandas の FutureWarning になるため、
            # 初回はそのまま代入する（2件目以降は従来どおり concat）。
            st.session_state.journal = new_df
        else:
            st.session_state.journal = pd.concat(
                [st.session_state.journal, new_df], ignore_index=True
            )
        st.success("このセッションにメモを追加しました。CSVで保存してください。")
    st.dataframe(st.session_state.journal, width="stretch", hide_index=True)
    st.download_button(
        "仮想売買メモをCSVで保存",
        data=st.session_state.journal.to_csv(index=False).encode("utf-8-sig"),
        file_name="stock_paper_journal.csv",
        mime="text/csv",
    )
    uploaded_journal = st.file_uploader(
        "保存した仮想売買メモCSVを読み込む（復元・追加）",
        type="csv", key="journal_csv_upload",
    )
    if uploaded_journal is not None:
        journal_file_id = (
            uploaded_journal.name,
            uploaded_journal.size,
            hashlib.md5(uploaded_journal.getvalue()).hexdigest(),
        )
        # 同じファイルが残ったままの再描画で二重に追加しないよう、
        # 新しいファイルのときだけ取り込む。
        if st.session_state.get("journal_upload_seen") != journal_file_id:
            st.session_state.journal_upload_seen = journal_file_id
            try:
                loaded_journal = pd.read_csv(
                    io.BytesIO(uploaded_journal.getvalue()),
                    encoding="utf-8-sig", dtype=str,
                )
            except Exception:
                loaded_journal = None
            journal_columns = list(st.session_state.journal.columns)
            if loaded_journal is None or not set(journal_columns).issubset(
                loaded_journal.columns
            ):
                st.error(
                    "このCSVは仮想売買メモの形式ではありませんでした。"
                    "メモは変更していません。"
                )
            else:
                loaded_journal = loaded_journal[journal_columns].fillna("")
                for col in ["想定エントリー", "想定損切り", "想定利確", "終了価格"]:
                    loaded_journal[col] = pd.to_numeric(
                        loaded_journal[col], errors="coerce"
                    ).fillna(0.0)
                if st.session_state.journal.empty:
                    st.session_state.journal = loaded_journal
                else:
                    st.session_state.journal = pd.concat(
                        [st.session_state.journal, loaded_journal],
                        ignore_index=True,
                    )
                st.success(
                    f"仮想売買メモを {len(loaded_journal)} 件読み込みました。"
                )

with tab_verify:
    st.subheader("過去データでの検証")
    st.write(
        "過去のある時点で分析したことにして、その後の値動きで「当たったか」を採点します。"
        "計算には、その時点までのデータだけを使い、後の価格は使いません。"
        f"検証の条件は固定で、仕様の版数は {verify.SPEC_VERSION} です（測る期間：短期5・中期20・長期60営業日、"
        "「小動き」とする幅：短期±1%・中期±2%・長期±3%、評価する時点は5営業日ごと、データは5年分）。"
    )
    st.write(
        "騰落率（方向つき）は参考値です。売買コストを含まないため、実際の売買の損益とは異なります。"
        "的中率は、「上がる・下がる」と予測した記録のうち、実際の動きが「小動き」の幅を超えたもの"
        "（的中＋不的中）だけを分母にした数字です。"
        "的中率だけで比べず、方向予測率・対象の割合・件数もあわせて見てください。"
        "データに欠けている日がある場合、その日は計算から除き、その日を含む期間の評価だけを時間軸ごとに保留します"
        "（出来高だけが欠けている日は、価格の計算には使います）。"
        "中立の予測は損益の集計に含めません。評価する時点を5営業日ごとに取るため、測る期間同士が重なります。"
        "そのため、件数は独立した試行の数ではありません。価格は株式分割・配当で調整した後の値で、当時の表示そのままではありません。"
        "的中・不的中の合計が少ない区分は、件数が少なすぎて精度を判断できません。"
    )

    if "verify_records" not in st.session_state:
        st.session_state.verify_records = []
    if "verify_exclusions" not in st.session_state:
        st.session_state.verify_exclusions = []
    if "verify_fetch_info" not in st.session_state:
        st.session_state.verify_fetch_info = []

    if "verify_conflicts" not in st.session_state:
        st.session_state.verify_conflicts = []

    run_verify = st.button("検証を実行（対象8銘柄・5年分）", type="primary")
    if run_verify:
        progress_bar = st.progress(0, text="データ取得と検証計算を行っています。")
        records, exclusions, fetch_info = verify.verify_all(
            verify.VERIFY_SYMBOLS,
            fetch_verification_history,
            progress=lambda done, total: progress_bar.progress(
                done / total, text=f"検証中：{done}/{total} 銘柄"
            ),
        )
        progress_bar.empty()
        merged, conflicts = verify.merge_records(st.session_state.verify_records, records)
        st.session_state.verify_records = merged
        st.session_state.verify_conflicts = conflicts
        st.session_state.verify_exclusions = verify.merge_exclusions(
            st.session_state.verify_exclusions, exclusions
        )
        st.session_state.verify_fetch_info = fetch_info
        st.success(f"検証を実行しました。記録は合計 {len(merged)} 件です（重複は除いています）。")

    uploaded = st.file_uploader(
        "保存した検証記録CSVを読み込む（復元・合算）", type="csv", key="verify_csv_upload"
    )
    if uploaded is not None:
        loaded = verify.records_from_csv(uploaded.getvalue())
        if loaded:
            before = len(st.session_state.verify_records)
            merged, conflicts = verify.merge_records(st.session_state.verify_records, loaded)
            st.session_state.verify_records = merged
            st.session_state.verify_conflicts = conflicts
            st.success(f"CSVから {len(loaded)} 件を読み込み、{len(merged) - before} 件を追加しました（重複は除いています）。")
        else:
            st.error("このCSVは検証記録の形式ではありませんでした。記録は変更していません。")

    uploaded_ex = st.file_uploader(
        "保存した対象外集計CSVを読み込む（復元）", type="csv", key="verify_excl_upload"
    )
    if uploaded_ex is not None:
        loaded_ex = verify.exclusions_from_csv(uploaded_ex.getvalue())
        if loaded_ex:
            before = len(st.session_state.verify_exclusions)
            st.session_state.verify_exclusions = verify.merge_exclusions(
                st.session_state.verify_exclusions, loaded_ex
            )
            st.success(
                f"対象外集計を {len(st.session_state.verify_exclusions) - before} 件追加しました。"
                "対象外の件数は実行ごとの地点数のため、同じ条件のものは合算しません（二重計上防止）。"
            )
        else:
            st.error("このCSVは対象外集計の形式ではありませんでした。対象外集計は変更していません。")

    if st.session_state.verify_conflicts:
        st.error(
            "同じキー（銘柄・評価日・時間軸・仕様版数）で内容の異なる記録がありました。"
            "競合した新しい記録は取り込んでいません。既存の記録を残しています。"
        )
        st.dataframe(
            pd.DataFrame(st.session_state.verify_conflicts),
            width="stretch", hide_index=True,
        )

    if st.session_state.verify_fetch_info:
        st.markdown("**今回の取得結果（実際に取得できた期間と件数）**")
        st.dataframe(
            pd.DataFrame(st.session_state.verify_fetch_info),
            width="stretch", hide_index=True,
        )
    if st.session_state.verify_exclusions:
        st.markdown("**対象外の集計（成功や的中には数えていません）**")
        st.dataframe(
            pd.DataFrame(st.session_state.verify_exclusions),
            width="stretch", hide_index=True,
        )

    v_records = st.session_state.verify_records
    if v_records or st.session_state.verify_exclusions:
        summary = verify.aggregate(v_records, st.session_state.verify_exclusions)
        st.markdown("**時間軸別の集計（的中率の分母は的中＋不的中のみ）**")
        horizon_df = pd.DataFrame(summary["時間軸別"])
        horizon_df = horizon_df.astype(object).where(pd.notna(horizon_df), None)
        st.dataframe(horizon_df, width="stretch", hide_index=True)
        for row in summary["時間軸別"]:
            if row["精度判断"].startswith("件数不足"):
                st.warning(
                    f"{row['時間軸']}は的中・不的中の合計が {row['判定件数']} 件のため、精度を判断できません。"
                )
        if summary["実際方向別内訳"]:
            st.markdown("**実際に上昇・下落した場面での予測内訳（見逃しの把握用）**")
            st.dataframe(
                pd.DataFrame(summary["実際方向別内訳"]), width="stretch", hide_index=True
            )
        with st.expander("銘柄別の集計"):
            st.dataframe(pd.DataFrame(summary["銘柄別"]), width="stretch", hide_index=True)
        if v_records:
            with st.expander(f"検証記録の明細（{len(v_records)}件）"):
                st.dataframe(
                    pd.DataFrame(v_records, columns=verify.RECORD_COLUMNS),
                    width="stretch", hide_index=True,
                )
            st.download_button(
                "検証記録をCSVで保存",
                data=verify.records_to_csv(v_records),
                file_name="stock_ai_verification.csv",
                mime="text/csv",
            )
        if st.session_state.verify_exclusions:
            st.download_button(
                "対象外集計をCSVで保存",
                data=verify.exclusions_to_csv(st.session_state.verify_exclusions),
                file_name="stock_ai_verification_exclusions.csv",
                mime="text/csv",
            )
        if st.button("この画面の検証記録を消去"):
            st.session_state.verify_records = []
            st.session_state.verify_exclusions = []
            st.session_state.verify_fetch_info = []
            st.session_state.verify_conflicts = []
            st.rerun()
    else:
        st.info("まだ検証記録がありません。「検証を実行」を押すか、保存したCSVを読み込んでください。記録はこの画面を開いている間だけ保持されるため、CSVで保存してください。")

with tab_scan:
    st.subheader("主要な日本株のスキャン")
    st.write(
        f"主要な日本株 {len(scan.UNIVERSE_JP)} 銘柄のデータをまとめて取得し、中期の評価が高い順に並べます。"
        "短期・長期の評価は補助です。ランキングに入るのは、中期の評価ができて、"
        "データが古くない銘柄だけです（週末や休場で間隔が空いた場合は、注意書きつきで含めます）。"
        "取得できなかった銘柄や、データが古い・足りない銘柄は、理由つきで下の「参考外」に分けて表示します。"
    )
    st.write(
        "上位の銘柄は「条件がそろった銘柄」です。将来の値上がりを予測するものではありません。"
        "選ばれた理由と注意書きを確認し、最終判断はご自身で行ってください。取得したデータは15分間そのまま使います。"
    )

    if "scan_ranked" not in st.session_state:
        st.session_state.scan_ranked = []
    if "scan_excluded" not in st.session_state:
        st.session_state.scan_excluded = []
    if "scan_meta" not in st.session_state:
        st.session_state.scan_meta = None
    if "scan_frames" not in st.session_state:
        st.session_state.scan_frames = {}

    @st.cache_data(ttl=900, show_spinner=False)
    def get_batch(symbols_key, period):
        return scan.fetch_batch(list(symbols_key), period)

    uploaded_scan = st.file_uploader(
        "保存したスキャン結果CSVを読み込む（前回の結果をそのまま表示）",
        type="csv", key="scan_csv_upload",
    )
    if uploaded_scan is not None:
        scan_file_id = (
            uploaded_scan.name,
            uploaded_scan.size,
            hashlib.md5(uploaded_scan.getvalue()).hexdigest(),
        )
        # 同じファイルが残ったままの再描画で、新しいスキャン結果を
        # 古いCSVで上書きしないよう、新しいファイルのときだけ読み込む。
        if st.session_state.get("scan_upload_seen") != scan_file_id:
            st.session_state.scan_upload_seen = scan_file_id
            restored = _scan_rows_from_csv(uploaded_scan.getvalue())
            if restored:
                restored_ranked, restored_excluded, restored_meta = restored
                st.session_state.scan_ranked = restored_ranked
                st.session_state.scan_excluded = restored_excluded
                st.session_state.scan_meta = restored_meta
                st.session_state.scan_frames = {}
                st.success(
                    "保存したスキャン結果を読み込みました"
                    f"（実行日時：{restored_meta['実行日時']}）。"
                )
            else:
                st.error(
                    "このCSVはスキャン結果の形式ではありませんでした。"
                    "結果は変更していません。"
                )

    force_rescan = st.checkbox("キャッシュを使わず最新のデータで取り直す", key="scan_force")
    if st.button("スキャンを実行", type="primary"):
        if force_rescan:
            # 消すのはスキャンの一括取得キャッシュだけに絞る。
            get_batch.clear()
        progress_bar = st.progress(0, text="データ取得と評価を行っています。")
        # V2 の計算には、スキャンが実際に使ったものと同一の株価データが必要なため、
        # 取得したデータをそのまま控えておく（V1 と V2 を同じデータで計算する）
        captured_frames = {}

        def batch_fetcher(syms):
            batch = get_batch(tuple(syms), scan.SCAN_PERIOD)
            for sym, (df, err) in batch.items():
                if err is None and df is not None and not df.empty:
                    captured_frames[sym] = scan.clean_frame_for_forward(df)
            return batch

        def single_fetcher(symbol):
            df, err = analysis.fetch_history(symbol, scan.SCAN_PERIOD)
            if err is None and df is not None and not df.empty:
                captured_frames[symbol] = scan.clean_frame_for_forward(df)
            return df, err

        ranked, excluded, meta = scan.run_scan(
            scan.UNIVERSE_JP,
            batch_fetcher,
            single_fetcher,
            progress=lambda done, total: progress_bar.progress(
                done / total, text=f"スキャン中：{done}/{total} 銘柄"
            ),
        )
        progress_bar.empty()
        st.session_state.scan_ranked = ranked
        st.session_state.scan_excluded = excluded
        st.session_state.scan_meta = meta
        st.session_state.scan_frames = captured_frames
        st.success(
            f"スキャンが終わりました。対象 {meta['対象銘柄数']} 銘柄のうち、"
            f"ランキング {meta['ランキング件数']} 件、参考外 {meta['参考外件数']} 件です。"
        )

    if st.session_state.scan_meta:
        meta = st.session_state.scan_meta
        st.caption(f"実行日時：{meta['実行日時']} / 取得期間：{meta['取得期間']}")
        show_all_scan = st.checkbox("スキャン表の全列を表示", key="scan_show_all")
        budget_only = st.checkbox(
            "予算内で買える銘柄だけを表示", key="scan_budget_only"
        )
        ranked_df = pd.DataFrame(st.session_state.scan_ranked, columns=scan.SCAN_COLUMNS)
        ranked_df = ranked_df.astype(object).where(pd.notna(ranked_df), None)
        # 表示専用の予算列（分析・スコア・順位には使わない）
        _enriched = budget.with_budget_columns(
            st.session_state.scan_ranked, budget_jpy
        )
        ranked_df[budget.COLUMN_UNIT_COST] = [r[budget.COLUMN_UNIT_COST] for r in _enriched]
        ranked_df[budget.COLUMN_WITHIN] = [r[budget.COLUMN_WITHIN] for r in _enriched]
        ranked_df[budget.COLUMN_UNITS] = [r[budget.COLUMN_UNITS] for r in _enriched]
        # 絞り込みは表示する行だけが対象。scan_ranked 自体と順位は変えない。
        display_df = ranked_df
        if budget_only:
            display_df = display_df[
                display_df[budget.COLUMN_UNITS].map(
                    lambda u: u is not None and u >= 1
                )
            ]
        ranked_view = display_df if show_all_scan else display_df[SCAN_MAIN_COLUMNS]
        # 監視リスト（予算内・上位5）。順位はスキャンのランキング順のまま。
        # 表示だけのもので、scan_ranked 自体と順位は変えない。
        _watchlist = budget.top_affordable(
            st.session_state.scan_ranked, budget_jpy
        )
        if _watchlist:
            st.markdown("**監視リスト（予算内・上位5）**")
            st.caption("スコアは未検証の条件一致です。")
            _watch_rows = [
                {
                    "順位": row.get("順位"),
                    "コード": row.get("コード"),
                    "会社名": row.get("会社名"),
                    "終値": row.get("終値"),
                    budget.COLUMN_UNIT_COST: row.get(budget.COLUMN_UNIT_COST),
                    "中期ラベル": row.get("中期ラベル"),
                }
                for row in _watchlist
            ]
            st.dataframe(
                pd.DataFrame(_watch_rows), width="stretch", hide_index=True,
            )
            _watch_codes = ", ".join(str(row["コード"]) for row in _watchlist)
            st.button(
                f"この{len(_watchlist)}社を銘柄コード欄に入れる",
                key="watchlist_apply",
                on_click=_apply_symbols_preset, args=(_watch_codes, "日本株"),
            )
        st.caption(
            "気になる銘柄の行を選ぶと、その銘柄が「個別分析」タブの対象に"
            "反映されます。選定理由と警告は表の下に表示されます。"
        )
        st.dataframe(
            ranked_view, width="stretch", hide_index=True,
            on_select="rerun", selection_mode="single-row", key="scan_ranked_df",
        )
        selection = (st.session_state.get("scan_ranked_df") or {}).get("selection") or {}
        selected_rows = selection.get("rows") or []
        if selected_rows and selected_rows[0] < len(display_df):
            chosen = display_df.iloc[selected_rows[0]]
            with st.container(border=True):
                st.markdown(
                    f"**選択中：{chosen['コード']} {chosen['会社名']}**"
                )
                st.caption(
                    "この銘柄は「個別分析」タブの対象に反映されます。"
                    "タブを切り替えて、チャートと条件評価を確認してください。"
                )
                if chosen.get("選定理由"):
                    st.markdown("**選定理由**")
                    for _reason in str(chosen["選定理由"]).split(" / "):
                        if _reason.strip():
                            st.write(f"• {_reason.strip()}")
                if chosen.get("警告・理由"):
                    st.markdown("**警告・理由**")
                    for _warn in str(chosen["警告・理由"]).split(" / "):
                        if _warn.strip():
                            st.warning(_warn.strip())
            chosen_code = str(chosen["コード"])
            if st.session_state.get("scan_detail_applied") != chosen_code:
                st.session_state.scan_detail_applied = chosen_code
                st.session_state.pending_detail_symbol = chosen_code
                note = f"「個別分析」タブで {chosen_code} を表示します。"
                if market != "日本株":
                    note += "（反映先は日本株の設定です。市場を日本株に切り替えてください）"
                st.info(note)
                st.rerun()
        st.caption(
            "「1単元」は終値×100株の目安で、手数料は含みません。"
            "スコアはテクニカル条件の一致度であり、的中を示すものではありません（未検証）。"
        )
        if st.session_state.scan_excluded:
            st.markdown("**参考外（ランキングには入れていません）**")
            excluded_df = pd.DataFrame(st.session_state.scan_excluded, columns=scan.SCAN_COLUMNS)
            excluded_df = excluded_df.astype(object).where(pd.notna(excluded_df), None)
            excluded_view = excluded_df if show_all_scan else excluded_df[SCAN_EXCLUDED_COLUMNS]
            st.dataframe(excluded_view, width="stretch", hide_index=True)
        st.download_button(
            "スキャン結果をCSVで保存",
            data=scan.scan_to_csv(st.session_state.scan_ranked, st.session_state.scan_excluded),
            file_name="stock_ai_scan.csv",
            mime="text/csv",
        )
    else:
        st.info("まだスキャン結果がありません。「スキャンを実行」を押してください。結果はこの画面を開いている間だけ保持されるため、必要ならCSVで保存してください。保存したCSVがあれば、上の読み込み口から前回の結果をそのまま表示できます。")

    st.divider()
    st.subheader("フォワード登録と事後評価")
    st.write(
        "スキャン結果をその時点のまま保存しておき、1・5・10・20営業日後に、実際の値動きと比べます。"
        "「その時点の見立てが、その後どうなったか」を後から測る仕組みで、過去のデータで測る「検証」タブとは別です。"
        "登録は全60銘柄（参考外を含む）が対象で、評価は順位が付いた銘柄だけが対象です。"
        "登録のときは、現行の計算方法（V1）と新しい計算方法（V2）の両方で記録します。V2は比べるためだけの並行記録で、"
        "画面の表示や順位はV1のままです。"
    )
    st.caption(
        "比べる相手には、日経平均と、TOPIXに連動するETF（1306.T）を使います。"
        "TOPIX指数そのものは無料で取得できないため、1306.Tは代わりの参考値です（指数そのものではありません）。"
    )

    if "fwd_records" not in st.session_state:
        st.session_state.fwd_records = []
    if "fwd_results" not in st.session_state:
        st.session_state.fwd_results = []
    if "fwd_conflicts" not in st.session_state:
        st.session_state.fwd_conflicts = []
    if "fwd_result_conflicts" not in st.session_state:
        st.session_state.fwd_result_conflicts = []
    if "fwd_records_unsaved" not in st.session_state:
        st.session_state.fwd_records_unsaved = False
    if "fwd_results_unsaved" not in st.session_state:
        st.session_state.fwd_results_unsaved = False
    if "fwd_eval_notes" not in st.session_state:
        st.session_state.fwd_eval_notes = []
    if "fwd_register_note" not in st.session_state:
        st.session_state.fwd_register_note = ""
    if "fwd_v2_skipped" not in st.session_state:
        st.session_state.fwd_v2_skipped = []
    if "fwd_v2_skipped_unsaved" not in st.session_state:
        st.session_state.fwd_v2_skipped_unsaved = False

    def _clear_fwd_records_unsaved():
        st.session_state.fwd_records_unsaved = False

    def _clear_fwd_results_unsaved():
        st.session_state.fwd_results_unsaved = False

    def _clear_fwd_skipped_unsaved():
        st.session_state.fwd_v2_skipped_unsaved = False

    def _version_count(records, version):
        count = 0
        for r in records:
            try:
                v = int(float(r.get("スコア仕様バージョン") or 1))
            except (TypeError, ValueError):
                v = 1
            if v == version:
                count += 1
        return count

    if (
        st.session_state.fwd_records_unsaved
        or st.session_state.fwd_results_unsaved
        or st.session_state.fwd_v2_skipped_unsaved
    ):
        st.warning(
            "未保存のフォワードデータがあります。フォワード登録CSV・フォワード評価CSV・"
            "V2未登録の理由CSVをダウンロードして保存してください"
            "（「使い方・注意」タブの「全データのバックアップ」でもまとめて保存できます）。"
            "画面を閉じると消えます。"
        )

    if st.session_state.scan_meta:
        if st.button("このスキャン結果をフォワード登録する（V1・V2の両方）"):
            with st.spinner("V1・V2の両方で登録しています。"):
                benchmarks = {}
                for b_symbol in (forward.NIKKEI_SYMBOL, forward.TOPIX_PROXY_SYMBOL):
                    b_df, b_err = analysis.fetch_history(b_symbol, "3mo")
                    if b_err is None and b_df is not None and not b_df.empty:
                        benchmarks[b_symbol] = (
                            round(float(b_df["Close"].iloc[-1]), 3),
                            pd.Timestamp(b_df.index[-1]).date().isoformat(),
                        )
                ranked = st.session_state.scan_ranked
                excluded = st.session_state.scan_excluded
                meta = st.session_state.scan_meta
                v1_records = forward.build_records(ranked, excluded, meta, benchmarks)

                # V2 は、スキャンが実際に使ったデータ（控えた取得結果）から計算する。
                # 控えがない銘柄だけ、基準日検査を通した再取得で代替する。
                frames = st.session_state.get("scan_frames") or {}
                assessments, failed, fallback_codes = {}, {}, set()
                for row in list(ranked) + list(excluded):
                    code = row["コード"]
                    if code in frames:
                        ind = analysis.add_indicators(frames[code])
                        assessments[code] = {
                            "results": scoring_v2.assess_all_v2(ind),
                            "overheat": scoring_v2.overheat_flag(ind),
                        }
                    elif row.get("データ最終日"):
                        raw, err = analysis.fetch_history(code, scan.SCAN_PERIOD)
                        if err is not None or raw is None or raw.empty:
                            failed[code] = f"V2再取得に失敗しました：{err or 'データなし'}"
                        else:
                            checked, reason = forward.prepare_v2_frame(
                                raw, row.get("データ最終日"), row.get("終値")
                            )
                            if checked is None:
                                failed[code] = reason
                            else:
                                ind = analysis.add_indicators(checked)
                                assessments[code] = {
                                    "results": scoring_v2.assess_all_v2(ind),
                                    "overheat": scoring_v2.overheat_flag(ind),
                                }
                                fallback_codes.add(code)
                    # データ最終日がない銘柄（取得失敗）は、build_v2_scan_rows が
                    # 理由つきで未登録（skipped）として返す
                ranked_v2, excluded_v2, overheat_flags, skipped = (
                    forward.build_v2_scan_rows(ranked, excluded, assessments, failed)
                )
                for row in ranked_v2 + excluded_v2:
                    if row["コード"] in fallback_codes:
                        note = forward.FALLBACK_NOTE
                        row["警告・理由"] = (
                            (row["警告・理由"] + " / " + note) if row["警告・理由"] else note
                        )
                v2_records = forward.build_records(
                    ranked_v2, excluded_v2, meta, benchmarks,
                    scoring_version=2,
                    direction_fn=scoring_v2.direction_from_score_v2,
                    overheat_flags=overheat_flags,
                )

                merged, conflicts1 = forward.merge_records(
                    st.session_state.fwd_records, v1_records
                )
                added_v1 = len(merged) - len(st.session_state.fwd_records)
                merged, conflicts2 = forward.merge_records(merged, v2_records)
                added_v2 = len(merged) - (len(st.session_state.fwd_records) + added_v1)
                conflicts = conflicts1 + conflicts2
                st.session_state.fwd_records = merged
                st.session_state.fwd_conflicts = conflicts
                if added_v1 or added_v2:
                    st.session_state.fwd_records_unsaved = True
                if skipped:
                    new_skipped = [
                        {"スキャンID": meta["実行日時"], "コード": s["コード"], "理由": s["理由"]}
                        for s in skipped
                    ]
                    before_skipped = len(st.session_state.fwd_v2_skipped)
                    st.session_state.fwd_v2_skipped = forward.merge_skipped(
                        st.session_state.fwd_v2_skipped, new_skipped
                    )
                    if len(st.session_state.fwd_v2_skipped) > before_skipped:
                        st.session_state.fwd_v2_skipped_unsaved = True
                note_text = (
                    f"フォワード登録：V1 {added_v1} 件・V2 {added_v2} 件を追加しました"
                    f"（重複 V1 {len(v1_records) - added_v1 - len(conflicts1)} 件・"
                    f"V2 {len(v2_records) - added_v2 - len(conflicts2)} 件、"
                    f"競合 {len(conflicts)} 件）。"
                )
                if skipped:
                    note_text += (
                        f"V2で計算できなかった銘柄が {len(skipped)} 件あります"
                        "（V2未登録として扱い、理由は下の「V2未登録の理由」に残しました）。"
                    )
                if fallback_codes:
                    note_text += (
                        f"V2のうち {len(fallback_codes)} 件は、スキャン時のデータの控えが"
                        "なかったため再取得データ（基準日検査済み）で計算しました。"
                    )
                st.session_state.fwd_register_note = note_text
            # 未保存の警告を同じ表示で出すため、メッセージを残して再描画する
            st.rerun()
        if st.session_state.fwd_register_note:
            st.success(st.session_state.fwd_register_note)

    fwd_records = st.session_state.fwd_records
    if fwd_records:
        scan_count = len({r["スキャンID"] for r in fwd_records})
        st.write(
            f"登録済み：{len(fwd_records)} 件（スキャン {scan_count} 回分／"
            f"V1 {_version_count(fwd_records, 1)} 件・V2 {_version_count(fwd_records, 2)} 件）"
        )
        with st.expander("登録レコードを見る"):
            rec_df = pd.DataFrame(fwd_records, columns=forward.RECORD_COLUMNS)
            rec_df = rec_df.astype(object).where(pd.notna(rec_df), None)
            st.dataframe(rec_df, width="stretch", hide_index=True)
        st.download_button(
            "フォワード登録CSVを保存",
            data=forward.records_to_csv(fwd_records),
            file_name="stock_ai_forward_records.csv",
            mime="text/csv",
            on_click=_clear_fwd_records_unsaved,
        )
    up_records = st.file_uploader(
        "フォワード登録CSVを読み込む（復元）", type="csv", key="fwd_records_upload"
    )
    if up_records is not None:
        loaded = forward.records_from_csv(up_records.getvalue())
        if loaded:
            before = len(st.session_state.fwd_records)
            merged, conflicts = forward.merge_records(
                st.session_state.fwd_records, loaded
            )
            st.session_state.fwd_records = merged
            st.session_state.fwd_conflicts = conflicts
            st.success(
                f"登録CSVを読み込みました：{len(merged) - before} 件を追加しました"
                f"（競合 {len(conflicts)} 件）。"
            )
        else:
            st.error("登録CSVの形式が違うため、読み込めませんでした。")
    if st.session_state.fwd_conflicts:
        st.warning("登録の競合があります（既存の記録を残し、新しい方は取り込んでいません）。")
        st.dataframe(
            pd.DataFrame(st.session_state.fwd_conflicts),
            width="stretch", hide_index=True,
        )

    if st.session_state.fwd_v2_skipped:
        with st.expander(f"V2未登録の理由（{len(st.session_state.fwd_v2_skipped)} 件）"):
            st.write(
                "V2で計算できなかったため、V2の記録を作らなかった銘柄です。"
                "比較では「片側登録（V2のみ不足）」として扱われます。"
            )
            skipped_df = pd.DataFrame(
                st.session_state.fwd_v2_skipped, columns=forward.SKIPPED_COLUMNS
            )
            st.dataframe(skipped_df, width="stretch", hide_index=True)
        st.download_button(
            "V2未登録の理由をCSVで保存",
            data=forward.skipped_to_csv(st.session_state.fwd_v2_skipped),
            file_name="stock_ai_v2_skipped.csv",
            mime="text/csv",
            on_click=_clear_fwd_skipped_unsaved,
        )
    up_skipped = st.file_uploader(
        "V2未登録の理由CSVを読み込む（復元）", type="csv", key="fwd_v2_skipped_upload"
    )
    if up_skipped is not None:
        loaded_skipped = forward.skipped_from_csv(up_skipped.getvalue())
        if loaded_skipped:
            before_skipped = len(st.session_state.fwd_v2_skipped)
            st.session_state.fwd_v2_skipped = forward.merge_skipped(
                st.session_state.fwd_v2_skipped, loaded_skipped
            )
            st.success(
                "V2未登録の理由を読み込みました："
                f"{len(st.session_state.fwd_v2_skipped) - before_skipped} 件を追加しました。"
            )
        else:
            st.error("V2未登録の理由CSVの形式が違うため、読み込めませんでした。")

    if fwd_records:
        if st.button("事後評価を実行"):
            symbols = sorted(
                {r["コード"] for r in fwd_records if r.get("区分") == "ランキング"}
            )
            batch = scan.fetch_batch(symbols, scan.SCAN_PERIOD)

            def fwd_fetcher(symbol):
                if symbol in batch:
                    return batch[symbol]
                return analysis.fetch_history(symbol, scan.SCAN_PERIOD)

            with st.spinner("評価データを取得しています。"):
                new_results, pending, failed = forward.evaluate_records(
                    fwd_records, fwd_fetcher
                )
            before = len(st.session_state.fwd_results)
            merged, conflicts = forward.merge_results(
                st.session_state.fwd_results, new_results
            )
            st.session_state.fwd_results = merged
            st.session_state.fwd_result_conflicts = conflicts
            added = len(merged) - before
            if added:
                st.session_state.fwd_results_unsaved = True
            unevaluable = sum(
                1 for r in new_results if r.get("状態") == "評価不能"
            )
            notes = [
                f"評価結果：{added} 件を追加しました"
                f"（うち評価不能 {unevaluable} 件、競合 {len(conflicts)} 件）。"
            ]
            if pending:
                notes.append(
                    f"まだ評価時点に到達していないものが {len(pending)} 件あります。"
                    "到達後に再度「事後評価を実行」を押してください。"
                )
            for item in failed:
                notes.append(f"取得失敗：{item['コード']}（{item['理由']}）")
            st.session_state.fwd_eval_notes = notes
            # 未保存の警告を同じ表示で出すため再描画する（メモは残る）
            st.rerun()
        for note in st.session_state.fwd_eval_notes:
            st.info(note)

    fwd_results = st.session_state.fwd_results
    if fwd_results:
        st.download_button(
            "フォワード評価CSVを保存",
            data=forward.results_to_csv(fwd_results),
            file_name="stock_ai_forward_results.csv",
            mime="text/csv",
            on_click=_clear_fwd_results_unsaved,
        )
    up_results = st.file_uploader(
        "フォワード評価CSVを読み込む（復元）", type="csv", key="fwd_results_upload"
    )
    if up_results is not None:
        loaded = forward.results_from_csv(up_results.getvalue())
        if loaded:
            before = len(st.session_state.fwd_results)
            merged, conflicts = forward.merge_results(
                st.session_state.fwd_results, loaded
            )
            st.session_state.fwd_results = merged
            st.session_state.fwd_result_conflicts = conflicts
            st.success(
                f"評価CSVを読み込みました：{len(merged) - before} 件を追加しました"
                f"（競合 {len(conflicts)} 件）。"
            )
        else:
            st.error("評価CSVの形式が違うため、読み込めませんでした。")
    if st.session_state.fwd_result_conflicts:
        st.warning("評価結果の競合があります（既存の結果を残し、新しい方は取り込んでいません）。")
        st.dataframe(
            pd.DataFrame(st.session_state.fwd_result_conflicts),
            width="stretch", hide_index=True,
        )

    if fwd_records and fwd_results:
        summary = forward.summarize(fwd_results, fwd_records)
        if summary["時点別"]:
            st.markdown("**時点別の成績（順位が付いた全銘柄）**")
            point_df = pd.DataFrame(
                [{"評価営業日数": n, **vals} for n, vals in summary["時点別"].items()]
            )
            point_df = point_df.astype(object).where(pd.notna(point_df), None)
            st.dataframe(point_df, width="stretch", hide_index=True)
        if summary["順位帯別"]:
            st.markdown("**中期順位の上位帯別の成績**")
            band_rows = []
            for n, band_map in summary["順位帯別"].items():
                for band_name in ("上位5", "上位10", "上位20", "全体"):
                    if band_name in band_map:
                        band_rows.append(
                            {"評価営業日数": n, "順位帯": band_name, **band_map[band_name]}
                        )
            band_df = pd.DataFrame(band_rows)
            band_df = band_df.astype(object).where(pd.notna(band_df), None)
            st.dataframe(band_df, width="stretch", hide_index=True)
        if summary["時間軸別"]:
            st.markdown("**時間軸別の成績（的中率は方向の予測だけが分母）**")
            horizon_rows = [
                {"評価営業日数": n, "時間軸": horizon, **vals}
                for (n, horizon), vals in sorted(
                    summary["時間軸別"].items(), key=lambda kv: (kv[0][0], kv[0][1])
                )
            ]
            horizon_df = pd.DataFrame(horizon_rows)
            horizon_df = horizon_df.astype(object).where(pd.notna(horizon_df), None)
            st.dataframe(horizon_df, width="stretch", hide_index=True)
            st.caption(
                "的中率は中立・判定保留を含めない分母で計算しています。"
                "件数が少ないうちは精度を判断できません。蓄積してから評価してください。"
            )
        unevaluable_count = sum(
            1 for r in fwd_results if r.get("状態") == "評価不能"
        )
        if unevaluable_count:
            st.info(f"評価不能の記録が {unevaluable_count} 件あります（理由は評価CSVの「理由」欄に残しています）。")

    if fwd_records:
        with st.expander("V1・V2比較（新仕様の並行評価）"):
            if _version_count(fwd_records, 2) == 0:
                st.info(
                    "V2の登録がまだありません。スキャン結果をフォワード登録すると、"
                    "V1とV2の両方で記録されます。"
                )
            else:
                # 地合い（採用ゲート用）：日経平均の基準日時点の状態をスキャンごとに求める
                regime_by_scan = None
                nikkei_df, nikkei_err = get_history(forward.NIKKEI_SYMBOL, "2y")
                if nikkei_err is None and nikkei_df is not None and not nikkei_df.empty:
                    nikkei_ind = analysis.add_indicators(nikkei_df)
                    regime_by_scan = {}
                    for r in fwd_records:
                        scan_id = r["スキャンID"]
                        if scan_id not in regime_by_scan:
                            regime_by_scan[scan_id] = _regime_at(
                                nikkei_ind, r.get("株価基準日", "")
                            )
                comp = forward.compare_versions(
                    st.session_state.fwd_results, fwd_records,
                    regime_by_scan=regime_by_scan,
                )
                st.caption(
                    "これは、方向の判定を仮想の売買として評価する比較で、実際の売買損益ではありません。"
                    "V1の「下落」側は空売りを含む仮想の評価で、実際にできる売買方法とは分けて考えてください。"
                    "V2は並行して評価中です。この画面は表示だけで、計算方法を自動で切り替えることはありません。"
                )
                pending_total = sum(comp["評価待ち"].values())
                if pending_total:
                    st.write(
                        f"評価待ち：{pending_total} 件"
                        "（評価時点に到達したら「事後評価を実行」を押してください）"
                    )
                one_sided = comp["片側登録件数"]
                if one_sided["V1のみ"] or one_sided["V2のみ"]:
                    st.write(
                        f"片側登録：V1のみ {one_sided['V1のみ']} 件・V2のみ {one_sided['V2のみ']} 件"
                        "（両版そろっていないため、比較の対象外です）"
                    )
                    with st.expander("片側登録の明細（理由つき）"):
                        st.dataframe(
                            pd.DataFrame(comp["片側登録"]),
                            width="stretch", hide_index=True,
                        )
                for version, label in ((1, "V1（現行仕様）"), (2, "V2（新仕様）")):
                    v_summary = forward.summarize(
                        st.session_state.fwd_results, fwd_records, version=version
                    )
                    if v_summary["時点別"]:
                        st.markdown(f"**{label}の時点別の成績**")
                        v_df = pd.DataFrame(
                            [
                                {"評価営業日数": n, **vals}
                                for n, vals in v_summary["時点別"].items()
                            ]
                        )
                        v_df = v_df.astype(object).where(pd.notna(v_df), None)
                        st.dataframe(v_df, width="stretch", hide_index=True)
                if comp["共通母集団"]:
                    st.markdown("**予測性能比較（両版とも方向判定した共通母集団）**")
                    common_rows = [
                        {"評価営業日数": n, "時間軸": h, **vals}
                        for (n, h), vals in sorted(
                            comp["共通母集団"].items(), key=lambda kv: (kv[0][0], kv[0][1])
                        )
                        if vals["件数"]
                    ]
                    if common_rows:
                        common_df = pd.DataFrame(common_rows)
                        common_df = common_df.astype(object).where(
                            pd.notna(common_df), None
                        )
                        st.dataframe(common_df, width="stretch", hide_index=True)
                    st.caption(
                        "V2の方向判定は「上昇」のみのため、共通母集団ではV2の的中率は"
                        "常時上昇と一致します。実質的な差は「ペア差分平均TOPIX超過pct」で見てください。"
                    )
                caution = forward.caution_reference(
                    st.session_state.fwd_results, fwd_records
                )
                if caution:
                    st.markdown("**V2「下落注意」の参考グループ（的中率には含めません）**")
                    caution_rows = [
                        {"評価営業日数": n, "時間軸": h, **vals}
                        for (n, h), vals in sorted(
                            caution.items(), key=lambda kv: (kv[0][0], kv[0][1])
                        )
                    ]
                    caution_df = pd.DataFrame(caution_rows)
                    caution_df = caution_df.astype(object).where(
                        pd.notna(caution_df), None
                    )
                    st.dataframe(caution_df, width="stretch", hide_index=True)
                    st.caption("「下落注意」にした銘柄が、その後実際にどう動いたかです。")
                st.markdown(
                    f"**運用判断比較（{forward.PRIMARY_HORIZON}・"
                    f"{forward.PRIMARY_CHECKPOINT}営業日）**"
                )
                primary_key = (forward.PRIMARY_CHECKPOINT, forward.PRIMARY_HORIZON)
                matrix = comp["行列"].get(primary_key)
                if matrix:
                    matrix_rows = []
                    for d1 in forward.V1_DIRECTIONS:
                        row = {"V1の判定": d1}
                        for d2 in forward.V2_DIRECTIONS:
                            cell = matrix.get((d1, d2))
                            row[d2] = (
                                f"{cell['件数']}件（差分 {cell['差分合計pct']:+.1f}%）"
                                if cell else "－"
                            )
                        matrix_rows.append(row)
                    st.dataframe(
                        pd.DataFrame(matrix_rows), width="stretch", hide_index=True
                    )
                    comp_info = comp["完全性"][primary_key]
                    st.caption(
                        f"対象 {comp_info['対象件数']} 件／セル合計 {comp_info['セル合計件数']} 件／"
                        f"未分類 {comp_info['未分類件数']} 件／件数と差分の一致："
                        f"{'はい' if comp_info['一致'] else 'いいえ'}。"
                        "差分はV2の仮想損益からV1の仮想損益を引いたもの（プラスはV2優位）です。"
                        "TOPIX連動ETF超過ベースの差分は「全組み合わせ」の表にあります。"
                    )
                    with st.expander("運用判断比較の全組み合わせを見る"):
                        all_rows = []
                        for (n, h), cells in sorted(
                            comp["行列"].items(), key=lambda kv: (kv[0][0], kv[0][1])
                        ):
                            for (d1, d2), cell in cells.items():
                                all_rows.append(
                                    {
                                        "評価営業日数": n, "時間軸": h,
                                        "V1の判定": d1, "V2の判定": d2, **cell,
                                    }
                                )
                        all_df = pd.DataFrame(all_rows)
                        all_df = all_df.astype(object).where(pd.notna(all_df), None)
                        st.dataframe(all_df, width="stretch", hide_index=True)
                else:
                    st.info(
                        "主エンドポイント（中期・20営業日）の評価済みデータがまだありません。"
                        "事後評価が進むと、ここに16通りの組み合わせ表が出ます。"
                    )
                skip = comp["見送り"].get(primary_key)
                if skip:
                    st.markdown("**見送りの内訳（V1が「下落」だった銘柄）**")
                    skip_rows = [
                        {"V2の判定": d2, **vals} for d2, vals in skip.items()
                    ]
                    skip_df = pd.DataFrame(skip_rows)
                    skip_df = skip_df.astype(object).where(pd.notna(skip_df), None)
                    st.dataframe(skip_df, width="stretch", hide_index=True)
                    st.caption(
                        "「下落注意」は設計どおりの見送り、「中立」「判定保留」はスコア変化による見送りです。"
                        "回避できた下落（回避）と、見送ったことで逃した上昇（機会損失）の両方を表示します。"
                    )
                gate = comp["ゲート"]
                st.markdown("**採用ゲート（情報表示のみ）**")
                gate_rows = []
                for item in gate["項目"]:
                    mark = "－" if item["判定"] is None else ("○" if item["判定"] else "×")
                    gate_rows.append(
                        {
                            "項目": item["項目"], "基準": item["基準"],
                            "実績": _format_gate_actual(item["実績"]), "判定": mark,
                        }
                    )
                st.dataframe(
                    pd.DataFrame(gate_rows), width="stretch", hide_index=True
                )
                if gate["コホート平均差分pct"] is not None:
                    ci = gate["信頼区間95"]
                    ci_text = (
                        f"（95%信頼区間 {ci[0]:+.2f}% ～ {ci[1]:+.2f}%）" if ci else ""
                    )
                    st.write(
                        f"主エンドポイントのコホート平均差分：{gate['コホート平均差分pct']:+.2f}%"
                        f"{ci_text}（スキャン回ごとに平均した値で、件数の多さに引きずられない集計です）"
                    )
                dep = gate["銘柄依存"]
                if dep["依存警告"]:
                    loo = dep["最多銘柄を除いた差分平均pct"]
                    loo_text = (
                        f"{loo}%"
                        if loo is not None
                        else "算出不可（比較できる他の銘柄がありません）"
                    )
                    st.warning(
                        f"注意：差分の多くが銘柄 {dep['最多銘柄']} に偏っています"
                        f"（寄与率 {dep['寄与率'] * 100:.0f}%）。"
                        f"その銘柄を除いた差分平均は {loo_text} です。"
                    )
                fb = gate["再取得フォールバック"]
                if fb["コホート数"]:
                    st.write(
                        f"V2を再取得データ（基準日検査済み）で計算したスキャン：{fb['コホート数']} 回分"
                        "（スキャン時と同一のデータではないため、解釈に注意してください）"
                    )
                if gate["充足"]:
                    st.success(
                        "採用候補の条件を満たしています。ただし、採用するかどうかは別途の判断です"
                        "（自動では切り替えません）。"
                    )
                else:
                    st.info(
                        "採用ゲートはまだ条件を満たしていません。引き続きフォワードで蓄積してください。"
                    )

with tab_notes:
    st.subheader("使い方")
    st.markdown("""
### 注意（必ずお読みください）
試作版です。投資の助言や利益の予測をするものではありません。データには遅れや欠け、取得できない場合があります。
日中のリアルタイム用途には使わず、分析と仮想の検証に使ってください。
表示するスコアは条件への一致度で、当たる確率ではありません。
""")
    st.markdown("""
1. 左側で市場と銘柄コードを入力します。「運用資金（円）」には、使う金額の目安を入れてください。
2. 「スキャン」で、日本株60銘柄の中から条件がそろった候補を確認します（予算内で買える銘柄だけに絞ることもできます）。
3. 「銘柄一覧」で候補を比較します。
4. 「個別分析」でチャートと短期・中期・長期の条件を確認します。
5. 「仮想売買メモ」に判断の根拠と結果を記録し、CSVに保存します。
6. 十分な期間・件数を検証するまで、実際のお金での売買判断には使用しないでください。

### 銘柄コード例
- 日本株：`7203.T`（トヨタ）、`6758.T`（ソニーグループ）、`8306.T`（三菱UFJ）
- 米国株：`AAPL`、`MSFT`、`NVDA`、`SPY`

### 短期・中期・長期の判定方法（決まったルールで計算）
EMAは直近の価格を重く見る平均線、RSIは買われ過ぎ・売られ過ぎの目安です。
- 短期（最低30本）：EMA5とEMA20の位置関係、直近5営業日の値動き、RSI14の勢いと過熱・売られ過ぎの注意
- 中期（最低80本）：EMA20とEMA50の位置関係、終値とEMA20の位置関係、直近20・60営業日の値動き、押し目・戻りの参考情報
- 長期（最低250本かつEMA200が有効な場合のみ）：EMA50とEMA200の位置関係、終値とEMA200の位置関係、直近60・120営業日の値動き
- 本数が不足する区分はスコアを出さず、判定保留または「データ不足のため長期判定不可」と表示します
- スコアは条件の一致度であり、学習済みAIの予測確率や勝率ではありません。条件が一致しなければ中立または判定保留になります

### 現バージョンの制約
- 無料のYahoo Finance系データを使うため、遅延・欠落・取得制限・仕様変更があります。データの利用は個人利用を前提とし、再配布や商用利用の前に権利・規約を確認してください。
- データの新旧は暦日による暫定チェックで、公式の営業日カレンダーとは照合していません。古い可能性がある場合は警告を表示します。
- 短期スコアは日足のテクニカル条件に基づきます。リアルタイムのデイトレード用シグナルではありません。
- 自動発注、証券口座への接続、売買注文機能はありません。
- サイドバー先頭の「運用資金（円）」は、スキャン表の「予算内」表示と画面冒頭の要約に使う、画面内だけの設定です。アプリを再起動すると初期値（10万円）に戻ります。証券口座とは連動せず、入力した金額で自動的に売買することもありません。
- 「スキャン」タブの「監視リスト（予算内・上位5）」は、最新のスキャンで1単元が運用資金以下になる銘柄を、順位の高い順に最大5社まで表示します。表示中の社数を示す「この◯社を銘柄コード欄に入れる」ボタンで銘柄一覧・個別分析へつなげられます。「銘柄一覧」タブにも「1単元（100株）」「予算内」の列があります。米国株の行は通貨が違うため「―」と表示します。スコアはテクニカル条件の一致度であり、的中を示すものではありません（未検証）。
- 仮想売買メモは永続保存されません。CSVを定期的にダウンロードして保管してください。保存したCSVは、仮想売買メモ画面の読み込み口から復元できます。
- フォワード登録・評価もCSVで保存・復元します。登録や評価の後は、未保存の警告が出ている間にCSVを保存してください。下の「全データのバックアップ」で、検証・メモ・フォワードのCSVを1つのZIPにまとめて保存できます。
- スキャンの登録では、現行の計算方法（V1）に加えて新しい計算方法（V2）も並行して記録し、「スキャン」タブの「V1・V2比較」で比べられます。V2は値動きの大きさで条件をならし、弱い銘柄は「下落注意」として方向の判定から外す方法です。V2は評価中のため、画面の表示や順位はV1のままです。十分な検証が終わるまで、自動で切り替えることはありません。V2で計算できなかった銘柄は記録を作らず、「V2未登録の理由」に理由を残します。
""")
    st.subheader("全データのバックアップ")
    st.write(
        "検証の記録と対象外集計、仮想売買メモ、フォワード登録と評価結果、V2未登録の理由、最新のスキャン結果を、"
        "1つのZIPにまとめて保存できます（データがあるものだけが含まれます）。"
    )
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if st.session_state.get("verify_records"):
            zf.writestr(
                "stock_ai_verify_records.csv",
                verify.records_to_csv(st.session_state.verify_records),
            )
        if st.session_state.get("verify_exclusions"):
            zf.writestr(
                "stock_ai_verify_exclusions.csv",
                verify.exclusions_to_csv(st.session_state.verify_exclusions),
            )
        journal_df = st.session_state.get("journal")
        if journal_df is not None and not journal_df.empty:
            zf.writestr(
                "stock_ai_journal.csv",
                journal_df.to_csv(index=False).encode("utf-8-sig"),
            )
        if st.session_state.get("fwd_records"):
            zf.writestr(
                "stock_ai_forward_records.csv",
                forward.records_to_csv(st.session_state.fwd_records),
            )
        if st.session_state.get("fwd_results"):
            zf.writestr(
                "stock_ai_forward_results.csv",
                forward.results_to_csv(st.session_state.fwd_results),
            )
        if st.session_state.get("fwd_v2_skipped"):
            zf.writestr(
                "stock_ai_v2_skipped.csv",
                forward.skipped_to_csv(st.session_state.fwd_v2_skipped),
            )
        if st.session_state.get("scan_meta"):
            zf.writestr(
                "stock_ai_scan.csv",
                scan.scan_to_csv(
                    st.session_state.scan_ranked, st.session_state.scan_excluded
                ),
            )
    st.download_button(
        "全データをZIPで保存",
        data=zip_buf.getvalue(),
        file_name="stock_ai_lab_backup.zip",
        mime="application/zip",
    )
    st.markdown("データ取得ライブラリ： [yfinance documentation](https://ranaroussi.github.io/yfinance/)")

st.caption("Stock AI Lab | 分析補助専用・自動発注なし")
