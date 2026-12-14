"""app.py の AppTest スモーク。画面が例外なく描画されることを確認する。

ネットワークを使う取得は、失敗しても画面が壊れない設計のため、
取得の成否自体はここでは問わない。
"""

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import forward
import scoring_v2
from streamlit.testing.v1 import AppTest
from test_forward_v2 import pair, res

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")
SCAN_ID = "2026-10-19 15:30:00"
META = {"実行日時": SCAN_ID}


def scan_row(**overrides):
    row = {
        "区分": "ランキング", "順位": 1, "コード": "1000.T", "会社名": "テスト株",
        "業種": "テスト", "中期スコア": 4, "中期ラベル": "強い",
        "短期スコア": 3, "短期ラベル": "強い", "長期スコア": 1, "長期ラベル": "やや強い",
        "終値": 110.0, "選定理由": "中期条件", "警告・理由": "",
        "データ最終日": "2026-10-19", "本数": 300, "取得日時": SCAN_ID,
    }
    row.update(overrides)
    return row


def test_app_loads_without_exception():
    at = AppTest.from_file(APP_PATH).run(timeout=180)
    assert not at.exception
    subheaders = [s.value for s in at.subheader]
    assert "フォワード登録と事後評価" in subheaders


def test_app_renders_v1v2_comparison_with_seeded_records():
    v1 = forward.build_records([scan_row()], [], META, {})
    v2 = forward.build_records(
        [scan_row(中期スコア=-3)], [], META, {},
        scoring_version=2, direction_fn=scoring_v2.direction_from_score_v2,
    )
    results = [{
        "スキャンID": SCAN_ID, "コード": "1000.T", "評価営業日数": 20,
        "スコア仕様バージョン": 1, "状態": "評価済み", "リターンpct": 5.0,
        "TOPIX超過リターンpct": 4.0, "日経超過リターンpct": 4.5,
        "最大上昇率pct": 7.0, "最大下落率pct": -2.0,
    }]
    at = AppTest.from_file(APP_PATH)
    at.session_state["fwd_records"] = v1 + v2
    at.session_state["fwd_results"] = results
    at.run(timeout=180)
    assert not at.exception
    expander_labels = [e.label for e in at.expander]
    assert "V1・V2比較（新仕様の並行評価）" in expander_labels


def test_app_dual_registration_from_seeded_scan():
    import pandas as pd

    dates = list(pd.bdate_range(start="2025-10-01", periods=300, tz="Asia/Tokyo"))
    closes = [100.0 + 0.1 * i for i in range(300)]
    frame = pd.DataFrame(
        {"Open": closes, "High": [c + 1.0 for c in closes],
         "Low": [c - 1.0 for c in closes], "Close": closes, "Volume": [1000] * 300},
        index=pd.DatetimeIndex(dates),
    )
    base_date = str(dates[-1].date())
    at = AppTest.from_file(APP_PATH)
    at.session_state["scan_ranked"] = [scan_row(データ最終日=base_date)]
    at.session_state["scan_excluded"] = []
    at.session_state["scan_meta"] = {
        "実行日時": SCAN_ID, "対象銘柄数": 1, "ランキング件数": 1,
        "参考外件数": 0, "取得期間": "2y",
    }
    at.session_state["scan_frames"] = {"1000.T": frame}
    at.run(timeout=180)
    assert not at.exception
    register = [
        b for b in at.button if "フォワード登録する" in (b.label or "")
    ]
    assert len(register) == 1
    register[0].click().run(timeout=180)
    assert not at.exception
    records = at.session_state["fwd_records"]
    versions = sorted({int(r["スコア仕様バージョン"]) for r in records})
    assert versions == [1, 2]
    assert "V1 1 件・V2 1 件" in at.session_state["fwd_register_note"]


def _find_gate_dataframe(at):
    for element in at.dataframe:
        value = element.value
        if list(value.columns) == ["項目", "基準", "実績", "判定"]:
            return value
    return None


def test_gate_table_shows_dash_for_unevaluated_hit_rates():
    """未評価のゲート項目は実績に "(None, None)" と出さず「－」にする。"""
    v1 = forward.build_records([scan_row()], [], META, {})
    v2 = forward.build_records(
        [scan_row(中期スコア=-3)], [], META, {},
        scoring_version=2, direction_fn=scoring_v2.direction_from_score_v2,
    )
    at = AppTest.from_file(APP_PATH)
    at.session_state["fwd_records"] = v1 + v2
    at.session_state["fwd_results"] = []
    at.run(timeout=180)
    assert not at.exception
    gate_df = _find_gate_dataframe(at)
    assert gate_df is not None
    actuals = [str(v) for v in gate_df["実績"]]
    assert not any("(None" in v for v in actuals)
    hit_row = gate_df[gate_df["項目"].str.contains("非劣性")]
    assert len(hit_row) == 1
    assert hit_row["実績"].iloc[0] == "－"


def test_gate_dependence_warning_without_other_symbol():
    """依存警告で比較できる他銘柄が無いときは「None%」と出さない。"""
    records, results = [], []
    for k in range(20):
        scan_id = f"2026-{1 + k // 4:02d}-{1 + (k % 4) * 7:02d} 15:30:00"
        records += pair(scan_id, "A.T", "下落", "下落注意")
        results.append(res(scan_id, "A.T", 20, 1, 3.0, exc=2.0))
    at = AppTest.from_file(APP_PATH)
    at.session_state["fwd_records"] = records
    at.session_state["fwd_results"] = results
    at.run(timeout=180)
    assert not at.exception
    warnings_text = " ".join(str(w.value) for w in at.warning)
    assert "None%" not in warnings_text
    assert "算出不可" in warnings_text


def test_journal_first_entry_no_future_warning():
    """仮想売買メモの初回追加で pandas の FutureWarning が出ない。"""
    at = AppTest.from_file(APP_PATH).run(timeout=180)
    assert not at.exception
    submit = [b for b in at.button if (b.label or "") == "メモを追加"]
    assert len(submit) == 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        submit[0].click().run(timeout=180)
    assert not at.exception
    assert len(at.session_state["journal"]) == 1
    concat_warnings = [
        str(w.message) for w in caught
        if issubclass(w.category, FutureWarning)
        and "concatenation" in str(w.message)
    ]
    assert concat_warnings == []


def _scan_frame(at):
    for element in at.dataframe:
        frame = element.value
        if hasattr(frame, "columns") and {"順位", "コード", "1単元（100株）", "中期スコア"}.issubset(frame.columns):
            return frame
    raise AssertionError("scan dataframe with budget columns was not rendered")


WATCHLIST_COLUMNS = [
    "順位", "コード", "会社名", "終値", "1単元（100株）", "中期ラベル",
]


def _scan_watchlist_frame(at):
    for element in at.dataframe:
        frame = element.value
        if hasattr(frame, "columns") and list(frame.columns) == WATCHLIST_COLUMNS:
            return frame
    return None


def _seed_two_scan_rows(at):
    at.session_state["scan_ranked"] = [
        scan_row(),
        scan_row(順位=2, コード="2000.T", 会社名="高値株", 終値=2500.0),
    ]
    at.session_state["scan_excluded"] = []
    at.session_state["scan_meta"] = {
        "実行日時": SCAN_ID, "対象銘柄数": 2, "ランキング件数": 2,
        "参考外件数": 0, "取得期間": "2y",
    }
    at.session_state["scan_frames"] = {}


def test_budget_input_defaults_to_100000():
    at = AppTest.from_file(APP_PATH).run(timeout=180)
    assert not at.exception
    inputs = [n for n in at.number_input if n.key == "budget_jpy"]
    assert len(inputs) == 1
    assert inputs[0].value == 100_000


def test_scan_table_shows_budget_columns():
    at = AppTest.from_file(APP_PATH)
    _seed_two_scan_rows(at)
    at.run(timeout=180)
    assert not at.exception
    frame = _scan_frame(at)
    assert len(frame) == 2
    first = frame.iloc[0]
    assert first["1単元（100株）"] == 11_000.0
    assert first["予算内"] == "○"
    second = frame.iloc[1]
    assert second["1単元（100株）"] == 250_000.0
    assert second["予算内"] == "―"


def test_scan_budget_only_filter_hides_unaffordable_rows():
    at = AppTest.from_file(APP_PATH)
    _seed_two_scan_rows(at)
    at.run(timeout=180)
    assert not at.exception
    toggles = [c for c in at.checkbox if c.key == "scan_budget_only"]
    assert len(toggles) == 1
    toggles[0].set_value(True).run(timeout=180)
    assert not at.exception
    frame = _scan_frame(at)
    assert len(frame) == 1
    assert frame.iloc[0]["コード"] == "1000.T"
    # 絞り込みは表示だけ。元のスキャン結果は2件のまま。
    assert len(at.session_state["scan_ranked"]) == 2


def test_summary_metrics_reflect_scan_and_budget():
    at = AppTest.from_file(APP_PATH)
    _seed_two_scan_rows(at)
    at.run(timeout=180)
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["スキャン最終実行"] == SCAN_ID
    assert metrics["予算内で買える銘柄"] == "1 件"
    assert metrics["フォワード登録"] == "0 件"
    assert metrics["検証記録"] == "0 件"


def test_summary_metrics_without_scan_are_honest():
    at = AppTest.from_file(APP_PATH).run(timeout=180)
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["スキャン最終実行"] == "未実行"
    assert metrics["予算内で買える銘柄"] == "―"


def test_watchlist_shows_top_affordable_only():
    at = AppTest.from_file(APP_PATH)
    _seed_two_scan_rows(at)
    at.run(timeout=180)
    assert not at.exception
    frame = _scan_watchlist_frame(at)
    assert frame is not None
    assert len(frame) == 1
    first = frame.iloc[0]
    assert first["コード"] == "1000.T"
    assert first["1単元（100株）"] == 11_000.0
    assert first["中期ラベル"] == "強い"
    # 予算外の行は監視リストに出ない
    assert "2000.T" not in list(frame["コード"])


def test_watchlist_apply_button_sets_symbols():
    at = AppTest.from_file(APP_PATH)
    _seed_two_scan_rows(at)
    at.run(timeout=180)
    assert not at.exception
    buttons = [b for b in at.button if b.label == "この1社を銘柄コード欄に入れる"]
    assert len(buttons) == 1
    buttons[0].click().run(timeout=180)
    assert not at.exception
    assert at.session_state["symbols_text_日本株"] == "1000.T"


def test_watchlist_hidden_when_none_affordable():
    at = AppTest.from_file(APP_PATH)
    at.session_state["scan_ranked"] = [
        scan_row(順位=1, コード="2000.T", 会社名="高値株", 終値=2500.0),
    ]
    at.session_state["scan_excluded"] = []
    at.session_state["scan_meta"] = {
        "実行日時": SCAN_ID, "対象銘柄数": 1, "ランキング件数": 1,
        "参考外件数": 0, "取得期間": "2y",
    }
    at.session_state["scan_frames"] = {}
    at.run(timeout=180)
    assert not at.exception
    assert _scan_watchlist_frame(at) is None
    buttons = [b for b in at.button if b.label.endswith("社を銘柄コード欄に入れる")]
    assert buttons == []


def _watchlist_frame(at):
    for element in at.dataframe:
        frame = element.value
        if hasattr(frame, "columns") and {"銘柄", "状態"}.issubset(frame.columns):
            return frame
    raise AssertionError("watchlist dataframe was not rendered")


def test_watchlist_shows_no_data_for_successful_empty_response(monkeypatch):
    import pandas as pd
    import streamlit as st
    import analysis

    def empty_response(_symbol, _period):
        return (
            pd.DataFrame(),
            pd.DataFrame(),
            analysis.NO_DATA_ERROR_PREFIX + "テスト用の空レスポンス",
        )

    monkeypatch.setattr(analysis, "fetch_history_bundle", empty_response)
    monkeypatch.setattr(analysis, "resolve_company_name", lambda _symbol, *_: "テスト銘柄")
    st.cache_data.clear()

    at = AppTest.from_file(APP_PATH)
    at.session_state["symbols_text_日本株"] = "7203.T"
    at.run(timeout=180)

    assert not at.exception, f"app raised: {[e.value for e in at.exception]}"
    frame = _watchlist_frame(at)
    assert len(frame) == 1
    assert frame.iloc[0]["状態"] == "データなし"


def test_watchlist_keeps_fetch_exception_separate_from_no_data(monkeypatch):
    import pandas as pd
    import streamlit as st
    import analysis

    def failed_fetch(_symbol, _period):
        return (
            pd.DataFrame(),
            pd.DataFrame(),
            "データ取得でエラーが発生しました（TimeoutError: test）",
        )

    monkeypatch.setattr(analysis, "fetch_history_bundle", failed_fetch)
    monkeypatch.setattr(analysis, "resolve_company_name", lambda _symbol, *_: "テスト銘柄")
    st.cache_data.clear()

    at = AppTest.from_file(APP_PATH)
    at.session_state["symbols_text_日本株"] = "7203.T"
    at.run(timeout=180)

    assert not at.exception, f"app raised: {[e.value for e in at.exception]}"
    frame = _watchlist_frame(at)
    assert len(frame) == 1
    assert frame.iloc[0]["状態"] == "取得失敗"
