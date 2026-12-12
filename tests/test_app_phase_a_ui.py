"""Phase A UI改善（2026-12-12）の AppTest。

対象：概要カード、ウォッチリストのカード表示切替、個別分析の
MACD表示とチャート表示切替、スキャンから個別分析への導線案内。
取得はモックし、実通信・実データ取得はしない。分析ロジック・
スコア・ランキングの変更は対象外。
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analysis
import analysis_quality
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")
SCAN_ID = "2026-10-19 15:30:00"


def _clean_report_dict(n):
    return {
        "row_count": n, "rows_dropped_by_dropna": 0,
        "anomaly_count": 0, "warning_count": 0, "review_count": 0,
        "unverified_gap_count": 0, "missing_columns": [], "nat_count": 0,
        "duplicate_dates": [], "out_of_order": [], "future_dates": [],
        "price_issues": {}, "volume_issues": {}, "missing_per_column": {},
        "consecutive_missing_runs": [], "last_row_missing": False,
        "review_gaps": [], "unverified_gaps": [],
    }


def _mock_successful_fetch(monkeypatch, last_close=100.0):
    n = 300
    closes = [last_close + 0.1 * i for i in range(n)]
    idx = pd.bdate_range(end=pd.Timestamp.now(tz="Asia/Tokyo").date(), periods=n)
    raw = pd.DataFrame(
        {
            "Open": closes,
            "High": [c * 1.01 for c in closes],
            "Low": [c * 0.99 for c in closes],
            "Close": closes,
            "Volume": [1000.0] * n,
        },
        index=idx,
    )
    report_obj = SimpleNamespace(to_dict=lambda: _clean_report_dict(n))
    monkeypatch.setattr(
        analysis_quality, "assess", lambda raw_, symbol: (report_obj, [], None)
    )
    monkeypatch.setattr(
        analysis, "fetch_history_bundle", lambda s, p="2y": (raw, raw.copy(), None)
    )
    monkeypatch.setattr(
        analysis, "fetch_history", lambda s, p="2y": (raw, None)
    )
    monkeypatch.setattr(
        analysis, "resolve_company_name", lambda _symbol, *_: "テスト銘柄"
    )
    st.cache_data.clear()


def test_summary_cards_and_six_tabs_kept(monkeypatch):
    _mock_successful_fetch(monkeypatch)
    at = AppTest.from_file(APP_PATH).run(timeout=180)
    assert not at.exception
    assert [t.label for t in at.tabs] == [
        "スキャン", "銘柄一覧", "個別分析", "仮想売買メモ", "検証", "使い方・注意",
    ]
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["スキャン最終実行"] == "未実行"
    assert metrics["予算内で買える銘柄"] == "―"
    assert "フォワード登録" in metrics
    assert "検証記録" in metrics


def test_watchlist_card_view_toggle(monkeypatch):
    _mock_successful_fetch(monkeypatch)
    at = AppTest.from_file(APP_PATH).run(timeout=180)
    assert not at.exception
    radios = [r for r in at.radio if r.key == "watchlist_view_mode"]
    assert len(radios) == 1
    radios[0].set_value("カード").run(timeout=180)
    assert not at.exception
    markdown = "\n".join(m.value for m in at.markdown)
    assert "5401.T" in markdown
    metrics = {m.label for m in at.metric}
    assert "終値" in metrics
    assert "予算内" in metrics


def test_detail_shows_macd_and_chart_toggles(monkeypatch):
    _mock_successful_fetch(monkeypatch)
    at = AppTest.from_file(APP_PATH).run(timeout=180)
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert "MACD / Signal" in metrics
    assert metrics["MACD / Signal"] != "—"
    assert "RSI(14)" in metrics
    keys = {c.key for c in at.checkbox}
    assert "detail_show_ema" in keys
    assert "detail_show_subcharts" in keys
    # 表示切替を切っても例外なく描画される
    toggle = [c for c in at.checkbox if c.key == "detail_show_subcharts"][0]
    toggle.set_value(False).run(timeout=180)
    assert not at.exception


def test_scan_guidance_to_detail(monkeypatch):
    _mock_successful_fetch(monkeypatch)
    at = AppTest.from_file(APP_PATH)
    at.session_state["scan_ranked"] = [{
        "区分": "ランキング", "順位": 1, "コード": "1000.T",
        "会社名": "テスト株", "業種": "テスト", "中期スコア": 4,
        "中期ラベル": "強い", "短期スコア": 3, "短期ラベル": "強い",
        "長期スコア": 1, "長期ラベル": "やや強い", "終値": 110.0,
        "選定理由": "中期条件 / 出来高", "警告・理由": "",
        "データ最終日": "2026-10-19", "本数": 300, "取得日時": SCAN_ID,
    }]
    at.session_state["scan_excluded"] = []
    at.session_state["scan_meta"] = {
        "実行日時": SCAN_ID, "対象銘柄数": 1, "ランキング件数": 1,
        "参考外件数": 0, "取得期間": "2y",
    }
    at.session_state["scan_frames"] = {}
    at.run(timeout=180)
    assert not at.exception
    captions = "\n".join(c.value for c in at.caption)
    assert "個別分析" in captions
    assert "行を選ぶ" in captions


def test_scan_dataframe_row_selection_updates_detail_symbol(monkeypatch):
    """選択イベントが個別分析の対象銘柄へ反映されることを確認する。"""
    _mock_successful_fetch(monkeypatch)
    at = AppTest.from_file(APP_PATH)
    at.session_state["scan_ranked"] = [{
        "区分": "ランキング", "順位": 1, "コード": "1000.T",
        "会社名": "テスト株", "業種": "テスト", "中期スコア": 4,
        "中期ラベル": "強い", "短期スコア": 3, "短期ラベル": "強い",
        "長期スコア": 1, "長期ラベル": "やや強い", "終値": 110.0,
        "選定理由": "中期条件 / 出来高", "警告・理由": "",
        "データ最終日": "2026-10-19", "本数": 300, "取得日時": SCAN_ID,
    }]
    at.session_state["scan_excluded"] = []
    at.session_state["scan_meta"] = {
        "実行日時": SCAN_ID, "対象銘柄数": 1, "ランキング件数": 1,
        "参考外件数": 0, "取得期間": "2y",
    }
    at.session_state["scan_frames"] = {}
    # AppTestではブラウザ上の行クリックを再現できないため、
    # Streamlitが定義するDataframeStateと同じselection stateを注入する。
    at.session_state["scan_ranked_df"] = {"selection": {"rows": [0]}}

    at.run(timeout=180)
    assert not at.exception
    assert at.session_state["selected_symbol_日本株"] == "1000.T"
    detail_selector = next(
        item for item in at.selectbox if item.label == "詳しく分析する銘柄"
    )
    assert detail_selector.value == "1000.T"
