"""個別分析タブの品質診断表示（AppTest）。

取得は analysis の関数をモックして実通信をしない。診断表示が出ることと、
診断があってもスコア表示が従来どおり出ることを確認する。
画面の目視確認ではなく、AppTest 上の要素テキストによる確認である。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analysis
import data_quality
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def _frame(n=120):
    closes = [100.0 + i for i in range(n)]
    idx = pd.bdate_range(end=pd.Timestamp.now(tz="Asia/Tokyo").date(), periods=n)
    return pd.DataFrame(
        {
            "Open": closes,
            "High": [c * 1.01 for c in closes],
            "Low": [c * 0.99 for c in closes],
            "Close": closes,
            "Volume": [1000.0] * n,
        },
        index=idx,
    )


def _all_text(at):
    texts = []
    for attr in ("markdown", "caption", "write", "warning", "error", "info", "success"):
        for element in getattr(at, attr, []):
            texts.append(str(element.value))
    return texts


def test_detail_tab_shows_diagnosis_and_scores(monkeypatch):
    raw = _frame()
    raw.iloc[10, raw.columns.get_loc("Volume")] = 0.0  # 警告候補
    raw.iloc[20, raw.columns.get_loc("High")] = 1.0  # 異常候補
    clean = raw.copy()
    monkeypatch.setattr(
        analysis, "fetch_history_bundle", lambda s, p="2y": (raw, clean, None)
    )
    monkeypatch.setattr(analysis, "fetch_history", lambda s, p="2y": (clean, None))
    st.cache_data.clear()
    at = AppTest.from_file(APP_PATH).run(timeout=180)
    assert not at.exception
    texts = _all_text(at)
    assert any("データ品質診断（取得直後データ）" in t for t in texts)
    assert any("異常候補" in t and "件あります" in t for t in texts)
    assert any("売買シグナルではありません" in t for t in texts)
    # OHLC矛盾はblockingなので、価格チャートは残してもスコアは公開しない。
    metric_labels = [m.label for m in at.metric]
    assert "条件スコア" not in metric_labels
    assert any("スコア判定は保留" in t for t in texts)


def test_detail_tab_missing_volume_column_is_warning_not_score_block(monkeypatch):
    raw = _frame().drop(columns=["Volume"])
    err = "取得したデータに必要な列（始値・高値・安値・終値・出来高）がそろっていません。"
    monkeypatch.setattr(
        analysis, "fetch_history_bundle", lambda s, p="2y": (raw, pd.DataFrame(), err)
    )
    monkeypatch.setattr(analysis, "fetch_history", lambda s, p="2y": (pd.DataFrame(), err))
    st.cache_data.clear()
    at = AppTest.from_file(APP_PATH).run(timeout=180)
    assert not at.exception
    texts = _all_text(at)
    assert any("出来高" in t for t in texts)
    assert any("データ品質診断（取得直後データ）" in t for t in texts)
    # Current indicators are price-only: absent Volume remains unknown, not zero,
    # and does not suppress otherwise valid OHLC analysis.
    metric_labels = [m.label for m in at.metric]
    assert "条件スコア" in metric_labels
    assert not any("スコア判定を保留" in t for t in texts)

def test_watchlist_missing_volume_column_is_warning_only(monkeypatch):
    raw = _frame().drop(columns=["Volume"])
    err = "取得したデータに必要な列（始値・高値・安値・終値・出来高）がそろっていません。"
    monkeypatch.setattr(
        analysis, "fetch_history_bundle", lambda s, p="2y": (raw, pd.DataFrame(), err)
    )
    monkeypatch.setattr(analysis, "fetch_history", lambda s, p="2y": (pd.DataFrame(), err))
    st.cache_data.clear()
    at = AppTest.from_file(APP_PATH).run(timeout=180)
    assert not at.exception
    assert any("出来高列なし" in str(element.value) for element in at.dataframe)
    assert not any("品質保留" in str(element.value) for element in at.dataframe)


def test_detail_tab_diagnosis_failure_shows_unavailable(monkeypatch):
    # 診断自体が失敗した場合は正常扱いにせず「診断不能」と表示し、
    # fail-closedでスコアも保留する。
    raw = _frame()
    clean = raw.copy()

    def _raise(*args, **kwargs):
        raise ValueError("診断テスト用の失敗")

    monkeypatch.setattr(data_quality, "diagnose_history", _raise)
    monkeypatch.setattr(
        analysis, "fetch_history_bundle", lambda s, p="2y": (raw, clean, None)
    )
    monkeypatch.setattr(analysis, "fetch_history", lambda s, p="2y": (clean, None))
    st.cache_data.clear()
    at = AppTest.from_file(APP_PATH).run(timeout=180)
    assert not at.exception
    texts = _all_text(at)
    assert any("データ品質診断（取得直後データ）" in t for t in texts)
    assert any("診断不能" in t for t in texts)
    metric_labels = [m.label for m in at.metric]
    assert "条件スコア" not in metric_labels


def test_detail_tab_diagnoses_raw_not_clean(monkeypatch):
    # 診断対象は clean ではなく raw：履歴中の欠損行は警告として数える。
    raw = _frame()
    raw.iloc[15, raw.columns.get_loc("Close")] = np.nan
    clean = raw.dropna().copy()
    assert len(raw) == 120 and len(clean) == 119
    monkeypatch.setattr(
        analysis, "fetch_history_bundle", lambda s, p="2y": (raw, clean, None)
    )
    monkeypatch.setattr(analysis, "fetch_history", lambda s, p="2y": (clean, None))
    st.cache_data.clear()
    at = AppTest.from_file(APP_PATH).run(timeout=180)
    assert not at.exception
    texts = _all_text(at)
    assert any("欠損行（dropna除外候補）：1行" in t for t in texts)
    metric_labels = [m.label for m in at.metric]
    assert "条件スコア" in metric_labels


def test_detail_tab_fetches_bundle_once(monkeypatch):
    # 一覧の3銘柄（初期値＝監視銘柄）を各1回取得し、個別分析は選択銘柄のキャッシュを再利用する。
    raw = _frame()
    clean = raw.copy()
    calls = []

    def _bundle(symbol, period="2y"):
        calls.append((symbol, period))
        return raw, clean, None

    monkeypatch.setattr(analysis, "fetch_history_bundle", _bundle)
    monkeypatch.setattr(analysis, "fetch_history", lambda s, p="2y": (clean, None))
    st.cache_data.clear()
    at = AppTest.from_file(APP_PATH).run(timeout=180)
    assert not at.exception
    assert len(calls) == 5
    assert {symbol for symbol, _period in calls} == {"5401.T", "3661.T", "3556.T", "5246.T", "5955.T"}
