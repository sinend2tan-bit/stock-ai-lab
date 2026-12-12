"""市場切替を往復したときのリスク計算入力保持を検証するAppTest。

合成データとモックのみを使用し、ネットワーク・実データ取得は行わない。
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analysis
import analysis_quality

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def _mock_app_data(monkeypatch):
    n = 300
    closes = [100.0 + 0.1 * i for i in range(n)]
    idx = pd.bdate_range(end=pd.Timestamp.now(tz="Asia/Tokyo").date(), periods=n)
    raw = pd.DataFrame(
        {
            "Open": closes,
            "High": [v * 1.01 for v in closes],
            "Low": [v * 0.99 for v in closes],
            "Close": closes,
            "Volume": [1000.0] * n,
        },
        index=idx,
    )
    report = SimpleNamespace(
        to_dict=lambda: {
            "row_count": n,
            "rows_dropped_by_dropna": 0,
            "anomaly_count": 0,
            "warning_count": 0,
            "review_count": 0,
            "unverified_gap_count": 0,
            "missing_columns": [],
            "nat_count": 0,
            "duplicate_dates": [],
            "out_of_order": [],
            "future_dates": [],
            "price_issues": {},
            "volume_issues": {},
            "missing_per_column": {},
            "consecutive_missing_runs": [],
            "last_row_missing": False,
            "review_gaps": [],
            "unverified_gaps": [],
        }
    )
    monkeypatch.setattr(
        analysis_quality, "assess", lambda raw_, symbol: (report, [], None)
    )
    monkeypatch.setattr(
        analysis, "fetch_history_bundle",
        lambda symbol, period="2y": (raw, raw.copy(), None),
    )
    monkeypatch.setattr(
        analysis, "fetch_history", lambda symbol, period="2y": (raw, None)
    )
    monkeypatch.setattr(
        analysis, "resolve_company_name", lambda symbol, *_: "テスト銘柄"
    )
    st.cache_data.clear()


def _input(at, key):
    return next(item for item in at.number_input if item.key == key)


def _set_inputs(at, market_code, values):
    for field, value in values.items():
        _input(at, f"risk_{field}_input_{market_code}").set_value(value)


def _submit(at):
    submit = next(
        item for item in at.button if item.label == "購入可能株数を計算"
    )
    submit.click().run(timeout=180)
    assert not at.exception


def _switch_market(at, label):
    selector = next(item for item in at.selectbox if item.label == "市場")
    selector.set_value(label).run(timeout=180)
    assert not at.exception


def test_jp_and_us_risk_inputs_survive_market_switch_round_trip(monkeypatch):
    _mock_app_data(monkeypatch)
    at = AppTest.from_file(APP_PATH).run(timeout=180)
    assert not at.exception

    jp_values = {
        "capital": 250_000.0,
        "amount": 10_000.0,
        "entry": 1_000.0,
        "stop": 900.0,
    }
    us_values = {
        "capital": 20_000.0,
        "amount": 250.0,
        "entry": 50.0,
        "stop": 45.0,
    }

    # 計算ボタンを押さずに日本株側へ入力し、通常の再描画だけ行う。
    _set_inputs(at, "JP", jp_values)
    at.run(timeout=180)
    assert not at.exception

    # 計算ボタンを押さずに米国株へ切り替え、別の値を入力する。
    _switch_market(at, "米国株")
    _set_inputs(at, "US", us_values)
    at.run(timeout=180)
    assert not at.exception

    # 日本株へ戻したとき、日本株の値が米国株の値に置き換わらず保持される。
    _switch_market(at, "日本株")
    for field, expected in jp_values.items():
        assert _input(at, f"risk_{field}_input_JP").value == expected

    # 米国株へ戻しても、米国株側の値が独立して保持される。
    _switch_market(at, "米国株")
    for field, expected in us_values.items():
        assert _input(at, f"risk_{field}_input_US").value == expected
