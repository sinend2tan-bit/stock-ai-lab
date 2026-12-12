"""市場切替時の割合指定モード・入力保持を検証するAppTest。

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


def _radio(at, key):
    return next(item for item in at.radio if item.key == key)


def _number(at, key):
    return next(item for item in at.number_input if item.key == key)


def _switch_market(at, label):
    next(item for item in at.selectbox if item.label == "市場").set_value(label).run(
        timeout=180
    )
    assert not at.exception


def _set_percent_mode(at, market_code, value):
    _radio(at, f"risk_mode_choice_{market_code}").set_value(
        "資金に対する割合"
    ).run(timeout=180)
    assert not at.exception
    _number(at, f"risk_percent_input_{market_code}").set_value(value).run(
        timeout=180
    )
    assert not at.exception


def test_percent_mode_and_values_survive_jp_us_round_trip(monkeypatch):
    _mock_app_data(monkeypatch)
    at = AppTest.from_file(APP_PATH).run(timeout=180)
    assert not at.exception

    _set_percent_mode(at, "JP", 2.5)
    _switch_market(at, "米国株")
    _set_percent_mode(at, "US", 1.25)

    _switch_market(at, "日本株")
    assert _radio(at, "risk_mode_choice_JP").value == "資金に対する割合"
    assert _number(at, "risk_percent_input_JP").value == 2.5

    _switch_market(at, "米国株")
    assert _radio(at, "risk_mode_choice_US").value == "資金に対する割合"
    assert _number(at, "risk_percent_input_US").value == 1.25
