"""Phase B リスク計算UIの AppTest。合成データとモックのみ使用する。"""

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
        analysis, "fetch_history_bundle", lambda symbol, period="2y": (raw, raw.copy(), None)
    )
    monkeypatch.setattr(analysis, "fetch_history", lambda symbol, period="2y": (raw, None))
    monkeypatch.setattr(
        analysis, "resolve_company_name", lambda symbol, *_: "テスト銘柄"
    )
    st.cache_data.clear()


def test_jp_risk_calculator_form_displays_calculation(monkeypatch):
    _mock_app_data(monkeypatch)
    at = AppTest.from_file(APP_PATH).run(timeout=180)
    assert not at.exception

    inputs = {item.key: item for item in at.number_input}
    inputs["risk_amount_input_JP"].set_value(10_000)
    inputs["risk_entry_input_JP"].set_value(1_000)
    inputs["risk_stop_input_JP"].set_value(900)

    submit = next(item for item in at.button if item.label == "購入可能株数を計算")
    submit.click().run(timeout=180)

    assert not at.exception
    metrics = {item.label: item.value for item in at.metric}
    assert metrics["計算上の最大購入株数"] == "100 株"
    assert metrics["必要購入資金（円）"] == "100,000.00"
    assert metrics["想定最大損失（円）"] == "10,000.00"


def test_us_risk_inputs_are_separate_from_jp(monkeypatch):
    _mock_app_data(monkeypatch)
    at = AppTest.from_file(APP_PATH).run(timeout=180)
    assert not at.exception

    keys = {item.key for item in at.number_input}
    assert "risk_capital_input_JP" in keys
    assert "risk_capital_input_US" not in keys

    market = next(item for item in at.selectbox if item.label == "市場")
    market.set_value("米国株").run(timeout=180)
    assert not at.exception
    keys = {item.key for item in at.number_input}
    assert "risk_capital_input_US" in keys
    assert "risk_amount_input_US" in keys
