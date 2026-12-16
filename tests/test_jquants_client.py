"""jquants_lab.client の単体テスト。合成データ + フェイク transport のみ。

ネットワークは使わない。APIキー未設定時の fail closed、ページング、
重複排除、429 の待機・再開と上限停止を検証する。
"""

import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jquants_lab.client import (
    ConflictingDuplicateRecordError,
    JQuantsApiError,
    JQuantsClient,
    JQuantsConfig,
    MissingApiKeyError,
    PaginationError,
    RateLimitError,
    TransportResponse,
    _NoRedirectHandler,
    _extract_records,
    _decode_json_payload,
    dedupe_records,
)
from jquants_lab.synthetic import make_daily_bars

TEST_KEY = "synthetic-test-key-do-not-use"


class FakeTransport:
    """キュー式フェイク。呼び出し回数と受け取ったヘッダーを記録する。"""

    def __init__(self, responses, clock=None):
        self._responses = list(responses)
        self._clock = clock
        self.calls = []
        self.request_times = []

    def __call__(self, method, url, headers, params):
        self.calls.append(
            {"method": method, "url": url, "headers": dict(headers), "params": dict(params)}
        )
        if self._clock is not None:
            self.request_times.append(self._clock())
        if not self._responses:
            raise AssertionError("FakeTransport: no more queued responses")
        return self._responses.pop(0)


class FakeClock:
    """sleepで単調時刻を進める決定的な時計。"""

    def __init__(self):
        self.now = 0.0
        self.waits = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.now += seconds


def make_client(transport, **kwargs):
    kwargs.setdefault("sleeper", lambda seconds: None)
    config = JQuantsConfig(api_key=TEST_KEY)
    return JQuantsClient(config, transport=transport, **kwargs)


def page(records, pagination_key=None):
    body = {"data": records}
    if pagination_key is not None:
        body["pagination_key"] = pagination_key
    return TransportResponse(200, body, {})


# --- fail closed -------------------------------------------------------


def test_missing_env_var_raises_and_message_has_no_key_slot():
    with pytest.raises(MissingApiKeyError):
        JQuantsConfig.from_env({})
    with pytest.raises(MissingApiKeyError):
        JQuantsConfig.from_env({"JQUANTS_API_KEY": "   "})


def test_client_requires_config_with_key():
    # キーなしでは設定オブジェクト自体が作れない経路を確認する
    with pytest.raises(MissingApiKeyError):
        JQuantsConfig.from_env({"JQUANTS_API_KEY": ""})


def test_env_var_is_read_when_present():
    config = JQuantsConfig.from_env({"JQUANTS_API_KEY": TEST_KEY})
    assert config.api_key == TEST_KEY
    assert config.base_url == "https://api.jquants.com"
    assert TEST_KEY not in repr(config)


def test_config_rejects_blank_key_when_constructed_directly():
    with pytest.raises(MissingApiKeyError):
        JQuantsConfig(api_key="   ")


def test_extract_records_rejects_non_object_entries():
    with pytest.raises(JQuantsApiError, match="non-object record"):
        _extract_records({"data": [None]}, "data")


def test_dedupe_does_not_merge_records_with_blank_key_fields():
    rows = [
        {"Date": "", "Code": "", "Close": 100.0},
        {"Date": "", "Code": "", "Close": 101.0},
    ]
    unique, duplicates = dedupe_records(rows, ("Date", "Code"))
    assert duplicates == 0
    assert len(unique) == 2


def test_redirect_handler_refuses_to_forward_api_key():
    import urllib.request

    request = urllib.request.Request(
        "https://api.jquants.com/v2/equities/bars/daily",
        headers={"x-api-key": TEST_KEY},
    )
    handler = _NoRedirectHandler()
    assert handler.redirect_request(
        request,
        None,
        302,
        "Found",
        {},
        "https://attacker.example/collect",
    ) is None


def test_rejects_untrusted_base_url():
    with pytest.raises(ValueError, match="official HTTPS endpoint"):
        JQuantsConfig.from_env({
            "JQUANTS_API_KEY": TEST_KEY,
            "JQUANTS_BASE_URL": "https://attacker.example",
        })
    with pytest.raises(ValueError, match="official HTTPS endpoint"):
        JQuantsConfig(api_key=TEST_KEY, base_url="http://api.jquants.com")


# --- basic fetch / pagination ------------------------------------------


def test_single_page_fetch():
    bars = make_daily_bars(days=2)
    transport = FakeTransport([page(bars)])
    client = make_client(transport)
    result = client.get_daily_bars("2024-01-09")
    assert result.pages_fetched == 1
    assert len(result.records) == len(bars)
    assert result.duplicates_removed == 0
    assert transport.calls[0]["headers"]["x-api-key"] == TEST_KEY
    assert transport.calls[0]["params"] == {"date": "2024-01-09"}


def test_daily_v2_abbreviated_fields_are_normalized():
    raw = {
        "Date": "2024-01-09",
        "Code": "7203",
        "O": 100.0,
        "H": 105.0,
        "L": 99.0,
        "C": 103.0,
        "Vo": 1000,
        "AdjO": 100.0,
        "AdjH": 105.0,
        "AdjL": 99.0,
        "AdjC": 103.0,
        "AdjVo": 1000,
        "AdjFactor": 1.0,
    }
    client = make_client(FakeTransport([page([raw])]))
    record = client.get_daily_bars("2024-01-09").records[0]
    assert record["Open"] == 100.0
    assert record["High"] == 105.0
    assert record["Low"] == 99.0
    assert record["Close"] == 103.0
    assert record["AdjustmentClose"] == 103.0
    assert record["AdjustmentFactor"] == 1.0


def test_master_v2_abbreviated_fields_are_normalized():
    raw = {"Date": "2024-01-09", "Code": "7203", "CoName": "トヨタ", "MktNm": "プライム"}
    client = make_client(FakeTransport([page([raw])]))
    record = client.get_listed_info(date="2024-01-09").records[0]
    assert record["CompanyName"] == "トヨタ"
    assert record["Market"] == "プライム"


def test_financial_v2_abbreviated_fields_are_normalized():
    raw = {
        "DiscDate": "2024-02-09",
        "DiscNo": "SYN-7203-001",
        "Code": "7203",
        "DocType": "決算短信",
    }
    client = make_client(FakeTransport([page([raw])]))
    record = client.get_financial_summary(code="7203", date="2024-02-09").records[0]
    assert record["DisclosedDate"] == "2024-02-09"
    assert record["DisclosureNumber"] == "SYN-7203-001"
    assert record["TypeOfDocument"] == "決算短信"


@pytest.mark.parametrize(
    "bad_date", ["2024-02-30", "2024-W01-1", "2024/01/09", " 2024-01-09", ""]
)
def test_listed_info_rejects_invalid_date_before_transport(bad_date):
    transport = FakeTransport([])
    client = make_client(transport)

    with pytest.raises(ValueError):
        client.get_listed_info(date=bad_date)

    assert transport.calls == []


def test_listed_info_normalizes_compact_date_before_transport():
    transport = FakeTransport([page([])])
    client = make_client(transport)

    client.get_listed_info(date="20240109")

    assert transport.calls[0]["params"] == {"date": "2024-01-09"}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"code": " 7203 "},
        {"code": ""},
        {"code": 7203},
        {"code": "130a"},
        {"code": "日本語"},
        {"code": "%31%33%30A"},
        {"code": "\\x130A"},
        {"code": "ABCD"},
        {"code": "130B"},
        {"code": "1B00"},
        {"code": "130a"},
        {"code": "7203B"},
        {"code": "A130"},
        {"date": "2024-02-30"},
        {"date": "2024-W01-1"},
        {"code": "7203", "date": "２０２４-０１-０９"},
    ],
)
def test_financial_summary_rejects_invalid_code_or_date_before_transport(kwargs):
    transport = FakeTransport([])
    client = make_client(transport)

    with pytest.raises(ValueError):
        client.get_financial_summary(**kwargs)

    assert transport.calls == []


def test_financial_summary_normalizes_compact_date_before_transport():
    transport = FakeTransport([page([])])
    client = make_client(transport)

    client.get_financial_summary(code="7203", date="20240209")

    assert transport.calls[0]["params"] == {"code": "7203", "date": "2024-02-09"}


def test_repeated_numeric_pagination_key_raises():
    bars = make_daily_bars(days=1)
    transport = FakeTransport([
        TransportResponse(200, {"data": bars, "pagination_key": 1}, {}),
        TransportResponse(200, {"data": bars, "pagination_key": 1}, {}),
    ])
    client = make_client(transport)
    with pytest.raises(PaginationError):
        client.get_daily_bars("2024-01-09")


def test_pagination_follows_key_until_absent():
    bars = make_daily_bars(days=2)
    half = len(bars) // 2
    transport = FakeTransport(
        [page(bars[:half], pagination_key="k1"), page(bars[half:])]
    )
    client = make_client(transport)
    result = client.get_daily_bars("2024-01-09")
    assert result.pages_fetched == 2
    assert len(result.records) == len(bars)
    assert transport.calls[1]["params"]["pagination_key"] == "k1"
    assert [entry["records"] for entry in result.request_log] == [half, len(bars) - half]


def test_overlapping_pages_are_deduped():
    bars = make_daily_bars(days=2)
    overlap = bars[:3]
    transport = FakeTransport(
        [page(bars, pagination_key="k1"), page(overlap)]
    )
    client = make_client(transport)
    result = client.get_daily_bars("2024-01-09")
    assert result.duplicates_removed == 3
    assert len(result.records) == len(bars)


def test_repeated_pagination_key_raises():
    bars = make_daily_bars(days=1)
    transport = FakeTransport(
        [page(bars, pagination_key="k1"), page(bars, pagination_key="k1")]
    )
    client = make_client(transport)
    with pytest.raises(PaginationError):
        client.get_daily_bars("2024-01-09")


def test_max_pages_cap_raises():
    bars = make_daily_bars(days=1)
    transport = FakeTransport(
        [page(bars, pagination_key=f"k{i}") for i in range(10)]
    )
    client = make_client(transport, max_pages=3)
    with pytest.raises(PaginationError):
        client.get_daily_bars("2024-01-09")


def test_empty_page_with_key_is_anomaly_not_error():
    bars = make_daily_bars(days=1)
    transport = FakeTransport([page([], pagination_key="k1"), page(bars)])
    client = make_client(transport)
    result = client.get_daily_bars("2024-01-09")
    assert len(result.records) == len(bars)
    assert result.anomalies


# --- 429 handling --------------------------------------------------------


def test_429_then_success_waits_and_retries():
    bars = make_daily_bars(days=1)
    waits = []
    transport = FakeTransport(
        [TransportResponse(429, {}, {}), page(bars)]
    )
    client = make_client(transport, sleeper=waits.append)
    result = client.get_daily_bars("2024-01-09")
    assert len(result.records) == len(bars)
    assert waits == [60.0]  # 既定の待機 (Free は最低1分待つ)


def test_429_short_retry_after_cannot_reduce_minimum_wait():
    bars = make_daily_bars(days=1)
    waits = []
    transport = FakeTransport(
        [TransportResponse(429, {}, {"Retry-After": "5"}), page(bars)]
    )
    client = make_client(transport, sleeper=waits.append)
    client.get_daily_bars("2024-01-09")
    assert waits == [60.0]


def test_429_respects_retry_after_when_longer_than_minimum():
    bars = make_daily_bars(days=1)
    waits = []
    transport = FakeTransport(
        [TransportResponse(429, {}, {"Retry-After": "120"}), page(bars)]
    )
    client = make_client(transport, sleeper=waits.append)
    client.get_daily_bars("2024-01-09")
    assert waits == [120.0]


def test_429_custom_wait_cannot_reduce_official_minimum():
    bars = make_daily_bars(days=1)
    waits = []
    transport = FakeTransport([TransportResponse(429, {}, {}), page(bars)])
    client = make_client(transport, sleeper=waits.append, rate_limit_wait_seconds=5.0)
    client.get_daily_bars("2024-01-09")
    assert waits == [60.0]


def test_invalid_retry_after_falls_back_to_safe_default():
    bars = make_daily_bars(days=1)
    waits = []
    transport = FakeTransport([
        TransportResponse(429, {}, {"Retry-After": "-1"}),
        page(bars),
    ])
    client = make_client(transport, sleeper=waits.append)
    client.get_daily_bars("2024-01-09")
    assert waits == [60.0]


def test_persistent_429_hard_stops_after_max_retries():
    transport = FakeTransport([TransportResponse(429, {}, {}) for _ in range(10)])
    client = make_client(transport, max_retries=3)
    with pytest.raises(RateLimitError):
        client.get_daily_bars("2024-01-09")
    # 初回 + 再試行3回で停止し、それ以上は呼ばない
    assert len(transport.calls) == 4


def test_free_plan_paces_all_pages_to_no_more_than_five_requests_per_rolling_minute():
    clock = FakeClock()
    responses = [
        TransportResponse(
            200, {"data": [], "pagination_key": f"page-{index}"}, {}
        )
        for index in range(5)
    ] + [page([])]
    transport = FakeTransport(responses, clock=clock)
    client = make_client(transport, sleeper=clock.sleep, clock=clock)

    result = client.fetch_all_pages(
        "/v2/equities/bars/daily",
        params={"date": "2024-01-09"},
        data_key="data",
    )

    assert result.pages_fetched == 6
    assert transport.request_times == pytest.approx(
        [0.0, 12.1, 24.2, 36.3, 48.4, 60.5]
    )
    assert all(
        later - earlier >= 12.1 - 1e-9
        for earlier, later in zip(transport.request_times, transport.request_times[1:])
    )
    assert clock.waits == pytest.approx([12.1] * 5)



@pytest.mark.parametrize("bad_clock", [float("nan"), float("inf"), float("-inf"), True, "invalid"])
def test_invalid_monotonic_clock_fails_closed_before_transport(bad_clock):
    transport = FakeTransport([page(make_daily_bars(days=1))])
    client = make_client(transport, clock=lambda: bad_clock)

    with pytest.raises(RateLimitError, match="monotonic clock"):
        client.get_daily_bars("2024-01-09")

    assert transport.calls == []




def test_oversized_integer_clock_fails_closed_before_transport():
    transport = FakeTransport([page(make_daily_bars(days=1))])
    client = make_client(transport, clock=lambda: 10**5000)

    with pytest.raises(RateLimitError, match="monotonic clock"):
        client.get_daily_bars("2024-01-09")

    assert transport.calls == []



def test_clock_exception_fails_closed_before_transport():
    def failing_clock():
        raise RuntimeError("synthetic clock failure")

    transport = FakeTransport([page(make_daily_bars(days=1))])
    client = make_client(transport, clock=failing_clock)
    with pytest.raises(RateLimitError, match="monotonic clock"):
        client.get_daily_bars("2024-01-09")
    assert transport.calls == []



def test_monotonic_clock_is_rechecked_after_pacing_sleep():
    values = iter([0.0, 0.0, 0.0, float("nan")])
    transport = FakeTransport([page(make_daily_bars(days=1))])
    client = make_client(transport, clock=lambda: next(values), sleeper=lambda _seconds: None)

    client.get_daily_bars("2024-01-09")
    with pytest.raises(RateLimitError, match="monotonic clock"):
        client.get_daily_bars("2024-01-09")

    assert len(transport.calls) == 1



def test_single_request_does_not_sleep_before_first_request():
    clock = FakeClock()
    transport = FakeTransport([page(make_daily_bars(days=1))], clock=clock)
    client = make_client(transport, sleeper=clock.sleep, clock=clock)

    client.get_daily_bars("2024-01-09")

    assert transport.request_times == [0.0]
    assert clock.waits == []


def test_get_trading_calendar_uses_date_range_and_dedupes_by_date():
    transport = FakeTransport([
        page([
            {"Date": "2024-01-08", "HolDiv": "0"},
            {"Date": "2024-01-09", "HolDiv": "1"},
            {"Date": "2024-01-10", "HolDiv": "2"},
            {"Date": "2024-01-11", "HolDiv": "3"},
        ])
    ])
    client = make_client(transport)

    result = client.get_trading_calendar("2024-01-01", "2024-01-31")

    assert result.records == [
        {"Date": "2024-01-08", "HolDiv": "0"},
        {"Date": "2024-01-09", "HolDiv": "1"},
        {"Date": "2024-01-10", "HolDiv": "2"},
        {"Date": "2024-01-11", "HolDiv": "3"},
    ]
    assert result.pages_fetched == 1
    assert transport.calls[0]["url"].endswith("/v2/markets/calendar")
    assert transport.calls[0]["params"] == {
        "from": "2024-01-01",
        "to": "2024-01-31",
    }


def test_get_trading_calendar_rejects_empty_date_bounds():
    client = make_client(FakeTransport([]))
    with pytest.raises(ValueError):
        client.get_trading_calendar("", "2024-01-31")
    with pytest.raises(ValueError):
        client.get_trading_calendar("2024-01-01", " ")


@pytest.mark.parametrize(
    ("from_date", "to_date"),
    [
        ("2024-02-30", "2024-03-01"),
        ("2024-01-01", "2024-13-01"),
        ("2024/01/01", "2024-01-31"),
        ("2024-W01-1", "2024-01-31"),
        ("2024-01-01", "2024-W05-1"),
        ("２０２４-０１-０１", "2024-01-31"),
        ("2024-02-01", "2024-01-31"),
    ],
)
def test_get_trading_calendar_rejects_invalid_or_reversed_bounds_before_transport(
    from_date, to_date
):
    transport = FakeTransport([])
    client = make_client(transport)

    with pytest.raises(ValueError):
        client.get_trading_calendar(from_date, to_date)

    assert transport.calls == []


def test_get_trading_calendar_normalizes_compact_dates_before_transport():
    transport = FakeTransport([page([{"Date": "2024-01-09", "HolDiv": "1"}])])
    client = make_client(transport)

    client.get_trading_calendar("20240101", "20240131")

    assert transport.calls[0]["params"] == {
        "from": "2024-01-01",
        "to": "2024-01-31",
    }


# --- errors / key hygiene ------------------------------------------------


def test_non_200_raises_api_error_without_key():
    transport = FakeTransport([TransportResponse(500, {"message": "boom"}, {})])
    client = make_client(transport)
    with pytest.raises(JQuantsApiError) as excinfo:
        client.get_daily_bars("2024-01-09")
    assert excinfo.value.status_code == 500
    assert TEST_KEY not in str(excinfo.value)


def test_request_log_contains_no_key_or_raw_records():
    bars = make_daily_bars(days=1)
    transport = FakeTransport([page(bars)])
    client = make_client(transport)
    result = client.get_daily_bars("2024-01-09")
    log_text = str(result.request_log)
    assert TEST_KEY not in log_text
    assert "Close" not in log_text


def test_dedupe_removes_only_identical_payloads_even_when_key_order_differs():
    rows = [
        {"Date": "2024-01-09", "Code": "7203", "Close": 100.0, "ExRT": None},
        {"ExRT": None, "Close": 100.0, "Code": "7203", "Date": "2024-01-09"},
        {"Date": "2024-01-09", "Code": "6758", "Close": 200.0},
    ]
    unique, duplicates = dedupe_records(rows, ("Date", "Code"))
    assert duplicates == 1
    assert len(unique) == 2
    assert unique[0]["Close"] == 100.0


@pytest.mark.parametrize(
    ("field", "first", "second"),
    [
        ("Close", 100.0, 101.0),
        ("AdjFactor", 1.0, 0.5),
        ("ExRT", "1", "2"),
        ("Vo", 1000, 2000),
    ],
)
def test_dedupe_rejects_same_key_with_conflicting_market_values(field, first, second):
    rows = [
        {"Date": "2024-01-09", "Code": "7203", field: first},
        {"Date": "2024-01-09", "Code": "7203", field: second},
    ]
    with pytest.raises(ConflictingDuplicateRecordError) as exc_info:
        dedupe_records(rows, ("Date", "Code"))
    assert exc_info.value.key_fields == ("Date", "Code")
    assert exc_info.value.conflicting_fields == (field,)
    assert field in str(exc_info.value)
    assert "7203" not in str(exc_info.value)
    assert str(first) not in str(exc_info.value)
    assert str(second) not in str(exc_info.value)


def test_dedupe_treats_numeric_json_type_changes_as_conflicts():
    rows = [
        {"Date": "2024-01-09", "Code": "7203", "Close": 100},
        {"Date": "2024-01-09", "Code": "7203", "Close": 100.0},
    ]
    with pytest.raises(ConflictingDuplicateRecordError) as exc_info:
        dedupe_records(rows, ("Date", "Code"))
    assert exc_info.value.conflicting_fields == ("Close",)


def test_fetch_all_pages_fails_closed_on_conflicting_duplicate_across_pages():
    first = {"Date": "2024-01-09", "Code": "7203", "AdjFactor": 1.0, "ExRT": None}
    conflicting = dict(first, AdjFactor=0.5, ExRT="1")
    transport = FakeTransport(
        [page([first], pagination_key="next"), page([conflicting])]
    )
    client = make_client(transport)
    with pytest.raises(ConflictingDuplicateRecordError) as exc_info:
        client.fetch_all_pages("/synthetic", data_key="data")
    assert exc_info.value.conflicting_fields == ("AdjFactor", "ExRT")
    assert len(transport.calls) == 2


# --- boundary hardening (2026-12-13 isolated review) -------------------


def test_client_rejects_unbounded_retry_and_wait_settings():
    transport = FakeTransport([])
    for kwargs in (
        {"max_retries": float("inf")},
        {"max_retries": -1},
        {"max_retries": "3"},
        {"max_retries": True},
        {"max_pages": 0},
        {"max_pages": 1.5},
        {"rate_limit_wait_seconds": float("inf")},
        {"rate_limit_wait_seconds": float("nan")},
        {"rate_limit_wait_seconds": "60"},
    ):
        with pytest.raises(ValueError):
            make_client(transport, **kwargs)


def test_huge_retry_after_hard_stops_instead_of_sleeping():
    waits = []
    transport = FakeTransport(
        [TransportResponse(429, {}, {"Retry-After": "1e308"})]
    )
    client = make_client(transport, sleeper=waits.append)
    with pytest.raises(RateLimitError):
        client.get_daily_bars("2026-01-05")
    assert waits == []


def test_dedupe_key_does_not_collide_across_separator_or_type():
    records = [
        {"Date": "a|b", "Code": "c"},
        {"Date": "a", "Code": "b|c"},
        {"Date": 20260105, "Code": "1"},
        {"Date": "20260105", "Code": "1"},
    ]
    unique, duplicates = dedupe_records(records, ("Date", "Code"))
    assert len(unique) == 4
    assert duplicates == 0


def test_non_object_response_body_raises_api_error_not_attribute_error():
    transport = FakeTransport([TransportResponse(200, [1, 2], {})])
    client = make_client(transport)
    with pytest.raises(JQuantsApiError):
        client.get_daily_bars("2026-01-05")


def test_auto_detected_data_field_rejects_non_object_records():
    with pytest.raises(JQuantsApiError):
        _extract_records({"rows": [1, 2]}, None)


@pytest.mark.parametrize("bad_key", [123, True, ["a"], {"key": "value"}])
def test_pagination_key_must_be_a_string(bad_key):
    transport = FakeTransport([page([], pagination_key=bad_key)])
    client = make_client(transport)
    with pytest.raises(PaginationError, match="must be a string"):
        client.get_daily_bars("2026-01-05")
    assert len(transport.calls) == 1


def test_config_rejects_non_string_api_key():
    for bad in (123, True, b"key", ["k"]):
        with pytest.raises(TypeError):
            JQuantsConfig(api_key=bad)


# --- per-code historical range (official V2 query shape) -----------------

def test_daily_bars_supports_code_and_bounded_date_range():
    raw = {
        "Date": "2024-01-09", "Code": "7203",
        "O": 100.0, "H": 105.0, "L": 99.0, "C": 103.0,
        "Vo": 1000, "Va": 123456.0, "AdjO": 100.0, "AdjH": 105.0,
        "AdjL": 99.0, "AdjC": 103.0, "AdjVo": 1000,
        "AdjFactor": 1.0,
        "ExRT": "3",
    }
    transport = FakeTransport([page([raw])])
    result = make_client(transport).get_daily_bars(
        code="7203", from_date="20240101", to_date="2024-01-31"
    )
    assert len(result.records) == 1
    assert result.records[0]["AdjustmentClose"] == 103.0
    assert result.records[0]["ExRightsType"] == "3"
    assert result.records[0]["TurnoverValue"] == 123456.0
    assert transport.calls[0]["params"] == {
        "code": "7203", "from": "2024-01-01", "to": "2024-01-31"
    }


def test_daily_bars_code_range_preserves_pagination_params():
    raw = {"Date": "2024-01-09", "Code": "7203", "O": 1, "H": 2, "L": 1, "C": 2}
    transport = FakeTransport([
        page([raw], pagination_key="next"),
        page([dict(raw, Date="2024-01-10")]),
    ])
    result = make_client(transport).get_daily_bars(
        code="7203", from_date="2024-01-01", to_date="2024-01-31"
    )
    assert len(result.records) == 2
    assert transport.calls[1]["params"] == {
        "code": "7203", "from": "2024-01-01", "to": "2024-01-31",
        "pagination_key": "next"
    }


def test_daily_bars_supports_code_for_full_available_history():
    transport = FakeTransport([page([])])
    make_client(transport).get_daily_bars(code="130A")
    assert transport.calls[0]["params"] == {"code": "130A"}


@pytest.mark.parametrize("code", ["130a", "日本語", "%31%33%30A", "\\x130A"])
def test_daily_bars_rejects_noncanonical_security_code_before_transport(code):
    transport = FakeTransport([])
    with pytest.raises(ValueError):
        make_client(transport).get_daily_bars(code=code)
    assert transport.calls == []


def test_daily_bars_rejects_invalid_query_combinations_before_transport():
    transport = FakeTransport([])
    client = make_client(transport)
    invalid_calls = (
        {},
        {"code": "7203", "date": "2024-01-01", "from_date": "2024-01-01", "to_date": "2024-01-02"},
        {"date": "2024-01-01", "from_date": "2024-01-01"},
        {"code": "7203", "from_date": "2024-01-01"},
        {"code": "7203", "from_date": "2024-02-01", "to_date": "2024-01-01"},
        {"code": " 7203", "from_date": "2024-01-01", "to_date": "2024-01-02"},
        {"date": "2024-02-30"},
        {"code": "7203", "from_date": "20240101", "to_date": "2024-01-02 "},
    )
    for kwargs in invalid_calls:
        with pytest.raises(ValueError):
            client.get_daily_bars(**kwargs)
    assert transport.calls == []


def test_daily_bars_code_and_single_date_query_is_supported():
    transport = FakeTransport([page([])])
    make_client(transport).get_daily_bars(code="7203", date="20240109")
    assert transport.calls[0]["params"] == {
        "code": "7203", "date": "2024-01-09"
    }


def test_dedupe_treats_non_json_type_changes_as_conflicts():
    # Decimal("1.0") vs "1.0" and (1, 2) vs [1, 2] collapse under
    # json.dumps(default=str); they must be conflicts, not duplicates.
    from decimal import Decimal

    for first, second in [
        (Decimal("1.0"), "1.0"),
        ((1, 2), [1, 2]),
        (Decimal("100"), 100),
        (True, 1),
        ({"a": Decimal("1")}, {"a": "1"}),
    ]:
        rows = [
            {"Date": "2024-01-09", "Code": "7203", "V": first},
            {"Date": "2024-01-09", "Code": "7203", "V": second},
        ]
        with pytest.raises(ConflictingDuplicateRecordError) as exc_info:
            dedupe_records(rows, ("Date", "Code"))
        assert exc_info.value.conflicting_fields == ("V",)


def test_dedupe_still_removes_exact_non_json_duplicates():
    from decimal import Decimal

    rows = [
        {"Date": "2024-01-09", "Code": "7203", "V": Decimal("1.0")},
        {"Code": "7203", "V": Decimal("1.0"), "Date": "2024-01-09"},
    ]
    unique, duplicates = dedupe_records(rows, ("Date", "Code"))
    assert duplicates == 1
    assert len(unique) == 1


def test_fetch_all_pages_rejects_paths_that_would_change_host():
    # base_url + path concatenation: a path not starting with "/" becomes
    # part of the host ("evil.example/x" -> api.jquants.comevil.example,
    # "@evil.example/x" -> evil.example via userinfo), leaking x-api-key.
    for bad_path in [
        "evil.example/x",
        "@evil.example/x",
        "//evil.example/x",
        "v2/equities/bars/daily",
        "/v2/x?admin=1",
        "/v2/x#fragment",
        "/v2/x y",
        "/v2/x\\y",
        "/v2/x\n",
        "",
        None,
        123,
    ]:
        transport = FakeTransport([page([])])
        with pytest.raises(ValueError):
            make_client(transport).fetch_all_pages(bad_path, data_key="data")
        assert transport.calls == []


def test_fetch_all_pages_rejects_caller_supplied_pagination_key():
    # A preset pagination_key would silently skip the first pages and the
    # incomplete result would look complete.
    transport = FakeTransport([page([])])
    with pytest.raises(ValueError, match="pagination_key"):
        make_client(transport).fetch_all_pages(
            "/v2/equities/bars/daily",
            params={"pagination_key": "page-99"},
            data_key="data",
        )
    assert transport.calls == []


def test_fetch_all_pages_rejects_ambiguous_param_values():
    for bad_params in [
        {"a": [1, 2]},
        {"a": {"b": 1}},
        {"a": float("nan")},
        {"a": float("inf")},
        {"a": True},
        {"a": None},
        {1: "x"},
        {"": "x"},
        "not-a-mapping",
    ]:
        transport = FakeTransport([page([])])
        with pytest.raises(ValueError):
            make_client(transport).fetch_all_pages(
                "/v2/x", params=bad_params, data_key="data"
            )
        assert transport.calls == []


def test_fetch_all_pages_rejects_invalid_data_key_and_key_fields():
    for kwargs in [
        {"data_key": 123},
        {"data_key": ""},
        {"key_fields": "Date"},
        {"key_fields": ()},
        {"key_fields": ("Date", "Date")},
        {"key_fields": ("Date", "")},
    ]:
        transport = FakeTransport([page([])])
        with pytest.raises(ValueError):
            make_client(transport).fetch_all_pages("/v2/x", **kwargs)
        assert transport.calls == []


def test_dedupe_records_rejects_invalid_inputs():
    for records, key_fields in [
        ("abc", ("Date",)),
        ({"a": 1}, ("Date",)),
        (None, ("Date",)),
        ([1, 2], ("Date",)),
        ([{"Date": "2024-01-09"}], "Date"),
        ([{"Date": "2024-01-09"}], ()),
    ]:
        with pytest.raises(ValueError):
            dedupe_records(records, key_fields)



def test_json_decoder_preserves_only_adjustment_factor_decimal_tokens():
    body = _decode_json_payload(
        '{"data":[{"AdjFactor":0.12345678901234567890123456789,'
        '"O":123.45,"Vo":1000,"AdjustmentFactor":1.0000000000000000001}]}'
    )
    row = body["data"][0]
    assert row["AdjFactor"] == Decimal("0.12345678901234567890123456789")
    assert row["AdjustmentFactor"] == Decimal("1.0000000000000000001")
    assert row["O"] == 123.45
    assert isinstance(row["O"], float)
    assert row["Vo"] == 1000
    assert isinstance(row["Vo"], int)


def test_json_decoder_rejects_non_object_top_level_payload():
    with pytest.raises(ValueError, match="must be an object"):
        _decode_json_payload('[{"AdjFactor":0.5}]')


def test_dedupe_treats_decimal_scale_variants_as_same_numeric_payload():
    from decimal import Decimal

    rows = [
        {"Date": "2024-01-09", "Code": "7203", "AdjFactor": Decimal("1.0")},
        {"Date": "2024-01-09", "Code": "7203", "AdjFactor": Decimal("1.0000")},
    ]
    unique, duplicates = dedupe_records(rows, ("Date", "Code"))
    assert duplicates == 1
    assert len(unique) == 1


def test_financial_summary_requires_code_or_date_before_transport():
    transport = FakeTransport([])
    client = make_client(transport)
    with pytest.raises(ValueError, match="either code or date"):
        client.get_financial_summary()
    assert transport.calls == []


@pytest.mark.parametrize(
    "bad_path",
    [
        "/v2%2Fequities/bars/daily",
        "/v2/equities%2Fbars/daily",
        "/v2/equities/bars/daily%3Fdate=2024-01-09",
        "/v2/equities/bars/daily%252Fextra",
    ],
)
def test_fetch_all_pages_rejects_percent_encoded_paths_before_transport(bad_path):
    transport = FakeTransport([page([])])
    with pytest.raises(ValueError):
        make_client(transport).fetch_all_pages(bad_path, data_key="data")
    assert transport.calls == []


@pytest.mark.parametrize(
    "path,params",
    [
        ("/v2/unknown", {}),
        ("/v2/equities/bars/daily", {"date": "2024-01-09", "from": "2024-01-01", "to": "2024-01-31"}),
        ("/v2/equities/bars/daily", {"date": "2024-01-09", "unexpected": "x"}),
        ("/v2/markets/calendar", {"from": "2024-01-01"}),
        ("/v2/equities/master", {"code": "7203"}),
        ("/v2/fins/summary", {}),
    ],
)
def test_fetch_all_pages_enforces_shared_v2_endpoint_contract_before_transport(path, params):
    transport = FakeTransport([page([])])
    with pytest.raises(ValueError):
        make_client(transport).fetch_all_pages(path, params=params, data_key="data")
    assert transport.calls == []


@pytest.mark.parametrize("code", ["7203", "72030", "7203A", "130A", "186A", "1A00", "9A76", "9A7A"])
def test_financial_summary_accepts_jpx_security_code_positions_before_transport(code):
    transport = FakeTransport([page([])])
    client = make_client(transport)
    client.get_financial_summary(code=code)
    assert transport.calls[0]["params"] == {"code": code}
