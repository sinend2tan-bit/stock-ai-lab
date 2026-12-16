import hashlib
import json

import pytest
from types import SimpleNamespace

from jquants_lab.pit_store import (
    create_event_observation, create_retrieval_snapshot, _params_json,
    serialize_observation, serialize_snapshot, strict_as_of_observations,
    validate_snapshot_chain,
)


def _params_snapshot(*, request_params, **_ignored):
    """Exercise credential-safe canonicalization independently of endpoint grammar."""
    return SimpleNamespace(request_params_json=_params_json(request_params))


def snapshot(snapshot_id, page_index, cursor_in, cursor_out, payload, retrieved="2024-01-02T00:00:00Z"):
    return create_retrieval_snapshot(
        snapshot_id=snapshot_id, request_id="batch-1", source="J-Quants",
        api_version="v2", endpoint="/v2/equities/bars/daily",
        request_params={"code": "7203", "from": "2024-01-01", "to": "2024-01-31"},
        page_index=page_index, cursor_in=cursor_in, cursor_out=cursor_out,
        retrieved_at_utc=retrieved, http_status=200, raw_payload=payload,
        parser_version="pit-parser-0.1",
    )


def test_snapshot_hashes_exact_raw_bytes_and_canonicalizes_request():
    raw = b'{"data":[{"AdjFactor":0.1234567890123456789}]}'
    item = snapshot("s0", 0, None, None, raw)
    assert item.raw_payload_bytes == len(raw)
    assert item.raw_payload_sha256 == hashlib.sha256(raw).hexdigest()
    assert item.request_params_json == '{"code":"7203","from":"2024-01-01","to":"2024-01-31"}'
    assert json.loads(serialize_snapshot(item))["snapshot_id"] == "s0"


@pytest.mark.parametrize("params", [
    {"api_key": "secret"}, {"Authorization": "Bearer secret"},
    {"passwd": "ordinary"},
    {"nested": {"unsafe": "value"}}, {"bad": float("nan")},
])
@pytest.mark.parametrize("params", [
    {"api_key": "secret"}, {"Authorization": "Bearer secret"},
    {"passwd": "ordinary"},
    {"nested": {"unsafe": "value"}}, {"bad": float("nan")},
])
def test_snapshot_rejects_secrets_and_non_scalar_request_params(params):
    with pytest.raises(ValueError):
        _params_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/bars", request_params=params,
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )



def test_snapshot_preserves_non_secret_filter_parameter_value():
    item = _params_snapshot(
        snapshot_id="s0", request_id="b1", source="J-Quants",
        api_version="v2", endpoint="/bars", request_params={"filter": "price>10"},
        page_index=0, cursor_in=None, cursor_out=None,
        retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
        raw_payload=b"{}", parser_version="p1",
    )
    assert json.loads(item.request_params_json) == {"filter": "price>10"}


@pytest.mark.parametrize(
    "params",
    [
        {"filter": "Bearer abcdefghijklmnop"},
        {"filter": "Bearer x"},
        {"filter": "Basic YWJjZGVmZ2hpamts"},
        {"filter": "api_key=secret-value"},
        {"filter": "authorization: Bearer abcdefghijklmnop"},
        {"filter": "password: secret-value"},
        {"filter": "https://example.invalid/data?access_token=secret-value"},
        {"filter": "cookie=secret-value"},
        {"filter": "session_id=secret-value"},
        {"filter": "private_key=secret-value"},
        {"filter": "accessKey=secret-value"},
        {"filter": "authCode=secret-value"},
        {"filter": "auth=credential-value"},
        {"filter": "AUTH:credential-value"},
        {"filter": "credential_id=secret-value"},
        {"filter": "signature=secret-value"},
    ],
)

@pytest.mark.parametrize(
    "params",
    [
        {"filter": "Bearer abcdefghijklmnop"},
        {"filter": "Bearer x"},
        {"filter": "Basic YWJjZGVmZ2hpamts"},
        {"filter": "api_key=secret-value"},
        {"filter": "authorization: Bearer abcdefghijklmnop"},
        {"filter": "password: secret-value"},
        {"filter": "https://example.invalid/data?access_token=secret-value"},
        {"filter": "cookie=secret-value"},
        {"filter": "session_id=secret-value"},
        {"filter": "private_key=secret-value"},
        {"filter": "accessKey=secret-value"},
        {"filter": "authCode=secret-value"},
        {"filter": "auth=credential-value"},
        {"filter": "AUTH:credential-value"},
        {"filter": "credential_id=secret-value"},
        {"filter": "signature=secret-value"},
    ],
)
def test_snapshot_rejects_credential_material_in_benign_request_parameter_values(params):
    with pytest.raises(ValueError, match="credential-like material"):
        _params_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/bars", request_params=params,
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )


@pytest.mark.parametrize("timestamp", ["2024-01-02T00:00:00", "2024-01-02T09:00:00+09:00"])

def test_snapshot_rejects_naive_or_non_utc_timestamps(timestamp):
    with pytest.raises(ValueError, match="UTC"):
        snapshot("s0", 0, None, None, b"{}", timestamp)


def test_snapshot_chain_requires_contiguous_pages_and_cursor_lineage():
    first = snapshot("s0", 0, None, "cursor-1", b'{"pagination_key":"cursor-1"}')
    second = snapshot("s1", 1, "cursor-1", None, b'{"data":[]}')
    assert validate_snapshot_chain([second, first])
    with pytest.raises(ValueError, match="cursor lineage"):
        validate_snapshot_chain([first, snapshot("s1", 1, "wrong", None, b"{}")])
    with pytest.raises(ValueError, match="incomplete"):
        validate_snapshot_chain([first])


def test_event_observations_preserve_exact_factor_and_same_day_duplicates():
    snap = snapshot("s0", 0, None, None, b'{"data":[]}')
    one = create_event_observation(
        snapshot=snap, record_ordinal=4, code="7203", effective_date="2024-01-10",
        ex_rights_type="1", adjustment_factor_token="0.1234567890123456789",
        availability_state="known", source_available_at_utc="2024-01-01T23:00:00Z",
        availability_evidence_ref="synthetic://availability-proof/1",
    )
    two = create_event_observation(
        snapshot=snap, record_ordinal=5, code="7203", effective_date="2024-01-10",
        ex_rights_type="1", adjustment_factor_token="0.5",
        availability_state="known", source_available_at_utc="2024-01-01T23:00:00Z",
        availability_evidence_ref="synthetic://availability-proof/1",
    )
    assert one.record_ordinal != two.record_ordinal
    assert one.adjustment_factor_token == "0.1234567890123456789"
    assert json.loads(serialize_observation(one))["payload_sha256"] == snap.raw_payload_sha256


def test_strict_as_of_excludes_unknown_and_future_source_availability():
    snap = snapshot("s0", 0, None, None, b'{"data":[]}')
    known = create_event_observation(
        snapshot=snap, record_ordinal=0, code="7203", effective_date="2024-01-10",
        ex_rights_type="1", adjustment_factor_token="0.5",
        availability_state="known", source_available_at_utc="2024-01-01T00:00:00Z",
        availability_evidence_ref="synthetic://availability-proof/1",
    )
    unknown = create_event_observation(
        snapshot=snap, record_ordinal=1, code="7203", effective_date="2024-01-10",
        ex_rights_type="1", adjustment_factor_token="0.5",
    )
    with pytest.raises(ValueError, match="later than retrieval"):
        create_event_observation(
            snapshot=snap, record_ordinal=2, code="7203", effective_date="2024-01-10",
            ex_rights_type="1", adjustment_factor_token="0.5",
            availability_state="known", source_available_at_utc="2024-02-01T00:00:00Z",
            availability_evidence_ref="synthetic://availability-proof/future",
        )
    result = strict_as_of_observations(
        [known, unknown], [snap],
        as_of_utc="2024-01-15T00:00:00Z", as_of_date="2024-01-15",
    )
    assert [row["record_ordinal"] for row in result["observations"]] == [0]
    assert [row["reason"] for row in result["excluded"]] == [
        "source_availability_unknown"
    ]
    assert result["pagination_complete"] is True
    assert "provider-level" in result["coverage_note"]


def test_strict_as_of_excludes_late_retrieval_and_future_effective_date():
    snap = snapshot("s0", 0, None, None, b"{}", retrieved="2024-01-20T00:00:00Z")
    event = create_event_observation(
        snapshot=snap, record_ordinal=0, code="7203", effective_date="2024-01-10",
        ex_rights_type="1", adjustment_factor_token="0.5",
        availability_state="known", source_available_at_utc="2024-01-01T00:00:00Z",
        availability_evidence_ref="synthetic://availability-proof/1",
    )
    result = strict_as_of_observations(
        [event], [snap], as_of_utc="2024-01-15T00:00:00Z", as_of_date="2024-01-15",
    )
    assert result["observations"] == []
    assert result["excluded"][0]["reason"] == "retrieved_after_cutoff"
    assert result["pagination_complete"] is False


def test_strict_as_of_excludes_effective_date_after_cutoff():
    snap = snapshot("s0", 0, None, None, b"{}")
    event = create_event_observation(
        snapshot=snap, record_ordinal=0, code="7203", effective_date="2024-01-16",
        ex_rights_type="1", adjustment_factor_token="0.5",
        availability_state="known", source_available_at_utc="2024-01-01T00:00:00Z",
        availability_evidence_ref="synthetic://availability-proof/1",
    )
    result = strict_as_of_observations(
        [event], [snap], as_of_utc="2024-01-15T00:00:00Z", as_of_date="2024-01-15",
    )
    assert result["observations"] == []
    assert result["excluded"][0]["reason"] == "effective_after_cutoff"


@pytest.mark.parametrize("factor", ["NaN", "Infinity", "0", "-0.5", "not-a-number"])
def test_event_observation_rejects_invalid_factor_tokens(factor):
    snap = snapshot("s0", 0, None, None, b"{}")
    with pytest.raises(ValueError, match="positive finite decimal"):
        create_event_observation(
            snapshot=snap, record_ordinal=0, code="7203", effective_date="2024-01-10",
            ex_rights_type="1", adjustment_factor_token=factor,
        )


def test_snapshot_rejects_endpoint_query_and_fingerprint_tampering():
    with pytest.raises(ValueError, match="query strings|credential-like material"):
        create_retrieval_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/bars?token=secret", request_params={},
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )
    from dataclasses import replace
    item = snapshot("s0", 0, None, None, b"{}")
    with pytest.raises(ValueError, match="request_fingerprint"):
        replace(item, request_fingerprint="0" * 64)


def test_snapshot_rejects_non_success_http_status():
    with pytest.raises(ValueError, match="successful 2xx"):
        create_retrieval_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/v2/equities/bars/daily", request_params={"date": "2024-01-02"},
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=429,
            raw_payload=b"{}", parser_version="p1",
        )


def test_strict_as_of_rejects_observation_with_mismatched_snapshot_provenance():
    from dataclasses import replace
    snap = snapshot("s0", 0, None, None, b"{}")
    event = create_event_observation(
        snapshot=snap, record_ordinal=0, code="7203", effective_date="2024-01-10",
        ex_rights_type="1", adjustment_factor_token="0.5",
        availability_state="known", source_available_at_utc="2024-01-01T00:00:00Z",
        availability_evidence_ref="synthetic://availability-proof/1",
    )
    forged = replace(event, payload_sha256="0" * 64)
    with pytest.raises(ValueError, match="provenance does not match"):
        strict_as_of_observations(
            [forged], [snap], as_of_utc="2024-01-15T00:00:00Z",
            as_of_date="2024-01-15",
        )


def test_strict_as_of_rejects_inconsistent_utc_date_and_date_cutoff():
    snap = snapshot("s0", 0, None, None, b"{}")
    with pytest.raises(ValueError, match="must match the UTC date"):
        strict_as_of_observations(
            [], [snap], as_of_utc="2024-01-15T23:00:00Z",
            as_of_date="2024-01-16",
        )


def test_known_availability_requires_evidence_reference():
    snap = snapshot("s0", 0, None, None, b"{}")
    with pytest.raises(ValueError, match="availability_evidence_ref"):
        create_event_observation(
            snapshot=snap, record_ordinal=0, code="7203", effective_date="2024-01-10",
            ex_rights_type="1", adjustment_factor_token="0.5",
            availability_state="known", source_available_at_utc="2024-01-01T00:00:00Z",
        )


def test_strict_as_of_rejects_forged_availability_after_retrieval():
    from dataclasses import replace
    snap = snapshot("s0", 0, None, None, b"{}")
    event = create_event_observation(
        snapshot=snap, record_ordinal=0, code="7203", effective_date="2024-01-10",
        ex_rights_type="1", adjustment_factor_token="0.5",
        availability_state="known", source_available_at_utc="2024-01-01T00:00:00Z",
        availability_evidence_ref="synthetic://availability-proof/1",
    )
    forged = replace(event, source_available_at_utc="2024-01-03T00:00:00Z")
    with pytest.raises(ValueError, match="later than retrieval"):
        strict_as_of_observations(
            [forged], [snap], as_of_utc="2024-01-15T00:00:00Z",
            as_of_date="2024-01-15",
        )


def test_strict_as_of_fails_closed_when_pagination_chain_is_incomplete():
    snap = snapshot("s0", 0, None, "cursor-1", b'{"pagination_key":"cursor-1"}')
    event = create_event_observation(
        snapshot=snap, record_ordinal=0, code="7203", effective_date="2024-01-10",
        ex_rights_type="1", adjustment_factor_token="0.5",
        availability_state="known", source_available_at_utc="2024-01-01T00:00:00Z",
        availability_evidence_ref="synthetic://availability-proof/1",
    )
    result = strict_as_of_observations(
        [event], [snap], as_of_utc="2024-01-15T00:00:00Z",
        as_of_date="2024-01-15",
    )
    assert result["observations"] == []
    assert result["excluded"][0]["reason"] == "pagination_incomplete"
    assert result["pagination_complete"] is False


def test_snapshot_chain_rejects_reused_cursor_and_duplicate_payload():
    first = snapshot("s0", 0, None, "cursor-1", b'{"page":0}')
    reused = snapshot("s1", 1, "cursor-1", "cursor-1", b'{"page":1}')
    last = snapshot("s2", 2, "cursor-1", None, b'{"page":2}')
    with pytest.raises(ValueError, match="reuses a pagination cursor"):
        validate_snapshot_chain([first, reused, last])

    duplicate = snapshot("s1", 1, "cursor-1", None, b'{"page":0}')
    with pytest.raises(ValueError, match="duplicate payloads"):
        validate_snapshot_chain([first, duplicate])


def test_snapshot_chain_rejects_retrieval_time_reversal():
    first = snapshot("s0", 0, None, "cursor-1", b'{"page":0}', retrieved="2024-01-02T00:02:00Z")
    second = snapshot("s1", 1, "cursor-1", None, b'{"page":1}', retrieved="2024-01-02T00:01:00Z")
    with pytest.raises(ValueError, match="retrieval times move backwards"):
        validate_snapshot_chain([first, second])


@pytest.mark.parametrize(
    "key",
    [
        "cookie", "session_id", "private_key", "accessKey", "authCode",
        "credential_id", "signature", "api-key", "access_key", "auth_code",
        "private-key", "my_auth", "auth_value", "user_auth", "xauth",
        "bearer", "pwd", "auth%5Fvalue",
    ],
)
@pytest.mark.parametrize(
    "key",
    [
        "cookie", "session_id", "private_key", "accessKey", "authCode",
        "credential_id", "signature", "api-key", "access_key", "auth_code",
        "private-key", "my_auth", "auth_value", "user_auth", "xauth",
        "bearer", "pwd", "auth%5Fvalue",
    ],
)
def test_snapshot_rejects_credential_bearing_parameter_names(key):
    with pytest.raises(ValueError, match="credential-like material|credentials or secrets"):
        _params_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/bars", request_params={key: "value"},
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )


@pytest.mark.parametrize("key", ["author_name", "author_id", "secretary", "token_count"])

def test_snapshot_accepts_non_secret_parameter_names(key):
    item = _params_snapshot(
        snapshot_id="s0", request_id="b1", source="J-Quants",
        api_version="v2", endpoint="/bars", request_params={key: "example"},
        page_index=0, cursor_in=None, cursor_out=None,
        retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
        raw_payload=b"{}", parser_version="p1",
    )
    assert json.loads(item.request_params_json) == {key: "example"}




def test_direct_snapshot_constructor_normalizes_deep_json_recursion():
    from dataclasses import replace

    item = snapshot("s0", 0, None, None, b"{}")
    deeply_nested = "[" * 10000 + "0" + "]" * 10000
    with pytest.raises(ValueError, match="request_params_json must be canonical JSON"):
        replace(item, request_params_json=deeply_nested)


@pytest.mark.parametrize("endpoint", [
    "/bars/%3Ftoken%3Dsecret",
    "/bars/%23fragment",
    "/bars/%3fquery",
    "/bars/%253Ftoken%253Dsecret",
    "/bars/%2523fragment",
    "/bars/%2Fencoded-segment",
])
@pytest.mark.parametrize("endpoint", [
    "/bars/%3Ftoken%3Dsecret",
    "/bars/%23fragment",
    "/bars/%3fquery",
    "/bars/%253Ftoken%253Dsecret",
    "/bars/%2523fragment",
    "/bars/%2Fencoded-segment",
])
def test_snapshot_factory_rejects_percent_encoded_endpoint_paths(endpoint):
    with pytest.raises(ValueError, match="percent-encoding"):
        create_retrieval_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint=endpoint, request_params={},
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )


@pytest.mark.parametrize("endpoint", [
    "/bars/%3Ftoken%3Dsecret",
    "/bars/%23fragment",
    "/bars/%3fquery",
    "/bars/%253Ftoken%253Dsecret",
    "/bars/%2523fragment",
    "/bars/%2Fencoded-segment",
])
@pytest.mark.parametrize("endpoint", [
    "/bars/%3Ftoken%3Dsecret",
    "/bars/%23fragment",
    "/bars/%3fquery",
    "/bars/%253Ftoken%253Dsecret",
    "/bars/%2523fragment",
    "/bars/%2Fencoded-segment",
])
def test_direct_snapshot_constructor_rejects_percent_encoded_endpoint_paths(endpoint):
    from dataclasses import replace

    item = snapshot("s0", 0, None, None, b"{}")
    with pytest.raises(ValueError, match="percent-encoding"):
        replace(item, endpoint=endpoint)


@pytest.mark.parametrize("value", [
    "auth_code=credential-value",
    "auth_key=credential-value",
    "custom_token=credential-value",
    "passwd=credential-value",
    "prefix_auth_code=credential-value",
    "xcustom_token=credential-value",
    "secret_key=credential-value",
    "password_hash=credential-value",
    "api_key_id=credential-value",
    "auth_code_value=credential-value",
    "prefix_secret_key=credential-value",
    "xpassword_hash=credential-value",
    "SECRET_KEY=credential-value",
    "api-key-id=credential-value",
    "secret%5Fkey%3Dcredential-value",
    '"secret_key":"credential-value"',
    "secret.key=credential-value",
    "secret__key=credential-value",
    "bearer:credential-value",
    "pwd:credential-value",
    "auth code=credential-value",
    "secret%255Fkey%253Dcredential-value",
    "secret_key=",
])
@pytest.mark.parametrize("value", [
    "auth_code=credential-value",
    "auth_key=credential-value",
    "custom_token=credential-value",
    "passwd=credential-value",
    "prefix_auth_code=credential-value",
    "xcustom_token=credential-value",
    "secret_key=credential-value",
    "password_hash=credential-value",
    "api_key_id=credential-value",
    "auth_code_value=credential-value",
    "prefix_secret_key=credential-value",
    "xpassword_hash=credential-value",
    "SECRET_KEY=credential-value",
    "api-key-id=credential-value",
    "secret%5Fkey%3Dcredential-value",
    '"secret_key":"credential-value"',
    "secret.key=credential-value",
    "secret__key=credential-value",
    "bearer:credential-value",
    "pwd:credential-value",
    "auth code=credential-value",
    "secret%255Fkey%253Dcredential-value",
    "secret_key=",
])
def test_request_parameter_values_reject_compound_credential_markers(value):
    with pytest.raises(ValueError, match="credential-like"):
        _params_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/bars", request_params={"filter": value},
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )



@pytest.mark.parametrize("value", [
    "author_name=Alice",
    "author_id=42",
    "secretary=Alice",
])

@pytest.mark.parametrize("value", [
    "author_name=Alice",
    "author_id=42",
    "secretary=Alice",
])
def test_request_parameter_values_accept_non_secret_metadata(value):
    item = _params_snapshot(
        snapshot_id="s0", request_id="b1", source="J-Quants",
        api_version="v2", endpoint="/bars", request_params={"filter": value},
        page_index=0, cursor_in=None, cursor_out=None,
        retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
        raw_payload=b"{}", parser_version="p1",
    )
    assert json.loads(item.request_params_json) == {"filter": value}


@pytest.mark.parametrize("key", [
    "myAuthValue", "userAuthValue", "mySecretValue", "secretValue",
    "secretKey", "myOAuthValue", "OAuthValue", "MyAuthValue", "auth1Value",
])

@pytest.mark.parametrize("key", [
    "myAuthValue", "userAuthValue", "mySecretValue", "secretValue",
    "secretKey", "myOAuthValue", "OAuthValue", "MyAuthValue", "auth1Value",
])
def test_snapshot_rejects_camel_case_credential_parameter_names_oauth_variants(key):
    with pytest.raises(ValueError, match="credentials or secrets"):
        _params_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/bars", request_params={key: "value"},
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )


@pytest.mark.parametrize("key", [
    "authorName", "author_name", "author_id", "secretary",
    "secretaryName", "token_count", "tokenCount", "coauthorName",
    "authorityName", "authenticValue", "pageSize", "sortOrder",
])

@pytest.mark.parametrize("key", [
    "authorName", "author_name", "author_id", "secretary",
    "secretaryName", "token_count", "tokenCount", "coauthorName",
    "authorityName", "authenticValue", "pageSize", "sortOrder",
])
def test_snapshot_accepts_benign_camel_case_parameter_names(key):
    item = _params_snapshot(
        snapshot_id="s0", request_id="b1", source="J-Quants",
        api_version="v2", endpoint="/bars", request_params={key: "example"},
        page_index=0, cursor_in=None, cursor_out=None,
        retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
        raw_payload=b"{}", parser_version="p1",
    )
    assert json.loads(item.request_params_json) == {key: "example"}


@pytest.mark.parametrize("value", [
    "authValue=ABC123", "myAuthValue=ABC123", "secretValue=ABC123",
    "secretKey=ABC123", "tokenValue=ABC123", "passwordValue=ABC123",
    "apiKeyValue=ABC123", "authCodeValue=ABC123", "cookieValue=ABC123",
    "passwdValue=ABC123", "myOAuthValue=ABC123", "OAuthValue=ABC123",
    "auth1=ABC123", "auth1Value=ABC123", "my%41uthValue=ABC123",
    "token_count=ABC123", "token_count=42x", "x=token_count=42",
])

@pytest.mark.parametrize("value", [
    "authValue=ABC123", "myAuthValue=ABC123", "secretValue=ABC123",
    "secretKey=ABC123", "tokenValue=ABC123", "passwordValue=ABC123",
    "apiKeyValue=ABC123", "authCodeValue=ABC123", "cookieValue=ABC123",
    "passwdValue=ABC123", "myOAuthValue=ABC123", "OAuthValue=ABC123",
    "auth1=ABC123", "auth1Value=ABC123", "my%41uthValue=ABC123",
    "token_count=ABC123", "token_count=42x", "x=token_count=42",
])
def test_request_parameter_values_reject_camel_case_and_secret_token_count_values(value):
    with pytest.raises(ValueError, match="credential-like"):
        _params_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/bars", request_params={"filter": value},
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )


@pytest.mark.parametrize("value", [
    "authorName=Alice", "secretaryName=Alice", "coauthorName=Alice",
    "authorityName=Alice", "authenticValue=Alice", "pageSize=50", "sortOrder=asc",
    "token_count=42", "tokenCount=42", "token_count=42.5",
])

@pytest.mark.parametrize("value", [
    "authorName=Alice", "secretaryName=Alice", "coauthorName=Alice",
    "authorityName=Alice", "authenticValue=Alice", "pageSize=50", "sortOrder=asc",
    "token_count=42", "tokenCount=42", "token_count=42.5",
])
def test_request_parameter_values_accept_benign_camel_case_and_numeric_token_count(value):
    item = _params_snapshot(
        snapshot_id="s0", request_id="b1", source="J-Quants",
        api_version="v2", endpoint="/bars", request_params={"filter": value},
        page_index=0, cursor_in=None, cursor_out=None,
        retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
        raw_payload=b"{}", parser_version="p1",
    )
    assert json.loads(item.request_params_json) == {"filter": value}


@pytest.mark.parametrize(
    "key",
    [
        "myAuthValue", "userAuthValue", "mySecretValue", "secretValue",
        "secretKey", "myOAuthValue", "apiKeyValue", "accessTokenValue",
    ],
)

@pytest.mark.parametrize(
    "key",
    [
        "myAuthValue", "userAuthValue", "mySecretValue", "secretValue",
        "secretKey", "myOAuthValue", "apiKeyValue", "accessTokenValue",
    ],
)
def test_snapshot_rejects_camel_case_credential_parameter_names(key):
    with pytest.raises(ValueError, match="credential-like material|credentials or secrets"):
        _params_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/bars", request_params={key: "value"},
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )


@pytest.mark.parametrize(
    "value",
    [
        "authValue=credential-value", "secretKey=credential-value",
        "tokenValue=credential-value", "apiKeyValue=credential-value",
        "myOAuthValue=credential-value", "accessTokenValue=credential-value",
    ],
)

@pytest.mark.parametrize(
    "value",
    [
        "authValue=credential-value", "secretKey=credential-value",
        "tokenValue=credential-value", "apiKeyValue=credential-value",
        "myOAuthValue=credential-value", "accessTokenValue=credential-value",
    ],
)
def test_request_parameter_values_reject_camel_case_credential_markers(value):
    with pytest.raises(ValueError, match="credential-like"):
        _params_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/bars", request_params={"filter": value},
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )


@pytest.mark.parametrize("value", ["token_count=42", "tokenCount=42"])

def test_request_parameter_values_allow_numeric_token_count_only(value):
    item = _params_snapshot(
        snapshot_id="s0", request_id="b1", source="J-Quants",
        api_version="v2", endpoint="/bars", request_params={"filter": value},
        page_index=0, cursor_in=None, cursor_out=None,
        retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
        raw_payload=b"{}", parser_version="p1",
    )
    assert json.loads(item.request_params_json) == {"filter": value}



def test_request_parameter_values_reject_non_numeric_token_count():
    with pytest.raises(ValueError, match="credential-like"):
        _params_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/bars", request_params={"filter": "tokenCount=credential-value"},
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )


@pytest.mark.parametrize("key", [
    "xauthValue", "xauthvalue", "myauthValue", "myAuthValue",
    "myOAuthValue", "valueAuthx", "authentication", "authenticatorName",
    "authorizationvalue", "myauthorization", "xauthorization",
    "authorizationx", "authorisationvalue", "authorizevalue",
    "authorizedvalue",
])

@pytest.mark.parametrize("key", [
    "xauthValue", "xauthvalue", "myauthValue", "myAuthValue",
    "myOAuthValue", "valueAuthx", "authentication", "authenticatorName",
    "authorizationvalue", "myauthorization", "xauthorization",
    "authorizationx", "authorisationvalue", "authorizevalue",
    "authorizedvalue",
])
def test_snapshot_rejects_concatenated_auth_parameter_names(key):
    with pytest.raises(ValueError, match="credential-like material|credentials or secrets"):
        _params_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/bars", request_params={key: "value"},
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )


@pytest.mark.parametrize("key", [
    "authorName", "authorityName", "authenticValue", "secretary",
    "coauthorName", "secretaryName",
])

@pytest.mark.parametrize("key", [
    "authorName", "authorityName", "authenticValue", "secretary",
    "coauthorName", "secretaryName",
])
def test_snapshot_accepts_benign_auth_substring_parameter_names(key):
    item = _params_snapshot(
        snapshot_id="s0", request_id="b1", source="J-Quants",
        api_version="v2", endpoint="/bars", request_params={key: "example"},
        page_index=0, cursor_in=None, cursor_out=None,
        retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
        raw_payload=b"{}", parser_version="p1",
    )
    assert json.loads(item.request_params_json) == {key: "example"}


@pytest.mark.parametrize("value", [
    "xauthValue=ABC123", "xauthvalue=ABC123", "myauthValue=ABC123",
    "myAuthValue=ABC123", "myOAuthValue=ABC123",
    "authorizationvalue=ABC123", "authorizationx=ABC123",
    "authorisationvalue=ABC123", "authorizevalue=ABC123",
])

@pytest.mark.parametrize("value", [
    "xauthValue=ABC123", "xauthvalue=ABC123", "myauthValue=ABC123",
    "myAuthValue=ABC123", "myOAuthValue=ABC123",
    "authorizationvalue=ABC123", "authorizationx=ABC123",
    "authorisationvalue=ABC123", "authorizevalue=ABC123",
])
def test_request_parameter_values_reject_concatenated_auth_markers(value):
    with pytest.raises(ValueError, match="credential-like"):
        _params_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/bars", request_params={"filter": value},
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )


@pytest.mark.parametrize("value", [
    "authorName=Alice", "authorityName=Alice", "authenticValue=Alice",
    "secretary=Alice", "coauthorName=Alice",
])

@pytest.mark.parametrize("value", [
    "authorName=Alice", "authorityName=Alice", "authenticValue=Alice",
    "secretary=Alice", "coauthorName=Alice",
])
def test_request_parameter_values_accept_benign_auth_substrings(value):
    item = _params_snapshot(
        snapshot_id="s0", request_id="b1", source="J-Quants",
        api_version="v2", endpoint="/bars", request_params={"filter": value},
        page_index=0, cursor_in=None, cursor_out=None,
        retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
        raw_payload=b"{}", parser_version="p1",
    )
    assert json.loads(item.request_params_json) == {"filter": value}


@pytest.mark.parametrize("key", [
    "secretvalue", "mysecretvalue", "xsecret", "secretx", "authorsecret",
    "secretarysecret", "coauthorsecret", "tokenvalue", "passwordvalue",
    "pwdvalue", "xpwd", "cookievalue", "apikeyvalue", "bearerx", "xbearer",
    "sessionvalue", "signaturevalue",
    "\uff53\uff45\uff43\uff52\uff45\uff54_key",  # fullwidth secret_key
    "\uff41\uff55\uff54\uff48_value",  # fullwidth auth_value
    "\uff54\uff4f\uff4b\uff45\uff4e_value",  # fullwidth token_value
    "\u0455ecret_key",  # Cyrillic lookalike s
    "s\u0435cret_key",  # Cyrillic lookalike e
    "se\u0301cret_key",  # combining acute accent
    "%252525252573ecret_key",  # six percent-encoding layers: fail closed
])

@pytest.mark.parametrize("key", [
    "secretvalue", "mysecretvalue", "xsecret", "secretx", "authorsecret",
    "secretarysecret", "coauthorsecret", "tokenvalue", "passwordvalue",
    "pwdvalue", "xpwd", "cookievalue", "apikeyvalue", "bearerx", "xbearer",
    "sessionvalue", "signaturevalue",
    "\uff53\uff45\uff43\uff52\uff45\uff54_key",  # fullwidth secret_key
    "\uff41\uff55\uff54\uff48_value",  # fullwidth auth_value
    "\uff54\uff4f\uff4b\uff45\uff4e_value",  # fullwidth token_value
    "\u0455ecret_key",  # Cyrillic lookalike s
    "s\u0435cret_key",  # Cyrillic lookalike e
    "se\u0301cret_key",  # combining acute accent
    "%252525252573ecret_key",  # six percent-encoding layers: fail closed
])
def test_snapshot_rejects_concatenated_and_unicode_credential_names(key):
    with pytest.raises(ValueError, match="credential-like material|credentials or secrets"):
        _params_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/bars", request_params={key: "value"},
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )


@pytest.mark.parametrize("value", [
    "secretvalue=ABC123", "mysecretvalue=ABC123", "secretx=ABC123",
    "tokenvalue=ABC123", "passwordvalue=ABC123", "pwdvalue=ABC123",
    "xpwd=ABC123", "cookievalue=ABC123", "apikeyvalue=ABC123",
    "bearerx=ABC123", "xbearer=ABC123", "xbearer ABC123",
    "sessionvalue=ABC123", "signaturevalue=ABC123",
    "%252525252573ecret_key=abc123",
    "\uff53\uff45\uff43\uff52\uff45\uff54_key=abc123",
    "\u0455ecret_key=abc123", "se\u0301cret_key=abc123",
])

@pytest.mark.parametrize("value", [
    "secretvalue=ABC123", "mysecretvalue=ABC123", "secretx=ABC123",
    "tokenvalue=ABC123", "passwordvalue=ABC123", "pwdvalue=ABC123",
    "xpwd=ABC123", "cookievalue=ABC123", "apikeyvalue=ABC123",
    "bearerx=ABC123", "xbearer=ABC123", "xbearer ABC123",
    "sessionvalue=ABC123", "signaturevalue=ABC123",
    "%252525252573ecret_key=abc123",
    "\uff53\uff45\uff43\uff52\uff45\uff54_key=abc123",
    "\u0455ecret_key=abc123", "se\u0301cret_key=abc123",
])
def test_request_parameter_values_reject_concatenated_and_unicode_markers(value):
    with pytest.raises(ValueError, match="credential-like"):
        _params_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/bars", request_params={"filter": value},
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )


@pytest.mark.parametrize("key", [
    "&#115;ecret_key", "&#x73;ecret_key", "&amp;#115;ecret_key",
    "\\u0073ecret_key", "\\x73ecret_key", "\\u0061uth_value",
    "&amp;amp;amp;amp;amp;#97;uthor_name",  # >5 layers: fail closed
])

@pytest.mark.parametrize("key", [
    "&#115;ecret_key", "&#x73;ecret_key", "&amp;#115;ecret_key",
    "\\u0073ecret_key", "\\x73ecret_key", "\\u0061uth_value",
    "&amp;amp;amp;amp;amp;#97;uthor_name",  # >5 layers: fail closed
])
def test_snapshot_rejects_html_entity_and_escape_encoded_credential_names(key):
    with pytest.raises(ValueError, match="credential-like material|credentials or secrets"):
        _params_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/bars", request_params={key: "value"},
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )


@pytest.mark.parametrize("value", [
    "&#115;ecret_key=abc123", "\\u0073ecret_key=abc123",
    "\\x74oken_value=abc123",
])

@pytest.mark.parametrize("value", [
    "&#115;ecret_key=abc123", "\\u0073ecret_key=abc123",
    "\\x74oken_value=abc123",
])
def test_request_parameter_values_reject_html_entity_and_escape_markers(value):
    with pytest.raises(ValueError, match="credential-like"):
        _params_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/bars", request_params={"filter": value},
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )


@pytest.mark.parametrize("key", ["&#115;ecretary_name", "\\u0061uthor_name"])

def test_snapshot_accepts_encoded_benign_names(key):
    item = _params_snapshot(
        snapshot_id="s0", request_id="b1", source="J-Quants",
        api_version="v2", endpoint="/bars", request_params={key: "value"},
        page_index=0, cursor_in=None, cursor_out=None,
        retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
        raw_payload=b"{}", parser_version="p1",
    )
    assert json.loads(item.request_params_json) == {key: "value"}


@pytest.mark.parametrize("key", [
    "s3cret_key", "t0kenValue", "p4ssword", "api_k3y",
    "cr3dential_id", "pr1vate_key", "b3arerToken",
])

@pytest.mark.parametrize("key", [
    "s3cret_key", "t0kenValue", "p4ssword", "api_k3y",
    "cr3dential_id", "pr1vate_key", "b3arerToken",
])
def test_snapshot_rejects_leetspeak_credential_parameter_names(key):
    with pytest.raises(ValueError, match="credential-like material|credentials or secrets"):
        _params_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/bars", request_params={key: "ordinary"},
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )


@pytest.mark.parametrize("value", [
    "s3cret_key=ABC123", "t0kenValue=ABC123", "p4ssword=ABC123",
    "api_k3y=ABC123", "cr3dential_id=ABC123",
    "pr1vate_key=ABC123", "b3arerToken=ABC123",
])

@pytest.mark.parametrize("value", [
    "s3cret_key=ABC123", "t0kenValue=ABC123", "p4ssword=ABC123",
    "api_k3y=ABC123", "cr3dential_id=ABC123",
    "pr1vate_key=ABC123", "b3arerToken=ABC123",
])
def test_request_parameter_values_reject_leetspeak_credential_markers(value):
    with pytest.raises(ValueError, match="credential-like"):
        _params_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/bars", request_params={"filter": value},
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )


@pytest.mark.parametrize("key", [
    "pageSize50", "stock7203", "field123", "authorName2",
])

@pytest.mark.parametrize("key", [
    "pageSize50", "stock7203", "field123", "authorName2",
])
def test_snapshot_accepts_benign_digit_containing_parameter_names(key):
    item = _params_snapshot(
        snapshot_id="s0", request_id="b1", source="J-Quants",
        api_version="v2", endpoint="/bars", request_params={key: "ordinary"},
        page_index=0, cursor_in=None, cursor_out=None,
        retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
        raw_payload=b"{}", parser_version="p1",
    )
    assert json.loads(item.request_params_json) == {key: "ordinary"}


@pytest.mark.parametrize("value", [
    "pageSize=50", "stock_code=7203", "authorName=Alice2",
    "token_count=42", "tokenCount=42",
])

@pytest.mark.parametrize("value", [
    "pageSize=50", "stock_code=7203", "authorName=Alice2",
    "token_count=42", "tokenCount=42",
])
def test_request_parameter_values_accept_benign_digit_containing_metadata(value):
    item = _params_snapshot(
        snapshot_id="s0", request_id="b1", source="J-Quants",
        api_version="v2", endpoint="/bars", request_params={"filter": value},
        page_index=0, cursor_in=None, cursor_out=None,
        retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
        raw_payload=b"{}", parser_version="p1",
    )
    assert json.loads(item.request_params_json) == {"filter": value}


@pytest.mark.parametrize("key", [
    "p@ssword", "$ecret", "pa" + chr(36) * 2 + "word", "@uth", "ap!key",
    "credent!al", "pr!vate_key", "credentia1", "si6nature", "si9nature",
    "passphrase", "passcode",
])

@pytest.mark.parametrize("key", [
    "p@ssword", "$ecret", "pa" + chr(36) * 2 + "word", "@uth", "ap!key",
    "credent!al", "pr!vate_key", "credentia1", "si6nature", "si9nature",
    "passphrase", "passcode",
])
def test_snapshot_rejects_symbol_and_ambiguous_leet_parameter_names(key):
    with pytest.raises(ValueError, match="credential-like material|credentials or secrets"):
        _params_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/bars", request_params={key: "ordinary"},
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )


@pytest.mark.parametrize("value", [
    "p@ssword=ABC123", "$ecret=ABC123", "pa" + chr(36) * 2 + "word=ABC123",
    "@uth=ABC123", "ap!key=ABC123", "credent!al=ABC123",
    "pr!vate_key=ABC123", "credentia1=ABC123", "si6nature=ABC123",
    "si9nature=ABC123", "passphrase=ABC123", "passcode=ABC123",
])

@pytest.mark.parametrize("value", [
    "p@ssword=ABC123", "$ecret=ABC123", "pa" + chr(36) * 2 + "word=ABC123",
    "@uth=ABC123", "ap!key=ABC123", "credent!al=ABC123",
    "pr!vate_key=ABC123", "credentia1=ABC123", "si6nature=ABC123",
    "si9nature=ABC123", "passphrase=ABC123", "passcode=ABC123",
])
def test_request_parameter_values_reject_symbol_and_ambiguous_leet_markers(value):
    with pytest.raises(ValueError, match="credential-like"):
        _params_snapshot(
            snapshot_id="s0", request_id="b1", source="J-Quants",
            api_version="v2", endpoint="/bars", request_params={"filter": value},
            page_index=0, cursor_in=None, cursor_out=None,
            retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
            raw_payload=b"{}", parser_version="p1",
        )


@pytest.mark.parametrize("key", ["signal1", "field6", "authorName9", "pageSize50"])

def test_snapshot_accepts_benign_names_after_symbol_leet_fold(key):
    item = _params_snapshot(
        snapshot_id="s0", request_id="b1", source="J-Quants",
        api_version="v2", endpoint="/bars", request_params={key: "ordinary"},
        page_index=0, cursor_in=None, cursor_out=None,
        retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
        raw_payload=b"{}", parser_version="p1",
    )
    assert json.loads(item.request_params_json) == {key: "ordinary"}


@pytest.mark.parametrize("value", [
    "price=$100", "stock_code=7203", "authorName=Alice9", "token_count=42",
])

@pytest.mark.parametrize("value", [
    "price=$100", "stock_code=7203", "authorName=Alice9", "token_count=42",
])
def test_request_parameter_values_accept_benign_after_symbol_leet_fold(value):
    item = _params_snapshot(
        snapshot_id="s0", request_id="b1", source="J-Quants",
        api_version="v2", endpoint="/bars", request_params={"filter": value},
        page_index=0, cursor_in=None, cursor_out=None,
        retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
        raw_payload=b"{}", parser_version="p1",
    )
    assert json.loads(item.request_params_json) == {"filter": value}


_M_R1_CANDIDATES = [
    "+oken", "p+ssword", "credentia|", "|oken", "s\u20accret",
    "(redential", "2ecret", "s2cret", "t2ken",
    "\\U00000073ecret", "\\u{73}ecret", "\\163ecret",
    "s\u03b5cret", "\u03c3ecret", "\ua731ecret", "s\u0259cret",
    "\u209aecret",
    # Previously missing M-L1 regression cases.
    "pa" + chr(36) * 2 + "word", "credent!al", "pr!vate_key",
    # Malformed / out-of-range escapes fail closed.
    "\\u{110000}ecret", "\\uzzzz", "\\xzz",
]


def _mr1_snapshot(params):
    return _params_snapshot(request_params=params)

@pytest.mark.parametrize("candidate", _M_R1_CANDIDATES)
def test_m_r1_candidates_rejected_as_parameter_names(candidate):
    with pytest.raises(ValueError, match="credential-like material|credentials or secrets"):
        _mr1_snapshot({candidate: "ordinary"})


@pytest.mark.parametrize("candidate", _M_R1_CANDIDATES)
def test_m_r1_candidates_rejected_as_filter_values(candidate):
    with pytest.raises(ValueError, match="credential-like"):
        _mr1_snapshot({"filter": f"{candidate}=ABC123"})


@pytest.mark.parametrize("candidate", _M_R1_CANDIDATES)
def test_m_r1_candidates_rejected_as_bare_values(candidate):
    with pytest.raises(ValueError, match="credential-like"):
        _mr1_snapshot({"filter": candidate})


@pytest.mark.parametrize("key", [
    "author_name", "signal1", "pageSize50", "stock7203",
    "basicInfo", "sessionCount", "cookieCount", "signatureCount",
    "tokenized",
    # Specification: bare pr1vate/private is not a credential label;
    # only compounds such as pr1vate_key / privatekey are rejected.
    "pr1vate",
])
def test_m_r1_benign_parameter_names_accepted_and_preserved(key):
    item = _mr1_snapshot({key: "ordinary"})
    assert json.loads(item.request_params_json) == {key: "ordinary"}


@pytest.mark.parametrize("value", [
    "token_count=42", "authorName=Alice9", "stock_code=7203",
    "price=$100", "author_name=Alice", "signal1=ordinary",
    "pageSize50=ordinary", "stock7203=ordinary",
    "basicInfo=ordinary", "sessionCount=42", "cookieCount=42",
    "signatureCount=42", "tokenized=ordinary", "pr1vate=ordinary",
])
@pytest.mark.parametrize("value", [
    "token_count=42", "authorName=Alice9", "stock_code=7203",
    "price=$100", "author_name=Alice", "signal1=ordinary",
    "pageSize50=ordinary", "stock7203=ordinary",
    "basicInfo=ordinary", "sessionCount=42", "cookieCount=42",
    "signatureCount=42", "tokenized=ordinary", "pr1vate=ordinary",
])
def test_m_r1_benign_values_accepted_and_preserved(value):
    item = _mr1_snapshot({"filter": value})
    assert json.loads(item.request_params_json) == {"filter": value}


def test_oauth2_provider_rejected_by_specification():
    # Specification decision: oauth2Provider stays rejected (it contains
    # the auth marker); allowing it would need an explicit exact-match
    # exception decision, which has not been made.
    with pytest.raises(ValueError, match="credential-like material|credentials or secrets"):
        _mr1_snapshot({"oauth2Provider": "ordinary"})
    with pytest.raises(ValueError, match="credential-like"):
        _mr1_snapshot({"filter": "oauth2Provider=ordinary"})


def test_m_r1_normalization_preserves_originals_and_fingerprint():
    params = {
        "authorName": "Alice9", "stock_code": "7203",
        "filter": "price=$100",
    }
    canonical = _params_json(params)
    assert json.loads(canonical) == params
    expected = json.dumps(
        params, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    assert canonical == expected


_M_R2_CANDIDATES = [
    # Three-digit octal escapes span 000-777: \\533 is U+015B, folding
    # to "s", so this is "secret" once decoded (M-R2b).
    "\\\\533ecret", "%5c533ecret",
    # Digit escapes that are not valid three-digit octal fail closed.
    "\\\\53ecret", "\\\\8ecret", "\\\\588ecret",
    # Explicitly managed confusables (M-R2a).
    "\\u2020oken", "\\u01a8ecret", "\\u00a7ecret", "\\u00a2redential",
    "a\\u00b5th", "\\u043f\\u0440\\u0438vatekey", "\\u0167oken",
]


@pytest.mark.parametrize("candidate", _M_R2_CANDIDATES)
def test_m_r2_candidates_rejected_as_parameter_names(candidate):
    with pytest.raises(ValueError, match="credential-like material|credentials or secrets"):
        _mr1_snapshot({candidate: "ordinary"})


@pytest.mark.parametrize("candidate", _M_R2_CANDIDATES)
def test_m_r2_candidates_rejected_as_filter_values(candidate):
    with pytest.raises(ValueError, match="credential-like"):
        _mr1_snapshot({"filter": f"{candidate}=ABC123"})


@pytest.mark.parametrize("candidate", _M_R2_CANDIDATES)
def test_m_r2_candidates_rejected_as_bare_values(candidate):
    with pytest.raises(ValueError, match="credential-like"):
        _mr1_snapshot({"filter": candidate})


def test_m_r2_valid_octal_escape_decoding_to_non_marker_accepted():
    # \400 is U+0100 (A with macron), so this decodes to a non-marker
    # string; valid escapes are decoded and judged, not blanket-rejected.
    # The stored value keeps its exact original text.
    item = _mr1_snapshot({"filter": "\\400ecret"})
    assert json.loads(item.request_params_json) == {"filter": "\\400ecret"}
    item = _mr1_snapshot({"filter": "code\\7203"})
    assert json.loads(item.request_params_json) == {"filter": "code\\7203"}


def _contract_snapshot(source="J-Quants", api_version="v2",
                       endpoint="/v2/equities/bars/daily", params=None,
                       cursor_in=None, cursor_out=None):
    return create_retrieval_snapshot(
        snapshot_id="contract-0", request_id="contract-request",
        source=source, api_version=api_version, endpoint=endpoint,
        request_params=({"date": "2024-01-02"} if params is None else params),
        page_index=0, cursor_in=cursor_in, cursor_out=cursor_out,
        retrieved_at_utc="2024-01-02T00:00:00Z", http_status=200,
        raw_payload=b'{"data":[]}', parser_version="contract-test-1",
    )


@pytest.mark.parametrize(("endpoint", "params"), [
    ("/v2/equities/bars/daily", {"date": "2024-01-02"}),
    ("/v2/equities/bars/daily", {"code": "7203"}),
    ("/v2/equities/bars/daily", {"code": "7203", "date": "2024-01-02"}),
    ("/v2/equities/bars/daily", {"code": "7203", "from": "2024-01-01", "to": "2024-01-31"}),
    ("/v2/markets/calendar", {"from": "2024-01-01", "to": "2024-01-31"}),
    ("/v2/equities/master", {}),
    ("/v2/equities/master", {"date": "2024-01-02"}),
    ("/v2/fins/summary", {"code": "7203"}),
    ("/v2/fins/summary", {"date": "2024-01-02"}),
    ("/v2/fins/summary", {"code": "7203", "date": "2024-01-02"}),
])
def test_endpoint_registry_accepts_only_documented_wrapper_query_shapes(endpoint, params):
    item = _contract_snapshot(endpoint=endpoint, params=params)
    assert json.loads(item.request_params_json) == params


@pytest.mark.parametrize(("source", "api_version", "endpoint"), [
    ("j-quants", "v2", "/v2/equities/bars/daily"),
    ("J-Quants", "v1", "/v2/equities/bars/daily"),
    ("J-Quants", "v2", "/v2/equities/bars/daily/"),
    ("OtherSource", "v2", "/v2/equities/bars/daily"),
])
def test_endpoint_registry_rejects_unknown_identity_tuple(source, api_version, endpoint):
    with pytest.raises(ValueError, match="unsupported PIT snapshot"):
        _contract_snapshot(source=source, api_version=api_version, endpoint=endpoint)


@pytest.mark.parametrize(("endpoint", "params"), [
    ("/v2/equities/bars/daily", {}),
    ("/v2/equities/bars/daily", {"from": "2024-01-01", "to": "2024-01-31"}),
    ("/v2/equities/bars/daily", {"code": "7203", "from": "2024-01-01"}),
    ("/v2/equities/bars/daily", {"date": "2024-01-02", "from": "2024-01-01", "to": "2024-01-31"}),
    ("/v2/equities/bars/daily", {"code": "7203", "hol_div": "1"}),
    ("/v2/markets/calendar", {}),
    ("/v2/markets/calendar", {"from": "2024-01-01"}),
    ("/v2/markets/calendar", {"from": "2024-01-01", "to": "2024-01-31", "hol_div": "1"}),
    ("/v2/equities/master", {"code": "7203"}),
    ("/v2/equities/master", {"date": "2024-02-30"}),
    ("/v2/fins/summary", {}),
    ("/v2/fins/summary", {"cursor": "premium-cursor"}),
    ("/v2/fins/summary", {"pagination_key": "page-1"}),
    ("/v2/fins/summary", {"code": "7203", "from": "2024-01-01", "to": "2024-01-31"}),
    ("/v2/fins/summary", {"code": "72 03"}),
    ("/v2/fins/summary", {"date": "2024-13-01"}),
])
def test_endpoint_registry_rejects_unknown_keys_and_invalid_query_combinations(endpoint, params):
    with pytest.raises(ValueError):
        _contract_snapshot(endpoint=endpoint, params=params)


def test_pit_snapshot_factory_and_direct_constructor_share_endpoint_validation():
    from dataclasses import replace
    item = _contract_snapshot()
    invalid_params = {"date": "2024-01-02", "from": "2024-01-01", "to": "2024-01-31"}
    canonical = json.dumps(invalid_params, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    fingerprint = hashlib.sha256(json.dumps(
        ["J-Quants", "v2", "/v2/equities/bars/daily", canonical],
        ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    with pytest.raises(ValueError, match="cannot be combined"):
        _contract_snapshot(params=invalid_params)
    with pytest.raises(ValueError, match="cannot be combined"):
        replace(item, request_params_json=canonical, request_fingerprint=fingerprint)


def test_pit_snapshot_cursor_fields_are_string_only_and_separate_from_premium_cursor():
    with pytest.raises(ValueError, match="pagination string"):
        _contract_snapshot(cursor_in=123)
    with pytest.raises(ValueError, match="pagination string"):
        _contract_snapshot(cursor_out="x" * 2049)
    with pytest.raises(ValueError, match="Premium cursor"):
        _contract_snapshot(endpoint="/v2/fins/summary", params={"code": "7203", "cursor": "premium"})
    item = _contract_snapshot(cursor_out="page-1")
    assert item.cursor_out == "page-1"


def test_endpoint_contract_registry_is_immutable():
    from jquants_lab.pit_store import _ENDPOINT_CONTRACTS
    with pytest.raises(TypeError):
        _ENDPOINT_CONTRACTS[("Other", "v2", "/unknown")] = None


def test_snapshot_factory_still_rejects_secret_parameters_before_contract_acceptance():
    with pytest.raises(ValueError, match="credential-like"):
        _contract_snapshot(params={"date": "2024-01-02", "api_key": "secret"})


def test_snapshot_fingerprint_includes_exact_endpoint_and_canonical_parameters():
    item = _contract_snapshot(params={"date": "2024-01-02"})
    expected = hashlib.sha256(json.dumps(
        ["J-Quants", "v2", "/v2/equities/bars/daily", '{"date":"2024-01-02"}'],
        ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    assert item.request_fingerprint == expected
