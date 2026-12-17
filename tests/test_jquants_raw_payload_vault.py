import hashlib
from dataclasses import replace

import pytest

from jquants_lab.pit_store import (
    EventObservation,
    RetrievalSnapshot,
    create_retrieval_snapshot,
)
from jquants_lab.raw_payload_vault import (
    InMemoryRawPayloadVault,
    RawPayloadVaultError,
    derive_event_observation,
    verify_event_observation_payload_binding,
    strict_as_of_observations_from_vault,
)


def snapshot(
    snapshot_id="s0",
    payload=b'{"data":[1,2,3]}',
    endpoint="/v2/equities/bars/daily",
    request_params=None,
    cursor_out=None,
):
    return create_retrieval_snapshot(
        snapshot_id=snapshot_id,
        request_id="batch-1",
        source="J-Quants",
        api_version="v2",
        endpoint=endpoint,
        request_params=(
            {"code": "7203", "from": "2024-01-01", "to": "2024-01-31"}
            if request_params is None else request_params
        ),
        page_index=0,
        cursor_in=None,
        cursor_out=cursor_out,
        retrieved_at_utc="2024-01-02T00:00:00Z",
        http_status=200,
        raw_payload=payload,
        parser_version="pit-parser-0.1",
    )


def test_vault_stores_and_reads_back_exact_immutable_bytes():
    raw = b'{"data":[{"AdjFactor":0.1234567890123456789}]}'
    snap = snapshot(payload=raw)
    vault = InMemoryRawPayloadVault()

    assert vault.put(snap, raw) == hashlib.sha256(raw).hexdigest()
    restored = vault.read_back(snap)

    assert type(restored) is bytes
    assert restored == raw
    assert hashlib.sha256(restored).hexdigest() == snap.raw_payload_sha256


def test_vault_rejects_wrong_byte_count_before_storage():
    snap = snapshot(payload=b'{"data":[]}')
    vault = InMemoryRawPayloadVault()

    with pytest.raises(RawPayloadVaultError, match="byte count"):
        vault.put(snap, b"{}")


def test_vault_rejects_wrong_digest_before_storage():
    snap = snapshot(payload=b'{"data":[1]}')
    vault = InMemoryRawPayloadVault()

    with pytest.raises(RawPayloadVaultError, match="SHA-256"):
        vault.put(snap, b'{"data":[2]}')


def test_vault_rejects_mutable_payload_input():
    snap = snapshot()
    vault = InMemoryRawPayloadVault()

    with pytest.raises(RawPayloadVaultError, match="immutable bytes"):
        vault.put(snap, bytearray(b'{"data":[1,2,3]}'))


def test_vault_accepts_empty_payload_and_reads_back_exact_bytes():
    snap = snapshot(payload=b"")
    vault = InMemoryRawPayloadVault()

    assert vault.put(snap, b"") == hashlib.sha256(b"").hexdigest()
    assert vault.read_back(snap) == b""


def test_parser_rejects_empty_payload_as_invalid_json():
    snap = snapshot(payload=b"")

    with pytest.raises(RawPayloadVaultError, match="not valid UTF-8 JSON"):
        derive_event_observation(snap, b"", record_ordinal=0)


def test_retrieval_snapshot_rejects_subclass_eq_hash_spoofing():
    raw = b'{"data":[]}'
    snap = snapshot(payload=raw)

    class ForgedSnapshot(RetrievalSnapshot):
        def __eq__(self, other):
            return True

        def __hash__(self):
            return hash("forged")

    with pytest.raises(ValueError, match="exact RetrievalSnapshot"):
        ForgedSnapshot(**snap.__dict__)


def test_event_observation_rejects_subclass_eq_hash_spoofing():
    raw = b'{"data":[{"Date":"2024-01-10","Code":"7203","ExRT":"1","AdjFactor":0.5}]}'
    snap = snapshot(payload=raw)
    observation = derive_event_observation(snap, raw, record_ordinal=0)

    class ForgedObservation(EventObservation):
        def __eq__(self, other):
            return True

        def __hash__(self):
            return hash("forged")

    with pytest.raises(ValueError, match="exact EventObservation"):
        ForgedObservation(**observation.__dict__)


def test_snapshot_fields_reject_string_subclass_values():
    class ForgedString(str):
        pass

    with pytest.raises(ValueError, match="snapshot_id"):
        snapshot(snapshot_id=ForgedString("s0"))


def test_vault_detaches_snapshot_metadata_from_caller_after_put():
    raw = b'{"data":[]}'
    caller_snapshot = snapshot(payload=raw)
    canonical_snapshot = snapshot(
        snapshot_id=caller_snapshot.snapshot_id,
        payload=raw,
    )
    vault = InMemoryRawPayloadVault()
    vault.put(caller_snapshot, raw)

    # frozen dataclasses can still be changed via object.__setattr__.
    # The vault must retain an independent, validated snapshot identity.
    object.__setattr__(caller_snapshot, "source", "forged-provider")

    with pytest.raises(RawPayloadVaultError, match="metadata"):
        vault.read_back(caller_snapshot)
    assert vault.read_back(canonical_snapshot) == raw


def test_vault_revalidates_mutated_snapshot_before_put_without_partial_storage():
    raw = b'{"data":[]}'
    snap = snapshot(payload=raw)
    object.__setattr__(snap, "http_status", 500)
    vault = InMemoryRawPayloadVault()

    with pytest.raises(RawPayloadVaultError, match="revalidation"):
        vault.put(snap, raw)

    assert vault._payload_refs == {}
    assert vault._payload_store._objects == {}
    assert vault._snapshots == {}
    assert vault._total_bytes == 0


def test_vault_does_not_allow_snapshot_id_replacement():
    raw = b'{"data":[]}'
    snap = snapshot(payload=raw)
    vault = InMemoryRawPayloadVault()
    vault.put(snap, raw)

    with pytest.raises(RawPayloadVaultError, match="write-once"):
        vault.put(snap, raw)


def test_vault_read_back_fails_closed_for_missing_snapshot():
    vault = InMemoryRawPayloadVault()

    with pytest.raises(RawPayloadVaultError, match="not present"):
        vault.read_back(snapshot())


def test_vault_read_back_rejects_same_id_with_different_snapshot_metadata():
    raw = b'{"data":[]}'
    stored = snapshot(payload=raw)
    different_identity = snapshot(
        snapshot_id=stored.snapshot_id,
        payload=raw,
        request_params={"code": "1332", "date": "2024-01-02"},
    )
    vault = InMemoryRawPayloadVault()
    vault.put(stored, raw)

    with pytest.raises(RawPayloadVaultError, match="metadata"):
        vault.read_back(different_identity)


def test_vault_read_back_normalizes_missing_payload_map_entry():
    raw = b'{"data":[]}'
    snap = snapshot(payload=raw)
    vault = InMemoryRawPayloadVault()
    vault.put(snap, raw)
    del vault._payload_refs[snap.snapshot_id]

    with pytest.raises(RawPayloadVaultError, match="receipt is missing"):
        vault.read_back(snap)


@pytest.mark.parametrize("constant", [b"NaN", b"Infinity", b"-Infinity"])
def test_parser_rejects_nonstandard_json_numeric_constants(constant):
    raw = b'{"data":[],"unexpected":' + constant + b'}'
    snap = snapshot(payload=raw)

    with pytest.raises(RawPayloadVaultError, match="non-standard JSON constant"):
        derive_event_observation(snap, raw, record_ordinal=0)


def test_vault_read_back_revalidates_the_stored_bytes():
    raw = b'{"data":[]}'
    snap = snapshot(payload=raw)
    vault = InMemoryRawPayloadVault()
    vault.put(snap, raw)
    vault._payload_store._objects[vault._payload_refs[snap.snapshot_id].sha256] = b'{"data":[9]}'

    with pytest.raises(RawPayloadVaultError, match="byte count|byte length|SHA-256"):
        vault.read_back(snap)


def test_parser_derives_observation_from_exact_record_and_preserves_decimal_token():
    raw = (
        b'{"data":[{"Date":"2024-01-10","Code":"7203","ExRT":"1",'
        b'"AdjFactor":0.1234567890123456789}]}'
    )
    snap = snapshot(payload=raw)
    observation = derive_event_observation(snap, raw, record_ordinal=0)

    assert observation.code == "7203"
    assert observation.effective_date == "2024-01-10"
    assert observation.ex_rights_type == "1"
    assert observation.adjustment_factor_token == "0.1234567890123456789"
    assert verify_event_observation_payload_binding(observation, snap, raw) is True


def test_parser_rejects_out_of_range_fabricated_ordinal():
    raw = b'{"data":[{"Date":"2024-01-10","Code":"7203","ExRT":"1","AdjFactor":0.5}]}'
    snap = snapshot(payload=raw)

    with pytest.raises(RawPayloadVaultError, match="outside"):
        derive_event_observation(snap, raw, record_ordinal=4)


def test_parser_rejects_forged_observation_values_even_with_valid_payload_hash():
    raw = b'{"data":[{"Date":"2024-01-10","Code":"7203","ExRT":"1","AdjFactor":0.5}]}'
    snap = snapshot(payload=raw)
    valid = derive_event_observation(snap, raw, record_ordinal=0)
    forged = replace(valid, adjustment_factor_token="0.25")

    with pytest.raises(RawPayloadVaultError, match="do not match"):
        verify_event_observation_payload_binding(forged, snap, raw)


def test_parser_rejects_cursor_metadata_not_matching_payload():
    raw = b'{"data":[],"pagination_key":"cursor-real"}'
    snap = snapshot(payload=raw, cursor_out="cursor-fake")

    with pytest.raises(RawPayloadVaultError, match="pagination_key"):
        derive_event_observation(snap, raw, record_ordinal=0)


def test_parser_rejects_duplicate_json_keys():
    raw = b'{"data":[{"Date":"2024-01-10","Date":"2024-01-11","Code":"7203","ExRT":"1","AdjFactor":0.5}]}'
    snap = snapshot(payload=raw)

    with pytest.raises(RawPayloadVaultError, match="duplicate JSON"):
        derive_event_observation(snap, raw, record_ordinal=0)



def test_strict_as_of_from_vault_requires_readback_and_selects_parsed_record():
    raw = b'{"data":[{"Date":"2024-01-10","Code":"7203","ExRT":"1","AdjFactor":0.5}]}'
    snap = snapshot(payload=raw)
    vault = InMemoryRawPayloadVault()
    vault.put(snap, raw)
    observation = derive_event_observation(
        snap,
        vault.read_back(snap),
        record_ordinal=0,
        availability_state="known",
        source_available_at_utc="2024-01-01T00:00:00Z",
        availability_evidence_ref="synthetic://availability-proof/dated-fixture",
    )

    result = strict_as_of_observations_from_vault(
        [observation],
        [snap],
        vault,
        as_of_utc="2024-01-15T00:00:00Z",
        as_of_date="2024-01-15",
    )

    assert len(result["observations"]) == 1
    assert result["observations"][0]["adjustment_factor_token"] == "0.5"
    assert result["pagination_complete"] is True


def test_strict_as_of_from_vault_rejects_forged_observation_fields():
    raw = b'{"data":[{"Date":"2024-01-10","Code":"7203","ExRT":"1","AdjFactor":0.5}]}'
    snap = snapshot(payload=raw)
    vault = InMemoryRawPayloadVault()
    vault.put(snap, raw)
    valid = derive_event_observation(snap, raw, record_ordinal=0)
    forged = replace(valid, code="9999")

    with pytest.raises(RawPayloadVaultError, match="do not match"):
        strict_as_of_observations_from_vault(
            [forged],
            [snap],
            vault,
            as_of_utc="2024-01-15T00:00:00Z",
            as_of_date="2024-01-15",
        )


def test_strict_as_of_from_vault_fails_closed_when_page_bytes_are_missing():
    raw = b'{"data":[{"Date":"2024-01-10","Code":"7203","ExRT":"1","AdjFactor":0.5}]}'
    snap = snapshot(payload=raw)
    observation = derive_event_observation(snap, raw, record_ordinal=0)
    vault = InMemoryRawPayloadVault()

    with pytest.raises(RawPayloadVaultError, match="not present"):
        strict_as_of_observations_from_vault(
            [observation],
            [snap],
            vault,
            as_of_utc="2024-01-15T00:00:00Z",
            as_of_date="2024-01-15",
        )



def test_strict_as_of_from_vault_rejects_duplicate_record_observations():
    raw = b'{"data":[{"Date":"2024-01-10","Code":"7203","ExRT":"1","AdjFactor":0.5}]}'
    snap = snapshot(payload=raw)
    vault = InMemoryRawPayloadVault()
    vault.put(snap, raw)
    observation = derive_event_observation(snap, raw, record_ordinal=0)

    with pytest.raises(RawPayloadVaultError, match="duplicate observation"):
        strict_as_of_observations_from_vault(
            [observation, observation],
            [snap],
            vault,
            as_of_utc="2024-01-15T00:00:00Z",
            as_of_date="2024-01-15",
        )



def test_parser_rejects_unapproved_provider_or_endpoint_schema():
    raw = b'{"data":[{"Date":"2024-01-10","Code":"7203","ExRT":"1","AdjFactor":0.5}]}'
    snap = snapshot(
        payload=raw, endpoint="/v2/fins/summary",
        request_params={"code": "7203"},
    )

    with pytest.raises(RawPayloadVaultError, match="only supports"):
        derive_event_observation(snap, raw, record_ordinal=0)



def test_parser_rejects_numeric_exrt_instead_of_string():
    raw = b'{"data":[{"Date":"2024-01-10","Code":"7203","ExRT":1,"AdjFactor":0.5}]}'
    snap = snapshot(payload=raw)

    with pytest.raises(RawPayloadVaultError, match="string Code/Date/ExRT"):
        derive_event_observation(snap, raw, record_ordinal=0)


def test_parser_rejects_string_adjfactor_instead_of_numeric_token():
    raw = b'{"data":[{"Date":"2024-01-10","Code":"7203","ExRT":"1","AdjFactor":"0.5"}]}'
    snap = snapshot(payload=raw)

    with pytest.raises(RawPayloadVaultError, match="JSON numeric token"):
        derive_event_observation(snap, raw, record_ordinal=0)


def test_event_observation_rejects_ex_rights_type_string_subclass_spoofing():
    raw = b'{"data":[{"Date":"2024-01-10","Code":"7203","ExRT":"1","AdjFactor":0.5}]}'
    snap = snapshot(payload=raw)
    valid = derive_event_observation(snap, raw, record_ordinal=0)

    class ForgedString(str):
        def __eq__(self, other):
            return True

        def __hash__(self):
            return hash("1")

    with pytest.raises(ValueError, match="canonical string"):
        replace(valid, ex_rights_type=ForgedString("forged"))



def test_vault_enforces_per_payload_and_total_byte_caps():
    first_raw = b'{"data":[1]}'
    second_raw = b'{"data":[2]}'
    vault = InMemoryRawPayloadVault(
        max_payload_bytes=len(first_raw),
        max_total_bytes=len(first_raw),
    )
    first = snapshot(snapshot_id="cap-1", payload=first_raw)
    second = snapshot(snapshot_id="cap-2", payload=second_raw)
    too_large = snapshot(snapshot_id="cap-large", payload=first_raw + b" ")

    with pytest.raises(RawPayloadVaultError, match="max_payload_bytes"):
        vault.put(too_large, first_raw + b" ")
    vault.put(first, first_raw)
    with pytest.raises(RawPayloadVaultError, match="total byte capacity"):
        vault.put(second, second_raw)
    assert vault.read_back(first) == first_raw


def test_vault_bounds_zero_byte_snapshot_metadata():
    vault = InMemoryRawPayloadVault(max_snapshots=2)
    first = snapshot(snapshot_id="empty-1", payload=b"")
    second = snapshot(snapshot_id="empty-2", payload=b"")
    third = snapshot(snapshot_id="empty-3", payload=b"")

    vault.put(first, b"")
    vault.put(second, b"")
    with pytest.raises(RawPayloadVaultError, match="snapshot capacity"):
        vault.put(third, b"")
    assert len(vault._snapshots) == 2
    assert len(vault._payload_refs) == 2
    assert len(vault._payload_store._objects) == 1
    assert vault._total_bytes == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_payload_bytes": 0},
        {"max_payload_bytes": True},
        {"max_total_bytes": -1},
        {"max_total_bytes": 1.5},
        {"max_snapshots": 0},
        {"max_snapshots": True},
    ],
)
def test_vault_rejects_invalid_capacity_configuration(kwargs):
    with pytest.raises(RawPayloadVaultError, match="positive integer"):
        InMemoryRawPayloadVault(**kwargs)



def test_vault_capacity_is_atomic_under_concurrent_zero_byte_puts():
    from concurrent.futures import ThreadPoolExecutor

    vault = InMemoryRawPayloadVault(max_snapshots=1)
    snapshots = [
        snapshot(snapshot_id=f"concurrent-{index}", payload=b"")
        for index in range(16)
    ]

    def attempt(snap):
        try:
            vault.put(snap, b"")
            return True
        except RawPayloadVaultError as exc:
            if "snapshot capacity" in str(exc):
                return False
            raise

    with ThreadPoolExecutor(max_workers=16) as pool:
        outcomes = list(pool.map(attempt, snapshots))

    assert sum(outcomes) == 1
    assert len(vault._snapshots) == 1
    assert len(vault._payload_refs) == 1
    assert len(vault._payload_store._objects) == 1
    assert vault._total_bytes == 0



def test_parser_converts_excessive_json_nesting_to_vault_error():
    nested = b"[" * 10000 + b"0" + b"]" * 10000
    raw = b'{"data":[' + nested + b"]}"
    snap = snapshot(payload=raw)

    with pytest.raises(RawPayloadVaultError, match="nesting limits"):
        derive_event_observation(snap, raw, record_ordinal=0)


@pytest.mark.parametrize(
    "field,value",
    [
        ("snapshot_id", "snap-1\nsecret=leak"),
        ("request_id", "request-1\nsecret=leak"),
        ("parser_version", "parser-1\nsecret=leak"),
    ],
)
def test_snapshot_identifiers_reject_control_characters(field, value):
    kwargs = {
        "snapshot_id": "s0",
        "payload": b'{"data":[]}',
    }
    if field == "snapshot_id":
        kwargs[field] = value
    else:
        raw = kwargs.pop("payload")
        base = snapshot(payload=raw)
        fields = dict(base.__dict__)
        fields[field] = value
        with pytest.raises(ValueError, match="control or line-separator"):
            RetrievalSnapshot(**fields)
        return
    with pytest.raises(ValueError, match="control or line-separator"):
        snapshot(**kwargs)


def test_snapshot_cursor_rejects_control_characters():
    raw = b'{"data":[]}'
    with pytest.raises(ValueError, match="cursor_out"):
        snapshot(payload=raw, cursor_out="next\nsecret=leak")


def test_parser_rejects_code_with_log_injection_text():
    raw = b'{"data":[{"Date":"2024-01-10","Code":"7203\\nFAKE secret=x","ExRT":"1","AdjFactor":0.5}]}'
    snap = snapshot(payload=raw)

    with pytest.raises(RawPayloadVaultError, match="canonical 4- or 5-character|control or line-separator"):
        derive_event_observation(snap, raw, record_ordinal=0)


@pytest.mark.parametrize("factor_token", [b"1e999999999", b"1e-999999999"])
def test_parser_rejects_unbounded_adjustment_factor_exponents(factor_token):
    raw = (
        b'{"data":[{"Date":"2024-01-10","Code":"7203","ExRT":"1","AdjFactor":'
        + factor_token
        + b"}]}"
    )
    snap = snapshot(payload=raw)

    with pytest.raises(ValueError, match="bounded precision or exponent"):
        derive_event_observation(snap, raw, record_ordinal=0)


def test_parser_rejects_availability_evidence_reference_with_newline():
    raw = b'{"data":[{"Date":"2024-01-10","Code":"7203","ExRT":"1","AdjFactor":0.5}]}'
    snap = snapshot(payload=raw)

    with pytest.raises(ValueError, match="control or line-separator"):
        derive_event_observation(
            snap,
            raw,
            record_ordinal=0,
            availability_state="known",
            source_available_at_utc="2024-01-01T00:00:00Z",
            availability_evidence_ref="evidence\nsecret=leak",
        )



def test_parser_accepts_canonical_alphanumeric_jquants_code():
    raw = b'{"data":[{"Date":"2024-01-10","Code":"285A","ExRT":"1","AdjFactor":0.5}]}'
    snap = snapshot(payload=raw)

    observation = derive_event_observation(snap, raw, record_ordinal=0)

    assert observation.code == "285A"



@pytest.mark.parametrize(
    "snapshot_id",
    ["snapshot-secret=abc", "snapshot-api_key:abc"],
)
def test_snapshot_identifiers_reject_credential_like_material(snapshot_id):
    with pytest.raises(ValueError, match="credential-like"):
        snapshot(snapshot_id=snapshot_id)


def test_parser_rejects_credential_like_availability_evidence_reference():
    raw = b'{"data":[{"Date":"2024-01-10","Code":"7203","ExRT":"1","AdjFactor":0.5}]}'
    snap = snapshot(payload=raw)

    with pytest.raises(RawPayloadVaultError, match="credential-like"):
        derive_event_observation(
            snap,
            raw,
            record_ordinal=0,
            availability_state="known",
            source_available_at_utc="2024-01-01T00:00:00Z",
            availability_evidence_ref="https://example.invalid/proof?token=secret",
        )


def test_vault_normalizes_excessive_snapshot_metadata_nesting_without_partial_storage():
    raw = b'{"data":[]}'
    snap = snapshot(payload=raw)
    # Simulate an object mutated after construction; replace() re-runs the
    # RetrievalSnapshot validator, whose JSON decoder can raise RecursionError.
    object.__setattr__(
        snap,
        "request_params_json",
        "[" * 10000 + "0" + "]" * 10000,
    )
    vault = InMemoryRawPayloadVault()

    with pytest.raises(RawPayloadVaultError, match="metadata failed revalidation"):
        vault.put(snap, raw)

    assert vault._payload_refs == {}
    assert vault._payload_store._objects == {}
    assert vault._snapshots == {}
    assert vault._total_bytes == 0


def test_vault_uses_store_issued_non_transferable_payload_receipt():
    from jquants_lab.raw_payload_store import RawPayloadRef, InMemoryRawPayloadStore, ParserIdentity

    identity = ParserIdentity(
        parser_name="test-pit-parser",
        schema_version="1",
        build_sha256=hashlib.sha256(b"test-parser-build").hexdigest(),
    )
    store = InMemoryRawPayloadStore(
        supported_parsers=frozenset({identity}),
        max_payload_bytes=1024,
        max_total_bytes=2048,
    )
    raw = b'{"data":[]}'
    snap = snapshot(payload=raw)
    vault = InMemoryRawPayloadVault(payload_store=store, parser_identity=identity)

    vault.put(snap, raw)

    receipt = vault._payload_refs[snap.snapshot_id]
    assert type(receipt) is RawPayloadRef
    assert store.read(receipt) == raw
    assert vault.read_back(snap) == raw


def test_vault_readback_fails_closed_after_underlying_receipt_is_revoked():
    raw = b'{"data":[]}'
    snap = snapshot(payload=raw)
    vault = InMemoryRawPayloadVault()
    vault.put(snap, raw)
    receipt = vault._payload_refs[snap.snapshot_id]

    assert vault._payload_store.purge(receipt) is True
    with pytest.raises(RawPayloadVaultError, match="receipt failed verification"):
        vault.read_back(snap)


def test_identical_payload_snapshots_share_content_receipt_and_purge_is_global():
    raw = b'{"data":[{"Date":"2024-01-10","Code":"7203","ExRT":"1","AdjFactor":0.5}]}'
    first = snapshot(snapshot_id="shared-content-1", payload=raw)
    second = snapshot(snapshot_id="shared-content-2", payload=raw)
    vault = InMemoryRawPayloadVault()

    vault.put(first, raw)
    vault.put(second, raw)

    first_ref = vault._payload_refs[first.snapshot_id]
    second_ref = vault._payload_refs[second.snapshot_id]
    assert first_ref._receipt_token is second_ref._receipt_token
    assert len(vault._payload_store._objects) == 1
    assert vault.read_back(first) == raw
    assert vault.read_back(second) == raw

    # Store purge is content-address scoped: it revokes every snapshot receipt
    # for the same bytes, not one snapshot ID in isolation.
    assert vault._payload_store.purge(first_ref) is True
    for snap in (first, second):
        with pytest.raises(RawPayloadVaultError, match="receipt failed verification"):
            vault.read_back(snap)


def test_injected_store_capacity_failure_leaves_vault_metadata_unchanged():
    from jquants_lab.raw_payload_store import InMemoryRawPayloadStore, ParserIdentity

    identity = ParserIdentity(
        parser_name="test-pit-parser",
        schema_version="1",
        build_sha256=hashlib.sha256(b"test-parser-build").hexdigest(),
    )
    raw = b'{"data":[]}'
    external_store = InMemoryRawPayloadStore(
        supported_parsers=frozenset({identity}),
        max_payload_bytes=1,
        max_total_bytes=1,
    )
    vault = InMemoryRawPayloadVault(
        payload_store=external_store,
        parser_identity=identity,
        max_payload_bytes=1024,
        max_total_bytes=1024,
    )
    snap = snapshot(snapshot_id="external-store-full", payload=raw)

    with pytest.raises(RawPayloadVaultError, match="custody store rejected bytes"):
        vault.put(snap, raw)

    assert vault._snapshots == {}
    assert vault._payload_refs == {}
    assert vault._total_bytes == 0
    assert external_store._objects == {}
    assert external_store._receipts == {}


def test_vault_detaches_caller_owned_parser_identity_at_construction():
    from jquants_lab.raw_payload_store import ParserIdentity

    identity = ParserIdentity(
        parser_name="test-pit-parser",
        schema_version="1",
        build_sha256=hashlib.sha256(b"test-parser-build").hexdigest(),
    )
    vault = InMemoryRawPayloadVault(parser_identity=identity)
    raw = b'{"data":[]}'
    snap = snapshot(snapshot_id="parser-identity-detach", payload=raw)

    # frozen=True does not prevent deliberate mutation through object.__setattr__.
    object.__setattr__(identity, "parser_name", "mutated-parser")

    vault.put(snap, raw)

    assert vault._parser_identity.parser_name == "test-pit-parser"
    assert vault.read_back(snap) == raw


def _evil_string(calls, value):
    class EvilString(str):
        def __eq__(self, other):
            calls.append("eq")
            return True

        def __hash__(self):
            calls.append("hash")
            return 1

    return EvilString(value)


def test_snapshot_rejects_request_params_json_string_subclass_before_eq_hash():
    snap = snapshot(payload=b'{"data":[]}')
    calls = []
    forged = _evil_string(calls, snap.request_params_json)

    with pytest.raises(ValueError, match="request_params_json must be an exact string"):
        replace(snap, request_params_json=forged)

    assert calls == []


def test_vault_put_revalidates_mutated_request_params_json_before_storage():
    raw = b'{"data":[]}'
    snap = snapshot(payload=raw)
    calls = []
    object.__setattr__(
        snap, "request_params_json", _evil_string(calls, snap.request_params_json)
    )
    vault = InMemoryRawPayloadVault()

    with pytest.raises(RawPayloadVaultError, match="revalidation"):
        vault.put(snap, raw)

    assert calls == []
    assert vault._payload_refs == {}
    assert vault._payload_store._objects == {}
    assert vault._snapshots == {}
    assert vault._total_bytes == 0


def test_vault_read_back_revalidates_mutated_request_params_json_before_comparison():
    raw = b'{"data":[]}'
    snap = snapshot(payload=raw)
    vault = InMemoryRawPayloadVault()
    vault.put(snap, raw)
    calls = []
    object.__setattr__(
        snap, "request_params_json", _evil_string(calls, snap.request_params_json)
    )

    with pytest.raises(RawPayloadVaultError, match="revalidation"):
        vault.read_back(snap)

    assert calls == []


def test_strict_as_of_from_vault_revalidates_request_params_json_without_eq_hash():
    raw = b'{"data":[{"Date":"2024-01-10","Code":"7203","ExRT":"1","AdjFactor":0.5}]}'
    snap = snapshot(payload=raw)
    vault = InMemoryRawPayloadVault()
    vault.put(snap, raw)
    observation = derive_event_observation(snap, raw, record_ordinal=0)
    calls = []
    object.__setattr__(
        snap, "request_params_json", _evil_string(calls, snap.request_params_json)
    )

    with pytest.raises(RawPayloadVaultError, match="revalidation"):
        strict_as_of_observations_from_vault(
            [observation], [snap], vault,
            as_of_utc="2024-02-01T00:00:00Z", as_of_date="2024-02-01",
        )

    assert calls == []


def test_derive_revalidates_mutated_snapshot_without_running_caller_eq_hash():
    raw = b'{"data":[{"Date":"2024-01-10","Code":"7203","ExRT":"1","AdjFactor":0.5}]}'
    snap = snapshot(payload=raw)
    calls = []
    object.__setattr__(snap, "source", _evil_string(calls, "J-Quants"))

    with pytest.raises(RawPayloadVaultError, match="revalidation"):
        derive_event_observation(snap, raw, record_ordinal=0)
    assert calls == []


def test_verify_revalidates_mutated_observation_without_running_caller_eq_hash():
    raw = b'{"data":[{"Date":"2024-01-10","Code":"7203","ExRT":"1","AdjFactor":0.5}]}'
    snap = snapshot(payload=raw)
    observation = derive_event_observation(snap, raw, record_ordinal=0)
    calls = []
    object.__setattr__(observation, "code", _evil_string(calls, "7203"))

    with pytest.raises(RawPayloadVaultError, match="revalidation"):
        verify_event_observation_payload_binding(observation, snap, raw)
    assert calls == []


def test_strict_as_of_from_vault_revalidates_ids_without_caller_eq_hash():
    raw = b'{"data":[{"Date":"2024-01-10","Code":"7203","ExRT":"1","AdjFactor":0.5}]}'
    snap = snapshot(payload=raw)
    vault = InMemoryRawPayloadVault()
    vault.put(snap, raw)
    observation = derive_event_observation(snap, raw, record_ordinal=0)

    for mutate_snapshot, mutate_observation in ((True, False), (False, True)):
        calls = []
        snap_arg = snapshot(payload=raw)
        obs_arg = derive_event_observation(snap_arg, raw, record_ordinal=0)
        if mutate_snapshot:
            object.__setattr__(snap_arg, "snapshot_id", _evil_string(calls, "s0"))
        if mutate_observation:
            object.__setattr__(obs_arg, "snapshot_id", _evil_string(calls, "s0"))
        with pytest.raises(RawPayloadVaultError, match="revalidation"):
            strict_as_of_observations_from_vault(
                [obs_arg], [snap_arg], vault,
                as_of_utc="2024-02-01T00:00:00Z", as_of_date="2024-02-01",
            )
        assert calls == []


def test_parser_rejects_invalid_utf8_payload():
    raw = b'{"data":[],"note":"\xff"}'
    snap = snapshot(payload=raw)

    with pytest.raises(RawPayloadVaultError, match="valid UTF-8 JSON"):
        derive_event_observation(snap, raw, record_ordinal=0)
