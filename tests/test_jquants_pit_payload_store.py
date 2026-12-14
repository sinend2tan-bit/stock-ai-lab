from dataclasses import replace
import hashlib

import pytest

from jquants_lab.pit_payload_store import (
    InMemoryRawPayloadStore,
    ParserIdentity,
    RawPayloadReceipt,
    read_verified_payload,
    retain_raw_payload,
)


def parser_identity(build_id="abc123"):
    return ParserIdentity(
        schema_version="pit-payload-v1",
        package="jquants_lab.pit_parser",
        build_id=build_id,
    )


def test_retain_writes_exact_bytes_and_reads_back_verified_content():
    store = InMemoryRawPayloadStore()
    raw = b'{"data":[{"Code":"7203","AdjFactor":0.1234567890123456789}]}'

    receipt = retain_raw_payload(raw, store=store, parser_identity=parser_identity())

    assert receipt.reference == f"sha256:{hashlib.sha256(raw).hexdigest()}"
    assert receipt.byte_length == len(raw)
    assert receipt.sha256 == hashlib.sha256(raw).hexdigest()
    assert read_verified_payload(receipt, store=store) == raw


def test_same_content_is_idempotent_and_different_content_gets_new_address():
    store = InMemoryRawPayloadStore()
    first = b"first response"
    second = b"second response"

    first_ref = store.put(first)
    assert store.put(first) == first_ref
    second_ref = store.put(second)

    assert second_ref != first_ref
    assert store.read(first_ref) == first
    assert store.read(second_ref) == second


def test_missing_reference_fails_closed():
    store = InMemoryRawPayloadStore()
    receipt = RawPayloadReceipt(
        reference="sha256:" + "0" * 64,
        byte_length=1,
        sha256="0" * 64,
        parser_identity=parser_identity(),
    )
    with pytest.raises(ValueError, match="missing"):
        read_verified_payload(receipt, store=store)


def test_changed_stored_bytes_are_detected_on_every_read():
    store = InMemoryRawPayloadStore()
    receipt = retain_raw_payload(b"original", store=store, parser_identity=parser_identity())
    store._objects[receipt.reference] = b"tampered"

    with pytest.raises(ValueError, match="SHA-256"):
        read_verified_payload(receipt, store=store)


def test_receipt_length_or_hash_tampering_is_rejected():
    store = InMemoryRawPayloadStore()
    receipt = retain_raw_payload(b"original", store=store, parser_identity=parser_identity())

    with pytest.raises(ValueError, match="byte length"):
        read_verified_payload(replace(receipt, byte_length=receipt.byte_length + 1), store=store)

    with pytest.raises(ValueError, match="reference must match sha256"):
        replace(receipt, sha256="0" * 64)


@pytest.mark.parametrize("reference", ["", "file:///tmp/payload", "sha256:ABC", "sha256:" + "g" * 64])
def test_non_content_addressed_references_are_rejected(reference):
    with pytest.raises(ValueError, match="sha256 content address"):
        RawPayloadReceipt(
            reference=reference,
            byte_length=1,
            sha256="0" * 64,
            parser_identity=parser_identity(),
        )


def test_parser_identity_is_required_and_changes_fingerprint():
    one = parser_identity("commit-one")
    two = parser_identity("commit-two")
    assert one.fingerprint != two.fingerprint
    with pytest.raises(ValueError, match="build_id"):
        ParserIdentity("v1", "parser", " ")
    with pytest.raises(ValueError, match="parser_identity"):
        retain_raw_payload(b"payload", store=InMemoryRawPayloadStore(), parser_identity=None)


def test_store_rejects_empty_or_non_bytes_payloads():
    store = InMemoryRawPayloadStore()
    for payload in (b"", bytearray(b"x"), "text"):
        with pytest.raises(ValueError, match="non-empty bytes"):
            store.put(payload)
