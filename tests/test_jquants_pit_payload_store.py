import hashlib

import pytest

from jquants_lab.pit_payload_store import (
    InMemoryRawPayloadStore,
    store_snapshot_payload,
    verify_snapshot_payload_receipt,
)
from jquants_lab.pit_store import create_retrieval_snapshot


def make_snapshot(raw):
    return create_retrieval_snapshot(
        snapshot_id="snap-1",
        request_id="request-1",
        source="synthetic-provider",
        api_version="v1",
        endpoint="/synthetic/records",
        request_params={"from": "2024-01-01"},
        page_index=0,
        cursor_in=None,
        cursor_out=None,
        retrieved_at_utc="2024-01-02T00:00:00Z",
        http_status=200,
        raw_payload=raw,
        parser_version="synthetic-parser-1",
    )


def test_store_snapshot_payload_keeps_exact_bytes_and_verifies_read_back():
    raw = b'{"data":[{"Code":"7203","AdjFactor":0.1234567890123456789}]}'
    snapshot = make_snapshot(raw)
    store = InMemoryRawPayloadStore()

    receipt = store_snapshot_payload(snapshot, raw, store)

    assert receipt.snapshot_id == "snap-1"
    assert receipt.payload_ref == f"sha256:{hashlib.sha256(raw).hexdigest()}"
    assert receipt.sha256 == snapshot.raw_payload_sha256
    assert receipt.byte_length == len(raw)
    assert receipt.read_back_verified is True
    assert receipt.storage_scope == "process_memory_only"
    assert store.read(receipt.payload_ref) == raw
    assert verify_snapshot_payload_receipt(snapshot, receipt, store)


def test_store_is_idempotent_for_identical_content_and_does_not_add_duplicates():
    raw = b'{"data":[]}'
    store = InMemoryRawPayloadStore()

    first = store.put(raw)
    second = store.put(raw)

    assert first == second
    assert len(store) == 1
    assert store.read(first) == raw


@pytest.mark.parametrize("raw", [b"", bytearray(b"mutable"), memoryview(b"view")])
def test_store_rejects_empty_or_mutable_payloads(raw):
    store = InMemoryRawPayloadStore()
    with pytest.raises(ValueError, match="immutable bytes"):
        store.put(raw)


def test_store_snapshot_rejects_byte_length_mismatch_before_write():
    raw = b'{"data":[]}'
    snapshot = make_snapshot(raw)
    store = InMemoryRawPayloadStore()

    with pytest.raises(ValueError, match="byte length"):
        store_snapshot_payload(snapshot, raw + b" ", store)

    assert len(store) == 0


def test_store_snapshot_rejects_digest_mismatch_before_write():
    raw = b'{"data":[]}'
    snapshot = make_snapshot(raw)
    store = InMemoryRawPayloadStore()

    with pytest.raises(ValueError, match="SHA-256"):
        store_snapshot_payload(snapshot, b'{"data":[1]}', store)

    assert len(store) == 0


def test_read_rejects_missing_and_malformed_references():
    store = InMemoryRawPayloadStore()

    with pytest.raises(ValueError, match="sha256"):
        store.read("not-a-reference")
    with pytest.raises(KeyError, match="not present"):
        store.read("sha256:" + "0" * 64)


def test_read_detects_corrupted_stored_bytes():
    raw = b'{"data":[]}'
    store = InMemoryRawPayloadStore()
    payload_ref = store.put(raw)

    # Simulate corruption beneath the public API; normal callers cannot mutate bytes.
    store._payloads[payload_ref] = b'{"data":[1]}'

    with pytest.raises(ValueError, match="digest"):
        store.read(payload_ref)


def test_receipt_verification_rejects_wrong_snapshot_or_missing_payload():
    raw = b'{"data":[]}'
    snapshot = make_snapshot(raw)
    store = InMemoryRawPayloadStore()
    receipt = store_snapshot_payload(snapshot, raw, store)
    other_snapshot = create_retrieval_snapshot(
        snapshot_id="snap-other",
        request_id="request-1",
        source="synthetic-provider",
        api_version="v1",
        endpoint="/synthetic/records",
        request_params={"from": "2024-01-01"},
        page_index=0,
        cursor_in=None,
        cursor_out=None,
        retrieved_at_utc="2024-01-02T00:00:00Z",
        http_status=200,
        raw_payload=raw,
        parser_version="synthetic-parser-1",
    )

    with pytest.raises(ValueError, match="snapshot_id"):
        verify_snapshot_payload_receipt(other_snapshot, receipt, store)

    del store._payloads[receipt.payload_ref]
    with pytest.raises(KeyError, match="not present"):
        verify_snapshot_payload_receipt(snapshot, receipt, store)
