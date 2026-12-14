import hashlib

import pytest

from jquants_lab.pit_store import create_retrieval_snapshot
from jquants_lab.raw_payload_vault import (
    InMemoryRawPayloadVault,
    RawPayloadVaultError,
)


def snapshot(
    snapshot_id="s0",
    payload=b'{"data":[1,2,3]}',
    endpoint="/v2/equities/bars/daily",
):
    return create_retrieval_snapshot(
        snapshot_id=snapshot_id,
        request_id="batch-1",
        source="J-Quants",
        api_version="v2",
        endpoint=endpoint,
        request_params={"from": "2024-01-01", "to": "2024-01-31"},
        page_index=0,
        cursor_in=None,
        cursor_out=None,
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


def test_vault_rejects_empty_or_mutable_payload_input():
    snap = snapshot()
    vault = InMemoryRawPayloadVault()

    with pytest.raises(RawPayloadVaultError, match="immutable bytes"):
        vault.put(snap, bytearray(b"{}"))
    with pytest.raises(RawPayloadVaultError, match="immutable bytes"):
        vault.put(snap, b"")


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
        endpoint="/v2/equities/bars/daily/revised",
    )
    vault = InMemoryRawPayloadVault()
    vault.put(stored, raw)

    # Same ID and bytes are insufficient: the request identity must also match.
    with pytest.raises(RawPayloadVaultError, match="metadata"):
        vault.read_back(different_identity)


def test_vault_read_back_revalidates_the_stored_bytes():
    raw = b'{"data":[]}'
    snap = snapshot(payload=raw)
    vault = InMemoryRawPayloadVault()
    vault.put(snap, raw)
    # Simulate in-process memory corruption; the production API exposes no
    # mutation method, and read_back must still detect altered retained bytes.
    vault._payloads[snap.snapshot_id] = b'{"data":[9]}'

    with pytest.raises(RawPayloadVaultError, match="byte count|SHA-256"):
        vault.read_back(snap)
