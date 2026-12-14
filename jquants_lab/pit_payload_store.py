"""Synthetic-only, process-local raw-payload custody contract.

This is a test double, not durable storage. It performs content-addressed
in-memory writes and read-back verification only. It has no filesystem,
network, credentials, database, or production integration.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

from .pit_store import RetrievalSnapshot


@dataclass(frozen=True)
class PayloadCustodyReceipt:
    snapshot_id: str
    payload_ref: str
    sha256: str
    byte_length: int
    read_back_verified: bool
    storage_scope: str = "process_memory_only"


class InMemoryRawPayloadStore:
    """Minimal immutable-by-interface content-addressed store for tests."""

    def __init__(self) -> None:
        self._payloads: dict[str, bytes] = {}

    @staticmethod
    def _digest(raw_payload: bytes) -> str:
        if type(raw_payload) is not bytes or not raw_payload:
            raise ValueError("raw_payload must be non-empty immutable bytes")
        return hashlib.sha256(raw_payload).hexdigest()

    def put(self, raw_payload: bytes) -> str:
        digest = self._digest(raw_payload)
        payload_ref = f"sha256:{digest}"
        existing = self._payloads.get(payload_ref)
        if existing is not None and existing != raw_payload:
            raise ValueError("content-address collision; refusing overwrite")
        if existing is None:
            self._payloads[payload_ref] = raw_payload
        return payload_ref

    def read(
        self,
        payload_ref: str,
        *,
        expected_sha256: str | None = None,
        expected_bytes: int | None = None,
    ) -> bytes:
        if not isinstance(payload_ref, str) or not payload_ref.startswith("sha256:"):
            raise ValueError("payload_ref must use sha256:<lowercase-hex>")
        digest = payload_ref.removeprefix("sha256:")
        if (len(digest) != 64
                or any(ch not in "0123456789abcdef" for ch in digest)):
            raise ValueError("payload_ref must use sha256:<lowercase-hex>")
        raw_payload = self._payloads.get(payload_ref)
        if raw_payload is None:
            raise KeyError("payload_ref is not present in this process-local store")
        actual_digest = hashlib.sha256(raw_payload).hexdigest()
        if actual_digest != digest:
            raise ValueError("stored payload digest does not match its content address")
        if expected_sha256 is not None and actual_digest != expected_sha256:
            raise ValueError("stored payload does not match expected SHA-256")
        if expected_bytes is not None and len(raw_payload) != expected_bytes:
            raise ValueError("stored payload does not match expected byte length")
        return raw_payload

    def __len__(self) -> int:
        return len(self._payloads)


def store_snapshot_payload(
    snapshot: RetrievalSnapshot,
    raw_payload: bytes,
    store: InMemoryRawPayloadStore,
) -> PayloadCustodyReceipt:
    """Store exact bytes and verify an independent read-back against metadata."""
    if not isinstance(snapshot, RetrievalSnapshot):
        raise ValueError("snapshot must be a RetrievalSnapshot")
    if not isinstance(store, InMemoryRawPayloadStore):
        raise ValueError("store must be an InMemoryRawPayloadStore")
    digest = InMemoryRawPayloadStore._digest(raw_payload)
    if len(raw_payload) != snapshot.raw_payload_bytes:
        raise ValueError("raw payload byte length does not match snapshot metadata")
    if digest != snapshot.raw_payload_sha256:
        raise ValueError("raw payload SHA-256 does not match snapshot metadata")

    payload_ref = store.put(raw_payload)
    read_back = store.read(
        payload_ref,
        expected_sha256=snapshot.raw_payload_sha256,
        expected_bytes=snapshot.raw_payload_bytes,
    )
    if read_back != raw_payload:
        raise ValueError("raw payload read-back differs from submitted bytes")

    return PayloadCustodyReceipt(
        snapshot_id=snapshot.snapshot_id,
        payload_ref=payload_ref,
        sha256=digest,
        byte_length=len(raw_payload),
        read_back_verified=True,
    )


def verify_snapshot_payload_receipt(
    snapshot: RetrievalSnapshot,
    receipt: PayloadCustodyReceipt,
    store: InMemoryRawPayloadStore,
) -> bool:
    """Re-read a receipt and verify its binding to the supplied snapshot."""
    if not isinstance(snapshot, RetrievalSnapshot):
        raise ValueError("snapshot must be a RetrievalSnapshot")
    if not isinstance(receipt, PayloadCustodyReceipt):
        raise ValueError("receipt must be a PayloadCustodyReceipt")
    if not isinstance(store, InMemoryRawPayloadStore):
        raise ValueError("store must be an InMemoryRawPayloadStore")
    if receipt.storage_scope != "process_memory_only" or not receipt.read_back_verified:
        raise ValueError("receipt does not assert a supported read-back verification")
    if receipt.snapshot_id != snapshot.snapshot_id:
        raise ValueError("receipt snapshot_id does not match snapshot")
    if receipt.sha256 != snapshot.raw_payload_sha256:
        raise ValueError("receipt SHA-256 does not match snapshot")
    if receipt.byte_length != snapshot.raw_payload_bytes:
        raise ValueError("receipt byte length does not match snapshot")
    store.read(
        receipt.payload_ref,
        expected_sha256=snapshot.raw_payload_sha256,
        expected_bytes=snapshot.raw_payload_bytes,
    )
    return True
