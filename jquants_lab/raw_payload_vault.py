"""Ephemeral exact-byte custody contract for synthetic PIT tests.

This in-memory vault is deliberately NOT durable storage and is not wired to
provider retrieval, production parsing, Gate B, or model training. It provides
a small testable contract: bytes supplied for a RetrievalSnapshot must match
its recorded length and SHA-256, and an existing snapshot ID cannot be
replaced during the vault lifetime.
"""
from __future__ import annotations

import hashlib

from .pit_store import RetrievalSnapshot


class RawPayloadVaultError(ValueError):
    """Raw payload bytes cannot be safely bound to the requested snapshot."""


class InMemoryRawPayloadVault:
    """Process-local, write-once store for exact raw response bytes.

    The vault retains immutable bytes and the exact frozen snapshot metadata
    keyed by snapshot ID. read_back verifies metadata identity, byte count,
    and digest again before returning the exact bytes. Process exit destroys
    all contents.
    """

    def __init__(self) -> None:
        self._payloads: dict[str, bytes] = {}
        self._snapshots: dict[str, RetrievalSnapshot] = {}

    @staticmethod
    def _require_snapshot(snapshot: RetrievalSnapshot) -> None:
        if not isinstance(snapshot, RetrievalSnapshot):
            raise RawPayloadVaultError("snapshot must be a RetrievalSnapshot")

    def put(self, snapshot: RetrievalSnapshot, raw_payload: bytes) -> str:
        """Bind exact response bytes to a snapshot after size/hash validation."""
        self._require_snapshot(snapshot)
        if type(raw_payload) is not bytes or not raw_payload:
            raise RawPayloadVaultError("raw_payload must be non-empty immutable bytes")
        if len(raw_payload) != snapshot.raw_payload_bytes:
            raise RawPayloadVaultError("raw payload byte count does not match snapshot")
        digest = hashlib.sha256(raw_payload).hexdigest()
        if digest != snapshot.raw_payload_sha256:
            raise RawPayloadVaultError("raw payload SHA-256 does not match snapshot")
        if snapshot.snapshot_id in self._payloads:
            raise RawPayloadVaultError("snapshot payload is write-once and already exists")
        self._payloads[snapshot.snapshot_id] = raw_payload
        self._snapshots[snapshot.snapshot_id] = snapshot
        return digest

    def read_back(self, snapshot: RetrievalSnapshot) -> bytes:
        """Return exact stored bytes only after rechecking snapshot identity."""
        self._require_snapshot(snapshot)
        stored_snapshot = self._snapshots.get(snapshot.snapshot_id)
        if stored_snapshot is None:
            raise RawPayloadVaultError("raw payload is not present in this process")
        if snapshot != stored_snapshot:
            raise RawPayloadVaultError("snapshot metadata does not match stored snapshot identity")
        raw_payload = self._payloads[snapshot.snapshot_id]
        if len(raw_payload) != snapshot.raw_payload_bytes:
            raise RawPayloadVaultError("stored raw payload byte count no longer matches snapshot")
        digest = hashlib.sha256(raw_payload).hexdigest()
        if digest != snapshot.raw_payload_sha256:
            raise RawPayloadVaultError("stored raw payload SHA-256 no longer matches snapshot")
        return raw_payload
