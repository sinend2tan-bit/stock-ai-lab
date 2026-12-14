"""Ephemeral exact-byte custody and parser-derived binding for synthetic PIT tests.

This module is deliberately NOT durable storage and is not wired to provider
retrieval, production parsing, Gate B, or model training. It verifies that
observations are derived from the exact bytes retained by the in-memory vault.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from .pit_store import (
    EventObservation,
    RetrievalSnapshot,
    create_event_observation,
)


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


def _decode_verified_payload(snapshot: RetrievalSnapshot, raw_payload: bytes) -> dict[str, Any]:
    if not isinstance(snapshot, RetrievalSnapshot):
        raise RawPayloadVaultError("snapshot must be a RetrievalSnapshot")
    if type(raw_payload) is not bytes or not raw_payload:
        raise RawPayloadVaultError("raw_payload must be non-empty immutable bytes")
    if len(raw_payload) != snapshot.raw_payload_bytes:
        raise RawPayloadVaultError("raw payload byte count does not match snapshot")
    if hashlib.sha256(raw_payload).hexdigest() != snapshot.raw_payload_sha256:
        raise RawPayloadVaultError("raw payload SHA-256 does not match snapshot")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise RawPayloadVaultError(f"duplicate JSON object key: {key}")
            result[key] = value
        return result

    try:
        root = json.loads(
            raw_payload.decode("utf-8"),
            parse_float=str,
            parse_int=str,
            object_pairs_hook=unique_object,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RawPayloadVaultError("raw payload is not valid UTF-8 JSON") from exc
    if not isinstance(root, dict):
        raise RawPayloadVaultError("raw payload root must be a JSON object")
    records = root.get("data")
    if not isinstance(records, list):
        raise RawPayloadVaultError("raw payload must contain a data array")
    payload_cursor = root.get("pagination_key")
    if payload_cursor != snapshot.cursor_out:
        raise RawPayloadVaultError("payload pagination_key does not match snapshot cursor_out")
    return {"root": root, "records": records}


def derive_event_observation(
    snapshot: RetrievalSnapshot,
    raw_payload: bytes,
    *,
    record_ordinal: int,
    availability_state: str = "unknown",
    source_available_at_utc: str | None = None,
    availability_evidence_ref: str | None = None,
) -> EventObservation:
    """Derive one corporate-action observation from its exact payload record.

    The record ordinal is the zero-based index in the response's data array.
    J-Quants daily OHLC uses Date, Code, ExRT and AdjFactor. Numeric JSON tokens
    are retained as strings during parsing to avoid binary-float conversion.
    """
    parsed = _decode_verified_payload(snapshot, raw_payload)
    records = parsed["records"]
    if type(record_ordinal) is not int or not 0 <= record_ordinal < len(records):
        raise RawPayloadVaultError("record_ordinal is outside the payload data array")
    record = records[record_ordinal]
    if not isinstance(record, dict):
        raise RawPayloadVaultError("payload record must be a JSON object")
    code = record.get("Code")
    effective_date = record.get("Date")
    ex_rights_type = record.get("ExRT")
    factor = record.get("AdjFactor")
    if not all(isinstance(value, str) and value for value in
               (code, effective_date, ex_rights_type, factor)):
        raise RawPayloadVaultError("payload record lacks required Code/Date/ExRT/AdjFactor values")
    return create_event_observation(
        snapshot=snapshot,
        record_ordinal=record_ordinal,
        code=code,
        effective_date=effective_date,
        ex_rights_type=ex_rights_type,
        adjustment_factor_token=factor,
        availability_state=availability_state,
        source_available_at_utc=source_available_at_utc,
        availability_evidence_ref=availability_evidence_ref,
    )


def verify_event_observation_payload_binding(
    observation: EventObservation,
    snapshot: RetrievalSnapshot,
    raw_payload: bytes,
) -> bool:
    """Reparse exact bytes and reject caller-forged observation fields."""
    if not isinstance(observation, EventObservation):
        raise RawPayloadVaultError("observation must be an EventObservation")
    derived = derive_event_observation(
        snapshot,
        raw_payload,
        record_ordinal=observation.record_ordinal,
        availability_state=observation.availability_state,
        source_available_at_utc=observation.source_available_at_utc,
        availability_evidence_ref=observation.availability_evidence_ref,
    )
    if derived != observation:
        raise RawPayloadVaultError("observation fields do not match the payload record at its ordinal")
    return True
