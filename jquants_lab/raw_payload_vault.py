"""Ephemeral exact-byte custody and parser-derived binding for synthetic PIT tests.

This module is deliberately NOT durable storage and is not wired to provider
retrieval, production parsing, Gate B, or model training. It verifies that
observations are derived from the exact bytes retained by the in-memory vault.
"""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import replace
from typing import Any

from .raw_payload_store import (
    InMemoryRawPayloadStore,
    ParserIdentity,
    RawPayloadRef,
)

_SYNTHETIC_PARSER_IDENTITY = ParserIdentity(
    parser_name="jquants-pit-parser",
    schema_version="1",
    build_sha256=hashlib.sha256(b"synthetic-jquants-pit-parser-identity-v1").hexdigest(),
)

from .pit_store import (
    EventObservation,
    RetrievalSnapshot,
    create_event_observation,
    strict_as_of_observations,
)


class _JsonNumberToken(str):
    """A JSON numeric token preserved verbatim, distinct from a JSON string."""


class RawPayloadVaultError(ValueError):
    """Raw payload bytes cannot be safely bound to the requested snapshot."""


def _detached_snapshot(snapshot: RetrievalSnapshot) -> RetrievalSnapshot:
    """Revalidate a detached copy before any field is hashed or compared.

    Frozen dataclasses can be mutated with object.__setattr__, including
    replacing a field with a str subclass carrying caller-controlled
    __eq__/__hash__. replace() re-runs __post_init__, which rejects
    non-exact field types, so callers must detach before touching fields.
    """
    if type(snapshot) is not RetrievalSnapshot:
        raise RawPayloadVaultError("snapshot must use the exact RetrievalSnapshot type")
    try:
        return replace(snapshot)
    except (TypeError, ValueError, RecursionError) as exc:
        raise RawPayloadVaultError("snapshot metadata failed revalidation") from exc


def _detached_observation(observation: EventObservation) -> EventObservation:
    """Observation counterpart of _detached_snapshot (same rationale)."""
    if type(observation) is not EventObservation:
        raise RawPayloadVaultError("observation must use the exact EventObservation type")
    try:
        return replace(observation)
    except (TypeError, ValueError, RecursionError) as exc:
        raise RawPayloadVaultError("observation metadata failed revalidation") from exc


class InMemoryRawPayloadVault:
    """Process-local, write-once snapshot index over a bounded content-addressed byte store.

    The vault retains exact frozen snapshot metadata and store-issued receipts
    keyed by snapshot ID. The underlying bounded store owns exact immutable bytes,
    issues non-transferable receipts, and rechecks integrity on every read.
    Process exit destroys all contents. The default parser identity is synthetic
    declared metadata, not evidence that a parser build actually executed.
    """

    def __init__(
        self,
        *,
        max_payload_bytes: int = 8 * 1024 * 1024,
        max_total_bytes: int = 32 * 1024 * 1024,
        max_snapshots: int = 10_000,
        payload_store: InMemoryRawPayloadStore | None = None,
        parser_identity: ParserIdentity = _SYNTHETIC_PARSER_IDENTITY,
    ) -> None:
        if type(max_payload_bytes) is not int or max_payload_bytes <= 0:
            raise RawPayloadVaultError("max_payload_bytes must be a positive integer")
        if type(max_total_bytes) is not int or max_total_bytes <= 0:
            raise RawPayloadVaultError("max_total_bytes must be a positive integer")
        if type(max_snapshots) is not int or max_snapshots <= 0:
            raise RawPayloadVaultError("max_snapshots must be a positive integer")
        if type(parser_identity) is not ParserIdentity:
            raise RawPayloadVaultError("parser_identity must be an exact ParserIdentity")
        if payload_store is not None and type(payload_store) is not InMemoryRawPayloadStore:
            raise RawPayloadVaultError("payload_store must be an InMemoryRawPayloadStore")
        try:
            # Frozen dataclasses can still be mutated with object.__setattr__.
            # Detach caller-owned parser metadata before storing or allowlisting it.
            parser_identity_copy = ParserIdentity(
                parser_name=parser_identity.parser_name,
                schema_version=parser_identity.schema_version,
                build_sha256=parser_identity.build_sha256,
            )
        except (TypeError, ValueError) as exc:
            raise RawPayloadVaultError("parser_identity failed revalidation") from exc
        self._max_payload_bytes = max_payload_bytes
        self._max_total_bytes = max_total_bytes
        self._max_snapshots = max_snapshots
        self._total_bytes = 0
        self._lock = threading.RLock()
        self._payload_store = (
            payload_store
            if payload_store is not None
            else InMemoryRawPayloadStore(
                supported_parsers=frozenset({parser_identity_copy}),
                max_payload_bytes=max_payload_bytes,
                max_total_bytes=max_total_bytes,
            )
        )
        self._parser_identity = parser_identity_copy
        self._payload_refs: dict[str, RawPayloadRef] = {}
        self._snapshots: dict[str, RetrievalSnapshot] = {}

    _snapshot_copy = staticmethod(_detached_snapshot)

    def put(self, snapshot: RetrievalSnapshot, raw_payload: bytes) -> str:
        """Bind exact response bytes to a detached, revalidated snapshot copy."""
        snapshot_copy = self._snapshot_copy(snapshot)
        if type(raw_payload) is not bytes:
            raise RawPayloadVaultError("raw_payload must be immutable bytes")
        if len(raw_payload) != snapshot_copy.raw_payload_bytes:
            raise RawPayloadVaultError("raw payload byte count does not match snapshot")
        if len(raw_payload) > self._max_payload_bytes:
            raise RawPayloadVaultError("raw payload exceeds max_payload_bytes")
        digest = hashlib.sha256(raw_payload).hexdigest()
        if digest != snapshot_copy.raw_payload_sha256:
            raise RawPayloadVaultError("raw payload SHA-256 does not match snapshot")
        with self._lock:
            if snapshot_copy.snapshot_id in self._payload_refs:
                raise RawPayloadVaultError("snapshot payload is write-once and already exists")
            if len(self._snapshots) >= self._max_snapshots:
                raise RawPayloadVaultError("vault snapshot capacity exceeded")
            if self._total_bytes + len(raw_payload) > self._max_total_bytes:
                raise RawPayloadVaultError("vault total byte capacity exceeded")
            try:
                payload_ref = self._payload_store.put(
                    raw_payload,
                    parser_identity=self._parser_identity,
                )
            except ValueError as exc:
                raise RawPayloadVaultError(f"raw payload custody store rejected bytes: {exc}") from exc
            self._payload_refs[snapshot_copy.snapshot_id] = payload_ref
            self._snapshots[snapshot_copy.snapshot_id] = snapshot_copy
            self._total_bytes += len(raw_payload)
        return digest

    def read_back(self, snapshot: RetrievalSnapshot) -> bytes:
        """Return exact stored bytes only after rechecking detached snapshot identity."""
        snapshot_copy = self._snapshot_copy(snapshot)
        with self._lock:
            stored_snapshot = self._snapshots.get(snapshot_copy.snapshot_id)
            if stored_snapshot is None:
                raise RawPayloadVaultError("raw payload is not present in this process")
            if snapshot_copy != stored_snapshot:
                raise RawPayloadVaultError("snapshot metadata does not match stored snapshot identity")
            payload_ref = self._payload_refs.get(snapshot_copy.snapshot_id)
            if payload_ref is None:
                raise RawPayloadVaultError("raw payload receipt is missing for the stored snapshot")
            try:
                raw_payload = self._payload_store.read(payload_ref)
            except ValueError as exc:
                raise RawPayloadVaultError(f"raw payload receipt failed verification: {exc}") from exc
            if len(raw_payload) != snapshot_copy.raw_payload_bytes:
                raise RawPayloadVaultError("stored raw payload byte count no longer matches snapshot")
            digest = hashlib.sha256(raw_payload).hexdigest()
            if digest != snapshot_copy.raw_payload_sha256:
                raise RawPayloadVaultError("stored raw payload SHA-256 no longer matches snapshot")
            return raw_payload


def _decode_verified_payload(snapshot: RetrievalSnapshot, raw_payload: bytes) -> dict[str, Any]:
    snapshot = _detached_snapshot(snapshot)
    if type(raw_payload) is not bytes:
        raise RawPayloadVaultError("raw_payload must be immutable bytes")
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

    def reject_nonstandard_constant(token: str) -> None:
        raise RawPayloadVaultError(f"non-standard JSON constant is not allowed: {token}")

    try:
        root = json.loads(
            raw_payload.decode("utf-8"),
            parse_float=_JsonNumberToken,
            parse_int=_JsonNumberToken,
            parse_constant=reject_nonstandard_constant,
            object_pairs_hook=unique_object,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise RawPayloadVaultError("raw payload is not valid UTF-8 JSON or exceeds parser nesting limits") from exc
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
    snapshot = _detached_snapshot(snapshot)
    if type(availability_state) is not str:
        raise RawPayloadVaultError("availability_state must be an exact string")
    if source_available_at_utc is not None and type(source_available_at_utc) is not str:
        raise RawPayloadVaultError("source_available_at_utc must be an exact string or None")
    if availability_evidence_ref is not None and type(availability_evidence_ref) is not str:
        raise RawPayloadVaultError("availability_evidence_ref must be an exact string or None")
    if (
        snapshot.source != "J-Quants"
        or snapshot.api_version != "v2"
        or snapshot.endpoint != "/v2/equities/bars/daily"
    ):
        raise RawPayloadVaultError(
            "corporate-action parser only supports the J-Quants v2 daily OHLC endpoint"
        )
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
    if not all(type(value) is str and value for value in
               (code, effective_date, ex_rights_type)):
        raise RawPayloadVaultError("payload record lacks string Code/Date/ExRT values")
    if not isinstance(factor, _JsonNumberToken) or not factor:
        raise RawPayloadVaultError("payload AdjFactor must be a JSON numeric token")
    try:
        return create_event_observation(
            snapshot=snapshot,
            record_ordinal=record_ordinal,
            code=code,
            effective_date=effective_date,
            ex_rights_type=ex_rights_type,
            adjustment_factor_token=str(factor),
            availability_state=availability_state,
            source_available_at_utc=source_available_at_utc,
            availability_evidence_ref=availability_evidence_ref,
        )
    except RawPayloadVaultError:
        raise
    except ValueError as exc:
        raise RawPayloadVaultError(f"payload record violates observation schema: {exc}") from exc


def verify_event_observation_payload_binding(
    observation: EventObservation,
    snapshot: RetrievalSnapshot,
    raw_payload: bytes,
) -> bool:
    """Reparse exact bytes and reject caller-forged observation fields."""
    observation = _detached_observation(observation)
    snapshot = _detached_snapshot(snapshot)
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


def strict_as_of_observations_from_vault(
    observations: list[EventObservation],
    snapshots: list[RetrievalSnapshot],
    vault: InMemoryRawPayloadVault,
    *,
    as_of_utc: str,
    as_of_date: str,
) -> dict[str, Any]:
    """Fail closed unless every page and observation revalidates from vault bytes.

    This is the end-to-end synthetic path. The older strict_as_of_observations
    schema function remains available for compatibility and does not itself
    verify payload bytes; callers requiring record-origin checks must use this
    wrapper with the same in-memory vault that accepted the snapshots.
    """
    if type(vault) is not InMemoryRawPayloadVault:
        raise RawPayloadVaultError("vault must be an InMemoryRawPayloadVault")
    if type(snapshots) is not list or not snapshots:
        raise RawPayloadVaultError("snapshots must be a non-empty list")
    # Detach/revalidate before any snapshot_id is hashed or compared, so a
    # field mutated to a str subclass cannot run caller __eq__/__hash__ here.
    snapshots = [_detached_snapshot(snapshot) for snapshot in snapshots]
    by_id: dict[str, RetrievalSnapshot] = {}
    payloads: dict[str, bytes] = {}
    for snapshot in snapshots:
        if snapshot.snapshot_id in by_id:
            raise RawPayloadVaultError("snapshots must have unique valid snapshot ids")
        by_id[snapshot.snapshot_id] = snapshot
        raw_payload = vault.read_back(snapshot)
        _decode_verified_payload(snapshot, raw_payload)
        payloads[snapshot.snapshot_id] = raw_payload
    if type(observations) is not list:
        raise RawPayloadVaultError("observations must be a list")
    observations = [_detached_observation(observation) for observation in observations]
    seen_records: set[tuple[str, int]] = set()
    for observation in observations:
        record_key = (observation.snapshot_id, observation.record_ordinal)
        if record_key in seen_records:
            raise RawPayloadVaultError("duplicate observation for the same snapshot record ordinal")
        seen_records.add(record_key)
        snapshot = by_id.get(observation.snapshot_id)
        if snapshot is None:
            raise RawPayloadVaultError("observation references a snapshot outside the supplied chain")
        verify_event_observation_payload_binding(
            observation, snapshot, payloads[snapshot.snapshot_id]
        )
    return strict_as_of_observations(
        observations,
        snapshots,
        as_of_utc=as_of_utc,
        as_of_date=as_of_date,
    )
