"""Synthetic-only immutable raw-payload custody contract.

This module defines a minimal content-addressed storage interface and an
in-memory fake implementation for tests. It performs no filesystem, network,
cloud, database, or production persistence operations.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Protocol


_SHA256_RE = re.compile(r"^sha256:([0-9a-f]{64})$")


def _required_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{field} must be a non-empty trimmed string")
    return value


@dataclass(frozen=True)
class ParserIdentity:
    """Reproducible parser identity; build_id should be a source commit/build digest."""

    schema_version: str
    package: str
    build_id: str

    def __post_init__(self) -> None:
        _required_text(self.schema_version, "schema_version")
        _required_text(self.package, "package")
        _required_text(self.build_id, "build_id")

    @property
    def fingerprint(self) -> str:
        canonical = json.dumps(
            [self.schema_version, self.package, self.build_id],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True)
class RawPayloadReceipt:
    """Immutable address and integrity metadata for one retained response body."""

    reference: str
    byte_length: int
    sha256: str
    parser_identity: ParserIdentity

    def __post_init__(self) -> None:
        _validate_reference(self.reference)
        if type(self.byte_length) is not int or self.byte_length <= 0:
            raise ValueError("byte_length must be a positive integer")
        if not isinstance(self.sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("sha256 must be lowercase SHA-256 hex")
        if self.reference != f"sha256:{self.sha256}":
            raise ValueError("reference must match sha256")
        if not isinstance(self.parser_identity, ParserIdentity):
            raise ValueError("parser_identity must be a ParserIdentity")


class RawPayloadStore(Protocol):
    """Minimal immutable store contract; implementations must not overwrite refs."""

    def put(self, payload: bytes) -> str:
        """Retain exact bytes and return a stable content-addressed reference."""
        ...

    def read(self, reference: str) -> bytes:
        """Return exact bytes for a reference or fail if unavailable/corrupt."""
        ...


class InMemoryRawPayloadStore:
    """In-memory fake store for synthetic tests only; not production persistence."""

    def __init__(self) -> None:
        self._objects: dict[str, bytes] = {}

    def put(self, payload: bytes) -> str:
        if type(payload) is not bytes or not payload:
            raise ValueError("payload must be non-empty bytes")
        digest = hashlib.sha256(payload).hexdigest()
        reference = f"sha256:{digest}"
        existing = self._objects.get(reference)
        if existing is not None and existing != payload:
            raise ValueError("immutable payload reference collision; overwrite refused")
        if existing is None:
            self._objects[reference] = payload
        return reference

    def read(self, reference: str) -> bytes:
        digest = _validate_reference(reference)
        try:
            payload = self._objects[reference]
        except KeyError as exc:
            raise ValueError("raw payload reference is missing") from exc
        if type(payload) is not bytes or hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError("stored raw payload failed SHA-256 verification")
        return payload


def _validate_reference(reference: object) -> str:
    if not isinstance(reference, str):
        raise ValueError("reference must be a sha256 content address")
    match = _SHA256_RE.fullmatch(reference)
    if match is None:
        raise ValueError("reference must be a sha256 content address")
    return match.group(1)


def retain_raw_payload(
    payload: bytes,
    *,
    store: RawPayloadStore,
    parser_identity: ParserIdentity,
) -> RawPayloadReceipt:
    """Store exact bytes, read them back, and verify length/hash before trusting receipt."""
    if type(payload) is not bytes or not payload:
        raise ValueError("payload must be non-empty bytes")
    if not isinstance(parser_identity, ParserIdentity):
        raise ValueError("parser_identity must be a ParserIdentity")
    expected_sha256 = hashlib.sha256(payload).hexdigest()
    reference = store.put(payload)
    if reference != f"sha256:{expected_sha256}":
        raise ValueError("store returned a reference that does not match payload bytes")
    receipt = RawPayloadReceipt(
        reference=reference,
        byte_length=len(payload),
        sha256=expected_sha256,
        parser_identity=parser_identity,
    )
    read_verified_payload(receipt, store=store)
    return receipt


def read_verified_payload(
    receipt: RawPayloadReceipt,
    *,
    store: RawPayloadStore,
) -> bytes:
    """Read a retained body and verify its content address, byte length, and digest."""
    if not isinstance(receipt, RawPayloadReceipt):
        raise ValueError("receipt must be a RawPayloadReceipt")
    payload = store.read(receipt.reference)
    if type(payload) is not bytes:
        raise ValueError("store returned a non-bytes payload")
    if len(payload) != receipt.byte_length:
        raise ValueError("stored raw payload byte length does not match receipt")
    digest = hashlib.sha256(payload).hexdigest()
    if digest != receipt.sha256 or receipt.reference != f"sha256:{digest}":
        raise ValueError("stored raw payload SHA-256 does not match receipt")
    return payload
