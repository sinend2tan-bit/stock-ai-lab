"""Synthetic-only content-addressed raw-payload custody contract.

This module intentionally provides an in-memory test double only. It performs
no filesystem, network, cloud, credential, provider, or model integration.
A production adapter requires a separate design and review.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from typing import Final


_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_PARSER_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


@dataclass(frozen=True)
class ParserIdentity:
    """Immutable identity of the parser that will interpret retained bytes."""

    parser_name: str
    schema_version: str
    build_sha256: str

    def __post_init__(self) -> None:
        if (not isinstance(self.parser_name, str)
                or not _PARSER_NAME_RE.fullmatch(self.parser_name)):
            raise ValueError("parser_name must be a normalized identifier")
        if (not isinstance(self.schema_version, str)
                or not self.schema_version
                or self.schema_version != self.schema_version.strip()
                or len(self.schema_version) > 64):
            raise ValueError("schema_version must be a non-empty trimmed version")
        if (not isinstance(self.build_sha256, str)
                or not _SHA256_RE.fullmatch(self.build_sha256)):
            raise ValueError("build_sha256 must be lowercase SHA-256 hex")


@dataclass(frozen=True)
class RawPayloadRef:
    """Content address plus integrity and parser identity metadata."""

    sha256: str
    byte_length: int
    parser_identity: ParserIdentity

    def __post_init__(self) -> None:
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise ValueError("sha256 must be lowercase SHA-256 hex")
        if type(self.byte_length) is not int or self.byte_length <= 0:
            raise ValueError("byte_length must be a positive integer")
        if not isinstance(self.parser_identity, ParserIdentity):
            raise ValueError("parser_identity must be a ParserIdentity")


class InMemoryRawPayloadStore:
    """Immutable content-addressed fake used only for synthetic acceptance tests.

    Parser identities are allowlisted at construction. There is deliberately
    no update, delete, persistence, or provider-facing method.
    """

    def __init__(self, *, supported_parsers: frozenset[ParserIdentity]) -> None:
        if type(supported_parsers) is not frozenset or not supported_parsers:
            raise ValueError("supported_parsers must be a non-empty frozenset")
        if any(not isinstance(item, ParserIdentity) for item in supported_parsers):
            raise ValueError("supported_parsers contains an invalid parser identity")
        self._supported_parsers = supported_parsers
        self._objects: dict[str, bytes] = {}

    def put(self, raw_bytes: bytes, *, parser_identity: ParserIdentity) -> RawPayloadRef:
        """Store exact non-empty bytes once and return a stable content reference."""
        if type(raw_bytes) is not bytes or not raw_bytes:
            raise ValueError("raw_bytes must be non-empty bytes")
        self._require_supported_parser(parser_identity)
        digest = hashlib.sha256(raw_bytes).hexdigest()
        existing = self._objects.get(digest)
        if existing is not None and existing != raw_bytes:
            # Defensive collision handling: never replace an existing object.
            raise ValueError("content-address collision; overwrite refused")
        if existing is None:
            self._objects[digest] = raw_bytes
        return RawPayloadRef(
            sha256=digest,
            byte_length=len(raw_bytes),
            parser_identity=parser_identity,
        )

    def read(self, ref: RawPayloadRef) -> bytes:
        """Read and re-verify exact bytes on every access."""
        if not isinstance(ref, RawPayloadRef):
            raise ValueError("ref must be a RawPayloadRef")
        self._require_supported_parser(ref.parser_identity)
        raw_bytes = self._objects.get(ref.sha256)
        if raw_bytes is None:
            raise ValueError("raw payload reference is missing")
        actual_length = len(raw_bytes)
        actual_digest = hashlib.sha256(raw_bytes).hexdigest()
        if actual_length != ref.byte_length:
            raise ValueError("raw payload byte length mismatch")
        if actual_digest != ref.sha256:
            raise ValueError("raw payload SHA-256 mismatch")
        return raw_bytes

    def verify(self, ref: RawPayloadRef) -> bool:
        """Return true only after a full integrity-checked read-back."""
        self.read(ref)
        return True

    def _require_supported_parser(self, parser_identity: ParserIdentity) -> None:
        if not isinstance(parser_identity, ParserIdentity):
            raise ValueError("parser_identity must be a ParserIdentity")
        if parser_identity not in self._supported_parsers:
            raise ValueError("unsupported parser identity")
