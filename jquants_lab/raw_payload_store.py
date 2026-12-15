"""Synthetic-only content-addressed raw-payload custody contract.

This module is an in-memory test double. It provides store-issued receipts,
bounded retention and logical purge only; it does not prove parser execution,
provider origin, request authenticity, retrieval time, snapshot consistency,
durable retention, or secure erasure. A production adapter requires a separate
design and review.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import re
import threading
from typing import Final


_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_PARSER_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_SCHEMA_VERSION_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9]+(?:\.[0-9]+){0,3}$")


@dataclass(frozen=True)
class ParserIdentity:
    """Declared parser metadata; not proof that this parser actually executed."""

    parser_name: str
    schema_version: str
    build_sha256: str

    def __post_init__(self) -> None:
        if type(self) is not ParserIdentity:
            raise ValueError("parser_identity must use the exact ParserIdentity type")
        if type(self.parser_name) is not str or not _PARSER_NAME_RE.fullmatch(self.parser_name):
            raise ValueError("parser_name must be a normalized identifier")
        if (type(self.schema_version) is not str
                or len(self.schema_version) > 32
                or not _SCHEMA_VERSION_RE.fullmatch(self.schema_version)):
            raise ValueError("schema_version must be a numeric dotted version")
        if type(self.build_sha256) is not str or not _SHA256_RE.fullmatch(self.build_sha256):
            raise ValueError("build_sha256 must be lowercase SHA-256 hex")


@dataclass(frozen=True)
class RawPayloadRef:
    """Store-issued receipt for exact bytes and declared parser metadata."""

    sha256: str
    byte_length: int
    parser_identity: ParserIdentity
    _issuer_token: object = field(repr=False)
    _receipt_token: object = field(repr=False)

    def __post_init__(self) -> None:
        if type(self) is not RawPayloadRef:
            raise ValueError("ref must use the exact RawPayloadRef type")
        if type(self.sha256) is not str or not _SHA256_RE.fullmatch(self.sha256):
            raise ValueError("sha256 must be lowercase SHA-256 hex")
        if type(self.byte_length) is not int or self.byte_length < 0:
            raise ValueError("byte_length must be a non-negative integer")
        if type(self.parser_identity) is not ParserIdentity:
            raise ValueError("parser_identity must be a ParserIdentity")


class InMemoryRawPayloadStore:
    """Bounded process-local fake with store-issued, non-transferable receipts.

    Empty byte strings are valid custody objects. Purge revokes all receipts
    for the content address and removes the in-memory object, but is not a
    secure-erasure guarantee. Parser identity is declared metadata only.
    """

    def __init__(
        self,
        *,
        supported_parsers: frozenset[ParserIdentity],
        max_payload_bytes: int = 8 * 1024 * 1024,
        max_total_bytes: int = 32 * 1024 * 1024,
        max_objects: int = 100_000,
        max_receipts: int = 100_000,
    ) -> None:
        if type(supported_parsers) is not frozenset or not supported_parsers:
            raise ValueError("supported_parsers must be a non-empty frozenset")
        if any(type(item) is not ParserIdentity for item in supported_parsers):
            raise ValueError("supported_parsers contains an invalid parser identity")
        if type(max_payload_bytes) is not int or max_payload_bytes <= 0:
            raise ValueError("max_payload_bytes must be a positive integer")
        if type(max_total_bytes) is not int or max_total_bytes <= 0:
            raise ValueError("max_total_bytes must be a positive integer")
        if type(max_objects) is not int or max_objects <= 0:
            raise ValueError("max_objects must be a positive integer")
        if type(max_receipts) is not int or max_receipts <= 0:
            raise ValueError("max_receipts must be a positive integer")
        self._supported_parser_keys = frozenset(self._parser_key(item) for item in supported_parsers)
        self._max_payload_bytes = max_payload_bytes
        self._max_total_bytes = max_total_bytes
        self._max_objects = max_objects
        self._max_receipts = max_receipts
        self._issuer_token = object()
        self._objects: dict[str, bytes] = {}
        # Retain tokens strongly and compare them by identity; never invoke
        # caller-controlled token __hash__ or __eq__ during receipt lookup.
        self._receipts: dict[int, tuple[object, tuple[str, int, tuple[str, str, str]]]] = {}
        # Reuse one receipt per content/parser pair. Without this index, callers
        # could issue unbounded zero-byte or duplicate puts and grow receipt
        # metadata indefinitely despite the payload byte caps.
        self._receipt_tokens_by_key: dict[tuple[str, tuple[str, str, str]], object] = {}
        self._total_bytes = 0
        self._lock = threading.RLock()

    @staticmethod
    def _parser_key(parser_identity: ParserIdentity) -> tuple[str, str, str]:
        # Read each field once, then validate an isolated value snapshot.
        # The caller may mutate the original frozen dataclass via object.__setattr__.
        if type(parser_identity) is not ParserIdentity:
            raise ValueError("parser_identity must use the exact ParserIdentity type")
        snapshot = (
            parser_identity.parser_name,
            parser_identity.schema_version,
            parser_identity.build_sha256,
        )
        ParserIdentity(*snapshot)
        return snapshot

    def put(self, raw_bytes: bytes, *, parser_identity: ParserIdentity) -> RawPayloadRef:
        """Store exact bytes, including empty bodies, and issue a receipt."""
        if type(raw_bytes) is not bytes:
            raise ValueError("raw_bytes must be bytes")
        if len(raw_bytes) > self._max_payload_bytes:
            raise ValueError("raw payload exceeds max_payload_bytes")
        parser_key = self._parser_key(parser_identity)
        if parser_key not in self._supported_parser_keys:
            raise ValueError("unsupported parser identity")
        # Return a detached value object; later mutation of the caller's
        # original instance cannot invalidate or rewrite the issued receipt.
        parser_snapshot = ParserIdentity(*parser_key)
        digest = hashlib.sha256(raw_bytes).hexdigest()
        with self._lock:
            existing = self._objects.get(digest)
            if existing is not None and existing != raw_bytes:
                raise ValueError("content-address collision; overwrite refused")
            if existing is None and self._total_bytes + len(raw_bytes) > self._max_total_bytes:
                raise ValueError("store capacity exceeded")
            receipt_key = (digest, parser_key)
            receipt_token = self._receipt_tokens_by_key.get(receipt_key)
            new_object = existing is None
            new_receipt = receipt_token is None
            # Preflight every cap before mutating any store state.
            if new_object and len(self._objects) >= self._max_objects:
                raise ValueError("store object count capacity exceeded")
            if new_receipt and len(self._receipts) >= self._max_receipts:
                raise ValueError("store receipt count capacity exceeded")
            if new_receipt:
                receipt_token = object()
                self._receipt_tokens_by_key[receipt_key] = receipt_token
                receipt_value = (digest, len(raw_bytes), parser_key)
                self._receipts[id(receipt_token)] = (receipt_token, receipt_value)
            if new_object:
                self._objects[digest] = raw_bytes
                self._total_bytes += len(raw_bytes)
            return RawPayloadRef(
                sha256=digest,
                byte_length=len(raw_bytes),
                parser_identity=parser_snapshot,
                _issuer_token=self._issuer_token,
                _receipt_token=receipt_token,
            )

    def read(self, ref: RawPayloadRef) -> bytes:
        """Read only a receipt issued by this store and re-check exact bytes."""
        with self._lock:
            digest, byte_length, parser_identity = self._validate_receipt(ref)
            raw_bytes = self._objects.get(digest)
            if raw_bytes is None:
                raise ValueError("raw payload reference is missing")
            actual_length = len(raw_bytes)
            actual_digest = hashlib.sha256(raw_bytes).hexdigest()
            if actual_length != byte_length:
                raise ValueError("raw payload byte length mismatch")
            if actual_digest != digest:
                raise ValueError("raw payload SHA-256 mismatch")
            return raw_bytes

    def verify(self, ref: RawPayloadRef) -> bool:
        """Return true only after a full integrity-checked read-back."""
        self.read(ref)
        return True

    def purge(self, ref: RawPayloadRef) -> bool:
        """Logically purge content and revoke every receipt for its digest.

        This is an in-memory lifecycle control, not secure memory erasure.
        Production secret handling requires a separately audited quarantine,
        retention, and purge mechanism.
        """
        with self._lock:
            digest, _byte_length, _parser_identity = self._validate_receipt(ref)
            raw_bytes = self._objects.pop(digest, None)
            if raw_bytes is not None:
                self._total_bytes -= len(raw_bytes)
            revoked = [
                token_id
                for token_id, (_token, item) in self._receipts.items()
                if item[0] == digest
            ]
            for token_id in revoked:
                del self._receipts[token_id]
            for receipt_key in [
                key for key in self._receipt_tokens_by_key if key[0] == digest
            ]:
                del self._receipt_tokens_by_key[receipt_key]
            return raw_bytes is not None

    def _validate_receipt(self, ref: RawPayloadRef) -> tuple[str, int, tuple[str, str, str]]:
        if type(ref) is not RawPayloadRef:
            raise ValueError("ref must use the exact RawPayloadRef type")

        # Revalidate every field at use time: frozen dataclasses can still be
        # mutated with object.__setattr__, and hostile subclasses can spoof
        # equality/hash behavior if they enter through a forged reference.
        digest = ref.sha256
        byte_length = ref.byte_length
        parser_identity = ref.parser_identity
        issuer_token = ref._issuer_token
        receipt_token = ref._receipt_token
        if type(digest) is not str or not _SHA256_RE.fullmatch(digest):
            raise ValueError("sha256 must be lowercase SHA-256 hex")
        if type(byte_length) is not int or byte_length < 0:
            raise ValueError("byte_length must be a non-negative integer")
        if type(parser_identity) is not ParserIdentity:
            raise ValueError("parser_identity must use the exact ParserIdentity type")
        if type(issuer_token) is not object or issuer_token is not self._issuer_token:
            raise ValueError("raw payload receipt was not issued by this store")
        if type(receipt_token) is not object:
            raise ValueError("raw payload receipt token must use the exact object type")

        parser_key = self._parser_key(parser_identity)
        entry = self._receipts.get(id(receipt_token))
        if entry is None or entry[0] is not receipt_token:
            raise ValueError("raw payload receipt is invalid or revoked")
        receipt = entry[1]
        expected = (digest, byte_length, parser_key)
        if receipt != expected:
            raise ValueError("raw payload receipt is invalid or revoked")
        self._require_supported_parser(parser_identity)
        return receipt

    def _require_supported_parser(self, parser_identity: ParserIdentity) -> None:
        if type(parser_identity) is not ParserIdentity:
            raise ValueError("parser_identity must use the exact ParserIdentity type")
        if self._parser_key(parser_identity) not in self._supported_parser_keys:
            raise ValueError("unsupported parser identity")
