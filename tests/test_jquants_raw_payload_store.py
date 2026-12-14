import hashlib
from dataclasses import replace

import pytest

from jquants_lab.raw_payload_store import (
    InMemoryRawPayloadStore,
    ParserIdentity,
    RawPayloadRef,
)


PARSER = ParserIdentity(
    parser_name="jquants-daily-bars",
    schema_version="1",
    build_sha256="a" * 64,
)
OTHER_PARSER = ParserIdentity(
    parser_name="jquants-daily-bars",
    schema_version="2",
    build_sha256="b" * 64,
)


def store():
    return InMemoryRawPayloadStore(supported_parsers=frozenset({PARSER}))


def test_put_returns_content_address_and_exact_byte_metadata():
    raw = b'{"data":[{"AdjFactor":0.1234567890123456789}]}'
    ref = store().put(raw, parser_identity=PARSER)
    assert ref.sha256 == hashlib.sha256(raw).hexdigest()
    assert ref.byte_length == len(raw)
    assert ref.parser_identity == PARSER


def test_read_back_returns_exact_original_bytes_and_verifies_every_read():
    raw = b'{"data":[1,2,3]}'
    target = store()
    ref = target.put(raw, parser_identity=PARSER)
    assert target.read(ref) == raw
    assert target.verify(ref) is True
    assert target.read(ref) == raw


def test_identical_put_is_idempotent_and_does_not_replace_object():
    raw = b'{"immutable":true}'
    target = store()
    first = target.put(raw, parser_identity=PARSER)
    second = target.put(raw, parser_identity=PARSER)
    assert first == second
    assert target.read(first) == raw


@pytest.mark.parametrize("raw", [b"", bytearray(b"abc"), "text", None])
def test_put_rejects_empty_or_non_bytes_payload(raw):
    with pytest.raises(ValueError, match="non-empty bytes"):
        store().put(raw, parser_identity=PARSER)


def test_put_rejects_unsupported_parser_identity():
    with pytest.raises(ValueError, match="unsupported parser identity"):
        store().put(b"{}", parser_identity=OTHER_PARSER)


def test_read_rejects_missing_content_reference():
    raw = b'{"data":[]}'
    ref = store().put(raw, parser_identity=PARSER)
    target = store()
    with pytest.raises(ValueError, match="missing"):
        target.read(ref)


def test_read_rejects_changed_stored_bytes_by_hash():
    raw = b'{"data":[1]}'
    target = store()
    ref = target.put(raw, parser_identity=PARSER)
    target._objects[ref.sha256] = b'{"data":[2]}'
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        target.read(ref)


def test_read_rejects_length_mismatch_even_when_reference_hash_matches():
    raw = b'{"data":[1]}'
    target = store()
    ref = target.put(raw, parser_identity=PARSER)
    target._objects[ref.sha256] = raw + b" "
    with pytest.raises(ValueError, match="byte length mismatch"):
        target.read(ref)


@pytest.mark.parametrize(
    "bad_ref",
    [
        lambda ref: replace(ref, sha256="0" * 64),
        lambda ref: replace(ref, byte_length=ref.byte_length + 1),
        lambda ref: replace(ref, parser_identity=OTHER_PARSER),
    ],
)
def test_read_rejects_tampered_or_unsupported_reference_metadata(bad_ref):
    target = store()
    ref = target.put(b'{"data":[]}', parser_identity=PARSER)
    with pytest.raises(ValueError):
        target.read(bad_ref(ref))


def test_ref_rejects_invalid_digest_length_and_parser_identity():
    with pytest.raises(ValueError, match="SHA-256"):
        RawPayloadRef(sha256="abc", byte_length=1, parser_identity=PARSER)
    with pytest.raises(ValueError, match="positive integer"):
        RawPayloadRef(sha256="a" * 64, byte_length=0, parser_identity=PARSER)
    with pytest.raises(ValueError, match="ParserIdentity"):
        RawPayloadRef(sha256="a" * 64, byte_length=1, parser_identity="v1")


@pytest.mark.parametrize(
    "identity",
    [
        ParserIdentity("parser", "1", "a" * 64),
        ParserIdentity("parser", "1.0", "b" * 64),
    ],
)
def test_parser_identity_is_explicit_and_build_bound(identity):
    assert identity.parser_name == "parser"
    assert identity.schema_version in {"1", "1.0"}
    assert len(identity.build_sha256) == 64


def test_store_requires_nonempty_exact_frozenset_allowlist():
    with pytest.raises(ValueError, match="non-empty frozenset"):
        InMemoryRawPayloadStore(supported_parsers=frozenset())
    with pytest.raises(ValueError, match="non-empty frozenset"):
        InMemoryRawPayloadStore(supported_parsers={PARSER})


def test_content_address_collision_never_overwrites_existing_object(monkeypatch):
    import jquants_lab.raw_payload_store as module

    class ConstantDigest:
        def hexdigest(self):
            return "c" * 64

    monkeypatch.setattr(module.hashlib, "sha256", lambda _payload: ConstantDigest())
    target = store()
    first = target.put(b"first payload", parser_identity=PARSER)
    assert first.sha256 == "c" * 64
    with pytest.raises(ValueError, match="overwrite refused"):
        target.put(b"different payload", parser_identity=PARSER)
    assert target._objects[first.sha256] == b"first payload"
