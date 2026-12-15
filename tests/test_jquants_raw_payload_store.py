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


def store(
    *parsers,
    max_payload_bytes=8 * 1024 * 1024,
    max_total_bytes=32 * 1024 * 1024,
    max_objects=100_000,
    max_receipts=100_000,
):
    supported = frozenset(parsers or (PARSER,))
    return InMemoryRawPayloadStore(
        supported_parsers=supported,
        max_payload_bytes=max_payload_bytes,
        max_total_bytes=max_total_bytes,
        max_objects=max_objects,
        max_receipts=max_receipts,
    )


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


def test_repeated_empty_and_duplicate_puts_reuse_receipt_metadata():
    target = store()
    first = target.put(b"", parser_identity=PARSER)
    for _ in range(1000):
        repeated = target.put(b"", parser_identity=PARSER)
    assert repeated._receipt_token is first._receipt_token
    assert len(target._receipts) == 1
    assert len(target._receipt_tokens_by_key) == 1

    payload_first = target.put(b'{"data":[1]}', parser_identity=PARSER)
    for _ in range(100):
        payload_repeated = target.put(b'{"data":[1]}', parser_identity=PARSER)
    assert payload_repeated._receipt_token is payload_first._receipt_token
    assert len(target._receipts) == 2


def test_identical_put_is_idempotent_and_does_not_replace_object():
    raw = b'{"immutable":true}'
    target = store()
    first = target.put(raw, parser_identity=PARSER)
    second = target.put(raw, parser_identity=PARSER)
    assert first == second
    assert target.read(first) == raw
    assert target.read(second) == raw

def test_put_detaches_parser_identity_from_caller_object():
    identity = ParserIdentity(
        parser_name=PARSER.parser_name,
        schema_version=PARSER.schema_version,
        build_sha256=PARSER.build_sha256,
    )
    target = store(identity, OTHER_PARSER)
    raw = b'{"identity":"bound"}'
    ref = target.put(raw, parser_identity=identity)

    # The issued ref must hold its own validated value snapshot.
    assert ref.parser_identity is not identity
    object.__setattr__(identity, "schema_version", OTHER_PARSER.schema_version)
    object.__setattr__(identity, "build_sha256", OTHER_PARSER.build_sha256)

    assert target.read(ref) == raw
    assert target.verify(ref) is True


def test_put_rejects_invalid_mutated_identity_without_partial_storage():
    identity = ParserIdentity(
        parser_name=PARSER.parser_name,
        schema_version=PARSER.schema_version,
        build_sha256=PARSER.build_sha256,
    )
    object.__setattr__(identity, "schema_version", "invalid")
    target = store()

    with pytest.raises(ValueError, match="numeric dotted version"):
        target.put(b'{"identity":"invalid"}', parser_identity=identity)

    assert target._objects == {}
    assert target._receipts == {}
    assert target._receipt_tokens_by_key == {}
    assert target._total_bytes == 0


def test_read_rejects_mutated_parser_identity_with_string_subclass():
    class ForgedString(str):
        def __eq__(self, other):
            return True

        def __hash__(self):
            return hash(PARSER.parser_name)

    identity = ParserIdentity(
        parser_name=PARSER.parser_name,
        schema_version=PARSER.schema_version,
        build_sha256=PARSER.build_sha256,
    )
    target = store(identity)
    ref = target.put(b'{"identity":"strict"}', parser_identity=identity)
    # The caller's original identity is detached at put(); mutate the
    # identity value actually carried by the issued ref to test read-time
    # revalidation of forged field values.
    object.__setattr__(ref.parser_identity, "parser_name", ForgedString("forged"))

    with pytest.raises(ValueError, match="parser_name"):
        target.read(ref)


@pytest.mark.parametrize("raw", [bytearray(b"abc"), "text", None])
def test_put_rejects_non_bytes_payload(raw):
    with pytest.raises(ValueError, match="must be bytes"):
        store().put(raw, parser_identity=PARSER)


def test_put_rejects_unsupported_parser_identity():
    with pytest.raises(ValueError, match="unsupported parser identity"):
        store().put(b"{}", parser_identity=OTHER_PARSER)


def test_read_rejects_missing_content_reference():
    raw = b'{"data":[]}'
    ref = store().put(raw, parser_identity=PARSER)
    target = store()
    with pytest.raises(ValueError, match="not issued by this store"):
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
    target = store(PARSER, OTHER_PARSER)
    ref = target.put(b'{"data":[]}', parser_identity=PARSER)
    with pytest.raises(ValueError, match="receipt"):
        target.read(bad_ref(ref))


def test_read_rejects_hand_built_ref_even_when_parser_is_allowlisted():
    target = store(PARSER, OTHER_PARSER)
    ref = target.put(b'{"data":[]}', parser_identity=PARSER)
    forged = RawPayloadRef(
        sha256=ref.sha256,
        byte_length=ref.byte_length,
        parser_identity=OTHER_PARSER,
        _issuer_token=ref._issuer_token,
        _receipt_token=object(),
    )
    with pytest.raises(ValueError, match="receipt"):
        target.read(forged)


def test_read_rejects_cross_store_ref_when_both_stores_hold_same_bytes():
    raw = b'{"same":"bytes"}'
    first = store()
    second = store()
    first_ref = first.put(raw, parser_identity=PARSER)
    second.put(raw, parser_identity=PARSER)
    with pytest.raises(ValueError, match="not issued by this store"):
        second.read(first_ref)


def test_ref_rejects_invalid_digest_length_and_parser_identity():
    with pytest.raises(ValueError, match="SHA-256"):
        RawPayloadRef("abc", 1, PARSER, object(), object())
    with pytest.raises(ValueError, match="non-negative integer"):
        RawPayloadRef("a" * 64, -1, PARSER, object(), object())
    with pytest.raises(ValueError, match="ParserIdentity"):
        RawPayloadRef("a" * 64, 1, "v1", object(), object())


@pytest.mark.parametrize("version", ["1", "1.0", "1.2.3.4"])
def test_parser_identity_accepts_canonical_numeric_schema_versions(version):
    identity = ParserIdentity("parser", version, "a" * 64)
    assert identity.schema_version == version


@pytest.mark.parametrize(
    "version",
    [
        "",
        " 1",
        "1 ",
        "1\nFAKE_LOG secret=token",
        "1; DROP",
        "v1 token=secret",
        "１",
        "1\x00",
        "1.2.3.4.5",
    ],
)
def test_parser_identity_rejects_free_text_schema_versions(version):
    with pytest.raises(ValueError, match="numeric dotted version"):
        ParserIdentity("parser", version, "a" * 64)


def test_parser_identity_rejects_subclass_eq_hash_spoofing():
    class ForgedParserIdentity(ParserIdentity):
        def __eq__(self, other):
            return True

        def __hash__(self):
            return hash(PARSER)

    with pytest.raises(ValueError, match="exact ParserIdentity"):
        ForgedParserIdentity("evil-parser", "99", "f" * 64)


def test_parser_identity_rejects_string_subclasses_in_fields():
    class ForgedString(str):
        pass

    with pytest.raises(ValueError, match="parser_name"):
        ParserIdentity(ForgedString("jquants-daily-bars"), "1", "a" * 64)


def test_store_requires_nonempty_exact_frozenset_allowlist():
    with pytest.raises(ValueError, match="non-empty frozenset"):
        InMemoryRawPayloadStore(supported_parsers=frozenset())
    with pytest.raises(ValueError, match="non-empty frozenset"):
        InMemoryRawPayloadStore(supported_parsers={PARSER})


def test_empty_payload_is_custodied_and_read_back_exactly():
    target = store()
    ref = target.put(b"", parser_identity=PARSER)
    assert ref.byte_length == 0
    assert ref.sha256 == hashlib.sha256(b"").hexdigest()
    assert target.read(ref) == b""


def test_payload_and_total_store_capacity_are_enforced():
    target = store(max_payload_bytes=3, max_total_bytes=3)
    with pytest.raises(ValueError, match="max_payload_bytes"):
        target.put(b"1234", parser_identity=PARSER)
    target.put(b"12", parser_identity=PARSER)
    target.put(b"3", parser_identity=PARSER)
    with pytest.raises(ValueError, match="capacity exceeded"):
        target.put(b"4", parser_identity=PARSER)


def test_purge_revokes_all_receipts_and_frees_logical_capacity():
    target = store(max_payload_bytes=8, max_total_bytes=8)
    first = target.put(b"secret??", parser_identity=PARSER)
    second = target.put(b"secret??", parser_identity=PARSER)
    assert target.purge(first) is True
    with pytest.raises(ValueError, match="revoked"):
        target.read(first)
    with pytest.raises(ValueError, match="revoked"):
        target.read(second)
    replacement = target.put(b"newbytes", parser_identity=PARSER)
    assert target.read(replacement) == b"newbytes"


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



def test_purge_then_reput_same_content_issues_fresh_valid_receipt():
    raw = b'{"same":"payload"}'
    target = store(max_payload_bytes=len(raw), max_total_bytes=len(raw))
    original = target.put(raw, parser_identity=PARSER)
    original_token = original._receipt_token

    assert target.purge(original) is True
    with pytest.raises(ValueError, match="revoked"):
        target.read(original)

    replacement = target.put(raw, parser_identity=PARSER)
    assert replacement._receipt_token is not original_token
    assert len(target._receipts) == 1
    assert len(target._receipt_tokens_by_key) == 1
    assert target.read(replacement) == raw


def test_receipt_token_and_issuer_are_checked_by_exact_identity_without_hashing():
    class ForgedToken:
        def __hash__(self):
            raise TypeError("hostile hash must not be called")

        def __eq__(self, other):
            raise AssertionError("hostile equality must not be called")

    target = store()
    ref = target.put(b"token-bound", parser_identity=PARSER)
    object.__setattr__(ref, "_receipt_token", ForgedToken())
    with pytest.raises(ValueError, match="exact object type"):
        target.read(ref)


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("sha256", type("ForgedString", (str,), {"__eq__": lambda self, other: True})("0" * 64), "sha256"),
        ("byte_length", type("ForgedInt", (int,), {"__eq__": lambda self, other: True})(11), "byte_length"),
        ("_issuer_token", object(), "not issued"),
        ("_receipt_token", object(), "invalid or revoked"),
    ],
)
def test_read_revalidates_all_mutable_reference_fields(field, value, match):
    target = store()
    ref = target.put(b"field-check", parser_identity=PARSER)
    object.__setattr__(ref, field, value)
    with pytest.raises(ValueError, match=match):
        target.read(ref)


def test_raw_payload_ref_equality_includes_store_and_receipt_identity():
    raw = b"same-content"
    first_store = store()
    second_store = store()
    first = first_store.put(raw, parser_identity=PARSER)
    duplicate = first_store.put(raw, parser_identity=PARSER)
    cross_store = second_store.put(raw, parser_identity=PARSER)

    assert first == duplicate
    assert hash(first) == hash(duplicate)
    assert first != cross_store
    assert len({first, duplicate, cross_store}) == 2

    assert first_store.purge(first) is True
    replacement = first_store.put(raw, parser_identity=PARSER)
    assert first != replacement
    assert hash(first) != hash(replacement)
    assert len({first, replacement}) == 2


def test_object_count_cap_rejects_without_partial_storage():
    target = store(max_total_bytes=100, max_objects=2, max_receipts=10)
    target.put(b"a1", parser_identity=PARSER)
    target.put(b"b2", parser_identity=PARSER)
    before = (dict(target._objects), dict(target._receipts), dict(target._receipt_tokens_by_key), target._total_bytes)

    with pytest.raises(ValueError, match="object count capacity"):
        target.put(b"c3", parser_identity=PARSER)

    assert (target._objects, target._receipts, target._receipt_tokens_by_key, target._total_bytes) == before


def test_receipt_count_cap_rejects_new_parser_receipt_without_partial_storage():
    target = store(PARSER, OTHER_PARSER, max_total_bytes=100, max_objects=10, max_receipts=1)
    raw = b"shared-payload"
    target.put(raw, parser_identity=PARSER)
    before = (dict(target._objects), dict(target._receipts), dict(target._receipt_tokens_by_key), target._total_bytes)

    with pytest.raises(ValueError, match="receipt count capacity"):
        target.put(raw, parser_identity=OTHER_PARSER)

    assert (target._objects, target._receipts, target._receipt_tokens_by_key, target._total_bytes) == before


@pytest.mark.parametrize("name", ["max_objects", "max_receipts"])
@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_store_rejects_invalid_object_and_receipt_caps(name, bad):
    kwargs = {name: bad}
    with pytest.raises(ValueError, match="positive integer"):
        InMemoryRawPayloadStore(supported_parsers=frozenset({PARSER}), **kwargs)
