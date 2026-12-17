"""Pure, synthetic-only PIT retrieval provenance schemas.

No network, credentials, filesystem, persistence, or production integration.
Provider availability timestamps and provider-level historical completeness
must be supplied as evidence; this module never infers them from retrieval time.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import html
import json
import math
import re
import unicodedata
from typing import Any, Mapping, Sequence
from urllib.parse import unquote
from .route_contract import _ENDPOINT_CONTRACTS, validate_endpoint_request, validate_security_code

_SECRET_KEYS = {
    "api_key", "apikey", "authorization", "auth", "token", "access_token",
    "refresh_token", "secret", "password", "credential", "bearer", "basic", "pwd",
}
_SECRET_KEY_PARTS = (
    "apikey", "authorization", "token", "password", "passwd", "credential",
    "cookie", "session", "privatekey", "accesskey", "authcode", "authkey",
    "passphrase", "passcode",
    "signature", "bearer", "basic", "pwd",
)
_SECRET_VALUE_PATTERNS = (
    re.compile(
        r"(?i)(?:api[_-]?key|apikey|authorization|"
        r"auth(?:[_-]?(?:code|key|orization))?|"
        r"access[_-]?(?:token|key)|refresh[_-]?token|token|password|passwd|"
        r"secret|credential(?:[_-]?[a-z0-9]+)?|private[_-]?key|"
        r"session[_-]?(?:id|key|token)|cookie|set-cookie|signature)"
        r"(?:[_-][a-z0-9]+)*\s*[:=]\s*\S+"
    ),
    re.compile(r"(?i)\b(?:bearer|basic)\s+\S+"),
)
_SECRET_VALUE_NORMALIZED_PATTERNS = (
    re.compile(
        r"(?:^|_)(?:api_key|apikey|authorization|access_token|refresh_token|"
        r"token|password|passwd|secret|credential|cookie|set_cookie|session|"
        r"private_key|access_key|signature|bearer|basic|pwd)(?:_[a-z0-9]+)*_"
    ),
    # Match auth as a token, or as a concatenated prefix/suffix (xauth), but
    # deliberately do not classify the ordinary word "author" as a secret.
    re.compile(r"(?:^|_)(?!author)[a-z0-9]*auth(?:_|$)"),
)


# Common ASCII leetspeak substitutions used in credential-like identifiers.
# Applied only to the classifier's normalized copy, never to source values.
# "1" is ambiguous (i/l), so classifiers also check the _LEET_FOLD_ONE_AS_L
# variant; e.g. pr1vate_key (1=i) and credentia1 (1=l) are both detected.
# Bare "pr1vate"/"private" alone is not a credential label by specification;
# it is detected only as part of compounds such as private_key/privatekey.
_LEET_FOLD = str.maketrans({
    "0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "6": "g",
    "7": "t", "8": "b", "9": "g", "@": "a", "$": "s", "!": "i",
})
_LEET_FOLD_ONE_AS_L = str.maketrans({
    "0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "6": "g",
    "7": "t", "8": "b", "9": "g", "@": "a", "$": "s", "!": "i",
})


# Cyrillic/Greek lookalikes that render like ASCII letters in marker names.
_CONFUSABLE_FOLD = str.maketrans({
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
    "\u0441": "c", "\u0445": "x", "\u0443": "y", "\u0455": "s",
    "\u0456": "i", "\u0458": "j", "\u04bb": "h", "\u043a": "k",
    "\u043c": "m", "\u043d": "h", "\u0442": "t", "\u0432": "b",
    "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K",
    "\u041c": "M", "\u041d": "H", "\u041e": "O", "\u0420": "P",
    "\u0421": "C", "\u0422": "T", "\u0425": "X", "\u0405": "S",
    "\u03b1": "a", "\u03bf": "o", "\u03c1": "p", "\u03c4": "t",
    "\u03bd": "v", "\u03ba": "k", "\u03b9": "i", "\u03c7": "x",
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0397": "H",
    "\u0399": "I", "\u039a": "K", "\u039c": "M", "\u039d": "N",
    "\u039f": "O", "\u03a1": "P", "\u03a4": "T", "\u03a7": "X",
    "\u0396": "Z",
    # Explicitly managed M-R1 confusables (no open-ended substitution):
    # epsilon/schwa/euro as e, sigma/small-capital-s/subscript-p as s.
    "\u03b5": "e", "\u03c3": "s", "\ua731": "s", "\u0259": "e",
    "\u209a": "s", "\u20ac": "e",
    # Explicitly managed M-R2a confusables (no open-ended substitution):
    # dagger/stroke-t as t, tone-two/section as s, cent as c, micro/mu as u,
    # Cyrillic pe/i by sound (the "pri" sequence is handled in _fold_unicode
    # because Cyrillic er is otherwise folded visually to p).
    "\u2020": "t", "\u0167": "t", "\u01a8": "s", "\u00a7": "s",
    "\u00a2": "c", "\u00b5": "u", "\u03bc": "u",
    "\u043f": "p", "\u0438": "i", "\u041f": "P", "\u0418": "I",
})


def _fold_unicode(value: str) -> str:
    """NFKC-fold fullwidth forms, map lookalikes, drop combining marks."""
    # Translate first: NFKC would fold e.g. subscript p to plain "p"
    # before its explicit confusable mapping to "s" could apply.
    # Cyrillic transliteration of the "pri" prefix (e.g. in a privatekey
    # lookalike): pe/er/i by sound, before the visual er->p fold applies.
    value = (
        value.replace("\u043f\u0440\u0438", "pri")
        .replace("\u041f\u0420\u0418", "PRI")
        .replace("\u041f\u0440\u0438", "Pri")
    )
    folded = unicodedata.normalize(
        "NFKC", value.translate(_CONFUSABLE_FOLD)
    ).translate(_CONFUSABLE_FOLD)
    decomposed = unicodedata.normalize("NFKD", folded)
    return "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )


# Python-style three-digit octal escapes span 000-777 (e.g. \\533 is
# U+015B, which folds to "s"); limiting them to 000-377 would leave
# \\533ecret undecoded and undetected.  Digit escapes that are not a
# valid three-digit octal form are malformed and fail closed below.
_ESCAPE_RE = re.compile(
    r"\\(?:U([0-9a-fA-F]{8})|u\{([0-9a-fA-F]{1,6})\}"
    r"|u([0-9a-fA-F]{4})|x([0-9a-fA-F]{2})|([0-7]{3}))"
)
# Escape-like sequences that cannot be interpreted unambiguously.  These
# fail closed (see _decode_one_layer) rather than passing a possible marker.
_MALFORMED_ESCAPE_RE = re.compile(
    r"\\(?:U(?![0-9a-fA-F]{8}(?![0-9a-fA-F]))"
    r"|u\{(?![0-9a-fA-F]{1,6}\})"
    r"|u(?![0-9a-fA-F]{4}|\{)"
    r"|x(?![0-9a-fA-F]{2})"
    # A backslash-digit sequence that is not a three-digit octal escape
    # (e.g. \\53, \\8, \\588) cannot be interpreted unambiguously.
    r"|[0-9](?![0-7]{2}))"
)


def _escape_char(match: re.Match[str]) -> str:
    if match.group(5) is not None:  # three-digit octal, e.g. \\163 == "s"
        return chr(int(match.group(5), 8))
    codepoint = int(next(g for g in match.groups()[:4] if g is not None), 16)
    if codepoint > 0x10FFFF or 0xD800 <= codepoint <= 0xDFFF:
        return "_credential_"  # out-of-range/surrogate escape: fail closed
    return chr(codepoint)


def _decode_one_layer(value: str) -> str:
    """Decode one bounded encoding layer, then fold Unicode.

    Handles percent-encoding, HTML entities, and literal escapes
    (\\uXXXX, \\UXXXXXXXX, \\u{...}, \\xXX, \\NNN octal).
    Malformed escape-like sequences fail closed by appending a marker
    sentinel to the classifier copy; source values are never rewritten.
    """
    if _MALFORMED_ESCAPE_RE.search(value):
        value = f"{value}_credential"
    unescaped = _ESCAPE_RE.sub(_escape_char, value)
    return _fold_unicode(unquote(html.unescape(unescaped)))


def _decode_credential_layers(value: str) -> str:
    """Decode at most five encoding layers; beyond that, fail closed."""
    decoded = _fold_unicode(value)
    for _ in range(5):
        next_value = _decode_one_layer(decoded)
        if next_value == decoded:
            break
        decoded = next_value
    else:
        if _decode_one_layer(decoded) != decoded:
            decoded = f"{decoded}_credential"
    return decoded


def _decode_credential_layers_preserving_unicode(value: str) -> str:
    """Decode bounded transport escapes without folding Unicode lookalikes."""
    decoded = value
    for _ in range(5):
        if _MALFORMED_ESCAPE_RE.search(decoded):
            decoded = f"{decoded}_credential"
        unescaped = _ESCAPE_RE.sub(_escape_char, decoded)
        next_value = unquote(html.unescape(unescaped))
        if next_value == decoded:
            break
        decoded = next_value
    else:
        if _ESCAPE_RE.search(decoded) or "%" in decoded or "&" in decoded:
            decoded = f"{decoded}_credential"
    return decoded


def _is_allowed_mixed_unicode(char: str) -> bool:
    """Allow Japanese/CJK, combining marks, and canonically decomposable Latin."""
    codepoint = ord(char)
    if (
        0x3000 <= codepoint <= 0x30FF
        or 0x3400 <= codepoint <= 0x4DBF
        or 0x4E00 <= codepoint <= 0x9FFF
        or 0xFF61 <= codepoint <= 0xFF9F
    ):
        return True
    if unicodedata.category(char) in {"Mn", "Me"}:
        return True
    decomposed = unicodedata.normalize("NFD", char)
    return (
        decomposed != char
        and all(
            (part.isascii() and part.isalpha())
            or unicodedata.category(part) in {"Mn", "Me"}
            for part in decomposed
        )
    )


def _has_mixed_credential_script(value: str) -> bool:
    """Reject unapproved mixed-script material across the complete field.

    ASCII punctuation is not a trust boundary: a confusable may be isolated
    between separators (for example, "‡-oken" or "©-redential").  Evaluate
    the whole decoded field so splitting an identifier cannot hide it.
    Approved Japanese/CJK, combining marks, and decomposable Latin remain
    permitted alongside ASCII text.
    """
    decoded = _decode_credential_layers_preserving_unicode(value)
    has_ascii_alpha = any(char.isascii() and char.isalpha() for char in decoded)
    if not has_ascii_alpha:
        return False
    return any(
        not char.isascii() and not _is_allowed_mixed_unicode(char)
        for char in decoded
    )


def _has_mixed_credential_run(value: str) -> bool:
    """Reject mixed scripts inside a contiguous alphanumeric run.

    Cursor and evidence references may legitimately contain punctuation and
    URL separators. Keep the narrower run-level compatibility check there;
    separator-crossing credential markers are handled by the skeleton check.
    """
    decoded = _decode_credential_layers_preserving_unicode(value)
    run = ""
    runs = []
    for char in decoded:
        if char.isalnum():
            run += char
        elif run:
            runs.append(run)
            run = ""
    if run:
        runs.append(run)
    for item in runs:
        if not any(char.isascii() and char.isalpha() for char in item):
            continue
        if any(
            not char.isascii() and not _is_allowed_mixed_unicode(char)
            for char in item
        ):
            return True
    return False


def _normalize_credential_text(value: str, *, one_as_l: bool = False) -> str:
    """Decode bounded encoding layers, split identifier boundaries, and normalize.

    Percent-encoding, HTML entities (&#115; / &#x73;) and literal
    \\uXXXX / \\xXX escapes are decoded in the same bounded loop, so a
    marker hidden behind any of those layers is judged in decoded form.
    """
    decoded = _decode_credential_layers(value)
    # Classify a separate normalized copy with a bounded set of common
    # leetspeak substitutions. Retained source keys/values are never rewritten.
    decoded = decoded.translate(_LEET_FOLD_ONE_AS_L if one_as_l else _LEET_FOLD)
    # Preserve word boundaries before casefold erases the uppercase signal.
    decoded = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", decoded)
    decoded = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", decoded)
    decoded = re.sub(r"(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])", "_", decoded)
    return re.sub(r"[^a-z0-9]+", "_", decoded.casefold()).strip("_")


def _normalized_credential_variants(value: str) -> tuple[str, ...]:
    """Primary normalized form plus the 1-as-l variant when it differs."""
    primary = _normalize_credential_text(value)
    alternate = _normalize_credential_text(value, one_as_l=True)
    if alternate == primary:
        return (primary,)
    return (primary, alternate)


def _has_auth_marker(compact: str) -> bool:
    """Detect auth even when concatenated (xauthValue), sparing benign words.

    Ordinary names containing "auth" only as part of author/authority/
    authentic stay valid, while authentication/authenticator remain blocked.
    """
    # Credential words that contain a benign substring must be judged before
    # benign stripping: removing "author" would break "authorization" into
    # "ization" and let concatenated forms (authorizationvalue) through.
    if any(word in compact for word in (
        "authorization", "authorisation", "authorize", "authorise",
        "authentication", "authenticator",
    )):
        return True
    stripped = compact
    for benign in ("authority", "authentic", "author"):
        stripped = stripped.replace(benign, "")
    return "auth" in stripped


def _has_compact_credential_marker(compact: str) -> bool:
    """Same concatenated-marker rule for parameter names and values.

    Benign words that merely contain a marker substring (secretary,
    author/authority/authentic) are stripped first, so secretaryName and
    authorName stay valid while secretarysecret / xauthvalue do not.
    """
    stripped = compact
    for benign in (
        "secretary", "authority", "authentic", "author",
        # Ordinary metadata compounds that merely contain a marker word.
        "basicinfo", "sessioncount", "cookiecount", "signaturecount",
        "tokenized",
    ):
        stripped = stripped.replace(benign, "")
    if any(part in stripped for part in _SECRET_KEY_PARTS):
        return True
    if "secret" in stripped:
        return True
    return _has_auth_marker(compact)


# Ambiguous leetspeak characters can stand for more than one letter
# (2 -> s/e/o, + -> t/a, | -> l/t/i, 1 -> i/l).  Instead of enumerating
# substitution variants (which grows exponentially and mishandles mixed
# use in one string), markers are matched with explicit per-letter
# character classes on a compact classifier copy.  The classes are a
# bounded, reviewed set; no open-ended substitution is performed.
_AMBIGUOUS_LETTER_CLASSES = {
    "a": "[a4@+]", "b": "[b8]", "c": "[c(]", "d": "d",
    "e": "[e32]", "g": "[g69]", "h": "h", "i": "[i1!|]",
    "k": "k", "l": "[l1|]", "n": "n", "o": "[o02]",
    "p": "p", "r": "r", "s": "[s5$2]", "t": "[t7+|]",
    "u": "u", "v": "v", "w": "w", "y": "y", "z": "[z2]",
    "f": "f", "j": "j", "m": "m", "q": "q", "x": "x",
}
_AMBIGUOUS_MARKERS = (
    "apikey", "authorization", "authorisation", "authentication",
    "authenticator", "authorize", "authorise", "accesstoken",
    "refreshtoken", "accesskey", "privatekey", "authcode", "authkey",
    "passphrase", "passcode", "password", "passwd", "credential",
    "signature", "session", "cookie", "bearer", "secret", "token",
    "basic", "pwd", "auth",
)
_AMBIGUOUS_MARKER_RE = re.compile("|".join(
    "".join(_AMBIGUOUS_LETTER_CLASSES[char] for char in marker)
    for marker in _AMBIGUOUS_MARKERS
))
_AMBIGUOUS_AUTH_FAMILY_RE = re.compile("|".join(
    "".join(_AMBIGUOUS_LETTER_CLASSES[char] for char in marker)
    for marker in (
        "authorization", "authorisation", "authentication",
        "authenticator", "authorize", "authorise",
    )
))
_BENIGN_COMPACT_WORDS = (
    "secretary", "authority", "authentic", "author",
    "basicinfo", "sessioncount", "cookiecount", "signaturecount",
    "tokenized",
)


def _has_ambiguous_compact_marker(value: str) -> bool:
    """Detect markers hidden by ambiguous leetspeak, key and value alike.

    The same classifier copy is used for parameter names and values, so
    the two paths cannot disagree.  Only the copy is normalized; stored
    values, fingerprints, and provenance evidence keep their exact text.
    """
    decoded = _decode_credential_layers(value).casefold()
    compact = re.sub(r"[^a-z0-9+|()@$!]", "", decoded)
    # Credential words containing a benign substring are judged before
    # benign stripping (authorization must not become "ization").
    if _AMBIGUOUS_AUTH_FAMILY_RE.search(compact):
        return True
    stripped = compact
    for benign in _BENIGN_COMPACT_WORDS:
        stripped = stripped.replace(benign, "")
    return _AMBIGUOUS_MARKER_RE.search(stripped) is not None


def _has_marker_skeleton_confusable(value: str) -> bool:
    """Detect credential roots when an unapproved Unicode char replaces a letter.

    Punctuation is ignored for this check, while each unapproved non-ASCII
    character becomes one wildcard. This catches separator-crossing forms
    such as "‡-oken" and "©-redential" without rejecting unrelated URL text
    such as "example.com/©2024".
    """
    decoded = _decode_credential_layers_preserving_unicode(value)
    skeleton = []
    for char in decoded:
        if char.isascii() and (char.isalnum() or char in "+|()@$!"):
            skeleton.append(char.casefold())
        elif not char.isascii() and not _is_allowed_mixed_unicode(char):
            skeleton.append("?")
    compact = "".join(skeleton)
    if "?" not in compact:
        return False

    def letter_class(letter: str) -> str:
        chars = _AMBIGUOUS_LETTER_CLASSES[letter]
        if chars.startswith("["):
            return chars[:-1] + "?]"
        return f"[{chars}?]"

    def matches(marker: str, text: str) -> bool:
        pattern = "".join(letter_class(char) for char in marker)
        return re.search(pattern, text) is not None

    auth_family = (
        "authorization", "authorisation", "authentication",
        "authenticator", "authorize", "authorise",
    )
    # Judge credential forms that contain benign substrings before stripping
    # ordinary words such as "author" or "authority".
    if any(matches(marker, compact) for marker in auth_family):
        return True
    stripped = compact
    for benign in _BENIGN_COMPACT_WORDS:
        stripped = stripped.replace(benign, "")
    return any(matches(marker, stripped) for marker in _AMBIGUOUS_MARKERS)


def _contains_credential_marker(value: str, *, field: str | None = None) -> bool:
    if field in {"cursor_in", "cursor_out", "availability_evidence_ref"}:
        if _has_mixed_credential_run(value) or _has_marker_skeleton_confusable(value):
            return True
    elif _has_mixed_credential_script(value):
        return True
    # token_count is a benign numeric filter only; credential-like values remain blocked.
    if re.fullmatch(r"(?i)token[_-]?count[:=][0-9]+(?:\.[0-9]+)?", value):
        return False
    if any(pattern.search(value) for pattern in _SECRET_VALUE_PATTERNS):
        return True
    if _has_ambiguous_compact_marker(value):
        return True
    for normalized_text in _normalized_credential_variants(value):
        # Ordinary metadata compounds are not credential labels; strip
        # them before pattern checks so e.g. sessionCount=42 stays valid
        # while sessionCountToken=... still exposes the token marker.
        for benign in (
            "basic_info", "session_count", "cookie_count",
            "signature_count", "tokenized",
        ):
            normalized_text = normalized_text.replace(benign, "benign")
        normalized = f"_{normalized_text}_"
        if any(pattern.search(normalized) for pattern in _SECRET_VALUE_NORMALIZED_PATTERNS):
            return True
        # Keep value-side detection consistent with parameter names for
        # concatenated forms such as "xauthvalue=..." / "tokenvalue=..." that
        # have no separator or camel-case boundary to anchor on.
        if _has_compact_credential_marker(normalized_text.replace("_", "")):
            return True
    return False


def _is_secret_parameter_name(name: str) -> bool:
    if _has_mixed_credential_script(name):
        return True
    if _normalize_credential_text(name) in {
        "secretary", "token_count", "authentic_value",
    }:
        return False
    if _has_ambiguous_compact_marker(name):
        return True
    for normalized in _normalized_credential_variants(name):
        # These are ordinary metadata names, not credential labels.
        if normalized in {"secretary", "token_count", "authentic_value"}:
            continue
        if normalized in _SECRET_KEYS:
            return True
        tokens = normalized.split("_")
        if any(token in {"auth", "secret"} for token in tokens):
            return True
        compact = normalized.replace("_", "")
        if _has_compact_credential_marker(compact):
            return True
    return False


def _text(value: Any, field: str) -> str:
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(f"{field} must be a non-empty trimmed string")
    if any(ord(char) < 32 or ord(char) == 127 or ord(char) in (0x2028, 0x2029) for char in value):
        raise ValueError(f"{field} must not contain control or line-separator characters")
    if any(char.isspace() for char in value):
        raise ValueError(f"{field} must not contain whitespace")
    if len(value) > 512:
        raise ValueError(f"{field} exceeds the 512-character safety limit")
    # Parameter names have a separate token-aware classifier below so benign
    # labels such as "author_name", "secretary", and "token_count" stay valid.
    has_marker = (
        any(pattern.search(value) for pattern in _SECRET_VALUE_PATTERNS)
        if field == "request_params key"
        else _contains_credential_marker(value, field=field)
    )
    if has_marker:
        raise ValueError(f"{field} must not contain credential-like material")
    return value


def _utc(value: Any, field: str) -> str:
    if type(value) is not str or not value:
        raise ValueError(f"{field} must be an ISO-8601 UTC timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO-8601 UTC timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError(f"{field} must be timezone-aware UTC")
    return parsed.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _params_json(params: Mapping[str, Any]) -> str:
    if not isinstance(params, Mapping):
        raise ValueError("request_params must be a mapping")
    clean: dict[str, Any] = {}
    for key, value in params.items():
        name = _text(key, "request_params key")
        if _is_secret_parameter_name(name):
            raise ValueError("request_params must not contain credentials or secrets")
        if type(value) is str and _contains_credential_marker(value):
            raise ValueError(f"request_params[{name!r}] must not contain credential-like material")
        if value is None or type(value) in (str, int, bool):
            clean[name] = value
        elif type(value) is float and math.isfinite(value):
            clean[name] = value
        else:
            raise ValueError(f"request_params[{name!r}] must be a JSON scalar")
    return json.dumps(clean, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)



def _validate_api_date(value: Any, field: str) -> None:
    if type(value) is not str or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value) is None:
        raise ValueError(f"{field} must be a canonical YYYY-MM-DD string")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be a valid YYYY-MM-DD date") from exc
    if parsed.isoformat() != value:
        raise ValueError(f"{field} must be a canonical YYYY-MM-DD string")


def _validate_security_code(value: Any, field: str = "code") -> None:
    try:
        validate_security_code(value)
    except ValueError as exc:
        raise ValueError(f"{field} must match the canonical JPX 4-character code with optional numeric reserve digit") from exc


def _validate_page_cursor(value: Any, field: str) -> None:
    # Provider documents an opaque string, not a character alphabet.
    # Keep it separate from request_params/fingerprint; Premium 'cursor' is distinct.
    if type(value) is not str or not value or len(value) > 2048:
        raise ValueError(f"{field} must be a non-empty pagination string of at most 2048 characters")


def _validate_snapshot_request(
    source: Any, api_version: Any, endpoint: Any, params: Any
) -> None:
    """Use the shared transport/PIT endpoint and query contract."""
    validate_endpoint_request(source, api_version, endpoint, params)


@dataclass(frozen=True)
class RetrievalSnapshot:
    snapshot_id: str
    request_id: str
    source: str
    api_version: str
    endpoint: str
    request_params_json: str
    request_fingerprint: str
    page_index: int
    cursor_in: str | None
    cursor_out: str | None
    retrieved_at_utc: str
    http_status: int
    raw_payload_bytes: int
    raw_payload_sha256: str
    parser_version: str

    def __post_init__(self) -> None:
        if type(self) is not RetrievalSnapshot:
            raise ValueError("snapshot must use the exact RetrievalSnapshot type")
        if type(self.request_params_json) is not str:
            raise ValueError("request_params_json must be an exact string")
        if (type(self.endpoint) is not str or not self.endpoint.startswith("/")
                or "?" in self.endpoint or "#" in self.endpoint or "%" in self.endpoint):
            raise ValueError("endpoint must be a path without query strings, fragments, or percent-encoding")
        for key in ("snapshot_id", "request_id", "source", "api_version",
                    "endpoint", "request_fingerprint", "parser_version"):
            _text(getattr(self, key), key)
        if type(self.page_index) is not int or self.page_index < 0:
            raise ValueError("page_index must be a non-negative integer")
        if self.cursor_in is not None:
            _validate_page_cursor(self.cursor_in, "cursor_in")
            _text(self.cursor_in, "cursor_in")
        if self.cursor_out is not None:
            _validate_page_cursor(self.cursor_out, "cursor_out")
            _text(self.cursor_out, "cursor_out")
        if (not self.endpoint.startswith("/") or "?" in self.endpoint
                or "#" in self.endpoint or "%" in self.endpoint):
            raise ValueError("endpoint must be a path without query strings, fragments, or percent-encoding")
        _utc(self.retrieved_at_utc, "retrieved_at_utc")
        if type(self.http_status) is not int or not 200 <= self.http_status <= 299:
            raise ValueError("http_status must be a successful 2xx response")
        if type(self.raw_payload_bytes) is not int or self.raw_payload_bytes < 0:
            raise ValueError("raw_payload_bytes must be a non-negative integer")
        if (type(self.raw_payload_sha256) is not str
                or len(self.raw_payload_sha256) != 64
                or any(ch not in "0123456789abcdef" for ch in self.raw_payload_sha256)):
            raise ValueError("raw_payload_sha256 must be lowercase SHA-256 hex")
        try:
            parsed_params = json.loads(self.request_params_json)
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("request_params_json must be canonical JSON") from exc
        if _params_json(parsed_params) != self.request_params_json:
            raise ValueError("request_params_json must be canonical JSON")
        _validate_snapshot_request(self.source, self.api_version, self.endpoint, parsed_params)
        expected = hashlib.sha256(json.dumps(
            [self.source, self.api_version, self.endpoint, self.request_params_json],
            ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        if self.request_fingerprint != expected:
            raise ValueError("request_fingerprint does not match request identity")


def create_retrieval_snapshot(
    *, snapshot_id: str, request_id: str, source: str, api_version: str,
    endpoint: str, request_params: Mapping[str, Any], page_index: int,
    cursor_in: str | None, cursor_out: str | None, retrieved_at_utc: str,
    http_status: int, raw_payload: bytes, parser_version: str,
) -> RetrievalSnapshot:
    """Create metadata for one immutable response page; raw bytes remain caller-owned."""
    if (type(endpoint) is not str or not endpoint.startswith("/")
            or "?" in endpoint or "#" in endpoint or "%" in endpoint):
        raise ValueError("endpoint must be a path without query strings, fragments, or percent-encoding")
    for name, value in (("snapshot_id", snapshot_id), ("request_id", request_id),
                        ("source", source), ("api_version", api_version),
                        ("endpoint", endpoint), ("parser_version", parser_version)):
        _text(value, name)
    params = _params_json(request_params)
    _validate_snapshot_request(source, api_version, endpoint, json.loads(params))
    if cursor_in is not None:
        _validate_page_cursor(cursor_in, "cursor_in")
    if cursor_out is not None:
        _validate_page_cursor(cursor_out, "cursor_out")
    fingerprint = hashlib.sha256(json.dumps(
        [source, api_version, endpoint, params], ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    if type(raw_payload) is not bytes:
        raise ValueError("raw_payload must be bytes")
    return RetrievalSnapshot(
        snapshot_id=snapshot_id, request_id=request_id, source=source,
        api_version=api_version, endpoint=endpoint, request_params_json=params,
        request_fingerprint=fingerprint, page_index=page_index,
        cursor_in=cursor_in, cursor_out=cursor_out,
        retrieved_at_utc=_utc(retrieved_at_utc, "retrieved_at_utc"),
        http_status=http_status, raw_payload_bytes=len(raw_payload),
        raw_payload_sha256=hashlib.sha256(raw_payload).hexdigest(),
        parser_version=parser_version,
    )


@dataclass(frozen=True)
class EventObservation:
    snapshot_id: str
    record_ordinal: int
    code: str
    effective_date: str
    ex_rights_type: str
    adjustment_factor_token: str
    availability_state: str
    source_available_at_utc: str | None
    availability_evidence_ref: str | None
    parser_version: str
    payload_sha256: str

    def __post_init__(self) -> None:
        if type(self) is not EventObservation:
            raise ValueError("observation must use the exact EventObservation type")
        _text(self.snapshot_id, "snapshot_id")
        _text(self.code, "code")
        _validate_security_code(self.code, "code")
        factor_token = _text(self.adjustment_factor_token, "adjustment_factor_token")
        if len(factor_token) > 64:
            raise ValueError("adjustment_factor_token exceeds the 64-character safety limit")
        try:
            factor = Decimal(factor_token)
        except (InvalidOperation, ValueError) as exc:
            raise ValueError("adjustment_factor_token must be a positive finite decimal token") from exc
        if not factor.is_finite() or factor <= 0:
            raise ValueError("adjustment_factor_token must be a positive finite decimal token")
        factor_tuple = factor.as_tuple()
        if len(factor_tuple.digits) > 32 or not -32 <= factor_tuple.exponent <= 32:
            raise ValueError("adjustment_factor_token exceeds bounded precision or exponent limits")
        if not -32 <= factor.adjusted() <= 32:
            raise ValueError("adjustment_factor_token magnitude exceeds the supported numeric range")
        _text(self.parser_version, "parser_version")
        if type(self.record_ordinal) is not int or self.record_ordinal < 0:
            raise ValueError("record_ordinal must be a non-negative integer")
        try:
            day = date.fromisoformat(_text(self.effective_date, "effective_date"))
        except ValueError as exc:
            raise ValueError("effective_date must be YYYY-MM-DD") from exc
        if day.isoformat() != self.effective_date:
            raise ValueError("effective_date must be YYYY-MM-DD")
        if type(self.ex_rights_type) is not str or self.ex_rights_type not in {"1", "2", "3"}:
            raise ValueError("ex_rights_type must be a canonical string: 1, 2, or 3")
        if type(self.availability_state) is not str:
            raise ValueError("availability_state must be a string")
        if self.availability_state == "known":
            if self.source_available_at_utc is None:
                raise ValueError("known availability requires source_available_at_utc")
            _utc(self.source_available_at_utc, "source_available_at_utc")
            _text(self.availability_evidence_ref, "availability_evidence_ref")
        elif self.availability_state == "unknown":
            if self.source_available_at_utc is not None or self.availability_evidence_ref is not None:
                raise ValueError("unknown availability must not claim a source timestamp or evidence")
        else:
            raise ValueError("availability_state must be known or unknown")
        if (type(self.payload_sha256) is not str or len(self.payload_sha256) != 64
                or any(ch not in "0123456789abcdef" for ch in self.payload_sha256)):
            raise ValueError("payload_sha256 must be lowercase SHA-256 hex")


def create_event_observation(
    *, snapshot: RetrievalSnapshot, record_ordinal: int, code: str,
    effective_date: str, ex_rights_type: str, adjustment_factor_token: str,
    availability_state: str = "unknown",
    source_available_at_utc: str | None = None,
    availability_evidence_ref: str | None = None,
) -> EventObservation:
    if type(snapshot) is not RetrievalSnapshot:
        raise ValueError("snapshot must use the exact RetrievalSnapshot type")
    if availability_state == "known":
        available = datetime.fromisoformat(
            _utc(source_available_at_utc, "source_available_at_utc").replace("Z", "+00:00")
        )
        retrieved = datetime.fromisoformat(snapshot.retrieved_at_utc.replace("Z", "+00:00"))
        if available > retrieved:
            raise ValueError("source availability cannot be later than retrieval")
    return EventObservation(
        snapshot_id=snapshot.snapshot_id, record_ordinal=record_ordinal,
        code=code, effective_date=effective_date, ex_rights_type=ex_rights_type,
        adjustment_factor_token=adjustment_factor_token,
        availability_state=availability_state,
        source_available_at_utc=source_available_at_utc,
        availability_evidence_ref=availability_evidence_ref,
        parser_version=snapshot.parser_version,
        payload_sha256=snapshot.raw_payload_sha256,
    )


def validate_snapshot_chain(snapshots: Sequence[RetrievalSnapshot]) -> bool:
    """Validate one complete, contiguous pagination chain for one request."""
    if isinstance(snapshots, (str, bytes)) or not isinstance(snapshots, Sequence) or not snapshots:
        raise ValueError("snapshots must be a non-empty sequence")
    pages = list(snapshots)
    if any(type(item) is not RetrievalSnapshot for item in pages):
        raise ValueError("every snapshot must be a RetrievalSnapshot")
    pages.sort(key=lambda item: item.page_index)
    first = pages[0]
    if first.page_index != 0 or first.cursor_in is not None:
        raise ValueError("snapshot chain must begin at page 0 without an input cursor")
    seen: set[str] = set()
    seen_cursors: set[str] = set()
    seen_payloads: set[str] = set()
    previous_retrieved_at: datetime | None = None
    for index, item in enumerate(pages):
        if item.snapshot_id in seen:
            raise ValueError("duplicate snapshot_id")
        seen.add(item.snapshot_id)
        if any(getattr(item, key) != getattr(first, key) for key in
               ("request_id", "request_fingerprint", "source", "api_version", "endpoint", "parser_version")):
            raise ValueError("snapshot chain mixes distinct retrieval requests or parsers")
        if item.page_index != index:
            raise ValueError("snapshot chain has a missing or duplicate page index")
        retrieved_at = datetime.fromisoformat(item.retrieved_at_utc.replace("Z", "+00:00"))
        if previous_retrieved_at is not None and retrieved_at < previous_retrieved_at:
            raise ValueError("snapshot retrieval times move backwards")
        previous_retrieved_at = retrieved_at
        if item.cursor_out is not None:
            if item.cursor_out in seen_cursors:
                raise ValueError("snapshot chain reuses a pagination cursor")
            seen_cursors.add(item.cursor_out)
        if index < len(pages) - 1:
            if item.cursor_out is None or pages[index + 1].cursor_in != item.cursor_out:
                raise ValueError("snapshot pagination cursor lineage is broken")
        elif item.cursor_out is not None:
            raise ValueError("snapshot chain is incomplete: final page has a next cursor")
        if item.raw_payload_sha256 in seen_payloads:
            raise ValueError("snapshot chain contains duplicate payloads")
        seen_payloads.add(item.raw_payload_sha256)
    return True


def strict_as_of_observations(
    observations: Sequence[EventObservation], snapshots: Sequence[RetrievalSnapshot],
    *, as_of_utc: str, as_of_date: str,
) -> dict[str, Any]:
    """Exclude observations not proven retrievable and source-available by cutoff."""
    cutoff = datetime.fromisoformat(_utc(as_of_utc, "as_of_utc").replace("Z", "+00:00"))
    try:
        cutoff_day = date.fromisoformat(_text(as_of_date, "as_of_date"))
    except ValueError as exc:
        raise ValueError("as_of_date must be YYYY-MM-DD") from exc
    if cutoff_day.isoformat() != as_of_date:
        raise ValueError("as_of_date must be YYYY-MM-DD")
    if cutoff.date() != cutoff_day:
        raise ValueError("as_of_date must match the UTC date of as_of_utc")
    by_id: dict[str, RetrievalSnapshot] = {}
    for snapshot in snapshots:
        if type(snapshot) is not RetrievalSnapshot or snapshot.snapshot_id in by_id:
            raise ValueError("snapshots must have unique valid snapshot ids")
        by_id[snapshot.snapshot_id] = snapshot
    selected: list[EventObservation] = []
    excluded: list[dict[str, Any]] = []
    try:
        pagination_complete = validate_snapshot_chain(snapshots) and all(
            datetime.fromisoformat(item.retrieved_at_utc.replace("Z", "+00:00")) <= cutoff
            for item in snapshots
        )
    except ValueError:
        pagination_complete = False
    for index, item in enumerate(observations):
        if type(item) is not EventObservation:
            raise ValueError(f"observation[{index}] must be an EventObservation")
        snapshot = by_id.get(item.snapshot_id)
        if snapshot is None:
            raise ValueError(f"observation[{index}] references an unknown snapshot")
        if item.payload_sha256 != snapshot.raw_payload_sha256 or item.parser_version != snapshot.parser_version:
            raise ValueError(f"observation[{index}] provenance does not match its snapshot")
        retrieved_at = datetime.fromisoformat(snapshot.retrieved_at_utc.replace("Z", "+00:00"))
        available_at = (
            datetime.fromisoformat(item.source_available_at_utc.replace("Z", "+00:00"))
            if item.source_available_at_utc is not None else None
        )
        if retrieved_at > cutoff:
            reason = "retrieved_after_cutoff"
        elif not pagination_complete:
            reason = "pagination_incomplete"
        elif item.availability_state == "known" and available_at > retrieved_at:
            raise ValueError(f"observation[{index}] source availability is later than retrieval")
        elif item.effective_date > as_of_date:
            reason = "effective_after_cutoff"
        elif item.availability_state != "known":
            reason = "source_availability_unknown"
        elif datetime.fromisoformat(item.source_available_at_utc.replace("Z", "+00:00")) > cutoff:
            reason = "source_available_after_cutoff"
        else:
            selected.append(item)
            continue
        excluded.append({"record_ordinal": item.record_ordinal, "reason": reason})
    return {
        "observations": [asdict(item) for item in selected],
        "excluded": excluded,
        "pagination_complete": pagination_complete,
        "provider_coverage": "unknown",
        "coverage_note": (
            "pagination chain is contiguous; provider-level historical completeness and revision availability remain unproven"
            if pagination_complete else
            "pagination chain is incomplete or includes pages retrieved after cutoff"
        ),
    }


def serialize_snapshot(snapshot: RetrievalSnapshot) -> str:
    if type(snapshot) is not RetrievalSnapshot:
        raise ValueError("snapshot must use the exact RetrievalSnapshot type")
    return json.dumps(asdict(snapshot), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def serialize_observation(observation: EventObservation) -> str:
    if type(observation) is not EventObservation:
        raise ValueError("observation must use the exact EventObservation type")
    return json.dumps(asdict(observation), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
