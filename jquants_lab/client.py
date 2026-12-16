"""J-Quants V2 API 読み取り専用クライアント（実験準備段階）。

設計方針:
- APIキーは環境変数 JQUANTS_API_KEY からのみ読み込む。未設定・空なら
  MissingApiKeyError で即座に停止し、ネットワーク呼び出しは一切行わない
  (fail closed)。
- APIキーは例外メッセージ・ログ・戻り値に含めない。
- 本モジュールは本番アプリ (app.py 等) から import されない独立モジュール。
  実APIへの接続は、ユーザーが自分のキーで安全に設定した後に別途行う。
  このモジュールのテストはすべて合成データ + フェイク transport で行う。

対象エンドポイント (J-Quants V2、Notion のパイロット設計 2026-11-26 に基づく):
- GET /v2/equities/bars/daily   日足 (date 指定で全銘柄、code + from/to で銘柄別期間)
- GET /v2/equities/master       銘柄一覧
- GET /v2/fins/summary          財務サマリー

V2 API の公式レスポンスは data 配列と pagination_key。各エンドポイントの
メソッドは data_key="data" を明示し、日足・銘柄マスター・財務サマリーの
短縮フィールド名を内部の canonical 名へ正規化する。汎用 fetch_all_pages
では必要に応じてデータ配列キーを明示できる。
"""

from __future__ import annotations

import json
import math
from decimal import Decimal
import os
import time
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date as _date
from typing import Any, Callable, Mapping, Optional, Sequence
from .route_contract import validate_endpoint_request

API_KEY_ENV_VAR = "JQUANTS_API_KEY"
BASE_URL_ENV_VAR = "JQUANTS_BASE_URL"
DEFAULT_BASE_URL = "https://api.jquants.com"
DEFAULT_TIMEOUT_SECONDS = 30.0
# Free プランは 5 リクエスト/分。429 のときは最低 1 分待つのが公式案内。
DEFAULT_RATE_LIMIT_WAIT_SECONDS = 60.0
# 12.1s spacing keeps at most five request starts in any rolling 60s window.
MINIMUM_REQUEST_INTERVAL_SECONDS = 12.1
MINIMUM_429_WAIT_SECONDS = 60.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_MAX_PAGES = 10000
# A server-supplied Retry-After beyond this is treated as a hard stop
# (RateLimitError) instead of sleeping effectively forever or retrying
# earlier than the server asked.
MAX_429_WAIT_SECONDS = 3600.0


class JQuantsError(Exception):
    """J-Quants クライアント基底エラー。"""


class MissingApiKeyError(JQuantsError):
    """APIキーが環境変数に設定されていない (fail closed)。"""


class JQuantsApiError(JQuantsError):
    """API が 200/429 以外を返した。メッセージに認証情報は含めない。"""

    def __init__(self, status_code: int, path: str):
        self.status_code = status_code
        self.path = path
        super().__init__(f"J-Quants API error: status={status_code} path={path}")


class RateLimitError(JQuantsError):
    """429 が再試行上限を超えた。無限リトライはしない (hard stop)。"""


class PaginationError(JQuantsError):
    """pagination_key の繰り返しやページ上限超過など、ページング異常。"""


class ConflictingDuplicateRecordError(JQuantsError):
    """同一キーで内容の異なるAPIレコードが返された。"""

    def __init__(self, key_fields: Sequence[str], conflicting_fields: Sequence[str]):
        self.key_fields = tuple(key_fields)
        self.conflicting_fields = tuple(conflicting_fields)
        keys = ", ".join(self.key_fields)
        fields = ", ".join(self.conflicting_fields)
        super().__init__(
            f"conflicting duplicate record for key fields ({keys}); "
            f"conflicting fields: {fields}"
        )


@dataclass(frozen=True)
class TransportResponse:
    status_code: int
    body: Mapping[str, Any]
    headers: Mapping[str, str] = field(default_factory=dict)


# transport(method, url, headers, params) -> TransportResponse
Transport = Callable[
    [str, str, Mapping[str, str], Mapping[str, Any]], TransportResponse
]


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """認証ヘッダー付きリクエストの別ホストへの転送を防ぐ。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # J-Quants APIキーを含むリクエストはリダイレクト先へ再送しない。
        return None


def _decode_json_payload(raw: str) -> Mapping[str, Any]:
    """Decode JSON while retaining the exact decimal token for AdjFactor only.

    Other decimal-valued fields retain the historical float behavior so this
    precision fix does not silently change the client-wide numeric contract.
    """
    def preserve_factor(value: Any, key: Optional[str] = None) -> Any:
        if isinstance(value, Decimal):
            if key in ("AdjFactor", "AdjustmentFactor"):
                return value
            return float(value)
        if isinstance(value, dict):
            return {name: preserve_factor(item, name) for name, item in value.items()}
        if isinstance(value, list):
            return [preserve_factor(item) for item in value]
        return value

    decoded = json.loads(raw, parse_float=Decimal)
    if not isinstance(decoded, Mapping):
        raise ValueError("J-Quants JSON response must be an object")
    return preserve_factor(decoded)


def urllib_transport(
    method: str,
    url: str,
    headers: Mapping[str, str],
    params: Mapping[str, Any],
) -> TransportResponse:
    """実ネットワーク用 transport (テストでは使わない)。"""
    query = urllib.parse.urlencode(
        {k: v for k, v in params.items() if v is not None}
    )
    full_url = url + ("?" + query if query else "")
    request = urllib.request.Request(full_url, method=method, headers=dict(headers))
    try:
        opener = urllib.request.build_opener(_NoRedirectHandler())
        with opener.open(request, timeout=DEFAULT_TIMEOUT_SECONDS) as response:
            payload = _decode_json_payload(response.read().decode("utf-8"))
            return TransportResponse(
                response.status, payload, dict(response.headers.items())
            )
    except urllib.error.HTTPError as error:
        try:
            payload = _decode_json_payload(error.read().decode("utf-8"))
        except Exception:
            payload = {}
        error_headers = dict(error.headers.items()) if error.headers else {}
        return TransportResponse(error.code, payload, error_headers)


@dataclass(frozen=True)
class JQuantsConfig:
    api_key: str = field(repr=False)
    base_url: str = DEFAULT_BASE_URL

    def __post_init__(self) -> None:
        if not isinstance(self.api_key, str):
            raise TypeError("api_key must be a string")
        api_key = self.api_key.strip()
        if not api_key:
            raise MissingApiKeyError(
                f"環境変数 {API_KEY_ENV_VAR} が未設定です。"
                "APIキーを空欄のまま使用することはできません。"
            )
        object.__setattr__(self, "api_key", api_key)
        # Never forward x-api-key to an environment-selected arbitrary host.
        base_url = (self.base_url or DEFAULT_BASE_URL).strip().rstrip("/")
        if base_url != DEFAULT_BASE_URL:
            raise ValueError(
                f"{BASE_URL_ENV_VAR} must be the official HTTPS endpoint "
                f"{DEFAULT_BASE_URL}; custom hosts are rejected."
            )
        object.__setattr__(self, "base_url", base_url)

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "JQuantsConfig":
        source = os.environ if env is None else env
        key = (source.get(API_KEY_ENV_VAR) or "").strip()
        if not key:
            raise MissingApiKeyError(
                f"環境変数 {API_KEY_ENV_VAR} が未設定です。"
                "自分の J-Quants APIキーを環境変数に設定してください"
                "（チャットやソースコードにキーを貼らないでください）。"
            )
        base_url = (source.get(BASE_URL_ENV_VAR) or DEFAULT_BASE_URL).strip().rstrip("/")
        return cls(api_key=key, base_url=base_url)


@dataclass
class FetchResult:
    records: list[dict[str, Any]]
    pages_fetched: int
    duplicates_removed: int
    # ログにはパス・応答コード・件数だけを残す。認証ヘッダーや生データは残さない。
    request_log: list[dict[str, Any]] = field(default_factory=list)
    anomalies: list[str] = field(default_factory=list)


def _canonical_value(value: Any) -> Any:
    """Type-tagged canonical form so payload identity never conflates types.

    JSON-origin values keep their exact type (100 != 100.0 != "100" != True).
    Non-JSON values that json.dumps(default=str) would collapse -- Decimal
    vs str, tuple vs list, date vs its ISO string -- stay distinct, so a
    same-key record with a different-typed value is a conflict, not a
    silently removed duplicate.
    """
    if value is None or isinstance(value, (bool, str)):
        return [type(value).__name__, value]
    if isinstance(value, Decimal):
        # Decimal scale is representational: 1.0 and 1.00 are the same
        # numeric payload for duplicate detection, while Decimal stays
        # distinct from float, int, and str.
        if not value.is_finite():
            return ["decimal_nonfinite", str(value)]
        sign, digits, exponent = value.as_tuple()
        digits = list(digits)
        if not any(digits):
            return ["decimal", 0, [0], 0]
        while digits and digits[-1] == 0:
            digits.pop()
            exponent += 1
        return ["decimal", sign, digits, exponent]
    if isinstance(value, int):
        return ["int", value]
    if isinstance(value, float):
        # repr keeps nan/inf/-0.0 distinct and JSON-safe.
        return ["float", repr(value)]
    if isinstance(value, Mapping):
        return ["mapping", [[_canonical_value(k), _canonical_value(v)]
                             for k, v in sorted(value.items(), key=lambda kv: repr(kv[0]))]]
    if isinstance(value, (list, tuple)):
        return [type(value).__name__, [_canonical_value(v) for v in value]]
    if isinstance(value, (set, frozenset)):
        return [type(value).__name__,
                sorted((_canonical_value(v) for v in value), key=repr)]
    return [f"{type(value).__module__}.{type(value).__qualname__}", str(value)]


def _canonical_json(value: Any) -> str:
    return json.dumps(_canonical_value(value), sort_keys=True, separators=(",", ":"))


def _validate_key_fields(key_fields: Sequence[str]) -> tuple[str, ...]:
    """key_fieldsを検証する。文字列を渡すと1文字ずつ分解され無言で誤動作する。"""
    if isinstance(key_fields, (str, bytes)) or not isinstance(
        key_fields, Sequence
    ):
        raise ValueError("key_fields must be a sequence of field names")
    fields = tuple(key_fields)
    if not fields or any(
        not isinstance(name, str) or not name or name != name.strip()
        for name in fields
    ):
        raise ValueError("key_fields must contain non-empty field names")
    if len(set(fields)) != len(fields):
        raise ValueError("key_fields must not contain duplicates")
    return fields


def dedupe_records(
    records: Sequence[Mapping[str, Any]],
    key_fields: Sequence[str],
) -> tuple[list[dict[str, Any]], int]:
    """この取得バッチ内で同一payloadだけを重複除去し、同一キー競合はfail-closed。

    別リクエスト・別取得日のrevision競合は検出しない。append-only保存層で
    snapshot/retrieval identityを含めて別途検証すること。
    """
    key_fields = _validate_key_fields(key_fields)
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(
        records, Sequence
    ):
        raise ValueError("records must be a sequence of mappings")
    if any(not isinstance(record, Mapping) for record in records):
        raise ValueError("records must contain only mappings")
    seen: dict[str, str] = {}
    seen_records: dict[str, dict[str, Any]] = {}
    unique: list[dict[str, Any]] = []
    duplicates = 0
    for record in records:
        key_values = [record.get(name) for name in key_fields]
        has_key = all(
            value is not None
            and not (isinstance(value, str) and not value.strip())
            for value in key_values
        )
        if has_key:
            # Type-tagged JSON key: ("a|b", "c") must not collide with
            # ("a", "b|c"), and 1 must not collide with "1".
            key = _canonical_json(key_values)
        else:
            # V2 uses empty strings for some missing fields. Without a stable
            # key, only a byte-equivalent logical record can be deduplicated.
            key = _canonical_json(dict(record))

        payload = _canonical_json(dict(record))
        if key in seen:
            if seen[key] != payload:
                if has_key:
                    previous = seen_records[key]
                    current = dict(record)
                    conflicting_fields = sorted(
                        name
                        for name in set(previous) | set(current)
                        if (
                            name not in previous
                            or name not in current
                            or _canonical_json(previous[name])
                            != _canonical_json(current[name])
                        )
                    )
                    raise ConflictingDuplicateRecordError(
                        key_fields, conflicting_fields
                    )
                # A missing-key record uses its full payload as its key, so
                # this branch is only reachable if serialization collides.
                raise ConflictingDuplicateRecordError(
                    ("<record>",), ("<payload>",)
                )
            duplicates += 1
            continue
        seen[key] = payload
        seen_records[key] = dict(record)
        unique.append(dict(record))
    return unique, duplicates


def _extract_records(
    body: Mapping[str, Any], data_key: Optional[str]
) -> list[Mapping[str, Any]]:
    if not isinstance(body, Mapping):
        raise JQuantsApiError(200, "response body is not a JSON object")
    if data_key is not None:
        value = body.get(data_key)
        if not isinstance(value, list):
            raise JQuantsApiError(200, f"response field '{data_key}' is not a list")
        if any(not isinstance(record, Mapping) for record in value):
            raise JQuantsApiError(200, f"response field '{data_key}' contains a non-object record")
        return value
    list_fields = [
        name
        for name, value in body.items()
        if isinstance(value, list) and name != "pagination_key"
    ]
    if len(list_fields) != 1:
        raise JQuantsApiError(
            200, f"cannot identify data field in response (candidates={list_fields})"
        )
    value = body[list_fields[0]]
    if any(not isinstance(record, Mapping) for record in value):
        raise JQuantsApiError(
            200, f"response field '{list_fields[0]}' contains a non-object record"
        )
    return value

V2_DAILY_FIELD_MAP = {
    "O": "Open",
    "H": "High",
    "L": "Low",
    "C": "Close",
    "Vo": "Volume",
    "AdjO": "AdjustmentOpen",
    "AdjH": "AdjustmentHigh",
    "AdjL": "AdjustmentLow",
    "AdjC": "AdjustmentClose",
    "AdjVo": "AdjustmentVolume",
    "AdjFactor": "AdjustmentFactor",
    "Va": "TurnoverValue",
    "ExRT": "ExRightsType",
}
V2_MASTER_FIELD_MAP = {
    "CoName": "CompanyName",
    "CoNameEn": "CompanyNameEn",
    "S17": "Sector17Code",
    "S17Nm": "Sector17",
    "S33": "Sector33Code",
    "S33Nm": "Sector33",
    "ScaleCat": "ScaleCategory",
    "Mkt": "MarketCode",
    "MktNm": "Market",
    "Mrgn": "MarginCategory",
    "MrgnNm": "MarginCategoryName",
    "ProdCat": "ProductCategory",
}
V2_FINANCIAL_FIELD_MAP = {
    "DiscDate": "DisclosedDate",
    "DiscNo": "DisclosureNumber",
    "DocType": "TypeOfDocument",
}


def _normalize_result(
    result: FetchResult, field_map: Mapping[str, str]
) -> FetchResult:
    """V2短縮フィールドを保持したまま内部canonical名を追加する。"""
    for record in result.records:
        for source_name, canonical_name in field_map.items():
            if source_name in record and canonical_name not in record:
                record[canonical_name] = record[source_name]
    return result


class JQuantsClient:
    """読み取り専用クライアント。書き込み系メソッドは持たない。"""

    def __init__(
        self,
        config: JQuantsConfig,
        transport: Optional[Transport] = None,
        sleeper: Optional[Callable[[float], None]] = None,
        clock: Optional[Callable[[], float]] = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        rate_limit_wait_seconds: float = DEFAULT_RATE_LIMIT_WAIT_SECONDS,
        max_pages: int = DEFAULT_MAX_PAGES,
    ):
        # Reject non-finite / wrongly typed bounds up front: max_retries=inf
        # would retry 429 forever, and an infinite wait would hang or raise
        # OverflowError inside time.sleep.
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a non-negative int")
        if isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1:
            raise ValueError("max_pages must be a positive int")
        if (
            isinstance(rate_limit_wait_seconds, bool)
            or not isinstance(rate_limit_wait_seconds, (int, float))
            or not math.isfinite(rate_limit_wait_seconds)
            or rate_limit_wait_seconds < 0
            or rate_limit_wait_seconds > MAX_429_WAIT_SECONDS
        ):
            raise ValueError(
                "rate_limit_wait_seconds must be a finite number "
                f"between 0 and {MAX_429_WAIT_SECONDS}"
            )
        self._config = config
        self._transport = transport if transport is not None else urllib_transport
        self._sleeper = sleeper if sleeper is not None else time.sleep
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable")
        self._clock = clock if clock is not None else time.monotonic
        self._last_request_started_at: Optional[float] = None
        self._request_pace_lock = threading.Lock()
        self._max_retries = max_retries
        self._rate_limit_wait_seconds = rate_limit_wait_seconds
        self._max_pages = max_pages

    def _headers(self) -> dict[str, str]:
        # J-Quants V2 の APIキー認証ヘッダー。
        return {"x-api-key": self._config.api_key}

    @staticmethod
    def _retry_after_seconds(headers: Mapping[str, str]) -> Optional[float]:
        for name, value in headers.items():
            if name.lower() == "retry-after":
                try:
                    seconds = float(value)
                except (TypeError, ValueError, OverflowError):
                    return None
                return seconds if math.isfinite(seconds) and seconds >= 0 else None
        return None

    def _monotonic_now(self) -> float:
        """Read the pacing clock; refuse requests if it is not trustworthy."""
        try:
            value = self._clock()
        except Exception:
            raise RateLimitError(
                "monotonic clock failed; refusing request to preserve Free pacing"
            ) from None
        try:
            valid = (
                not isinstance(value, bool)
                and isinstance(value, (int, float))
                and math.isfinite(value)
            )
            normalized = float(value) if valid else None
        except (OverflowError, TypeError, ValueError):
            valid = False
            normalized = None
        if not valid or normalized is None:
            raise RateLimitError(
                "monotonic clock returned a non-finite or invalid value; "
                "refusing request to preserve Free pacing"
            )
        return normalized

    def _get(self, path: str, params: Mapping[str, Any]) -> TransportResponse:
        url = self._config.base_url + path
        retries = 0
        while True:
            # The account-wide Free limit is 5 requests/minute. Serialize this
            # client's requests, including pagination and 429 cooldowns.
            with self._request_pace_lock:
                now = self._monotonic_now()
                if self._last_request_started_at is not None:
                    wait_for_pacing = MINIMUM_REQUEST_INTERVAL_SECONDS - (
                        now - self._last_request_started_at
                    )
                    if wait_for_pacing > 0:
                        self._sleeper(wait_for_pacing)
                self._last_request_started_at = self._monotonic_now()
                response = self._transport("GET", url, self._headers(), params)
                if response.status_code == 200:
                    return response
                if response.status_code != 429:
                    raise JQuantsApiError(response.status_code, path)
                if retries >= self._max_retries:
                    raise RateLimitError(
                        f"rate limited (429) after {retries} retries: path={path}"
                    )
                retry_after = self._retry_after_seconds(response.headers)
                # J-Quants official docs state that 429 responses do not include
                # Retry-After and recommend waiting at least 60 seconds (about
                # 120 seconds for certainty). Never let a shorter header or a
                # caller override cause an early retry.
                wait = max(
                    MINIMUM_429_WAIT_SECONDS,
                    float(self._rate_limit_wait_seconds),
                    retry_after if retry_after is not None else 0.0,
                )
                if wait > MAX_429_WAIT_SECONDS:
                    raise RateLimitError(
                        f"rate limited (429) with required wait over "
                        f"{MAX_429_WAIT_SECONDS} seconds: path={path}"
                    )
                self._sleeper(wait)
                # The 60s+ cooldown already satisfies the 12.1s pacing rule.
                self._last_request_started_at = None
            retries += 1

    @staticmethod
    def _validate_request_path(path: str) -> str:
        """公式ホスト以外へAPIキーを送らないよう、pathを通信前に検証する。

        base_url + path の単純連結のため、"/" で始まらない path は
        ホスト名の一部になる ("evil.example/x" -> api.jquants.comevil.example、
        "@evil.example/x" -> userinfo として解釈され evil.example がホスト)。
        クエリ・フラグメント・空白・制御文字の混入も拒否する。
        """
        if (
            not isinstance(path, str)
            or not path.startswith("/")
            or path.startswith("//")
            or any(
                char in path
                for char in ("?", "#", "%", "\\", " ", "\t", "\r", "\n")
            )
            or any(ord(char) < 0x20 or ord(char) == 0x7F for char in path)
        ):
            raise ValueError(
                "path must be an absolute API path starting with a single '/'"
            )
        return path

    @staticmethod
    def _validate_request_params(
        params: Optional[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """クエリパラメータを通信前に検証する。

        呼び出し側が pagination_key を渡すと先頭ページを無言で読み飛ばし、
        不完全な取得を完了と誤認するため拒否する。値の型も文字列化で
        曖昧になる list/dict/bool/非有限 float を拒否する。
        """
        if params is None:
            return {}
        if not isinstance(params, Mapping):
            raise ValueError("params must be a mapping")
        validated: dict[str, Any] = {}
        for name, value in params.items():
            if not isinstance(name, str) or not name or name != name.strip():
                raise ValueError("params keys must be non-empty strings")
            if name == "pagination_key":
                raise ValueError(
                    "params must not contain pagination_key; "
                    "paging is managed by fetch_all_pages"
                )
            if isinstance(value, bool) or not isinstance(
                value, (str, int, float)
            ):
                raise ValueError(
                    f"params[{name!r}] must be a string or finite number"
                )
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(
                    f"params[{name!r}] must be a string or finite number"
                )
            validated[name] = value
        return validated

    def fetch_all_pages(
        self,
        path: str,
        params: Optional[Mapping[str, Any]] = None,
        data_key: Optional[str] = None,
        key_fields: Sequence[str] = ("Date", "Code"),
    ) -> FetchResult:
        """pagination_key をたどって全ページ取得し、重複を除いて返す。"""
        path = self._validate_request_path(path)
        current_params = self._validate_request_params(params)
        # Known J-Quants V2 endpoints share the exact query grammar with PIT.
        # Non-V2 synthetic/custom paths remain available to this generic helper.
        validate_endpoint_request(
            "J-Quants", "v2", path, current_params, allow_unregistered=True
        )
        if data_key is not None and (
            not isinstance(data_key, str)
            or not data_key
            or data_key != data_key.strip()
        ):
            raise ValueError("data_key must be a non-empty string or None")
        # 取得後に dedupe で失敗するとレート制限枠を無駄にするため先に検証する。
        key_fields = _validate_key_fields(key_fields)
        raw_records: list[Mapping[str, Any]] = []
        request_log: list[dict[str, Any]] = []
        anomalies: list[str] = []
        seen_page_keys: set[str] = set()
        pages = 0
        while True:
            if pages >= self._max_pages:
                raise PaginationError(
                    f"page limit exceeded ({self._max_pages}): path={path}"
                )
            response = self._get(path, current_params)
            page_records = _extract_records(response.body, data_key)
            pages += 1
            request_log.append(
                {
                    "path": path,
                    "status_code": response.status_code,
                    "records": len(page_records),
                }
            )
            raw_records.extend(page_records)
            next_key = response.body.get("pagination_key")
            if next_key is None or next_key == "":
                break
            if type(next_key) is not str:
                raise PaginationError(
                    f"pagination_key must be a string, got "
                    f"{type(next_key).__name__}: path={path}"
                )
            if len(page_records) == 0:
                anomalies.append("empty page returned with a pagination_key")
            normalized_key = next_key
            if normalized_key in seen_page_keys:
                raise PaginationError(
                    f"pagination_key repeated (possible loop): path={path}"
                )
            seen_page_keys.add(normalized_key)
            current_params = {**current_params, "pagination_key": next_key}
        unique, duplicates = dedupe_records(raw_records, key_fields)
        return FetchResult(
            records=unique,
            pages_fetched=pages,
            duplicates_removed=duplicates,
            request_log=request_log,
            anomalies=anomalies,
        )

    @staticmethod
    def _normalize_api_date(value: str, field_name: str) -> str:
        """API日付をYYYY-MM-DDへ正規化し、曖昧な日付文字列を拒否する。"""
        if (
            not isinstance(value, str)
            or not value
            or value != value.strip()
            or not value.isascii()
        ):
            raise ValueError(f"{field_name} must be a YYYY-MM-DD or YYYYMMDD string")
        if len(value) == 8 and value.isdigit():
            normalized = f"{value[:4]}-{value[4:6]}-{value[6:8]}"
        elif (
            len(value) == 10
            and value[4] == "-"
            and value[7] == "-"
            and value[:4].isdigit()
            and value[5:7].isdigit()
            and value[8:10].isdigit()
        ):
            normalized = value
        else:
            raise ValueError(f"{field_name} must be a YYYY-MM-DD or YYYYMMDD string")
        try:
            parsed = _date.fromisoformat(normalized)
        except ValueError as exc:
            raise ValueError(
                f"{field_name} must be a valid YYYY-MM-DD or YYYYMMDD date"
            ) from exc
        return parsed.isoformat()

    @staticmethod
    def _validate_code(code: str) -> str:
        """銘柄コードを通信前に検証する（前後空白・空・非文字列を拒否）。"""
        if not isinstance(code, str) or not code or code != code.strip():
            raise ValueError("code must be a non-empty string without surrounding spaces")
        return code

    def get_daily_bars(
        self,
        date: Optional[str] = None,
        *,
        code: Optional[str] = None,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
    ) -> FetchResult:
        """日足を取得する。

        - dateのみ: 指定日の全銘柄
        - code + date: 指定銘柄の指定日
        - codeのみ: 指定銘柄の取得可能な全期間
        - code + from_date + to_date: 指定銘柄の期間
        from/to期間は過大取得を避けるため両方必須。APIのfrom/toへ変換する。
        調整済み/未調整系列は同じレコード内で区別して保持する。
        """
        if code is not None:
            self._validate_code(code)
        has_range = from_date is not None or to_date is not None
        if has_range and (from_date is None or to_date is None):
            raise ValueError("from_date and to_date must be supplied together")
        if date is not None and has_range:
            raise ValueError("date cannot be combined with from_date/to_date")
        if date is None and code is None:
            raise ValueError("either date or code must be supplied")

        params: dict[str, Any] = {}
        if code is not None:
            params["code"] = code
        if date is not None:
            params["date"] = self._normalize_api_date(date, "date")
        elif has_range:
            start = self._normalize_api_date(from_date, "from_date")
            end = self._normalize_api_date(to_date, "to_date")
            if start > end:
                raise ValueError("from_date must not be after to_date")
            params["from"] = start
            params["to"] = end
        result = self.fetch_all_pages(
            "/v2/equities/bars/daily",
            params=params,
            data_key="data",
            key_fields=("Date", "Code"),
        )
        return _normalize_result(result, V2_DAILY_FIELD_MAP)

    def get_trading_calendar(self, from_date: str, to_date: str) -> FetchResult:
        """指定期間の東証/大阪取引所カレンダー。日付境界を通信前に検証する。"""
        start = self._normalize_api_date(from_date, "from_date")
        end = self._normalize_api_date(to_date, "to_date")
        if start > end:
            raise ValueError("from_date must not be after to_date")
        return self.fetch_all_pages(
            "/v2/markets/calendar",
            params={"from": start, "to": end},
            data_key="data",
            key_fields=("Date",),
        )


    def get_listed_info(self, date: Optional[str] = None) -> FetchResult:
        """銘柄一覧。過去日付を指定すれば当時の上場銘柄が得られる想定。

        dateは通信前に検証・正規化する（不正日付はtransportを呼ばずに拒否）。
        """
        params: dict[str, Any] = {}
        if date is not None:
            params["date"] = self._normalize_api_date(date, "date")
        result = self.fetch_all_pages(
            "/v2/equities/master",
            params=params,
            data_key="data",
            key_fields=("Date", "Code"),
        )
        return _normalize_result(result, V2_MASTER_FIELD_MAP)

    def get_financial_summary(
        self,
        code: Optional[str] = None,
        date: Optional[str] = None,
    ) -> FetchResult:
        """財務サマリー。開示日 (DisclosedDate) 基準で扱うこと。

        code/dateは通信前に検証し、dateは正規化する
        （不正値はtransportを呼ばずに拒否）。
        """
        if code is None and date is None:
            raise ValueError("either code or date must be supplied")
        params: dict[str, Any] = {}
        if code is not None:
            params["code"] = self._validate_code(code)
        if date is not None:
            params["date"] = self._normalize_api_date(date, "date")
        result = self.fetch_all_pages(
            "/v2/fins/summary",
            params=params,
            data_key="data",
            key_fields=("DiscNo",),
        )
        return _normalize_result(result, V2_FINANCIAL_FIELD_MAP)
