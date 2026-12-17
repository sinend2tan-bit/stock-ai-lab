"""Shared J-Quants V2 endpoint/query contract for transport and PIT metadata.

This module is pure and deterministic: it performs no I/O and owns the single
allowlist used by both the API client and PIT snapshot validation.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
import re
from typing import Any


@dataclass(frozen=True)
class EndpointContract:
    allowed_params: frozenset[str]
    mode: str


_ENDPOINT_CONTRACTS = MappingProxyType({
    ("J-Quants", "v2", "/v2/equities/bars/daily"): EndpointContract(
        frozenset({"code", "date", "from", "to"}), "daily_bars"
    ),
    ("J-Quants", "v2", "/v2/markets/calendar"): EndpointContract(
        frozenset({"from", "to"}), "calendar"
    ),
    ("J-Quants", "v2", "/v2/equities/master"): EndpointContract(
        frozenset({"date"}), "listed_master"
    ),
    ("J-Quants", "v2", "/v2/fins/summary"): EndpointContract(
        frozenset({"code", "date"}), "financial_summary"
    ),
})


def _validate_date(value: Any, field: str) -> None:
    if type(value) is not str or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value) is None:
        raise ValueError(f"{field} must be a canonical YYYY-MM-DD string")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be a valid YYYY-MM-DD date") from exc
    if parsed.isoformat() != value:
        raise ValueError(f"{field} must be a canonical YYYY-MM-DD string")


_SECURITY_CODE_RE = re.compile(
    r"[0-9][0-9ACDFGHJKLMNPRSTUWXY][0-9][0-9ACDFGHJKLMNPRSTUWXY](?:[0-9ACDFGHJKLMNPRSTUWXY])?"
)


def validate_security_code(value: Any) -> None:
    """Validate the syntax of a JPX four-character specific-name code and optional reserve code.

    The first and third specific-name positions are numeric. Positions 2
    and 4, plus the optional fifth reserved-code position, use digits or
    the 19 permitted uppercase Roman letters (excluding B, E, I, O, Q, V,
    and Z). This validates syntax, not whether a code has been assigned.
    """
    if type(value) is not str or _SECURITY_CODE_RE.fullmatch(value) is None:
        raise ValueError("code must match the JPX syntax: four-character specific-name code plus optional permitted reserve code")


def validate_endpoint_request(
    source: Any,
    api_version: Any,
    endpoint: Any,
    params: Any,
    *,
    allow_unregistered: bool = False,
) -> None:
    """Validate the exact route and query grammar shared by transport and PIT.

    The client may opt into non-V2 paths for its generic synthetic/custom
    pagination helper. Any path under /v2/ must match this immutable registry.
    PIT callers always use strict mode.
    """
    if allow_unregistered and type(endpoint) is str and endpoint.startswith("/") and not endpoint.startswith("/v2/"):
        return
    contract = _ENDPOINT_CONTRACTS.get((source, api_version, endpoint))
    if contract is None:
        raise ValueError("unsupported PIT snapshot source, API version, or endpoint")
    if type(params) is not dict:
        raise ValueError("request_params must be a dictionary")
    if "cursor" in params:
        raise ValueError("Premium cursor is not supported; it is distinct from pagination_key")
    if "pagination_key" in params:
        raise ValueError("pagination_key must be managed by fetch_all_pages")
    unknown = set(params) - contract.allowed_params
    if unknown:
        raise ValueError(f"request_params contains unsupported endpoint parameters: {sorted(unknown)!r}")
    for key, value in params.items():
        if type(key) is not str or type(value) is not str:
            raise ValueError("endpoint parameter names and values must be strings")

    if contract.mode == "daily_bars":
        has_code, has_date = "code" in params, "date" in params
        has_from, has_to = "from" in params, "to" in params
        if has_from != has_to:
            raise ValueError("daily bars from and to must be supplied together")
        if has_date and (has_from or has_to):
            raise ValueError("daily bars date cannot be combined with from/to")
        if (has_from or has_to) and not has_code:
            raise ValueError("daily bars from/to range requires code")
        if not has_code and not has_date:
            raise ValueError("daily bars requires code or date")
        if has_code:
            validate_security_code(params["code"])
        if has_date:
            _validate_date(params["date"], "date")
        if has_from:
            _validate_date(params["from"], "from")
            _validate_date(params["to"], "to")
            if params["from"] > params["to"]:
                raise ValueError("daily bars from must not be after to")
    elif contract.mode == "calendar":
        if set(params) != {"from", "to"}:
            raise ValueError("calendar requires both from and to")
        _validate_date(params["from"], "from")
        _validate_date(params["to"], "to")
        if params["from"] > params["to"]:
            raise ValueError("calendar from must not be after to")
    elif contract.mode == "listed_master":
        if "date" in params:
            _validate_date(params["date"], "date")
    elif contract.mode == "financial_summary":
        if not params:
            raise ValueError("financial summary requires code or date")
        if "code" in params:
            validate_security_code(params["code"])
        if "date" in params:
            _validate_date(params["date"], "date")
    else:  # pragma: no cover - immutable registry invariant
        raise ValueError("unknown endpoint contract")
