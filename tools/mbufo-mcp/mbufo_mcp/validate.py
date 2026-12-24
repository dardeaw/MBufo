"""Argument validation helpers. Failures raise InvalidArgs (tool error)."""
from __future__ import annotations

from typing import Any

from .errors import InvalidArgs


def require_object(args: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(args, dict):
        raise InvalidArgs("arguments must be a JSON object")
    return args


def req_str(args: dict[str, Any], key: str) -> str:
    val = args.get(key)
    if not isinstance(val, str) or not val:
        raise InvalidArgs(f"'{key}' is required and must be a non-empty string")
    return val


def opt_str(args: dict[str, Any], key: str, default: str = "") -> str:
    val = args.get(key, default)
    return val if isinstance(val, str) else default


def req_int(args: dict[str, Any], key: str, *, lo: int, hi: int) -> int:
    val = args.get(key)
    if not isinstance(val, int) or isinstance(val, bool) or not (lo <= val <= hi):
        raise InvalidArgs(f"'{key}' must be an integer in [{lo}, {hi}]")
    return val


def opt_int(args: dict[str, Any], key: str, default: int, *, lo: int, hi: int) -> int:
    if key not in args or args.get(key) is None:
        return default
    return req_int(args, key, lo=lo, hi=hi)


def opt_bool(args: dict[str, Any], key: str, default: bool = False) -> bool:
    val = args.get(key, default)
    return val if isinstance(val, bool) else default


def opt_enum(args: dict[str, Any], key: str, allowed: tuple[str, ...], default: str) -> str:
    val = args.get(key, default)
    if val not in allowed:
        raise InvalidArgs(f"'{key}' must be one of {list(allowed)}")
    return str(val)


def req_str_list(args: dict[str, Any], key: str) -> list[str]:
    val = args.get(key)
    if isinstance(val, str) and val:
        return [val]
    if isinstance(val, list) and val and all(isinstance(x, str) and x for x in val):
        return list(val)
    raise InvalidArgs(f"'{key}' must be a non-empty string or array of non-empty strings")


def reject_unknown(args: dict[str, Any], allowed: set[str]) -> None:
    extra = sorted(set(args) - allowed)
    if extra:
        raise InvalidArgs(f"unsupported argument(s): {', '.join(extra)}")
