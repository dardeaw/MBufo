"""Shared three-state verdicts for quality evidence.

``passed`` is reserved for positive evidence.  A skipped check, a missing
asset/device, an unavailable optional probe, or an unstable measurement is
``inconclusive``; it must never be silently promoted to a pass.
"""
from __future__ import annotations

from typing import Any, Iterable

PASSED = "passed"
FAILED = "failed"
INCONCLUSIVE = "inconclusive"
STATUSES = (PASSED, FAILED, INCONCLUSIVE)
_EXIT_CODES = {PASSED: 0, FAILED: 1, INCONCLUSIVE: 2}


def combine(statuses: Iterable[str]) -> str:
    """Combine check statuses with failed > inconclusive > passed precedence."""
    values = list(statuses)
    if not values or any(value not in STATUSES for value in values):
        return INCONCLUSIVE
    if FAILED in values:
        return FAILED
    if INCONCLUSIVE in values:
        return INCONCLUSIVE
    return PASSED


def exit_code(status: str) -> int:
    """Use the same exit convention as the functional runner (0/1/2)."""
    return _EXIT_CODES.get(status, 2)


def report_verdict(payload: dict[str, Any] | None) -> str:
    """Read a verdict from live-gate, golden-loop, or quality JSON.

    Older reports only have ``passed`` and ``status=skipped``.  They remain
    readable, but old ``passed=true`` with no positive result is not trusted.
    """
    if not isinstance(payload, dict):
        return INCONCLUSIVE
    outer = None
    for key in ("verdict", "status"):
        value = payload.get(key)
        if value in STATUSES:
            outer = value
            break
        if value in ("PASS", "FAIL", "SKIP", "ERROR", "skipped", "error"):
            outer = {
                "PASS": PASSED, "FAIL": FAILED, "SKIP": INCONCLUSIVE,
                "ERROR": FAILED, "skipped": INCONCLUSIVE, "error": FAILED,
            }[value]
            break
    nested = payload.get("report")
    if isinstance(nested, dict) and nested is not payload:
        nested_verdict = report_verdict(nested)
        return combine([outer, nested_verdict]) if outer is not None else nested_verdict
    if outer is not None:
        return outer
    results = payload.get("results")
    if isinstance(results, list):
        statuses = []
        for row in results:
            if not isinstance(row, dict):
                return INCONCLUSIVE
            status = row.get("status")
            statuses.append({
                "PASS": PASSED, "FAIL": FAILED, "SKIP": INCONCLUSIVE,
                "passed": PASSED, "failed": FAILED, "inconclusive": INCONCLUSIVE,
            }.get(status, INCONCLUSIVE))
        return combine(statuses)
    # A bare boolean is not positive evidence: the report must also carry an
    # explicit verdict/status or check results.
    return INCONCLUSIVE
