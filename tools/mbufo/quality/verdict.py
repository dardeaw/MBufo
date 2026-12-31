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


# A failed check may be accepted as a property of the model or its quantization,
# never of MBufo. The verdict stays "failed"; only the release gate reads this.
LIMITATION_CAUSES = ("model", "quantization")
_LIMITATION_FIELDS = ("suite", "check", "cause", "reference", "evidence", "note")


def limitation_errors(limitation: Any) -> list[str]:
    """Return why one limitation record is not acceptable."""
    if not isinstance(limitation, dict):
        return ["limitation is not an object"]
    errors = [f"limitation is missing {key}" for key in _LIMITATION_FIELDS
              if not limitation.get(key)]
    if errors:
        return errors
    if limitation["cause"] not in LIMITATION_CAUSES:
        errors.append(f"limitation cause must be one of {LIMITATION_CAUSES}")
    if not str(limitation["reference"]).startswith("llama.cpp "):
        errors.append("limitation reference must be 'llama.cpp <revision>'")
    evidence = limitation["evidence"]
    digest = str(evidence.get("sha256", "")) if isinstance(evidence, dict) else ""
    if (not isinstance(evidence, dict) or not str(evidence.get("path", "")).endswith(".json")
            or len(digest) != 64 or set(digest.lower()) - set("0123456789abcdef")):
        errors.append("limitation evidence needs a .json path and its sha256")
    return errors


def has_no_draft_model(row: dict[str, Any]) -> bool:
    """The ledger row declares that no draft model exists, and none was active.

    Speculation being off is not enough: a draft may exist and not be loaded.
    """
    environment = row.get("environment")
    report = row.get("report")
    return (
        isinstance(environment, dict) and environment.get("draft_model") == "none"
        and isinstance(report, dict) and report.get("speculative_mode") == "off"
    )


def uncovered_failures(
    results: list[dict[str, Any]], limitations: Any, no_draft_model: bool = False,
) -> list[str]:
    """Non-passing results that no valid limitation accounts for.

    Only FAIL can be covered: ERROR and SKIP mean nothing was measured. The one
    exception is the concurrent draft check of a model that has no draft.
    """
    covered = {
        (item["suite"], item["check"])
        for item in (limitations or [])
        if not limitation_errors(item)
    }
    return [
        f"{row.get('suite')}/{row.get('name')}={row.get('status')}"
        for row in results
        if row.get("status") != "PASS"
        and not (row.get("status") == "FAIL" and (row.get("suite"), row.get("name")) in covered)
        and not (no_draft_model and row.get("status") == "SKIP"
                 and (row.get("suite"), row.get("name")) == ("draft", "concurrent_draft_execution"))
    ]
