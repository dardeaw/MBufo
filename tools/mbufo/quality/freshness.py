"""Benchmark freshness and release-provenance gate (G8).

The gate accepts both the repository's ``bench.json`` table configuration and
retained ``benchmarks.json`` indexes.  Only table artifacts with a measurement
date are release evidence; configuration files and incomplete metadata are
reported as inconclusive rather than silently treated as fresh.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import sys
from typing import Any, Iterable

from .verdict import FAILED, INCONCLUSIVE, PASSED, combine, exit_code

SCHEMA = "mbufo-benchmark-freshness/1"
DEFAULT_MAX_AGE_DAYS = 30


def _date(value: Any) -> dt.date | None:
    if not isinstance(value, str):
        return None
    try:
        return dt.date.fromisoformat(value[:10])
    except ValueError:
        return None


def _now(value: dt.datetime | str | None) -> dt.datetime:
    if value is None:
        return dt.datetime.now(dt.timezone.utc)
    if isinstance(value, str):
        value = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:
        value = value.replace(tzinfo=dt.timezone.utc)
    return value.astimezone(dt.timezone.utc)


def artifact_records(root: Path) -> list[tuple[Path, dict[str, Any]]]:
    """Yield benchmark table artifacts, including an optional benchmarks index."""
    root = root.resolve()
    candidates: list[Path] = []
    for name in ("benchmarks.json", "docs/models/*/artifacts/benchmarks.json"):
        candidates.extend(root.glob(name))
    for path in sorted(set(candidates)):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            yield path, {"_error": str(error)}
            continue
        rows = data.get("benchmarks", data.get("artifacts")) if isinstance(data, dict) else None
        if isinstance(rows, list):
            for index, row in enumerate(rows):
                if isinstance(row, dict):
                    yield path, {**row, "_index": index}
                else:
                    yield path, {"_error": f"invalid benchmark row {index}"}
        elif isinstance(data, dict):
            yield path, data
    pattern = "docs/models/*/artifacts/*.json"
    for path in sorted(root.glob(pattern)):
        if path.name == "bench.json" or path.name == "benchmarks.json":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            yield path, {"_error": str(error)}
            continue
        if isinstance(data, dict) and (
            data.get("artifactType") == "model-bench-table" or "rows" in data and "measuredOn" in data
        ):
            yield path, data


def check_freshness(
    root: Path,
    *,
    max_age_days: int = DEFAULT_MAX_AGE_DAYS,
    now: dt.datetime | str | None = None,
    revision: str | None = None,
    paths: Iterable[Path] | None = None,
) -> dict[str, Any]:
    """Return a three-state report with one row per retained measurement."""
    if max_age_days < 0:
        raise ValueError("max_age_days must be non-negative")
    current = _now(now)
    rows = []
    source = artifact_records(root) if paths is None else ((p, json.loads(p.read_text(encoding="utf-8"))) for p in paths)
    for path, payload in source:
        row: dict[str, Any] = {"path": str(path)}
        if payload.get("_error"):
            row.update(status=INCONCLUSIVE, reason=payload["_error"])
            rows.append(row)
            continue
        measured = _date(payload.get("measuredOn"))
        if measured is None:
            row.update(status=INCONCLUSIVE, reason="missing/invalid measuredOn")
            rows.append(row)
            continue
        age = (current.date() - measured).days
        source_info = payload.get("source") or {}
        actual_revision = source_info.get("revision") if isinstance(source_info, dict) else None
        if age < 0:
            row.update(status=INCONCLUSIVE, reason="measuredOn is in the future", measuredOn=measured.isoformat())
        elif age > max_age_days:
            row.update(status=FAILED, reason=f"stale after {max_age_days} days", measuredOn=measured.isoformat(), age_days=age)
        elif revision is not None and actual_revision != revision:
            row.update(status=FAILED, reason="source revision does not match release", measuredOn=measured.isoformat(),
                       expected_revision=revision, actual_revision=actual_revision)
        else:
            row.update(status=PASSED, measuredOn=measured.isoformat(), age_days=age,
                       revision=actual_revision, fingerprint=payload.get("fingerprint"))
        rows.append(row)
    status = combine(row["status"] for row in rows)
    return {
        "schema": SCHEMA,
        "status": status,
        "passed": status == PASSED,
        "max_age_days": max_age_days,
        "now": current.isoformat(),
        "required_revision": revision,
        "artifacts": rows,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--path", type=Path, action="append", default=[],
                        help="explicit artifact/index JSON (repeatable)")
    parser.add_argument("--max-age-days", type=int, default=DEFAULT_MAX_AGE_DAYS)
    parser.add_argument("--now", help="ISO timestamp for reproducible checks")
    parser.add_argument("--revision", help="require this source revision in every artifact")
    parser.add_argument("--output", type=Path, help="write the JSON report")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = check_freshness(
            args.root, max_age_days=args.max_age_days, now=args.now,
            revision=args.revision, paths=args.path or None,
        )
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"{report['status']}: {len(report['artifacts'])} benchmark artifacts")
        for row in report["artifacts"]:
            if row["status"] != PASSED:
                print(f"  {row['status']}: {row['path']}: {row.get('reason', '')}")
        return exit_code(report["status"])
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
