"""Append-only QUALITY.md and JSONL evidence ledgers (G1/G3).

The Markdown writer only opens an existing card in append mode.  It never
rewrites a hand-written quality section, deletes a previous conclusion, or
replaces a report.  The JSONL copy is the machine-readable audit trail.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

from .verdict import INCONCLUSIVE, report_verdict, limitation_errors

SCHEMA = "mbufo-quality-ledger/1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def make_entry(
    payload: dict[str, Any],
    *,
    model: str | None = None,
    build: str | None = None,
    environment: dict[str, Any] | None = None,
    evidence: Path | None = None,
    recorded_at: dt.datetime | None = None,
    limitations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Create a stable entry; the timestamp is metadata, not part of its ID."""
    verdict = report_verdict(payload)
    nested = payload.get("report") if isinstance(payload.get("report"), dict) else {}
    model = model or payload.get("model") or payload.get("engine") or nested.get("model") or "unknown"
    build = build or payload.get("build") or payload.get("revision") or payload.get("binary")
    if isinstance(build, dict):
        build = build.get("revision") or build.get("id") or _json_text(build)
    environment = environment if environment is not None else payload.get("environment")
    if environment is None:
        environment = {}
    evidence_path = evidence
    if evidence_path is None and payload.get("evidence") and isinstance(payload["evidence"], str):
        candidate = Path(payload["evidence"])
        evidence_path = candidate if candidate.is_file() else None
    evidence_info: dict[str, Any] = {}
    if evidence_path is not None:
        evidence_info = {"path": str(evidence_path), "sha256": sha256_file(evidence_path)}
    identity = {
        "schema": SCHEMA, "model": model, "verdict": verdict,
        "build": build, "environment": environment,
        "command": payload.get("command"), "evidence": evidence_info,
        "report": payload.get("report", payload),
    }
    for item in limitations or []:
        problems = limitation_errors(item)
        if problems:
            raise ValueError("; ".join(problems))
    if limitations:
        identity["limitations"] = limitations
    entry_id = hashlib.sha256(_json_text(identity).encode("utf-8")).hexdigest()
    return {
        "schema": SCHEMA,
        "entry_id": entry_id,
        "recorded_at": (recorded_at or dt.datetime.now(dt.timezone.utc)).isoformat(),
        "model": model,
        "engine": payload.get("engine"),
        "verdict": verdict,
        "passed": verdict == "passed",
        "build": build,
        "environment": environment,
        "command": payload.get("command"),
        "evidence": evidence_info,
        "reason": payload.get("reason") or payload.get("error"),
        "report": payload.get("report", payload),
        "budget": payload.get("budget") or nested.get("budget"),
        "limitations": limitations or [],
    }


def _existing_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    ids = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("entry_id"):
                ids.add(str(row["entry_id"]))
    return ids


def append_jsonl(path: Path, entry: dict[str, Any]) -> bool:
    """Append one entry, returning False for an already recorded entry ID."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if entry["entry_id"] in _existing_ids(path):
        return False
    with path.open("a", encoding="utf-8") as stream:
        stream.write(_json_text(entry) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return True


def markdown_entry(entry: dict[str, Any]) -> str:
    """Render one new section without altering any earlier card content."""
    def cell(value: Any) -> str:
        if value is None:
            return "not recorded"
        if isinstance(value, (dict, list)):
            value = _json_text(value)
        return str(value).replace("|", "\\|").replace("\n", " ")

    evidence = entry.get("evidence") or {}
    evidence_text = evidence.get("path", "inline report") if isinstance(evidence, dict) else str(evidence)
    if isinstance(evidence, dict) and evidence.get("sha256"):
        evidence_text += f" (sha256 `{evidence['sha256']}`)"
    return (
        f"\n## MBufo verification · {cell(entry.get('model'))} · {entry['verdict']}\n\n"
        f"- Entry: `{entry['entry_id']}`  \n"
        f"- Recorded: {cell(entry.get('recorded_at'))}  \n"
        f"- Build: {cell(entry.get('build'))}  \n"
        f"- Environment: `{cell(entry.get('environment'))}`  \n"
        f"- Evidence: {cell(evidence_text)}  \n"
        f"- Conclusion: **{entry['verdict']}**; this entry is append-only and does not "
        "replace earlier observations.\n"
    ) + (
        f"- Budget: {entry['budget'].get('max_tokens')} output tokens, "
        f"{entry['budget'].get('timeout_s')} s per request.\n"
        if entry.get("budget") else ""
    ) + "".join(
        f"- Limitation ({cell(item['cause'])}): `{cell(item['suite'])}/{cell(item['check'])}`, "
        f"same behaviour in {cell(item['reference'])}. {cell(item['note'])}\n"
        for item in entry.get("limitations") or []
    )


def append_markdown(path: Path, entry: dict[str, Any]) -> bool:
    """Append a Markdown entry; never truncate or rewrite the quality card."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and entry["entry_id"] in path.read_text(encoding="utf-8"):
        return False
    with path.open("a", encoding="utf-8") as stream:
        stream.write(markdown_entry(entry))
        stream.flush()
        os.fsync(stream.fileno())
    return True


def append_report(
    payload: dict[str, Any],
    *,
    quality: Path | None = None,
    ledger: Path | None = None,
    evidence: Path | None = None,
    model: str | None = None,
    build: str | None = None,
    environment: dict[str, Any] | None = None,
    limitations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Append the same verdict to the requested card and/or JSONL ledger."""
    if quality is None and ledger is None:
        raise ValueError("at least one of --quality or --ledger is required")
    entry = make_entry(
        payload, model=model, build=build, environment=environment, evidence=evidence,
        limitations=limitations,
    )
    written = []
    if ledger is not None and append_jsonl(ledger, entry):
        written.append(str(ledger))
    if quality is not None and append_markdown(quality, entry):
        written.append(str(quality))
    entry["written"] = written
    return entry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True, help="verify/golden-loop JSON report")
    parser.add_argument("--quality", type=Path, help="QUALITY.md to append to")
    parser.add_argument("--ledger", type=Path, help="append-only JSONL ledger")
    parser.add_argument("--model", help="override the model/engine name")
    parser.add_argument("--build", help="pin the binary revision or fingerprint")
    parser.add_argument("--environment", help="JSON object describing the test environment")
    parser.add_argument("--limitations", type=Path,
                        help="JSON list of model/quantization limitations backed by llama.cpp")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        payload = json.loads(args.report.read_text(encoding="utf-8"))
        environment = json.loads(args.environment) if args.environment else None
        if environment is not None and not isinstance(environment, dict):
            raise ValueError("--environment must be a JSON object")
        limitations = (json.loads(args.limitations.read_text(encoding="utf-8"))
                       if args.limitations else None)
        entry = append_report(
            payload, quality=args.quality, ledger=args.ledger, evidence=args.report,
            model=args.model, build=args.build, environment=environment,
            limitations=limitations,
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"{entry['verdict']}: {entry['entry_id']} ({', '.join(entry['written']) or 'already recorded'})")
    return 0 if entry["verdict"] == "passed" else (1 if entry["verdict"] == "failed" else 2)


if __name__ == "__main__":
    raise SystemExit(main())
