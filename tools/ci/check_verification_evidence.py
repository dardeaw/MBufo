#!/usr/bin/env python3
"""Enforce PR verification evidence without changing workflow files.

The OOP contracts workflow already runs tools/ci/check-docs.py.  That script
calls this module for pull_request events.  The gate uses the PR event's base
and head SHAs, so it evaluates the actual PR head rather than a mutable branch.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mbufo.quality.verdict import has_no_draft_model, uncovered_failures  # noqa: E402

FIELD_LABELS = (
    "Binary SHA-256",
    "Raw JSON evidence path",
    "Verdict",
    "Required suites SKIP",
    "Minimal repro / regression evidence",
)
HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")
NA = re.compile(r"^N/A(?:\b|\()", re.IGNORECASE)
SOURCE_PREFIXES = ("src/models/", "src/cli/serve/")
ACCEPTED_VERDICTS = ("passed", "model-limited")


def is_na(value: str | None) -> bool:
    return value is None or bool(NA.match(value.strip()))


def parse_pr_fields(body: str) -> dict[str, str | None]:
    fields: dict[str, str | None] = {}
    for label in FIELD_LABELS:
        match = re.search(
            rf"(?im)^\s*[-*]\s*{re.escape(label)}\s*:\s*(.*?)\s*$",
            body or "",
        )
        if not match:
            fields[label] = None
        else:
            value = match.group(1).strip().strip("`").strip()
            fields[label] = value or None
    return fields


def validate_pr_fields(body: str, evidence_required: bool) -> tuple[dict[str, str | None], list[str]]:
    fields = parse_pr_fields(body)
    errors: list[str] = []
    for label in FIELD_LABELS:
        if fields[label] is None:
            errors.append(f"missing PR field: {label}")

    binary = fields["Binary SHA-256"]
    raw = fields["Raw JSON evidence path"]
    verdict = fields["Verdict"]
    skip = fields["Required suites SKIP"]
    repro = fields["Minimal repro / regression evidence"]

    if binary and not is_na(binary) and not HEX64.fullmatch(binary):
        errors.append("Binary SHA-256 must be 64 hexadecimal characters or N/A")
    if raw and not is_na(raw) and not raw.lower().endswith(".json"):
        errors.append("Raw JSON evidence path must end in .json or be N/A")
    if verdict and not is_na(verdict) and verdict.lower() not in ACCEPTED_VERDICTS:
        errors.append("Verdict must be passed, model-limited or N/A")
    if skip and not is_na(skip) and skip.lower() not in {"none", "no", "0"}:
        for item in skip.split(";"):
            if ":" not in item or not item.split(":", 1)[1].strip():
                errors.append(f"Required suites SKIP entry needs a reason: {item.strip()}")

    if evidence_required:
        if not binary or not HEX64.fullmatch(binary):
            errors.append("evidence required: Binary SHA-256 is missing or invalid")
        if not raw or is_na(raw) or not raw.lower().endswith(".json"):
            errors.append("evidence required: Raw JSON evidence path is missing or invalid")
        if not verdict or is_na(verdict) or verdict.lower() not in ACCEPTED_VERDICTS:
            errors.append("evidence required: Verdict must be passed or model-limited")
        if not skip or is_na(skip):
            errors.append("evidence required: Required suites SKIP must be declared")
        if not repro or is_na(repro) or repro.upper() in {"TODO", "TBD"}:
            errors.append("evidence required: minimal repro/regression evidence is missing")
    return fields, errors


def safe_repo_path(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    path = PurePosixPath(value)
    return not path.is_absolute() and ".." not in path.parts and value not in {".", ""}


def accepted_row(row: dict[str, Any], raw_path: str | None) -> bool:
    """A ledger row for this evidence that passed, or failed only for model reasons."""
    evidence = row.get("evidence")
    if not isinstance(evidence, dict) or evidence.get("path") != raw_path:
        return False
    if row.get("verdict") == "passed":
        return True
    results = (row.get("report") or {}).get("results")
    return (
        row.get("verdict") == "failed"
        and isinstance(results, list) and bool(results)
        and all(isinstance(result, dict) for result in results)
        and bool(row.get("limitations"))
        and not uncovered_failures(results, row["limitations"], has_no_draft_model(row))
    )


def validate_limited_change(
    fields: dict[str, str | None],
    changed_files: list[str],
    read_head_file: Callable[[str], str | None],
) -> list[str]:
    """A model-limited verdict must be backed by a ledger row in this PR."""
    raw_path = fields["Raw JSON evidence path"]
    for path in changed_files:
        if not (path.startswith("docs/models/") and path.endswith(".jsonl")):
            continue
        for line in (read_head_file(path) or "").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("limitations") and accepted_row(row, raw_path):
                return []
    return ["model-limited needs a ledger row in this PR whose failures are all covered"]


def validate_new_model(
    model_id: str,
    entry: Any,
    fields: dict[str, str | None],
    read_head_file: Callable[[str], str | None],
) -> list[str]:
    if not isinstance(entry, dict):
        return [f"new engine missing devlab.json entry: {model_id}"]
    errors: list[str] = []
    for key in ("manifest", "quality", "ledger", "suites"):
        if key not in entry:
            errors.append(f"new engine {model_id}: devlab.json missing {key}")
    if errors:
        return errors

    manifest = entry["manifest"]
    quality = entry["quality"]
    ledger = entry["ledger"]
    for label, value in (("manifest", manifest), ("quality", quality), ("ledger", ledger)):
        if not safe_repo_path(value):
            errors.append(f"new engine {model_id}: invalid {label} path")
    if (
        not isinstance(entry["suites"], list)
        or not entry["suites"]
        or not all(isinstance(suite, str) and suite for suite in entry["suites"])
    ):
        errors.append(f"new engine {model_id}: suites must be a non-empty list of strings")
        return errors
    if isinstance(quality, str) and PurePosixPath(quality).name != "QUALITY.md":
        errors.append(f"new engine {model_id}: quality must be QUALITY.md")
    if isinstance(ledger, str) and not ledger.endswith(".jsonl"):
        errors.append(f"new engine {model_id}: ledger must be .jsonl")
    if errors:
        return errors

    manifest_text = read_head_file(manifest)
    if manifest_text is None:
        errors.append(f"new engine {model_id}: missing manifest {manifest}")
    else:
        try:
            manifest_data = json.loads(manifest_text)
            if not isinstance(manifest_data, dict) or not manifest_data.get("engines"):
                errors.append(f"new engine {model_id}: manifest has no engines")
        except (TypeError, json.JSONDecodeError) as error:
            errors.append(f"new engine {model_id}: invalid manifest JSON: {error}")

    quality_text = read_head_file(quality)
    if quality_text is None or not quality_text.strip():
        errors.append(f"new engine {model_id}: missing or empty QUALITY.md")

    ledger_text = read_head_file(ledger)
    if ledger_text is None:
        errors.append(f"new engine {model_id}: missing ledger {ledger}")
        return errors

    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(ledger_text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            errors.append(f"new engine {model_id}: invalid JSONL line {line_number}: {error}")
            continue
        if isinstance(row, dict):
            rows.append(row)
        else:
            errors.append(f"new engine {model_id}: JSONL line {line_number} is not an object")

    raw_path = fields["Raw JSON evidence path"]
    candidates = [
        row for row in rows if accepted_row(row, raw_path)
    ]
    if not candidates:
        errors.append(f"new engine {model_id}: no passed ledger entry matches the PR raw JSON path")
        return errors

    row = candidates[0]
    if not row.get("entry_id"):
        errors.append(f"new engine {model_id}: ledger entry has no entry_id")
    evidence = row.get("evidence") or {}
    if not HEX64.fullmatch(str(evidence.get("sha256", ""))):
        errors.append(f"new engine {model_id}: ledger evidence sha256 is missing or invalid")

    report = row.get("report") or {}
    results = report.get("results")
    if not isinstance(results, list) or not results:
        errors.append(f"new engine {model_id}: ledger report has no results")
        return errors
    if any(not isinstance(result, dict) for result in results):
        errors.append(f"new engine {model_id}: ledger report contains a non-object result")
        return errors

    required_suites = entry["suites"]
    # Suites whose only failures are accepted limitations still count as run.
    open_failures = set(uncovered_failures(
        results, row.get("limitations"), has_no_draft_model(row)))
    passed_suites = {
        result.get("suite") for result in results
        if result.get("status") == "PASS" or not any(
            item.startswith(f"{result.get('suite')}/") for item in open_failures)
    }
    missing_suites = [suite for suite in required_suites if suite not in passed_suites]
    if missing_suites:
        errors.append(f"new engine {model_id}: required suites not passed: {', '.join(missing_suites)}")
    for failure in sorted(open_failures):
        if failure.split("/", 1)[0] in required_suites:
            errors.append(f"new engine {model_id}: required check not passed: {failure}")
    return errors


def evaluate_pr(
    body: str,
    changed_files: list[str],
    head_devlab: dict[str, Any],
    new_model_ids: set[str],
    read_head_file: Callable[[str], str | None],
) -> list[str]:
    evidence_required = bool(new_model_ids) or any(
        path.startswith(SOURCE_PREFIXES) for path in changed_files
    )
    fields, errors = validate_pr_fields(body, evidence_required)
    models = head_devlab.get("models", []) if isinstance(head_devlab, dict) else []
    by_id = {
        model.get("id"): model for model in models
        if isinstance(model, dict) and isinstance(model.get("id"), str)
    } if isinstance(models, list) else {}
    for model_id in sorted(new_model_ids):
        errors.extend(validate_new_model(model_id, by_id.get(model_id), fields, read_head_file))
    if (fields["Verdict"] or "").lower() == "model-limited" and not new_model_ids:
        errors.extend(validate_limited_change(fields, changed_files, read_head_file))
    return errors


def git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    return subprocess.run(
        ["git", *args], cwd=root, env=env, text=True,
        capture_output=True, errors="replace", check=check,
    )


def git_text(root: Path, *args: str) -> str | None:
    result = git(root, *args, check=False)
    return result.stdout if result.returncode == 0 else None


def commit_exists(root: Path, sha: str) -> bool:
    return git(root, "cat-file", "-e", f"{sha}^{{commit}}", check=False).returncode == 0


def ensure_commit(root: Path, sha: str, ref: str) -> None:
    if commit_exists(root, sha):
        return
    errors: list[str] = []
    for target in (sha, ref):
        result = git(root, "fetch", "--no-tags", "origin", target, check=False)
        if commit_exists(root, sha):
            return
        errors.append(result.stderr.strip())
    raise RuntimeError(f"cannot fetch commit {sha}: {' | '.join(errors)}")


def read_devlab(root: Path, sha: str) -> dict[str, Any]:
    text = git_text(root, "show", f"{sha}:devlab.json")
    if text is None:
        return {"models": []}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid devlab.json at {sha}: {error}") from error
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise ValueError(f"devlab.json at {sha} has no models list")
    return data


def model_ids(devlab: dict[str, Any]) -> set[str]:
    return {
        model["id"] for model in devlab.get("models", [])
        if isinstance(model, dict) and isinstance(model.get("id"), str)
    }


def list_model_dirs(root: Path, sha: str) -> set[str]:
    result = git(root, "ls-tree", "-d", "--name-only", f"{sha}:docs/models", check=False)
    if result.returncode != 0:
        return set()
    return {line for line in result.stdout.splitlines() if line}


def event_pr() -> dict[str, Any] | None:
    if os.environ.get("GITHUB_EVENT_NAME") != "pull_request":
        return None
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if not event_path:
        raise RuntimeError("GITHUB_EVENT_PATH is missing for pull_request event")
    event = json.loads(Path(event_path).read_text(encoding="utf-8"))
    pr = event.get("pull_request")
    if not isinstance(pr, dict):
        raise RuntimeError("pull_request event has no pull_request object")
    return pr


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        pr = event_pr()
        if pr is None:
            print("verification evidence gate: not a pull_request event; skipped")
            return 0
        base_sha = pr["base"]["sha"]
        head_sha = pr["head"]["sha"]
        ensure_commit(root, base_sha, f"refs/heads/{pr['base']['ref']}")
        ensure_commit(root, head_sha, f"refs/pull/{pr['number']}/head")
        merge_base = git(root, "merge-base", base_sha, head_sha).stdout.strip()
        changed_files = git(root, "diff", "--name-only", merge_base, head_sha).stdout.splitlines()
        base_devlab = read_devlab(root, base_sha)
        head_devlab = read_devlab(root, head_sha)
        new_model_ids = model_ids(head_devlab) - model_ids(base_devlab)
        new_model_ids |= list_model_dirs(root, head_sha) - list_model_dirs(root, base_sha)
        errors = evaluate_pr(
            pr.get("body") or "", changed_files, head_devlab, new_model_ids,
            lambda path: git_text(root, "show", f"{head_sha}:{path}"),
        )
        if errors:
            print("verification evidence gate: FAILED", file=sys.stderr)
            for error in errors:
                print(f"  - {error}", file=sys.stderr)
            return 1
        print(
            f"verification evidence gate: PASSED ({len(changed_files)} changed files, "
            f"{len(new_model_ids)} new engines)"
        )
        return 0
    except (
        KeyError, OSError, RuntimeError, ValueError, TypeError,
        json.JSONDecodeError, subprocess.CalledProcessError,
    ) as error:
        print(f"verification evidence gate: ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
