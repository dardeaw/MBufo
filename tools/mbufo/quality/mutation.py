"""Isolated source-mutation self-validation for quality tests (G6).

The harness copies a repository into two temporary directories, verifies that
the original test command passes, applies exactly one source replacement in the
mutant, and requires that command to fail.  It never edits the real checkout
and refuses commands that could push, merge, tag, or serve on production ports.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from .verdict import FAILED, INCONCLUSIVE, PASSED, exit_code

SCHEMA = "mbufo-mutation-test/1"
_FORBIDDEN = ("git push", "git merge", "git tag", "gh pr merge", "8741", "8742", "mbufo serve")
_IGNORE = shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "build", "result", ".venv")


def _safe_command(command: list[str]) -> None:
    text = " ".join(command).lower()
    if any(marker in text for marker in _FORBIDDEN):
        raise ValueError(f"refusing potentially unsafe mutation command: {command}")


def _copy_repo(source: Path, destination: Path) -> None:
    shutil.copytree(source, destination, ignore=_IGNORE)


def _run(command: list[str], repo: Path, timeout: float) -> dict[str, Any]:
    _safe_command(command)
    actual = [part.format(repo=repo) for part in command]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(repo / "tools") + (
        os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""
    )
    try:
        completed = subprocess.run(
            actual, cwd=repo, env=environment, capture_output=True, text=True, timeout=timeout,
        )
        return {"returncode": completed.returncode, "stdout": completed.stdout[-4000:],
                "stderr": completed.stderr[-4000:]}
    except subprocess.TimeoutExpired as error:
        return {"returncode": None, "timeout": True,
                "stdout": (error.stdout or b"").decode(errors="replace")[-4000:]
                if isinstance(error.stdout, bytes) else (error.stdout or "")[-4000:],
                "stderr": (error.stderr or b"").decode(errors="replace")[-4000:]
                if isinstance(error.stderr, bytes) else (error.stderr or "")[-4000:]}


def run_mutation(
    repo: Path,
    target: str,
    old: str,
    new: str,
    command: list[str],
    *,
    timeout: float = 120,
) -> dict[str, Any]:
    """Run original and mutant in isolation; return a mutation-test verdict."""
    repo = repo.resolve()
    if not repo.is_dir():
        raise ValueError(f"repository does not exist: {repo}")
    if not old or old == new:
        raise ValueError("mutation needs non-empty, different old/new text")
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    _safe_command(command)
    report: dict[str, Any] = {
        "schema": SCHEMA, "status": INCONCLUSIVE, "passed": False,
        "target": target, "command": command,
    }
    with tempfile.TemporaryDirectory(prefix="mbufo-mutation-") as temporary:
        root = Path(temporary)
        original, mutant = root / "original", root / "mutant"
        _copy_repo(repo, original)
        _copy_repo(repo, mutant)
        target_original = original / target
        target_mutant = mutant / target
        if not target_original.is_file() or not target_mutant.is_file():
            report.update(status=FAILED, reason=f"target not found: {target}")
            return report
        original_text = target_original.read_text(encoding="utf-8")
        if original_text.count(old) != 1:
            report.update(status=FAILED, reason="mutation old text must occur exactly once")
            return report
        target_mutant.write_text(original_text.replace(old, new, 1), encoding="utf-8")
        before = _run(command, original, timeout)
        report["original"] = before
        if before.get("timeout"):
            report.update(status=INCONCLUSIVE, reason="original test command timed out; mutation is invalid")
            return report
        if before["returncode"] != 0:
            report.update(status=FAILED, reason="original test command does not pass; mutation is invalid")
            return report
        after = _run(command, mutant, timeout)
        report["mutant"] = after
        if after["returncode"] == 0:
            report.update(status=FAILED, reason="mutant survived; the test does not detect this change")
        elif after.get("timeout"):
            report.update(status=INCONCLUSIVE, reason="mutant timed out; failure was not proven")
        else:
            report.update(status=PASSED, passed=True, reason="mutant was killed by the test command")
    report["recorded_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--target", required=True, help="repository-relative source file")
    parser.add_argument("--old", required=True, help="exact source text to replace")
    parser.add_argument("--new", required=True, help="intentional mutant text")
    parser.add_argument("--test", required=True,
                        help="test command; use {repo} for the isolated checkout placeholder")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        command = shlex.split(args.test)
        if not command:
            raise ValueError("empty test command")
        report = run_mutation(args.repo, args.target, args.old, args.new, command, timeout=args.timeout)
    except (OSError, ValueError) as error:
        report = {"schema": SCHEMA, "status": FAILED, "passed": False, "reason": str(error)}
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except OSError as error:
        print(f"error: cannot write {args.out}: {error}", file=sys.stderr)
        return 1
    print(f"{report['status']}: {report.get('reason', '')} -> {args.out}")
    return exit_code(report["status"])


if __name__ == "__main__":
    raise SystemExit(main())
