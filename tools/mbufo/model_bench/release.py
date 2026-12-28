"""Release/website benchmark JSON and deterministic SVG charts (G10).

Unlike the interactive matplotlib renderer, this path uses only the standard
library.  It reads retained model-bench artifacts, applies the freshness gate,
and writes a release manifest plus one SVG per measurable artifact.  Stale or
unknown artifacts are retained in the manifest but are not presented as fresh
release evidence.  ``--allow-stale`` can retain stale charts for investigation,
but never turns a failed freshness gate into a passing release.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

from mbufo.quality.freshness import check_freshness
from mbufo.quality.verdict import FAILED, INCONCLUSIVE, PASSED, combine, exit_code

from .config import BenchConfig, load_config

SCHEMA = "mbufo-release-benchmarks/1"
_NAME = re.compile(r"[^A-Za-z0-9_.-]+")


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _row_values(rows: dict[str, Any]) -> list[tuple[str, str, float]]:
    """Extract the first numeric measurement from each artifact row."""
    result = []
    for label, row in rows.items():
        if not isinstance(row, dict):
            continue
        for key in ("pp", "tg", "rate", "tok_s", "gib", "ready_s", "ms", "value"):
            value = _number(row.get(key))
            if value is not None:
                result.append((str(label), key, value))
                break
    return result


def _svg(title: str, values: list[tuple[str, str, float]]) -> str:
    width = max(480, 100 + 90 * len(values))
    height = 300
    left, bottom, top = 70, 55, 45
    chart_height = height - bottom - top
    maximum = max((value for _, _, value in values), default=1.0)
    maximum = maximum if maximum > 0 else 1.0
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fcfcfb"/>',
        f'<text x="20" y="25" font-family="sans-serif" font-size="16" fill="#0b0b0b">{html.escape(title)}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#52514e"/>',
        f'<line x1="{left}" y1="{height-bottom}" x2="{width-20}" y2="{height-bottom}" stroke="#52514e"/>',
        f'<text x="12" y="{top+5}" font-family="sans-serif" font-size="11" fill="#52514e">{maximum:.3g}</text>',
    ]
    slot = (width - left - 30) / max(1, len(values))
    bar_width = min(54, slot * 0.65)
    for index, (label, metric, value) in enumerate(values):
        x = left + slot * index + (slot - bar_width) / 2
        bar_height = chart_height * max(0.0, value) / maximum
        y = height - bottom - bar_height
        parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width:.2f}" height="{bar_height:.2f}" fill="#2a78d6"/>')
        parts.append(f'<text x="{x + bar_width/2:.2f}" y="{height-bottom+18}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#52514e">{html.escape(label)}</text>')
        parts.append(f'<text x="{x + bar_width/2:.2f}" y="{max(38, y-5):.2f}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#0b0b0b">{value:.3g} {html.escape(metric)}</text>')
    parts.append('</svg>')
    return "\n".join(parts) + "\n"


def _artifact_rows(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("artifactType") != "model-bench-table":
        return None
    if not isinstance(payload.get("rows"), dict):
        return None
    return payload


def collect(config: BenchConfig, *, tables: set[str] | None = None) -> list[tuple[Path, dict[str, Any]]]:
    result = []
    for path in sorted(config.artifacts_dir.glob("*.json")):
        payload = _artifact_rows(path)
        if payload is None:
            continue
        if tables and payload.get("table") not in tables and path.stem not in tables:
            continue
        result.append((path, payload))
    return result


def release_report(
    config: BenchConfig,
    *,
    now: dt.datetime | str | None = None,
    max_age_days: int = 30,
    revision: str | None = None,
    tables: set[str] | None = None,
    allow_stale: bool = False,
) -> dict[str, Any]:
    artifacts = collect(config, tables=tables)
    freshness = check_freshness(
        config.root, paths=[path.resolve() for path, _ in artifacts], now=now,
        max_age_days=max_age_days, revision=revision,
    )
    by_path = {row["path"]: row for row in freshness["artifacts"]}
    rows = []
    for path, payload in artifacts:
        state = by_path.get(str(path.resolve()), {})
        fresh = state.get("status") == PASSED
        stale = state.get("status") == FAILED and "stale" in str(state.get("reason", ""))
        rows.append({
            "path": str(path), "table": payload.get("table"), "target": payload.get("target"),
            "mode": payload.get("mode"), "measuredOn": payload.get("measuredOn"),
            "source": payload.get("source"), "fingerprint": payload.get("fingerprint"),
            "freshness": state.get("status", INCONCLUSIVE),
            # Unknown metadata is never release evidence.  --allow-stale can
            # retain stale charts for investigation, but cannot make them pass.
            "included": fresh or (allow_stale and stale),
            "values": _row_values(payload["rows"]),
        })
    # A selected artifact with stale, mismatched, or missing provenance keeps
    # the release non-passing even when another artifact is fresh.  This is
    # deliberately conservative: a release manifest must not hide a bad row.
    status = combine(row["freshness"] for row in rows)
    return {
        "schema": SCHEMA, "model": config.model, "category": config.category,
        "status": status, "passed": status == PASSED,
        "generatedAt": (
            now.isoformat() if isinstance(now, dt.datetime)
            else now if isinstance(now, str)
            else dt.datetime.now(dt.timezone.utc).isoformat()
        ),
        "freshness": freshness, "artifacts": rows,
    }


def write_release(
    config: BenchConfig,
    output: Path,
    *,
    now: dt.datetime | str | None = None,
    max_age_days: int = 30,
    revision: str | None = None,
    tables: set[str] | None = None,
    allow_stale: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    report = release_report(config, now=now, max_age_days=max_age_days, revision=revision,
                            tables=tables, allow_stale=allow_stale)
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "release-benchmarks.json"
    if manifest.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {manifest}; choose a new directory or --overwrite")

    # Plan every output before writing the first file.  Otherwise a collision
    # on a later SVG could leave a partially updated release directory.
    plan = []
    chart_names = set()
    for row in report["artifacts"]:
        if not row["included"] or not row["values"]:
            continue
        name = _NAME.sub(
            "_", f"{row.get('table')}-{row.get('target')}-{row.get('mode') or 'default'}"
        ) + ".svg"
        if name in chart_names:
            raise ValueError(f"duplicate release chart name: {name}")
        chart_names.add(name)
        path = output / name
        if path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite {path}; choose a new directory or --overwrite")
        plan.append((row, name, path, _svg(f"{config.model} · {row.get('table')}", row["values"])))

    for row, name, path, svg in plan:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(svg, encoding="utf-8")
        temporary.replace(path)
        row["chart"] = name
    report["charts"] = [name for _, name, _, _ in plan]
    temporary = manifest.with_suffix(manifest.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(manifest)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--table", action="append", default=[], help="table id (repeatable)")
    parser.add_argument("--max-age-days", type=int, default=30)
    parser.add_argument("--now", help="ISO timestamp for reproducible release output")
    parser.add_argument("--revision", help="required source revision")
    parser.add_argument("--allow-stale", action="store_true", help="explicitly include stale observations")
    parser.add_argument("--overwrite", action="store_true", help="allow replacing prior release output")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        root = args.root.resolve()
        config = load_config(root, args.model, args.config)
        tables = {item.strip() for value in args.table for item in value.split(",") if item.strip()}
        report = write_release(
            config, args.output, now=args.now, max_age_days=args.max_age_days,
            revision=args.revision, tables=tables or None, allow_stale=args.allow_stale,
            overwrite=args.overwrite,
        )
    except SystemExit as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"{report['status']}: {len(report['charts'])} charts -> {args.output}")
    return exit_code(report["status"])


if __name__ == "__main__":
    raise SystemExit(main())
