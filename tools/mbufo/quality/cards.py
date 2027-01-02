"""Per-model verification cards driven by ``devlab.json`` (G7).

A card names asset *roles*, not machine-local weight paths.  The roles are
resolved by the existing model-bench configuration when a run is requested;
this keeps the repository free of fake `/home/...` weights and makes missing
assets explicitly inconclusive.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from ..verify.checks import ALL_SUITES
from .parity import PARITY_SUITES

SCHEMA = "mbufo-devlab/1"
DEFAULT_SUITES = ("discovery", "text", "tools", "cache", "vision", "draft", "admin")
DEFAULT_TIMING = {
    "method": "abba",
    "repeats": 2,
    "slowdown": 0.05,
    "noise_ms": 3,
    "checks": ["startup_ms", "prefill_ms", "decode_ms", "ttft_ms"],
}


def load_cards(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA or not isinstance(data.get("models"), list):
        raise ValueError(f"{path}: expected schema {SCHEMA} and a models list")
    cards = {}
    for row in data["models"]:
        if not isinstance(row, dict) or not row.get("id"):
            raise ValueError(f"{path}: every model needs an id")
        model = str(row["id"])
        if model in cards:
            raise ValueError(f"{path}: duplicate model {model}")
        row = dict(row)
        row.setdefault("category", "llm")
        row.setdefault("suites", list(DEFAULT_SUITES))
        row.setdefault("timing", dict(DEFAULT_TIMING))
        row.setdefault("assets", {})
        # Chat models run the live gate, the others verify_parity.py.
        known = ALL_SUITES if row["category"] == "llm" else PARITY_SUITES
        unknown = set(row["suites"]) - set(known)
        if unknown:
            raise ValueError(f"{path}: {model} has unknown suites {sorted(unknown)}")
        timing = row["timing"]
        if timing.get("method") != "abba" or int(timing.get("repeats", 0)) < 2:
            raise ValueError(f"{path}: {model} timing must use at least two A/B/B/A repeats")
        if float(timing.get("slowdown", -1)) <= 0 or float(timing.get("noise_ms", -1)) < 0:
            raise ValueError(f"{path}: {model} has invalid timing margins")
        if not row.get("benchmarks"):
            raise ValueError(f"{path}: {model} needs a benchmarks config")
        cards[model] = row
    return cards


def render_card(card: dict[str, Any], root: Path) -> str:
    """Render a reviewable card without touching the model's QUALITY.md."""
    model = card["id"]
    benchmarks = root / card["benchmarks"]
    lines = [
        f"# Verification card · {model}", "",
        f"- Category: `{card['category']}`",
        f"- Benchmark config: `{card['benchmarks']}`",
        f"- Quality card: `{card.get('quality', 'docs/models/' + model + '/QUALITY.md')}`",
        "- Asset roles are resolved from the benchmark config; no weight path is implied.",
        "", "## Assets", "",
    ]
    if not card["assets"]:
        lines.append("- None declared; the run must be inconclusive until assets are supplied.")
    for role, description in sorted(card["assets"].items()):
        lines.append(f"- `{role}`: {description}")
    lines += ["", "## Required live suites", "", "```text", *card["suites"], "```", "",
              "## Timing gate", "", "```json", json.dumps(card["timing"], indent=2), "```", "",
              "A skipped/missing asset or device is `inconclusive`, never `passed`.",
              "Timing requires the same pinned build comparison and an unchanged-main control;",
              "one slow observation is not a qualified regression.", ""]
    return "\n".join(lines)


def verification_manifest(
    card: dict[str, Any], root: Path, assets: dict[str, str]
) -> dict[str, Any]:
    """Translate a card plus explicit CLI assets into a golden-loop manifest."""
    config_path = root / card["benchmarks"]
    if not config_path.is_file():
        raise ValueError(f"missing benchmark config: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    declared = set(config.get("files", {}))
    unknown = set(assets) - declared
    if unknown:
        raise ValueError(f"assets not declared by {config_path}: {sorted(unknown)}")
    row: dict[str, Any] = {
        "id": card["id"], "suites": ",".join(card["suites"]),
        "context": int(card.get("context", 65536)),
        "sessions": int(card.get("sessions", 1)),
    }
    role_to_manifest = {"gguf": "model", "draft": "draft_model", "mtp": "draft_model",
                        "dspark": "draft_model", "mmproj": "mmproj"}
    for role, path in assets.items():
        if role not in role_to_manifest:
            raise ValueError(f"unsupported golden-loop asset role {role}")
        row[role_to_manifest[role]] = str(Path(path).resolve())
    mode = config.get("speculative", {}).get("mode", "off")
    if mode != "off":
        row["speculative"] = mode
        if not row.get("draft_model"):
            raise ValueError(f"{card['id']}: {mode} needs its draft asset")
    return {"engines": [row]}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devlab", type=Path, default=Path("devlab.json"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, help="write the rendered card here")
    parser.add_argument("--manifest", type=Path, help="also write a golden-loop manifest")
    parser.add_argument("--asset", action="append", default=[], metavar="ROLE=PATH",
                        help="explicit weight asset; repeat for each required role")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cards = load_cards(args.devlab)
        if args.model not in cards:
            raise ValueError(f"unknown model {args.model}; available: {sorted(cards)}")
        card = cards[args.model]
        root = args.root.resolve()
        text = render_card(card, root)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text, end="")
        if args.manifest:
            assets = dict(item.split("=", 1) for item in args.asset)
            manifest = verification_manifest(card, root, assets)
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
