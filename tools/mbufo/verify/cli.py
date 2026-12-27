"""Command-line interface for MBufo live server verification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .checks import ALL_SUITES, GateReport, run_live_gate
from .client import LiveClient


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verify-live-gate",
        description=(
            "Run unified live verification (discovery, clean text/anti-garble, "
            "tools, prompt cache, vision, speculative draft counters, admin memory)."
        ),
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8741",
        help="Running MBufo server base URL (default: http://127.0.0.1:8741)",
    )
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help="Served model id (repeatable; defaults to all loaded models at /v1/models)",
    )
    parser.add_argument(
        "--suites",
        default="all",
        help=f"Comma-separated subset of {','.join(ALL_SUITES)} or 'all'",
    )
    parser.add_argument(
        "--expect-speculative",
        default="auto",
        help="Expected speculative mode (auto, off, mtp, dflash2, dspark)",
    )
    parser.add_argument(
        "--expect-vision",
        choices=("auto", "on", "off"),
        default="auto",
        help="Expected vision support (auto from metadata, on, or off)",
    )
    parser.add_argument("--timeout", type=int, default=180, help="Per-request HTTP timeout (s)")
    parser.add_argument("--max-tokens", type=int, default=1024, help="Max generation tokens per check")
    parser.add_argument(
        "--cache-words",
        type=int,
        default=1450,
        help="Shared prefix size in words for prompt-cache checks",
    )
    parser.add_argument(
        "--max-recompute-ratio",
        type=float,
        default=0.25,
        help="Maximum allowed (recomputed_tokens / prefix_tokens) ratio for cache reuse checks",
    )
    parser.add_argument("--server-log", type=Path, default=None, help="Optional server log path")
    parser.add_argument("--min-device-free-mib", type=int, default=None)
    parser.add_argument("--max-rss-mib", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None, help="Write JSON report to path")

    # Golden-loop mode: start an isolated server per golden engine and write
    # one JSON per engine. --out is then a directory, not a single file.
    parser.add_argument(
        "--golden-loop",
        action="store_true",
        help="Loop all golden engines, starting an isolated server per engine; --out becomes DIR",
    )
    parser.add_argument(
        "--engines-manifest",
        type=Path,
        default=None,
        help="Optional JSON manifest mapping engine id to model/mmproj/draft/speculative settings",
    )
    parser.add_argument(
        "--golden",
        type=Path,
        default=None,
        help="Golden engine list (default: tests/contracts/attention_golden.json)",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Model asset root for auto-discovery (default: ~/models)",
    )
    parser.add_argument(
        "--bin",
        type=Path,
        default=None,
        help="mbufo binary for golden-loop servers (default: build/release/mbufo)",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="Golden-loop engine id filter (repeatable)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Golden-loop only: print engines and serve commands without starting servers",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Golden-loop only: allow replacing existing per-engine JSON reports",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=240,
        help="Golden-loop per-engine server startup timeout (s)",
    )
    return parser


def _parse_suites(spec: str) -> tuple[str, ...]:
    if spec.strip().lower() == "all":
        return ALL_SUITES
    chosen = tuple(part.strip() for part in spec.split(",") if part.strip())
    unknown = [s for s in chosen if s not in ALL_SUITES]
    if unknown:
        raise ValueError(f"unknown suites {unknown!r}; expected {ALL_SUITES!r}")
    return chosen


def _print_report(report: GateReport) -> None:
    print(f"=== {report.model} ({report.url}) ===")
    for item in report.results:
        print(
            f"  [{item.status:4s}] {item.suite:9s} {item.name:24s} "
            f"{item.elapsed_s:5.2f}s  {item.detail}"
        )
    verdict = "PASS" if report.passed else "FAIL"
    print(
        f"--- SUMMARY {report.model}: {verdict} "
        f"(spec={report.speculative_mode}, vision={report.supports_images}, "
        f"draft_tokens={report.draft_tokens}, accepted={report.draft_tokens_accepted}) ---"
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.golden_loop:
        from . import loop

        return loop.run_from_args(args)
    try:
        suites = _parse_suites(args.suites)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    client = LiveClient(args.url, timeout=args.timeout)
    models = list(args.model)
    if not models:
        try:
            listing = client.models()
        except Exception as exc:
            print(f"error: cannot query {args.url}/v1/models: {exc}", file=sys.stderr)
            return 2
        models = [m["id"] for m in listing.get("data", []) if m.get("id")]
        if not models:
            print(f"error: no models loaded at {args.url}/v1/models", file=sys.stderr)
            return 2

    reports: list[GateReport] = []
    for model_id in models:
        report = run_live_gate(
            client=client,
            model=model_id,
            suites=suites,
            expect_speculative=args.expect_speculative,
            expect_vision=args.expect_vision,
            max_tokens=args.max_tokens,
            cache_words=args.cache_words,
            max_recompute_ratio=args.max_recompute_ratio,
            server_log=args.server_log,
            min_device_free_mib=args.min_device_free_mib,
            max_rss_mib=args.max_rss_mib,
        )
        _print_report(report)
        reports.append(report)

    if args.out is not None:
        payload = reports[0].to_dict() if len(reports) == 1 else {
            "url": args.url,
            "passed": all(r.passed for r in reports),
            "models": [r.to_dict() for r in reports],
        }
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0 if all(r.passed for r in reports) else 1
