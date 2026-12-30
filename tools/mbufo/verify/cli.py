"""Command-line interface for MBufo live server verification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

from mbufo.quality.verdict import FAILED, INCONCLUSIVE, PASSED, exit_code as verdict_exit_code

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
        default=None,
        help="Isolated loopback server base URL (required; 8741/8742 are forbidden)",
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
    parser.add_argument("--timeout", type=int, default=900, help="Per-request HTTP timeout (s)")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Max generation tokens per check")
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
    parser.add_argument("--quality", type=Path, default=None,
                        help="Append verdicts to this QUALITY.md (golden-loop appends each engine)")
    parser.add_argument("--ledger", type=Path, default=None,
                        help="Append verdicts to this JSONL ledger")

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


def _validate_isolated_url(value: str | None) -> None:
    """Only an explicit loopback test server is safe for live verification."""
    if not value:
        raise ValueError("--url is required for single-server verification")
    try:
        parsed = urlparse(value)
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        raise ValueError(f"invalid --url: {exc}") from exc
    if parsed.scheme not in ("http", "https") or parsed.hostname not in (
        "127.0.0.1", "localhost", "::1",
    ):
        raise ValueError("--url must use http(s) on an isolated loopback host")
    if port in (8741, 8742):
        raise ValueError("production/MCP ports 8741 and 8742 are forbidden")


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
    verdict = report.status.upper()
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
        _validate_isolated_url(args.url)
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

    status = reports[0].status if len(reports) == 1 else (
        FAILED if any(r.status == FAILED for r in reports)
        else INCONCLUSIVE if any(r.status == INCONCLUSIVE for r in reports) else PASSED
    )
    if args.out is not None:
        payload = reports[0].to_dict() if len(reports) == 1 else {
            "url": args.url,
            "status": status,
            "verdict": status,
            "passed": status == PASSED,
            "models": [r.to_dict() for r in reports],
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.quality is not None or args.ledger is not None:
        from mbufo.quality.ledger import append_report
        for report in reports:
            append_report(
                report.to_dict(), quality=args.quality, ledger=args.ledger,
                evidence=args.out if len(reports) == 1 else None,
                model=report.model,
            )
    return verdict_exit_code(status)
