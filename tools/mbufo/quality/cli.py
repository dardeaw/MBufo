"""Unified command line for the G1–G10 quality tools."""
from __future__ import annotations

import argparse

from . import cards, freshness, ledger, mutation, oracle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mbufo-quality", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ledger", help="append a verify JSON report to QUALITY.md/JSONL")
    # The individual modules own their options; this parser is completed by
    # _dispatch so ``quality.py ledger --help`` retains the full interface.
    sub.add_parser("card", help="render/validate a devlab verification card")
    sub.add_parser("freshness", help="check benchmark freshness")
    sub.add_parser("oracle", help="run the independent GGUF logits oracle")
    sub.add_parser("mutation", help="run an isolated source mutation test")
    sub.add_parser("release", help="generate fresh release JSON and SVG charts")
    return parser


def main(argv: list[str] | None = None) -> int:
    # argparse's subparser help is intentionally delegated to each module.  A
    # first token is sufficient here; each module remains directly usable too.
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        build_parser().print_help()
        return 0
    commands = {"ledger", "card", "freshness", "oracle", "mutation", "release"}
    if not args or args[0] not in commands:
        build_parser().print_help()
        return 2
    if args[0] == "release":
        from ..model_bench import release
        return release.main(args[1:])
    module = {"ledger": ledger, "card": cards, "freshness": freshness,
              "oracle": oracle, "mutation": mutation}[args[0]]
    return module.main(args[1:])


if __name__ == "__main__":
    raise SystemExit(main())
