#!/usr/bin/env python3
"""Run MBufo's golden-loop verification (tools/mbufo/verify).

Defaults to --golden-loop: every golden engine gets an isolated server and one
--out DIR/<engine>.json report. Use --dry-run to inspect the engine list first.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mbufo.verify.cli import main

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--golden-loop" not in argv:
        argv.insert(0, "--golden-loop")
    raise SystemExit(main(argv))
