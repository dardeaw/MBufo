#!/usr/bin/env python3
"""Run MBufo's unified live-server verification gate (tools/mbufo/verify)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mbufo.verify.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
