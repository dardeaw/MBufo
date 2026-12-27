#!/usr/bin/env python3
"""Run MBufo's G1–G10 quality tools without manual PYTHONPATH setup."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mbufo.quality.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
