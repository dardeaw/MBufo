#!/usr/bin/env python3
"""Run a reference comparison (see docs/QUALITY_METHOD.md)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mbufo.quality.parity import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
