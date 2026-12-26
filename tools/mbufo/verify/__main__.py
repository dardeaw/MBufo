"""Module entrypoint: python3 -m mbufo.verify."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
