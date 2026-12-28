#!/usr/bin/env python3
"""Update marked multi-stream throughput tables in-place from a JSON SSOT."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

MARKER_RE = re.compile(
    r"(<!-- bench:conc-throughput -->\n)(.*?)(<!-- /bench -->)", re.DOTALL
)


def render_table(data: dict) -> str:
    cols = data["columns"]
    header = "| Clients | " + " | ".join(cols) + " |"
    sep = "|---:|" + "---:|" * len(cols)
    lines = [header, sep]
    for clients in sorted(data["rows"], key=lambda k: int(k)):
        vals = [f"{v:.1f}" for v in data["rows"][clients]]
        lines.append(f"| **{clients}** | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def sync_file(path: Path, table_md: str, check: bool) -> bool:
    text = path.read_text(encoding="utf-8")
    m = MARKER_RE.search(text)
    if m is None:
        raise SystemExit(f"Missing <!-- bench:conc-throughput --> marker in {path}")
    updated = text[: m.start(2)] + table_md + text[m.end(2) :]
    if updated == text:
        print(f"[sync-conc] UP-TO-DATE: {path}")
        return True
    if check:
        print(f"[sync-conc] DRIFT: {path} differs from JSON SSOT")
        return False
    path.write_text(updated, encoding="utf-8")
    print(f"[sync-conc] UPDATED: {path}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--json",
        type=Path,
        default=Path("docs/benchmarks/concurrent_throughput.json"),
    )
    ap.add_argument("--readme", type=Path, default=Path("README.md"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    data = json.loads(args.json.read_text(encoding="utf-8"))
    table_md = render_table(data)
    ok = sync_file(args.readme, table_md, args.check)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
