#!/usr/bin/env python3
"""Entry point: python run_server.py [--http --host 0.0.0.0 --port 8742]."""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mbufo_mcp.server import serve, serve_http  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="mbufo-mcp server")
    ap.add_argument("--http", action="store_true", help="Serve Streamable HTTP on /mcp")
    ap.add_argument("--host", default="0.0.0.0", help="HTTP bind host (default 0.0.0.0)")
    ap.add_argument("--port", type=int, default=None, help="HTTP bind port (default from config: 8742)")
    args = ap.parse_args()
    if args.http:
        asyncio.run(serve_http(host=args.host, port=args.port))
    else:
        asyncio.run(serve())
