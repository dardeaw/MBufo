"""Organ handlers: one module per small-model capability.

Each handler exposes ``TOOL`` (schema + situational description) and
``async def handle(ctx) -> CallToolResult``. The dispatcher in server.py
routes tools/call here; adding a new organ = one file + one registry entry.
"""
from . import decide, embed, image, ocr, params, rerank, speak, status, transcribe, video, vision

ALL = (status, image, transcribe, speak, embed, rerank, decide, ocr, vision, video)

__all__ = ["ALL", "decide", "embed", "image", "ocr", "rerank", "speak", "status", "transcribe", "video", "vision"]
