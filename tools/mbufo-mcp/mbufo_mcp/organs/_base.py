"""Shared helpers for organ handlers: result builders + tool spec type."""
from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp.types import CallToolResult, ImageContent, TextContent

from ..errors import ToolError


@dataclass(frozen=True)
class ToolSpec:
    name: str
    capability: str | None  # None => always listed (status)
    description: str
    input_schema: dict[str, Any]
    annotations: dict[str, Any] | None = None


def text_result(text: str, *, structured: dict[str, Any] | None = None) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structured_content=structured,
    )


def error_result(exc: ToolError) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=exc.render())],
        is_error=True,
    )


def media_result(
    *,
    summary: str,
    structured: dict[str, Any],
    image_path: Path | None = None,
    image_paths: list[Path] | None = None,
    audio_path: Path | None = None,
) -> CallToolResult:
    """Build media tool result with text summary (+ image blocks for UI display).

    Images are attached as ImageContent blocks so clients like dsh-web persist
    and render them directly in the chat UI without exposing local /tmp files.
    Audio remains path-only in summary/structured (clients reject audio blocks).
    """
    del audio_path  # path already in summary/structured
    blocks: list[TextContent | ImageContent] = [TextContent(type="text", text=summary)]
    imgs = list(image_paths) if image_paths else ([image_path] if image_path else [])
    for p in imgs:
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        suffix = p.suffix.lower()
        mime = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif": "image/gif",
        }.get(suffix, "image/png")
        b64 = base64.b64encode(raw).decode("ascii")
        blocks.append(ImageContent(type="image", data=b64, mimeType=mime))
    return CallToolResult(
        content=blocks,
        structured_content=structured,
    )
