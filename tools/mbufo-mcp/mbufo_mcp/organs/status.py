"""mbufo_status — organ self-awareness. Always listed, read-only.

Answers "what can I do right now" for the brain without letting it pick
model ids. Chat appears in loaded[] for state confirmation only and has
no call path (spec principle 7).
"""
from __future__ import annotations

from typing import Any

from ..config import CAPABILITIES
from ..context import CallContext
from ._base import ToolSpec, text_result

TOOL = ToolSpec(
    name="mbufo_status",
    capability=None,
    description=(
        "Query which organ capabilities are currently loaded and usable. "
        "Call this before any sensory task (image, transcription, speech) "
        "or when asked what you can do. Chat models listed here are "
        "state-only; you already are a chat model, do not call them."
    ),
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    annotations={"readOnlyHint": True, "openWorldHint": False},
)


async def handle(ctx: CallContext) -> Any:
    index = ctx.index
    settings = ctx.settings

    from .params import table_for

    capabilities: dict[str, Any] = {}
    for cap in CAPABILITIES:
        loaded = index.organs(cap)
        pinned = settings.mcp.selected_for(cap)
        selected_unloaded = bool(pinned) and all(m.model_id != pinned for m in loaded)
        chosen = next((m for m in loaded if m.model_id == pinned), loaded[0] if loaded else None)
        # Param table has rows for this capability AND the chosen card has
        # no admin organs entry -> running purely on layer-3 defaults.
        using_defaults = bool(
            chosen is not None
            and table_for(cap)
            and settings.mcp.organ_params(cap, chosen.model_id) is None
        )
        capabilities[cap] = {
            "ready": settings.mcp.enabled and bool(loaded),
            "loaded_count": len(loaded),
            "selected": chosen.model_id if chosen else "",
            "selected_unloaded": selected_unloaded,
            "pinned": pinned or None,
            "using_default_params": using_defaults,
        }

    payload: dict[str, Any] = {
        "mcp_enabled": settings.mcp.enabled,
        "stale": index.stale,
        "loaded": [m.public() for m in index.chat]
        + [m.public() for cap in CAPABILITIES for m in index.organs(cap)],
        "capabilities": capabilities,
        "video": {
            "available": settings.video_active,
            "reason": None if settings.video_active else "engine_not_ready",
        },
    }

    # Catalog gap view: what exists but is not loaded (read-only).
    try:
        catalog = await ctx.backend.admin_catalog(timeout=10.0)
        not_loaded: dict[str, list[str]] = {}
        loaded_ids = {m.model_id for ms in index.by_capability.values() for m in ms}
        loaded_ids |= {m.model_id for m in index.chat}
        for entry in catalog.get("models", []) if isinstance(catalog, dict) else []:
            if not isinstance(entry, dict):
                continue
            task = str(entry.get("task") or "")
            mid = str(entry.get("id") or "")
            if mid and mid not in loaded_ids and task != "chat":
                not_loaded.setdefault(task, []).append(mid)
        payload["available_not_loaded"] = not_loaded
    except Exception:
        payload["available_not_loaded"] = {}

    ready = [cap for cap, info in capabilities.items() if info["ready"]]
    summary = (
        f"MCP {'enabled' if settings.mcp.enabled else 'DISABLED'}; "
        f"ready organs: {', '.join(ready) if ready else 'none'}; "
        f"chat loaded (state only): {len(index.chat)}"
    )
    return text_result(summary, structured=payload)
