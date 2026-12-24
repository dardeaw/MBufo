"""mbufo_generate_video — RESERVED, not registered while engine is unfinished.

Spec section 7 / 4.8. This module defines the future tool so the shape is
fixed, but ``enabled()`` stays False until ALL of these hold:
  1. video engine actually runs jobs,
  2. GET /v1/models lists capability=video,
  3. BOTH admin mcp.video_enabled AND env MBUFO_MCP_ENABLE_VIDEO are true.
"""
from __future__ import annotations

import asyncio
from typing import Any

from ..context import CallContext
from ..errors import CapabilityUnavailable, InvalidArgs
from ..validate import opt_str, reject_unknown, req_str
from ._base import ToolSpec, text_result

TOOL = ToolSpec(
    name="mbufo_generate_video",
    capability="video_generation",
    description=(
        "Generate a video from a prompt (async job, polled to completion). "
        "Reserved: unavailable until the video engine is finished."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "prompt": {"type": "string"},
            "size": {"type": "string", "description": "WIDTHxHEIGHT. Default 512x512."},
            "seconds": {"type": ["string", "number"], "description": "Duration in seconds (required)."},
            "preset": {"type": "string", "description": "fast | exact | aggressive | dev (optional)."},
            "seed": {"type": "integer", "minimum": 0},
        },
        "required": ["prompt", "seconds"],
        "additionalProperties": False,
    },
)

_POLL_INTERVAL_S = 5.0
_POLL_MAX_S = 1800.0


def enabled(ctx: CallContext) -> bool:
    return bool(ctx.settings.video_active)


async def handle(ctx: CallContext) -> Any:
    if not enabled(ctx):
        raise CapabilityUnavailable(
            "video engine is not finished yet",
            hint="this capability is reserved and intentionally not provided",
        )
    reject_unknown(ctx.args, {"prompt", "size", "seconds", "preset", "seed"})
    prompt = req_str(ctx.args, "prompt")
    seconds = ctx.args.get("seconds")
    if seconds is None or (isinstance(seconds, str) and not seconds):
        raise InvalidArgs("'seconds' is required")
    body: dict[str, Any] = {
        "model": "minimax-h3",
        "prompt": prompt,
        "size": opt_str(ctx.args, "size", "512x512") or "512x512",
        "seconds": str(seconds),
    }
    ext: dict[str, Any] = {}
    if "preset" in ctx.args:
        ext["preset"] = opt_str(ctx.args, "preset")
    if "seed" in ctx.args:
        ext["seed"] = ctx.args["seed"]
    if ext:
        body["mbufo"] = ext

    created = await ctx.backend.create_video(body)
    job_id = str(created.get("id") or "")
    if not job_id:
        raise InvalidArgs(f"backend did not return a job id: {created}")

    waited = 0.0
    snapshot: dict[str, Any] = created
    while waited < _POLL_MAX_S:
        snapshot = await ctx.backend.get_video(job_id)
        status = str(snapshot.get("status") or "")
        if status == "completed":
            break
        if status in ("failed", "cancelled"):
            raise InvalidArgs(f"video job {status}: {snapshot.get('error') or ''}")
        await asyncio.sleep(_POLL_INTERVAL_S)
        waited += _POLL_INTERVAL_S
    else:
        return text_result(
            f"Video job {job_id} still running after {_POLL_MAX_S:.0f}s; "
            "poll again later via a follow-up call.",
            structured={"job_id": job_id, "status": snapshot.get("status"), "progress": snapshot.get("progress")},
        )

    blob = await ctx.backend.video_content(job_id)
    fmt = str(snapshot.get("output_format") or "mp4")
    suffix = ".ppm" if fmt == "ppm" else ".mp4"
    path = ctx.require_temp().save_bytes("mbufo_video", blob, suffix)
    return text_result(
        f"Video ready: {path} (temporary, {len(blob)} bytes).",
        structured={
            "path": str(path),
            "job_id": job_id,
            "modelUsed": ctx.model_id,
            "bytes": len(blob),
            "tempNote": "temporary file; copy into workspace to keep",
        },
    )
