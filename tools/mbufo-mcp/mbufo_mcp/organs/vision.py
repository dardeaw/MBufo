"""mbufo_vision — Vision organ (InternVL2.5-1B / Qwen3-VL-2B)."""
from __future__ import annotations

from typing import Any

from ..context import CallContext
from ..validate import opt_int, opt_str, reject_unknown, req_str
from ._base import ToolSpec, text_result

TOOL = ToolSpec(
    name="mbufo_vision",
    capability="vision",
    description=(
        "Analyze or answer questions about an image using a loaded NPU vision "
        "language model (InternVL2.5-1B or Qwen3-VL-2B)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "image_path": {
                "type": "string",
                "description": "Local image path, data: URL, or http(s) URL (required).",
            },
            "prompt": {
                "type": "string",
                "description": "Question or instruction about the image.",
            },
            "max_tokens": {
                "type": "integer",
                "minimum": 1,
                "maximum": 1536,
                "description": "Max tokens to generate (default 512).",
            },
        },
        "required": ["image_path"],
        "additionalProperties": False,
    },
    annotations={"readOnlyHint": True},
)


async def handle(ctx: CallContext) -> Any:
    reject_unknown(ctx.args, {"image_path", "prompt", "max_tokens"})
    image_path = req_str(ctx.args, "image_path")
    prompt = opt_str(ctx.args, "prompt", "Describe this image in detail.")
    default_max = int(ctx.param("max_tokens", 512) or 512)
    max_tokens = opt_int(ctx.args, "max_tokens", default_max, lo=1, hi=1536)

    payload = await ctx.backend.vision({
        "model": ctx.model_id,
        "image": image_path,
        "prompt": prompt,
        "max_tokens": max_tokens,
    })
    structured = dict(payload) if isinstance(payload, dict) else {"raw": payload}
    structured["modelUsed"] = ctx.model_id
    text = str(structured.get("text") or "").strip()
    return text_result(text or f"(empty response from {ctx.model_id})", structured=structured)
