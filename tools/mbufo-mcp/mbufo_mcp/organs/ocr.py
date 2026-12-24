"""mbufo_ocr — OCR organ (PP-OCRv5 / GOT-OCR2)."""
from __future__ import annotations

from typing import Any

from ..context import CallContext
from ..validate import opt_str, reject_unknown, req_str
from ._base import ToolSpec, text_result

TOOL = ToolSpec(
    name="mbufo_ocr",
    capability="ocr",
    description=(
        "Extract text (and optional layout lines) from an image using a loaded "
        "NPU OCR model (PP-OCRv5 or GOT-OCR2). Accepts a local image file path, "
        "data: URL, or http(s) URL."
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
                "description": "Optional OCR instruction (used by VLM/GOT-OCR2 models).",
            },
        },
        "required": ["image_path"],
        "additionalProperties": False,
    },
    annotations={"readOnlyHint": True},
)


async def handle(ctx: CallContext) -> Any:
    reject_unknown(ctx.args, {"image_path", "prompt"})
    image_path = req_str(ctx.args, "image_path")
    prompt = opt_str(ctx.args, "prompt", "")
    body: dict[str, Any] = {
        "model": ctx.model_id,
        "image": image_path,
    }
    if prompt:
        body["prompt"] = prompt
    payload = await ctx.backend.ocr(body)
    structured = dict(payload) if isinstance(payload, dict) else {"raw": payload}
    structured["modelUsed"] = ctx.model_id
    text = str(structured.get("text") or "").strip()
    summary = text if text else f"(no text recognized by {ctx.model_id})"
    return text_result(summary, structured=structured)
