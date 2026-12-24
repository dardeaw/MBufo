"""mbufo_image — vision organ (generation + edits)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..context import CallContext
from ..errors import InvalidArgs
from ..media import read_input_file
from ..validate import opt_int, opt_str, reject_unknown, req_str
from ._base import ToolSpec, media_result

TOOL = ToolSpec(
    name="mbufo_image",
    capability="image_generation",
    description=(
        "Generate or edit an image when the user asks for a picture. "
        "You have no image-generation circuit of your own. Give a prompt "
        "and optional size; for edits also give local image path(s). "
        "Returns the image block directly so the UI displays it inline, plus a "
        "temporary local path (for chaining into vision/OCR tools). Do not write "
        "raw /tmp paths inside Markdown ![]() image tags (browsers cannot load them)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "prompt": {"type": "string", "description": "Image description (required)."},
            "size": {"type": "string", "description": "WIDTHxHEIGHT or 'auto'. Default auto."},
            "n": {"type": "integer", "minimum": 1, "maximum": 10, "description": "Number of images. Default 1."},
            "image_paths": {
                "type": "array", "items": {"type": "string"},
                "description": "Local image file path(s) for edit mode. Omit for pure generation.",
            },
        },
        "required": ["prompt"],
        "additionalProperties": False,
    },
)


def _image_paths(args: dict[str, Any]) -> list[Path]:
    raw = args.get("image_paths")
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list) or not raw or not all(isinstance(x, str) and x for x in raw):
        raise InvalidArgs("'image_paths' must be a non-empty string or array of paths")
    paths = []
    for item in raw:
        data = read_input_file(item, label="image file")
        suffix = Path(item).suffix.lower() or ".png"
        paths.append((Path(item), data, suffix))
    return paths  # type: ignore[return-value]


async def handle(ctx: CallContext) -> Any:
    args = ctx.args
    # Layer-2 knobs (steps/guidance/quality/seed...) are admin-set per card
    # (organs/params.py); the LLM passing them here is rejected on purpose.
    reject_unknown(args, {"prompt", "size", "n", "image_paths"})
    prompt = req_str(args, "prompt")
    raw_size = opt_str(args, "size", "").strip()
    card_size = ctx.param("size")
    eff_size = raw_size if (raw_size and raw_size.lower() != "auto") else (card_size or raw_size or "auto")
    body: dict[str, Any] = {
        "model": ctx.model_id,
        "prompt": prompt,
        "size": eff_size,
        "response_format": "b64_json",
        "output_format": "png",
    }
    body["n"] = opt_int(args, "n", 1, lo=1, hi=10)
    # Layer-2 (admin): steps/guidance_scale/negative_prompt/quality/seed.
    for key in ("steps", "guidance_scale", "negative_prompt", "quality", "seed"):
        value = ctx.param(key)
        if key == "seed" and isinstance(value, int) and value < 0:
            continue  # -1 = random on backend (backend requires seed >= 0)
        if value is not None and value != "":
            body[key] = value

    inputs = _image_paths(args)
    if inputs:
        files = []
        for idx, (path, data, suffix) in enumerate(inputs):
            field = "image" if idx == 0 else "image[]"
            files.append((field, (path.name, data, f"image/{suffix.lstrip('.') or 'png'}")))
        form: dict[str, str] = {"model": ctx.model_id, "prompt": prompt, "size": body["size"]}
        for key in ("steps", "guidance_scale", "negative_prompt", "quality", "seed"):
            if key in body:
                form[key] = str(body[key])
        result = await ctx.backend.images_edits(files, form)
    else:
        result = await ctx.backend.images_generations(body)

    items = result.get("data") if isinstance(result, dict) else None
    if not isinstance(items, list) or not items:
        raise InvalidArgs("backend returned no image data")

    temp = ctx.require_temp()
    saved: list[Path] = []
    for item in items:
        b64 = str(item.get("b64_json") or "") if isinstance(item, dict) else ""
        if not b64:
            raise InvalidArgs("backend image item missing b64_json")
        saved.append(temp.save_b64_png("mbufo_image", b64))

    files_meta = [
        {"path": str(p), "mimeType": "image/png", "bytes": p.stat().st_size}
        for p in saved
    ]
    paths_str = ", ".join(str(x) for x in saved)
    summary = f"Generated {len(saved)} image(s) with {ctx.model_id}: {paths_str} (temporary)."
    return media_result(
        summary=summary,
        structured={
            "files": files_meta,
            "modelUsed": ctx.model_id,
            "count": len(saved),
            "tempNote": "temporary files; copy into workspace to keep",
        },
        image_paths=saved,
    )
