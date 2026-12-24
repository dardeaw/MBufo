"""mbufo_embed — vector organ (text + image embeddings)."""
from __future__ import annotations

from typing import Any

from ..context import CallContext
from ..errors import CapabilityUnavailable, InvalidArgs
from ..validate import reject_unknown, req_str, req_str_list
from ._base import ToolSpec, text_result

TOOL = ToolSpec(
    name="mbufo_embed",
    capability="embedding",
    description=(
        "Embed text strings or an image file into vectors for semantic search / "
        "retrieval. Provide 'input' for text embeddings (e.g. bge-m3), or "
        "'image_path' for image embeddings (SigLIP). Vectors come back in "
        "structuredContent, not as readable text."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "input": {
                "type": ["string", "array"],
                "items": {"type": "string"},
                "description": "One string or an array of strings to embed (for text embedding).",
            },
            "image_path": {
                "type": "string",
                "description": "Local image path, data: URL, or http(s) URL to embed (for SigLIP image embedding).",
            },
        },
        "additionalProperties": False,
    },
    annotations={"readOnlyHint": True},
)


def _pick_embedding_model(ctx: CallContext, *, want_image: bool) -> str:
    cands = ctx.index.organs("embedding")
    matched = [
        m.model_id for m in cands
        if ("siglip" in m.model_id.lower()) == want_image
    ]
    if not matched:
        kind = "image embedding (SigLIP)" if want_image else "text embedding"
        raise CapabilityUnavailable(
            "embedding",
            f"no loaded {kind} model in mbufo (load one in /admin Settings > MCP Server)",
        )
    pinned = ctx.settings.mcp.selected_for("embedding")
    if pinned and pinned in matched:
        return pinned
    return matched[0]


async def handle(ctx: CallContext) -> Any:
    reject_unknown(ctx.args, {"input", "image_path"})
    has_text = "input" in ctx.args and ctx.args["input"] is not None
    has_img = "image_path" in ctx.args and ctx.args["image_path"] is not None
    if has_text == has_img:
        raise InvalidArgs("provide exactly one of 'input' (text) or 'image_path' (image)")

    if has_img:
        image_path = req_str(ctx.args, "image_path")
        model_id = _pick_embedding_model(ctx, want_image=True)
        payload = await ctx.backend.embeddings({
            "model": model_id,
            "input": image_path,
            "encoding_format": "float",
        })
        structured = dict(payload) if isinstance(payload, dict) else {"raw": payload}
        structured["modelUsed"] = model_id
        data = structured.get("data") if isinstance(structured.get("data"), list) else []
        dim = len(data[0].get("embedding") or []) if data and isinstance(data[0], dict) else 0
        summary = f"Embedded image, dim={dim}, with {model_id}."
        return text_result(summary, structured=structured)

    inputs = req_str_list(ctx.args, "input")
    model_id = _pick_embedding_model(ctx, want_image=False)
    payload = await ctx.backend.embeddings({
        "model": model_id,
        "input": inputs,
        "encoding_format": "float",
    })
    structured = dict(payload) if isinstance(payload, dict) else {"raw": payload}
    structured["modelUsed"] = model_id
    data = structured.get("data") if isinstance(structured.get("data"), list) else []
    dim = len(data[0].get("embedding") or []) if data and isinstance(data[0], dict) else 0
    # The LLM rarely sees structuredContent; put the actionable result in
    # the text summary too: cosine ranking of every pair (best first).
    ranked = _rank_pairs(inputs, data)
    if ranked:
        lines = [f"Embedded {len(inputs)} text(s), dim={dim}, with {model_id}."]
        for i, j, score in ranked[:10]:
            lines.append(f"  cos({i},{j}) = {score:.4f}: {inputs[i][:60]!r} ~ {inputs[j][:60]!r}")
        lines.append(f"Most similar pair: ({ranked[0][0]},{ranked[0][1]}) cos={ranked[0][2]:.4f}.")
        summary = "\n".join(lines)
        structured["rankedPairs"] = [
            {"a": i, "b": j, "cosine": round(score, 6)} for i, j, score in ranked
        ]
    else:
        summary = f"Embedded {len(inputs)} text(s), dim={dim}, with {model_id}."
    return text_result(summary, structured=structured)


def _rank_pairs(inputs: list[str], data: list) -> list[tuple[int, int, float]]:
    """All-pairs cosine ranking (best first) from the embeddings payload.
    Pure helper so tests can drive it without a backend."""
    import math

    vecs: list[list[float]] = []
    for row in data:
        if not isinstance(row, dict):
            return []
        vec = row.get("embedding")
        if not isinstance(vec, list) or not vec:
            return []
        vecs.append([float(x) for x in vec])
    if len(vecs) != len(inputs) or len(vecs) < 2:
        return []
    norms = [math.sqrt(sum(x * x for x in v)) for v in vecs]
    out: list[tuple[int, int, float]] = []
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            if norms[i] == 0.0 or norms[j] == 0.0:
                continue
            dot = sum(a * b for a, b in zip(vecs[i], vecs[j]))
            out.append((i, j, dot / (norms[i] * norms[j])))
    out.sort(key=lambda t: t[2], reverse=True)
    return out
