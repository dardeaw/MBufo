"""mbufo_rerank — relevance organ (reranking)."""
from __future__ import annotations

from typing import Any

from ..context import CallContext
from ..validate import opt_int, reject_unknown, req_str, req_str_list
from ._base import ToolSpec, text_result

TOOL = ToolSpec(
    name="mbufo_rerank",
    capability="reranker",
    description=(
        "Re-score documents against a query for retrieval ranking. "
        "Use after embedding search to order candidates. Returns "
        "relevance scores in structuredContent."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query (required)."},
            "documents": {
                "type": "array", "items": {"type": "string"},
                "description": "Candidate documents (required, non-empty).",
            },
            "top_n": {"type": "integer", "minimum": 1, "description": "Keep top N sorted by score."},
        },
        "required": ["query", "documents"],
        "additionalProperties": False,
    },
    annotations={"readOnlyHint": True},
)


async def handle(ctx: CallContext) -> Any:
    reject_unknown(ctx.args, {"query", "documents", "top_n"})
    query = req_str(ctx.args, "query")
    documents = req_str_list(ctx.args, "documents")
    body: dict[str, Any] = {"model": ctx.model_id, "query": query, "documents": documents}
    if "top_n" in ctx.args:
        body["top_n"] = opt_int(ctx.args, "top_n", 0, lo=1, hi=10_000_000)
    payload = await ctx.backend.reranking(body)
    structured = dict(payload) if isinstance(payload, dict) else {"raw": payload}
    structured["modelUsed"] = ctx.model_id
    results = structured.get("results") if isinstance(structured.get("results"), list) else []
    top = "; ".join(
        f"#{r.get('index')}={float(r.get('relevance_score') or 0):.3f}"
        for r in results[:3] if isinstance(r, dict)
    )
    summary = f"Reranked {len(documents)} document(s) with {ctx.model_id}" + (f": {top}" if top else "") + "."
    return text_result(summary, structured=structured)
