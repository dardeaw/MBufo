"""mbufo_decide — fast decision organ (D3)."""
from __future__ import annotations

from typing import Any

from ..context import CallContext
from ..errors import InvalidArgs
from ..validate import reject_unknown
from ._base import ToolSpec, text_result

TOOL = ToolSpec(
    name="mbufo_decide",
    capability="decide",
    description=(
        "Fast multi-choice decision (priority / routing style questions). "
        "Returns a conclusion only, no reasoning. If the task needs "
        "reasoning, use your own brain instead of this organ."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "questions": {
                "type": "object",
                "description": (
                    "Non-empty object mapping question_id -> {type, criteria, instructions?}. "
                    "Supported types: 'choice' (criteria: object of 1-255 option_key -> description, "
                    "e.g. {'vision': 'image/visual task', 'text': 'text-only task'}) or "
                    "'noul' (yes/no; criteria optional or {'true': 'yes desc', 'false': 'no desc'})."
                ),
            },
            "state": {"description": "Facts to judge (string or object)."},
        },
        "required": ["questions"],
        "additionalProperties": False,
    },
    annotations={"readOnlyHint": True},
)


async def handle(ctx: CallContext) -> Any:
    reject_unknown(ctx.args, {"questions", "state"})
    questions = ctx.args.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise InvalidArgs("'questions' must be a non-empty object")
    body: dict[str, Any] = {"model": ctx.model_id, "questions": questions}
    if "state" in ctx.args:
        body["state"] = ctx.args["state"]
    payload = await ctx.backend.systemone(body)
    structured = dict(payload) if isinstance(payload, dict) else {"raw": payload}
    structured["modelUsed"] = ctx.model_id
    # Surface the conclusion in the text the brain actually reads (the
    # backend returns answers{q:{choice,confidence,...}}, not answer/result).
    answers = structured.get("answers") if isinstance(structured.get("answers"), dict) else {}
    parts: list[str] = []
    for qid, ans in answers.items():
        if isinstance(ans, dict) and ans.get("choice") is not None:
            conf = ans.get("confidence")
            suffix = f" (conf {float(conf):.2f})" if isinstance(conf, (int, float)) else ""
            parts.append(f"{qid} -> {ans['choice']}{suffix}")
    summary = (
        f"Decision via {ctx.model_id}: {'; '.join(parts)}"
        if parts else f"Decision via {ctx.model_id}: see structuredContent"
    )
    return text_result(str(summary)[:500], structured=structured)
