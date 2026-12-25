"""mbufo_transcribe — hearing organ (ASR)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..context import CallContext
from ..errors import InvalidArgs
from ..media import read_input_file
from ..registry import ModelRegistry
from ..validate import opt_enum, opt_int, opt_str, reject_unknown, req_str
from ._base import ToolSpec, text_result
from .params import resolve_params

TOOL = ToolSpec(
    name="mbufo_transcribe",
    capability="asr",
    description=(
        "Transcribe a local WAV audio file when the user gives you a "
        "recording path or asks you to listen. You cannot hear audio "
        "directly; never invent transcript content you did not receive. "
        "Only WAV files are accepted. To speak in the voice of a recording, "
        "do not start here: call mbufo_speak with reference_audio_path."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "audio_path": {"type": "string", "description": "Local WAV file path (required)."},
            "prompt": {"type": "string", "description": "Optional context hint for the recognizer."},
            "stream": {"type": "boolean", "description": "SSE streaming; result is collected before returning."},
        },
        "required": ["audio_path"],
        "additionalProperties": False,
    },
)


async def transcribe_reference(ctx: CallContext, audio_path: str) -> str:
    """Transcript of a reference voice, or "" when no ASR model is loaded."""
    if not ctx.index.ready("asr"):
        return ""
    model, _ = ModelRegistry(ctx.backend).resolve(
        ctx.index, "asr", settings=ctx.settings)
    params, _ = resolve_params(
        "asr", ctx.settings.mcp.organ_params("asr", model.model_id),
        model_id=model.model_id)
    form = {"model": model.model_id, "response_format": "json"}
    if params.get("language"):
        form["language"] = str(params["language"])
    data = read_input_file(audio_path, label="reference_audio_path")
    result = await ctx.backend.transcriptions(
        [("file", (Path(audio_path).name, data, "audio/wav"))], form)
    text = result.get("text") if isinstance(result, dict) else result
    return str(text or "").strip()


async def handle(ctx: CallContext) -> Any:
    args = ctx.args
    # language/response_format/max_tokens are layer-2 (admin organs table).
    reject_unknown(args, {"audio_path", "prompt", "stream"})
    audio_path = req_str(args, "audio_path")
    suffix = Path(audio_path).suffix.lower()
    if suffix != ".wav":
        raise InvalidArgs(
            f"only WAV audio is accepted (got '{suffix or 'no extension'}')",
            hint="convert the file to WAV first",
        )
    data_bytes = read_input_file(audio_path, label="audio file")

    # Layer-2 (admin): language / response_format / max_tokens.
    fmt = str(ctx.param("response_format", "json") or "json")
    stream = args.get("stream") is True
    if stream and fmt != "json":
        raise InvalidArgs("streaming transcription requires response_format=json")

    form: dict[str, str] = {"model": ctx.model_id, "response_format": fmt}
    lang = str(ctx.param("language", "") or "")
    if lang:
        form["language"] = lang
    prompt = opt_str(args, "prompt")
    if prompt:
        form["prompt"] = prompt
    max_tokens = ctx.param("max_tokens")
    if max_tokens is not None:
        form["max_tokens"] = str(max_tokens)
    if stream:
        form["stream"] = "true"

    files = [("file", (Path(audio_path).name, data_bytes, "audio/wav"))]
    # SSE streaming is collected by httpx as one body; the backend's
    # non-streaming path is the default. We do not forward SSE events.
    result = await ctx.backend.transcriptions(files, form)

    if isinstance(result, dict):
        text = str(result.get("text") or "")
        seconds = result.get("duration") or result.get("seconds")
        structured: dict[str, Any] = {"text": text, "modelUsed": ctx.model_id}
        if seconds is not None:
            structured["seconds"] = seconds
        if fmt == "verbose_json":
            structured["verbose"] = result
        summary = text or "(empty transcript)"
    else:
        summary = str(result)
        structured = {"text": summary, "modelUsed": ctx.model_id}
    return text_result(summary, structured=structured)
