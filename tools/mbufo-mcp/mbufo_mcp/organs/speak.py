"""mbufo_speak — voice organ (TTS)."""
from __future__ import annotations

from typing import Any

from ..context import CallContext
from ..errors import BackendError, InvalidArgs
from ..media import wav_to_base64
from ..validate import opt_enum, opt_str, reject_unknown, req_str
from ._base import ToolSpec, media_result
from .transcribe import transcribe_reference

TOOL = ToolSpec(
    name="mbufo_speak",
    capability="tts",
    description=(
        "Synthesize speech from text when the user asks you to read "
        "something aloud or produce a voice file. To imitate a voice "
        "(\"use my voice\", \"sound like this recording\"), pass the "
        "recording as reference_audio_path in this same call; do not "
        "transcribe it first. Returns a temporary WAV path (temp only)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "input": {"type": "string", "description": "Text to synthesize (required)."},
            "voice": {"type": "string", "description": "Voice name; see mbufo_status / error hints."},
            "reference_audio_path": {"type": "string", "description": "Local WAV path of the voice to imitate."},
            "reference_text": {"type": "string", "description": "What the reference recording says, if the user gave it. Leave it out otherwise: the recording is then transcribed here."},
            "voice_clone_mode": {"type": "string", "enum": ["icl", "speaker_embedding_only"]},
            "instructions": {"type": "string", "description": "VoiceDesign instruction (some variants require it)."},
        },
        "required": ["input"],
        "additionalProperties": False,
    },
)

# Task-layer fields only. Layer-2 knobs (language/seed/temperature/...)
# come from the admin organs table via ctx.param (organs/params.py).
_ALLOWED = {
    "input", "voice", "reference_audio_path", "reference_text",
    "voice_clone_mode", "instructions",
}


async def handle(ctx: CallContext) -> Any:
    args = ctx.args
    reject_unknown(args, _ALLOWED)
    text = req_str(args, "input")
    if len(text.encode("utf-8")) > 16 * 1024:
        raise InvalidArgs("'input' exceeds the 16384-byte backend limit")

    body: dict[str, Any] = {
        "model": ctx.model_id,
        "input": text,
        "response_format": "wav",
    }
    voice = opt_str(args, "voice")
    ref_path = opt_str(args, "reference_audio_path")
    ref_text = opt_str(args, "reference_text")
    clone_mode = opt_enum(args, "voice_clone_mode", ("icl", "speaker_embedding_only"), "") if "voice_clone_mode" in args else ""

    # Backend truth (verified live): Base-model cloning REQUIRES
    # reference_audio (+reference_text for ICL). "voice-clone" is the
    # clone entry name, not a preset. Backend validation is the
    # authority; we only pre-check the ICL text requirement below to
    # give a readable hint instead of a raw 400.
    if voice or ref_path:
        body["voice"] = voice or "voice-clone"
    if ref_path:
        body["reference_audio"] = wav_to_base64(ref_path)
    transcribed = False
    note = ""
    if ref_path and not ref_text and clone_mode != "speaker_embedding_only":
        ref_text = await transcribe_reference(ctx, ref_path)
        transcribed = bool(ref_text)
        if not ref_text and clone_mode == "icl":
            raise InvalidArgs(
                "ICL cloning requires 'reference_text'",
                hint="load an ASR model so the recording can be transcribed, "
                     "or pass its transcript",
            )
        if not ref_text:
            clone_mode = "speaker_embedding_only"
            note = (" Cloned from the voice timbre only: no transcript was given "
                    "and no ASR model could provide one.")
    if clone_mode:
        body["voice_clone_mode"] = clone_mode
    if ref_text:
        body["reference_text"] = ref_text
    instruct = opt_str(args, "instructions")
    if instruct:
        body["instructions"] = instruct
    # Layer-2 (admin): language/seed/max_new_tokens/temperature/top_p/top_k/
    # repetition_penalty/greedy. Language from table wins over any default;
    # the LLM cannot pass it (rejected above if attempted).
    for key in ("language", "seed", "max_new_tokens", "temperature", "top_p", "top_k", "repetition_penalty", "greedy"):
        value = ctx.param(key)
        if value is not None and value != "":
            body[key] = value

    try:
        audio = await ctx.backend.speech(body)
    except BackendError as exc:
        # Base voice models reject preset-voice requests with a raw 400
        # naming the missing field. Pass the actionable fix instead of
        # the raw backend text (which previously sent agents into blind
        # retries of the identical call).
        msg = exc.message or ""
        if exc.status == 400 and "reference_audio" in msg and not ref_path:
            raise InvalidArgs(
                "this voice model needs a reference voice to clone; "
                "it has no preset voices",
                hint=("retry with reference_audio_path=<wav of the voice to clone>, or check "
                      "mbufo_status for available voices"),
            ) from exc
        raise
    if not audio:
        raise InvalidArgs("backend returned empty audio")
    path = ctx.require_temp().save_bytes("mbufo_speak", audio, ".wav")
    extra = {"referenceText": ref_text} if transcribed else {}
    return media_result(
        summary=f"Synthesized speech with {ctx.model_id}: {path} (temporary).{note}",
        structured={
            "path": str(path),
            "mimeType": "audio/wav",
            "modelUsed": ctx.model_id,
            "bytes": len(audio),
            "tempNote": "temporary file; copy into workspace to keep",
            **extra,
        },
        audio_path=path,
    )


async def _voice_names(ctx: CallContext) -> set[str]:
    try:
        payload = await ctx.backend.voices(timeout=10.0)
    except Exception:
        return set()
    names: set[str] = set()
    rows = payload if isinstance(payload, list) else (payload.get("data") or payload.get("voices") or []) if isinstance(payload, dict) else []
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict):
            name = row.get("id") or row.get("name")
            if isinstance(name, str):
                names.add(name)
        elif isinstance(row, str):
            names.add(row)
    return names
