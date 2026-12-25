"""Offline: embed ranking in summary + speak reference-voice hint.

Run: .venv/bin/python tests/test_organ_fixes.py
"""
from __future__ import annotations

import asyncio
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mbufo_mcp.config import McpSettings, ServerSettings  # noqa: E402
from mbufo_mcp.context import CallContext  # noqa: E402
from mbufo_mcp.errors import BackendError, InvalidArgs  # noqa: E402
from mbufo_mcp.organs import embed as embed_mod  # noqa: E402
from mbufo_mcp.organs import speak as speak_mod  # noqa: E402
from mbufo_mcp.registry import LoadedIndex, LoadedModel  # noqa: E402


class FakeBackend:
    def __init__(self, payload=None, speech_error=None):
        self.payload = payload
        self.speech_error = speech_error
        self.speech_bodies = []
        self.asr_calls = 0

    async def embeddings(self, body, timeout=120.0):
        return self.payload

    async def transcriptions(self, files, data, timeout=180.0):
        self.asr_calls += 1
        assert data["model"] == "asr-x" and files[0][1][1] == b"RIFFref", (files, data)
        return {"text": " my words "}

    async def speech(self, body, timeout=300.0):
        self.speech_bodies.append(dict(body))
        if self.speech_error is not None:
            raise self.speech_error
        return b"RIFF....WAVE-fake"


def make_ctx(backend, cap, model_id):
    settings = ServerSettings(mcp=McpSettings(enabled=True))
    idx = LoadedIndex()
    idx.by_capability[cap] = [LoadedModel(capability=cap, model_id=model_id)]
    ctx = CallContext(settings=settings, backend=backend, index=idx)
    ctx.chosen = idx.by_capability[cap][0]
    return ctx


async def run() -> None:
    # --- embed: summary carries the ranking, not just a confirmation ---
    def vec(*xs):
        n = math.sqrt(sum(x * x for x in xs))
        return [x / n for x in xs]

    inputs = ["the cat sat on the mat", "a dog lay on the rug", "the feline rested on the carpet"]
    # 1~3 near-identical, 2 orthogonal
    payload = {"data": [
        {"embedding": vec(1.0, 0.0, 0.0)},
        {"embedding": vec(0.0, 1.0, 0.0)},
        {"embedding": vec(0.99, 0.01, 0.0)},
    ], "model": "bge-m3"}
    be = FakeBackend(payload=payload)
    ctx = make_ctx(be, "embedding", "bge-m3")
    ctx.args = {"input": inputs}
    result = await embed_mod.handle(ctx)
    text = result.content[0].text
    assert "Most similar pair: (0,2)" in text, text
    assert "cos(0,2)" in text, text
    sc = result.structured_content or {}
    assert sc.get("rankedPairs") and sc["rankedPairs"][0]["a"] == 0, sc
    print("embed ranking ok:", text.splitlines()[-1])

    # --- embed unit: _rank_pairs ordering ---
    ranked = embed_mod._rank_pairs(
        inputs, [{"embedding": v} for v in (vec(1, 0), vec(0, 1), vec(1, 0))])
    assert ranked[0][0] == 0 and ranked[0][1] == 2 and ranked[0][2] > 0.99, ranked
    print("embed _rank_pairs ok")

    # --- speak: Base-model 400 becomes an actionable hint ---
    be2 = FakeBackend(speech_error=BackendError(
        "mbufo POST /v1/audio/speech -> HTTP 400: Base voice cloning requires base64 WAV 'reference_audio'",
        status=400))
    ctx2 = make_ctx(be2, "tts", "qwen3-tts-1.7b")
    ctx2.args = {"input": "hello"}
    try:
        await speak_mod.handle(ctx2)
        raise AssertionError("expected InvalidArgs")
    except InvalidArgs as exc:
        rendered = exc.render()
        assert "reference_audio_path" in rendered, rendered
        assert "mbufo_status" in rendered, rendered
        print("speak hint ok:", rendered[:200])

    # --- speak: unrelated backend errors pass through unchanged ---
    be3 = FakeBackend(speech_error=BackendError("upstream exploded", status=500))
    ctx3 = make_ctx(be3, "tts", "qwen3-tts-1.7b")
    ctx3.args = {"input": "hello"}
    try:
        await speak_mod.handle(ctx3)
        raise AssertionError("expected BackendError")
    except BackendError as exc:
        assert exc.status == 500, exc.status
        print("speak passthrough ok")

    # --- speak: one call clones a voice, with or without a transcript ---
    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp) / "me.wav"
        ref.write_bytes(b"RIFFref")

        async def clone(asr, **extra):
            be = FakeBackend()
            c = make_ctx(be, "tts", "qwen3-tts-1.7b")
            c.settings = ServerSettings(mcp=McpSettings(enabled=True), tmp_root=Path(tmp) / "out")
            if asr:
                c.index.by_capability["asr"] = [LoadedModel(capability="asr", model_id="asr-x")]
            c.args = {"input": "hello", "reference_audio_path": str(ref), **extra}
            return await speak_mod.handle(c), be

        res, be = await clone(True)
        body = be.speech_bodies[0]
        assert be.asr_calls == 1 and body["reference_text"] == "my words", body
        assert body["voice"] == "voice-clone" and "voice_clone_mode" not in body, body
        assert res.structured_content["referenceText"] == "my words"
        res, be = await clone(True, reference_text="given")
        assert be.asr_calls == 0 and be.speech_bodies[0]["reference_text"] == "given"
        res, be = await clone(False)
        body = be.speech_bodies[0]
        assert body["voice_clone_mode"] == "speaker_embedding_only" and "reference_text" not in body
        assert "timbre only" in res.content[0].text
        try:
            await clone(False, voice_clone_mode="icl")
            raise AssertionError("expected InvalidArgs")
        except InvalidArgs:
            pass
        print("speak clone ok")
    print("test_organ_fixes PASS")


if __name__ == "__main__":
    asyncio.run(run())
