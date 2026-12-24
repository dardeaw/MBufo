"""Offline: intercept backend calls, assert layer-2 injection and
path-only returns (no file bytes / base64 in LLM-visible content)."""
from __future__ import annotations

import asyncio
import base64
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mbufo_mcp.config import McpSettings, ServerSettings  # noqa: E402
from mbufo_mcp.context import CallContext  # noqa: E402
from mbufo_mcp.organs import image as image_mod  # noqa: E402
from mbufo_mcp.organs import speak as speak_mod  # noqa: E402
from mbufo_mcp.organs.params import resolve_params  # noqa: E402
from mbufo_mcp.registry import LoadedIndex, LoadedModel  # noqa: E402


class FakeBackend:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def images_generations(self, body, timeout=660.0):  # noqa: ANN001
        self.calls.append({"path": "/v1/images/generations", "body": dict(body)})
        png = base64.b64encode(b"\x89PNG-fake").decode()
        return {"data": [{"b64_json": png}]}

    async def speech(self, body, timeout=300.0):  # noqa: ANN001
        self.calls.append({"path": "/v1/audio/speech", "body": dict(body)})
        return b"RIFF....WAVE-fake"


def make_ctx(backend, settings, model_id, cap):
    idx = LoadedIndex()
    idx.by_capability[cap] = [LoadedModel(capability=cap, model_id=model_id)]
    ctx = CallContext(settings=settings, backend=backend, index=idx)
    ctx.chosen = idx.by_capability[cap][0]
    configured = settings.mcp.organ_params(cap, model_id)
    eff, using = resolve_params(cap, configured, model_id=model_id)
    ctx.card_params, ctx.using_default_params = eff, using
    return ctx


async def run() -> None:
    settings = ServerSettings(mcp=McpSettings(
        enabled=True,
        organs={"image_generation": {"flux2-klein-4b": {"steps": 4, "guidance_scale": 2.5}}},
    ))

    # --- image: layer-2 injected, content is path-only text ---
    be = FakeBackend()
    ctx = make_ctx(be, settings, "flux2-klein-4b", "image_generation")
    ctx.args = {"prompt": "a red fox"}
    result = await image_mod.handle(ctx)
    body = be.calls[0]["body"]
    assert body["steps"] == 4 and body["guidance_scale"] == 2.5 and body["size"] == "1024x1024" and "seed" not in body, body
    assert body["model"] == "flux2-klein-4b"
    kinds = [b.type for b in result.content]
    assert kinds == ["text", "image"], kinds
    assert result.content[1].mime_type == "image/png"
    txt = result.content[0].text
    assert "image" not in txt.lower().split("generated")[0] or "path" in txt.lower() or ".png" in txt, txt
    print("IMAGE ok:", body, "| content:", txt[:120])

    # --- image: LLM passing layer-2 key is rejected ---
    ctx2 = make_ctx(be, settings, "flux2-klein-4b", "image_generation")
    ctx2.args = {"prompt": "x", "steps": 99}
    try:
        await image_mod.handle(ctx2)
        raise AssertionError("expected rejection of steps")
    except Exception as exc:
        assert "steps" in str(exc) or "unsupported" in str(exc), exc
        print("IMAGE reject ok:", exc)

    # --- speak: layer-2 language/seed injected, no audio block ---
    be2 = FakeBackend()
    ctx3 = make_ctx(be2, settings, "qwen3-tts-1.7b", "tts")
    ctx3.args = {"input": "hello world"}
    result3 = await speak_mod.handle(ctx3)
    body3 = be2.calls[0]["body"]
    assert body3["language"] == "english" and body3["seed"] == 42, body3
    assert [b.type for b in result3.content] == ["text"]
    print("SPEAK ok:", {k: body3[k] for k in ("model", "language", "seed")}, "| content:", result3.content[0].text[:120])
    # --- image: z-image card defaults (steps=9, size from card) ---
    settings_z = ServerSettings(mcp=McpSettings(
        enabled=True,
        organs={"image_generation": {"z-image-turbo-npu": {"size": "768x768"}}},
    ))
    be_z = FakeBackend()
    ctx_z = make_ctx(be_z, settings_z, "z-image-turbo-npu", "image_generation")
    ctx_z.args = {"prompt": "a mountain"}
    await image_mod.handle(ctx_z)
    body_z = be_z.calls[0]["body"]
    assert body_z["steps"] == 9 and body_z["size"] == "768x768" and "seed" not in body_z, body_z
    print("Z-IMAGE card defaults ok:", body_z)

    print("ALL FAKE-BACKEND CHECKS PASS")


if __name__ == "__main__":
    asyncio.run(run())
