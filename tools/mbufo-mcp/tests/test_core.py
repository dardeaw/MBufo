"""Offline unit tests: registry merge, selection, config parsing.

Run: .venv/bin/python -m pytest tests/ -q   (or plain python, see bottom)
No backend needed: a fake backend object stands in for MbufoBackend.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mbufo_mcp.config import McpSettings, ServerSettings, _parse_mcp_block  # noqa: E402
from mbufo_mcp.errors import CapabilityUnavailable  # noqa: E402
from mbufo_mcp.registry import ModelRegistry  # noqa: E402


class FakeBackend:
    async def list_models(self, timeout: float = 10.0):
        return {"data": [
            {"id": "MyChat", "object": "model"},
            {"id": "z-image-turbo-npu", "capability": "image_generation"},
        ]}

    async def admin_models(self, timeout: float = 10.0):
        return {"models": [
            {"id": "MyChat", "task": "chat", "backend": "gpu", "sidecar": False},
            {"id": "bge-m3-Q4_K_M", "task": "embedding", "backend": "gpu", "sidecar": False},
            {"id": "whisper-turbo-npu", "task": "asr", "backend": "npu", "sidecar": True},
            {"id": "flux2-klein-4b", "task": "image_generation", "backend": "gpu", "sidecar": True},
            {"id": "z-image-turbo-npu", "task": "image_generation", "backend": "npu", "sidecar": True},
            {"id": "d3-lite-npu", "task": "decide", "backend": "npu", "sidecar": True},
        ]}


def test_parse_block_defaults():
    s = _parse_mcp_block(None)
    assert s.enabled is True and s.selected == {}
    assert _parse_mcp_block({"enabled": False}).enabled is False
    s = _parse_mcp_block({"enabled": True, "selected": {"asr": "whisper-turbo-npu"}})
    assert s.enabled is True
    assert s.selected_for("asr") == "whisper-turbo-npu"
    assert s.selected_for("tts") == ""


def test_registry_merge_and_select():
    async def run():
        reg = ModelRegistry(FakeBackend())
        settings = ServerSettings(mcp=McpSettings(enabled=True))
        index = await reg.fetch(settings=settings)
        assert index.ready("asr") and index.ready("image_generation")
        assert index.ready("embedding") and index.ready("decide")
        assert not index.ready("tts")
        assert len(index.chat) == 1

        chosen, unloaded = reg.resolve(index, "asr", settings=settings)
        assert chosen.model_id == "whisper-turbo-npu" and unloaded is False

        # Two image models loaded, none pinned -> first (sorted) wins.
        chosen, _ = reg.resolve(index, "image_generation", settings=settings)
        assert chosen.model_id == "flux2-klein-4b"

        # Pinned + loaded -> pinned wins.
        pinned = ServerSettings(mcp=McpSettings(enabled=True, selected={"image_generation": "z-image-turbo-npu"}))
        chosen, unloaded = reg.resolve(index, "image_generation", settings=pinned)
        assert chosen.model_id == "z-image-turbo-npu" and unloaded is False

        # Pinned but unloaded -> fallback + flag, never auto-load.
        ghost = ServerSettings(mcp=McpSettings(enabled=True, selected={"asr": "qwen3-asr-1.7b-npu"}))
        chosen, unloaded = reg.resolve(index, "asr", settings=ghost)
        assert chosen.model_id == "whisper-turbo-npu" and unloaded is True

        # Empty capability -> unavailable.
        try:
            reg.resolve(index, "tts", settings=settings)
            raise AssertionError("expected CapabilityUnavailable")
        except CapabilityUnavailable:
            pass

        # Disabled switch blocks organs.
        try:
            reg.assert_enabled(ServerSettings(mcp=McpSettings(enabled=False)))
            raise AssertionError("expected CapabilityUnavailable")
        except CapabilityUnavailable:
            pass

    asyncio.run(run())


if __name__ == "__main__":
    test_parse_block_defaults()
    test_registry_merge_and_select()
    print("OK")
