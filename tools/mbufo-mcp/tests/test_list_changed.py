"""Offline: tools/list visibility + tools/list_changed notification.

Run: .venv/bin/python tests/test_list_changed.py
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mbufo_mcp import server as server_mod  # noqa: E402
from mbufo_mcp.config import McpSettings, ServerSettings  # noqa: E402
from mbufo_mcp.server import MbufoMcpServer  # noqa: E402


class FakeSession:
    def __init__(self) -> None:
        self.notifications = 0

    async def send_tool_list_changed(self) -> None:
        self.notifications += 1


class FakeBackend:
    """Loaded set is switchable mid-test via `models` / `admin` lists."""

    def __init__(self) -> None:
        self.models: list[dict] = []
        self.admin: list[dict] = []

    async def list_models(self, timeout: float = 10.0):
        return {"data": list(self.models)}

    async def admin_models(self, timeout: float = 10.0):
        return {"models": list(self.admin)}


def make_server(fake: FakeBackend):
    srv = MbufoMcpServer.__new__(MbufoMcpServer)
    srv._organs = {m.TOOL.name: m for m in server_mod.organs.ALL}
    srv._announced = None
    srv._wrap = lambda: None  # type: ignore[assignment]
    from mbufo_mcp.registry import ModelRegistry
    settings = ServerSettings(mcp=McpSettings(enabled=True))
    registry_holder = {"reg": ModelRegistry(fake)}
    return srv, settings, registry_holder


async def run() -> None:
    fake = FakeBackend()
    srv, settings, holder = make_server(fake)
    session = FakeSession()
    ctx = SimpleNamespace(session=session)

    orig_load = server_mod.load_settings
    orig_backend = server_mod.MbufoBackend
    server_mod.load_settings = lambda: settings  # type: ignore[assignment]
    server_mod.MbufoBackend = lambda *a, **k: fake  # type: ignore[assignment, misc]
    try:
        # 1. Nothing loaded: every organ is listed, except video (own gates).
        res = await srv._list_tools(ctx, None)
        names = {t.name for t in res.tools}
        assert {"mbufo_status", "mbufo_transcribe", "mbufo_vision", "mbufo_decide"} <= names, names
        assert "mbufo_generate_video" not in names, names
        assert session.notifications == 0, session.notifications

        # 2. Calling an organ without a model says what to do.
        params = SimpleNamespace(name="mbufo_transcribe", arguments={"audio_path": "x.wav"})
        res = await srv._call_tool(ctx, params)
        assert res.is_error and "load one" in res.content[0].text, res

        # 3. Loading a model leaves the list alone.
        fake.admin = [{"id": "whisper-turbo-npu", "task": "asr",
                       "backend": "npu", "sidecar": True}]
        res = await srv._list_tools(ctx, None)
        assert {t.name for t in res.tools} == names
        assert session.notifications == 0, session.notifications

        # 3b. A client that starts before mbufo gets the same list.
        async def down(timeout: float = 10.0):
            raise OSError("connection refused")
        up, fake.list_models = fake.list_models, down
        res = await srv._list_tools(ctx, None)
        assert {t.name for t in res.tools} == names
        fake.list_models = up

        # 4. The admin switch removes the organs and notifies once.
        settings = ServerSettings(mcp=McpSettings(enabled=False))
        for _ in range(2):
            res = await srv._list_tools(ctx, None)
            assert [t.name for t in res.tools] == ["mbufo_status"], res.tools
            assert session.notifications == 1, session.notifications

        # 5. The call path announces a change it observes first.
        settings = ServerSettings(mcp=McpSettings(enabled=True))
        await srv._call_tool(ctx, SimpleNamespace(name="mbufo_status", arguments={}))
        assert session.notifications == 2, session.notifications

        # 6. The handshake advertises tools.listChanged.
        caps = MbufoMcpServer().sdk.create_initialization_options().capabilities
        assert caps.tools.list_changed is True, caps
    finally:
        server_mod.load_settings = orig_load  # type: ignore[assignment]
        server_mod.MbufoBackend = orig_backend  # type: ignore[assignment, misc]
    print("test_list_changed PASS")


if __name__ == "__main__":
    asyncio.run(run())
