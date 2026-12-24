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
    from mbufo_mcp.config import McpSettings, ServerSettings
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
        # 1. Nothing loaded: only status listed; first listing seeds the
        #    snapshot without notifying.
        res = await srv._list_tools(ctx, None)
        names = [t.name for t in res.tools]
        assert names == ["mbufo_status"], names
        assert session.notifications == 0, session.notifications

        # 2. Load an asr model: list again -> tool appears, one notification
        #    fires (on the second listing, via the changed snapshot).
        fake.admin = [{"id": "whisper-turbo-npu", "task": "asr",
                       "backend": "npu", "sidecar": True}]
        res = await srv._list_tools(ctx, None)
        names = [t.name for t in res.tools]
        assert "mbufo_transcribe" in names, names
        assert "mbufo_vision" not in names, names
        assert session.notifications == 1, session.notifications

        # 3. No change: no second notification.
        res = await srv._list_tools(ctx, None)
        assert session.notifications == 1, session.notifications

        # 4. Unload: tool disappears and a new notification fires.
        fake.admin = []
        res = await srv._list_tools(ctx, None)
        names = [t.name for t in res.tools]
        assert names == ["mbufo_status"], names
        assert session.notifications == 2, session.notifications

        # 5. _call_tool path also announces changes it observes first.
        fake.admin = [{"id": "whisper-turbo-npu", "task": "asr",
                       "backend": "npu", "sidecar": True}]
        params = SimpleNamespace(name="mbufo_status", arguments={})
        await srv._call_tool(ctx, params)
        assert session.notifications == 3, session.notifications
    finally:
        server_mod.load_settings = orig_load  # type: ignore[assignment]
        server_mod.MbufoBackend = orig_backend  # type: ignore[assignment, misc]
    print("test_list_changed PASS")


if __name__ == "__main__":
    asyncio.run(run())
