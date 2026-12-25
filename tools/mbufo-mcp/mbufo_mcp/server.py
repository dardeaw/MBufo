"""MCP transport + dispatch. The ONLY module that knows the SDK wire API.

Responsibilities:
  - on_list_tools: fresh lookup every call (spec 3.2). Lists status always;
    every organ is listed while MCP is enabled, loaded or not, because
    clients such as opencode keep the list they read at start. Calling one
    without a loaded model returns a hint. Video needs both enable gates.
  - on_call_tool: re-resolves loaded state, checks the admin switch,
    picks the model internally, dispatches to the organ handler, and
    converts ToolError into is_error results (never protocol errors for
    expected failures).

Everything organ-specific lives in organs/*.py; this file stays stable.
"""
from __future__ import annotations

import hmac
import logging
from typing import Any

from mcp.server import NotificationOptions, Server
from mcp.types import (
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    PaginatedRequestParams,
    Tool,
)

from . import organs
from .backend import MbufoBackend
from .config import load_settings
from .context import CallContext
from .errors import ToolError
from .organs._base import ToolSpec, error_result
from .registry import LoadedIndex, ModelRegistry

log = logging.getLogger("mbufo_mcp.server")


class _OrganServer(Server):
    """Advertises tools.listChanged; clients ignore the notification without it."""

    def create_initialization_options(self, notification_options: Any = None, *args: Any, **kwargs: Any) -> Any:
        return super().create_initialization_options(
            notification_options or NotificationOptions(tools_changed=True), *args, **kwargs)


class MbufoMcpServer:
    def __init__(self) -> None:
        self._organs: dict[str, Any] = {m.TOOL.name: m for m in organs.ALL}
        # Tool-name snapshot last announced via tools/list_changed. None
        # until the first successful listing (no notification at startup).
        self._announced: frozenset[str] | None = None
        self._wrap()

    def _visible_tools(self, settings: Any, backend: Any, index: Any) -> list[Tool]:
        """Tools a client should see: status always, every organ while MCP
        is enabled (video additionally requires its own enable gates)."""
        tools: list[Tool] = [self._to_wire(organs.status.TOOL)]
        if settings.mcp.enabled:
            for name, module in self._organs.items():
                spec: ToolSpec = module.TOOL
                if spec.name == "mbufo_status":
                    continue
                if spec.capability == "video_generation":
                    if module.enabled(_probe_ctx(settings, backend, index)):
                        tools.append(self._to_wire(spec))
                    continue
                tools.append(self._to_wire(spec))
        return tools

    async def _maybe_notify_list_changed(self, ctx: Any, tools: list[Tool]) -> None:
        """Notify the client (notifications/tools/list_changed) when the
        visible tool set differs from the last announced snapshot. First
        successful listing only seeds the snapshot."""
        names = frozenset(t.name for t in tools)
        prev, self._announced = self._announced, names
        if prev is None or prev == names:
            return
        session = getattr(ctx, "session", None)
        if session is None:
            return
        try:
            await session.send_tool_list_changed()
        except Exception as exc:  # client may not support notifications
            log.debug("tools/list_changed send failed: %s", exc)

    # -- tool listing ------------------------------------------------------
    async def _list_tools(self, ctx: Any, params: PaginatedRequestParams | None) -> ListToolsResult:
        settings = load_settings()
        backend = MbufoBackend(settings.base_url, settings.api_key, default_timeout=float(settings.mcp.timeout_sec))
        registry = ModelRegistry(backend)
        try:
            index = await registry.fetch(settings=settings)
        except Exception as exc:  # backend not up yet: the list is the same
            log.warning("tools/list backend fetch failed: %s", exc)
            index = LoadedIndex()

        tools = self._visible_tools(settings, backend, index)
        await self._maybe_notify_list_changed(ctx, tools)
        return ListToolsResult(tools=tools)

    # -- tool calls --------------------------------------------------------
    async def _call_tool(self, ctx: Any, params: CallToolRequestParams) -> CallToolResult:
        settings = load_settings()
        backend = MbufoBackend(settings.base_url, settings.api_key, default_timeout=float(settings.mcp.timeout_sec))
        registry = ModelRegistry(backend)
        try:
            index = await registry.fetch(settings=settings)
        except Exception as exc:
            return error_result(ToolError(
                f"cannot reach mbufo at {settings.base_url}: {exc}",
                hint="check that `serve llm --multi-model` is running",
            ))

        # A call may be the first to observe a load/unload: announce any
        # tool-set change before dispatching.
        await self._maybe_notify_list_changed(
            ctx, self._visible_tools(settings, backend, index))

        module = self._organs.get(params.name)
        if module is None:
            return error_result(ToolError(
                f"unknown tool {params.name!r}",
                hint="call tools/list via mbufo_status to see what is available",
            ))
        spec: ToolSpec = module.TOOL
        call_ctx = CallContext(
            settings=settings, backend=backend, index=index,
            args=dict(params.arguments or {}),
        )
        try:
            if spec.capability is None:
                return await module.handle(call_ctx)
            # Admin switch gates every organ (also covers stale client lists).
            registry.assert_enabled(settings)
            if spec.capability == "video_generation":
                chosen, unloaded = None, False
                if not module.enabled(call_ctx):
                    from .errors import CapabilityUnavailable

                    raise CapabilityUnavailable(
                        "video engine is not finished yet",
                        hint="this capability is reserved and intentionally not provided",
                    )
            else:
                chosen, unloaded = registry.resolve(index, spec.capability, settings=settings)
            call_ctx.chosen = chosen
            call_ctx.selected_unloaded = unloaded
            # Layer-2 resolution (params table): admin config over defaults.
            # Done here so every organ handler just reads ctx.param(...).
            if chosen is not None and spec.capability != "video_generation":
                from .organs.params import resolve_params

                configured = settings.mcp.organ_params(spec.capability, chosen.model_id)
                effective, using_defaults = resolve_params(spec.capability, configured, model_id=chosen.model_id)
                call_ctx.card_params = effective
                call_ctx.using_default_params = using_defaults
            return await module.handle(call_ctx)
        except ToolError as exc:
            return error_result(exc)

    # -- SDK wiring --------------------------------------------------------
    def _wrap(self) -> None:
        self.sdk = _OrganServer(
            "mbufo-mcp",
            version="0.1.0",
            instructions=(
                "You are the brain; these tools are your organs. "
                "Chat models are not tools here — you already are one. "
                "Call mbufo_status to know what you can currently do. "
                "Never invent content an organ did not return."
            ),
            on_list_tools=self._list_tools,
            on_call_tool=self._call_tool,
        )

    @staticmethod
    def _to_wire(spec: ToolSpec) -> Tool:
        return Tool(
            name=spec.name,
            description=spec.description,
            input_schema=spec.input_schema,
            annotations=spec.annotations,
        )

    async def run_stdio(self) -> None:
        from mcp.server.stdio import stdio_server

        async with stdio_server() as (read_stream, write_stream):
            await self.sdk.run(
                read_stream,
                write_stream,
                self.sdk.create_initialization_options(),
            )


def _probe_ctx(settings: Any, backend: Any, index: Any) -> CallContext:
    return CallContext(settings=settings, backend=backend, index=index)


def _check_auth_header(headers: Any, expected_spec: str) -> bool:
    spec = expected_spec.strip()
    if not spec:
        return True
    if ":" in spec:
        name, val = spec.split(":", 1)
        got = headers.get(name.strip().lower(), "")
        return hmac.compare_digest(got.strip(), val.strip())
    auth = headers.get("authorization", "")
    xkey = headers.get("x-api-key", "")
    return (
        hmac.compare_digest(auth.strip(), f"Bearer {spec}")
        or hmac.compare_digest(auth.strip(), spec)
        or hmac.compare_digest(xkey.strip(), spec)
    )


def create_http_app() -> Any:
    from contextlib import asynccontextmanager
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Mount, Route
    from starlette.types import Receive, Scope, Send
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from mcp.server.transport_security import TransportSecuritySettings

    mcp_srv = MbufoMcpServer()
    session_mgr = StreamableHTTPSessionManager(
        app=mcp_srv.sdk,
        json_response=False,
        stateless=False,
        security_settings=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    class _McpAsgi:
        async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
            if scope.get("type") == "http":
                settings = load_settings()
                hdrs = {
                    k.decode("latin-1").lower(): v.decode("latin-1")
                    for k, v in (scope.get("headers") or [])
                }
                if not _check_auth_header(hdrs, settings.mcp.auth_header):
                    resp = JSONResponse({"error": "unauthorized: invalid or missing MCP Auth Header"}, status_code=401)
                    await resp(scope, receive, send)
                    return
            await session_mgr.handle_request(scope, receive, send)

    async def health(_request: Any) -> JSONResponse:
        s = load_settings()
        return JSONResponse({
            "ok": True,
            "mcp_enabled": s.mcp.enabled,
            "timeout_sec": s.mcp.timeout_sec,
            "auth_required": bool(s.mcp.auth_header),
        })

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        async with session_mgr.run():
            yield

    return Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Mount("/mcp", app=_McpAsgi()),
        ],
        lifespan=lifespan,
    )


async def serve_http(host: str = "0.0.0.0", port: int | None = None) -> None:
    import uvicorn
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = load_settings()
    listen_port = port if port is not None else s.mcp.http_port
    app = create_http_app()
    config = uvicorn.Config(app, host=host, port=listen_port, log_level="info")
    server = uvicorn.Server(config)
    await server.serve()


async def serve() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    await MbufoMcpServer().run_stdio()
