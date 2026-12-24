"""Loaded-model registry + selection policy (spec sections 3.1, 3.3, 8).

Merges the two backend views of "what is loaded" (/v1/models and
/admin/models), normalizes them into LoadedModel records keyed by organ
capability, and resolves which model_id an organ call should use.

The LLM never sees model ids for organs (principle 1); resolution happens
here, inside the server process.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import CAPABILITIES, ServerSettings, normalize_capability
from .errors import CapabilityUnavailable


@dataclass(frozen=True)
class LoadedModel:
    capability: str  # one of CAPABILITIES, or "chat" (status-only)
    model_id: str    # id filled into backend `model` field; internal only
    backend: str = ""  # gpu | npu
    sidecar: bool = False

    def public(self) -> dict[str, Any]:
        return {
            "id": self.model_id,
            "capability": self.capability,
            "backend": self.backend or None,
            "sidecar": self.sidecar,
        }


@dataclass
class LoadedIndex:
    """Snapshot of what is loaded right now, grouped by capability."""

    by_capability: dict[str, list[LoadedModel]] = field(default_factory=dict)
    chat: list[LoadedModel] = field(default_factory=list)
    stale: bool = False

    def organs(self, capability: str) -> list[LoadedModel]:
        return list(self.by_capability.get(capability, []))

    def ready(self, capability: str) -> bool:
        return bool(self.by_capability.get(capability))


def _capability_of(entry: dict[str, Any], *, sidecar: bool) -> str | None:
    if sidecar:
        # /admin/models sidecar rows carry spec task directly.
        return normalize_capability(str(entry.get("task") or ""))
    task = str(entry.get("task") or "")
    if task:
        return normalize_capability(task)
    return normalize_capability(str(entry.get("capability") or ""))


class ModelRegistry:
    """Fetches and merges backend loaded-lists; owns selection policy."""

    def __init__(self, backend: Any) -> None:
        self._backend = backend
        self._cache: LoadedIndex | None = None

    async def fetch(self, *, settings: ServerSettings) -> LoadedIndex:
        """Fresh-lookup semantics (spec 3.2): every call re-queries."""
        try:
            index = await self._fetch_fresh()
            self._cache = index
            return index
        except Exception:
            if self._cache is not None:
                stale = LoadedIndex(
                    by_capability=dict(self._cache.by_capability),
                    chat=list(self._cache.chat),
                    stale=True,
                )
                return stale
            raise

    async def _fetch_fresh(self) -> LoadedIndex:
        models_payload = await self._backend.list_models()
        admin_payload = await self._backend.admin_models()
        merged: dict[str, LoadedModel] = {}

        for entry in _iter_rows(models_payload, "data"):
            mid = str(entry.get("id") or "")
            if not mid:
                continue
            cap = _capability_of(entry, sidecar=False)
            if cap is None:
                continue
            merged[mid] = LoadedModel(capability=cap, model_id=mid)

        for entry in _iter_rows(admin_payload, "models", "data"):
            mid = str(entry.get("id") or "")
            if not mid:
                continue
            task = str(entry.get("task") or "")
            if task == "chat":
                merged.setdefault(mid, LoadedModel(
                    capability="chat", model_id=mid,
                    backend=str(entry.get("backend") or ""),
                    sidecar=bool(entry.get("sidecar")),
                ))
                continue
            cap = _capability_of(entry, sidecar=bool(entry.get("sidecar")))
            if cap is None:
                continue
            # Admin view wins for sidecar rows (it lists RUNNING asr/tts/decide
            # sidecars that /v1/models omits).
            merged[mid] = LoadedModel(
                capability=cap, model_id=mid,
                backend=str(entry.get("backend") or ""),
                sidecar=bool(entry.get("sidecar")),
            )

        index = LoadedIndex()
        for model in merged.values():
            if model.capability == "chat":
                index.chat.append(model)
            else:
                index.by_capability.setdefault(model.capability, []).append(model)
        for cap in CAPABILITIES:
            index.by_capability.setdefault(cap, [])
            index.by_capability[cap].sort(key=lambda m: m.model_id)
        index.chat.sort(key=lambda m: m.model_id)
        return index

    # -- selection ---------------------------------------------------------
    def resolve(
        self,
        index: LoadedIndex,
        capability: str,
        *,
        settings: ServerSettings,
    ) -> tuple[LoadedModel, bool]:
        """Return (chosen, selected_unloaded).

        Policy (spec section 8): admin-pinned id if loaded, else first
        loaded; pinned-but-unloaded falls back with ``selected_unloaded``.
        Callers must check ``settings.mcp.enabled`` before calling.
        """
        loaded = index.organs(capability)
        if not loaded:
            raise CapabilityUnavailable(
                f"no loaded model for capability '{capability}'",
                hint="load one in the mbufo admin, or check with mbufo_status",
            )
        pinned = settings.mcp.selected_for(capability)
        if pinned:
            for model in loaded:
                if model.model_id == pinned:
                    return model, False
            return loaded[0], True
        return loaded[0], False

    def assert_enabled(self, settings: ServerSettings) -> None:
        if not settings.mcp.enabled:
            raise CapabilityUnavailable(
                "MCP is disabled in mbufo admin (Settings > MCP)",
                hint="enable it there first; mbufo_status still works",
            )


def _iter_rows(payload: Any, *keys: str) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    for key in keys:
        rows = payload.get(key)
        if isinstance(rows, list):
            return [r for r in rows if isinstance(r, dict)]
    return []
