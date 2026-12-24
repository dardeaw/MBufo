"""Per-call context handed to organ handlers.

Carries everything a handler needs without reaching for globals:
resolved settings, backend client, registry snapshot, chosen model,
temp store. Adding a dependency later = one field here, not a refactor.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .backend import MbufoBackend
from .config import ServerSettings
from .media import TempStore
from .registry import LoadedIndex, LoadedModel


@dataclass
class CallContext:
    settings: ServerSettings
    backend: MbufoBackend
    index: LoadedIndex
    chosen: LoadedModel | None = None
    selected_unloaded: bool = False
    temp: TempStore | None = None
    args: dict[str, Any] = field(default_factory=dict)
    # Layer-2 params already resolved for this call (see organs/params.py).
    card_params: dict[str, Any] = field(default_factory=dict)
    using_default_params: bool = False

    @property
    def model_id(self) -> str:
        return self.chosen.model_id if self.chosen else ""

    def param(self, key: str, default: Any = None) -> Any:
        return self.card_params.get(key, default)

    def require_temp(self) -> TempStore:
        if self.temp is None:
            self.temp = TempStore(self.settings.tmp_root)
        return self.temp
