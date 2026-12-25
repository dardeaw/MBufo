"""Configuration layer — single source of truth, no other module reads env/files.

Precedence (spec section 8):
  1. mbufo server_config.json  ``mcp`` block   (admin Settings UI writes this)
  2. environment variables     (local override / fallback when no config file)
  3. built-in defaults

The MCP server re-reads the file on every tools/list and tools/call, so edits
made in the admin UI take effect without restarting the MCP process.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

# Capability keys used across the whole package. ``chat`` is intentionally
# absent: it never gets a tool (spec principle 7 / section 11).
CAPABILITIES = (
    "image_generation",
    "asr",
    "tts",
    "decide",
    "embedding",
    "reranker",
    "ocr",
    "vision",
)

# Maps admin-registry task strings and /v1/models capability strings onto the
# six organ capabilities above.
TASK_ALIASES = {
    "image_generation": "image_generation",
    "image": "image_generation",
    "asr": "asr",
    "audio_asr": "asr",
    "audio": "asr",  # registry ClassifyModelCapabilities uses "audio" for ASR GGUFs
    "tts": "tts",
    "audio_tts": "tts",
    "decide": "decide",
    "embedding": "embedding",
    "embed": "embedding",
    "reranker": "reranker",
    "reranking": "reranker",
    "ocr": "ocr",
    "vision": "vision",
}


def normalize_capability(raw: str) -> str | None:
    return TASK_ALIASES.get((raw or "").strip().lower())


def default_config_path() -> Path:
    override = os.environ.get("MBUFO_CONFIG_FILE", "").strip()
    if override:
        return Path(override)
    config = Path.home() / ".config" / "mbufo" / "server_config.json"
    if config.is_file():
        return config
    # Without MBUFO_CONFIG_FILE the engine keeps its settings in the cache root.
    cache = Path.home() / ".cache" / "mbufo" / "server_config.json"
    return cache if cache.is_file() else config


def default_tmp_root() -> Path:
    base = Path(tempfile.gettempdir()) if os.name == "nt" else Path("/tmp")
    return base / "mbufo-mcp"


@dataclass(frozen=True)
class McpSettings:
    """Resolved MCP settings (admin switch + per-capability selection + HTTP config)."""

    enabled: bool = True
    video_enabled: bool = False
    auth_header: str = ""
    timeout_sec: int = 660
    http_port: int = 8742
    selected: dict[str, str] = field(default_factory=dict)
    # organs[capability][model_id] -> per-card layer-2 params (admin-tuned).
    # Parsed leniently here (bad entries ignored); strict validation lives
    # in organs/params.validate_card_params for the admin write path.
    organs: dict[str, dict[str, dict]] = field(default_factory=dict)

    def selected_for(self, capability: str) -> str:
        return (self.selected.get(capability) or "").strip()

    def organ_params(self, capability: str, model_id: str) -> dict | None:
        """Configured layer-2 params for one card, or None if not configured."""
        per_cap = self.organs.get(capability)
        if not isinstance(per_cap, dict):
            return None
        entry = per_cap.get(model_id)
        return entry if isinstance(entry, dict) else None


@dataclass(frozen=True)
class ServerSettings:
    """Everything the process needs, resolved once per request."""

    base_url: str = "http://127.0.0.1:8741"
    api_key: str = ""
    tmp_root: Path = field(default_factory=default_tmp_root)
    video_env_enabled: bool = False
    mcp: McpSettings = field(default_factory=McpSettings)
    config_path: Path = field(default_factory=default_config_path)

    @property
    def video_active(self) -> bool:
        # Both gates must be open (spec section 7/8): admin video_enabled
        # AND the MBUFO_MCP_ENABLE_VIDEO env flag. Engine is not ready yet,
        # so both default to false and the tool is never registered.
        return self.mcp.video_enabled and self.video_env_enabled


def _parse_organs_block(raw: object) -> dict[str, dict[str, dict]]:
    if not isinstance(raw, dict):
        return {}
    organs: dict[str, dict[str, dict]] = {}
    for cap in CAPABILITIES:
        per_cap = raw.get(cap)
        if not isinstance(per_cap, dict):
            continue
        cards: dict[str, dict] = {}
        for model_id, entry in per_cap.items():
            if isinstance(model_id, str) and isinstance(entry, dict):
                cards[model_id] = entry
        if cards:
            organs[cap] = cards
    return organs


def _parse_mcp_block(raw: object) -> McpSettings:
    if not isinstance(raw, dict):
        return McpSettings()
    selected_raw = raw.get("selected")
    selected: dict[str, str] = {}
    if isinstance(selected_raw, dict):
        for cap in CAPABILITIES:
            val = selected_raw.get(cap, "")
            selected[cap] = val if isinstance(val, str) else ""
    raw_auth = raw.get("auth_header")
    auth_header = raw_auth.strip() if isinstance(raw_auth, str) else ""
    raw_to = raw.get("timeout_sec")
    timeout_sec = int(raw_to) if isinstance(raw_to, (int, float)) and 10 <= int(raw_to) <= 3600 else 660
    raw_port = raw.get("http_port")
    http_port = int(raw_port) if isinstance(raw_port, (int, float)) and 1025 <= int(raw_port) <= 65535 else 8742
    return McpSettings(
        enabled=raw.get("enabled", True) is True,
        video_enabled=raw.get("video_enabled") is True,
        auth_header=auth_header,
        timeout_sec=timeout_sec,
        http_port=http_port,
        selected=selected,
        organs=_parse_organs_block(raw.get("organs")),
    )


def load_settings(config_path: Path | None = None) -> ServerSettings:
    """Resolve settings from env + admin config file. Never raises."""
    path = config_path or default_config_path()
    mcp = McpSettings()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "mcp" in data:
            mcp = _parse_mcp_block(data.get("mcp"))
    except FileNotFoundError:
        pass  # nothing configured yet: defaults apply
    except (OSError, ValueError):
        mcp = McpSettings(enabled=False)  # the admin switch cannot be read

    base_url = os.environ.get("MBUFO_BASE_URL", "").strip() or "http://127.0.0.1:8741"
    tmp_env = os.environ.get("MBUFO_MCP_TMPDIR", "").strip()
    tmp_root = Path(tmp_env) if tmp_env else default_tmp_root()
    video_env = os.environ.get("MBUFO_MCP_ENABLE_VIDEO", "").strip().lower() in (
        "1", "true", "yes", "on",
    )
    return ServerSettings(
        base_url=base_url.rstrip("/"),
        api_key=os.environ.get("MBUFO_API_KEY", ""),
        tmp_root=tmp_root,
        video_env_enabled=video_env,
        mcp=mcp,
        config_path=path,
    )
