"""Parameter table — the SINGLE source of truth for layer-2 (per-card) params.

Spec section 8.1. Three readers share this one definition:
  1. Admin UI (Settings > MCP Server) — renders controls from the exported
     ``params.schema.json`` (int/float->number box, enum->dropdown,
     bool->switch, str->text box). The frontend never hard-codes fields.
  2. POST /admin/settings validation — every ``organs[cap][model_id]`` key is
     checked against ``params.schema.json`` (unknown key / wrong type / out of
     range -> 400).
  3. Adapters — ``resolve_params`` merges layer-2 settings over layer-3
     defaults (including per-card family defaults). Handlers only call that one
     function.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from ..errors import InvalidArgs

Kind = Literal["int", "float", "str", "enum", "bool"]


@dataclass(frozen=True)
class ParamDef:
    key: str                       # backend field name
    label: str                     # UI label
    kind: Kind
    default: Any = None            # layer-3 fallback; None = omit when unset
    lo: float | None = None
    hi: float | None = None
    enum: tuple[str, ...] | None = None
    help: str = ""

    def to_ui_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "key": self.key,
            "label": self.label,
            "kind": self.kind,
            "default": self.default,
            "help": self.help,
        }
        if self.lo is not None:
            out["min"] = self.lo
        if self.hi is not None:
            out["max"] = self.hi
        if self.enum is not None:
            out["enum"] = list(self.enum)
        return out

    def coerce(self, value: Any) -> Any:
        """Validate + normalize one admin-supplied value. Raises InvalidArgs."""
        if self.kind == "bool":
            if not isinstance(value, bool):
                raise InvalidArgs(f"'{self.key}' must be true/false")
            return value
        if self.kind == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                raise InvalidArgs(f"'{self.key}' must be an integer")
            self._check_range(value)
            return value
        if self.kind == "float":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InvalidArgs(f"'{self.key}' must be a number")
            num = float(value)
            self._check_range(num)
            return num
        if self.kind == "enum":
            if value not in (self.enum or ()):
                raise InvalidArgs(f"'{self.key}' must be one of {list(self.enum or ())}")
            return value
        # str
        if not isinstance(value, str):
            raise InvalidArgs(f"'{self.key}' must be a string")
        return value

    def _check_range(self, num: float) -> None:
        if self.lo is not None and num < self.lo:
            raise InvalidArgs(f"'{self.key}' must be >= {self.lo}")
        if self.hi is not None and num > self.hi:
            raise InvalidArgs(f"'{self.key}' must be <= {self.hi}")


# --- per-capability layer-2 knobs -------------------------------------------
# decide / embedding / reranker / ocr intentionally have none (honest empty).

IMAGE_PARAMS: tuple[ParamDef, ...] = (
    ParamDef("size", "Resolution (Size)", "enum", default="auto",
             enum=("auto", "512x512", "768x768", "1024x1024", "1024x768", "768x1024"),
             help="Default WIDTHxHEIGHT when caller omits size ('auto' = the engine's default for the loaded model)"),
    ParamDef("steps", "Steps", "int", default=9, lo=2, hi=100,
             help="Fewer = faster; FLUX default 4, Z-Image default 5 (NPU) or 9 (GPU), MOSS default 12, GPU DiT default 40"),
    ParamDef("guidance_scale", "Guidance Scale", "float", default=0.0, lo=0.0, hi=30.0,
             help="FLUX default 1.0; Z-Image default 0.0 (ignored by distilled Z-Image)"),
    ParamDef("negative_prompt", "Negative Prompt", "str", default="",
             help="Comma-separated elements to avoid"),
    ParamDef("quality", "Quality", "enum", default="auto", enum=("auto", "standard", "high"),
             help="auto = card steps, high = 40 steps"),
    ParamDef("seed", "Seed", "int", default=-1, lo=-1,
             help="-1 = random seed on backend; >= 0 = fixed reproducible seed"),
)

# Per-card default overrides derived from backend defaults (npu_image_backend.cpp /
# image_backend.cpp / mbufo_image_sidecar.py). Exported in params.schema.json so
# Admin UI and runtime resolve_params share the exact same defaults.
IMAGE_CARD_DEFAULT_RULES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("flux", {"steps": 4, "guidance_scale": 1.0}),
    ("z-image-turbo-npu", {"steps": 5, "guidance_scale": 0.0}),
    ("z-image", {"steps": 9, "guidance_scale": 0.0}),
    ("moss-image", {"steps": 12, "guidance_scale": 3.0}),
)
IMAGE_CARD_DEFAULT_FALLBACK: dict[str, Any] = {"steps": 40, "guidance_scale": 1.0}

TTS_PARAMS: tuple[ParamDef, ...] = (
    ParamDef("language", "Language", "str", default="english"),
    ParamDef("seed", "Seed", "int", default=42, lo=0),
    ParamDef("max_new_tokens", "Max New Tokens", "int", default=3000, lo=1, hi=8192),
    ParamDef("temperature", "Temperature", "float", default=0.9, lo=0.0, hi=2.0),
    ParamDef("top_p", "Top-P", "float", default=1.0, lo=0.0, hi=1.0),
    ParamDef("top_k", "Top-K", "int", default=50, lo=0),
    ParamDef("repetition_penalty", "Repetition Penalty", "float", default=1.05, lo=0.1, hi=10.0),
    ParamDef("greedy", "Greedy Decoding", "bool", default=False,
             help="Deterministic decoding (disables sampling)"),
)

ASR_PARAMS: tuple[ParamDef, ...] = (
    ParamDef("language", "Language (blank = auto)", "str", default=""),
    ParamDef("response_format", "Response Format", "enum", default="json",
             enum=("json", "text", "verbose_json")),
    ParamDef("max_tokens", "Max Tokens", "int", default=256, lo=1, hi=512),
)

VISION_PARAMS: tuple[ParamDef, ...] = (
    ParamDef("max_tokens", "Max Tokens", "int", default=512, lo=1, hi=1536,
             help="Default max tokens when caller omits max_tokens"),
)

PARAM_TABLE: dict[str, tuple[ParamDef, ...]] = {
    "image_generation": IMAGE_PARAMS,
    "tts": TTS_PARAMS,
    "asr": ASR_PARAMS,
    "vision": VISION_PARAMS,
    "ocr": (),
    "decide": (),
    "embedding": (),
    "reranker": (),
}


def table_for(capability: str) -> tuple[ParamDef, ...]:
    return PARAM_TABLE.get(capability, ())


def defaults_for(capability: str, model_id: str = "") -> dict[str, Any]:
    """Return concrete layer-3 defaults for `(capability, model_id)`."""
    defs = table_for(capability)
    out: dict[str, Any] = {pdef.key: pdef.default for pdef in defs}
    if capability == "image_generation" and model_id:
        low = model_id.lower()
        matched = False
        for pattern, overrides in IMAGE_CARD_DEFAULT_RULES:
            if pattern in low:
                out.update(overrides)
                matched = True
                break
        if not matched:
            out.update(IMAGE_CARD_DEFAULT_FALLBACK)
    return out


def schema_export() -> dict[str, Any]:
    """Machine-readable table for the admin UI to render controls from."""
    return {
        "capabilities": {
            cap: [p.to_ui_dict() for p in defs]
            for cap, defs in PARAM_TABLE.items()
        },
        "card_default_rules": {
            "image_generation": {
                "rules": [
                    {"match": pattern, "defaults": dict(overrides)}
                    for pattern, overrides in IMAGE_CARD_DEFAULT_RULES
                ],
                "fallback": dict(IMAGE_CARD_DEFAULT_FALLBACK),
            }
        },
    }


def validate_card_params(capability: str, raw: Any) -> dict[str, Any]:
    """Validate one ``organs[cap][model_id]`` value. Raises InvalidArgs."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise InvalidArgs(f"organs.{capability} entries must be objects")
    defs = {p.key: p for p in table_for(capability)}
    out: dict[str, Any] = {}
    for key, value in raw.items():
        pdef = defs.get(key)
        if pdef is None:
            allowed = ", ".join(sorted(defs)) or "(none)"
            raise InvalidArgs(f"unknown param '{key}' for {capability}; allowed: {allowed}")
        out[key] = pdef.coerce(value)
    return out


def resolve_params(
    capability: str,
    configured: dict[str, Any] | None,
    model_id: str = "",
) -> tuple[dict[str, Any], bool]:
    """Merge layer-2 settings over layer-3 defaults.

    Returns (effective_params, using_defaults). ``using_defaults`` is True
    when the card has NO entry in the admin organs table at all — status
    surfaces it so a human knows to go configure the card. Keys whose
    effective value is None are omitted (backend default applies).
    """
    defs = table_for(capability)
    card_defaults = defaults_for(capability, model_id)
    if configured is None:
        configured, using_defaults = {}, True
    else:
        using_defaults = False
    effective: dict[str, Any] = {}
    for pdef in defs:
        if pdef.key in configured:
            value = pdef.coerce(configured[pdef.key])
        else:
            value = card_defaults.get(pdef.key, pdef.default)
        if value is not None:
            effective[pdef.key] = value
    return effective, using_defaults


def main_export(out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(schema_export(), fh, ensure_ascii=False, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    import sys

    main_export(sys.argv[1] if len(sys.argv) > 1 else "params.schema.json")
