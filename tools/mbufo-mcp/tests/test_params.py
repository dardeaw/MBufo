"""Offline tests for the layer-2 param table (organs/params.py).

Run: .venv/bin/python tests/test_params.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mbufo_mcp.errors import InvalidArgs  # noqa: E402
from mbufo_mcp.organs.params import (  # noqa: E402
    defaults_for,
    resolve_params,
    schema_export,
    validate_card_params,
)


def _raises(fn) -> None:
    try:
        fn()
    except InvalidArgs:
        return
    raise AssertionError("expected InvalidArgs")


def test_resolve_defaults_and_overrides():
    # Per-card image defaults (Z-Image = 9, FLUX = 4, GPU DiT fallback = 40)
    eff_z, using = resolve_params("image_generation", None, model_id="z-image-turbo-npu")
    assert using is True
    assert eff_z["steps"] == 9 and eff_z["size"] == "1024x1024" and eff_z["quality"] == "auto" and eff_z["seed"] == -1
    assert eff_z["guidance_scale"] == 0.0 and eff_z["negative_prompt"] == ""

    eff_f, _ = resolve_params("image_generation", None, model_id="flux2-klein-4b-npu")
    assert eff_f["steps"] == 4 and eff_f["guidance_scale"] == 1.0 and eff_f["size"] == "1024x1024"

    eff_m, _ = resolve_params("image_generation", None, model_id="moss-image-sft-npu")
    assert eff_m["steps"] == 12 and eff_m["guidance_scale"] == 3.0

    eff_g, _ = resolve_params("image_generation", None, model_id="qwen-image-2.1")
    assert eff_g["steps"] == 40 and eff_g["guidance_scale"] == 1.0

    eff, using = resolve_params("image_generation", {"steps": 12, "size": "768x768", "seed": 123}, model_id="z-image-turbo-npu")
    assert using is False
    assert eff["steps"] == 12 and eff["size"] == "768x768" and eff["seed"] == 123

    eff, _ = resolve_params("tts", {})
    assert eff["language"] == "english" and eff["seed"] == 42 and eff["max_new_tokens"] == 3000
    assert eff["temperature"] == 0.9 and eff["top_p"] == 1.0 and eff["top_k"] == 50 and eff["repetition_penalty"] == 1.05

    eff, _ = resolve_params("vision", {"max_tokens": 1024})
    assert eff["max_tokens"] == 1024

    eff, _ = resolve_params("asr", {"language": "zh"})
    assert eff["language"] == "zh" and eff["response_format"] == "json" and eff["max_tokens"] == 256


def test_validate_rejects_bad_values():
    assert validate_card_params("image_generation", {"steps": 4, "size": "768x768", "seed": -1}) == {
        "steps": 4, "size": "768x768", "seed": -1
    }
    _raises(lambda: validate_card_params("image_generation", {"steps": 1}))      # below lo
    _raises(lambda: validate_card_params("image_generation", {"seed": -2}))      # below lo (-1)
    _raises(lambda: validate_card_params("image_generation", {"size": "999x999"}))
    _raises(lambda: validate_card_params("image_generation", {"steps": "4"}))    # wrong type
    _raises(lambda: validate_card_params("image_generation", {"nope": 1}))       # unknown key
    _raises(lambda: validate_card_params("tts", {"greedy": "yes"}))              # bool strict
    _raises(lambda: validate_card_params("asr", {"response_format": "xml"}))     # enum
    _raises(lambda: validate_card_params("decide", {"anything": 1}))             # empty table
    assert validate_card_params("decide", None) == {}


def test_schema_export_shape():
    exported = schema_export()
    caps = exported["capabilities"]
    assert set(caps) == {"image_generation", "tts", "asr", "vision", "ocr", "decide", "embedding", "reranker"}
    size = next(p for p in caps["image_generation"] if p["key"] == "size")
    assert size["kind"] == "enum" and size["default"] == "1024x1024" and "512x512" in size["enum"]
    steps = next(p for p in caps["image_generation"] if p["key"] == "steps")
    assert steps["kind"] == "int" and steps["min"] == 2 and steps["max"] == 100
    quality = next(p for p in caps["image_generation"] if p["key"] == "quality")
    assert quality["kind"] == "enum" and "high" in quality["enum"]
    greedy = next(p for p in caps["tts"] if p["key"] == "greedy")
    assert greedy["kind"] == "bool"
    assert caps["decide"] == []
    assert "card_default_rules" in exported and "image_generation" in exported["card_default_rules"]


if __name__ == "__main__":
    test_resolve_defaults_and_overrides()
    test_validate_rejects_bad_values()
    test_schema_export_shape()
    print("OK")
