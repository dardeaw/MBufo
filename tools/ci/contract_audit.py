#!/usr/bin/env python3
"""Read-only contract audit & P0 baseline generator for MBufo.

Scans source files directly (no build artifacts or GPUs needed) and produces:
  - P0-1: MixedBatchRefused throw/catch sites, bool* refused out-params,
    and MBUFO_RUNNER_* macro sites.
  - P0-2: Unique MBUFO_* environment variables read via getenv() in src/,
    classified as diagnostic vs behavioral.
  - P0-3: Architecture dispatch branches in src/cli/serve/inference_backend.cpp,
    cross-checked against model_mapping.json.
  - Guard checks (B3 blocked-KV codec bypasses, B18 header #ifdef data members).
  - Baseline cross-checks (B1 production gate wiring, ReasoningBudgetTags,
    B19 pinned_copy staging duplicates).
  - Full LLM (13 engines) + non-LLM modality matrix (applicable vs N/A).

Usage:
  python3 tools/ci/contract_audit.py [--repo ROOT] [--format summary|json|markdown] [--check] [--out FILE]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

DIAGNOSTIC_ENV_RE = re.compile(
    r"(LOG|TRACE|DEBUG|DBG|DUMP|PROF|PROFILE|TIMING|BENCH|VALIDATE|CHECK|"
    r"VERBOSE|STATS|PRINT|INSPECT|AUDIT|ASSERT)",
    re.IGNORECASE,
)

# 13 GPU LLM engines + non-LLM modalities for complete matrix coverage.
LLM_ENGINES = [
    {
        "engine": "deepseek_v4_flash",
        "arch": "deepseek4",
        "adapter": "src/models/deepseek_v4_flash/engine_adapter.hpp",
        "runner": "src/cli/serve/runners/deepseek_runner.cpp",
        "moe_expected": True,
    },
    {
        "engine": "deepseek41flash",
        "arch": "deepseek41",
        "adapter": None,
        "runner": "src/cli/serve/runners/deepseek41_runner.cpp",
        "moe_expected": True,
    },
    {
        "engine": "hy4_flash",
        "arch": "hy_v4_flash",
        "adapter": "src/models/hy4_flash/engine_adapter.hpp",
        "runner": "src/cli/serve/runners/hy4_flash_runner.cpp",
        "moe_expected": True,
    },
    {
        "engine": "gemma4",
        "arch": "gemma4",
        "adapter": "src/models/gemma4/engine_adapter.hpp",
        "runner": "src/cli/serve/runners/gemma4_runner.cpp",
        "moe_expected": True,
    },
    {
        "engine": "glimmer",
        "arch": "muse-glimmer",
        "adapter": "src/models/glimmer/engine_adapter.hpp",
        "runner": "src/cli/serve/runners/glimmer_runner.cpp",
        "moe_expected": False,
    },
    {
        "engine": "gptoss",
        "arch": "gpt-oss",
        "adapter": "src/models/gptoss/engine_adapter.hpp",
        "runner": "src/cli/serve/runners/gptoss_runner.cpp",
        "moe_expected": True,
    },
    {
        "engine": "inkling",
        "arch": "inkling2",
        "adapter": "src/models/inkling/engine_adapter.hpp",
        "runner": "src/cli/serve/runners/inkling_runner.cpp",
        "moe_expected": True,
    },
    {
        "engine": "flint",
        "arch": "flint",
        "adapter": None,
        "runner": "src/cli/serve/runners/flint_runner.cpp",
        "moe_expected": True,
    },
    {
        "engine": "laguna",
        "arch": "laguna",
        "adapter": "src/models/laguna/engine_adapter.hpp",
        "runner": "src/cli/serve/runners/laguna_runner.cpp",
        "moe_expected": True,
    },
    {
        "engine": "lfm3",
        "arch": "lfm3",
        "adapter": "src/models/lfm3/engine_adapter.hpp",
        "runner": "src/cli/serve/runners/lfm3_runner.cpp",
        "moe_expected": False,
    },
    {
        "engine": "llama",
        "arch": "llama",
        "adapter": "src/models/llama/engine_adapter.hpp",
        "runner": "src/cli/serve/runners/llama_runner.cpp",
        "moe_expected": False,
    },
    {
        "engine": "nemochonk",
        "arch": "nemochonk",
        "adapter": None,
        "runner": "src/cli/serve/runners/nemochonk_runner.cpp",
        "moe_expected": True,
    },
    {
        "engine": "qwen",
        "arch": "qwen4/qwen35",
        "adapter": "src/models/qwen/engine_adapter.hpp",
        "runner": "src/cli/serve/runners/qwen_runner.cpp",
        "moe_expected": False,
    },
    {
        "engine": "qwen35moe",
        "arch": "qwen4moe",
        "adapter": "src/models/qwen/engine_adapter.hpp",
        "runner": "src/cli/serve/runners/qwen_runner.cpp",
        "moe_expected": True,
    },
    {
        "engine": "qwen38_flash_next",
        "arch": "qwen4exp",
        "adapter": "src/models/qwen38_flash_next/engine_adapter.hpp",
        "runner": "src/cli/serve/runners/flash_next_runner.cpp",
        "moe_expected": True,
    },
]

NON_LLM_MODALITIES = [
    {"modality": "dit", "engines": ["flux", "zimage", "qwen_image_21"], "contract_interface": "DitPipeline", "llm_contracts": "N/A"},
    {"modality": "asr", "engines": ["qwen3_asr"], "contract_interface": "AsrPipeline", "llm_contracts": "N/A"},
    {"modality": "tts", "engines": ["qwen3_tts"], "contract_interface": "TtsPipeline", "llm_contracts": "N/A"},
    {"modality": "embedding", "engines": ["bge_m3", "embeddinggemma2", "qwen_embed"], "contract_interface": "EmbeddingRunner", "llm_contracts": "N/A"},
    {"modality": "rerank", "engines": ["bge_reranker", "qwen_rerank"], "contract_interface": "RerankRunner", "llm_contracts": "N/A"},
    {"modality": "npu", "engines": ["npu_thinker", "npu_talker", "npu_dit", "npu_encoder"], "contract_interface": "INpuServable/NpuEngine", "llm_contracts": "N/A (parallel runtime)"},
]

FEATURE_IF_RE = re.compile(r"^\s*#\s*if(?:def|ndef)?\b.*\b(MBUFO_ENABLE_[A-Z0-9_]+|ENGINE_ENABLE_[A-Z0-9_]+)\b")
ENDIF_RE = re.compile(r"^\s*#\s*endif\b")
ELSE_RE = re.compile(r"^\s*#\s*(?:else|elif)\b")
DECL_END_RE = re.compile(r";\s*(?://.*)?$")
FUNC_LOOKALIKE_RE = re.compile(r"\)\s*(?:const|noexcept|override|final|\s)*(?:=\s*(?:0|default|delete)\s*)?;")

MAX_KV_CODEC_GRANDFATHERED = 55
MAX_BEHAVIORAL_ENV_VARS = 164
MAX_B19_LEGACY_STAGING_HITS = 2
MAX_L0_ENGINE_ADAPTERS = 11
MAX_SNAPSHOT_BLOB_RUNNERS = 10
# Formal exemptions for LLM runners allowed to omit prompt cache (snapshot +
# prefix_reuse + fork). Currently empty: all 13 GPU LLM runners must implement
# either UsesComponentCache() or ISnapshotCapable and advertise all three flags.
PROMPT_CACHE_EXEMPT_RUNNERS: dict[str, str] = {}
MIN_REGISTERED_DRAFT_BACKENDS = 7
# B10 verified: ds41/ds4 sampling.cpp (40 lines each) are thin C-ABI wrappers
# delegating to mbufo::sampling::BuildDistribution(...).Sample(); minimax_h3
# and qwen3_tts are acoustic samplers (LLM N/A).
ALLOWED_PRIVATE_SAMPLING_FILES = (
    "src/models/deepseek41flash/runtime/sampling.cpp",
    "src/models/deepseek_v4_flash/runtime/sampling.cpp",
    "src/models/minimax_h3/sampling.cpp",
    "src/models/qwen3_tts/sampling.cpp",
)
ALLOWED_PRIVATE_TOOL_SCANNER_FILES = (
    "src/models/deepseek41flash/tool_calls.cpp",
    "src/models/deepseek_v4_flash/tool_calls.cpp",
    "src/models/hy4_flash/tool_calls.cpp",
)
REGISTERED_TOOL_FORMAT_DIALECTS = {
    "kQwen": "QwenDialect",
    "kDeepSeek": "DeepSeekDialect",
    "kGemma": "GemmaDialect",
    "kAtem": "AtemDialect",
    "kMistral": "MistralDialect",
    "kInkling": "InklingDialect",
    "kHarmony": "HarmonyDialect",
    "kLlama": "LlamaDialect",
    "kJson": "JsonDialect",
    "kFlint": "QwenDialect",
}
ALLOWED_DRAFT_BACKEND_CLASSES = (
    # Registered via RegisterDraftBackend() (5):
    "FlashNextMtpDraftBackend",
    "GemmaMtpDraftBackend",
    "GlimmerDflashDraftBackend",
    "QwenDFlashGpuDraftBackend",
    "QwenMtpGpuDraftBackend",
    # Known unregistered / session-bound draft backends (3, tracked under B8):
    "DflyDraftBackend",
    "DsparkModel",
    "NemoChonkMtpDraftBackend",
)
# Where each drafter keeps its attention context, as (storage, file, evidence):
#   shared  - reads the target's KV or keeps none
#   window  - own rows, bounded by the attention window
#   context - own rows for every context token
# The evidence is code that must still be in the file.
DRAFT_KV_STORAGE: dict[str, tuple[str, str, str]] = {
    "FlashNextMtpDraftBackend": (
        "context",
        "src/models/qwen38_flash_next/kernels/rocm/executor.cpp",
        "KvKeyBlockBytes(options_)",
    ),
    "GemmaMtpDraftBackend": (
        "shared", "src/models/gemma4/mtp.hip.cpp", "target.sliding_window"),
    "GlimmerDflashDraftBackend": (
        "context", "src/models/glimmer/draft_engine.cpp", "kv_row_bytes"),
    "QwenDFlashGpuDraftBackend": (
        "window",
        "src/models/qwen/hip/dflash/executor.cpp",
        "std::min(max_context_, df_cfg.sliding_window)",
    ),
    "QwenMtpGpuDraftBackend": (
        "context", "src/models/qwen/hip/mtp/executor.cpp", "max_context_"),
    "DflyDraftBackend": (
        "shared", "src/models/hy4_flash/dfly_drafter.hpp", "BindSharedKv("),
    "DsparkModel": (
        "window",
        "src/models/inkling/dspark.hip",
        "std::min(max_context, EagleWindow(mi, i) + kEagleRingSlack)",
    ),
    "NemoChonkMtpDraftBackend": (
        "shared", "src/models/nemochonk/nemochonk_speculative.cpp", "MtpDraft"),
}
MAX_FULL_CONTEXT_DRAFT_KV = 3

_CPP_COMMENT_OR_STR_RE = re.compile(
    r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"',
    re.DOTALL,
)
_EMPTY_NO_REASON_RE = re.compile(r'ContinuationFeature::No\s*\(\s*""\s*\)')
_EMPTY_KV_REASON_RE = re.compile(
    r'\b(?:private_reason|split_k_reason|fallback_reason|baseline_gap_reason)\s*=\s*""'
)
_RUNNER_BIDIR_CAPS = (
    ("MixedBatchOps", ("mixed_prefill_decode",)),
    ("BatchedDecodeOps", ("batched_multi_token_decode",)),
    (
        "CooperativePrefillOps",
        ("layered_prefill", "prefill_poll", "prefill_rollback", "prefill_marks"),
    ),
)


def load_kv_codec_module(repo: Path):
    spec = importlib.util.spec_from_file_location(
        "check_kv_codec", repo / "tools/ci/check-kv-codec.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scan_kv_codec(repo: Path) -> dict:
    mod = load_kv_codec_module(repo)
    violations = []
    grandfathered = []
    for path, rel in mod.iter_files(repo):
        if rel == mod.ALLOW_HEADER:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for name, pat, msg in mod.RULES:
            for m in pat.finditer(text):
                line = text.count("\n", 0, m.start()) + 1
                entry = {"file": rel, "line": line, "rule": name, "message": msg}
                if rel in mod.GRANDFATHERED:
                    entry["reason"] = mod.GRANDFATHERED[rel]
                    grandfathered.append(entry)
                else:
                    violations.append(entry)
    return {
        "violation_count": len(violations),
        "violations": violations,
        "grandfathered_hit_count": len(grandfathered),
        "grandfathered_files": sorted(set(mod.GRANDFATHERED.keys())),
    }


def scan_header_ifdef_members(repo: Path) -> list[dict]:
    """Detect feature-flag #ifdef blocks wrapping non-function data fields inside class/struct."""
    findings = []
    src = repo / "src"
    for p in sorted(src.rglob("*")):
        if p.suffix not in {".hpp", ".h"} or not p.is_file():
            continue
        rel = str(p.relative_to(repo)).replace("\\", "/")
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        brace_depth = 0
        # Track active #ifdef blocks: (is_feature_flag, opened_directly_in_class_body, opened_depth)
        if_stack: list[tuple[bool, bool, int]] = []
        class_depths: list[int] = []
        pending_class = False
        in_block_comment = False
        for lineno, raw in enumerate(lines, 1):
            # Strip comments cleanly for brace & declaration tracking.
            s = raw
            if in_block_comment:
                end_idx = s.find("*/")
                if end_idx == -1:
                    continue
                s = s[end_idx + 2 :]
                in_block_comment = False
            while "/*" in s:
                start_idx = s.find("/*")
                end_idx = s.find("*/", start_idx + 2)
                if end_idx == -1:
                    s = s[:start_idx]
                    in_block_comment = True
                    break
                s = s[:start_idx] + s[end_idx + 2 :]
            code = s.split("//", 1)[0].strip()
            stripped = code

            in_class_body = bool(class_depths and brace_depth == class_depths[-1])
            if FEATURE_IF_RE.match(stripped):
                if_stack.append((True, in_class_body, brace_depth))
                continue
            if stripped.startswith("#if"):
                if_stack.append((False, in_class_body, brace_depth))
                continue
            if ELSE_RE.match(stripped):
                continue
            if ENDIF_RE.match(stripped):
                if if_stack:
                    if_stack.pop()
                continue
            if stripped.startswith("#"):
                continue

            # Ignore inline brace initializer statements when checking class header
            if (
                re.search(r"\b(class|struct)\s+[A-Za-z_][A-Za-z0-9_]*", code)
                and not code.endswith(";")
                and "(" not in code.split("{", 1)[0]
            ):
                pending_class = True

            opens = code.count("{")
            closes = code.count("}")
            if opens and pending_class:
                class_depths.append(brace_depth + 1)
                pending_class = False

            at_class_member_level = bool(class_depths and brace_depth == class_depths[-1])
            active_feature = any(
                is_feat and opened_in_class and opened_depth == brace_depth
                for is_feat, opened_in_class, opened_depth in if_stack
            )
            if at_class_member_level and active_feature and code and DECL_END_RE.search(code):
                if not (
                    code.startswith("friend ")
                    or code.startswith("using ")
                    or code.startswith("typedef ")
                    or code.startswith("static constexpr ")
                    or code.startswith("return ")
                    or FUNC_LOOKALIKE_RE.search(code)
                ):
                    findings.append({
                        "file": rel,
                        "line": lineno,
                        "declaration": code,
                    })

            brace_depth = max(0, brace_depth + opens - closes)
            while class_depths and brace_depth < class_depths[-1]:
                class_depths.pop()
    return findings


def scan_p0_exceptions(repo: Path) -> dict:
    src = repo / "src"
    mbr_sites = []
    refused_sites = []
    macro_sites = []
    for p in sorted(src.rglob("*")):
        if not p.is_file() or p.suffix not in {".hpp", ".h", ".cpp", ".hip", ".cu"}:
            continue
        rel = str(p.relative_to(repo)).replace("\\", "/")
        for idx, line in enumerate(
            p.read_text(encoding="utf-8", errors="replace").splitlines(), 1
        ):
            s = line.strip()
            if "MixedBatchRefused" in line:
                kind = "comment" if s.startswith("//") else (
                    "definition" if ("struct MixedBatchRefused" in line or "class MixedBatchRefused" in line)
                    else ("catch" if "catch" in line else ("throw" if "throw" in line else "other"))
                )
                category = (
                    "true-bug-or-contract"
                    if kind == "definition" or "contract" in s.lower()
                    else ("normal-route" if kind in {"throw", "catch"} else "comment")
                )
                mbr_sites.append({
                    "file": rel,
                    "line": idx,
                    "kind": kind,
                    "category": category,
                    "text": s[:140],
                })
            if re.search(r"bool\s*\*\s*[a-zA-Z_]*refused", line):
                refused_sites.append({"file": rel, "line": idx, "text": s[:140]})
            m = re.search(r"\b(MBUFO_RUNNER_[A-Z0-9_]+)\b", line)
            if m and not s.startswith("//") and not s.startswith("#define"):
                macro_sites.append({
                    "file": rel,
                    "line": idx,
                    "macro": m.group(1),
                })
    return {
        "mixed_batch_refused_total": len(mbr_sites),
        "mixed_batch_refused_throw_catch": sum(1 for x in mbr_sites if x["kind"] in {"throw", "catch"}),
        "mixed_batch_refused_sites": mbr_sites,
        "refused_out_param_total": len(refused_sites),
        "refused_out_param_files": sorted(set(x["file"] for x in refused_sites)),
        "refused_out_param_sites": refused_sites,
        "runner_macro_total": len(macro_sites),
        "runner_macro_sites": macro_sites,
    }


def scan_p0_envs(repo: Path) -> dict:
    src = repo / "src"
    envs: dict[str, dict] = {}
    total_calls = 0
    for p in sorted(src.rglob("*")):
        if not p.is_file() or p.suffix not in {".hpp", ".h", ".cpp", ".hip", ".cu"}:
            continue
        rel = str(p.relative_to(repo)).replace("\\", "/")
        for idx, line in enumerate(
            p.read_text(encoding="utf-8", errors="replace").splitlines(), 1
        ):
            for m in re.finditer(r'getenv\(\s*"(MBUFO_[^"]+)"', line):
                name = m.group(1)
                total_calls += 1
                entry = envs.setdefault(
                    name,
                    {
                        "name": name,
                        "classification": (
                            "diagnostic" if DIAGNOSTIC_ENV_RE.search(name) else "behavioral"
                        ),
                        "sites": [],
                    },
                )
                entry["sites"].append(f"{rel}:{idx}")
    ordered = [envs[k] for k in sorted(envs)]
    diag = sum(1 for e in ordered if e["classification"] == "diagnostic")
    beh = sum(1 for e in ordered if e["classification"] == "behavioral")
    return {
        "unique_count": len(ordered),
        "total_calls": total_calls,
        "diagnostic_count": diag,
        "behavioral_count": beh,
        "variables": ordered,
    }


def scan_p0_arch_branches(repo: Path) -> dict:
    ib_path = repo / "src/cli/serve/inference_backend.cpp"
    text = ib_path.read_text(encoding="utf-8", errors="replace")
    branches = []
    for idx, line in enumerate(text.splitlines(), 1):
        m = re.search(
            r'(?:GetMetadataString\("general\.architecture"\)|\barchitecture)\s*(?:==|!=)\s*"([^"]+)"',
            line,
        )
        if m:
            branches.append({
                "line": idx,
                "arch": m.group(1),
                "statement": line.strip()[:140],
            })
    table_entries = []
    for idx, line in enumerate(text.splitlines(), 1):
        m = re.search(
            r'\{\s*"([^"]+)"\s*,\s*(?:true|false)\s*,\s*(?:true|false)\s*,\s*&Load[A-Za-z0-9_]+\s*\}',
            line,
        )
        if m:
            table_entries.append({"line": idx, "arch": m.group(1)})
    mapping_path = repo / "model_mapping.json"
    mapping_archs = []
    if mapping_path.is_file():
        data = json.loads(mapping_path.read_text(encoding="utf-8"))
        entries = data if isinstance(data, list) else data.get("models", data.get("entries", []))
        seen = set()
        for item in entries:
            if not isinstance(item, dict):
                continue
            match = item.get("match", {})
            arch = match.get("gguf_arch")
            if isinstance(arch, str) and arch not in seen:
                seen.add(arch)
                mapping_archs.append(arch)
            elif isinstance(arch, list):
                for a in arch:
                    if a not in seen:
                        seen.add(a)
                        mapping_archs.append(a)
    distinct = sorted(set(e["arch"] for e in table_entries) | set(b["arch"] for b in branches))
    return {
        "branch_count": len(branches),
        "table_count": len(table_entries),
        "distinct_arches": distinct,
        "branches": branches,
        "table_entries": table_entries,
        "model_mapping_arches": sorted(mapping_archs),
    }


def scan_baseline_crosschecks(repo: Path) -> dict:
    src = repo / "src"
    enforce_moe_calls = []
    validate_attn_prod = []
    validate_cont_prod = []
    validate_runner_calls = []
    publish_runner_calls = []
    engine_reg_create_prod = []
    pinned_helpers = []
    legacy_staging = []

    for p in sorted(src.rglob("*")):
        if not p.is_file() or p.suffix not in {".hpp", ".h", ".cpp", ".hip", ".cu"}:
            continue
        rel = str(p.relative_to(repo)).replace("\\", "/")
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, line in enumerate(lines, 1):
            if "EnforceMoeContract(" in line and not rel.endswith("moe_contract.hpp"):
                enforce_moe_calls.append(f"{rel}:{idx}")
            if "ValidateAttentionContract(" in line and "core/engine/" not in rel:
                validate_attn_prod.append(f"{rel}:{idx}")
            if "ValidateContinuationContract(" in line and "core/engine/" not in rel:
                validate_cont_prod.append(f"{rel}:{idx}")
            if "ValidateRunnerContracts(" in line and "text_model_runner.hpp" not in rel:
                validate_runner_calls.append(f"{rel}:{idx}")
            if "PublishLoadedTextRunner(" in line and rel == "src/cli/serve/inference_backend.cpp":
                publish_runner_calls.append(f"{rel}:{idx}")
            if "EngineRegistry::Instance().Create(" in line and "core/engine/" not in rel:
                engine_reg_create_prod.append(f"{rel}:{idx}")
            if "pinned_copy.hpp" in line:
                pinned_helpers.append(f"{rel}:{idx}")
            if any(tok in line for tok in ("struct PinnedGuard", "snap_stage_", "staging_")) and rel in {
                "src/cli/serve/runners/glimmer_runner.cpp",
                "src/models/inkling/engine.cpp",
                "src/models/inkling/hip/dspark.hip",
                "src/models/qwen_image_21/hip/kernels.hip",
            }:
                legacy_staging.append(f"{rel}:{idx}")

    runner_dir = repo / "src/cli/serve/runners"
    rb_overrides = []
    for p in sorted(runner_dir.glob("*_runner.cpp")):
        text = p.read_text(encoding="utf-8", errors="replace")
        if "ReasoningBudgetTags()" in text:
            rb_overrides.append(p.name)

    return {
        "b1_gate": {
            "engine_registry_create_prod_calls": engine_reg_create_prod,
            "enforce_moe_contract_prod_calls": enforce_moe_calls,
            "validate_attention_prod_calls": validate_attn_prod,
            "validate_continuation_prod_calls": validate_cont_prod,
            "validate_runner_contracts_calls": validate_runner_calls,
            "publish_loaded_text_runner_calls": publish_runner_calls,
        },
        "reasoning_budget_tags": {
            "base_default": '{"<think>", "</think>", {"</think>"}}',
            "runner_override_count": len(rb_overrides),
            "runner_overrides": rb_overrides,
        },
        "b19_pinned_staging": {
            "pinned_copy_includes": pinned_helpers,
            "remaining_legacy_hits": sorted(set(legacy_staging)),
        },
    }


def build_engine_matrix(repo: Path, kv_grandfathered: set[str]) -> list[dict]:
    rows = []
    adapter_cpp_map = {
        "deepseek_v4_flash": "src/models/deepseek_v4_flash/engine_adapter.cpp",
        "gemma4": "src/models/gemma4/engine_adapter.cpp",
        "glimmer": "src/models/glimmer/engine_adapter.cpp",
        "gptoss": "src/models/gptoss/engine_adapter.cpp",
        "inkling": "src/models/inkling/engine_adapter.cpp",
        "laguna": "src/models/laguna/engine_adapter.cpp",
        "lfm3": "src/models/lfm3/engine_adapter.cpp",
        "llama": "src/models/llama/engine_adapter.cpp",
        "qwen": "src/models/qwen/engine_adapter.cpp",
        "qwen35moe": "src/models/qwen/engine_adapter.cpp",
        "qwen38_flash_next": "src/models/qwen38_flash_next/engine_adapter.cpp",
    }
    for spec in LLM_ENGINES:
        adapter_path = repo / spec["adapter"] if spec["adapter"] else None
        adapter_cpp = (
            repo / adapter_cpp_map[spec["engine"]]
            if spec["engine"] in adapter_cpp_map
            else None
        )
        runner_path = repo / spec["runner"]
        adapter_text = adapter_path.read_text(encoding="utf-8", errors="replace") if adapter_path and adapter_path.is_file() else ""
        adapter_cpp_text = adapter_cpp.read_text(encoding="utf-8", errors="replace") if adapter_cpp and adapter_cpp.is_file() else ""
        runner_text = runner_path.read_text(encoding="utf-8", errors="replace") if runner_path.is_file() else ""

        # Scope adapter check for qwen vs qwen35moe in shared engine_adapter.hpp
        has_attn = "AttentionCapable" in adapter_text
        if spec["engine"] == "qwen":
            has_moe = False
        elif spec["engine"] == "qwen35moe":
            has_moe = "QwenMoeEngineModel" in adapter_text and "MoeCapable" in adapter_text
        else:
            has_moe = "MoeCapable" in adapter_text

        has_cont = "ContinuationCapable" in adapter_text or "Continuation(" in adapter_text
        has_runner_decl = "ContractDeclarations()" in runner_text
        has_attn_decl = "AttentionDeclaration()" in runner_text
        desc_cpp_path = repo / f"src/models/{spec['engine']}/contract_descriptors.cpp"
        desc_cpp_text = (
            desc_cpp_path.read_text(encoding="utf-8", errors="replace")
            if desc_cpp_path.is_file()
            else ""
        )
        has_kv_support = bool(
            re.search(r"\bDescribe\w*KvSupport\b", adapter_text + "\n" + desc_cpp_text + "\n" + runner_text)
        )
        has_split_k = "SplitKOrigin::" in (adapter_cpp_text + "\n" + desc_cpp_text + "\n" + runner_text)
        macros = re.findall(r"\b(MBUFO_RUNNER_[A-Z0-9_]+)\b", runner_text)
        has_rb_override = "ReasoningBudgetTags()" in runner_text

        engine_prefix = f"src/models/{spec['engine'] if spec['engine'] != 'qwen35moe' else 'qwen'}/"
        gf_files = [f for f in kv_grandfathered if f.startswith(engine_prefix)]

        rows.append({
            "engine": spec["engine"],
            "arch": spec["arch"],
            "applicable": True,
            "has_l0_adapter": bool(spec["adapter"]),
            "runner_file": spec["runner"],
            "runner_contract_declarations": has_runner_decl,
            "runner_attention_declaration": has_attn_decl,
            "kv_support": has_kv_support,
            "split_k_origin": has_split_k,
            "l0_attention_capable": has_attn,
            "l0_moe_capable": has_moe if spec["moe_expected"] else "N/A (dense)",
            "l0_continuation_capable": has_cont,
            "runner_macros": macros,
            "reasoning_tags_override": has_rb_override,
            "kv_codec_grandfathered_files": sorted(gf_files),
        })
    return rows


def scan_a2_attention_golden(repo: Path) -> dict:
    golden_path = repo / "tests/contracts/attention_golden.json"
    if not golden_path.is_file():
        return {"present": False, "engine_count": 0, "engines": [], "baseline_ok": 0, "warn_only_gaps": 0}
    data = json.loads(golden_path.read_text(encoding="utf-8"))
    engines = data.get("engines", [])
    serve_text = (repo / "src/cli/serve/serve.cpp").read_text(encoding="utf-8", errors="replace")
    ib_text = (repo / "src/cli/serve/inference_backend.cpp").read_text(encoding="utf-8", errors="replace")
    early_rewrites = (
        len(re.findall(r'\bkv_cache_quant\s*=\s*"q8"\s*;', serve_text))
        + len(re.findall(r'\bspec_kv\s*=\s*"q8"\s*;', serve_text))
    )
    resolve_arch_kv_calls = len(re.findall(r"\bResolveArchKv\(", ib_text))
    resolve_kv_mode_calls = len(re.findall(r"\bResolveKvMode\(", ib_text))
    kv_grid_env_mutations = len(
        re.findall(r'\bSetKvGridEnv\(|setenv\(\s*"MBUFO_KV_', ib_text)
    )
    # Verify every non-encoder LLM loader in kArchLoaders[] invokes ResolveArchKv or ResolveKvMode.
    loader_matches = re.findall(
        r'\{\s*"([^"]+)"\s*,\s*(true|false)\s*,\s*(true|false)\s*,\s*&(Load[A-Za-z0-9_]+)\s*\}',
        ib_text,
    )
    uncovered_llm_loaders = []
    llm_loader_count = 0
    for arch, is_enc, _unused, fn_name in loader_matches:
        if is_enc == "true":
            continue
        llm_loader_count += 1
        fn_pat = re.compile(
            rf"bool\s+InferenceBackend::Impl::{re.escape(fn_name)}\b.*?(?=\nbool\s+InferenceBackend::|\nconst\s+InferenceBackend::|\n#endif)",
            re.DOTALL,
        )
        m_fn = fn_pat.search(ib_text)
        body = m_fn.group(0) if m_fn else ""
        has_kv = ("ResolveArchKv(" in body) or ("ResolveKvMode(" in body)
        if not has_kv and fn_name == "LoadQwen3Arch":
            # GPU path delegates straight into LoadQwenArch(ctx).
            has_kv = "LoadQwenArch(" in body
        if not has_kv:
            uncovered_llm_loaders.append(f"{arch}:{fn_name}")
    baseline_ok = sum(1 for e in engines if e.get("meets_kv_baseline"))
    exempt_engines = []
    unexempt_baseline_gaps = []
    for e in engines:
        if e.get("meets_kv_baseline"):
            continue
        reason = str(e.get("baseline_gap_reason", "")).strip()
        expiry = str(e.get("exemption_expiry", "")).strip()
        if e.get("baseline_exempt") is True and reason and expiry:
            exempt_engines.append(e.get("engine"))
        else:
            unexempt_baseline_gaps.append(e.get("engine"))
    mapping_kv_drift = []
    mm_path = repo / "model_mapping.json"
    if mm_path.is_file():
        mm = json.loads(mm_path.read_text(encoding="utf-8"))
        ag_map = {e.get("engine"): sorted(e.get("kv_native_modes", [])) for e in engines}
        for m in mm.get("models", []):
            if m.get("task") != "chat":
                continue
            eng = m.get("engine")
            if eng not in ag_map:
                continue
            mk = sorted(m.get("kv_cache", []))
            if mk != ag_map[eng]:
                mapping_kv_drift.append(f"{m.get('id')}({eng}): {mk} != {ag_map[eng]}")
    chat_dialect_path = repo / "src/cli/serve/chat_dialect.cpp"
    bare_json_openers = []
    if chat_dialect_path.is_file():
        cd_text = chat_dialect_path.read_text(encoding="utf-8", errors="replace")
        m_open = re.search(r"kJsonOpeners\s*\{([^}]*)\}", cd_text, re.DOTALL)
        if m_open:
            items = re.findall(r'"([^"]+)"', m_open.group(1))
            if len(items) != len(set(items)):
                bare_json_openers.append("duplicate entry in kJsonOpeners")
            for tok in items:
                if tok in ("<tool_call", "<tool_calls"):
                    bare_json_openers.append(f"bare prefix {tok!r} in kJsonOpeners")
    return {
        "present": True,
        "engine_count": len(engines),
        "engine_names": [e.get("engine") for e in engines],
        "baseline_ok": baseline_ok,
        "exempt_count": len(exempt_engines),
        "exempt_engines": exempt_engines,
        "unexempt_baseline_gaps": unexempt_baseline_gaps,
        "mapping_kv_drift": mapping_kv_drift,
        "bare_json_openers": bare_json_openers,
        "warn_only_gaps": len(engines) - baseline_ok,
        "serve_early_kv_rewrites": early_rewrites,
        "resolve_arch_kv_calls": resolve_arch_kv_calls,
        "resolve_kv_mode_calls": resolve_kv_mode_calls,
        "kv_grid_env_mutations": kv_grid_env_mutations,
        "llm_loader_count": llm_loader_count,
        "uncovered_llm_loaders": uncovered_llm_loaders,
    }


def scan_a3_execution(repo: Path) -> dict:
    hdr = (repo / "src/cli/serve/text_model_runner.hpp").read_text(encoding="utf-8", errors="replace")
    cpp = (repo / "src/cli/serve/text_model_runner.cpp").read_text(encoding="utf-8", errors="replace")
    sched = (repo / "src/cli/serve/text_generation_scheduler.cpp").read_text(encoding="utf-8", errors="replace")
    batch_hpp = (repo / "src/core/engine/engine_batch.hpp").read_text(encoding="utf-8", errors="replace")
    ifaces = [
        name
        for name in (
            "MixedBatchCapable",
            "JointPrefillCapable",
            "BatchedDecodeCapable",
            "BatchedAdvanceCapable",
            "CooperativePrefillCapable",
        )
        if f"class {name}" in hdr
    ]
    ops_counts = {}
    for op in ("MixedBatchOps", "JointPrefillOps", "BatchedDecodeOps", "BatchedAdvanceOps", "CooperativePrefillOps"):
        count = 0
        for spec in LLM_ENGINES:
            runner_path = repo / spec["runner"]
            if runner_path.is_file() and f"{op}()" in runner_path.read_text(encoding="utf-8", errors="replace"):
                count += 1
        ops_counts[op] = count
    return {
        "batch_exec_status_enum": "enum class BatchExecStatus" in batch_hpp,
        "b_interfaces": ifaces,
        "runner_plan_struct": "struct RunnerPlan" in hdr,
        "probe_runner_defined": "RunnerPlan ProbeRunner(" in cpp,
        "scheduler_uses_runner_plan": "runner_plan" in sched,
        "runner_ops_coverage": ops_counts,
    }


def _strip_cpp_comments(text: str) -> str:
    return _CPP_COMMENT_OR_STR_RE.sub(
        lambda m: m.group(0) if m.group(0).startswith('"') else " ",
        text,
    )


def _cap_assignments(code: str, field: str) -> list[str]:
    pat = re.compile(
        rf"(?:^|[\s{{.,]){re.escape(field)}\s*=\s*([^,;\n}}]+)"
    )
    return [m.group(1).strip() for m in pat.finditer(code)]


def scan_runner_oop_contracts(repo: Path) -> dict:
    """Verify runner OOP overrides, Descriptor() <-> *Ops() parity, and reason strings."""
    runners_dir = repo / "src/cli/serve/runners"
    runner_files = (
        sorted(runners_dir.glob("*_runner.cpp")) if runners_dir.is_dir() else []
    )
    registered_runners = {spec["runner"] for spec in LLM_ENGINES}
    unregistered = []
    violations = []
    empty_reason_hits = []
    runners_checked = []

    for p in runner_files:
        rel = str(p.relative_to(repo)).replace("\\", "/")
        if rel not in registered_runners:
            unregistered.append(rel)
        code = _strip_cpp_comments(p.read_text(encoding="utf-8", errors="replace"))
        runners_checked.append(rel)

        if "HipTextModelRunner" not in code:
            violations.append(f"{rel}: does not subclass HipTextModelRunner")
        for method in ("ContractDeclarations()", "AttentionDeclaration()", "reasoning_capability()", "ToolFormat()"):
            if method not in code:
                violations.append(f"{rel}: missing {method} override")
        for fb in ("SerialDecodeBatch(", "SerialAdvanceBatch(", "PrefillLanesViaPrefill("):
            if fb in code:
                violations.append(f"{rel}: calls host fallback {fb}) directly inside runner")
        if re.search(r"if\s*\(\s*!has_images\s*\)\s*return\s+std::nullopt\s*;", code):
            violations.append(
                f"{rel}: PreparePrompt() returns std::nullopt when !has_images (drops text-only prompts)"
            )

        ops_present = {
            op: f"{op}()" in code
            for op in (
                "MixedBatchOps",
                "BatchedDecodeOps",
                "JointPrefillOps",
                "CooperativePrefillOps",
            )
        }
        for op_fn, fields in _RUNNER_BIDIR_CAPS:
            vals = [v for f in fields for v in _cap_assignments(code, f)]
            enabled_or_dynamic = any(v != "false" for v in vals)
            if enabled_or_dynamic and not ops_present[op_fn]:
                violations.append(
                    f"{rel}: capability {fields} enabled without {op_fn}() override"
                )
            if ops_present[op_fn] and not enabled_or_dynamic:
                violations.append(
                    f"{rel}: overrides {op_fn}() without non-false capability flag in Descriptor()"
                )
        shared_vals = _cap_assignments(code, "shared_prefill_chunks")
        if any(v != "false" for v in shared_vals) and not ops_present["JointPrefillOps"]:
            violations.append(
                f"{rel}: sets shared_prefill_chunks without JointPrefillOps() override"
            )

        # Prompt-cache OOP contract gate: every non-exempt LLM runner must
        # advertise snapshot, prefix_reuse, and fork, AND back them with either
        # the component-cache adapter path or ISnapshotCapable.
        if rel not in PROMPT_CACHE_EXEMPT_RUNNERS:
            snap_vals = _cap_assignments(code, "snapshot")
            pref_vals = _cap_assignments(code, "prefix_reuse")
            fork_vals = _cap_assignments(code, "fork")
            for cap_name, vals in (
                ("snapshot", snap_vals),
                ("prefix_reuse", pref_vals),
                ("fork", fork_vals),
            ):
                if not vals or not any(v != "false" for v in vals):
                    violations.append(
                        f"{rel}: prompt cache capability '{cap_name}' is not enabled in Descriptor() "
                        "(add prompt cache implementation or list an explicit exemption in PROMPT_CACHE_EXEMPT_RUNNERS)"
                    )
            uses_comp_cache = bool(
                re.search(
                    r"\bUsesComponentCache\s*\(\s*\)\s*const\s+override\s*\{\s*return\s+true\s*;",
                    code,
                )
            )
            has_comp_hooks = all(
                hook in code
                for hook in (
                    "CreateComponentCacheResources(",
                    "BindComponentState(",
                    "ReconcileComponentState(",
                )
            )
            is_snap_capable = "ISnapshotCapable" in code
            if not (uses_comp_cache and has_comp_hooks) and not is_snap_capable:
                violations.append(
                    f"{rel}: missing prompt cache backend (implement UsesComponentCache() with "
                    "CreateComponentCacheResources/BindComponentState/ReconcileComponentState, or inherit ISnapshotCapable)"
                )
            elif uses_comp_cache and not has_comp_hooks:
                violations.append(
                    f"{rel}: UsesComponentCache() returns true without CreateComponentCacheResources/BindComponentState/ReconcileComponentState"
                )

        if _EMPTY_NO_REASON_RE.search(code):
            empty_reason_hits.append(f"{rel}: empty ContinuationFeature::No(\"\")")
        if _EMPTY_KV_REASON_RE.search(code):
            empty_reason_hits.append(f"{rel}: empty KV/MoE reason string")

    adapters_dir = repo / "src/models"
    cpu_clean_adapters = []
    hip_coupled_adapters = []
    if adapters_dir.is_dir():
        for ext in ("engine_adapter.hpp", "engine_adapter.cpp"):
            for p in sorted(adapters_dir.glob(f"*/{ext}")):
                rel = str(p.relative_to(repo)).replace("\\", "/")
                code = _strip_cpp_comments(p.read_text(encoding="utf-8", errors="replace"))
                if _EMPTY_NO_REASON_RE.search(code):
                    empty_reason_hits.append(f"{rel}: empty ContinuationFeature::No(\"\")")
                if _EMPTY_KV_REASON_RE.search(code):
                    empty_reason_hits.append(f"{rel}: empty KV/MoE reason string")
                if ext == "engine_adapter.hpp":
                    arch = p.parent.name
                    if (
                        f"src/models/{arch}/engine.hpp" in code
                        or "src/models/qwen/hip/" in code
                        or "<hip/" in code
                    ):
                        hip_coupled_adapters.append(rel)
                    else:
                        cpu_clean_adapters.append(rel)

    return {
        "runner_count": len(runners_checked),
        "runners_checked": runners_checked,
        "unregistered_runner_files": unregistered,
        "violations": violations,
        "empty_reason_hits": empty_reason_hits,
        "adapter_cpu_clean": cpu_clean_adapters,
        "adapter_hip_coupled": hip_coupled_adapters,
    }


def scan_backdoor_registry(repo: Path) -> dict:
    """Enforces regression caps for B8/B9/B10/B11/B15, A4-1 L0 adapters, A4-2 ToolFormat->dialect, and B-2 header env."""
    runners_dir = repo / "src/cli/serve/runners"
    dialect_path = repo / "src/cli/serve/chat_dialect.cpp"
    dialect_text = (
        _strip_cpp_comments(dialect_path.read_text(encoding="utf-8", errors="replace"))
        if dialect_path.is_file()
        else ""
    )
    tool_format_mismatches = []
    snapshot_runners = []
    tool_format_re = re.compile(
        r"ToolFormat\(\)\s*const\s*override\s*\{\s*return\s+sampling::JsonConstraint::ToolFormat::(k\w+)\s*;",
        re.DOTALL,
    )
    if runners_dir.is_dir():
        for p in sorted(runners_dir.glob("*_runner.cpp")):
            rel = str(p.relative_to(repo)).replace("\\", "/")
            code = _strip_cpp_comments(p.read_text(encoding="utf-8", errors="replace"))
            if "public ISnapshotCapable" in code:
                snapshot_runners.append(rel)
            m = tool_format_re.search(code)
            if m:
                fmt = m.group(1)
                expected_dialect = REGISTERED_TOOL_FORMAT_DIALECTS.get(fmt)
                if expected_dialect is None:
                    tool_format_mismatches.append(f"{rel}: unknown ToolFormat::{fmt}")
                elif expected_dialect not in dialect_text:
                    tool_format_mismatches.append(
                        f"{rel}: ToolFormat::{fmt} requires {expected_dialect} in chat_dialect.cpp"
                    )

    models_dir = repo / "src/models"
    l0_adapters = []
    private_sampling = []
    private_tool_scanners = []
    registered_drafts = []
    unregistered_draft_classes = []
    if models_dir.is_dir():
        for p in sorted(models_dir.glob("*/engine_adapter.hpp")):
            l0_adapters.append(str(p.relative_to(repo)).replace("\\", "/"))
        for p in sorted(
            list(models_dir.glob("*/sampling.cpp"))
            + list(models_dir.glob("*/*/sampling.cpp"))
        ):
            private_sampling.append(str(p.relative_to(repo)).replace("\\", "/"))
        for p in sorted(models_dir.glob("*/tool_calls.cpp")):
            private_tool_scanners.append(str(p.relative_to(repo)).replace("\\", "/"))
        for p in sorted(models_dir.rglob("*.cpp")):
            code = _strip_cpp_comments(p.read_text(encoding="utf-8", errors="replace"))
            if "RegisterDraftBackend(" in code:
                registered_drafts.append(str(p.relative_to(repo)).replace("\\", "/"))
        for p in sorted(models_dir.rglob("*.hpp")):
            code = _strip_cpp_comments(p.read_text(encoding="utf-8", errors="replace"))
            for m in re.finditer(
                r"\bclass\s+(\w*(?:DraftBackend|DsparkModel)\w*)\b(?!\s*;)", code
            ):
                cls = m.group(1)
                if cls not in unregistered_draft_classes:
                    unregistered_draft_classes.append(cls)

    sidecar_cpp = repo / "src/cli/serve/npu_sidecar_proxy.cpp"
    sidecar_has_known = False
    warmup_exhaustive = False
    if sidecar_cpp.is_file():
        sc = _strip_cpp_comments(sidecar_cpp.read_text(encoding="utf-8", errors="replace"))
        sidecar_has_known = "KnownSidecars()" in sc
        wm = re.search(
            r"WarmupRequestFor\s*\([^)]*\)\s*\{(?P<body>.*?)^\}",
            sc,
            re.DOTALL | re.MULTILINE,
        )
        if wm:
            body = wm.group("body")
            warmup_exhaustive = "switch (spec.kind)" in body and "default:" not in body

    runner_hdr = repo / "src/cli/serve/text_model_runner.hpp"
    runner_hdr_getenv_hits = []
    if runner_hdr.is_file():
        rh = _strip_cpp_comments(runner_hdr.read_text(encoding="utf-8", errors="replace"))
        for m in re.finditer(r"std::getenv\s*\(\s*\"(MBUFO_[^\"]+)\"\s*\)", rh):
            runner_hdr_getenv_hits.append(m.group(1))

    serve_dir = repo / "src/cli/serve"
    serve_l0_adapter_includes = []
    if serve_dir.is_dir():
        for ext in ("*.cpp", "*.hpp"):
            for p in sorted(serve_dir.rglob(ext)):
                txt = p.read_text(encoding="utf-8", errors="replace")
                for m in re.finditer(r'#include\s+"(src/models/([^"/]+)/engine_adapter\.hpp)"', txt):
                    if m.group(2) != "hy4_flash":
                        serve_l0_adapter_includes.append(
                            f"{str(p.relative_to(repo)).replace(chr(92), '/')}: {m.group(1)}"
                        )

    sched_cpp = repo / "src/cli/serve/text_generation_scheduler.cpp"
    sched_beh_getenv_hits = []
    if sched_cpp.is_file():
        sh = _strip_cpp_comments(sched_cpp.read_text(encoding="utf-8", errors="replace"))
        for m in re.finditer(r"std::getenv\s*\(\s*\"(MBUFO_[^\"]+)\"\s*\)", sh):
            name = m.group(1)
            if not DIAGNOSTIC_ENV_RE.search(name):
                sched_beh_getenv_hits.append(name)

    return {
        "tool_format_mismatches": tool_format_mismatches,
        "l0_engine_adapters": l0_adapters,
        "serve_l0_adapter_includes": serve_l0_adapter_includes,
        "snapshot_blob_runners": snapshot_runners,
        "private_sampling_files": sorted(set(private_sampling)),
        "private_tool_scanner_files": sorted(set(private_tool_scanners)),
        "registered_draft_backend_files": sorted(set(registered_drafts)),
        "draft_backend_classes": sorted(unregistered_draft_classes),
        "single_chip_errors": check_single_chip(repo),
        "draft_kv_storage_errors": check_draft_kv_storage(
            repo, sorted(unregistered_draft_classes)
        ),
        "b15_sidecar_known_table": sidecar_has_known,
        "b15_warmup_switch_exhaustive": warmup_exhaustive,
        "text_model_runner_hpp_getenv_hits": runner_hdr_getenv_hits,
        "scheduler_behavioral_getenv_hits": sched_beh_getenv_hits,
    }


# Files that may name one GPU, and why. All other code uses
# src/core/hip/gpu_arch.hpp, so that every gfx115x chip takes the same path.
SINGLE_CHIP_ALLOWED: dict[str, str] = {
    "src/core/hip/gpu_arch.hpp": "the shared definition",
    "src/core/compute/attention/flash_wmma_gqa.hip.cpp":
        "waves per SIMD that need gfx1151's larger register file",
    "src/cache/device_arch.hpp": "identity of checkpoints written on gfx1151",
}
SINGLE_CHIP_RE = re.compile(
    r"__gfx115\d__"
    r"|(?:==|!=)\s*\"gfx115\d"
    r"|(?:find|starts_with|strstr|strcmp|strncmp|contains)\s*\([^;\n]*\"gfx115\d"
)


def check_single_chip(repo: Path) -> list[str]:
    """Kernel guards and host checks that name one gfx115x chip."""
    errors: list[str] = []
    for path in sorted((repo / "src").rglob("*")):
        if path.suffix not in {".cpp", ".hpp", ".h", ".hip", ".cuh", ".inc"}:
            continue
        rel = path.relative_to(repo).as_posix()
        if rel in SINGLE_CHIP_ALLOWED:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), 1):
            if SINGLE_CHIP_RE.search(line):
                errors.append(
                    f"{rel}:{number} names one GPU; use src/core/hip/gpu_arch.hpp")
    return errors


def check_draft_kv_storage(repo: Path, classes: list[str]) -> list[str]:
    """Every drafter declares its KV storage, and the declaration still holds."""
    errors = []
    for cls in classes:
        if cls not in DRAFT_KV_STORAGE:
            errors.append(f"drafter without a DRAFT_KV_STORAGE entry: {cls}")
    for cls, (storage, rel, evidence) in DRAFT_KV_STORAGE.items():
        if storage not in ("shared", "window", "context"):
            errors.append(f"unknown draft KV storage {storage!r}: {cls}")
        path = repo / rel
        text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
        if evidence not in _strip_cpp_comments(text):
            errors.append(f"draft KV storage of {cls} changed: {evidence!r} not in {rel}")
    full = sorted(c for c, v in DRAFT_KV_STORAGE.items() if v[0] == "context")
    if len(full) > MAX_FULL_CONTEXT_DRAFT_KV:
        errors.append(
            f"drafters keeping the full context grew above {MAX_FULL_CONTEXT_DRAFT_KV}: {full}"
        )
    return errors


def scan_draft_propose_batch(repo: Path) -> dict:
    """Track ProposeBatch override coverage across IDraftBackend subclasses."""
    models_dir = repo / "src/models"
    backends: dict[str, bool] = {}
    if models_dir.is_dir():
        for p in sorted(models_dir.rglob("*.hpp")):
            code = _strip_cpp_comments(p.read_text(encoding="utf-8", errors="replace"))
            for m in re.finditer(
                r"\bclass\s+(\w*DraftBackend)\b\s*(?:final\s*)?:\s*public\s+[\w:]*IDraftBackend",
                code,
            ):
                cls = m.group(1)
                backends[cls] = False
        for p in sorted(models_dir.rglob("*.hpp")):
            code = _strip_cpp_comments(p.read_text(encoding="utf-8", errors="replace"))
            for cls in list(backends):
                if f"class {cls}" in code and "ProposeBatch(" in code:
                    backends[cls] = True
        for p in sorted(models_dir.rglob("*.cpp")):
            code = _strip_cpp_comments(p.read_text(encoding="utf-8", errors="replace"))
            for cls in list(backends):
                if f"{cls}::ProposeBatch(" in code:
                    backends[cls] = True
    overridden = sorted(k for k, v in backends.items() if v)
    missing = sorted(k for k, v in backends.items() if not v)
    return {
        "total": len(backends),
        "overridden": overridden,
        "missing": missing,
    }


def generate_audit(repo: Path) -> dict:
    kv = scan_kv_codec(repo)
    hdr_ifdefs = scan_header_ifdef_members(repo)
    p0_exc = scan_p0_exceptions(repo)
    p0_env = scan_p0_envs(repo)
    p0_arch = scan_p0_arch_branches(repo)
    cross = scan_baseline_crosschecks(repo)
    matrix = build_engine_matrix(repo, set(kv["grandfathered_files"]))
    a2_attn = scan_a2_attention_golden(repo)
    a3_exec = scan_a3_execution(repo)
    runner_oop = scan_runner_oop_contracts(repo)
    backdoors = scan_backdoor_registry(repo)
    draft_batch = scan_draft_propose_batch(repo)
    return {
        "schema_version": 2,
        "phase": "A3",
        "guards": {
            "kv_codec": kv,
            "header_ifdef_members": hdr_ifdefs,
        },
        "a2_attention": a2_attn,
        "a3_execution": a3_exec,
        "runner_oop_audit": runner_oop,
        "backdoor_registry": backdoors,
        "draft_propose_batch": draft_batch,
        "p0_tables": {
            "exceptions_and_refused": p0_exc,
            "env_vars": p0_env,
            "arch_branches": p0_arch,
        },
        "baseline_crosschecks": cross,
        "llm_matrix": matrix,
        "non_llm_modalities": NON_LLM_MODALITIES,
    }


def check_invariants(report: dict) -> list[str]:
    errors = []
    kv = report["guards"]["kv_codec"]
    if kv["violation_count"] > 0:
        errors.append(f"check-kv-codec reported {kv['violation_count']} violation(s)")
    if kv.get("grandfathered_hit_count", 0) > MAX_KV_CODEC_GRANDFATHERED:
        errors.append(
            f"kv_codec grandfathered hits grew above {MAX_KV_CODEC_GRANDFATHERED}: "
            f"got {kv['grandfathered_hit_count']}"
        )
    beh_envs = report.get("p0_tables", {}).get("env_vars", {}).get("behavioral_count", 0)
    if beh_envs > MAX_BEHAVIORAL_ENV_VARS:
        errors.append(
            f"behavioral MBUFO_* getenv count grew above {MAX_BEHAVIORAL_ENV_VARS}: got {beh_envs}"
        )
    legacy_staging = (
        report.get("baseline_crosschecks", {})
        .get("b19_pinned_staging", {})
        .get("remaining_legacy_hits", [])
    )
    if len(legacy_staging) > MAX_B19_LEGACY_STAGING_HITS:
        errors.append(
            f"B19 legacy pinned staging hits grew above {MAX_B19_LEGACY_STAGING_HITS}: "
            f"got {len(legacy_staging)}"
        )
    oop = report.get("runner_oop_audit", {})
    for unreg in oop.get("unregistered_runner_files", []):
        errors.append(f"runner file not listed in LLM_ENGINES matrix: {unreg}")
    errors.extend(oop.get("violations", []))
    errors.extend(oop.get("empty_reason_hits", []))
    hdrs = report["guards"]["header_ifdef_members"]
    if hdrs:
        for h in hdrs:
            errors.append(
                f"header #ifdef data member (B18): {h['file']}:{h['line']} ({h['declaration']})"
            )
    if len(report["llm_matrix"]) != 15:
        errors.append(f"expected 15 LLM engines in matrix, got {len(report['llm_matrix'])}")
    for row in report["llm_matrix"]:
        if not row["runner_contract_declarations"]:
            errors.append(f"runner missing ContractDeclarations() (A1): {row['engine']} ({row['runner_file']})")
        if not row["runner_attention_declaration"]:
            errors.append(f"runner missing AttentionDeclaration() (A2): {row['engine']} ({row['runner_file']})")
        if not row["kv_support"]:
            errors.append(f"engine missing Describe*KvSupport() (A2): {row['engine']}")
        if not row["split_k_origin"]:
            errors.append(f"engine missing SplitKOrigin declaration (A2): {row['engine']}")
    a2 = report.get("a2_attention", {})
    if not a2.get("present") or a2.get("engine_count") != 15:
        errors.append(f"attention_golden.json missing or incomplete (got {a2.get('engine_count', 0)}/15)")
    else:
        expected_names = sorted(e["engine"] for e in LLM_ENGINES)
        actual_names = sorted(a2.get("engine_names", []))
        if actual_names != expected_names:
            errors.append(f"attention_golden.json engines mismatch: expected {expected_names}, got {actual_names}")
        unexempt = a2.get("unexempt_baseline_gaps", [])
        if unexempt:
            errors.append(
                "attention_golden.json engines failing KV baseline without formal exemption "
                f"(baseline_exempt=true + non-empty baseline_gap_reason + exemption_expiry): {unexempt}"
            )
    if a2.get("mapping_kv_drift"):
        errors.append(
            f"model_mapping.json kv_cache drifted from attention_golden.json: {a2['mapping_kv_drift']}"
        )
    if a2.get("bare_json_openers"):
        errors.append(
            f"chat_dialect.cpp kJsonOpeners regression: {a2['bare_json_openers']}"
        )
    if a2.get("serve_early_kv_rewrites", 1) != 0:
        errors.append(f"serve.cpp still mutates kv_cache_quant/spec_kv to q8 prematurely ({a2['serve_early_kv_rewrites']})")
    if a2.get("kv_grid_env_mutations", 0) != 0:
        errors.append(
            f"inference_backend.cpp still mutates MBUFO_KV_* process env ({a2['kv_grid_env_mutations']})"
        )
    if a2.get("resolve_arch_kv_calls", 0) < 12:
        errors.append(f"inference_backend.cpp ResolveArchKv() calls too few ({a2.get('resolve_arch_kv_calls', 0)})")
    if a2.get("uncovered_llm_loaders"):
        errors.append(
            f"LLM arch loaders bypassing KV resolution: {a2['uncovered_llm_loaders']}"
        )
    p0a = report["p0_tables"]["arch_branches"]
    if p0a["branch_count"] != 0:
        errors.append(
            f"scattered arch branches in inference_backend.cpp (P0-3/A1): expected 0, found {p0a['branch_count']}"
        )
    if p0a["table_count"] < 20:
        errors.append(
            f"kArchLoaders table entries too few: expected >= 20, found {p0a['table_count']}"
        )
    b1 = report["baseline_crosschecks"]["b1_gate"]
    if not b1["validate_runner_contracts_calls"]:
        errors.append("ValidateRunnerContracts() gate not wired in production paths")
    if len(b1["publish_loaded_text_runner_calls"]) < 12:
        errors.append(
            f"expected >= 12 PublishLoadedTextRunner() sites in inference_backend.cpp, found {len(b1['publish_loaded_text_runner_calls'])}"
        )
    p0e = report["p0_tables"]["exceptions_and_refused"]
    if p0e["runner_macro_total"] != 0:
        errors.append(
            f"MBUFO_RUNNER_* macros remain (A3): {p0e['runner_macro_total']} sites"
        )
    if p0e["mixed_batch_refused_total"] != 0:
        errors.append(
            f"MixedBatchRefused remains in src/ (A3): {p0e['mixed_batch_refused_total']} sites"
        )
    if p0e["refused_out_param_total"] != 0:
        errors.append(
            f"*refused out-params remain in src/ (A3): {p0e['refused_out_param_total']} sites"
        )
    a3 = report.get("a3_execution", {})
    if not a3.get("batch_exec_status_enum"):
        errors.append("BatchExecStatus enum missing from src/core/engine/engine_batch.hpp (A3)")
    if len(a3.get("b_interfaces", [])) != 5 or not a3.get("runner_plan_struct"):
        errors.append("B has-a capability interfaces or RunnerPlan incomplete in text_model_runner.hpp (A3)")
    if not a3.get("probe_runner_defined") or not a3.get("scheduler_uses_runner_plan"):
        errors.append("ProbeRunner or scheduler runner_plan wiring missing (A3)")
    bd = report.get("backdoor_registry", {})
    if bd.get("tool_format_mismatches"):
        errors.append(
            f"ToolFormat() <-> IChatDialect mismatch (A4-2): {bd['tool_format_mismatches']}"
        )
    if len(bd.get("l0_engine_adapters", [])) > MAX_L0_ENGINE_ADAPTERS:
        errors.append(
            f"L0 engine_adapter.hpp count grew above {MAX_L0_ENGINE_ADAPTERS}: "
            f"got {len(bd['l0_engine_adapters'])}"
        )
    if len(bd.get("snapshot_blob_runners", [])) > MAX_SNAPSHOT_BLOB_RUNNERS:
        errors.append(
            f"ISnapshotCapable blob runner count grew above {MAX_SNAPSHOT_BLOB_RUNNERS}: "
            f"got {len(bd['snapshot_blob_runners'])}"
        )
    if len(bd.get("registered_draft_backend_files", [])) < MIN_REGISTERED_DRAFT_BACKENDS:
        errors.append(
            f"registered draft backends fell below {MIN_REGISTERED_DRAFT_BACKENDS}: "
            f"got {len(bd.get('registered_draft_backend_files', []))}"
        )
    unexpected_drafts = [
        c for c in bd.get("draft_backend_classes", [])
        if c not in ALLOWED_DRAFT_BACKEND_CLASSES
    ]
    if unexpected_drafts:
        errors.append(f"unexpected draft backend class not registered/listed (B8): {unexpected_drafts}")
    errors.extend(bd.get("draft_kv_storage_errors", []))
    errors.extend(bd.get("single_chip_errors", []))
    unexpected_sampling = [
        f for f in bd.get("private_sampling_files", [])
        if f not in ALLOWED_PRIVATE_SAMPLING_FILES
    ]
    if unexpected_sampling:
        errors.append(f"new private sampling.cpp fork (B10): {unexpected_sampling}")
    unexpected_scanners = [
        f for f in bd.get("private_tool_scanner_files", [])
        if f not in ALLOWED_PRIVATE_TOOL_SCANNER_FILES
    ]
    if unexpected_scanners:
        errors.append(f"new private tool_calls.cpp scanner (B11): {unexpected_scanners}")
    if not bd.get("b15_sidecar_known_table") or not bd.get("b15_warmup_switch_exhaustive"):
        errors.append("B15 sidecar KnownSidecars()/exhaustive WarmupRequestFor() contract broken")
    if bd.get("text_model_runner_hpp_getenv_hits"):
        errors.append(
            f"direct std::getenv(MBUFO_*) returned in text_model_runner.hpp (B-2): "
            f"{bd['text_model_runner_hpp_getenv_hits']}"
        )
    if bd.get("serve_l0_adapter_includes"):
        errors.append(
            f"src/cli/serve/ includes L0 engine_adapter.hpp instead of contract_descriptors.hpp (item 13): "
            f"{bd['serve_l0_adapter_includes']}"
        )
    if bd.get("scheduler_behavioral_getenv_hits"):
        errors.append(
            f"behavioral std::getenv(MBUFO_*) returned in text_generation_scheduler.cpp (B-2): "
            f"{bd['scheduler_behavioral_getenv_hits']}"
        )
    return errors


def format_summary(report: dict) -> str:
    kv = report["guards"]["kv_codec"]
    hdrs = report["guards"]["header_ifdef_members"]
    p0e = report["p0_tables"]["exceptions_and_refused"]
    p0v = report["p0_tables"]["env_vars"]
    p0a = report["p0_tables"]["arch_branches"]
    b1 = report["baseline_crosschecks"]["b1_gate"]
    rb = report["baseline_crosschecks"]["reasoning_budget_tags"]
    a2 = report.get("a2_attention", {})
    a3 = report.get("a3_execution", {})
    oop = report.get("runner_oop_audit", {})
    cov = a3.get("runner_ops_coverage", {})
    decl_ok = sum(1 for r in report["llm_matrix"] if r["runner_contract_declarations"])
    attn_ok = sum(1 for r in report["llm_matrix"] if r["runner_attention_declaration"])
    kv_ok = sum(1 for r in report["llm_matrix"] if r["kv_support"])
    sk_ok = sum(1 for r in report["llm_matrix"] if r["split_k_origin"])
    lines = [
        f"=== MBufo Contract Audit (Phase {report['phase']}) ===",
        f"B3  kv_codec: {kv['violation_count']} violations, {kv['grandfathered_hit_count']} grandfathered hits (cap {MAX_KV_CODEC_GRANDFATHERED})",
        f"B18 header #ifdef data members: {len(hdrs)}",
        f"OOP runners={oop.get('runner_count', 0)}, unregistered={len(oop.get('unregistered_runner_files', []))}, violations={len(oop.get('violations', []))}, empty_reasons={len(oop.get('empty_reason_hits', []))}, adapters_hip_coupled={len(oop.get('adapter_hip_coupled', []))}",
        f"A1  LLM runner ContractDeclarations: {decl_ok}/{len(report['llm_matrix'])}; ValidateRunnerContracts sites: {len(b1['validate_runner_contracts_calls'])}; PublishLoadedTextRunner calls: {len(b1['publish_loaded_text_runner_calls'])}",
        f"A2  AttentionDeclaration: {attn_ok}/{len(report['llm_matrix'])}; KvSupport: {kv_ok}/{len(report['llm_matrix'])}; SplitKOrigin: {sk_ok}/{len(report['llm_matrix'])}; golden: {a2.get('engine_count', 0)}/{len(report['llm_matrix'])} (baseline_ok={a2.get('baseline_ok', 0)}, exempt={a2.get('exempt_count', 0)}, unexempt_gap={len(a2.get('unexempt_baseline_gaps', []))}); llm_kv_loaders={a2.get('llm_loader_count', 0)} (uncovered={len(a2.get('uncovered_llm_loaders', []))}); B5 early_rewrites={a2.get('serve_early_kv_rewrites', -1)}",
        f"A3  B-interfaces: {len(a3.get('b_interfaces', []))}/5; ProbeRunner={a3.get('probe_runner_defined', False)}; ops(mixed={cov.get('MixedBatchOps', 0)},joint={cov.get('JointPrefillOps', 0)},decode={cov.get('BatchedDecodeOps', 0)},adv={cov.get('BatchedAdvanceOps', 0)},coop={cov.get('CooperativePrefillOps', 0)})",
        f"P0-1 MixedBatchRefused: {p0e['mixed_batch_refused_total']} sites ({p0e['mixed_batch_refused_throw_catch']} throw/catch), *refused out-params: {p0e['refused_out_param_total']} across {len(p0e['refused_out_param_files'])} files, MBUFO_RUNNER_* macros: {p0e['runner_macro_total']}",
        f"P0-2 MBUFO_* getenv: {p0v['unique_count']} unique ({p0v['behavioral_count']} behavioral, {p0v['diagnostic_count']} diagnostic), {p0v['total_calls']} calls",
        f"P0-3 inference_backend.cpp scattered branches: {p0a['branch_count']}, kArchLoaders entries: {p0a['table_count']} ({len(p0a['distinct_arches'])} arches)",
        f"B1  EngineRegistry::Create prod calls: {len(b1['engine_registry_create_prod_calls'])}; EnforceMoeContract: {len(b1['enforce_moe_contract_prod_calls'])}; ValidateAttention: {len(b1['validate_attention_prod_calls'])}; ValidateContinuation: {len(b1['validate_continuation_prod_calls'])}",
        f"ReasoningBudgetTags base={rb['base_default']}, runner overrides={rb['runner_override_count']}",
        f"Backdoor registry: L0_adapters={len(report.get('backdoor_registry', {}).get('l0_engine_adapters', []))}/{MAX_L0_ENGINE_ADAPTERS}, snapshots={len(report.get('backdoor_registry', {}).get('snapshot_blob_runners', []))}/{MAX_SNAPSHOT_BLOB_RUNNERS}, drafts_reg={len(report.get('backdoor_registry', {}).get('registered_draft_backend_files', []))}, B10_sampling={len(report.get('backdoor_registry', {}).get('private_sampling_files', []))}, B11_scanners={len(report.get('backdoor_registry', {}).get('private_tool_scanner_files', []))}, B15_exhaustive={report.get('backdoor_registry', {}).get('b15_warmup_switch_exhaustive', False)}",
        f"L4  Draft ProposeBatch overrides: {len(report.get('draft_propose_batch', {}).get('overridden', []))}/{report.get('draft_propose_batch', {}).get('total', 0)} (missing: {', '.join(report.get('draft_propose_batch', {}).get('missing', [])) or 'none'})",
        f"Matrix coverage: {len(report['llm_matrix'])} LLM engines + {len(report['non_llm_modalities'])} non-LLM modalities",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--format", choices=["summary", "json", "markdown"], default="summary")
    ap.add_argument("--out", default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    report = generate_audit(repo)

    if args.format == "json":
        rendered = json.dumps(report, indent=2, ensure_ascii=False)
    else:
        rendered = format_summary(report)

    if args.out:
        Path(args.out).write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if args.check:
        errors = check_invariants(report)
        if errors:
            for e in errors:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
