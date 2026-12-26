# Hy4-Flash

Multimodal LatentMoE model by Tencent (`hy_v4_flash`, ~220B total / ~12B active)
with hybrid Sparse MLA + Sliding-Window attention, Engram N-gram memory,
Identity Hyper-Connections (`iHC`), native **DFly2 / DFly2.1** KV/Index-share
speculative decoding, and a SigLIP2-derived vision encoder.

Model code lives in [`src/models/hy4_flash`](../../../src/models/hy4_flash).

**Official sampling defaults:** `temperature = 0.9`, `top_p = 1.0`, `top_k = -1`
(`bos_token_id = 120000`, `eos_token_id = 120025`, `pad_token_id = 120002`).

## Model Acquisition

| Artifact | Source | Size | Notes |
| --- | --- | ---: | --- |
| `Hy4-flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf` | `AngelSlim/Hy4-flash-GGUF` | 101.48 GB | Trunk + 512 routed experts + built-in Q8_0 MTP |
| `Hy4-flash-Q4_K_M_MTP_Q8_0-00002-of-00002.gguf` | `AngelSlim/Hy4-flash-GGUF` | 63.36 GB | Engram N-gram table (read on demand from SSD) |
| `hy4-flash_dfly_Q8_0.gguf` | `AngelSlim/Hy4-flash-GGUF` | 0.90 GB | DFly speculative drafter (KV/Index share) |
| `mmproj-Hy4-flash-bf16.gguf` | `AngelSlim/Hy4-flash-GGUF` | 1.04 GB | Vision encoder (27L, H=1152, patch 16, merge 2) |

Place all four files side-by-side inside `hy4-flash/`. Keep the Engram shard
(`00002-of-00002.gguf`) on a fast SSD.

## Architecture & Capabilities

- **Layers & MoE:** 42 layers (1 dense + 41 sparse LatentMoE), 512 routed
  experts (top-16 + 1 shared), sigmoid router with correction bias,
  `routed_scaling_factor = 3.998`, `moe_intermediate_size = 1536`, `H = 3072`,
  `vocab_size = 120832`.
- **Context Window:** 1,048,576 (1M) native; 131,072 (128K) serving default.
- **Hybrid Attention (1:3):**
  - 11 `deepseek_sparse_attention` layers (MLA `kv_lora_rank = 512`,
    `q_lora_rank = 1024`, `compressed_indexer`, `index_topk = 2048`).
  - 31 `sliding_attention` layers (`window = 512`, 64 heads, learnable sinks).
- **Engram N-gram Memory:** layers `[2, 12, 22, 32]`, max n-gram 3,
  8 heads/n-gram, 768 dim/n-gram, hash lookup streamed from disk.
- **Identity Hyper-Connections (`iHC`):** `hc_mult = 4`, `hc_magnitude = 2.0`,
  `hc_eps = 1e-6`.
- **Chat, Thinking & Tool Dialect (`:opensource` markers):**
  - Message markers: `<｜hy_start:opensource｜>`, `<｜hy_middle:opensource｜>`,
    `<｜hy_end:opensource｜>`.
  - Thinking tags: `<think:opensource>` / `</think:opensource>`.
  - `reasoning_effort`: only `no_think` or `high` (default `high`).
  - `preserved_thinking`: defaults to `true` when `tools` are supplied,
    `false` otherwise.
  - Native XML-style tool calls: `<tool_calls:opensource>`,
    `<tool_call:opensource>`, `<arg_key:opensource>`, `<arg_value:opensource>`,
    `<tool_response:opensource>`.
- **Vision:** `<｜hy_image▁start:opensource｜>` / `pad` / `end` (`min = 512`,
  `max = 2048`, up to 4096 image tokens). System messages must not contain images.
- **Speculative Decoding:** built-in Q8_0 MTP or external DFly2/DFly2.1 via
  `DflyDraftBackend` (`IDraftBackend::ProposeBatch`).

## Hybrid KV Cache Scheme

| Layer Group | Layers | Layout | Modes |
| --- | ---: | --- | --- |
| Sparse MLA (`deepseek_sparse_attention`) | 11 | Latent KV (`512 + 64`) + compressed indexer (`128`) | `f16`, `q8` (blocked 34 B), `k8v4` |
| Sliding-Window (`sliding_attention`) | 31 | Fixed 512-token ring buffer + learnable sink (constant per session) | `f16`, `q8` (blocked 34 B), `k8v4` |
| DFly2 / DFly2.1 Drafter | — | **KV Share + Index Share** referencing target sparse KV | Zero extra KV VRAM |

## Mixed-Batch & Joint Prefill

- `Session::AdvanceJoint`: packs active decode lanes alongside an SWA-safe
  prefill chunk in one shared forward pass (`weights`, `iHC`, `Engram`, and
  `LatentMoE` read once per pass; attention runs per segment).
- `Session::PrefillJointBatch`: splits arriving prompts into SWA-safe waves
  (`<= window - 1 = 511` tokens per segment) and prefills each wave jointly.
- Layout & validation live in `src/models/hy4_flash/batch.hpp`.

## Declared MBufo Contracts

| Contract | Status | Notes |
| --- | --- | --- |
| `EngineModel` / `EngineRegistry` | Registered (`hy4_flash`) | `moe = true`, `attention = true` (`registration.cpp`) |
| `AttentionCapable` | Declared | 11 MLA+indexer + 31 SWA ring (`window = 512`, `sink = true`), `row_invariant = true` on decode |
| `MoeCapable` | Declared | 41 LatentMoE layers (`512` experts, `top-16 + 1 shared`, `iHC = 4`) |
| `ContinuationDeclaration` | Explicit `No(reason)` | Pending device serialization from `ref-hy4-gufo-extension/continuation_adapter` |
| `SpeculativeSession` + `IDraftBackend` | Wired | `DflyDraftBackend::ProposeBatch` uses shared `mbufo::speculative::PlanDrafts` |
| `VisionCapable` | Declared | `mmproj-Hy4-flash-bf16.gguf`; system messages forbidden from carrying images |
| `:opensource` Dialect | Validated (`dialect.hpp`) | `reasoning_effort` strictly `no_think`/`high`; `preserved_thinking` follows `tools` |
| `MaskPadding` | Wired | Drops `[vocab_unpadded, vocab_size)` to `-inf` |

## Status

HIP runtime, quantized MMQ tier, EXL3 loader, Engram reader, DFly2/DFly2.1
drafter, vision encoder, `:opensource` chat template/tool scanner, and
`continuation_adapter` are ported in `src/models/hy4_flash` and build cleanly
with `check-kv-codec` at 0 violations and zero `src/cli/` layering violations.
Live inference and C1–C4 DFly2-B6 draft-mode benchmarks are verified on AMD
Strix Halo (`gfx1151`); see [BENCHMARKS.md](BENCHMARKS.md).

Remaining serving integration: `hy4_flash_runner` (`HipTextModelRunner` with
`ContractDeclarations()`, `AttentionDeclaration()`, `ReasoningBudgetTags()` for
`<think:opensource>` / `</think:opensource>`, and has-a `*Ops()` interfaces),
`kArchLoaders[]` entry, `attention_golden.json`, `contract_audit.py`
registration, `QUALITY.md`, and `verify_live_gate.py`.
