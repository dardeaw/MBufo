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
- **Engram N-gram Memory:** layers `[1, 11, 21, 31]` (0-indexed; `hy_v4_flash.ple.layers`), max n-gram 3,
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
| Sparse MLA (`deepseek_sparse_attention`) | 11 | Latent KV (`512 + 64`) + compressed indexer (`128`) | `f16` (1152 B), `q8` (612 B), `k8v4` (900 B), `k4v8` (868 B), `q4` (324 B) |
| Sliding-Window (`sliding_attention`) | 31 | Fixed 512-token ring buffer + learnable sink (constant per session) | `f16` (1152 B), `q8` (612 B), `k8v4` (900 B), `k4v8` (868 B), `q4` (324 B) |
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

## Foundation Feature & Interface Map (§2.10)

| Feature | Status | Proof / Reason |
| --- | --- | --- |
| `EngineModel` / `DeviceMemoryOwner` | native | `ServingModel` (`src/models/hy4_flash/engine_adapter.hpp`) |
| `HipTextModelRunner` | native | `Hy4FlashTextRunner` (`src/cli/serve/runners/hy4_flash_runner.cpp`) |
| `ContractDeclarations()` / `AttentionDeclaration()` | native | `contract_audit.py --check` (`14/14` engines) |
| `kArchLoaders[]` + `ResolveArchKv` + `PublishLoadedTextRunner` | native | `{"hy_v4_flash", false, false, &LoadHy4FlashArch}` |
| Attention & Split-K | model-private / `SplitKOrigin::kNone` | Hybrid 11 sparse MLA + pooled indexer + 31 SWA rings (`window = 512`, `sink = true`) |
| KV Modes | `f16` (native) | Negative `--kv-quant q8` rejected before weight load; see [QUALITY.md](QUALITY.md) |
| MoE Contract | model-private | 41 LatentMoE layers (`512` experts, `top-16 + 1 shared`, `5.5933 GB/tok`) |
| `ReasoningCapability` & `ReasoningBudgetTags()` | native | `ReasoningFamily::kHy4Flash` (`no_think` / `high`), `<think:opensource>` / `</think:opensource>` |
| `BatchedDecodeOps()` | native | DFly2-B6 `DraftBatch` + `DecodeBatch` (`conf=0` default cap `2`; `45.70 tok/s` wall / `47.20` decode at C4) |
| `BatchedAdvanceOps()` | native | `Session::DecodeBatch` multi-session single-step advance |
| `MixedBatchOps()` / `JointPrefillOps()` / `CooperativePrefillOps()` | not supported (serving) | Returned as `nullptr` matching `Descriptor().capabilities`; runtime helper exists in `batch.hpp` |
| `ContinuationDeclaration` (snapshot / prefix reuse / component cache) | not supported (serving) | Explicitly declared `No(reason)` until `continuation_adapter` is attached to `Hy4FlashTextRunner` |
| Vision (`mmproj-Hy4-flash-bf16.gguf`) | not supported (serving) | Encoder & prompt builder ported; runner HTTP image routing queued |

## Status

Production serving bring-up is complete and verified on AMD Strix Halo
(`gfx1151`). Static CI guards pass (`check-kv-codec` 0 violations,
`contract_audit.py --check` 14/14 green), negative `--kv-quant q8` rejection
is verified, `/health`, `/v1/models`, and `/v1/chat/completions` return `200`,
and DFly2-B6 C1–C4 draft-mode benchmarks are recorded in
[BENCHMARKS.md](BENCHMARKS.md) and [QUALITY.md](QUALITY.md).
