# OOP Convergence Status

Current-state summary of the dual-track OOP contract convergence matrix. All
enforced checks run in `tools/ci/contract_audit.py --check`,
`tools/ci/check-kv-codec.py`, and `.github/workflows/oop-contracts.yml`.

## Enforced Invariants (14 LLM Engines)

- **A1 / A2 Contracts**: 14/14 LLM engine contracts (`ContractDeclarations()`,
  `AttentionDeclaration()`, `KvSupport()`, `SplitKOrigin()`) and 13/13 GPU LLM
  runner files (`ContractDeclarations()`, `AttentionDeclaration()`,
  `reasoning_capability()`, `ToolFormat()`).
  Serving loads funnel through `kArchLoaders[]` (0 scattered branches),
  `ResolveArchKv()` (20/20 LLM loaders covered), and `PublishLoadedTextRunner()`.
- **A2 Quantized KV Baseline (CI Hard Reject)**:
  - **10 engines support all 5 modes (`f16`, `q8`, `k8v4`, `k4v8`, `q4`)**:
    `gemma4`, `glimmer`, `gptoss`, `laguna`, `lfm3`, `llama`, `nemochonk`,
    `qwen`, `qwen35moe`, `qwen38_flash_next`.
  - **1 engine meets baseline (`f16`, `q8`, `k8v4`)**: `inkling` (keys stay
    `>= 8`-bit for post-RoPE outliers; explicit `k4v8`/`q4` reject at load).
  - **3 MLA engines carry formal exemptions** (`baseline_exempt: true`,
    `exemption_expiry: "2027-06-30"`): `deepseek_v4_flash`, `deepseek41flash`,
    `hy4_flash`.
  - `unexempt_gap=0` and `model_mapping.json` chat `kv_cache` drift `= 0`.
- **A3 Execution Interfaces**: 5/5 B-interfaces (`MixedBatchCapable`,
  `JointPrefillCapable`, `BatchedDecodeCapable`, `BatchedAdvanceCapable`,
  `CooperativePrefillCapable`) return `BatchExecStatus`; `ProbeRunner()` agrees
  bidirectionally with `Descriptor().capabilities`; runner-local `Serial*`
  fallback calls `= 0`; `MixedBatchRefused` `= 0`; `MBUFO_RUNNER_*` macros `= 0`;
  `*refused` out-params `= 0`.
- **Tool Calling Boundary Guards**: `ParsedToolCall::id` falls back to
  `RandomId("call_")` at serialization and streaming boundaries;
  `chat_dialect.cpp` `kJsonOpeners` uses explicit delimited openers (zero bare
  `<tool_call`/`<tool_calls` prefixes, zero duplicates). Every runner's
  `ToolFormat()` return value is hard-checked against registered `IChatDialect`
  dialects in `contract_audit.py`.
- **Explicit KV 4-bit Options & `RuntimeConfig`**: `ResolveArchKv()` passes
  explicit `ModelOptions::kv_key_4bit`/`kv_value_4bit`
  (`kv_grid_env_mutations = 0`). `src/core/engine/runtime_config.hpp` defines
  `RuntimeConfig` and `ProcessRuntimeConfig()` (centralizing 9 behavioral flags
  across `text_model_runner.hpp`, `text_generation_scheduler.cpp`,
  `text_model_runner.cpp`, `inkling_runner.cpp`, and
  `qwen38_flash_next/kernels/rocm/batch.cpp`).
- **Backdoor Registry Hard Caps (`contract_audit.py`)**:
  - **L0 Adapters (`A4-1`/`A4-4`)**: capped at `11/11` `engine_adapter.hpp`
    files (`hy4_flash` included; `0` production `EngineRegistry::Create()` calls).
  - **B8 Draft Backends**: `7` registered (`FlashNextMtpDraftBackend`,
    `GemmaMtpDraftBackend`, `GlimmerDflashDraftBackend`,
    `QwenDFlashGpuDraftBackend`, `QwenMtpGpuDraftBackend`,
    `nemochonk-mtp`, `hy4-dfly`); `1` target-coupled class remains
    (`inkling::DsparkModel`).
  - **B9 Snapshots**: capped at `10/10` `ISnapshotCapable` blob runners.
  - **B10 Private Sampling (functionally closed)**: locked to `4` files —
    `deepseek41flash/runtime/sampling.cpp` and
    `deepseek_v4_flash/runtime/sampling.cpp` (40 lines each) are thin C-ABI
    wrappers delegating to `mbufo::sampling::BuildDistribution(...).Sample()`;
    `minimax_h3` and `qwen3_tts` are acoustic samplers (LLM N/A).
  - **B11 Private Tool Scanners**: locked to `3` files (`deepseek41flash`,
    `deepseek_v4_flash`, `hy4_flash`).
  - **B15 Sidecar Contract**: `KnownSidecars()` table present and
    `WarmupRequestFor()` `switch (spec.kind)` verified exhaustive (no `default:`).
- **B-5 Pinned Staging (B19)**: `glimmer_runner.cpp`, `inkling/engine.cpp`, and
  `inkling/dspark.hip` use `mbufo::hip::PinnedCopier`. `qwen_image_21` uses
  `mbufo::hip::PinnedRingCopier` (double-buffered async `hipEvent_t` upload
  ring). Legacy hits reduced from 25 → 14 → **2** (member name `staging_copier_`
  only).
- **Header ABI & Codec Guards**: 0 header `#ifdef` data members; 0 new
  `check-kv-codec.py` violations (55 grandfathered hits capped).

## Formal Exemptions & Remaining Refactors

| Item | Status | Notes |
| --- | --- | --- |
| B-3 (`mmq/` 4-way fork) | Formally exempted | See [MMQ_FORK_AUDIT.md](MMQ_FORK_AUDIT.md): 0/45 byte-identical files, 16 diverged, 29 unique. |
| A4-4/5 (L0 `engine_adapter.*` / `EngineRegistry` retirement) | Decoupled (capped `11/11`) | `src/cli/serve/` now has **0** L0 `engine_adapter.hpp` includes (CI-locked; all 10 engines use pure-data `contract_descriptors.hpp`, leaving only `hy4_flash::ServingModel`). `EngineRegistry::Create()` has **0** production callers; adapters remain solely for 7 `registry_pilot_test` targets and `continuation_contract_test`. |
| B-2 (remaining 163 behavioral `MBUFO_*` env vars) | Capped | Locked against growth (`MAX_BEHAVIORAL_ENV_VARS = 163`, `DBG` debug prints reclassified diagnostic); `ResolveArchKv`, `text_model_runner.hpp`, and `text_generation_scheduler.cpp` migrated. `attention_dispatcher.hpp` stays dynamic for in-process test harnesses. |
| B-4 (`B8`/`B9`/`B10`/`B11` private internals) | Capped & audited | `B8` now has `7` registered draft backends (`nemochonk-mtp`, `hy4-dfly` added; only `inkling::DsparkModel` remains target-coupled); `B10` functionally closed (thin C-ABI wrappers over `BuildDistribution`); `B13` closed (`kNemoChonk` verified live); `B15` exhaustive contract verified; `B9`/`B11` locked (`deepseek41flash` vs `deepseek_v4_flash` use distinct DSML wire-format spacing). |
| Live GPU 5-mode KV matrix (L4/L5) | Verified on all non-MLA engines | **5/5 KV modes (`f16`/`q8`/`k8v4`/`k4v8`/`q4`) verified live**: `gemma4`, `laguna`, `glimmer`, `qwen`, `qwen38_flash_next`, `nemochonk`, `lfm3` (fixed `kLinearRecurrent` conv layers in `60bff09a`; vision PASS), `llama` (`f16` vs `k8v4` A/B confirmed identical 8B math/JSON quirk, zero KV regression). **`gptoss`**: `f16`/`q8`/`k8v4`/`q4` PASS (`f16` vs `k8v4` A/B confirmed Harmony greedy repetition is not a KV regression; `k4v8` leaked `'commentary<\|message\|>'` at 256 tok). **`inkling`**: **3/3 PASS** (`f16`/`q8`/`k8v4`, vision, DSpark 2784/1300 & 57/35, negative `k4v8`/`q4` rejected). **`hy4_flash`** (`f16`, MLA exempt): text 8/8, tools 4/4 zero `<tool_call:opensource>` leaks, vision, admin PASS after `04e8154e` bugfix; negative `k8v4` rejected; cache 100% recompute (`prefix_reuse=false`). **`deepseek41`**: HTTP 409 OOM (need ~142 GiB, host ~123 GiB free). **`deepseek_v4_flash` (4.0)**: MLA `f16` exempt (not run). Temporary NAS copies (`lfm3`, `llama`) removed after testing. |

## Recorded B-4 (Item 17) Decisions

Explicitly accepted design decisions so future contributors do not reopen or
blindly merge these paths without a concrete trigger:

| Sub-item | Decision | Rationale | CI Guard | Revisit Trigger |
| --- | --- | --- | --- | --- |
| **B8** Draft backends (`inkling::DsparkModel`) | Keep as-is; do not force a wrapper into `DraftRegistry` | `7` backends are registered (`FlashNextMtpDraftBackend`, `GemmaMtpDraftBackend`, `GlimmerDflashDraftBackend`, `QwenDFlashGpuDraftBackend`, `QwenMtpGpuDraftBackend`, `nemochonk-mtp`, `hy4-dfly`). `inkling::DsparkModel` is tightly coupled to target weights/buffers; wrapping it would add boilerplate with no runtime benefit. | `MIN_REGISTERED_DRAFT_BACKENDS = 7` and `ALLOWED_DRAFT_BACKEND_CLASSES` lock in `contract_audit.py`. | Revisit when `inkling` draft implementation is rewritten or decoupled from `Engine`. |
| **B9** Snapshot vs component cache (`10` blob runners vs `3` component caches) | Keep dual-track with hard cap | Live L4/L5 checks confirmed `0.0%` recompute on blob-snapshot engines (`nemochonk`, `inkling`, `gptoss`, `gemma4`, `glimmer`, `laguna`, `qwen`). Converting all 10 to component cache is multi-week high-risk churn with low immediate gain. | `MAX_SNAPSHOT_BLOB_RUNNERS = 10` in `contract_audit.py`. | Revisit only for a specific engine that requires fine-grained cross-conversation partial state sharing. |
| **B10** Sampling (`4` model-local `sampling.cpp` files) | Closed — no further refactor | `deepseek41flash/runtime/sampling.cpp` and `deepseek_v4_flash/runtime/sampling.cpp` (40 lines each) are thin C-ABI wrappers already calling `mbufo::sampling::BuildDistribution(...).Sample()`. `minimax_h3` and `qwen3_tts` are acoustic samplers (N/A for LLM). | `ALLOWED_PRIVATE_SAMPLING_FILES` lock in `contract_audit.py`. | Only if a new LLM adds custom non-core sampling math. |
| **B11** Tool-call scanners (`3` model-local `tool_calls.cpp` files) | Keep separate scanners; do not blind-merge | Wire formats differ: `deepseek41flash` uses spaced DSML tags (`<｜DSML｜ calls>` / `<｜DSML｜ invoke`), `deepseek_v4_flash` uses unspaced DSML tags (`<｜DSML｜tool_calls>` / `<｜DSML｜invoke`), and `hy4_flash` uses `<tool_call:opensource>`. Bare `kJsonOpeners` prefixes are already removed and tested. | `ALLOWED_PRIVATE_TOOL_SCANNER_FILES` and `bare_json_openers` checks in `contract_audit.py`. | Revisit only via a parameterized shared scanner backed by per-model wire-format tests. |
