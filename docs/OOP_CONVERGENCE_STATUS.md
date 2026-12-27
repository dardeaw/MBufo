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
  `RuntimeConfig` and `ProcessRuntimeConfig()`; both `text_model_runner.hpp`
  (`SharedCheckpointSlack`, `SharedPrefixMinTokens`) and
  `text_generation_scheduler.cpp` (`PeerPrefillTokens`, `mixed_mtp`,
  `mixed_batch`) now have **0** direct behavioral `std::getenv(MBUFO_*)` calls.
- **Backdoor Registry Hard Caps (`contract_audit.py`)**:
  - **L0 Adapters (`A4-1`/`A4-4`)**: capped at `11/11` `engine_adapter.hpp`
    files (`hy4_flash` included; `0` production `EngineRegistry::Create()` calls).
  - **B8 Draft Backends**: `5` registered (`FlashNextMtpDraftBackend`,
    `GemmaMtpDraftBackend`, `GlimmerDflashDraftBackend`,
    `QwenDFlashGpuDraftBackend`, `QwenMtpGpuDraftBackend`); `3` known
    unregistered/session-bound classes locked (`DflyDraftBackend`,
    `DsparkModel`, `NemoChonkMtpDraftBackend`).
  - **B9 Snapshots**: capped at `10/10` `ISnapshotCapable` blob runners.
  - **B10 Private Sampling**: locked to `4` files (`deepseek41flash`,
    `deepseek_v4_flash`, `minimax_h3`, `qwen3_tts`).
  - **B11 Private Tool Scanners**: locked to `3` files (`deepseek41flash`,
    `deepseek_v4_flash`, `hy4_flash`).
  - **B15 Sidecar Contract**: `KnownSidecars()` table present and
    `WarmupRequestFor()` `switch (spec.kind)` verified exhaustive (no `default:`).
- **B-5 Pinned Staging (B19)**: `glimmer_runner.cpp`, `inkling/engine.cpp`, and
  `inkling/dspark.hip` use `mbufo::hip::PinnedCopier`. Legacy hits reduced from
  25 to **14** (exclusively `src/models/qwen_image_21/hip/kernels.hip`, a
  double-buffered async `hipEvent_t` upload pipeline).
- **Header ABI & Codec Guards**: 0 header `#ifdef` data members; 0 new
  `check-kv-codec.py` violations (55 grandfathered hits capped).

## Formal Exemptions & Remaining Refactors

| Item | Status | Notes |
| --- | --- | --- |
| B-3 (`mmq/` 4-way fork) | Formally exempted | See [MMQ_FORK_AUDIT.md](MMQ_FORK_AUDIT.md): 0/45 byte-identical files, 16 diverged, 29 unique. |
| A4-4/5 (L0 `engine_adapter.*` / `EngineRegistry` retirement) | Deferred (capped `11/11`) | `EngineRegistry::Create()` has **0** production callers; adapters remain only for 7 `registry_pilot_test` targets and `continuation_contract_test`. |
| B-2 (remaining 167 behavioral `MBUFO_*` env vars) | Capped | Locked against growth (`MAX_BEHAVIORAL_ENV_VARS = 167`); `text_model_runner.hpp` and `text_generation_scheduler.cpp` migrated into `ProcessRuntimeConfig()`. Migrate remaining subsystems batch by batch. |
| B-4 (`B8`/`B9`/`B10`/`B11` private internals) | Capped & audited | Regression-locked in `contract_audit.py` backdoor registry; `B13` closed (`deepseek41` matches `kDeepSeek`, `nemochonk` now declares `ReasoningFamily::kNemoChonk` matching `low`/`high`/`max`); `B15` exhaustive contract verified. |
| Live GPU parity matrix | Partial | `nemochonk` `k8v4` verified live (Chinese, code, MTP, snapshot); remaining newly enabled 5-mode engines (`glimmer`, `gptoss`, `llama`, `qwen`/`qwen35moe`, `laguna`, `lfm3`) and `hy4_flash` `<tool_call:opensource>` await an idle GPU window for `verify_live_gate.py`. |
