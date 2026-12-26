# New engine guide (read before adding or porting any model)

This is the working checklist for any developer or agent adding a model, porting
an upstream engine, or extending an existing engine with a new variant. It joins
three things in one place: repository rules ([AGENTS.md](../AGENTS.md),
[DEVELOPMENT.md](DEVELOPMENT.md), [REFACTOR-LAYERING.md](REFACTOR-LAYERING.md)),
the **backend foundation contracts** in `src/core/engine`,
`src/core/speculative`, `src/cache`, and `src/cli/serve`, and the launch
procedure in [RELEASING.md](RELEASING.md#model-launch). For NPU-resident
pipelines, read [NEW_NPU_ENGINE_GUIDE.md](NEW_NPU_ENGINE_GUIDE.md) alongside
this document.

The foundation is ours. Upstream or reference implementations are raw material:
adapt them onto these contracts rather than bolting private plumbing beside
them.

## 0. Ground rules

- Production target is Linux x86-64, AMD Strix Halo `gfx1151`, HIP. A GPU
  engine must run its production path on the GPU; a host fallback exists only
  as a CPU reference/oracle (`EXCLUDE_FROM_ALL`).
- Model code, kernels, tests, tools, and numerical contracts live with the
  model in `src/models/<model>`. Shared device/math code belongs in
  `src/core/compute` and is reused, not copied. Search `src/core/compute`,
  `src/core/quant`, and sibling engines before writing a kernel.
- Layering (see [REFACTOR-LAYERING.md](REFACTOR-LAYERING.md)): dependencies point
  down only. `src/models/*` never includes `src/cli/*`; `src/core/*` never
  includes `src/models/*`. Virtual dispatch lives only in the host
  orchestration layer; kernels are free functions and plain structs. New files
  stay at or under 1500 lines (upstream-derived files are exempt and recorded in
  `UPSTREAM.md`).
- **Header ABI invariance (CI-enforced)**: Headers (`src/**/*.hpp`, `src/**/*.h`)
  must **not** wrap class or struct data members in feature `#ifdef` guards such
  as `MBUFO_ENABLE_*` or `ENGINE_ENABLE_*`. Keep object layouts identical across
  build modes using PIMPL (`struct Impl; std::unique_ptr<Impl>`) or
  unconditional opaque handles defined in `.cpp`. Enforced by
  `tools/ci/contract_audit.py --check` (`contract_audit_test`).
- **Blocked-KV codec single source of truth (CI-enforced)**: Kernels touching
  blocked KV rows or scales must use
  `src/core/compute/attention/blocked_kv_codec.hpp` (`LoadScaleF16`,
  `StoreScaleF16`, `KvCodecQ8`/`KvCodecFp8`/`KvCodecQ4`, `BlockedKvView`). Never
  redeclare `struct KvCodec*` / `struct CodecTraits`, and never write raw
  `__half2float(*reinterpret_cast<const __half*>(...))` scale reads or
  `= __float2half(sc)` scale writes. Enforced by `tools/ci/check-kv-codec.py`
  (`check_kv_codec_test`).
- **Pinned host staging for H2D/D2H transfers**: Stage host transfers through
  `src/core/hip/pinned_copy.hpp` (`mbufo::core::hip::PinnedCopyBuffer` and
  helpers: copy into pinned staging memory, then transfer to pageable host
  memory) instead of ad-hoc staging wrappers or synchronous copies into
  pageable buffers.
- **Serving contract gate, KV resolution, & single dispatch table (CI-enforced)**:
  Every GPU LLM runner derives from `HipTextModelRunner` and must implement both
  `ContractDeclarations()` and `AttentionDeclaration()` (pure virtual on
  `HipTextModelRunner`). All serving loads resolve KV quantization before
  allocating weights via `InferenceBackend::Impl::ResolveArchKv(...)`, funnel
  through `InferenceBackend::Impl::PublishLoadedTextRunner(...)`, and validate
  both pure-data declarations and capability interfaces via
  `ValidateRunnerContracts(...)` + `ProbeRunner(...)`. All
  `general.architecture` routing lives in `InferenceBackend::Impl::FindArchSpec`
  (`kArchLoaders[]`). Never add ad-hoc `if (architecture == ...)` branches,
  ad-hoc `EnforceMoeContract` calls, or duplicate `TextRunnerPool` publication
  blocks in `inference_backend.cpp`.
- **Has-a B execution interfaces & zero refusal macros/exceptions (CI-enforced)**:
  Do **not** define or use `MBUFO_RUNNER_*` boilerplate macros, do **not** throw
  or catch `MixedBatchRefused`, and do **not** add `bool* refused`
  out-parameters to engine batch APIs. Return `core::engine::BatchExecStatus`
  (`kExecuted`, `kRefused`, `kError`) and expose only supported optional fast
  paths via `MixedBatchOps()`, `JointPrefillOps()`, `BatchedDecodeOps()`,
  `BatchedAdvanceOps()`, and `CooperativePrefillOps()`.
- One canonical long option per behavior, no aliases. A successful
  optimization becomes the default without a new switch. Do not add new
  `MBUFO_*` environment variables as behavioral switches or A/B toggles; new env
  probes are blocked by policy and temporary probes must be removed before
  commit.
- Production paths keep quality. Numerical loosening requires a declared limit
  and a model-level check; never loosen a tolerance or replace a golden to
  admit a change.
- Never touch a running production service while developing. Test on an isolated
  free port (`--port 18741` or another verified unused port) with your own PID,
  and before every live load test clear prior loaded models (`/admin/eject` or
  stopping prior test servers) and confirm free device/host memory has returned
  to baseline.
- Weights never enter git. Models live under `/mnt/nvme-data/mbufo-models/`.
- Commit one launch/milestone item at a time, Conventional Commits, single line;
  stage only task-owned paths. Version and `CHANGELOG.md` are owned by the
  release flow; keep general `.md` documentation in current state only.

## 1. Work order

1. **Discover**: dump the GGUF header and tensor table (architecture string,
   hyper-parameters, every tensor name/shape/type). Read the reference
   implementation and identify components already present in sibling engines.
2. **Declare the foundation fit** (section 2) before coding: attention
   groups, split-K origin, KV support bitmask, MoE geometry, quantization
   formats, continuation, speculation, KV mode, and B execution interfaces. Each
   answer maps to a contract, `RunnerContractDeclarations`, and `RunnerPlan`.
3. **Implement the package** `src/models/<model>`: `config`, `weights`,
   `engine`, `kernels`, optional speculative draft, and `engine_adapter`.
4. **Register cleanly** (section 4) in `inference_backend.cpp` (`kArchLoaders[]`,
   `ResolveArchKv`, `PublishLoadedTextRunner`), `model_mapping.json`,
   `attention_golden.json`, `tools/ci/contract_audit.py`, and the docs catalogs.
5. **Verify** through the static guards, CPU PR tests (including model/runner
   unit tests), numeric oracles, negative KV rejection, concurrent execution,
   and the unified live server gate (section 5).
6. **Document and launch** (section 6).

Port from upstream by reading it for kernels and numerics, then rebuilding the
host side on our contracts. Keep upstream kernel files intact where practical
and record them in `UPSTREAM.md`. Translate upstream build definitions onto
`add_subdirectory` in the root `CMakeLists.txt`.

## 2. Foundation contracts

### 2.1 Runner & engine surface (`text_model_runner.hpp`, `engine_backend.hpp`, `engine_batch.hpp`)

- `TextModelRunner::ContractDeclarations()` exposes `RunnerContractDeclarations`
  (`engine_name`, `attention`, `attention_geometry`, `attention_kernels`,
  `moe`, `moe_geometry`, `moe_kernels`, `continuation`), and
  `TextModelRunner::AttentionDeclaration()` exposes
  `core::engine::AttentionDeclaration` (`geometry`, `kernels`, `kv_support`).
  Both are pure virtual on `HipTextModelRunner`, so every production GPU LLM
  runner must declare all three contracts and KV support to compile.
- `ValidateRunnerContracts(*runner)` is enforced both inside `ValidateRunner()`
  (`TextRunnerPool` construction) and inside
  `InferenceBackend::Impl::PublishLoadedTextRunner(...)` right before pool
  creation. A missing or inconsistent declaration or B-interface mismatch
  aborts load before sessions are allocated:
  - `engine_name` must be non-empty.
  - `ValidateAttentionContract` must pass whenever `attention == true`.
  - `ValidateKvSupport` must pass on `AttentionDeclaration()->kv_support`.
  - `ValidateMoeContract` must pass whenever `moe == true`; if `moe == false`,
    `moe_geometry->moe_layers` must be `0`.
  - `ValidateContinuationContract` must pass, `continuation.snapshot` must
    match `Descriptor().capabilities.snapshot`, and
    `continuation.runner_prefix_reuse` must match
    `Descriptor().capabilities.prefix_reuse`.
  - `ProbeRunner(*runner)` results (`RunnerPlan`: `mixed`, `joint_prefill`,
    `batched_decode`, `batched_advance`, `cooperative`) must match
    `Descriptor().capabilities` bidirectionally.
- Keep one shared `Describe*AttentionGeometry` / `Describe*AttentionKernels` /
  `Describe*KvSupport` / `Describe*Moe*` / `Describe*Continuation` helper set per
  model (typically exported from `src/models/<model>/engine_adapter.hpp` and
  called by both `engine_adapter.cpp` and `src/cli/serve/runners/<m>_runner.cpp`).
  Models without a separate `engine_adapter` declare their `Describe*` helpers
  alongside their runner and forward GGUF / trunk metadata.
- On the core engine surface (`EngineModel` / `EngineSession`),
  `EngineModel::Continuation()` is pure virtual, `Sync` uses
  `ClassifySyncPrefix`, `DecodeStep` wraps `SpeculativeSession`, batch methods
  return `core::engine::BatchExecStatus`, and optional `VisionCapable`,
  `SnapshotCapable`, `AttentionCapable`, `MoeCapable` are registered in
  `EngineRegistrar`.

### 2.2 Attention, Split-K, & KV-Support contract (`attention_contract.hpp`)

Populate `AttentionDeclaration` with all three parts:

1. **`AttentionGeometry`**: Declare every distinct attention shape
   (`AttentionGroup`: `kind` — `kSoftmaxGqa`, `kMla`, `kLinearRecurrent`,
   `heads`, `kv_heads`, `head_dim`, `window`, `sink`, `kv_format`, `layers`).
   - Core paths require softmax GQA geometry with `heads % kv_heads == 0`, and
     blocked KV paths require `head_dim % 32 == 0`.
   - Sliding-window layers see only `window` keys; the prefill chunk must be
     strictly smaller than the window (`ValidateChunkAgainstWindow`).
2. **`AttentionKernelInfo` (`decode` & `prefill`)**:
   - Models whose attention cannot use core kernels (MLA, linear/recurrent
     mixing, sparse/indexer attention, or upstream kernels) declare
     `AttentionKernelOrigin::kModelPrivate` with a non-empty `private_reason`.
     Hybrid models declare one group per kind.
   - Core decode paths (`kCore`) must guarantee `row_invariant = true` (row `r`
     of an `n`-row call equals the same row run alone, bitwise).
   - **Mandatory `decode.split_k_origin`**:
     - `SplitKOrigin::kCore`: uses shared core split-K reduction (valid only
       with compatible softmax GQA layers).
     - `SplitKOrigin::kModelPrivate`: engine-private split-K reduction;
       **requires** non-empty `split_k_reason`.
     - `SplitKOrigin::kNone`: direct/non-split-K decode (e.g. MLA compressed
       KV); **requires** non-empty `split_k_reason`.
3. **`KvSupport` (`Describe*KvSupport(...)`)**:
   - Declare native `KvMode` bitmask (`kF16`, `kQ8`, `kK8V4`, `kK4V8`, `kQ4`;
     `kKvBaseline = kF16 | kQ8 | kK8V4`; `kKvAllFive` for all five modes).
   - Declare `default_fallback` (must belong to `native_modes`).
   - If the frozen default `k8v4` is not in `native_modes`, `fallback_reason`
     **must** be non-empty.
   - If `(native_modes & kKvBaseline) != kKvBaseline`, `baseline_gap_reason`
     **must** be non-empty. Missing baseline modes emit a `[WARN] [kv]` log
     during validation.
   - Any explicit mode mapping shortcut in `explicit_mappings` must declare both
     valid endpoints and a non-empty `reason`.

### 2.3 MoE contract (`moe_contract.hpp`)

An MoE-capable engine sets `moe = true` (when `moe_layers > 0`) and declares
`MoeGeometry` (`moe_layers`, `experts`, `top_k`, `hidden`, `expert_ff`,
`shared_ff`, per-layer gate/up/down formats) and `MoeKernelInfo`.
`PublishLoadedTextRunner(...)` validates `ValidateMoeContract` and logs
`[moe-contract]` at load.

- Expert dots go through the shared row-dot layer
  (`core/quant/row_dot_traits.hpp`, `RowDot<F>`); private kernels require an
  explicit `private_reason`.
- Declare and satisfy `masks_inactive_slots` (negative expert ids and padding
  never touch memory) and `graph_capture_safe` (no host sync or data-dependent
  launch in decode MoE).
- Formats must be sized for their row width (`QuantizedRowBytes`); declared
  bytes per token are cross-checked by `tools/bench/moe_contract_check`.
- Hybrid families supporting both dense and MoE GGUFs (such as Gemma 4 and
  Qwen) set `moe = moe_geometry.moe_layers > 0`; dense artifacts must leave
  `moe_layers == 0`.

### 2.4 Quantization (`src/core/quant`, [QUANT_FORMATS.md](QUANT_FORMATS.md))

- Define formats once in `core/quant/quant_traits.hpp` with dequantizer,
  row-dot, and byte sizing rather than inside a model directory.
- Explicitly list accepted tensor types per tensor role; refuse anything else at
  load naming both tensor and type. Never decode one format as another.
- Mixed recipes (UD, XL) use heterogeneous tensor types: accept every format in
  the tensor table or document explicit load-time conversion cost.
- Update `QUANT_FORMATS.md`, model catalogs, and `model_mapping.json`
  `quant_formats` together.

### 2.5 KV cache & Strict KV Resolution Rule

- Modes are `f16`, `q8`, `k8v4`, `k4v8`, `q4`; the system default lives in
  `src/cli/serve/kv_defaults.hpp` (`kDefaultKvQuant`, currently `k8v4` with K4
  adaptive key rotation).
- **Strict KV resolution (`ResolveArchKv` / `ResolveKvMode`)**:
  - Both CLI startup (`--kv-quant`) and `/admin/load` (`kv_cache_quant`)
    preserve the raw mode string and exact `supplied` flag (`serve.cpp`) without
    prematurely rewriting or masking modes to `q8`.
  - **Explicitly supplied mode (`supplied == true`)**: If the requested mode is
    not in `native_modes` (or `explicit_mappings`), `ResolveKvMode` returns
    `false` and **rejects the load before allocating weights**. Never silently
    ignore, remap to `q8`, or fall back to `f16` when the user explicitly asked
    for an unsupported mode (including conditional constraints such as YaRN +
    F16-only or non-256 `head_dim`).
  - **Unsupplied default (`supplied == false`)**: Uses `default_fallback` from
    `KvSupport`, logs `[kv-contract] <arch>: ...`, and syncs any 4-bit grid
    environment state only after validation succeeds.
- Blocked Q8 requires `head_dim % 32 == 0` and must go through
  `core/compute/attention/blocked_kv.hpp` and
  `core/compute/attention/blocked_kv_codec.hpp`.
- **No codec forks**: `tools/ci/check-kv-codec.py` rejects any new `KvCodec*` or
  `CodecTraits` definition, raw `__half2float(*reinterpret_cast<const __half*>(...))`
  scale reads, or raw `= __float2half(sc)` scale writes outside
  `blocked_kv_codec.hpp`. Use `LoadScaleF16` / `StoreScaleF16` (or
  `__builtin_memcpy` / `std::memcpy` into `__half` for non-KV weight/GEMM
  dequantization).
- Engine KV mode support and fallback rules must stay synchronized across
  `Describe*KvSupport(...)`, `tests/contracts/attention_golden.json`,
  `kv_defaults.hpp` / `model_admin_api.cpp`, and `model_mapping.json` `kv_cache`.
- Sliding-window, SSM state, and indexer/pooled keys must document their exact
  layout and snapshot format.

### 2.6 Continuation and cache (`continuation_contract.hpp`, `src/cache`, [KV-CACHE.md](KV-CACHE.md))

Provide three independent declarations (`Yes()` or `No(reason)`):

- `snapshot`: full live session state serialize/restore (`SnapshotCapable`).
- `runner_prefix_reuse`: runner advertises `prefix_reuse` and implements
  checkpoint capture / restore-or-fork.
- `component_cache`: engine ships a `cache::Adapter` (components, mutation
  guard, slots); requires `snapshot`.

Requirements from [KV-CACHE.md](KV-CACHE.md): checkpoints capture exact token
boundaries; reused frontiers are frozen before prefill mutates them; admission is
advisory; eviction never skips a victim; persistence identity covers model,
tokenizer, template, layout, precision, and context policy.
`ContractDeclarations()->continuation` must agree with
`TextModelRunner::Descriptor().capabilities` (`snapshot` and `prefix_reuse`), and
enforcing `ISnapshotCapable` / `UsesComponentCache` agrees with both.

### 2.7 Speculative decoding (`src/core/speculative`)

- Draft heads implement `IDraftBackend` and publish in `DraftBackendRegistry`
  (target-bound or session-bound). Weight loading, draft architecture,
  acceptance policy, and target verification stay model-side.
- Greedy speculation must match plain autoregressive output token-for-token.
  Sampled proposals must be lossless (`ProposeSampled`,
  `SupportsSampledProposals`) with per-request RNG isolation.
- Verification requires row-invariant decode attention and reuses the engine's
  existing KV layout.
- Implement `AcceptFeedback`, `PrimeTargetContext` / `AppendTargetContext`, draft
  snapshot payloads, `RequiresTargetHiddenStates`, and
  `TargetHiddenLayerIds` cleanly when stateful.

### 2.8 Serving runner, Has-a B interfaces, & batching (`src/cli/serve/text_model_runner.hpp`, [MIXED_BATCH.md](MIXED_BATCH.md))

- Derive from `HipTextModelRunner` (which requires `ContractDeclarations()`,
  `AttentionDeclaration()`, and `reasoning_capability()`).
- **No macros, no flow-control exceptions, no `bool* refused`**:
  - Never use `MBUFO_RUNNER_SERIAL_DECODE_BATCH`,
    `MBUFO_RUNNER_SERIAL_ADVANCE_BATCH`, or `MBUFO_RUNNER_NO_MIXED_BATCH`.
  - Never declare, throw, or catch `MixedBatchRefused`.
  - Never use `bool* refused` out-parameters on engine batch APIs; return
    `core::engine::BatchExecStatus` (`kExecuted`, `kRefused`, `kError`). When a
    precondition/shape check fails **before mutating state**, return
    `BatchExecStatus::kRefused` so the pool/scheduler cleanly runs serial
    fallback.
- **Expose only supported capabilities via the five B query accessors** (the
  base class returns `nullptr` for all five; implement non-owning inner `final`
  structs as runner members so probing performs zero heap allocation):
  - `MixedBatchOps()` -> `const MixedBatchCapable*` (`AdvanceBatchWithPrefillChunk`, `DecodeBatchWithPrefillChunk`, returning `BatchExecStatus`).
  - `JointPrefillOps()` -> `const JointPrefillCapable*` (`PrefillChunks` returning `BatchExecStatus`, `MaxLanes()`). Implement natively only when multi-client prefill beats serial.
  - `BatchedDecodeOps()` -> `const BatchedDecodeCapable*` (`DecodeBatch`, `MaxWidth()`). Return `nullptr` when multi-token/speculative decode is disabled; `TextRunnerPool::DecodeBatch` falls back to `BatchedAdvanceOps()` or `SerialDecodeBatch(*runner, decodes)`.
  - `BatchedAdvanceOps()` -> `const BatchedAdvanceCapable*` (`AdvanceBatch`, `MaxWidth()`). Return `nullptr` to route through `SerialAdvanceBatch(*runner, advances)`.
  - `CooperativePrefillOps()` -> `const CooperativePrefillCapable*` (`SupportsYield()`, `SupportsPoll()`, `SupportsRollback()`, `SupportsMarks()`).
- **Bidirectional `ValidateRunnerContracts` parity**: `ProbeRunner(*runner)` is
  enforced against `Descriptor().capabilities`:
  - `caps.mixed_prefill_decode == (plan.mixed != nullptr)`
  - `caps.batched_multi_token_decode == (plan.batched_decode != nullptr)`
  - `caps.shared_prefill_chunks => (plan.joint_prefill != nullptr)`
  - Any cooperative flag (`layered_prefill`, `prefill_poll`, `prefill_rollback`,
    `prefill_marks`) requires `plan.cooperative != nullptr` matching each
    corresponding `Supports*()` method.
- Merged decode+prefill steps must preserve completion correctness (greedy
  parity and declared logit bounds). Never claim batched speedups without
  measuring multi-stream throughput and fairness.

### 2.9 Tokenizer, template, reasoning, vision

- Tokenizer pre-type, special tokens, BOS/EOS, and chat template must match the
  reference token-for-token on fixtures. Control/tool tokens live in the model
  family directory.
- Register the reasoning family in `src/core/reasoning.hpp`
  (`CapabilityForFamily`) and implement `reasoning_capability()` on the runner
  (pure virtual).
- **Important `ReasoningBudgetTags()` default**:
  `TextModelRunner::ReasoningBudgetTags()` defaults to returning
  `{"<think>", "</think>", {"</think>"}}` — **not** empty tags. Engines that do
  not emit `<think>` tags or that use family-specific delimiters (such as Gemma
  4, Glimmer, GPT-OSS, LLaMA, Nemochonk) **must** explicitly override
  `ReasoningBudgetTags()`.
- Register the chat dialect (`src/cli/serve/chat_dialect.hpp`) when the model
  uses thinking or tool-call markup, and ensure streaming tool suppression does
  not leak partial/spaced control tags into `content`.
- Vision-capable models derive `VisionCapable` and document `mmproj` pairing and
  cache identity.

### 2.10 Foundation feature and interface map (fill this in for every engine)

Every engine card (`docs/models/<model>/README.md`) must fill in a row for each
interface/contract below (`native` + verification evidence, or
`not supported: <reason>`):

**Serve-level (`TextModelRunner`)**

| Interface / flag | Where | Contract summary |
|---|---|---|
| `ContractDeclarations` / `AttentionDeclaration` / `ValidateRunnerContracts` | `src/cli/serve/text_model_runner.hpp`, `src/cli/serve/inference_backend.cpp` | Pure virtual on `HipTextModelRunner`; unified gate validates `Attention` / `KvSupport` / `MoE` / `Continuation` and `ProbeRunner()` consistency before `TextRunnerPool` creation inside `PublishLoadedTextRunner` and `ValidateRunner`. |
| `TextRunnerCapabilities` | `src/cli/serve/text_model_runner.hpp` | Capabilities must match implemented interfaces and B query accessors (`incremental_prefill`, `snapshot`, `fork`, `prefix_reuse`, `in_pass_checkpoint`, `prefill_marks`, `prefill_poll`, `partial_prefill_retention`, `prefill_rollback`, `mixed_prefill_decode`, `layered_prefill`, `multi_token_decode`, `batched_multi_token_decode`, `shared_prefill_chunks`). |
| `MixedBatchOps` / `JointPrefillOps` / `BatchedDecodeOps` / `BatchedAdvanceOps` / `CooperativePrefillOps` | `text_model_runner.hpp`, `engine_batch.hpp` | Has-a capability pointers probed once into `RunnerPlan` (`ProbeRunner`); batch/merged methods return `BatchExecStatus` (`kExecuted` / `kRefused` / `kError`); unsupported accessors return `nullptr` (serial fallback via `SerialDecodeBatch` / `SerialAdvanceBatch`). |
| `ISnapshotCapable` | `text_model_runner.hpp` | Single-blob snapshot/restore; `SnapshotPayloadBytes` must match captured bytes (history included) or logs report `reservation_mismatch`. |
| `UsesComponentCache`, `BindComponentState`, `ReconcileComponentState` | `text_model_runner.hpp`, `src/cache` | Multi-component continuation cache (`cache::Adapter`) instead of monolithic `ISnapshotCapable`. |
| `CheckpointPosition`, `PrefillCheckpointBytes`, `PrefillThrough`, `PreparePrefixReuse` | `text_model_runner.hpp` | Shared-prefix boundary capture and branch-point learning (`MBUFO_SHARED_PREFIX_MIN`, `MBUFO_SHARED_CHECKPOINT_SLACK`). |
| Persistent snapshot hooks + `Descriptor().persistence` | `text_model_runner.hpp` | Restart-safe disk prompt cache. |
| `SupportsConstrainedSpeculative`, `DecodeSpeculativeImpl`, `NgramRows` | `text_model_runner.hpp` | Speculative decoding and n-gram lookup integration. |
| `ToolFormat`, `ReasoningBudgetTags`, `reasoning_capability`, `PreparePrompt`, `RenderPrompt`, `CountPromptTokens` | `text_model_runner.hpp` | Tool format, reasoning contract, tag override if non-`<think>`, prompt rendering/counting. |
| `ResourceClaim`, `MeasuredResources`, `SupportedPlans`, `PollDevice`, `DeviceUsable`, `ReleaseAllDeviceMemory`, `Idle` | `text_model_runner.hpp` | Memory admission, health probing, and complete GPU/host release on eject. |
| `SetCancellationCheck`, `PrepareCancellation` | `text_model_runner.hpp` | Cooperative cancellation paired with rollback/retention flags. |

**Core / engine / modality interfaces**

| Interface | Where | Purpose |
|---|---|---|
| `AttentionCapable` | `src/core/engine/attention_contract.hpp` | Attention groups, SWA, sinks, split-K origin, KV modes (`Describe*AttentionGeometry` / `Describe*AttentionKernels` / `Describe*KvSupport`). |
| `MoeCapable` | `src/core/engine/moe_contract.hpp` | MoE geometry and kernel compliance (`Describe*MoeGeometry` / `Describe*MoeKernels`). |
| `ContinuationDeclaration` | `src/core/engine/continuation_contract.hpp` | Snapshot, runner prefix reuse, and component-cache contract (`ValidateContinuationContract`). |
| `BatchExecStatus` / `SnapshotCapable` / `VisionCapable` | `src/core/engine/engine_batch.hpp` | Exception-free batch status plus engine-level snapshot and vision interfaces. |
| `IDraftBackend` / `IDraftBackendSnapshot` | `src/core/speculative/draft_backend.hpp` | Speculative draft head and rollback snapshot. |
| `ISpeculativeTargetExecutor` | `src/core/speculative/speculative_verifier.hpp` | Target verification executor. |
| `IChatDialect` | `src/cli/serve/chat_dialect.hpp` | Chat template / reasoning / tool-call dialect. |
| `IWeightSource` | `src/core/compute/npu/engine/npu_op.hpp` | NPU engines only: weight loading source. |
| `IPrefillLayerOp` / `IDecodeLayerOp` | `src/core/compute/npu/` | NPU prefill and decode layer ops. |
| `INpuServable` | `src/core/compute/npu/npu_servable.hpp` | In-process NPU model. `Open`, `Warm`, and `Close` are pure virtual and `Load` always warms up: a servable whose warm-up fails is closed again and never reports Ready. |
| `WarmInstance` | `src/cli/serve/npu_vision_service.cpp` | Exhaustive switch over the vision/OCR model kinds: a new kind does not compile until it defines its warm-up, which runs before the model is listed as loaded. |
| `DitPipeline` | `src/cli/serve/dit_pipeline.hpp` | Base of every DiT image engine. The whole flow (prompt cache, text-encoder memory, noise, steps, cancellation, scratch release, VAE, RGBA, timing) is `final`; an engine implements only the pure virtual model stages. Improvements to the flow belong here so that every engine gets them. |
| `AsrPipeline` | `src/cli/serve/asr_pipeline.hpp` | Base of every in-process NPU speech recogniser: audio decoding, chunk loop, live text, cancellation, and joining are shared; model stages are pure virtual. Qwen3-ASR variants derive from `QwenAsrPipeline` and add only their thinker. `AsRunner` warms the engine up by running those same stages, so no engine can skip it. |
| `TtsPipeline` | `src/cli/serve/tts_pipeline.hpp` | Base of every in-process NPU speech synthesiser: reference-voice cache, cancellation, audio delivery, timing, and warm-up are shared; begin, speaker and speech encoders, prompt, codec generation, and vocoder are pure virtual. The vocoder runs beside the codec generation in fixed pieces, so both must not share mutable state. Check a frame decoder's hidden states against an exact run before moving it to fused NPU layers: the error feeds back, and speech that never ends is the symptom. |
| `NpuTextEncoder` | `src/core/compute/npu/npu_text_encoder.hpp` | Base of every NPU text encoder (embedding and reranking). `ForwardBatch` stacks the texts of a request, computes a start they share once, and picks the host for very short input; it is not virtual, and a model supplies only its graph, limits, and host crossover. `EmbeddingRunner` and `RerankRunner` have a batch entry point only. |
| `NpuBatchJob` | `src/core/compute/npu/npu_scheduler.hpp` | The only kind of work `NpuScheduler` accepts. Pure virtual: which jobs belong together, how many rows a job adds, and how to run several at once. Requests that arrive while the NPU is busy and share a group run as one batch; an idle NPU never waits for company. Models that turn a text into one row of numbers (text encoders, D3) derive from `NpuTextBatchModel`, implement one batched forward, and get it all through `Submit`. Do not hold a lock while submitting, or requests can never meet in the queue. |
| `VlmLanguageModel` / `VlmGeneration` | `src/core/compute/npu/engine/npu_vlm_lm.hpp` | Text generation of every in-process NPU vision-language and OCR model. Call `BeginText` before a prefill or restore, `Start` after it, then `Step` with all replies in progress: one runs on the fused NPU layers, several share one pass over the weights. A decode layer that keeps state on the NPU must implement `IDecodeLayerOp::SyncToHost` (pure virtual), or a reply could not be put aside. |
| `PaddleGraph::Read` + `OpenVisionTower` | `src/core/compute/npu/engine/npu_paddle_graph.hpp` | How a vision tower is loaded: weights stay on disk, large matrices are fused, quantized to Q8 for the NPU, and cached; attention and activations run on the shared host cores. |
| `ImageBackend::Warmup` | `src/cli/serve/image_backend.hpp` | Pure virtual. Prepares the weights of every stage; `ImageService` runs it at creation and `/ready` answers 503 until it returns. A load that only maps files is not a load. |
| `WarmupRequestFor` | `src/cli/serve/npu_sidecar_proxy.cpp` | Exhaustive switch over `SidecarLaunchSpec::Kind`: a new kind does not compile until it defines its warm-up. `/admin` shows `PREPARING`, `READY`, or `WARM-UP FAILED` from the result. |

## 3. Package skeleton

```text
src/models/<model>/
  CMakeLists.txt            # static library mbufo_<model>; CPU oracle EXCLUDE_FROM_ALL
  config.{hpp,cpp}          # GGUF metadata -> config, fail naming the key
  weights.{hpp,cpp}         # tensor binding by name/shape/type, strict accepted lists
  engine.{hpp,cpp}          # Model, Session, kernel orchestration (no #ifdef members in .hpp; BatchExecStatus returns)
  engine_adapter.{hpp,cpp}  # EngineModel/EngineSession + Describe* helpers + EngineRegistrar
  kernels/                  # HIP kernels using blocked_kv_codec.hpp & core/quant/
  draft_*.{hpp,cpp}         # optional speculative head(s)
  reference.{hpp,cpp}       # CPU reference for oracles
tests/models/<model>/       # unit & contract tests
docs/models/<model>/        # README.md, BENCHMARKS.md, QUALITY.md
```

## 4. Serve registration touch points

Mirror every registration point of an active sibling engine:

| Place | What |
| --- | --- |
| Root `CMakeLists.txt` | `add_subdirectory`, link into `mbufo_llm_cli`, add runner source to both runner lists |
| `src/models/<m>/engine_adapter.{hpp,cpp}` | Export `Describe*AttentionGeometry`, `Describe*AttentionKernels`, `Describe*KvSupport`, `Describe*MoeGeometry`, `Describe*MoeKernels` (or alongside runner if no adapter) |
| `src/cli/serve/runners/<m>_runner.cpp` | `HipTextModelRunner` subclass implementing `ContractDeclarations()`, `AttentionDeclaration()`, has-a B capability accessors (`*Ops()`), and `ReasoningBudgetTags()` override if needed |
| `src/cli/serve/runners.hpp`, `runners/runner_common.{hpp,cpp}` | `Make<M>Runner` declaration, shared aliases |
| `src/cli/serve/inference_backend.{hpp,cpp}` | Register GGUF architecture string in `InferenceBackend::Impl::FindArchSpec` (`kArchLoaders[]`); resolve KV via `ResolveArchKv(...)`; publish runner only via `PublishLoadedTextRunner(...)`; pass optional GGUF geometry into `load(...)` overloads |
| `src/cli/serve/kv_defaults.hpp`, `model_admin_api.cpp` | KV mode defaults, admin options, and architecture metadata |
| `src/cli/serve/ui/model_admin.html` | Admin UI integration |
| `src/core/reasoning.hpp` | `ReasoningFamily` and `CapabilityForFamily` |
| `tools/ci/contract_audit.py` | Register engine under `LLM_ENGINES` (or modality under `NON_LLM_MODALITIES`) |
| `tests/contracts/attention_golden.json` | Freeze the engine's `AttentionDeclaration` / `KvSupport` / `SplitKOrigin` golden baseline |
| `model_mapping.json` | Catalog id, task, engine, `match` (`gguf_arch`, filename patterns), `quant_formats`, `speculative`, `kv_cache`, routes |
| `docs/MODEL_CATALOG.md`, `.zh-Hant.md`, `.zh-CN.md` | Keep model lists synchronized across all three catalogs |
| `docs/models/README.md`, `docs/QUANT_FORMATS.md` | Model index row and accepted tensor formats |
| `tests/server/kv_defaults_test.cpp`, `tests/core/attention_contract_test.cpp`, `tests/models/snapshot/`, `tests/cli/text_model_runner_test.cpp` | KV mode, attention contract, snapshot round-trip, `ValidateRunnerContracts`, and `RunnerPlan` regression coverage |

Startup production configuration (`startup_models`) is operator-owned and must
not be altered during feature or engine development.

## 5. Verification

Every change must run the static guards, CPU regression suite, GPU/NPU build,
numeric/prefill oracle, negative KV rejection, concurrent execution parity, and
the bundled live server gate before reporting ready:

| Layer | Evidence / command |
| --- | --- |
| Blocked-KV codec guard | `python3 tools/ci/check-kv-codec.py --repo .` (0 non-grandfathered violations) |
| Contract, ABI, & B-interface audit | `python3 tools/ci/contract_audit.py --repo . --check` (0 header `#ifdef` data members, 13+ LLM runner `ContractDeclarations()` & `AttentionDeclaration()`, `0` scattered arch branches in `inference_backend.cpp`, all LLM runners routed via `PublishLoadedTextRunner`, `5/5` B interfaces, `ProbeRunner`, `0` `MBUFO_RUNNER_*` macros, `0` `MixedBatchRefused`, `0` `*refused` out-params) |
| Docs & Python unit suite | `python3 tools/ci/check-docs.py` and `python3 -m unittest tests/tools/contract_audit_test.py tests/tools/check_docs_test.py tests/tools/check_kv_codec_test.py tests/tools/verify_live_gate_test.py -v` |
| PR CPU suite | `cmake --preset cpu-test && cmake --build build/cpu-test --target check-pr -j 16` (includes `attention_contract_test`, `continuation_contract_test`, `text_model_runner_test`, `text_generation_scheduler_test`) |
| Full GPU + NPU server build | `cmake --build build/linux-npu --target mbufo -j 16` |
| Format check | `python3 tools/ci/check-format.py` (clean formatting on changed C++/HIP files) |
| Loader / metadata / KV rejection | Malformed/truncated fixtures, inconsistent contract declarations, and unsupported explicit `--kv-quant` flags fail cleanly before allocating weights; unsupplied flags resolve `default_fallback` with `[kv-contract]` |
| Tokenizer / template | Exact token ID match against reference on fixed prompts |
| Kernel / prefill oracle | `mbufo bench llm -m <model> --validate-prefill 128` (`finite=1`, `scalar_winner_rank<=3` / model cosine check) |
| Whole model | Matched-token comparison against an independent reference: same token history, compare next-token distributions per position (KL, top-1, top-k overlap, NLL); first diverging layer on any mismatch |
| Attention / state / MoE | `tools/bench/moe_contract_check`, `tools/bench/attn_contract_check`, `[moe-contract]` load log, long-context boundary, SWA boundaries, snapshot/restore round-trip, fresh versus reused state |
| Speculation | Greedy equals AR; sampled replay with fixed seed; acceptance numbers |
| Batching | Batched/merged lanes match solo (bit-identical where unchanged; greedy token parity and declared logit bounds where batch dimensions change) |
| Concurrent cold prefill | 4 clients with unique prompts, `max_tokens=1`, tok/s over all prompt tokens versus one at a time; greedy output equal to sequential; a tie or better is kept, a loss is not shipped. Never quote a prompt-cache hit as prefill speed |
| Prompt cache / shared prefix | Repeat and shared-head prompts report cached tokens, output byte-identical to a cold run, no `reservation_mismatch` in the log |
| Serving | Direct versus HTTP, concurrent independent requests, cancellation, multi-turn reuse, restart with disk cache |
| Live 5-gate & concurrency verification | Isolated port check via `tools/ci/verify_live_gate.py` (or `PYTHONPATH=tools python3 -m mbufo.verify`) covering `/health` + `/v1/models` + `/admin/models`, clean output & no leaked control tags, streaming/non-streaming tool calls & round-trip, prompt cache reuse (`cached_repeat` + `cached_extend` + multi-turn `tool_loop_cache`, zero `reservation_mismatch`), speculative `draft_tokens > 0`, and vision color split (or HTTP 4xx rejection on text-only models); pair with overlapping concurrent requests exercising `BatchedDecodeOps`, `BatchedAdvanceOps`, `MixedBatchOps`, `JointPrefillOps`, and serial fallback |
| Retrieval | Needle recall test at 32K / 128K and at the engine's maximum length for every KV mode the model offers |
| Performance | One comparable release build, prefill and decode per context depth, timings per request and phase with 5% and 3 ms tolerance, never averaged |
| Memory cleanup | Before loading each model and after stopping test servers, verify GPU VRAM & host RAM returned cleanly and no stray test processes remain |

### Unified verification entrypoint (`tools/mbufo/verify/`)

```sh
python3 tools/ci/verify_live_gate.py \
  --url http://127.0.0.1:18741 \
  --expect-speculative mtp \
  --expect-vision on
```

Use `--expect-speculative off` for non-speculative runs and `--expect-vision off`
for text-only models. Pair this live gate with `tools/bench/verify_suite.py`
(`--validate-prefill` numeric checks and `tool_ladder`) and
`tests/functional/run.py` for full SDK/cache/disk-restart suites.

A skip caused by a missing model or device is not a pass. "It returned 200" is
not a pass. Record metric, threshold, binary revision, and the exact command.

## 6. Launch checklist

Follow [RELEASING.md "Model launch"](RELEASING.md#model-launch) and verify:

- [ ] Section 2.10 table completed in `docs/models/<model>/README.md` (`native` +
      proof, or `not supported: <reason>`).
- [ ] `ContractDeclarations()` and `AttentionDeclaration()` implemented on the
      `HipTextModelRunner` subclass, `Describe*KvSupport()` +
      `tests/contracts/attention_golden.json` updated, GGUF architecture
      registered in `kArchLoaders[]`, and load wired via `ResolveArchKv(...)` +
      `PublishLoadedTextRunner(...)`.
- [ ] Optional batch paths use has-a B interfaces (`*Ops()`) and
      `BatchExecStatus` without `MBUFO_RUNNER_*` macros, `MixedBatchRefused`,
      or `bool* refused`.
- [ ] Attention groups, split-K origin, MoE geometry, formats, continuation,
      speculation, KV modes, and batching documented in the model card.
- [ ] Registered in `tools/ci/contract_audit.py` and `model_mapping.json`.
- [ ] Static guards pass: `check-kv-codec.py --repo .`, `contract_audit.py --repo . --check`, `check-docs.py`, and `check-pr`.
- [ ] Negative KV rejection verified (explicitly unsupported `--kv-quant`
      rejects before loading weights).
- [ ] Unified live gate and concurrent execution pass on an isolated port
      (`python3 tools/ci/verify_live_gate.py --url http://127.0.0.1:<port> --expect-speculative <mode> --expect-vision <on|off>`).
- [ ] `docs/models/<model>/` has `README.md`, `BENCHMARKS.md`, `QUALITY.md`.
- [ ] `tools/ci/check-format.py` and `tools/ci/check-docs.py` pass; third-party code is recorded in `THIRD_PARTY_NOTICES.md`.
- [ ] No stray debug hooks, unguarded `MBUFO_*` switches, or header `#ifdef` members introduced.
- [ ] GPU/host memory cleared between model loads; all test servers stopped cleanly after verification.

## 7. Model notes

### Muse Glimmer 1.5 (30B, `muse-glimmer` architecture)

Dense, 52 layers, hidden 6656, 32 heads, 2 KV heads, head_dim 128, per-layer
sliding-window pattern (window 2048), attention output gate, post-attention and
post-FFN norms, final logit softcapping 20, 1M native context, vocabulary 202048,
pre-tokenizer `inkling2`. Variant work must maintain SWA chunk-versus-window rules
and shared-quant alignment in `src/core/quant`.

### Mistral 5 Nano 95B-A7B (`nemochonk` architecture)

Hybrid SSM + attention, 40 layers, hidden 3072, 512 routed experts (10 active) +
shared expert, latent MoE (768), hyper-connections (3), indexer sparse
attention, 1M context, vocabulary 262144, pre-tokenizer `tekken-num3`, MTP head,
and Pixtral vision encoder.
