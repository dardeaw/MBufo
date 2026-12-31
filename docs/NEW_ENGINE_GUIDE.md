# New engine guide (read before adding or porting any model)

This is the working checklist for any agent that adds a model, ports an
upstream engine, or extends an existing engine with a new variant. It joins
three things that used to live apart: the repository rules
([AGENTS.md](../AGENTS.md), [DEVELOPMENT.md](DEVELOPMENT.md),
[REFACTOR-LAYERING.md](REFACTOR-LAYERING.md)), the **backend foundation
contracts** in `src/core/engine`, `src/core/speculative`, `src/cache`, and
`src/cli/serve`, and the one-time launch procedure in
[RELEASING.md](RELEASING.md#model-launch). For NPU-resident pipelines, read
[NEW_NPU_ENGINE_GUIDE.md](NEW_NPU_ENGINE_GUIDE.md) alongside this document.

The foundation is ours. Code taken from upstream or another project is
raw material: it is adapted onto these contracts, never bolted on beside
them. A port that "works" through private plumbing is rejected.

## 0. Ground rules

- Code runs on every RDNA 3.5 APU: gfx1150, gfx1151, gfx1152 and gfx1153. Use
  `MBUFO_GFX115X()` in kernels and `IsSupportedGpuArch` in host checks
  (`src/core/hip/gpu_arch.hpp`); never test for one chip. A real hardware
  difference needs an entry in `SINGLE_CHIP_ALLOWED` (`tools/ci/contract_audit.py`).
- Production target is Linux x86-64, AMD Strix Halo `gfx1151`, HIP. A GPU
  engine must run its production path on the GPU; a host fallback exists only
  as a CPU reference/oracle (`EXCLUDE_FROM_ALL`).
- Model code, kernels, tests, tools and numerical contracts live with the
  model in `src/models/<model>`. Shared device/math code goes to
  `src/core/compute` and is reused, not copied. Before writing a kernel, search
  `src/core/compute`, `src/core/quant` and a sibling engine for it.
- Layering (see [REFACTOR-LAYERING.md](REFACTOR-LAYERING.md)): dependencies point
  down only. `src/models/*` never includes `src/cli/*`; `src/core/*` never
  includes `src/models/*`. Virtual dispatch lives only in the host
  orchestration layer; kernels are free functions and plain structs. New files
  stay at or under 1500 lines (upstream-derived files are exempt and recorded
  in a `UPSTREAM.md`).
- **Header ABI invariance (CI-enforced)**: Headers (`src/**/*.hpp`,
  `src/**/*.h`) must **not** wrap class or struct data members in feature
  `#ifdef` guards such as `MBUFO_ENABLE_*` or `ENGINE_ENABLE_*`. Keep object
  layouts identical across build modes using PIMPL (`struct Impl;
  std::unique_ptr<Impl>`) or unconditional opaque handles defined in `.cpp`.
  Enforced by `tools/ci/contract_audit.py --check` (`contract_audit_test`).
- **Blocked-KV codec single source of truth (CI-enforced)**: Kernels touching
  blocked KV rows or scales must use
  `src/core/compute/attention/blocked_kv_codec.hpp` (`LoadScaleF16`,
  `StoreScaleF16`, `KvCodecQ8`/`KvCodecFp8`/`KvCodecQ4`, `BlockedKvView`). Never
  redeclare `struct KvCodec*` / `struct CodecTraits`, and never write raw
  `__half2float(*reinterpret_cast<const __half*>(...))` scale reads or
  `= __float2half(sc)` scale writes. Enforced by `tools/ci/check-kv-codec.py`
  (`check_kv_codec_test`).
- **Pinned host staging for H2D/D2H transfers**: Stage host transfers through
  `src/core/hip/pinned_copy.hpp` (`mbufo::hip::PinnedCopier` and helpers: copy
  into pinned staging memory, then copy to pageable host memory) instead of
  ad-hoc `PinnedGuard`/`snap_stage_` wrappers or synchronous transfers directly
  into pageable host memory. (Only `qwen_image_21/hip/kernels.hip` keeps a
  double-buffered async `hipEvent_t` upload pipeline, capped at 14 hits in
  `contract_audit.py`.)
- **Serving contract gate, KV resolution & single dispatch table
  (CI-enforced)**: Every GPU LLM runner derives from `HipTextModelRunner` and
  must implement `ContractDeclarations()` and `AttentionDeclaration()` (pure
  virtual on `HipTextModelRunner`). All serving loads resolve KV quantization
  before allocating weights via `InferenceBackend::Impl::ResolveArchKv(...)`
  (logging `[kv-contract] <arch>: effective=...`), funnel through
  `InferenceBackend::Impl::PublishLoadedTextRunner(...)`, and validate both
  pure-data declarations and capability interfaces via
  `ValidateRunnerContracts(...)` + `ProbeRunner(...)`. All
  `general.architecture` routing lives in `InferenceBackend::Impl::FindArchSpec`
  (`kArchLoaders[]`). Never add ad-hoc `if (architecture == ...)` branches,
  ad-hoc `EnforceMoeContract` calls, or duplicate `TextRunnerPool` publication
  blocks in `inference_backend.cpp`.
- **Has-a B execution interfaces & zero refusal macros/exceptions
  (CI-enforced)**: Do **not** define or use `MBUFO_RUNNER_*` boilerplate macros,
  do **not** throw or catch `MixedBatchRefused`, and do **not** add `bool*
  refused` out-parameters to engine batch APIs. Return
  `core::engine::BatchExecStatus` (`kExecuted`, `kRefused`, `kError`) and
  expose supported optional execution paths only via `MixedBatchOps()`,
  `JointPrefillOps()`, `BatchedDecodeOps()`, `BatchedAdvanceOps()`, and
  `CooperativePrefillOps()`. Runners must **never** call `SerialDecodeBatch`
  or `SerialAdvanceBatch` directly; `TextRunnerPool` owns serial fallback on
  `BatchExecStatus::kRefused`.
- **Explicit KV 4-bit options, mapping parity & hard KV baseline CI gate
  (CI-enforced)**: `ResolveArchKv(...)` passes explicit
  `ModelOptions::kv_key_4bit` / `kv_value_4bit` flags into each engine loader —
  never mutate `MBUFO_KV_Q4` / `MBUFO_KV_V4` in `inference_backend.cpp`
  (`kv_grid_env_mutations == 0`). `src/core/engine/runtime_config.hpp` provides
  the canonical `RuntimeConfig` surface for progressive env convergence. Every
  engine in `tests/contracts/attention_golden.json` must meet `kKvBaseline`
  (`f16`, `q8`, `k8v4`) or carry a formal exemption (`baseline_exempt: true`,
  non-empty `baseline_gap_reason`, and `exemption_expiry`). Every chat entry in
  `model_mapping.json` must match `attention_golden.json` `kv_cache` modes.
- **Tool-call opener & non-empty ID boundary guards (CI-enforced)**: Every GPU
  LLM runner must override `ToolFormat()`. `chat_dialect.cpp` `kJsonOpeners`
  must use explicit delimited openers (never bare `"<tool_call"` /
  `"<tool_calls"` prefixes or duplicates). Serialization and streaming
  boundaries (`ToolCallsJson` and `StreamingToolCalls::Update`) ensure every
  emitted `ParsedToolCall::id` is non-empty by filling empty IDs with
  `RandomId("call_")`. See [OOP_CONVERGENCE_STATUS.md](OOP_CONVERGENCE_STATUS.md)
  and [MMQ_FORK_AUDIT.md](MMQ_FORK_AUDIT.md) for current matrix status and
  documented exemptions.
- One canonical long option per behavior, no aliases. A successful
  optimization becomes the default without a new switch. Do not add `MBUFO_*`
  environment variables as A/B or rollback switches; if a probe is needed, it
  is deleted before the commit.
- Production paths keep quality. Numerical loosening needs a declared limit and
  a model-level check; never loosen a tolerance or replace a golden to admit a
  change.
- Never touch the production service (port 8741) while developing. Test on an
  isolated free port (check `ss -ltn`; 8742 is taken by the MCP server on the
  dev box, 8741 is production) with your own PID, and stop only what you
  started. Clear prior loaded models (`/admin/eject` or stopping prior test
  servers) and confirm free device/host memory has returned to baseline before
  every live load test. Check that `/health` on 8741 is OK before and after.
- Weights never enter git. Models live under `/mnt/nvme-data/mbufo-models/`.
- Commit one launch item at a time, Conventional Commits, single line; stage
  only task-owned paths. Pushing to a remote needs the owner's explicit
  consent. Version and CHANGELOG are owned by the release flow; keep general
  `.md` documentation in current state only.

## 1. Work order

1. **Discover**: dump the GGUF header and tensor table (architecture string,
   hyper-parameters, every tensor name/shape/type). Read the model's reference
   implementation. Write down which parts exist in an existing engine.
2. **Declare the foundation fit** (section 2) before coding: attention
   groups, split-K origin, KV support bitmask, MoE geometry, quantization
   formats, continuation, speculation, KV mode, and B execution interfaces. Each
   answer maps to a contract, `RunnerContractDeclarations`, and `RunnerPlan`
   below.
3. **Implement the package** `src/models/<model>`: `config`, `weights`,
   `engine`, `kernels/`, `engine_adapter`, optional `draft_*`, CPU reference.
4. **Wire serve** (section 4) via `kArchLoaders[]`, `ResolveArchKv`,
   `PublishLoadedTextRunner`, `attention_golden.json`, `contract_audit.py`, and
   `model_mapping.json`.
5. **Verify** with static guards, CPU PR suites, oracles, negative KV
   rejection, concurrent parity, and the unified live gate (section 5).
6. **Document and launch** (section 6).

Port from upstream by reading it for the kernels and the numerics, then
rebuilding the host side on our contracts. Keep upstream kernel files intact
where practical (cheap to resync) and record them in `UPSTREAM.md`. Upstream may
package a model as an extension (`extension.cmake`, `library.json`,
`functional/*.json`); this tree attaches packages with `add_subdirectory` in
the root `CMakeLists.txt`, so translate, do not copy the packaging.

## 2. Foundation contracts

### 2.1 Runner & engine surface (`text_model_runner.hpp`, `engine_backend.hpp`, `engine_batch.hpp`)

- `EngineModel` owns weights; `EngineSession` is one conversation (`Sync`,
  `Evaluate`, `Forward`, `Logits`, `Length`, `SampleGreedy`).
  `EngineModel::Continuation()` is pure virtual: a new engine does not compile
  until the author answers it.
- Build `Sync` on `ClassifySyncPrefix` (`kInvalid`, `kIdentical`, `kAppend`,
  `kReset`). A prompt that strictly extends the committed history must append
  at `history.size()`, never restart from position 0. Rolling recurrent state
  (SSM, short conv) still resets on true divergence but appends on pure
  extension.
- Wrap sessions in `SpeculativeSession` so every engine can be driven through
  `DecodeStep`; engines without speculation answer
  `SupportsSpeculative() == false` and implement a plain greedy step.
- Core engine batch APIs return `core::engine::BatchExecStatus` (`kExecuted`,
  `kRefused`, `kError`) with no `bool* refused` out-parameters.
- Optional engine capabilities probed with `dynamic_cast`: `VisionCapable`,
  `SnapshotCapable`, `AttentionCapable`, `MoeCapable`, registered with
  `core::engine::EngineRegistrar` in `engine_adapter.cpp`.
- On the serve serving gate: every GPU LLM runner inherits `HipTextModelRunner`
  and must implement both `ContractDeclarations()` (`engine_name`, `attention`,
  `attention_geometry`, `attention_kernels`, `moe`, `moe_geometry`,
  `moe_kernels`, `continuation`) and `AttentionDeclaration()` (`geometry`,
  `kernels`, `kv_support`).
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

### 2.2 Attention, Split-K, & KV-Support contract (`attention_contract.hpp`)

Declare every distinct attention shape (`AttentionGroup`: kind, heads,
kv_heads, head_dim, window, sink, kv_format, layers), the decode and prefill
kernel origin, split-K origin, and KV mode support (`KvSupport`):

- A model whose attention the core kernels cannot serve (MLA, linear or
  recurrent mixing, sparse/indexer attention, an upstream kernel) declares
  `kModelPrivate` with a mandatory `private_reason`. Hybrid models declare one
  group per kind (`kSoftmaxGqa` plus `kLinearRecurrent`).
- Claiming core kernels (`AttentionKernelOrigin::kCore`) requires softmax GQA
  geometry with `heads % kv_heads == 0`, `head_dim % 32 == 0` for blocked Q8,
  and a decode path that is **row invariant**: row r of an n-row call equals
  the same row run alone, bitwise. Speculative verification depends on it.
- A sliding-window layer sees only `window` keys; the prefill chunk must be
  strictly smaller than the window (`ValidateChunkAgainstWindow`). Equal
  chunks silently corrupt the boundary.
- **Mandatory `decode.split_k_origin`**:
  - `SplitKOrigin::kCore`: uses shared core split-K reduction (valid only
    with compatible softmax GQA layers).
  - `SplitKOrigin::kModelPrivate`: engine-private split-K reduction; **requires**
    non-empty `split_k_reason`.
  - `SplitKOrigin::kNone`: direct/non-split-K decode (e.g. MLA compressed KV);
    **requires** non-empty `split_k_reason`.
- **`KvSupport` (`Describe*KvSupport(...)`)**:
  - Declare native `KvMode` bitmask (`kF16`, `kQ8`, `kK8V4`, `kK4V8`, `kQ4`;
    `kKvBaseline = kF16 | kQ8 | kK8V4`; `kKvAllFive` for all five modes).
  - Declare `default_fallback` (must belong to `native_modes`).
  - If the frozen default `k8v4` is not in `native_modes`, `fallback_reason`
    **must** be non-empty.
  - If `(native_modes & kKvBaseline) != kKvBaseline`, `baseline_gap_reason`
    **must** be non-empty. In `tests/contracts/attention_golden.json`,
    `contract_audit.py --check` hard-rejects any engine missing `kKvBaseline`
    unless it carries `baseline_exempt: true`, non-empty `baseline_gap_reason`,
    and non-empty `exemption_expiry`.
  - Current matrix coverage (14 LLM engines): 10 engines declare `kKvAllFive`
    (`gemma4`, `glimmer`, `gptoss`, `laguna`, `lfm3`, `llama`, `nemochonk`,
    `qwen`, `qwen35moe`, `qwen38_flash_next`); `inkling` declares `kKvBaseline`
    (keys intentionally stay >= 8-bit for post-RoPE outliers; explicit
    `k4v8`/`q4` are rejected at load); 3 MLA compressed-latent architectures
    carry formal exemptions (`deepseek_v4_flash`, `deepseek41flash`,
    `hy4_flash`).
  - Any explicit mode mapping shortcut in `explicit_mappings` must declare both
    valid endpoints and a non-empty `reason`.

### 2.3 MoE contract (`moe_contract.hpp`)

An MoE engine declares `moe = true` (when `moe_layers > 0`) and `MoeGeometry`
(moe_layers, experts, top_k, hidden, expert_ff, shared_ff, per-layer
gate/up/down formats) and `MoeKernelInfo`. `PublishLoadedTextRunner(...)`
validates `ValidateMoeContract` and logs `[moe-contract]` at load.

- Expert dots go through the shared row-dot layer
  (`core/quant/row_dot_traits.hpp`, `RowDot<F>`) so a core kernel change
  reaches the engine. A private kernel needs a `private_reason`.
- Declare `masks_inactive_slots` (negative expert ids and padding never touch
  memory) and `graph_capture_safe` (no host sync or data-dependent launch in
  the decode MoE path), and make them true.
- Formats must be sized for their row width (`QuantizedRowBytes`); the
  declared bytes per token are cross-checked by
  `tools/bench/moe_contract_check`. Latent MoE, shared experts, score-bias
  routing and gating functions are model-side, but they are described in the
  card.
- Dense variants of an MoE-capable engine report `moe_layers == 0`.

### 2.4 Quantization (`src/core/quant`, [QUANT_FORMATS.md](QUANT_FORMATS.md))

- Formats are defined once in `core/quant/quant_traits.hpp`. Add a new format
  there, with dequantizer, row-dot and byte sizing, rather than inside a
  model.
- The loader lists exactly the types it accepts per tensor role. Anything else
  is refused at load with the tensor name and type; never decode a format as
  another one.
- Mixed recipes (UD, XL) put different types in different tensors. Read the
  real tensor table and accept every type it contains, or convert at load and
  say so (a converted dense tensor costs more memory than its source).
- Update `QUANT_FORMATS.md`, the catalog quantization table and
  `model_mapping.json` `quant_formats` together.

### 2.5 KV cache & Strict KV Resolution Rule

- Modes are `f16`, `q8`, `k8v4`, `k4v8`, `q4`; the frozen default is in
  `src/cli/serve/kv_defaults.hpp` (`kDefaultKvQuant`, currently `k8v4`, K4 key
  rotation `adaptive`). `ResolveArchKv(...)` passes explicit per-engine
  `ModelOptions::kv_key_4bit` / `kv_value_4bit` flags instead of mutating
  `MBUFO_KV_Q4` / `MBUFO_KV_V4` process environment variables (legacy env reads
  remain only as standalone `std::nullopt` fallbacks).
- **Strict KV resolution (`ResolveArchKv` / `ResolveKvMode`)**:
  - CLI `--kv-quant` and `/admin/load` `kv_cache_quant` preserve the raw mode
    string and exact `supplied` flag (`serve.cpp`) without prematurely
    rewriting or masking modes to `q8`.
  - **Explicitly supplied mode (`supplied == true`)**: If the mode is not in
    `native_modes` (or `explicit_mappings`), `ResolveKvMode` returns `false`
    and **rejects the load before allocating weights**. Never silently ignore,
    remap to `q8`, or fall back to `f16` when the user explicitly supplied an
    unsupported mode (including conditional constraints such as YaRN +
    F16-only or non-256 `head_dim`).
  - **Unsupplied default (`supplied == false`)**: Uses `default_fallback` from
    `KvSupport`. Every loader logs `[kv-contract] <arch>: effective=<mode> ...`.
- Blocked Q8 needs `head_dim % 32 == 0`. Use the shared blocked KV layer
  (`core/compute/attention/blocked_kv.hpp`, `blocked_kv_codec.hpp`, blocked
  split-K, attention dispatcher). Engines with model-private F16 attention
  kernels (`laguna`, `lfm3`, `nemochonk`) store per-layer blocked quantized
  KV buffers and dequantize through a single shared F16 staging pair per
  session/engine so all 5 modes save VRAM cleanly without rewriting attention
  kernels. An MLA compressed-latent engine (`deepseek_v4_flash`,
  `deepseek41flash`, `hy4_flash`) must be listed in `Describe*KvSupport()`,
  `tests/contracts/attention_golden.json` (with `baseline_exempt: true`,
  `baseline_gap_reason`, and `exemption_expiry`),
  `DefaultKvQuantForArchitecture`, `CatalogKvOptions`, `ui/model_admin.html`
  (locked single-option native display), and `model_mapping.json`
  `kv_cache: ["f16"]`.
- **No codec forks**: Check `tools/ci/check-kv-codec.py` when touching codec
  code (`LoadScaleF16` / `StoreScaleF16` only; no raw `__half2float` /
  `__float2half` scale reads/writes), and keep the catalog `kv_cache` values
  equal to the CLI names.
- Sliding-window, SSM state, and indexer/pooled keys have their own layouts;
  say how each is stored and how it snapshots.

### 2.6 Continuation and cache (`continuation_contract.hpp`, `src/cache`, [KV-CACHE.md](KV-CACHE.md))

Three separate answers, each `Yes()` or `No(reason)`:

- `snapshot`: the session serializes and restores its whole live state
  (`SnapshotCapable`).
- `runner_prefix_reuse`: the runner advertises `prefix_reuse` and implements
  `CaptureSnapshot` / `RestoreOrFork`.
- `component_cache`: the engine ships a `cache::Adapter` (components, mutation
  guard, slots). Requires `snapshot`.

Rules from KV-CACHE.md: a checkpoint holds the state at its exact token
boundary; the reused frontier is frozen before prefill mutates it; admission is
advisory and a failed capture must not fail the request; eviction never skips a
victim; the persistence identity must cover model, tokenizer, template, layout,
precision and context policy. The declaration must match the runner's
`Descriptor()` (`snapshot`, `prefix_reuse`, and `fork`) and `ISnapshotCapable` /
`UsesComponentCache`; the GPU round-trip test checks claimed features
bit-exactly. `tools/ci/contract_audit.py` enforces this for all LLM runners;
omitting prompt cache requires an explicit exemption in
`PROMPT_CACHE_EXEMPT_RUNNERS` (currently empty: all 13 runners implement it).

### 2.7 Speculative decoding (`src/core/speculative`)

- Draft heads implement `IDraftBackend` and are published by name in
  `DraftBackendRegistry` (target-bound or session-bound). Weight loading, head
  architecture, acceptance policy and the target verify loop stay model-side.
- Greedy speculation must reproduce plain autoregressive output exactly.
  Sampled proposals must be lossless: report the distribution actually sampled
  (`ProposeSampled`, `SupportsSampledProposals`) and keep each request's RNG
  separate. Never discard a sampled token from its own probability.
- Verification needs the row-invariant decode attention of 2.2. Drafts reuse the
  engine's existing KV store; do not add a new KV layout for a draft.
- A drafter that keeps its own context stores no more rows per layer than it
  reads: `min(max_context, attention window + rejected-block margin)`, as a ring.
  When a ring can wrap, keep a copy at the prompt frontier so a rewind drafts
  from the right rows. Declare the storage in `DRAFT_KV_STORAGE`
  (`tools/ci/contract_audit.py`) and count the bytes in
  `src/cli/serve/memory_estimate.cpp`.
- Provide `AcceptFeedback`, `PrimeTargetContext` / `AppendTargetContext` and the
  draft snapshot payloads when the draft carries state, so continuation caches
  stay correct. Declare `RequiresTargetHiddenStates` and the exact
  `TargetHiddenLayerIds` the head consumes.
- Measure acceptance and the end-to-end gain on the real workload and record
  both. A draft that does not pay for itself ships off by default.

### 2.8 Serving runner, Has-a B interfaces & batching (`src/cli/serve/text_model_runner.hpp`, [MIXED_BATCH.md](MIXED_BATCH.md))

- Derive from `HipTextModelRunner` (pure virtual `ContractDeclarations()`,
  `AttentionDeclaration()`, `reasoning_capability()`).
- **No macros, no flow-control exceptions, no `bool* refused`**:
  - Never define or use `MBUFO_RUNNER_SERIAL_DECODE_BATCH`,
    `MBUFO_RUNNER_SERIAL_ADVANCE_BATCH`, or `MBUFO_RUNNER_NO_MIXED_BATCH`.
  - Never declare, throw, or catch `MixedBatchRefused`.
  - Never add `bool* refused` out-parameters on engine batch APIs; return
    `core::engine::BatchExecStatus` (`kExecuted`, `kRefused`, `kError`). When
    preconditions or batch shapes are unmet before mutating state, return
    `BatchExecStatus::kRefused` so `TextRunnerPool` and
    `TextGenerationScheduler` run serial fallback transparently.
- **Expose only supported paths via the five has-a B capability accessors**
  (base returns `nullptr` for all five; hold non-owning inner `final` structs
  as runner members for zero-allocation probing via `ProbeRunner()` into
  `RunnerPlan`):
  - `MixedBatchOps()` -> `const MixedBatchCapable*` (`AdvanceBatchWithPrefillChunk`, `DecodeBatchWithPrefillChunk` returning `BatchExecStatus`).
  - `JointPrefillOps()` -> `const JointPrefillCapable*` (`PrefillChunks` returning `BatchExecStatus`, `MaxLanes()`).
  - `BatchedDecodeOps()` -> `const BatchedDecodeCapable*` (`DecodeBatch(const..., std::vector<TextDecodeStep>* steps_out)` returning `BatchExecStatus`, `MaxWidth()`). Return `nullptr` when speculative decode is disabled; `TextRunnerPool::DecodeBatch` falls back to `BatchedAdvanceOps()` or `SerialDecodeBatch(*runner, decodes)` on `kRefused`. Runners never call `SerialDecodeBatch` directly.
  - `BatchedAdvanceOps()` -> `const BatchedAdvanceCapable*` (`AdvanceBatch(...)` returning `BatchExecStatus`, `MaxWidth()`). Return `nullptr` or `kRefused` for `TextRunnerPool`'s `SerialAdvanceBatch(*runner, advances)` fallback. Runners never call `SerialAdvanceBatch` directly.
  - `CooperativePrefillOps()` -> `const CooperativePrefillCapable*` (`SupportsYield()`, `SupportsPoll()`, `SupportsRollback()`, `SupportsMarks()`).
- `ValidateRunnerContracts(*runner)` enforces bidirectional parity between
  `Descriptor().capabilities` and `ProbeRunner(*runner)`:
  - `caps.mixed_prefill_decode == (plan.mixed != nullptr)`
  - `caps.batched_multi_token_decode == (plan.batched_decode != nullptr)`
  - `caps.shared_prefill_chunks => (plan.joint_prefill != nullptr)`
  - Any cooperative flag (`layered_prefill`, `prefill_poll`,
    `prefill_rollback`, `prefill_marks`) requires `plan.cooperative != nullptr`
    with exact per-flag agreement.
- `TextRunnerCapabilities` must reflect reality: `incremental_prefill`,
  `snapshot`, `fork`, `multi_token_decode`, `batched_multi_token_decode`,
  `prefix_reuse`, `mixed_prefill_decode`, `prefill_rollback`,
  `partial_prefill_retention`, `layered_prefill`, `shared_prefill_chunks`.
- A merged decode+prefill step must be bit-identical to the unmerged steps
  (completion hash and per-step logits at every position). A native batch that
  is not bit-compatible is wrong even if faster.
- Decode is weight-bandwidth bound: lanes only gain from sharing a weight read
  if the GEMM rows are actually stacked; do not claim a speedup without
  measuring it.

### 2.9 Tokenizer, template, reasoning, vision

- Tokenizer pre-type, special tokens, BOS/EOS and the chat template must match
  the reference token-for-token (exact token IDs on fixtures). Control tokens
  for a family live in that family's directory.
- Register the reasoning family (`src/core/reasoning.hpp`, `CapabilityForFamily`),
  implement `reasoning_capability()` on the runner (pure virtual), and register
  the chat dialect if the model has thinking or tool-call markup. Ensure
  tool-call serialization preserves non-empty IDs (`ToolCallsJson` and
  `StreamingToolCalls::Update` fill empty `ParsedToolCall::id` with
  `RandomId("call_")`). Check tool calling end to end with
  `tools/ci/verify_live_gate.py`-style probes.
- **Important `ReasoningBudgetTags()` default**:
  `TextModelRunner::ReasoningBudgetTags()` defaults to returning
  `{"<think>", "</think>", {"</think>"}}` — **not** empty tags. Engines that do
  not emit `<think>` tags or that use family-specific delimiters (such as Gemma
  4, Glimmer, GPT-OSS, LLaMA, Nemochonk) **must** explicitly override
  `ReasoningBudgetTags()`.
- A vision model derives `VisionCapable` and pairs an `mmproj` GGUF; document
  the pairing and cache identity of images.

### 2.10 Foundation feature and interface map (fill this in for every engine)

Every special foundation feature has an interface or a flag. A new or changed engine states, for EACH row below, either `native` (with the test or benchmark that proves it) or `not supported: <reason>`. A row left empty is a review failure. Copy the table into `docs/models/<model>/README.md`.

Features that are not interfaces (still need a row): MoE geometry and routed GEMM (`moe_contract.hpp`, `tools/bench/moe_contract_check`), FlashAttention / split-K decode (`attention_contract.hpp`, `tools/bench/flash_decode_check`, `blocked_splitk_check`), mixed batch fairness and budgets ([MIXED_BATCH.md](MIXED_BATCH.md)), shared-prefix reuse, KV quant modes.

**Serve-level (`TextModelRunner`)**

| Interface / flag | Where | What it means and the traps |
|---|---|---|
| `ContractDeclarations` / `AttentionDeclaration` / `ValidateRunnerContracts` | `src/cli/serve/text_model_runner.hpp`, `src/cli/serve/inference_backend.cpp` | Pure virtual on `HipTextModelRunner`; unified gate validates `Attention` / `KvSupport` / `MoE` / `Continuation` and `ProbeRunner()` consistency before `TextRunnerPool` creation inside `PublishLoadedTextRunner` and `ValidateRunner`. |
| `TextRunnerCapabilities` flags | `src/cli/serve/text_model_runner.hpp` | Every serve-level feature is declared here: `incremental_prefill`, `snapshot`, `fork`, `prefix_reuse`, `in_pass_checkpoint`, `prefill_marks` (needs `SnapshotAt`), `prefill_poll`, `partial_prefill_retention`, `prefill_rollback`, `mixed_prefill_decode`, `layered_prefill`, `multi_token_decode`, `batched_multi_token_decode` (+ max width), `shared_prefill_chunks`. A flag that is true without its function/ops accessor is a bug; a flag left false is a feature the engine silently lacks. |
| `JointPrefillOps()` (`PrefillChunks`) | `text_model_runner.hpp` (`JointPrefillCapable`) | Concurrent cold prefill: several requests' chunks in ONE pass, returning `BatchExecStatus::kExecuted` or `kRefused`. Returning `nullptr` falls back to serial scheduler `StepPrefill` (always safe). Implement only if the measured 4-client cold prefill beats serial (compute-bound engines gain nothing; Glimmer +50%, llama short prompts +15%, qwen no gain). |
| `BatchedDecodeOps()`, `BatchedAdvanceOps()`, `MixedBatchOps()`, `CooperativePrefillOps()` | `text_model_runner.hpp`, `engine_batch.hpp` | Batched decode, advance, decode+prefill mixing, and cooperative prefill exposed as non-owning has-a pointers probed once into `RunnerPlan`. Batch/merged calls return `BatchExecStatus` (`kExecuted` / `kRefused` / `kError`); unsupported accessors return `nullptr` (scheduler/pool serial fallback). Never use `MBUFO_RUNNER_*` macros or `MixedBatchRefused`. |
| `ISnapshotCapable` (`SnapshotPayloadBytes`, `CaptureSnapshot`, `RestoreOrFork`) | `text_model_runner.hpp` | Continuation cache and prompt-prefix reuse for engines whose state is one blob. `SnapshotPayloadBytes` MUST equal the captured size exactly (history bytes included) or the log shows `reservation_mismatch` and the snapshot is skipped. Turn it off when speculative decoding is on unless the restore path is tested with it. |
| `UsesComponentCache`, `BindComponentState`, `ReconcileComponentState` (`cache::Adapter`) | `text_model_runner.hpp`, `src/cache` | Component cache for engines with several state parts (SWA / compressed / indexer ...). Alternative to `ISnapshotCapable`, not an addition. |
| `CheckpointPosition`, `PrefillCheckpointBytes`, `PrefillThrough`, `PreparePrefixReuse` | `text_model_runner.hpp` | Shared-prefix learning: where a checkpoint may be taken inside a prompt, and its cost. Scheduler rule: a checkpoint is learned when `shared >= prefill_pos + min` and `shared + slack < prompt_tokens`; the 2nd request learns it, the 3rd hits. Tunables `MBUFO_SHARED_PREFIX_MIN` (default 64) and `MBUFO_SHARED_CHECKPOINT_SLACK` (default 4) apply to every engine. |
| Persistent snapshot (`PersistentSnapshotPayloadBytes`, `SerializePersistentSnapshot`, `StreamPersistentSnapshot`, `RestorePersistentSnapshot`) + `TextRunnerDescriptor::persistence` | `text_model_runner.hpp` | Disk prompt cache that survives a restart. |
| `SupportsConstrainedSpeculative`, `DecodeSpeculativeImpl`, `NgramRows` | `text_model_runner.hpp` | Speculative decoding and n-gram drafting hooks at serve level. |
| `ToolFormat`, `ReasoningBudgetTags`, `reasoning_capability`, `PreparePrompt`, `RenderPrompt`, `CountPromptTokens` | `text_model_runner.hpp` | Tool-call format, reasoning budget (override `ReasoningBudgetTags()` if non-`<think>`), chat template and token counting. |
| `ResourceClaim`, `MeasuredResources`, `SupportedPlans`, `PollDevice`, `DeviceUsable`, `ReleaseAllDeviceMemory`, `Idle` | `text_model_runner.hpp` | Memory admission, device health, eject on unload. A runner that cannot release device memory leaks into the next model. |
| `SetCancellationCheck`, `PrepareCancellation` | `text_model_runner.hpp` | Cancellation. Pair with `prefill_rollback` / `partial_prefill_retention` / `layered_prefill` (exposed via `CooperativePrefillOps()`). |

**Core / engine / modality interfaces**

| Interface | Where | Purpose |
|---|---|---|
| `AttentionCapable` | `src/core/engine/attention_contract.hpp` | Attention contract (groups, SWA, sinks, split-K origin, KV modes); validated at load via `AttentionDeclaration()`. |
| `MoeCapable` | `src/core/engine/moe_contract.hpp` | MoE contract (routing, shared experts, expert formats); validated at load. |
| `ContinuationDeclaration` | `src/core/engine/continuation_contract.hpp` | Snapshot, runner prefix reuse, and component-cache contract (`ValidateContinuationContract`). |
| `BatchExecStatus` / `SnapshotCapable` / `VisionCapable` | `src/core/engine/engine_batch.hpp` | Exception-free batch status plus engine-level state snapshot / restore and image input interfaces. |
| `IFusionPrefillBackend` / `IFusionExpertOffload` | `src/core/engine/fusion_contract.hpp`, `src/core/engine/fusion_spec.hpp` | Fusion mode only: NPU projection groups and expert offload for GPU prefill (section 2.12). |
| `IWeightSource` | `src/core/compute/npu/engine/npu_engine.hpp` | NPU engines only: weight loading source. |
| `IDraftBackend` | `src/core/speculative/draft_backend.hpp`, `src/models/glimmer/engine.hpp`, `src/models/glimmer/engine_adapter.hpp` | Draft model for speculative decoding. |
| `IDraftBackendSnapshot` | `src/core/speculative/draft_backend.hpp` | Draft backend state snapshot for rollback. |
| `ISpeculativeTargetExecutor` | `src/core/speculative/speculative_verifier.hpp` | Target-side verification for speculation. |
| `IChatDialect` | `src/cli/serve/chat_dialect.hpp` | Chat template dialect per model family. |
| `IPrefillLayerOp` | `src/core/compute/npu/npu_prefill_layer.hpp` | NPU prefill layer op. |
| `IDecodeLayerOp` | `src/core/compute/npu/npu_decode_layer.hpp` | NPU decode layer op. |
| `INpuServable` | `src/core/compute/npu/npu_servable.hpp` | In-process NPU model. `Open`, `Warm` and `Close` are pure virtual and `Load` always warms up: a servable whose warm-up fails is closed again and never reports Ready. |
| `WarmInstance` | `src/cli/serve/npu_vision_service.cpp` | Exhaustive switch over the vision/OCR model kinds: a new kind does not compile until it defines its warm-up, which runs before the model is listed as loaded. |
| `DitPipeline` | `src/cli/serve/dit_pipeline.hpp` | Base of every DiT image engine. The whole flow (prompt cache, text-encoder memory, noise, steps, cancellation, scratch release, VAE, RGBA, timing) is `final`; an engine implements only the pure virtual model stages. Improvements to the flow belong here so that every engine gets them. |
| `AsrPipeline` | `src/cli/serve/asr_pipeline.hpp` | Base of every in-process NPU speech recogniser: audio decoding, chunk loop, live text, cancellation and joining are shared, model stages are pure virtual. Qwen3-ASR variants derive from `QwenAsrPipeline` and add only their thinker. `AsRunner` warms the engine up by running those same stages, so no engine can skip it. |
| `TtsPipeline` | `src/cli/serve/tts_pipeline.hpp` | Base of every in-process NPU speech synthesiser: reference-voice cache, cancellation, audio delivery, timing and the warm-up are shared; begin, speaker and speech encoders, prompt, codec generation and vocoder are pure virtual. The vocoder runs beside the codec generation in fixed pieces, so both must not share mutable state. Check a frame decoder's hidden states against an exact run before moving it to fused NPU layers: the error feeds back, and speech that never ends is the symptom. |
| `NpuTextEncoder` | `src/core/compute/npu/npu_text_encoder.hpp` | Base of every NPU text encoder (embedding and reranking). `ForwardBatch` stacks the texts of a request, computes a start they share once and picks the host for very short input; it is not virtual, and a model supplies only its graph, limits and host crossover. `EmbeddingRunner` and `RerankRunner` have a batch entry point only. |
| `NpuBatchJob` | `src/core/compute/npu/npu_scheduler.hpp` | The only kind of work `NpuScheduler` accepts. Pure virtual: which jobs belong together, how many rows a job adds, and how to run several at once. Requests that arrive while the NPU is busy and share a group run as one batch; an idle NPU never waits for company. Models that turn a text into one row of numbers (text encoders, D3) derive from `NpuTextBatchModel`, implement one batched forward and get it all through `Submit`. Do not hold a lock while submitting, or requests can never meet in the queue. |
| `VlmLanguageModel` / `VlmGeneration` | `src/core/compute/npu/engine/npu_vlm_lm.hpp` | Text generation of every in-process NPU vision-language and OCR model. Call `BeginText` before a prefill or restore, `Start` after it, then `Step` with all replies in progress: one runs on the fused NPU layers, several share one pass over the weights. A decode layer that keeps state on the NPU must implement `IDecodeLayerOp::SyncToHost` (pure virtual), or a reply could not be put aside. |
| `PaddleGraph::Read` + `OpenVisionTower` | `src/core/compute/npu/engine/npu_paddle_graph.hpp` | How a vision tower is loaded: weights stay on disk, large matrices are fused, quantized to Q8 for the NPU and cached; attention and activations run on the shared host cores. |
| `ImageBackend::Warmup` | `src/cli/serve/image_backend.hpp` | Pure virtual. Prepares the weights of every stage; `ImageService` runs it at creation and `/ready` answers 503 until it returns. A load that only maps files is not a load. |
| `WarmupRequestFor` | `src/cli/serve/npu_sidecar_proxy.cpp` | Exhaustive switch over `SidecarLaunchSpec::Kind`: a new kind does not compile until it defines its warm-up. `/admin` shows `PREPARING`, `READY` or `WARM-UP FAILED` from the result. |

New foundation features must be added to this section in the same change that introduces them, so the next engine author sees them.

## 3. Package skeleton

```
src/models/<model>/
  CMakeLists.txt        # static library mbufo_<model>; CPU oracle EXCLUDE_FROM_ALL
  config.{hpp,cpp}      # GGUF metadata -> config, fail with the key name
  weights.{hpp,cpp}     # tensor binding by name/shape/type, strict accepted lists
  engine.{hpp,cpp}      # Model, Session, kernels orchestration (no #ifdef members in .hpp; BatchExecStatus returns)
  engine_adapter.{hpp,cpp}   # EngineModel/EngineSession + Describe* helpers + EngineRegistrar
  kernels/              # HIP kernels, free functions using blocked_kv_codec.hpp & core/quant/
  draft_*.{hpp,cpp}     # optional speculative head(s)
  reference.{hpp,cpp}   # CPU reference for oracles
tests/models/<model>/   # labelled tests
docs/models/<model>/    # README, BENCHMARKS, QUALITY
```

## 4. Serve registration touch points

Use a sibling engine as the template and mirror **every** hit of
`grep -rniI <sibling>` outside its own package. For an active LLM engine the
list is:

| Place | What |
| --- | --- |
| Root `CMakeLists.txt` | `add_subdirectory`, link into `mbufo_llm_cli`, runner source in both runner lists |
| `src/models/<m>/engine_adapter.{hpp,cpp}` | `Describe*AttentionGeometry`, `Describe*AttentionKernels`, `Describe*KvSupport`, `Describe*MoeGeometry`, `Describe*MoeKernels` (or alongside runner if no adapter) |
| `src/cli/serve/runners/<m>_runner.cpp` | `HipTextModelRunner` subclass implementing `ContractDeclarations()`, `AttentionDeclaration()`, has-a B capability accessors (`*Ops()`), and `ReasoningBudgetTags()` override if needed |
| `src/cli/serve/runners.hpp`, `runners/runner_common.{hpp,cpp}` | `Make<M>Runner`, shared aliases and includes |
| `src/cli/serve/inference_backend.{hpp,cpp}` | Register GGUF architecture string in `kArchLoaders[]` (`FindArchSpec`); resolve KV via `ResolveArchKv(...)`; publish only via `PublishLoadedTextRunner(...)`; pass optional GGUF geometry into `load(...)` overloads; clear refusals for unsupported options |
| `src/cli/serve/kv_defaults.hpp`, `model_admin_api.cpp` | KV mode availability and default |
| `src/cli/serve/ui/model_admin.html` | admin UI entry |
| `src/core/reasoning.hpp` | reasoning family (`ReasoningFamily`, `CapabilityForFamily`) |
| `tools/ci/contract_audit.py` | register engine under `LLM_ENGINES` (or modality under `NON_LLM_MODALITIES`) |
| `tests/contracts/attention_golden.json` | freeze the engine's `AttentionDeclaration` / `KvSupport` / `SplitKOrigin` golden baseline |
| `model_mapping.json` | id, task, params, engine, `match` (gguf_arch, filename patterns), `quant_formats`, `speculative`, `kv_cache`, routes, status |
| `docs/MODEL_CATALOG.md` + `.zh-Hant.md` + `.zh-CN.md` | same model set in all three |
| `docs/models/README.md`, `docs/QUANT_FORMATS.md` | index row, accepted formats |
| `tests/server/kv_defaults_test.cpp`, `tests/core/attention_contract_test.cpp`, `tests/models/snapshot/`, `tests/cli/text_model_runner_test.cpp` | when KV, attention contract, snapshot, `ValidateRunnerContracts`, or `RunnerPlan` behavior is involved |

Startup in production (`startup_models`) is operator-owned and is not changed
by the developer.

## 5. Verification

Use the smallest check that covers the change, but do not call a model or
runtime change ready until the applicable G1–G10 evidence is retained. Model
correctness comes before performance.

| Gate | Required evidence and implementation |
| --- | --- |
| G1 — quality card | `docs/models/<model>/QUALITY.md` is append-only. Record the pinned binary/revision, environment, exact command, evidence path and conclusion. Never delete or rewrite an earlier conclusion. |
| G2 — three-state verdict | Every quality/verify result is `passed`, `failed`, or `inconclusive`. The shared exit convention is **0 pass, 1 fail, 2 inconclusive**. A boolean `passed=true` without positive evidence is not a pass. |
| G3 — verify/ledger link | `tools/ci/quality.py ledger` converts a verify JSON report into the same append-only Markdown card and a JSONL audit trail. Entry IDs deduplicate repeated ingestion and evidence files are SHA-256 pinned. |
| G4 — baseline comparison | Use `tests/functional/run.py --record-baseline` and `tests/functional/compare.py --pair MAIN PR`. Require matching comparison fields, suites, request history, output/token counts and coverage. Output/distribution changes are failures, not something a faster timing can hide. |
| G5 — timing gate and noise floor | `tests/functional/phases.py --repeats 2` measures **A/B/B/A** (the second repeat reverses arm order). Use the 5% **and** 3 ms margins in every repeat, and add an unchanged-main `--control` through `compare.py`. `noisy`, `missing`, overlapping ranges, or a single observation are inconclusive; never average requests to qualify a regression. |
| G6 — mutation self-validation | `tools/ci/quality.py mutation` copies the checkout to isolated original/mutant directories, requires the original test command to pass, applies exactly one source replacement, and requires the mutant to fail. A surviving mutant is a failed test; a timeout is inconclusive. The real checkout is never edited. |
| G7 — per-model verification card | `devlab.json` declares model category, benchmark config, asset *roles*, required suites and timing checks. `tools/ci/quality.py card` renders the card and can emit a golden-loop manifest from explicit assets; machine-local weight paths are not stored in the repository card. |
| G8 — benchmark freshness | `tools/ci/quality.py freshness` checks `measuredOn`, maximum age and optional source revision in retained benchmark artifacts/indexes. Missing/invalid metadata is inconclusive; stale or revision-mismatched evidence is failed. Old numbers must not be presented as current release evidence. |
| G9 — independent reference oracle | `tools/ci/quality.py oracle` uses NumPy and the GGUF metadata/dequant helpers without invoking MBufo's C++ loader or kernels. It currently covers GGUF tensor decoding, a linear head (`hidden @ weight.T`, optional bias), and logits/distribution comparison. A complete transformer decoder is **not** claimed by this implementation; unsupported tensor types/adapters and missing captures are inconclusive. |
| G10 — release charts | `tools/ci/release_charts.py` reads retained `model-bench-table` JSON artifacts, applies G8 freshness, and writes `release-benchmarks.json` plus deterministic SVG charts. Stale/unknown artifacts remain visible in the manifest but are not fresh release evidence. Existing output is protected unless `--overwrite` is explicit. |

### 5.1 Verdict and append-only evidence

The common implementation is `tools/mbufo/quality/verdict.py`:

- `passed` requires positive results for every required check.
- `failed` is an explicit check failure, error, regression, mismatch, or
  revision/freshness violation.
- `inconclusive` covers no evidence, missing model/device assets, `SKIP`,
  unsupported optional probes, and unstable or unqualified measurements.

`GateReport.passed` and the JSON `passed` field are true only for `passed`.
Golden-loop missing assets retain a per-engine JSON with
`status=skipped`, `verdict=inconclusive`, and `passed=false`; server errors
retain `verdict=failed`. Exit code 2 means the run did not establish a pass.

Append a report without replacing the hand-written card:

```sh
python3 tools/ci/quality.py ledger \
  --report /tmp/mbufo-verify.json \
  --quality docs/models/<model>/QUALITY.md \
  --ledger docs/models/<model>/quality.jsonl
```

The Markdown writer opens an existing file in append mode. The JSONL writer
uses stable entry IDs and fsyncs each new record. Keep both the human card and
machine ledger; neither is a replacement for the raw JSON evidence.

### 5.2 Isolated live verification

Run the unified live gate only against an isolated server on a free loopback
port. Do not use production `127.0.0.1:8741` or MCP `8742`, and do not eject or
stop a production model:

```sh
python3 tools/ci/verify_live_gate.py \
  --url http://127.0.0.1:<free-port> \
  --expect-speculative mtp \
  --expect-vision on \
  --server-log /tmp/mbufo_verify.log \
  --out /tmp/mbufo-verify.json \
  --quality docs/models/<model>/QUALITY.md \
  --ledger docs/models/<model>/quality.jsonl
```

Use `--expect-speculative off` for AR runs and `--expect-vision off` for
text-only models. The gate checks metadata, clean text/anti-garble, repetition
and control-tag leaks, deterministic Chinese/code probes, tools, cache reuse,
vision (or clean rejection), speculative counters, and admin memory. An HTTP
200 alone is not a pass. Pair it with `tools/bench/verify_suite.py` and
`tests/functional/run.py` for the applicable SDK/cache/restart coverage.

For a batch, golden-loop starts one owned server per engine on a free port,
writes `<out>/<engine>.json` and `<engine>.server.log`, and stops only the PID
it started. Use a new output directory or explicit `--overwrite`; dry-run never
starts a server:

```sh
python3 tools/ci/verify_golden_loop.py \
  --golden-loop \
  --golden tests/contracts/attention_golden.json \
  --engines-manifest /tmp/engines.json \
  --models-dir /path/to/models \
  --bin build/release/mbufo \
  --out /tmp/mbufo-golden-<run> \
  --only <engine>
```

### 5.3 Cards, numerical oracles, and mutation checks

Render a model card and, when all required assets are explicitly supplied,
its golden-loop manifest:

```sh
python3 tools/ci/quality.py card \
  --devlab devlab.json --model <model> --root . \
  --output /tmp/<model>-verification.md \
  --manifest /tmp/<model>-engines.json \
  --asset gguf=/path/to/target.gguf \
  --asset mtp=/path/to/draft.gguf
```

Omit draft assets for an AR-only card. Missing required assets make a real run
inconclusive; they must not be replaced by a fake path or a pass.

Run the independent numerical oracle with captured hidden states and candidate
logits (JSON, `.npy`, or raw little-endian `.f32`):

```sh
python3 tools/ci/quality.py oracle \
  --gguf /path/to/model.gguf --tensor output.weight \
  --hidden /tmp/hidden.json --candidate /tmp/logits.json \
  --atol 1e-3 --rtol 1e-3 --top-k 8 --out /tmp/oracle.json
```

The oracle compares shape, finite values, declared tolerances, top-1, top-k
and probability-distribution metrics. It is a tensor/linear reference, not a
substitute for the whole-model matched-token reference required by the model
card. Record any remaining architecture coverage as `inconclusive`/known gap.

Self-check a test's ability to catch a source change:

```sh
python3 tools/ci/quality.py mutation \
  --repo . --target <source-file> \
  --old '<exact original text>' --new '<intentional mutant>' \
  --test 'python3 -m unittest <test-module>' --out /tmp/mutation.json
```

### 5.4 Baseline, freshness, and release evidence

Retain baseline and candidate reports, then qualify them with the existing
functional comparison harness:

```sh
python3 tests/functional/compare.py \
  --pair /tmp/main /tmp/pr \
  --control /tmp/main-repeat /tmp/main-control \
  --output /tmp/timing-evidence.json
```

Check benchmark provenance before using a number in a release:

```sh
python3 tools/ci/quality.py freshness \
  --root . --path docs/models/<model>/artifacts/single-ar-mbufo.json \
  --revision <source-revision> --output /tmp/freshness.json
```

Generate release data and SVG charts only from the retained artifacts that are
eligible under G8:

```sh
python3 tools/ci/release_charts.py \
  --root . --model <model> --output /tmp/<model>-release \
  --revision <source-revision>
```

`--allow-stale` is an explicit override for investigation, not a way to label
old observations as fresh. A dry run, skipped check, missing asset/device, or
abort is never a successful verification.

## 6. Launch checklist

Follow [RELEASING.md "Model launch"](RELEASING.md#model-launch) (weights,
build, registration, smoke on an isolated port, docs, known gaps) and add:

- [ ] Section 2.10 table filled in for every row (`native` + proof, or `not supported` + reason).
- [ ] Section 2 answers written in the model card (attention groups, split-K origin, MoE geometry, formats, continuation, speculation, KV modes, batching).
- [ ] `ContractDeclarations()` and `AttentionDeclaration()` implemented on `HipTextModelRunner`, `Describe*KvSupport()` + `tests/contracts/attention_golden.json` updated, GGUF arch registered in `kArchLoaders[]`, load wired via `ResolveArchKv(...)` + `PublishLoadedTextRunner(...)`, and registered in `tools/ci/contract_audit.py`.
- [ ] Fusion mode, when offered, follows section 2.12: load fails without its kernel files, repeated requests match, and its memory is in the estimate.
- [ ] Optional batch paths use has-a B interfaces (`*Ops()`) and `BatchExecStatus` without runner-local `Serial*` calls, `MBUFO_RUNNER_*` macros, `MixedBatchRefused`, or `bool* refused`.
- [ ] KV 4-bit options pass explicitly via `ModelOptions::kv_key_4bit` / `kv_value_4bit` (no `MBUFO_KV_Q4` / `MBUFO_KV_V4` env mutations in `inference_backend.cpp`); `attention_golden.json` reports `unexempt_gap=0`.
- [ ] Registry / runner contract validation passes at load (no contract problems), and negative KV rejection is verified before weight allocation.
- [ ] `devlab.json` has a card for the model with category, benchmark config, asset roles, required suites and A/B/B/A timing checks; the card and any generated manifest are reviewed.
- [ ] Unified live gate and concurrent execution pass on an isolated free port; raw per-engine JSON, server log, exact command, pinned build and environment are retained.
- [ ] Verify JSON is appended to `QUALITY.md` and the JSONL ledger (G1/G3); every required result is `passed`, with no hidden `SKIP`, missing asset, or missing device.
- [ ] Applicable baseline/output comparisons pass (G4), and timing evidence uses A/B/B/A plus the 5%/3 ms rule and an unchanged-main noise control (G5). Unqualified timings remain `inconclusive`.
- [ ] A mutation self-check demonstrates that the new test detects an intentional source mutation (G6), or the gap is explicitly recorded.
- [ ] Benchmark freshness and source revision are checked (G8); release JSON/SVG charts are generated without presenting stale evidence as fresh (G10).
- [ ] The independent GGUF/linear logits oracle is run where applicable (G9); any unimplemented transformer/architecture coverage is listed as `inconclusive`, not silently passed.
- [ ] `docs/models/<model>/` has `README.md`, `BENCHMARKS.md`, `QUALITY.md`; missing cells and every accepted gap are marked TODO/known gap (unmeasured timings, unsupported modes, refused options, or limited oracle coverage).
- [ ] No diagnostic hooks, dump env vars, probe tests or debug prints remain (grep the diff), and no header `#ifdef` data members introduced.
- [ ] `tools/ci/check-kv-codec.py --repo .`, `tools/ci/contract_audit.py --repo . --check`, `tools/ci/check-format.py` and `tools/ci/check-docs.py` pass; third-party code is recorded in `THIRD_PARTY_NOTICES.md`.
- [ ] GPU/host memory cleared between model loads; production 8741 is healthy before and after; all test servers are terminated and no stray PID remains.
- [ ] Q1–Q4 remain separate work items; completing this checklist does not implicitly approve or complete them.

### 2.11 Mandatory full-batching and high-concurrency contract

Every LLM engine added or updated in this repository must satisfy the
full-batching contract below with no permanent exemptions. The CI guard
(`tools/ci/contract_audit.py --check` in `.github/workflows/oop-contracts.yml`)
enforces structural consistency, and live serving verification proves numeric
parity and concurrent throughput.

**All LLM engines (L0–L3, unconditional):**

- **Capabilities and plan parity (L0.1):** Declare `mixed_prefill_decode`,
  `shared_prefill_chunks`, and `prefill_chunks_at_frontier` accurately in
  `Descriptor().capabilities`; every enabled flag must match its `*Ops()`
  accessor probed into `RunnerPlan`.
- **Session residency and observability (L0.2–L0.3):** Support multi-session
  residency (LLM HTTP default `--sessions 4`). Emit `execution_plan`,
  `batch_width`, `active_decode_prefill_chunks`, `mixed_attempts`,
  `mixed_hits`, `mixed_refusals`, and `draft_batch_max_width` through
  `TextGenerationBackend::Result` and `generation_metrics.hpp`.
- **Prefix reuse and joint prefill (L1):** Implement continuation restore /
  shared-prefix parking, frontier-aligned prefill chunking
  (`prefill_chunks_at_frontier`), and `JointPrefillCapable` (`PrefillChunks`)
  when concurrent cold prefill improves or preserves throughput. Do not leave
  untested or silently broken stubs; unsupported cases must return
  `BatchExecStatus::kRefused` without mutating state.
- **Chunked and mixed prefill (L2):** Honor decode-active chunk budgets, reuse
  the shared `mixed_batch_attn` core (`src/core/compute/attention/mixed_batch_attn.hpp`)
  for ragged rows instead of duplicating ad-hoc kernels, and support
  `shared_prefill_chunks` where weights can be shared across prefill lanes.
- **Batched and mixed decode (L3):** Implement `BatchedAdvanceOps()` /
  `BatchedDecodeOps()` and `AdvanceBatchWithPrefillChunk` (`MixedBatchOps()`).
  Any refusal must return `BatchExecStatus::kRefused` with zero state damage
  and without resampling prepared decodes.

**Engines with speculative decoding (L4, required whenever draft / MTP / DFlash / DMTP / DSpark / DFly is present):**

- **Draft batching:** Override `IDraftBackend::ProposeBatch`; the runner must
  route multi-lane speculative steps through `SpeculativeVerifier::VerifyBatch`
  (or equivalent batched proposal path) rather than bypassing `ProposeBatch`
  with per-lane `Propose()` loops.
- **Taps in joint/mixed prefill:** If the draft backend consumes target hidden
  taps, support per-lane tap row gathering inside joint/mixed prefill passes,
  or explicitly return `BatchExecStatus::kRefused` before mutating state.
- **Speculative-mixed decode:** Support speculative verify + prefill chunk in
  one pass (`TryStepMixedMtp` / `PrefillWithDecoders`), preserving exact
  greedy parity and bounded fairness (`max_consecutive_active_prefill_chunks`).
- **Batch accept parity:** Batched accept/reject logic must match sequential
  token-by-token verification.

**Acceptance and benchmark docs (L5):**

- **Parity:** Run `MBUFO_MIXED_CHECK=1` and the model's unit/mixed tests; greedy
  output must be byte-identical and sampled distributions must match within
  floating-point reordering noise.
- **Fairness and fallback:** Verify `max_consecutive_active_prefill_chunks == 1`
  under active decode and test forced refusal fallback paths.
- **Concurrent throughput benchmark:** Run `tools/bench/v2fast_bench.py` for
  single-stream prefill/decode and `tools/bench/serving_bench.py throughput`
  at `C1 / C2 / C4 / C8` with speculative decoding enabled (see
  `docs/models/mistral-5-nano/BENCHMARKS.md` for the table format). Update the
  current-state numbers in `README.md` and `docs/models/<model>/BENCHMARKS.md`
  only; record historical evolution in `CHANGELOG.md`.

### 2.12 Fusion: GPU and NPU in one engine (`src/core/engine/fusion_contract.hpp`)

Fusion (`--device fusion`) is a mode of the model's existing engine, not a second
engine. Weights file, KV cache, decode and speculation stay the same; only wide
prefill batches are shared with the NPU. The `inkling` engine with Neutrino-2
packed is the reference (`src/models/inkling/engine.cpp`).

| Part | GPU | Fusion |
| --- | --- | --- |
| Decode, verification, short batches | GPU | GPU |
| Prefill attention | GPU | GPU; the NPU takes projection groups (q/k/v/gate, output) |
| Prefill MoE experts | GPU | the NPU takes the experts with the most rows, the GPU the rest |
| Prefill step | one chunk | two chunks, staggered |

**Ownership**

- The engine talks to `IFusionPrefillBackend` and `IFusionExpertOffload` only.
  XRT code, NPU kernels and format conversion stay in `src/core/compute/npu/`.
- The loaded `Model` owns the backend, so an eject frees every NPU buffer. No
  process-wide singleton.
- GPU mode allocates nothing for the NPU.

**Adding fusion to an engine**

1. Set `supports_fusion` for the architecture in `kArchLoaders[]`
   (`inference_backend.cpp`) and `fusion_capable` in `model_admin_api.cpp`.
2. At load, create the backend with `CreateXrt3BoFusionBackend` and pack each
   layer with `PackGroup`. Use `ShareGroup` when one group is a part of another,
   so its weights are stored once.
3. For trellis experts, call `EnableExpertOffload`. Other expert formats need
   their own `IFusionExpertOffload`.
4. In prefill, call `SubmitGroupAsync`, queue the GPU work that does not need the
   result, then call `DrainGroup` where the result is first read.
5. Declare the groups in `Describe*FusionSpec` and set
   `RunnerContractDeclarations::fusion` when the backend is active. The load
   fails when the spec is invalid (`ValidateFusionSpec`), or when the requested
   device and the declaration disagree.
6. Add the bytes to `Model::ResidentBytes()` and to `EstimateFusion` in
   `src/cli/serve/memory_estimate.cpp`, using committed memory measured on the
   device.

**Rules**

- A missing kernel file, driver or NPU build fails the load with a clear message.
  Never report fusion while running on the GPU alone.
- Give each chunk in flight its own lane and its own scratch. A chunk reads KV
  rows and convolution state only after the chunk before it wrote them.
- Overlap the NPU's experts for one chunk with the GPU's attention for the other.
  Pass that GPU time to `Plan` as `gpu_ms`, so the split accounts for it.
- The split may depend on the routing and on fixed constants, never on measured
  time. The same request must give the same tokens every time.
- A submission uses at most 6 buffer objects on Windows.
- All groups of a backend share one `xclbin`. Each matrix shape (rows, input,
  output) needs its own instruction file. MBufo distributes neither these files
  nor a tool to make them; list the needed files in the model README.

**Proof**

- The same seeded request twice in separate server runs gives the same tokens.
- The live gate passes in fusion mode with and without the draft.
- Prefill is measured at several lengths up to the served context, together with
  committed memory. Record the machine; do not mix results of different chips in
  one table.
- GPU mode is measured again when a shared kernel changed.

## 7. Model notes

### Muse Glimmer 1.5 (30B, `muse-glimmer` architecture)

Dense, 52 layers, hidden 6656, 32 heads, 2 KV heads, head_dim 128, per-layer
sliding-window pattern (window 2048), attention output gate, post-attention and
post-FFN norms, final logit softcapping 20, 1M native context, vocabulary 202048,
pre-tokenizer `inkling2`. The existing `src/models/glimmer` engine already reads
these keys; the work is variant coverage and the draft:

- UD-Q4_K_XL (Q4_K, F32) and UD-Q2_K_XL (Q4_K, Q5_K, IQ3_XXS, IQ3_S, IQ2_S, F32).
  The loader currently accepts Q4_0, Q8_0, Q4_K, Q5_K, Q6_K: the IQ types need
  loader acceptance and GEMV/GEMM support through the shared quant layer.
- A DFlash draft for 1.5 (follow `draft_*` in the 1.0 package and the
  `DraftBackendRegistry` entry), with acceptance measured on real workloads.
- Check long contexts: the SWA chunk-versus-window rule and the KV memory at the
  lengths the card claims.

### Mistral 5 Nano 95B-A7B (`nemochonk` architecture)

Hybrid of SSM (GDN-like) layers and attention, 40 layers, hidden 3072, 512
routed experts with 10 active plus one shared expert, latent MoE (latent width
768), hyper-connections (count 3), indexer sparse attention, 1M context,
vocabulary 262144, pre-tokenizer `tekken-num3`. MXFP4 routed experts with Q8_0
elsewhere, or UD-Q4_K_XL. Upstream ships a native engine plus a Pixtral vision
encoder and an MTP head; port it onto this foundation:

- Attention contract: one `kLinearRecurrent` group and one softmax group,
  model-private attention with reasons (indexer sparse attention).
- MoE contract: latent MoE and shared expert declared; experts through the
  row-dot layer where MXFP4 and the UD formats are covered, private kernels only
  with a stated reason.
- Continuation: SSM state plus HC state plus indexer ring must snapshot and
  restore; if not at launch, declare `No(reason)`.
- Speculation: the MTP sidecar through `DraftBackendRegistry`.
- Vision: `VisionCapable` with the mmproj file.
- Two-shard GGUF loading and a multi-hundred-GB-class memory budget on a unified
  memory machine shared with other resident models: state the footprint.
