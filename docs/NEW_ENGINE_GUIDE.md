# New engine guide (read before adding or porting any model)

This is the working checklist for any developer or agent adding a model, porting
an upstream engine, or extending an existing engine with a new variant. It joins
three things in one place: repository rules ([AGENTS.md](../AGENTS.md),
[DEVELOPMENT.md](DEVELOPMENT.md), [REFACTOR-LAYERING.md](REFACTOR-LAYERING.md)),
the **backend foundation contracts** in `src/core/engine`,
`src/core/speculative`, `src/cache`, and `src/cli/serve`, and the launch
procedure in [RELEASING.md](RELEASING.md#model-launch).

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
- **Serving contract gate & single dispatch table (CI-enforced)**: Every GPU
  LLM runner derives from `HipTextModelRunner` and must implement
  `ContractDeclarations()` (pure virtual on `HipTextModelRunner`). All serving
  loads funnel through `InferenceBackend::Impl::PublishLoadedTextRunner(...)`
  and `ValidateRunnerContracts(...)`, and all `general.architecture` routing
  lives in `InferenceBackend::Impl::FindArchSpec` (`kArchLoaders[]`). Never add
  ad-hoc `if (architecture == ...)` branches, ad-hoc `EnforceMoeContract` calls,
  or duplicate `TextRunnerPool` publication blocks in `inference_backend.cpp`.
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
   groups, MoE geometry, quantization formats, continuation, speculation, KV
   mode, and batching. Each answer maps to a contract and to
   `RunnerContractDeclarations`.
3. **Implement the package** `src/models/<model>`: `config`, `weights`,
   `engine`, `kernels/`, `engine_adapter` (exporting `Describe*` contract
   helpers), optional `draft_*`, CPU reference.
4. **Wire serve & audit** (section 4): implement `ContractDeclarations()` on the
   runner, register in `kArchLoaders[]`, publish through
   `PublishLoadedTextRunner(...)`, update catalog/mapping and
   `tools/ci/contract_audit.py`.
5. **Verify** with static guards, CPU tests (including contract gate negative
   tests), numeric oracles, and the unified live gate (section 5).
6. **Document and launch** (section 6).

Port from upstream by reading it for kernels and numerics, then rebuilding the
host side on our contracts. Keep upstream kernel files intact where practical
and record them in `UPSTREAM.md`. Translate upstream build definitions onto
`add_subdirectory` in the root `CMakeLists.txt`.

## 2. Foundation contracts

### 2.1 Runner & engine surface (`text_model_runner.hpp`, `engine_backend.hpp`, `engine_batch.hpp`)

- `TextModelRunner::ContractDeclarations()` exposes `RunnerContractDeclarations`
  (`engine_name`, `attention`, `attention_geometry`, `attention_kernels`,
  `moe`, `moe_geometry`, `moe_kernels`, `continuation`). It is pure virtual on
  `HipTextModelRunner`, so every production GPU LLM runner must declare all
  three contracts to compile.
- `ValidateRunnerContracts(*runner)` is enforced both inside `ValidateRunner()`
  (`TextRunnerPool` construction) and inside
  `InferenceBackend::Impl::PublishLoadedTextRunner(...)` right before pool
  creation. A missing or inconsistent declaration aborts load before sessions
  are allocated:
  - `engine_name` must be non-empty.
  - `ValidateAttentionContract` must pass whenever `attention == true`.
  - `ValidateMoeContract` must pass whenever `moe == true`; if `moe == false`,
    `moe_geometry->moe_layers` must be `0`.
  - `ValidateContinuationContract` must pass, `continuation.snapshot` must
    match `Descriptor().capabilities.snapshot`, and
    `continuation.runner_prefix_reuse` must match
    `Descriptor().capabilities.prefix_reuse`.
- Keep one shared `Describe*Geometry` / `Describe*Kernels` /
  `Describe*Continuation` helper per model (typically exported from
  `src/models/<model>/engine_adapter.hpp` and called by both `engine_adapter.cpp`
  and `src/cli/serve/runners/<m>_runner.cpp`). Models without a separate
  `engine_adapter` (such as `deepseek41flash` or `nemochonk`) declare their
  `Describe*` helpers alongside their runner and forward GGUF / trunk metadata.
- On the core engine surface (`EngineModel` / `EngineSession`),
  `EngineModel::Continuation()` is pure virtual, `Sync` uses
  `ClassifySyncPrefix`, `DecodeStep` wraps `SpeculativeSession`, and optional
  `VisionCapable`, `SnapshotCapable`, `AttentionCapable`, `MoeCapable` are
  registered in `EngineRegistrar`.

### 2.2 Attention contract (`attention_contract.hpp`)

Declare every distinct attention shape (`AttentionGroup`: kind, heads,
kv_heads, head_dim, window, sink, kv_format, layers) and the decode and prefill
kernel origin.

- A model whose attention cannot be served by core kernels (MLA, linear or
  recurrent mixing, sparse/indexer attention, or an upstream kernel) declares
  `kModelPrivate` with a non-empty `private_reason`. Hybrid models declare one
  group per kind (for example `kSoftmaxGqa` plus `kLinearRecurrent`).
- Core kernels (`AttentionKernelOrigin::kCore`) require softmax GQA geometry
  with `heads % kv_heads == 0`, `head_dim % 32 == 0` for blocked Q8, and a
  **row-invariant** decode path (`row_invariant = true`: row `r` of an `n`-row
  call equals the same row run alone, bitwise).
- Sliding-window layers see only `window` keys; the prefill chunk must be
  strictly smaller than the window (`ValidateChunkAgainstWindow`).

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

### 2.5 KV cache

- Modes are `f16`, `q8`, `k8v4`, `k4v8`, `q4`; the default lives in
  `src/cli/serve/kv_defaults.hpp` (`kDefaultKvQuant`, currently `k8v4` with K4
  adaptive key rotation).
- Blocked Q8 requires `head_dim % 32 == 0` and must go through
  `core/compute/attention/blocked_kv.hpp` and
  `core/compute/attention/blocked_kv_codec.hpp`.
- **No codec forks**: `tools/ci/check-kv-codec.py` rejects any new `KvCodec*` or
  `CodecTraits` definition, raw `__half2float(*reinterpret_cast<const __half*>(...))`
  scale reads, or raw `= __float2half(sc)` scale writes outside
  `blocked_kv_codec.hpp`. Use `LoadScaleF16` / `StoreScaleF16` (or
  `__builtin_memcpy` / `std::memcpy` into `__half` for non-KV weight/GEMM
  dequantization).
- Engines restricted to specific modes (such as `f16`-only engines) must list
  those restrictions in `DefaultKvQuantForArchitecture`, `model_admin_api.cpp`,
  and `model_mapping.json` `kv_cache`.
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

### 2.8 Serving runner and batching (`src/cli/serve/text_model_runner.hpp`, [MIXED_BATCH.md](MIXED_BATCH.md))

- Derive from `HipTextModelRunner` (which requires `ContractDeclarations()`) and
  provide either native implementations or explicit fallback macros
  (`MBUFO_RUNNER_SERIAL_DECODE_BATCH`, `MBUFO_RUNNER_SERIAL_ADVANCE_BATCH`,
  `MBUFO_RUNNER_NO_MIXED_BATCH`) for `DecodeBatch`, `AdvanceBatch`,
  `AdvanceBatchWithPrefillChunk`, and `DecodeBatchWithPrefillChunk`.
- `TextRunnerCapabilities` must reflect actual implemented hooks.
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
| `ContractDeclarations` / `ValidateRunnerContracts` | `src/cli/serve/text_model_runner.hpp`, `src/cli/serve/inference_backend.cpp` | Pure virtual on `HipTextModelRunner`; unified gate validates `Attention` / `MoE` / `Continuation` before `TextRunnerPool` creation inside `PublishLoadedTextRunner` and `ValidateRunner`. |
| `TextRunnerCapabilities` | `src/cli/serve/text_model_runner.hpp` | Capabilities must match implemented hooks (`incremental_prefill`, `snapshot`, `fork`, `prefix_reuse`, `in_pass_checkpoint`, `prefill_marks`, `prefill_poll`, `partial_prefill_retention`, `prefill_rollback`, `mixed_prefill_decode`, `layered_prefill`, `multi_token_decode`, `batched_multi_token_decode`). |
| `PrefillChunks` | `text_model_runner.hpp` | Concurrent multi-request prefill; default refuses cleanly (`MixedBatchRefused`). Implement natively only if measured 4-client prefill beats serial. |
| `DecodeBatch`, `AdvanceBatch`, `AdvanceBatchWithPrefillChunk`, `DecodeBatchWithPrefillChunk` | `text_model_runner.hpp` | Native implementation or explicit `MBUFO_RUNNER_*` fallback macro. |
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
| `AttentionCapable` | `src/core/engine/attention_contract.hpp` | Attention groups, SWA, sinks, KV modes (`Describe*AttentionGeometry` / `DescribeAttentionKernels`). |
| `MoeCapable` | `src/core/engine/moe_contract.hpp` | MoE geometry and kernel compliance (`Describe*MoeGeometry` / `Describe*MoeKernels`). |
| `ContinuationDeclaration` | `src/core/engine/continuation_contract.hpp` | Snapshot, runner prefix reuse, and component-cache contract (`ValidateContinuationContract`). |
| `SnapshotCapable` / `VisionCapable` | `src/core/engine/engine_batch.hpp` | Engine-level snapshot and vision interfaces. |
| `IDraftBackend` / `IDraftBackendSnapshot` | `src/core/speculative/draft_backend.hpp` | Speculative draft head and rollback snapshot. |
| `ISpeculativeTargetExecutor` | `src/core/speculative/speculative_verifier.hpp` | Target verification executor. |
| `IChatDialect` | `src/cli/serve/chat_dialect.hpp` | Chat template / reasoning / tool-call dialect. |
| `DitPipeline` / `AsrPipeline` / `TtsPipeline` | `src/cli/serve/*_pipeline.hpp` | Non-LLM diffusion, ASR, and TTS pipelines. |
| `NpuTextEncoder` / `EmbeddingRunner` / `RerankRunner` | `src/cli/serve/encoder_runner.hpp`, `src/core/compute/npu/` | Batched embedding and reranking encoders. |
| `INpuServable` / `NpuBatchJob` / `VlmLanguageModel` | `src/core/compute/npu/` | In-process NPU execution interfaces (see [NEW_NPU_ENGINE_GUIDE.md](NEW_NPU_ENGINE_GUIDE.md)). |

## 3. Package skeleton

```text
src/models/<model>/
  CMakeLists.txt            # static library mbufo_<model>; CPU oracle EXCLUDE_FROM_ALL
  config.{hpp,cpp}          # GGUF metadata -> config, fail naming the key
  weights.{hpp,cpp}         # tensor binding by name/shape/type, strict accepted lists
  engine.{hpp,cpp}          # Model, Session, kernel orchestration (no #ifdef members in .hpp)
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
| `src/models/<m>/engine_adapter.{hpp,cpp}` | Export `DescribeAttentionGeometry`, `DescribeAttentionKernels`, `DescribeMoeGeometry`, `DescribeMoeKernels` (or alongside runner if no adapter) |
| `src/cli/serve/runners/<m>_runner.cpp` | `HipTextModelRunner` subclass implementing `ContractDeclarations()`, capabilities, batch hooks, `ReasoningBudgetTags()` override if needed |
| `src/cli/serve/runners.hpp`, `runners/runner_common.{hpp,cpp}` | `Make<M>Runner` declaration, shared aliases |
| `src/cli/serve/inference_backend.{hpp,cpp}` | Register GGUF architecture string in `InferenceBackend::Impl::FindArchSpec` (`kArchLoaders[]`); publish runner only via `PublishLoadedTextRunner(...)`; pass optional GGUF geometry into `load(...)` overloads |
| `src/cli/serve/kv_defaults.hpp`, `model_admin_api.cpp` | KV mode defaults and restrictions |
| `src/cli/serve/ui/model_admin.html` | Admin UI integration |
| `src/core/reasoning.hpp` | `ReasoningFamily` and `CapabilityForFamily` |
| `tools/ci/contract_audit.py` | Register engine under `LLM_ENGINES` (or modality under `NON_LLM_MODALITIES`) |
| `model_mapping.json` | Catalog id, task, engine, `match` (`gguf_arch`, filename patterns), `quant_formats`, `speculative`, `kv_cache`, routes |
| `docs/MODEL_CATALOG.md`, `.zh-Hant.md`, `.zh-CN.md` | Keep model lists synchronized across all three catalogs |
| `docs/models/README.md`, `docs/QUANT_FORMATS.md` | Model index row and accepted tensor formats |
| `tests/server/kv_defaults_test.cpp`, `tests/models/snapshot/`, `tests/cli/text_model_runner_test.cpp` | KV mode, snapshot round-trip, and `ValidateRunnerContracts` regression coverage |

Startup production configuration (`startup_models`) is operator-owned and must
not be altered during feature or engine development.

## 5. Verification

Every change must run the static guards, CPU regression suite, numeric/prefill
oracle, and the bundled live server gate before reporting ready:

| Layer | Evidence / command |
| --- | --- |
| Blocked-KV codec guard | `python3 tools/ci/check-kv-codec.py --repo .` (0 non-grandfathered violations) |
| Contract & ABI audit | `python3 tools/ci/contract_audit.py --repo . --check` (0 header `#ifdef` data members, 13+ LLM runner `ContractDeclarations()`, `0` scattered arch branches in `inference_backend.cpp`, all LLM runners routed via `PublishLoadedTextRunner`) |
| Docs & PR CPU suite | `python3 tools/ci/check-docs.py`, `cmake --preset cpu-test && cmake --build build/cpu-test --target check-pr` (includes `ValidateRunnerContracts` unit tests; both NPU ON and OFF builds clean) |
| Format check | `python3 tools/ci/check-format.py` (clean formatting on changed C++/HIP files) |
| Loader / metadata | Malformed/truncated fixtures and inconsistent contract declarations fail cleanly before session allocation |
| Tokenizer / template | Exact token ID match against reference on fixed prompts |
| Kernel / prefill oracle | `mbufo bench llm -m <model> --validate-prefill 128` (`finite=1`, `scalar_winner_rank<=3` / model cosine check) |
| Attention / state / MoE | `tools/bench/moe_contract_check`, `tools/bench/attn_contract_check`, `[moe-contract]` load log, SWA boundaries, snapshot round-trip |
| Live 5-gate verification | Isolated port check via `tools/ci/verify_live_gate.py` (or `PYTHONPATH=tools python3 -m mbufo.verify`) covering `/health` + `/v1/models` + `/admin/models`, clean output & no leaked control tags, streaming/non-streaming tool calls & round-trip, prompt cache reuse (`cached_repeat` + `cached_extend` + multi-turn `tool_loop_cache`, zero `reservation_mismatch`), speculative `draft_tokens > 0`, and vision color split (or HTTP 4xx rejection on text-only models) |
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
- [ ] `ContractDeclarations()` implemented on the `HipTextModelRunner` subclass,
      GGUF architecture registered in `kArchLoaders[]`, and load wired via
      `PublishLoadedTextRunner(...)`.
- [ ] Attention groups, MoE geometry, formats, continuation, speculation, KV
      modes, and batching documented in the model card.
- [ ] Registered in `tools/ci/contract_audit.py` and `model_mapping.json`.
- [ ] Static guards pass: `check-kv-codec.py --repo .`, `contract_audit.py --repo . --check`, `check-docs.py`, and `check-pr`.
- [ ] Unified live gate passes on an isolated port (`python3 tools/ci/verify_live_gate.py --url http://127.0.0.1:<port> --expect-speculative <mode> --expect-vision <on|off>`).
- [ ] `docs/models/<model>/` has `README.md`, `BENCHMARKS.md`, `QUALITY.md`.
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
