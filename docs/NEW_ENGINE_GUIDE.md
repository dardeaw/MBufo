# New engine guide (read before adding or porting any model)

This is the working checklist for any agent that adds a model, ports an
upstream engine, or extends an existing engine with a new variant. It joins
three things that used to live apart: the repository rules
([AGENTS.md](../AGENTS.md), [DEVELOPMENT.md](DEVELOPMENT.md),
[REFACTOR-LAYERING.md](REFACTOR-LAYERING.md)), the **backend foundation
contracts** in `src/core/engine`, `src/core/speculative`, `src/cache` and
`src/cli/serve`, and the one-time launch procedure in
[RELEASING.md](RELEASING.md#model-launch).

The foundation is ours. Code taken from upstream or another project is
raw material: it is adapted onto these contracts, never bolted on beside
them. A port that "works" through private plumbing is rejected.

## 0. Ground rules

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
- One canonical long option per behavior, no aliases. A successful
  optimization becomes the default without a new switch. Do not add `MBUFO_*`
  environment variables as A/B or rollback switches; if a probe is needed, it
  is deleted before the commit.
- Production paths keep quality. Numerical loosening needs a declared limit and
  a model-level check; never loosen a tolerance or replace a golden to admit a
  change.
- Never touch the production service (port 8741) while developing. Test on an
  isolated free port (check `ss -ltn`; 8742 is taken by the MCP server on the dev box, 8741 is production) with your own PID, and stop only what you started.
  Check that `/health` on 8741 is OK before and after.
- Weights never enter git. Models live under `/mnt/nvme-data/mbufo-models/`.
- Commit one launch item at a time, Conventional Commits, single line; stage
  only task-owned paths. Pushing to a remote needs the owner's explicit
  consent. Version and CHANGELOG are owned by the release flow.

## 1. Work order

1. **Discover**: dump the GGUF header and tensor table (architecture string,
   hyper-parameters, every tensor name/shape/type). Read the model's reference
   implementation. Write down which parts exist in an existing engine.
2. **Declare the foundation fit** (section 2) before coding: attention
   groups, MoE geometry, quantization formats, continuation, speculation, KV
   mode, batching. Each answer maps to a contract below.
3. **Implement the package** `src/models/<model>`: `config`, `weights`,
   `engine`, `kernels/`, `engine_adapter`, optional `draft_*`, CPU reference.
4. **Wire serve** (section 4).
5. **Verify** with oracles (section 5).
6. **Document and launch** (section 6).

Port from upstream by reading it for the kernels and the numerics, then
rebuilding the host side on our contracts. Keep upstream kernel files intact
where practical (cheap to resync) and record them in `UPSTREAM.md`.
Upstream may package a model as an extension (`extension.cmake`,
`library.json`, `functional/*.json`); this tree attaches packages with
`add_subdirectory` in the root `CMakeLists.txt`, so translate, do not copy the
packaging.

## 2. Foundation contracts

### 2.1 Engine surface (`src/core/engine/engine_backend.hpp`, `engine_batch.hpp`)

- `EngineModel` owns weights; `EngineSession` is one conversation
  (`Sync`, `Evaluate`, `Forward`, `Logits`, `Length`, `SampleGreedy`).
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
- Optional capabilities probed with `dynamic_cast`: `VisionCapable`,
  `SnapshotCapable`, `AttentionCapable`, `MoeCapable`.
- Register with a file-scope `core::engine::EngineRegistrar` in
  `engine_adapter.cpp` (see `src/models/laguna/engine_adapter.cpp`). The
  registry validates the model at `Create` and refuses a violation.
  `EngineBackendInfo::moe` and `::attention` must agree with the model.

### 2.2 Attention contract (`attention_contract.hpp`)

Declare every distinct attention shape (`AttentionGroup`: kind, heads,
kv_heads, head_dim, window, sink, kv_format, layers) and the decode and prefill
kernel origin.

- A model whose attention the core kernels cannot serve (MLA, linear or
  recurrent mixing, sparse/indexer attention, an upstream kernel) declares
  `kModelPrivate` with a mandatory `private_reason`. Hybrid models declare one
  group per kind (`kSoftmaxGqa` plus `kLinearRecurrent`).
- Claiming core kernels requires softmax GQA geometry with
  `heads % kv_heads == 0`, `head_dim % 32 == 0` for blocked Q8, and a decode
  path that is **row invariant**: row r of an n-row call equals the same row run
  alone, bitwise. Speculative verification depends on it.
- A sliding-window layer sees only `window` keys; the prefill chunk must be
  strictly smaller than the window (`ValidateChunkAgainstWindow`). Equal chunks
  silently corrupt the boundary.

### 2.3 MoE contract (`moe_contract.hpp`)

An MoE engine registers with `moe = true` and its model implements
`MoeCapable`. Declare `MoeGeometry` (moe_layers, experts, top_k, hidden,
expert_ff, shared_ff, per-layer gate/up/down formats) and `MoeKernelInfo`.

- Expert dots go through the shared row-dot layer
  (`core/quant/row_dot_traits.hpp`, `RowDot<F>`) so a core kernel change
  reaches the engine. A private kernel needs a `private_reason`.
- Declare `masks_inactive_slots` (negative expert ids and padding never touch
  memory) and `graph_capture_safe` (no host sync or data-dependent launch in the
  decode MoE path), and make them true.
- Formats must be sized for their row width (`QuantizedRowBytes`); the
  declared bytes per token are cross-checked by
  `tools/bench/moe_contract_check`. Latent MoE, shared experts, score-bias
  routing and gating functions are model-side, but they are described in the
  card.
- Dense variants of an MoE-capable engine report `moe_layers == 0`.

### 2.4 Quantization (`src/core/quant`, [QUANT_FORMATS.md](QUANT_FORMATS.md))

- Formats are defined once in `core/quant/quant_traits.hpp`. Add a new format
  there, with dequantizer, row-dot and byte sizing, rather than inside a model.
- The loader lists exactly the types it accepts per tensor role. Anything else
  is refused at load with the tensor name and type; never decode a format as
  another one.
- Mixed recipes (UD, XL) put different types in different tensors. Read the
  real tensor table and accept every type it contains, or convert at load and
  say so (a converted dense tensor costs more memory than its source).
- Update `QUANT_FORMATS.md`, the catalog quantization table and
  `model_mapping.json` `quant_formats` together.

### 2.5 KV cache

- Modes are `f16`, `q8`, `k8v4`, `k4v8`, `q4`; the frozen default is in
  `src/cli/serve/kv_defaults.hpp` (`kDefaultKvQuant`, currently `k8v4`, K4 key
  rotation `adaptive`). 4-bit grids ride the blocked-Q8 codec and are
  process-global, so they apply to every loaded model.
- Blocked Q8 needs `head_dim % 32 == 0`. Use the shared blocked KV layer
  (`core/compute/attention/blocked_kv.hpp`, blocked split-K, attention
  dispatcher). An engine that stores only F16 (as Laguna and DeepSeek do) must
  be listed in `DefaultKvQuantForArchitecture` and in `model_admin_api.cpp`,
  and its catalog `kv_cache` list must say `["f16"]`.
- Check `tools/ci/check-kv-codec.py` when touching codec code, and keep the
  catalog `kv_cache` values equal to the CLI names.
- Sliding-window, SSM state, and indexer/pooled keys have their own layouts;
  say how each is stored and how it snapshots.

### 2.6 Continuation and cache (`continuation_contract.hpp`, `src/cache`, [KV-CACHE.md](KV-CACHE.md))

Three separate answers, each `Yes()` or `No(reason)`:

- `snapshot`: the session serializes and restores its whole live state
  (`SnapshotCapable`).
- `runner_prefix_reuse`: the runner advertises `prefix_reuse` and implements
  `Snapshot` / `RestoreOrFork`.
- `component_cache`: the engine ships a `cache::Adapter` (components, mutation
  guard, slots). Requires `snapshot`.

Rules from KV-CACHE.md: a checkpoint holds the state at its exact token
boundary; the reused frontier is frozen before prefill mutates it; admission is
advisory and a failed capture must not fail the request; eviction never skips a
victim; the persistence identity must cover model, tokenizer, template, layout,
precision and context policy. The declaration must match the runner's
`Descriptor()`; the GPU round-trip test checks claimed features bit-exactly.
An engine that cannot do it says so with a reason; that is acceptable at launch
if written in the model card.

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
- Provide `AcceptFeedback`, `PrimeTargetContext` / `AppendTargetContext` and the
  draft snapshot payloads when the draft carries state, so continuation caches
  stay correct. Declare `RequiresTargetHiddenStates` and the exact
  `TargetHiddenLayerIds` the head consumes.
- Measure acceptance and the end-to-end gain on the real workload and record
  both. A draft that does not pay for itself ships off by default, with the
  result in `EXPERIMENTS.md`.
- **Token-ledger invariant.** The session's synced-token ledger must mirror
  KV rows `[0, length)` at every public boundary. A verify round performs KV
  surgery past the anchor, so it runs under a ledger guard: invalidate at
  entry, rebuild for exactly the forwarded tokens (anchor + accepted drafts)
  at commit. Plain forwards append iff the ledger was synced; truncation
  resizes the ledger with the length; snapshot/restore sets it from the
  payload. Encapsulate the ledger (no public `clear()`; an RAII surgery token
  that aborts in debug when scope exits uncommitted) so a forgotten rebuild
  cannot ship silently. `Sync` extends from the longest valid KV prefix
  (common prefix with the prompt), never resets solely because the rendered
  continuation diverges from generated tokens — that reset turns every
  multi-turn request into a full re-prefill despite a near-complete cache hit.

### 2.8 Serving runner and batching (`src/cli/serve/text_model_runner.hpp`, [MIXED_BATCH.md](MIXED_BATCH.md))

- Derive from `HipTextModelRunner` and choose, for each of `DecodeBatch`,
  `AdvanceBatch`, `AdvanceBatchWithPrefillChunk` and
  `DecodeBatchWithPrefillChunk`, a native implementation or an explicit macro
  fallback (`MBUFO_RUNNER_SERIAL_DECODE_BATCH`, `MBUFO_RUNNER_SERIAL_ADVANCE_BATCH`,
  `MBUFO_RUNNER_NO_MIXED_BATCH`). The compiler rejects an omission.
- `TextRunnerCapabilities` must reflect reality: `incremental_prefill`,
  `snapshot`, `fork`, `multi_token_decode`, `batched_multi_token_decode`,
  `prefix_reuse`, `mixed_prefill_decode`, `prefill_rollback`,
  `partial_prefill_retention`, `layered_prefill`.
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
- Register the reasoning family (`src/core/reasoning.hpp`) and the chat dialect
  if the model has thinking or tool-call markup. Check tool calling end to end
  with `tools/ci/verify_chat_tools.py`-style probes.
- A vision model derives `VisionCapable` and pairs an `mmproj` GGUF; document the
  pairing and cache identity of images.

### 2.10 Foundation feature and interface map (fill this in for every engine)

Every special foundation feature has an interface or a flag. A new or changed engine states, for EACH row below, either `native` (with the test or benchmark that proves it) or `not supported: <reason>`. A row left empty is a review failure. Copy the table into `docs/models/<model>/README.md`.

Features that are not interfaces (still need a row): MoE geometry and routed GEMM (`moe_contract.hpp`, `tools/bench/moe_contract_check`), FlashAttention / split-K decode (`attention_contract.hpp`, `tools/bench/flash_decode_check`, `blocked_splitk_check`), mixed batch fairness and budgets ([MIXED_BATCH.md](MIXED_BATCH.md)), shared-prefix reuse, KV quant modes.

**Serve-level (`TextModelRunner`)**

| Interface / flag | Where | What it means and the traps |
|---|---|---|
| `TextRunnerCapabilities` flags | `src/cli/serve/text_model_runner.hpp` | Every serve-level feature is declared here: `incremental_prefill`, `snapshot`, `fork`, `prefix_reuse`, `in_pass_checkpoint`, `partial_prefill_retention`, `prefill_rollback`, `mixed_prefill_decode`, `layered_prefill`, `multi_token_decode`, `batched_multi_token_decode` (+ max width). A flag that is true without its function is a bug; a flag left false is a feature the engine silently lacks. |
| `PrefillChunks` | `text_model_runner.hpp` (`TextModelRunner`) | Concurrent cold prefill: several requests' chunks in ONE pass. Default throws `MixedBatchRefused` (= serial, always safe). Implement only if the measured 4-client cold prefill beats serial (compute-bound engines gain nothing; Glimmer +50%, llama short prompts +15%, qwen no gain). |
| `DecodeBatch`, `AdvanceBatch`, `AdvanceBatchWithPrefillChunk`, `DecodeBatchWithPrefillChunk` | `text_model_runner.hpp` | Batched decode and decode+prefill mixing. Native or an explicit `MBUFO_RUNNER_SERIAL_DECODE_BATCH` / `MBUFO_RUNNER_SERIAL_ADVANCE_BATCH` / `MBUFO_RUNNER_NO_MIXED_BATCH` macro; the compiler rejects an omission. |
| `ISnapshotCapable` (`SnapshotPayloadBytes`, `CaptureSnapshot`, `RestoreOrFork`) | `text_model_runner.hpp` | Continuation cache and prompt-prefix reuse for engines whose state is one blob. `SnapshotPayloadBytes` MUST equal the captured size exactly (history bytes included) or the log shows `reservation_mismatch` and the snapshot is skipped. Turn it off when speculative decoding is on unless the restore path is tested with it. |
| `UsesComponentCache`, `BindComponentState`, `ReconcileComponentState` (`cache::Adapter`) | `text_model_runner.hpp`, `src/cache` | Component cache for engines with several state parts (SWA / compressed / indexer ...). Alternative to `ISnapshotCapable`, not an addition. |
| `CheckpointPosition`, `PrefillCheckpointBytes`, `PrefillThrough`, `PreparePrefixReuse` | `text_model_runner.hpp` | Shared-prefix learning: where a checkpoint may be taken inside a prompt, and its cost. Scheduler rule: a checkpoint is learned when `shared >= prefill_pos + min` and `shared + slack < prompt_tokens`; the 2nd request learns it, the 3rd hits. Tunables `MBUFO_SHARED_PREFIX_MIN` (default 64) and `MBUFO_SHARED_CHECKPOINT_SLACK` (default 4) apply to every engine. |
| Persistent snapshot (`PersistentSnapshotPayloadBytes`, `SerializePersistentSnapshot`, `StreamPersistentSnapshot`, `RestorePersistentSnapshot`) + `TextRunnerDescriptor::persistence` | `text_model_runner.hpp` | Disk prompt cache that survives a restart. |
| `SupportsConstrainedSpeculative`, `DecodeSpeculativeImpl`, `NgramRows` | `text_model_runner.hpp` | Speculative decoding and n-gram drafting hooks at serve level. |
| `ToolFormat`, `ReasoningBudgetTags`, `reasoning_capability`, `PreparePrompt`, `RenderPrompt`, `CountPromptTokens` | `text_model_runner.hpp` | Tool-call format, reasoning budget, chat template and token counting. |
| `ResourceClaim`, `MeasuredResources`, `SupportedPlans`, `PollDevice`, `DeviceUsable`, `ReleaseAllDeviceMemory`, `Idle` | `text_model_runner.hpp` | Memory admission, device health, eject on unload. A runner that cannot release device memory leaks into the next model. |
| `SetCancellationCheck`, `PrepareCancellation` | `text_model_runner.hpp` | Cancellation. Pair with `prefill_rollback` / `partial_prefill_retention` / `layered_prefill`. |

**Core / engine-level (probed with `dynamic_cast` or implemented by the engine)**

| Interface | Where | Purpose |
|---|---|---|
| `AttentionCapable` | `src/core/engine/attention_contract.hpp` | Attention contract (groups, SWA, sinks, KV modes); validated at load. |
| `MoeCapable` | `src/core/engine/moe_contract.hpp` | MoE contract (routing, shared experts, expert formats); validated at load. |
| `SnapshotCapable` | `src/core/engine/engine_batch.hpp` | Engine-level state snapshot / restore. |
| `VisionCapable` | `src/core/engine/engine_batch.hpp` | Image input. |
| `IWeightSource` | `src/core/compute/npu/engine/npu_engine.hpp` | NPU engines only: weight loading source. |
| `IDraftBackend` | `src/core/speculative/draft_backend.hpp`, `src/models/glimmer/engine.hpp`, `src/models/glimmer/engine_adapter.hpp` | Draft model for speculative decoding. |
| `IDraftBackendSnapshot` | `src/core/speculative/draft_backend.hpp` | Draft backend state snapshot for rollback. |
| `ISpeculativeTargetExecutor` | `src/core/speculative/speculative_verifier.hpp` | Target-side verification for speculation. |
| `IChatDialect` | `src/cli/serve/chat_dialect.hpp` | Chat template dialect per model family. |
| `IPrefillLayerOp` | `src/core/compute/npu/npu_prefill_layer.hpp` | NPU prefill layer op. |
| `IDecodeLayerOp` | `src/core/compute/npu/npu_decode_layer.hpp` | NPU decode layer op. |
| `INpuServable` | `src/core/compute/npu/npu_servable.hpp` | NPU-served model. |

New foundation features must be added to this section in the same change that introduces them, so the next engine author sees them.

## 3. Package skeleton

```
src/models/<model>/
  CMakeLists.txt        # static library mbufo_<model>; CPU oracle EXCLUDE_FROM_ALL
  config.{hpp,cpp}      # GGUF metadata -> config, fail with the key name
  weights.{hpp,cpp}     # tensor binding by name/shape/type, strict accepted lists
  engine.{hpp,cpp}      # Model, Session, kernels orchestration
  engine_adapter.{hpp,cpp}   # EngineModel/EngineSession + EngineRegistrar
  kernels/              # HIP kernels, free functions
  draft_*.{hpp,cpp}     # optional speculative head(s)
  reference.{hpp,cpp}   # CPU reference for oracles
tests/models/<model>/   # labelled tests
docs/models/<model>/    # README, BENCHMARKS, QUALITY, EXPERIMENTS
```

## 4. Serve registration touch points

Use a sibling engine as the template and mirror **every** hit of
`grep -rniI <sibling>` outside its own package. For Laguna the list is:

| Place | What |
| --- | --- |
| Root `CMakeLists.txt` | `add_subdirectory`, link into `mbufo_llm_cli`, runner source in both runner lists |
| `src/cli/serve/runners/<m>_runner.cpp` | the runner; declares capabilities and batch entry points |
| `src/cli/serve/runners.hpp`, `runners/runner_common.{hpp,cpp}` | `Make<M>Runner`, shared aliases and includes |
| `src/cli/serve/inference_backend.{hpp,cpp}` | dispatch on `general.architecture`; refusals for unsupported options (`--mmproj`, speculative, disk cache) with a clear message |
| `src/cli/serve/kv_defaults.hpp`, `model_admin_api.cpp` | KV mode availability and default |
| `src/cli/serve/ui/model_admin.html` | admin UI entry |
| `src/core/reasoning.hpp` | reasoning family |
| `model_mapping.json` | id, task, params, engine, `match` (gguf_arch, filename patterns), `quant_formats`, `speculative`, `kv_cache`, routes, status |
| `docs/MODEL_CATALOG.md` + `.zh-Hant.md` + `.zh-CN.md` | same model set in all three |
| `docs/models/README.md`, `docs/QUANT_FORMATS.md` | index row, accepted formats |
| `tests/server/kv_defaults_test.cpp`, `tests/models/snapshot/` | when KV or snapshot behavior is involved |

Startup in production (`startup_models`) is operator-owned and is not changed
by the developer.

## 5. Verification

Smallest check that covers the change; model-level checks before performance.

| Layer | Evidence |
| --- | --- |
| Loader / metadata | malformed and truncated fixtures; refusal message names tensor and type |
| Tokenizer / template | exact token IDs against the reference on fixed prompts |
| Kernel / quantizer | analytic or CPU oracle, declared error limit |
| Whole model | matched-token comparison against an independent reference: same token history, compare next-token distributions per position (KL, top-1, top-k overlap, NLL); first diverging layer on any mismatch |
| Attention / state | long-context boundary, SWA boundary, snapshot/restore, fresh versus reused state |
| Speculation | greedy equals AR; sampled replay with fixed seed; acceptance numbers |
| Batching | batched/merged lanes equal solo, bit for bit |
| Concurrent cold prefill | 4 clients with unique prompts, `max_tokens=1`, tok/s over all prompt tokens versus one at a time; greedy output equal to sequential; a tie or better is kept, a loss is not shipped. Never quote a prompt-cache hit as prefill speed |
| Prompt cache / shared prefix | repeat and shared-head prompts report cached tokens, output byte-identical to a cold run, no `reservation_mismatch` in the log |
| Tool-call grammar & dialect | greedy multi-turn tool test: structured `tool_calls` on every turn (never leaked call markup as content), speculative on/off agree on tool name + arguments; malformed-envelope corpus converts or stays prose per §5 below |
| Serving | direct versus HTTP, concurrent independent requests, cancellation, multi-turn reuse, restart with disk cache |
| Contracts | the registry accepts the model (attention, MoE, continuation validation), `tools/bench/moe_contract_check`, `tools/bench/attn_contract_check` |
| Retrieval | a needle recall test at 32K / 128K and at the engine's maximum length for every KV mode the model offers |
| Performance | one comparable release build, prefill and decode per context depth, timings per request and phase with 5% and 3 ms tolerance, never averaged |

A skip caused by a missing model or device is not a pass. "It returned 200" is
not a pass. Record metric, threshold, date, binary revision and the exact
command.

### Tool-call grammar, dialect and parser verification

Required for every engine that serves `tools`. The failure mode this guards
against is silent: the request returns 200 with `finish=stop` and the tool
call leaked as plain content, because the model emitted a malformed envelope
variant and every layer downstream let it through as prose.

Grammar (generation side, `JsonConstraint::WithTools`):

- The tool grammar is a union of a prose arm and a call arm. The prose arm
  must transition to the call arm on the envelope **prefix** (e.g.
  `<atem:function_calls`, `<tool_call`, `<|tool_call`), and the call arm's
  first symbol must consume the closing `>` (or the dialect equivalent).
  Transitioning only on the full opener lets a deviating byte after the
  prefix (pythonic `(`, a fused parameter name, a replacement character)
  fail open back into prose, where the whole malformed block then generates
  unconstrained. Verify per format (`kAtem`, `kGemma`, `kQwen`, `kDeepSeek`,
  `kJson`, `kLlama`, `kMistral`, `kInkling`) that the marker is a prefix and
  the call arm consumes its first required byte.
- Speculative decoding under a constraint is only allowed when the verify
  loop follows the sampler per row (selector/bridge sampling under the mask
  where it closes, `Accept` on every accepted token) and the runner declares
  `SupportsConstrainedSpeculative`. Otherwise the NVI gate must force the
  single-token path. Test both: greedy speculative and plain must agree on
  tool name and arguments.

Dialect detection (`chat_dialect.cpp`, `chat_generation.cpp` dispatch):

- Opener markers are prefixes, not full envelopes, so a malformed block
  still routes to its parser instead of being treated as prose. Every
  `markers.front()` comparison and `starts_with` dispatch check for the
  dialect must use the same prefix constant; a full-opener comparison
  silently disables the dialect.
- Quoted markers stay prose: the quote tracker, not the marker list, owns
  that decision.

Parser (parse-back side):

- Strict envelope scan first. On failure, a salvage scan may convert only
  when it unambiguously names one known tool: pythonic kwargs inferred by
  unique parameter-set match, malformed XML with a fused/missing invoke
  tag, bare-parameter envelopes, and namespaced invoke names
  (`namespace.tool` normalizing to the registered bare name). A salvage
  that cannot name exactly one tool leaves the text untouched.
- Record the variant corpus per dialect actually tested (date, binary
  revision, prompt, raw model output, converted or rejected), e.g.:
  pythonic kwargs, missing invoke opener, fused invoke name, bare
  parameter name + raw value, replaced envelope character, namespaced
  invoke name. New variants found in production traces join the corpus;
  fix the grammar arm for the dialect when a variant recurs, do not only
  extend the salvage.
- Multi-turn is part of the test: format drift appears on later turns
  (after tool results enter the history), not on the first call. A
  single-turn tools smoke test is not evidence.

## 6. Launch checklist

Follow [RELEASING.md "Model launch"](RELEASING.md#model-launch) (weights,
build, registration, smoke on an isolated port, docs, known gaps) and add:

- [ ] Section 2.10 table filled in for every row (`native` + proof, or `not supported` + reason).
- [ ] Section 2 answers written in the model card (attention groups, MoE
      geometry, formats, continuation, speculation, KV modes, batching).
- [ ] Registry validation passes at load (no contract problems).
- [ ] `docs/models/<model>/` has `README.md`, `BENCHMARKS.md`, `QUALITY.md`,
      `EXPERIMENTS.md`; missing cells are marked TODO.
- [ ] Every accepted gap is listed in the card (unmeasured timings, unsupported
      modes, refused options).
- [ ] Tool-call grammar/dialect verification (§5) recorded for the engine's
      dialect: structured-call rate on the malformed-variant corpus,
      speculative+tools behavior declared, multi-turn leak check clean.
- [ ] No diagnostic hooks, dump env vars, probe tests or debug prints remain
      (grep the diff).
- [ ] `tools/ci/check-format.py` and `tools/ci/check-docs.py` pass; third-party
      code is recorded in `THIRD_PARTY_NOTICES.md`.
- [ ] 8741 healthy before and after; all test servers terminated.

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