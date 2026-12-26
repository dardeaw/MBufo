# New Engine Developer Guide (LLM)

This guide defines the mandatory architecture, registration gates, pure-data contracts, has-a execution interfaces, KV-cache resolution rules, and verification steps required to add or maintain an LLM engine in MBufo.

> For NPU-resident pipelines, read the [New NPU Engine Guide](NEW_NPU_ENGINE_GUIDE.md) alongside this document.

---

## 1. Architecture Overview & Registration Gate

Every HTTP LLM engine integrates through three strict boundaries:

1. **Architecture loader ([`src/cli/serve/inference_backend.cpp`](../src/cli/serve/inference_backend.cpp))**
   - Register the GGUF `general.architecture` string in the unified `InferenceBackend::Impl::kArchLoaders[]` table (`FindArchSpec`). Scattered `architecture == "..."` conditionals are forbidden and audited by CI.
   - Resolve KV quantization **before** allocating weights via `InferenceBackend::Impl::ResolveArchKv(...)`.
   - Construct the model and runner, then publish strictly through `InferenceBackend::Impl::PublishLoadedTextRunner(...)`.

2. **Unified registration validation ([`TextRunnerPool`](../src/cli/serve/text_model_runner.hpp) / `PublishLoadedTextRunner`)**
   - Both admission paths run `ValidateRunnerContracts(*runner)` and `ProbeRunner(*runner)` before allocating session state or exposing the model over HTTP.
   - Any missing, incomplete, or self-contradictory contract declaration or capability probe aborts loading before execution.

3. **Execution probing (`RunnerPlan`)**
   - `TextRunnerPool` probes optional batch and cooperative execution paths once at construction via `ProbeRunner(*runner)`, storing non-owning capability pointers in `RunnerPlan` (`plan()`).
   - `TextGenerationScheduler` consumes `RunnerPlan` directly rather than dispatching on model-specific concrete types or catching flow-control exceptions.

---

## 2. Mandatory Pure-Data Contracts

All LLM HIP runners inherit `HipTextModelRunner` ([`src/cli/serve/runners/runner_common.hpp`](../src/cli/serve/runners/runner_common.hpp)), which declares both pure-data contract accessors **pure virtual (`= 0`)**:

```cpp
[[nodiscard]] std::optional<core::engine::AttentionDeclaration>
AttentionDeclaration() const override;

[[nodiscard]] std::optional<RunnerContractDeclarations>
ContractDeclarations() const override;
```

### 2.1 Attention, Split-K, and KV Support ([`src/core/engine/attention_contract.hpp`](../src/core/engine/attention_contract.hpp))

Populate `AttentionDeclaration` with all three parts and keep `ContractDeclarations()` consistent with them:

1. **`AttentionGeometry`**:
   - Record every layer's `AttentionKind` (`kSoftmaxGqa`, `kMla`, `kLinearRecurrent`), head counts (`heads`, `kv_heads`, `head_dim`), sliding `window`, softmax `sink` flag, and `AttentionKvFormat`.
   - Softmax GQA core paths must satisfy `heads % kv_heads == 0`, and blocked KV paths require `head_dim % 32 == 0`.
2. **`AttentionKernelInfo` (`decode` & `prefill`)**:
   - Declare `origin` (`kCore` vs `kModelPrivate`) and provide a non-empty `private_reason` for any `kModelPrivate` path.
   - Core decode paths **must** guarantee `row_invariant = true` so single-row and verification batches produce matching query results.
   - **Mandatory `decode.split_k_origin`**:
     - `SplitKOrigin::kCore`: uses shared core split-K reduction (valid only with compatible softmax GQA layers).
     - `SplitKOrigin::kModelPrivate`: engine-private split-K reduction; **requires** non-empty `split_k_reason`.
     - `SplitKOrigin::kNone`: direct/non-split-K decode (for example MLA compressed KV); **requires** non-empty `split_k_reason`.
3. **`KvSupport` (`DescribeKvSupport(...)`)**:
   - Declare native `KvMode` bitmask (`kF16`, `kQ8`, `kK8V4`, `kK4V8`, `kQ4`; `kKvBaseline = kF16 | kQ8 | kK8V4`; `kKvAllFive` for all five modes).
   - Declare `default_fallback` (must belong to `native_modes`).
   - If the frozen default `k8v4` is not in `native_modes`, `fallback_reason` **must** be non-empty.
   - If `(native_modes & kKvBaseline) != kKvBaseline`, `baseline_gap_reason` **must** be non-empty. Missing baseline modes log a `[WARN] [kv]` notice during validation.
   - Any mode-translation shortcut in `explicit_mappings` must declare both valid endpoints and a non-empty `reason`.

### 2.2 Strict KV Resolution Rule (No Silent Fallback on Explicit Flags)

Both CLI startup flags (`--kv-quant`) and `/admin/load` (`kv_cache_quant`) preserve the raw mode string and `supplied` bit (`serve.cpp`), routing directly into `core::engine::ResolveKvMode`:

- **Explicitly supplied mode (`supplied == true`)**: If the requested mode is not in `native_modes` (and not covered by `explicit_mappings`), `ResolveKvMode` returns `false` and **rejects the load before allocating weights**. Never silently ignore, rewrite to `q8`, or fall back to `f16` when the user explicitly supplied an unsupported mode (including conditional restrictions such as YaRN + F16-only or non-256 `head_dim`).
- **Unsupplied default (`supplied == false`)**: Selects `default_fallback` from `KvSupport`, logs `[kv-contract] <arch>: ...`, and applies any 4-bit environment state only after validation succeeds.
- Update [`tests/contracts/attention_golden.json`](../tests/contracts/attention_golden.json) whenever adding an engine or expanding its `KvSupport` matrix so the engine baseline stays audited.

### 2.3 MoE & Continuation Declarations

- **MoE ([`src/core/engine/moe_contract.hpp`](../src/core/engine/moe_contract.hpp))**: Set `decl.moe = true` only when active MoE layers exist; populate `MoeGeometry` (tensor quantization types per layer, expert count, `top_k`, hidden and FFN dimensions) and `MoeKernelInfo` (`kCoreRowDot` vs `kModelPrivate` + `private_reason`, `masks_inactive_slots`, `graph_capture_safe`). Dense models set `decl.moe = false` with empty geometries.
- **Continuation ([`src/core/engine/continuation_contract.hpp`](../src/core/engine/continuation_contract.hpp))**: Declare `{snapshot, runner_reuse, component_cache}` via `ContinuationFeature::Yes()` or `ContinuationFeature::No("<reason>")`. Declarations must truthfully match implemented interfaces (`ISnapshotCapable`, `ITokenStateCapable`, and descriptor `prefix_reuse`).

---

## 3. Execution Capabilities (Has-a B Interfaces & `BatchExecStatus`)

Execution fast paths use **optional has-a capability interfaces** and explicit status codes instead of macro stubs, flow-control exceptions, or boolean out-parameters.

### 3.1 Forbidden Legacy Patterns (Enforced by CI)

Do **not** reintroduce any of the following into `src/`:

- **No runner macro boilerplate**: Do not define or use `MBUFO_RUNNER_*` macros (`SERIAL_DECODE_BATCH`, `SERIAL_ADVANCE_BATCH`, `NO_MIXED_BATCH`). Runners without a batched path simply return `nullptr` from the corresponding `*Ops()` accessor; `TextRunnerPool` uses the shared free helpers `SerialDecodeBatch(*runner, decodes)` and `SerialAdvanceBatch(*runner, advances)`.
- **No flow-control exceptions**: Do not declare, throw, or catch `MixedBatchRefused`.
- **No `bool* refused` out-parameters**: Engine batch APIs must not accept `bool* refused` parameters.

### 3.2 `BatchExecStatus` ([`src/core/engine/engine_batch.hpp`](../src/core/engine/engine_batch.hpp))

Engine batch methods and merged/joint runner operations return `core::engine::BatchExecStatus` (`Batched`, `Mixed`, and `JointPrefill` contracts):

- **`BatchExecStatus::kExecuted`**: The pass ran and committed state changes cleanly.
- **`BatchExecStatus::kRefused`**: Preconditions, batch shape, image rows, or capacity limits could not be satisfied **before mutating state**. The pool/scheduler transparently falls back to serial execution without error.
- **`BatchExecStatus::kError`**: An actual execution error occurred (record failure details via `error_msg` / `advance_failures` or throw a domain `std::runtime_error` where unrecoverable).

### 3.3 The Five B-Interface Query Accessors ([`src/cli/serve/text_model_runner.hpp`](../src/cli/serve/text_model_runner.hpp))

Expose only the capabilities your runner actually supports (default base implementation returns `nullptr` for every accessor):

| Accessor | Interface | Purpose & When to Expose |
|---|---|---|
| `MixedBatchOps()` | `MixedBatchCapable` | Merged plain-advance or multi-token decode + prefill chunk (`AdvanceBatchWithPrefillChunk`, `DecodeBatchWithPrefillChunk`, both returning `BatchExecStatus`). |
| `JointPrefillOps()` | `JointPrefillCapable` | Multi-request concatenated prefill chunk pass (`PrefillChunks` returning `BatchExecStatus`, plus `MaxLanes()`). |
| `BatchedDecodeOps()` | `BatchedDecodeCapable` | Batched multi-token / speculative decode (`DecodeBatch`, `MaxWidth()`). Return `nullptr` when speculative decode is disabled; the pool automatically routes to `BatchedAdvanceOps()` or `SerialDecodeBatch(...)`. |
| `BatchedAdvanceOps()` | `BatchedAdvanceCapable` | Batched single-token advance (`AdvanceBatch`, `MaxWidth()`). Return `nullptr` when only serial advance applies. |
| `CooperativePrefillOps()` | `CooperativePrefillCapable` | Cooperative prefill hooks (`SupportsYield()`, `SupportsPoll()`, `SupportsRollback()`, `SupportsMarks()`). |

**Bidirectional Descriptor Rule**: `ValidateRunnerContracts(*runner)` rejects any mismatch between `Descriptor().capabilities` and `ProbeRunner(*runner)`:

- `caps.mixed_prefill_decode == (plan.mixed != nullptr)`
- `caps.batched_multi_token_decode == (plan.batched_decode != nullptr)`
- `caps.shared_prefill_chunks => (plan.joint_prefill != nullptr)`
- Any cooperative descriptor flag (`layered_prefill`, `prefill_poll`, `prefill_rollback`, `prefill_marks`) requires `plan.cooperative != nullptr` with exact per-flag agreement (`SupportsYield()`, `SupportsPoll()`, `SupportsRollback()`, `SupportsMarks()`).

Implement non-owning inner `final` structs (`MixedBatchImpl`, `JointPrefillImpl`, `BatchedDecodeImpl`, `BatchedAdvanceImpl`, `CooperativePrefillImpl`) held as runner members (e.g. `MixedBatchImpl mixed_batch_{this};`) so `*Ops()` performs zero heap allocation on probe.

---

## 4. Reasoning Tags, Memory, Hygiene, and Factory Layout

- **Reasoning Budget Tags (`ReasoningBudgetTags()`)**: The base runner default is `{"<think>", "</think>", {"</think>"}}`. Any non-thinking model runner **must** explicitly override `ReasoningBudgetTags()` to return `{"", "", {}}`.
- **Blocked-KV Codec SSOT (`check-kv-codec.py`)**: All blocked-KV stride and offset calculations must use [`src/core/compute/attention/blocked_kv_codec.hpp`](../src/core/compute/attention/blocked_kv_codec.hpp) (`Q8=34B`, packed 4-bit `18B` blocks). Direct magic strides fail CI.
- **No `#ifdef` Feature-Flag Data Members in Headers**: Headers (`*.hpp`, `*.h`) must keep identical ABI layouts regardless of `MBUFO_ENABLE_*` / `ENGINE_ENABLE_*` macros; isolate backend state behind `.cpp` or interface boundaries.
- **Pinned Host Staging**: Use [`src/core/hip/pinned_copy.hpp`](../src/core/hip/pinned_copy.hpp) (`mbufo::core::hip::PinnedCopyBuffer` and helpers) for H2D/D2H staged transfers through pinned staging memory before copying into pageable host memory, avoiding bespoke staging wrappers.
- **SWA Prefill Chunk Constraint**: Sliding-window layers must satisfy `prefill_chunk < window` (`ValidateChunkAgainstWindow`).
- **Module & Factory Layout**:
  1. Place model inference code under `src/models/<engine>/` with `engine.hpp` / `engine.cpp` and pure-data contract descriptors in `engine_adapter.hpp` / `engine_adapter.cpp`.
  2. Keep concrete runner and state classes inside `src/cli/serve/runners/<engine>_runner.cpp` and expose only a factory declaration in [`src/cli/serve/runners.hpp`](../src/cli/serve/runners.hpp).
  3. Register the factory and loader function cleanly in `src/cli/serve/inference_backend.cpp`'s `kArchLoaders[]` table and `PublishLoadedTextRunner`.

---

## 5. Verification

Run all static checks, CPU tests, GPU/NPU builds, and live gates before finalizing any engine or contract change:

```bash
# 1. Static architecture, KV codec, execution capability, and documentation checks
python3 tools/ci/contract_audit.py --repo . --check
python3 tools/ci/check-kv-codec.py --repo .
python3 tools/ci/check-docs.py
python3 -m unittest tests/tools/contract_audit_test.py tests/tools/check_docs_test.py tests/tools/check_kv_codec_test.py tests/tools/verify_live_gate_test.py -v

# 2. CPU PR suite (includes attention_contract_test, continuation_contract_test, text_model_runner_test, text_generation_scheduler_test)
cmake --build build/cpu-test --target check-pr -j 16

# 3. Full GPU + NPU server build
cmake --build build/linux-npu --target mbufo -j 16

# 4. Unified live functional gate (on isolated port with clean memory)
PYTHONPATH=tools python3 -m mbufo.verify \
  --url http://127.0.0.1:18741 \
  --suites discovery,text,tools,cache,vision,draft,admin \
  --max-tokens 512 \
  --cache-words 400 \
  --server-log /tmp/mbufo_verify.log
```

Live verification must also cover:

- **Negative KV rejection**: Starting with an explicitly unsupported `--kv-quant` mode rejects before loading weights, alongside default fallback logging.
- **Concurrent execution parity**: Sending overlapping requests (e.g., long prefill alongside active decode lanes) completes cleanly under `ProbeRunner`-selected `RunnerPlan` paths (`BatchedDecodeOps`, `BatchedAdvanceOps`, `MixedBatchOps`, `JointPrefillOps`, or serial fallback).
