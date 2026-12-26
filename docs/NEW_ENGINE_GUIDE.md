# New Engine Developer Guide (LLM)

This guide defines the mandatory architecture, registration gates, pure-data contracts, KV-cache resolution rules, and verification steps required to add or maintain an LLM engine in MBufo.

> For NPU-resident pipelines, read the [New NPU Engine Guide](NEW_NPU_ENGINE_GUIDE.md) alongside this document.

---

## 1. Architecture Overview & Registration Gate

Every HTTP LLM engine integrates through two clean boundaries:

1. **Architecture loader (`src/cli/serve/inference_backend.cpp`)**
   - Register your GGUF `general.architecture` string in the unified `InferenceBackend::Impl::kArchLoaders[]` table (`FindArchSpec`). Scattered `architecture == "..."` conditionals are forbidden and checked by CI.
   - Resolve KV quantization **before** allocating weights via `InferenceBackend::Impl::ResolveArchKv(...)`.
   - Construct the model and `TextModelRunner`, then publish strictly through `InferenceBackend::Impl::PublishLoadedTextRunner(...)`.

2. **Unified registration validation (`TextRunnerPool` / `PublishLoadedTextRunner`)**
   - Both admission paths invoke `ValidateRunnerContracts(*runner)` (`src/cli/serve/text_model_runner.hpp`) before allocating session state or exposing the model on HTTP.
   - Any missing, incomplete, or self-contradictory contract declaration aborts loading loudly before execution.

---

## 2. Mandatory Pure-Data Contracts

All LLM HIP runners inherit `HipTextModelRunner` (`src/cli/serve/runners/runner_common.hpp`), which makes both pure-data contract accessors **pure virtual (`= 0`)**:

```cpp
[[nodiscard]] std::optional<core::engine::AttentionDeclaration>
AttentionDeclaration() const override;

[[nodiscard]] std::optional<RunnerContractDeclarations>
ContractDeclarations() const override;
```

### 2.1 Attention, Split-K, and KV-Support (`src/core/engine/attention_contract.hpp`)

Populate `AttentionDeclaration` with all three parts (and keep `ContractDeclarations()` consistent with them):

1. **`AttentionGeometry`**:
   - Record every layer's `AttentionKind` (`kSoftmaxGqa`, `kMla`, `kLinearRecurrent`), head counts (`heads`, `kv_heads`, `head_dim`), sliding `window`, softmax `sink` flag, and `AttentionKvFormat`.
   - Softmax GQA core paths must satisfy `heads % kv_heads == 0`, and blocked KV paths require `head_dim % 32 == 0`.
2. **`AttentionKernelInfo` (`decode` & `prefill`)**:
   - Explicitly declare `origin` (`kCore` vs `kModelPrivate`) and provide a non-empty `private_reason` for any `kModelPrivate` path.
   - Core decode paths **must** guarantee `row_invariant = true` (single-row and multi-row verification batches produce bitwise identical query outputs).
   - **Mandatory `decode.split_k_origin`**:
     - `SplitKOrigin::kCore`: uses shared core split-K reduction (only legal when compatible softmax GQA layers exist).
     - `SplitKOrigin::kModelPrivate`: engine-private split-K reduction; **requires** non-empty `split_k_reason`.
     - `SplitKOrigin::kNone`: direct/non-split-K decode (e.g., MLA compressed KV); **requires** non-empty `split_k_reason`.
3. **`KvSupport` (`DescribeKvSupport(...)`)**:
   - Declare native `KvMode` bitmask (`kF16`, `kQ8`, `kK8V4`, `kK4V8`, `kQ4`; `kKvBaseline = kF16 | kQ8 | kK8V4`; `kKvAllFive` for all 5 modes).
   - Declare `default_fallback` (must be included in `native_modes`).
   - If the frozen default `k8v4` is not in `native_modes`, `fallback_reason` **must** be non-empty.
   - If `(native_modes & kKvBaseline) != kKvBaseline`, `baseline_gap_reason` **must** be non-empty. Missing baseline modes currently pass validation with a `[WARN] [kv]` log (`warn-only` gap tracking).
   - Any mode-translation shortcut in `explicit_mappings` must declare both valid endpoints and a non-empty `reason`.

### 2.2 Strict KV Resolution Rule (No Silent Fallback on Explicit Flags)

Both startup CLI flags (`--kv-quant`) and `/admin/load` (`kv_cache_quant`) preserve the user's raw mode string and exact `supplied` bit (`serve.cpp`), and route into `core::engine::ResolveKvMode`:

- **Explicitly supplied mode (`supplied == true`)**: If the mode is not in `native_modes` (and not covered by `explicit_mappings`), `ResolveKvMode` returns `false` and **rejects the load before allocating weights**. Never silently ignore, remap to `q8`, or fall back to `f16` when the user explicitly asked for an unsupported mode (including conditional restrictions such as YaRN + F16-only or non-256 `head_dim`).
- **Unsupplied default (`supplied == false`)**: Uses `default_fallback` from `KvSupport`, logs `[kv-contract] <arch>: ...`, and syncs any 4-bit grid environment state only after validation succeeds.
- Update `tests/contracts/attention_golden.json` whenever adding an engine or expanding its `KvSupport` matrix so the 13-engine baseline stays frozen and audited.

### 2.3 MoE & Continuation Declarations

- **MoE (`src/core/engine/moe_contract.hpp`)**: Set `decl.moe = true` only when active MoE layers exist; provide `MoeGeometry` (tensor quant types per layer, expert count, `top_k`, hidden and FFN dims) and `MoeKernelInfo` (`kCoreRowDot` vs `kModelPrivate` + `private_reason`, `masks_inactive_slots`, `graph_capture_safe`). Dense models set `decl.moe = false` with empty geometries.
- **Continuation (`src/core/engine/continuation_contract.hpp`)**: Declare `{snapshot, runner_reuse, component_cache}` via `ContinuationFeature::Yes()` or `ContinuationFeature::No("<reason>")`. Declarations must truthfully match implemented interfaces (`ISnapshotCapable`, `ITokenStateCapable`, descriptor `prefix_reuse`).

---

## 3. Reasoning Tags, Memory, and Compile-Time Hygiene

- **Reasoning Budget Tags (`ReasoningBudgetTags()`)**: The base runner default is `{"<think>", "</think>", {"</think>"}}`. Any non-thinking model runner **must** explicitly override `ReasoningBudgetTags()` to return `{"", "", {}}`.
- **Blocked-KV Codec SSOT (`check-kv-codec.py`)**: All blocked-KV stride/offset math must go through `src/core/quant/blocked_kv_view.hpp` (`Q8=34B`, packed 4-bit `18B` blocks). Direct magic strides or bypasses fail CI.
- **No `#ifdef` Feature-Flag Data Members in Headers**: Headers (`*.hpp`, `*.h`) must keep identical ABI layouts regardless of `MBUFO_ENABLE_*` / `ENGINE_ENABLE_*` macros; isolate backend state cleanly behind `.cpp` or interface boundaries.
- **Pinned Host Staging**: Use `src/core/hip/pinned_copy.hpp` (`mbufo::core::hip::PinnedCopyBuffer` / helpers) for H2D/D2H staged transfers instead of bespoke staging wrappers.
- **SWA Prefill Chunk Constraint**: Sliding-window layers must satisfy `prefill_chunk < window` (`ValidateChunkAgainstWindow`).

---

## 4. Runner Factories & Layout Guidelines

1. Place model inference code under `src/models/<engine>/` with `engine.hpp` / `engine.cpp` and pure-data contract descriptors in `engine_adapter.hpp` / `engine_adapter.cpp`.
2. Keep concrete runner/state classes inside `src/cli/serve/runners/<engine>_runner.cpp` and expose only a factory declaration in `src/cli/serve/runners.hpp`.
3. Register the factory and loader function cleanly in `src/cli/serve/inference_backend.cpp`'s `kArchLoaders[]` table and `PublishLoadedTextRunner`.

---

## 5. Verification

Run all CPU checks and live gates before finalizing any new engine or contract change:

```bash
# 1. Static architecture, KV codec, and documentation checks
python3 tools/ci/contract_audit.py --repo . --check
python3 tools/ci/check-kv-codec.py --repo .
python3 tools/ci/check-docs.py
python3 -m unittest tests/tools/contract_audit_test.py tests/tools/check_docs_test.py tests/tools/check_kv_codec_test.py tests/tools/verify_live_gate_test.py -v

# 2. CPU PR suite (includes attention_contract_test, continuation_contract_test, text_model_runner_test)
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

Live verification for any KV change must also verify **negative rejection** (starting the engine with an explicitly unsupported `--kv-quant` mode fails immediately before loading weights) alongside default fallback resolution.
