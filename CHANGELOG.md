# MBufo Changelog (Qwen3.8-Flash-Next inference branch)

Based on upstream `gufo-org/gufo`, focused on low-precision KV, decode bandwidth and MTP speculative decoding.
Format: `version.txt` is the version; pushes go to the fork only, never upstream.

## v1.9.9 (2026-12-31) - GPT-OSS fixes and fast follow-ups, long-context attention fix, repeatable Inkling drafts

Patch release since v1.9.8. The v1.9.8 source tag does not contain #40 (gfx1150 to gfx1153 support), although its Windows downloads were built with it. This tag does.

- **GPT-OSS answers (#44)**: tool replies can end instead of repeating; the tool prompt, tokenizer split and BOS follow the reference; small FP16 block scales are no longer flushed to zero at load. Numbers copied wrong fell from 15 of 40 to 0.
- **GPT-OSS speed (#48)**: a follow-up question continues from the cache instead of recomputing the prompt. On a 16K conversation the first token took 7.21 s before and 0.28 s now; the cold prompt took 20.59 s before and 7.39 s now (Strix Halo, Q8 KV, single runs). Two sessions continuing at once now answer as a cold prompt does.
- **Long context (#43)**: attention scratch memory could be reused while still in use when a cached context of 16K or more was extended. Muse Glimmer 1.5 returned HTTP 500 because of it.
- **Tool calls (#42)**: a call drafted in the reasoning and then repeated for real runs once.
- **Inkling-2-Mini with a draft (#46, #47)**: the same greedy request gives the same answer under load and after a cache restore, with DFlash2 and Eagle3 drafts.
- **Tokenizers (#44)**: Gemma 4, Inkling-2, Llama 4 and Laguna splits are corrected; an unknown `tokenizer.ggml.pre` prints a warning.
- **Benchmarks (#41)**: decode speed is measured over at least 256 tokens. Published numbers were not remeasured.
- **Live gate (#45)**: the cache checks finish sooner on thinking models. What passes or fails is unchanged.

Known issues:

- GPT-OSS 20B can repeat a phrase in its reasoning at temperature 0 until the token cap. llama.cpp does the same with the same file.
- Inkling-2-Mini calls `search_docs` before sending an email in the tool ladder. llama.cpp does so with the same weights.

## v1.9.8 (2026-12-31) - Windows presets build and start again

Patch release since v1.9.7. v1.9.7 does not build with the `windows-npu` preset, and the MinGW build aborts at startup under a non-ASCII profile directory (#38).

- **Build**: `npu_slice_prefill.cpp` is compiled only with HIP; the XRT backend is off under MinGW; `main.cpp` declares the Windows version that `SetProcessInformation` needs; the `mbufo-server` symlink is no longer created on Windows.
- **Startup**: MinGW builds use a UTF-8 process code page, so a profile path such as a Chinese user name no longer fails with `Illegal byte sequence`.
- **GPUs**: gfx1150, gfx1151, gfx1152 and gfx1153 take the same code path. Kernel guards, load checks and `diagnose` no longer accept gfx1151 only; MiniMax H3 uses its recorded rocBLAS solutions on gfx1151 and rocBLAS's own choice elsewhere. An audit rule rejects new single-chip checks.
- **Windows GPU zip**: one package for all four GPUs, with their rocBLAS and hipBLASLt files and the OpenMP runtime. Only gfx1152 has been run on Windows.
- **Diagnostics**: `mbufo diagnose` shows the GPU on Windows.
- **Fusion**: a model's fusion spec is checked when it loads; the contract is in `docs/NEW_ENGINE_GUIDE.md`.

## v1.9.7 (2026-12-31) - Neutrino-2 GPU+NPU fusion, model gate fixes, and self-update from a plain clone

Patch release since v1.9.6. Adds GPU and NPU fusion prefill for Neutrino-2
(#36), fixes model gate failures found while filling in the quality cards
(#35), and makes the admin "Update" button work from a plain clone (#34).

### Neutrino-2 fusion (#36)

- **Fusion prefill** on the `inkling` engine: a prefill group is two chunks, and the NPU computes one chunk's experts while the GPU computes the other chunk's attention. The load dialog offers GPU, NPU or fusion with an itemised memory estimate.
- **Draft KV ring**: the Eagle3 draft KV holds the rows it reads instead of the full context; a contract rule and audit check cover draft KV storage.
- **Attention**: the biased flash-attention path fetches the next KV tile while computing the current one.
- Fusion needs XRT and NPU kernel files that are not in this repository. Its performance numbers come from a Krackan Point laptop, not Strix Halo.

### Model gate fixes and quality cards (#35)

- **Loading and serving**: Gemma 4 honours `tokenizer.ggml.suppress_tokens`; Laguna sizes its prefill scratch for the largest feed-forward width; Qwen4 loading ignores trailing unit dimensions in tensor shapes.
- **Tool prompts**: the appended "call the tool now" instructions are removed from the Harmony and Atem paths, and Glimmer v1.5 tool schemas use spaced JSON.
- **Verification**: budget exhaustion is judged separately (default 4096 tokens, 900 s), the quality contract can record a model limitation, and a reference parity tool and method document (`docs/QUALITY_METHOD.md`) are added.
- **Qwen4 35B**: the model card moves to the Unsloth Dynamic v3.5 weights, with a llama.cpp comparison. UD-Q4_K_XL repeats itself in the concurrent-draft check; llama.cpp loops from the same text.
- **Build**: the `release` preset (no NPU backend) links again after #36.

### Self-update (#34)

- The update script fetches by URL, takes the newest `vX.Y.Z` tag on `main`, never replaces a diverged checkout with an older or equal release, and leaves a server that systemd does not run alive. Existing installs need one manual update (`git pull origin main`, rebuild, restart).

### Verification

- On the final build: Qwen4 35B full live gate PASS and tool ladder 12/12; Inkling 2 Mini (two weight files) live gate PASS, tool ladder 8/12. The four failing cases call a different tool than asked, and the pre-merge binary does the same.
- Flash-Next and the other GPU models were not re-run after #36 was merged.

### Known issues

- Muse Glimmer 1.5 can return HTTP 500 (`logit distribution contains no finite values`) in the tool ladder.
- GPT-OSS 20B fails three live gate cases (repetition and cached-prefix number formatting).

## v1.9.6 (2026-12-29) - Shared Q1 speculative planning, GPU DFlash2 Top16 selection, and Inkling Q6_K fixes

Patch release since v1.9.5. Adds shared Q1 draft planning with measured
acceptance survival and per-regime pass-cost calibration across all six
speculative engines (#28), a two-stage GPU `Top16` kernel for DFlash2
candidate selection and gather that removes full-vocab D2H logit copies and
host staging buffers (#29), lock-atomic cache budget queries and multimodal
capture snapping (#29), Glimmer DFlash2 Top16 speedup on large-vocab models
(#31), and fixes for Inkling Q6_K block decode (#27), Q6_K alignment UB,
Gemma4 verify-cost prior scale, Inkling probe lock, and the Flash-Next MTP
draft-planner regression (#30), switches the Inkling companion default draft back to Eagle3 after measurement, and refreshes the Glimmer llama.cpp comparison table (#33). Also adds the Hy4.1 quality card (#26).

### Speculative decoding planning (Q1)

- **Shared Q1 acceptance and cost calibration** (`src/core/speculative/draft_plan.hpp`, `tests/core/test_draft_plan.cpp`) (#28):
  - `PlanDraftsWithDraftCost` generalizes draft planning to charge per-lane drafting latency when deciding draft lengths.
  - `MeasuredAcceptModel` is a censored per-step survival tracker and multiplicative probability calibrator comparing actual accepted tokens against drafter-predicted reach.
  - `PassCostCalibrator` is a per-regime (`rows <= 8` vs `rows > 8`) smoothed `measured_ms / prior_ms` ratio calibrator, strictly monotone in `rows` and rejecting transient spike outliers.
  - Wired across all 6 speculative engines: `inkling` replaces its custom `PlanJointDrafts` greedy loop (measured survival for selector-less Eagle3 drafters, calibrated reach for DFlash2, live `PassCostCalibrator`); `qwen38_flash_next` (Flash-Next and Qwen4), `nemochonk`, `gemma4`, and `glimmer` wire a live `PassCostCalibrator` into their `PlanDrafts` calls; `hy4_flash` replaces the hardcoded `0.7f` placeholder in `DflyDraftBackend::ProposeBatch` with `MeasuredAcceptModel` fed via `AcceptFeedback`.
  - Isolated-server benchmarks (same hardware, `k8v4`, greedy, exact/content parity): Inkling-2-Mini C1 math/code/prose +5.7%/+5.0%/+10.7%, C2 aggregate +31.1% (drafts 554/652 -> 108/64); NemoChonk C1 code/prose +2.3%/+3.2%; Gemma 4 accept rate +1.0% to +19.0%; Qwen4 flat within noise.

### GPU DFlash2 selection (Q2)

- **Two-stage GPU `Top16` kernel** (`src/core/compute/gemm/topk.hip`, `src/core/compute/gemm/gemm.hpp`, `CMakeLists.txt`) (#29):
  - Exact descending order with lower-index-first tie breaking, arbitrary `stride >= vocab`, tail `< 16`, all `-inf`, and NaN skipping; wired into both `DsparkSession::DraftBlock` (C1) and `DsparkBatch::DraftBlocks` (C2+).
  - GPU `DecodeQ4KRow256`, `DflashGatherSelectSingleKernel`, and `DflashGatherSelectBatchKernel` read device-resident `selector_successor.weight` / `selector_predecessor.weight`, eliminating mid-round stream synchronization, full-vocab D2H logit copies, CPU `Top16`/`SelectorRowF32` loops, and host staging buffers.
  - Microbenchmark at `vocab = 201024`: 7 rows `0.401 ms -> 0.199 ms` (2.02x), 14 rows 2.33x, 28 rows 2.59x, 56 rows `3.745 ms -> 1.086 ms` (3.45x); Inkling-2-Mini DFlash2 RSS dropped `16773 MiB -> 15416 MiB`.
- **Inkling default draft** (`src/cli/serve/companion_defaults.hpp`, `model_mapping.json`, `docs/models/inkling-2-mini/README.md`, `tests/server/companion_defaults_test.cpp`) (#29, #33): companion auto-discovery defaults to the Eagle3/Neutrino-2 draft (`neutrino-2-draft.gguf`, `default_draft_tokens = 4`), falling back to DFlash2 (7), then DSpark BF16. (#29 initially preferred DFlash2; #33 switches the default back after measurement: C8 throughput is +22.6% higher with Eagle3, `104.8 vs 85.5 tok/s`, with lower RAM footprint due to the 32,826-token restricted vocabulary.)

### Cache guards, capture snapping, and runner plans (Q3/Q4)

- **Lock-atomic cache budget queries** (`src/cache/ledger.{hpp,cpp}`, `tests/cache/ledger_test.cpp`) (#29): non-throwing `AvailableBytes`, `CanReserve`, and `ShortfallBytes` on `mbufo::cache::ResourceLedger`.
- **Multimodal capture snapping** (`src/cache/retention.{hpp,cpp}`, `tests/cache/retention_test.cpp`) (#29): `avoid_ranges` on `CapturePlanRequest` so optional grid/learned checkpoints snap to span start instead of splitting image placeholder regions, plus `RetentionPolicy::IsBranchPoint(CheckpointId)`.
- **Runner `execution_plan` reporting** (`src/cli/serve/runners/gemma4_runner.cpp`, `src/cli/serve/runners/flint_runner.cpp`) (#29): batched runs are no longer mislogged as `serial-fallback`.

### Performance

- **Glimmer DFlash2 Top16 speedup** (`src/models/glimmer/draft_engine.cpp`) (#31): `DraftSession::ScoreLattices` uses the shared GPU `Top16` kernel when `selector_top_k == 16 && vocab >= 180000` (Muse Glimmer 1.5 30B; Flint v1.1 at 150K vocab keeps the existing `Dflash2TopK` path after A/B showed mixed results). Because positive `logit_scale` and `final_logit_softcapping` are strictly monotonic, raw logits are ranked first and `ScaleInplace`/`SoftCap` apply only to the winning Top-16 values instead of scanning the full vocabulary twice. Back-to-back A/B on Muse Glimmer 1.5 30B: 30/30 exact `completion_sha256` parity, C1 `69.43 -> 69.67 tok/s`, C2 `103.83 -> 106.53 tok/s`, C4 `118.23 -> 122.16 tok/s`, C8 `124.49 -> 123.00 tok/s`; benchmark tables refreshed in `README.md`, `docs/BENCHMARKS.md`, `docs/benchmarks/concurrent_throughput.json`, and `docs/models/muse-glimmer-1.5/BENCHMARKS.md`.
- **Glimmer llama.cpp comparison refresh** (`docs/models/muse-glimmer-1.5/BENCHMARKS.md`) (#33): re-measured MBufo numbers with recomputed deltas against the recorded `llama.cpp 4066b9d40` column (standalone greedy prompts, since the original prompts are not stored in the repository): prefill ~2K `537.7 tok/s` (+37% vs 392), essay `20.8 tok/s` (-22% vs 26.6), Python class `32.9 tok/s` (+18% vs 28.0), JSON array `37.9 tok/s` (+7% vs 35.4), three concurrent requests `50.9 tok/s` (+72% vs 29.5).

### Fixes

- **Inkling Q6_K block decode** (`src/core/quant/quant_traits.hpp`, `src/models/inkling/dspark.hip`) (#27): enables `DecodePath::kBlockGemv` on `Traits<FormatId::kQ6_K>` so `GemvDecode` dispatches to the Q6_K kernels instead of returning `kUnsupportedType` (which zeroed `d_logits_` and emitted token 0 on `Q6_K` output heads at `n_tokens == 1`); `DraftBlock` target `lm_head` routes through `GemvDecode` first (Q4_K/Q5_K/Q6_K/Q8_0, no full-vocab dequant scratch), keeping `QuantGemmPrefill` as fallback. Live parity: `plain == d7 == d3` exact on sayok/math/list and `code` matching the `plain` reasoning prefix; live gate 18/19.
- **Q6_K alignment UB** (`src/core/compute/gemm/gemv_single_k.hip`) (#30): replaces unaligned `uint4` pointer casts on `Q6_K` blocks (210-byte stride, only 2-byte aligned on odd blocks) with `__builtin_memcpy` 16-byte loads.
- **Gemma4 verify-cost prior scale** (`src/models/gemma4/engine.cpp`) (#30): scales the relative verify cost into realistic milliseconds (`32.0 * (1.0 + rc * n)`) so the `PassCostCalibrator` ratio EMA tracks near `1.0` instead of pinning at its `4.0x` upper clamp.
- **Inkling probe lock** (`src/models/inkling/engine.{hpp,cpp}`) (#30): a stale low `CalibrationRatio()` no longer squashes freshly probed DFlash2 lanes to 0 drafts before `ObservePredicted` runs; probed lanes keep at least 1 draft when `predicted[0] >= 0.35F`, and `kMaxProbe` is capped at 8 (down from 32). Inkling-2-Mini DFlash2 C4 `66.78 -> 70.96 tok/s` (+6.3%).
- **Flash-Next MTP planner regression** (`src/models/qwen38_flash_next/engine.cpp`) (#30): restores raw `MtpVerifyMs` in `PlanDrafts`, reverting the online `verify_costs_` scaling that cut drafts too aggressively at high acceptance (-15%/-21%/-11%); Qwen3.8 Flash-Next MTP throughput recovered `53.82 / 80.45 / 98.83 -> 65.39 / 100.32 / 115.96 tok/s` (C1/C4/C8).

### Docs

- **Hy4.1 quality card** (`docs/models/hy4.1-flash/QUALITY.md`) (#26), backed by the retained `docs/models/hy4-flash/quality.jsonl` entry `0078e9d2b70ff2d3f8bb8325d3e5ebfac9b1eb2dccf8a2a6fd21856a69a48ba3`.

## v1.9.5 (2026-12-29) - NPU backend on by default

Patch release since v1.9.4. The XDNA2 NPU backend is now ON by default
(`MBUFO_ENABLE_NPU=ON`): ASR, TTS, vision, embedding, reranking and image
paths, plus the NPU+CPU chat paths, work out of the box for Windows users
once the open-source FastFlow SDK is installed. SDK include/lib dirs
auto-fill from `FASTFLOW_SDK_DIR`; when the SDK is missing, configure
warns loudly with install guidance and builds without the NPU backend
for that run only, so SDK-less machines (CI) keep configuring. Opt out
explicitly with `-DMBUFO_ENABLE_NPU=OFF`. Also includes the PR
verification-evidence gate merged on `main` (#23).

### Build

- **NPU backend default ON** (`CMakeLists.txt`, `docs/WINDOWS_NPU_PORT.md`):
  - `MBUFO_ENABLE_NPU` default flips OFF -> ON; with `FASTFLOW_SDK_DIR`
    pointing at the extracted SDK root, the three SDK dirs are picked
    up automatically.
  - Missing SDK: loud configure warning with install guidance and the
    NPU library block skipped for that build (never a silent GPU-only
    build, never a broken configure on SDK-less CI runners).
  - `FASTFLOW_SDK_DIR` set but incomplete: hard configure error naming
    the missing dirs.

## v1.9.4 (2026-12-28) - Flint v1.1 engine, merged DFlash2 batched decoding, and FlashWmmaDbl32

Patch release since v1.9.3. Adds the Flint v1.1 (39.8B-A2.5B) engine with
DFlash2 speculative decoding and merged batched verification, double-buffered
`FlashWmmaDbl32Kernel` prefill attention for `gfx1151`, shared DFlash2
`PrimeRowsBatch` / `ScoreLattices` head GEMM acceleration, and concurrent
draft verification gating. Also includes the G1-G10 quality verification gates
merged on `main`.

### Batching, speculative-mixed, and observability

- **Mandatory full-batching contract** (`docs/NEW_ENGINE_GUIDE.md` §2.11, `tools/ci/contract_audit.py`):
  - Documents unconditional L0–L3 batching requirements for all LLM engines and L4 draft-batching requirements for speculative engines, plus L5 `serving_bench.py throughput` / `v2fast_bench.py` reporting conventions.
  - Adds `scan_draft_propose_batch` to `contract_audit.py` reporting `ProposeBatch` override coverage across registered `IDraftBackend` subclasses (`7/7`).
- **Draft `ProposeBatch` coverage (7/7)** (`src/models/glimmer/draft_backend.{hpp,cpp}`, `src/models/gemma4/draft_backend.{hpp,cpp}`, `src/models/qwen/hip/mtp.hpp`, `src/models/qwen/hip/mtp/backend.cpp`):
  - Implements `GlimmerDflashDraftBackend::ProposeBatch` over `draft::DraftSession::ProposeBlocks`.
  - Adds explicit `ProposeBatch` overrides for `GemmaMtpDraftBackend` and `QwenMtpGpuDraftBackend` validating batch invariants and delegating cleanly until shared multi-session MTP kernels land.
- **Glimmer speculative-mixed and tap capture (L2.3 + L3.4)** (`src/models/glimmer/engine.{hpp,cpp}`, `src/cli/serve/runners/glimmer_runner.cpp`):
  - Adds per-lane `TapSink*` support to `GlimmerSession::ChunkItem` and `PrefillBatch`.
  - Enables `mixed_prefill_decode = true` and `MixedBatchOps()` with DFlash attached, implementing `MixedBatchImpl::DecodeBatchWithPrefillChunk` with refusal-safe preconditions and full draft tap capture.
- **Batching observability and scheduler timing (L0.3)** (`src/cli/serve/text_generation_backend.hpp`, `src/cli/serve/generation_metrics.hpp`, `src/cli/serve/text_generation_scheduler.cpp`, `src/cli/serve/runners/nemochonk_runner.cpp`):
  - Emits `mixed_attempts`, `mixed_hits`, `mixed_refusals`, `mixed_hit_pct`, and `draft_batch_max_width` when non-zero.
  - Excludes `YieldDecodeRound` wall time from layered-prefill `step_ms` so reported `prefill_tps` reflects actual prefill work (Mistral 5 Nano C8: 398 → 787 tok/s reported).
  - Populates `steps[i].execution_plan` in `NemoRunner::BatchedDecodeImpl::DecodeBatch` so logs accurately report `plan=batched-w8 batch_width=8` instead of `serial-fallback`.
- **Hy4.1-Flash mixed batching and quality verification** (`src/cli/serve/runners/hy4_flash_runner.cpp`, `src/cli/serve/inference_backend.cpp`, `tools/bench/v2fast_bench.py`, `README.md`, `docs/BENCHMARKS.md`, `docs/models/hy4.1-flash/BENCHMARKS.md`, `docs/models/qwen3.8-27b/BENCHMARKS.md`, `docs/models/muse-glimmer-1.5/BENCHMARKS.md`):
  - Adds `MixedBatchOp` (`AdvanceBatchWithPrefillChunk` + `DecodeBatchWithPrefillChunk`) and enables `mixed_prefill_decode = true` for `hy4_flash` (`A3 mixed=11/15`, `mixed_hit_pct=100.0`, `draft_batch_max_width=6`).
  - Fixes `tools/bench/v2fast_bench.py` to retry without `"reasoning_effort": "off"` on HTTP 400 so always-thinking models (`can_disable=false`, such as Mistral 5 Nano) run cleanly.
  - Verifies `verify_suite.py --suites semantic,tools_noop,tool_ladder --tool-lengths 0,2048` PASS and 4-way concurrent greedy `MBUFO_MIXED_BATCH=1` vs `0` 4/4 exact byte-identical parity on both Muse Glimmer 1.5 and Hy4.1-Flash.
  - Refreshes multi-stream C1–C8 (`temp=0`) throughput tables: Hy4.1-Flash `29.4 / 38.3 / 54.2 / 64.1` (aggregate `53.8 / 69.4 / 98.7 / 116.1`, ITL p95 down across C1–C8) and Qwen3.8-27B `33.5 / 49.1 / 67.3 / 78.9`.
- **Benchmark refreshes (`serving_bench.py throughput`, C1–C8, temp 0)** (`README.md`, `docs/BENCHMARKS.md`, `docs/models/mistral-5-nano/BENCHMARKS.md`, `docs/models/muse-glimmer-1.5/BENCHMARKS.md`):
  - Mistral 5 Nano (`MXFP4_MOE` + MTP): 98.2 / 131.1 / 143.1 / 145.2 tok/s (aggregate 174.2 / 233.5 / 254.9 / 258.7).
  - Muse Glimmer 1.5 30B (`UD-Q4_K_XL` + DFlash): 54.7 / 64.2 / 83.5 / 91.6 tok/s (aggregate 108.8 / 111.3 / 143.4 / 156.7).

### New features

- **Flint v1.1 engine (`flint`)** (`src/models/flint/`, `src/cli/serve/runners/flint_runner.cpp`, `src/cli/serve/inference_backend.{hpp,cpp}`, `src/cli/serve/chat_generation.cpp`, `src/core/reasoning.hpp`, `model_mapping.json`):
  - Adds hybrid MoE serving (2 dense + 47 sigmoid-routed MoE layers, 256 experts top-6 + shared, 35 SWA-513/RoPE + 14 Full/NoPE GQA layers with learned per-head attention sinks) across all 5 KV modes (`f16`, `q8`, `k8v4`, `k4v8`, `q4`).
  - Wires OOP contract declarations (`AttentionDeclaration`, `ContractDeclarations`, `ReasoningFamily::kFlint`), component prompt caching (`snapshot`, `prefix_reuse`, `fork`), XML tool-call parsing (`ParseFlintCalls`), and `kArchLoaders[]` registration.
  - Adds optimized `gfx1151` decode kernels (`Q80DecodeTriple16B`, `Q80DecodeAdd16B`, `Q80DecodeGated16B`, `F16RouterFused256Kernel`, `MoeDecodeGateUpQ4K2048Kernel`, `MoeDecodeDownQ5K512Kernel`).
  - Adds **DFlash2** speculative decoding (`--speculative dflash2 --dflash-model <path>`) reusing `mbufo::models::glimmer::draft`, with unique-expert `Q4_K`/`Q5_K` verify kernels, `F16AttentionSinkVerify128Kernel`, batched `FlashSinkDecode`, and 2-stage `ArgmaxBatch`.
  - Adds model cards and catalog listings (`docs/models/flint-v1.1/{README,BENCHMARKS,QUALITY}.md`, `README*.md`, `docs/models/README.md`, `docs/MODEL_CATALOG*.md`).
- **DFlash2 shared drafter fixes** (`src/models/glimmer/draft_engine.cpp`, `src/models/glimmer/draft_model.cpp`):
  - Forces `selector_predecessor.weight` and `selector_successor.weight` to F16 so packed `Q4_K_M` DFlash2 drafts do not fault in `Dflash2LatticeKernel`.
  - Sizes `preq_bytes` for `kMaxScoreRows` and passes prequant scratch into `GemvDecode` during lattice scoring.

### Fixes

- Fixes `FlintTextRunner::DecodeSpeculativeImpl` EOS truncation off-by-one (`visible = L + 1U + result.selections.size()`) and hardens `ReconcileComponentState` for `speculative_pending_`.
- Adds native XML tool-call constraint `ToolFormat::kFlint` (`src/core/json_constraint.{hpp,cpp}`, `src/cli/serve/chat_generation.cpp`, `src/cli/serve/runners/flint_runner.cpp`, `tools/ci/contract_audit.py`), fixing XML delimiter leakage and `k=4/5` duplicate tool loops (`verify_suite.py` `9/9` tool ladder and end-to-end `opencode` CLI `9/9` unittest pass).
- Fixes concurrent `mixed-w1` HTTP 500 (`text runner cannot decode a step with a pending token`) by serializing `StepDecodeBatch` and guarding `TryStepMixed` in `src/cli/serve/text_generation_scheduler.cpp` when `multi_token_decode && !batched_multi_token_decode` (plus defensive `speculative_pending_` guards in `flint_runner.cpp`).
- Adds coalesced 4-warp / 8 KB LDS `FlashSinkVerifySplitKernel128` (`src/core/compute/attention/flash_sink.hip.cpp`) so `n <= 8` verify tokens share one K/V cache read (`~13.4K`: `68.0 -> 47.9 ms/round`, `~21.2K`: `86.1 -> 53.9 ms/round`).
- Rewrites `docs/models/flint-v1.1/BENCHMARKS.md` to the standard card format with full `v2fast_bench.py --phase all` (`2K-258K` prefill, 5 decode scenarios plain vs DFlash2), `serving_bench.py throughput` (`C1-C8` plain vs DFlash2), cold load/GTT memory, and `verify_suite.py` results, and adds Flint v1.1 to `docs/BENCHMARKS.md` and `README*.md` performance tables.
- Adds double-buffered `FlashWmmaDbl32Kernel` (`src/core/compute/attention/flash_wmma_gqa.hip.cpp`) for `head_dim=128`, `qpg % 4 == 0`, `n_tokens >= 1024` on `gfx1151` (`K=32`, `v_exp_f32`, `permlanex16`, `amdgpu_waves_per_eu(8, 8)` -> `regs=190`, `spill=0`, 32 waves/WGP). Sustained attention compute rises from `28.1` to `36.8 TFLOP/s` (+30.9%), lifting Flint v1.1 prefill at `64K` `1,836 -> 2,026`, `128K` `1,177 -> 1,353` (+15.0%), and `250K` `739 (246K) -> 827 tok/s (258K)`.
- Fixes DFlash2 pending-anchor `start_pos` off-by-one in `src/cli/serve/runners/flint_runner.cpp` (`L - 1 -> L`, `Rewind(L)`, `PrimeRows(..., L)`). Stops overwriting row `L - 1`'s target features and shifting draft RoPE by one position, lifting `Flint-DFlash2-Q4_K_M` acceptance from 11-27% to 42-54% (`json`: `85.2 -> 124.7`, `fib`: `64.1 -> 110.3`, `code`: `72.8 -> 86.7`, `serving_bench C1`: `91.4 -> 114.9`, `avl_512`: `83.6 -> 116.3 tok/s`).
- Implements true batched multi-stream decode (`ForwardBatch` in `src/models/flint/engine.cpp` + `BatchedDecodeCapable` in `src/cli/serve/runners/flint_runner.cpp`), sharing dense weights once across all concurrent lanes and unioning MoE routed experts via `MoeVerifyQ4KQ5KUnique`. `C8` aggregate output jumps from `71.9 -> 192.7 tok/s` (+168% / 2.68x, DFlash2) and `63.7 -> 187.6 tok/s` (+195% / 2.95x, plain), cutting `C8` ITL p50 from `92.3 / 122.2 ms` to `37.4 / 39.4 ms`.
- Adds merged/batched DFlash2 speculative decoding for concurrent Flint v1.1 requests (`Session::VerifyBatch` in `src/models/flint/engine.{hpp,cpp}`, `TrySpeculativeBatch` in `src/cli/serve/runners/flint_runner.cpp`, `DraftSession::PrimeRowsBatch` in `src/models/glimmer/draft_engine.{hpp,cpp}`), capping 2-lane drafts at `k=3` so `C2` stays on `MoeVerifyQ4KQ5KUnique` (`total_rows <= 8`). Fixes `ScoreLattices`/`ScoreRows` falling back to per-row `GemvBatched(1)` above 8 rows by routing through `QuantGemmPrefill` (reusing `prime_x16`) with 8-row `GemvDecode` chunk fallback, cutting `ProposeBlocks` latency by 4.6x-7.3x (`C4 k=3`: `20.9 -> 4.6 ms`, `C8 k=3`: `40.8 -> 7.1 ms`, `C8 k=7`: `91.2 -> 12.5 ms`), and lowers `VerifyBatch` `use_tiled`/`use_w8a8` threshold from `>=16` to `>8`. Removes per-layer `hipStreamSynchronize` in `DraftSession::InjectFused`. Lifts Flint v1.1 throughput over plain `ForwardBatch` to `C1=113.5`, `C2=129.4` (+31.7%, ITL `19.0 -> 13.7 ms`), `C4=180.1` (+25.8%, ITL `25.3 -> 19.4 ms`), and `C8=218.0 tok/s` (+15.2%, ITL `38.0 -> 31.0 ms`).
- Adds `concurrent_draft_execution` to `tools/mbufo/verify/checks.py` (`run_draft`), firing 2 concurrent requests when speculative decoding is active and failing if either lane silently drops below `max(1, completion_tokens // 4)` draft tokens.

## v1.9.3 (2026-12-27) - hy4_flash prompt cache (13/13 LLM runners) and CI contract gate

Patch release since v1.9.2. Wires `hy4_flash` onto the component prompt cache
so all 13/13 GPU LLM runners support prompt cache (`snapshot`, `prefix_reuse`,
`fork`), and locks this invariant into `contract_audit.py`.

### New features

- **`hy4_flash` component prompt cache** (`src/cli/serve/runners/hy4_flash_runner.cpp`,
  `src/models/hy4_flash/engine_adapter.{hpp,cpp}`,
  `src/models/hy4_flash/continuation_adapter.cpp`):
  - Attaches the existing `hy4_flash::ContinuationAdapter` via
    `UsesComponentCache()`, `CreateComponentCacheResources()`,
    `BindComponentState()`, `ReconcileComponentState()`, and
    `PreparePrefixReuse()` (reusing the component-cache path without increasing
    `MAX_SNAPSHOT_BLOB_RUNNERS = 10`).
  - Adds `ServingModel::TargetShared()` backed by `std::shared_ptr<Model>`.
  - Updates `DescribeHy4FlashContinuation()` to declare all three features
    supported (`snapshot`, `runner_prefix_reuse`, `component_cache`).
  - Bumps `ContinuationAdapter` layout identity version to `4` and mixes
    `model_->KvMode()` into `CompatibilityIdentity()` to prevent cross-mode
    snapshot collisions.
  - Populates `retained_snapshot_capacity_bytes` /
    `retained_snapshot_ceiling_bytes` in `ResourceClaim()`.
  - Routes `Prefill(offset == 0)` resets through `adapter().Invalidate(slot)`
    so `cache::MutationGuard` stays consistent, and adds a single-token AR
    fallback when `TapsReady()` is false on exact cache hits with a drafter.
- **Prompt-cache OOP contract CI gate** (`tools/ci/contract_audit.py`,
  `tests/tools/contract_audit_test.py`, `docs/NEW_ENGINE_GUIDE.md`):
  - Adds `PROMPT_CACHE_EXEMPT_RUNNERS` (empty: 13/13 enforced) and verifies
    every non-exempt LLM runner enables `snapshot`, `prefix_reuse`, and `fork`
    in `Descriptor()` backed by either `UsesComponentCache()` with its three
    hooks or `ISnapshotCapable`.
  - Updates `docs/NEW_ENGINE_GUIDE.md` to reflect the mandatory gate.

### Verification

- Static gates: `contract_audit.py --check` (`0` violations across 13/13 LLM
  runners), `python -m unittest tests.tools.contract_audit_test` (`6/6` PASS),
  `check-kv-codec.py` (`0` violations, `55` grandfathered), `check-docs.py`
  (`176` md / `810` links OK).
- Live GPU matrix (`tools.mbufo.verify --suites discovery,text,tools,cache,vision,draft,admin --expect-vision on --max-tokens 1024 --max-recompute-ratio 0.25`) on `Hy4-flash-Q4_K_M_MTP_Q8_0` across all 5 KV modes (`spec=off`):
  - **`k8v4`**: **18/18 PASS** (`36.8s` load, repeat `0.0%` `0/3819`, extend `0.4%` `15/3819`, tool-loop `0.0%`, `device_free=12879 MiB`).
  - **`q8`**: **18/18 PASS** (`49.0s` load, repeat `0.0%` `0/3819`, extend `0.4%` `15/3819`, tool-loop `0.0%`, `device_free=13899 MiB`).
  - **`k4v8`**: **18/18 PASS** (`71.7s` load, repeat `0.0%` `0/3819`, extend `0.4%` `15/3819`, tool-loop `0.0%`, `device_free=12918 MiB`).
  - **`q4`**: **18/18 PASS** (`75.8s` load, repeat `0.0%` `0/3819`, extend `0.4%` `15/3819`, tool-loop `0.0%`, `device_free=13267 MiB`).
  - **`f16`**: **18/18 PASS** (`85.7s` load, repeat `0.0%` `0/3819`, extend `0.4%` `15/3819`, tool-loop `0.0%`, `device_free=12010 MiB`).
- Note: loading the local `dfly` `.gguf` companion with `speculative="dspark"` returns `hy4 dfly: bad safetensors header` (existing format mismatch in `Drafter::Load`, which expects safetensors), so live cache verification ran with `spec=off`.

## v1.9.2 (2026-12-27) - 5-mode quantized KV on hy4_flash and inkling, Admin catalog/UI fixes

Patch release since v1.9.1. Completes 5-mode quantized KV (`f16`, `q8`, `k8v4`,
`k4v8`, `q4`) across 12/14 LLM engines (leaving only `deepseek_v4_flash` and
`deepseek41flash` under formal MLA exemptions) and eliminates Admin UI/HTML
drift. Figures are Strix Halo (`gfx1151`, 120 GiB GTT) unless noted.

### New features

- **`hy4_flash` 5-mode quantized KV** (`HY4_KV_F16` 1152 B, `HY4_KV_Q8` 612 B,
  `HY4_KV_K8V4` 900 B split K8/V4, `HY4_KV_K4V8` 868 B split K4/V8, `HY4_KV_Q4`
  324 B) reusing shared `blocked_kv_codec.hpp` (`KvCodecQ8`/`KvCodecQ4`) across
  all 5 kernel entry points (`hy4_mla_prep_store_kv`, `hy4_store_rows_kv`,
  `hy4_mla_attention_kv`, `hy4_mla_prefill_kv`, `hy4_dfly_attention_kv`),
  `continuation_adapter.cpp`, `engine_adapter.{hpp,cpp}`, and
  `LoadHy4FlashArch`. Removes `hy4_flash` from `baseline_exempt` in
  `tests/contracts/attention_golden.json` and updates
  `DefaultKvQuantForArchitecture("hy_v4_flash")` to `k8v4`.
- **`inkling` / `neutrino-2` 5-mode quantized KV** adding `k4v8` (`576/1088` B)
  and `q4` (`576/576` B) via templated `<KCodec, VCodec>` paths in
  `flash_wmma_bias.{hpp,hip.cpp}` and `src/models/inkling/kernels/`,
  `ModelOptions::kv_key_4bit`, and `LoadInkling2Arch`.

### Fixes

- **Admin catalog & card metadata** (`src/cli/serve/model_admin_api.cpp`,
  `src/cli/serve/companion_defaults.hpp`, `model_mapping.json`):
  - `CatalogKvOptions` exposes all 5 KV modes for `hy_v4_flash` and `inkling2`
    (only `deepseek4*` / `deepseek41*` stay `["f16"]`).
  - Excludes text-only `neutrino-2` from `is_inkling` vision badge and
    `arch_supports_mmproj`, and prevents `CompanionDefaultsFor("inkling2")` from
    selecting a non-draft `neutrino` backbone file as its own draft.
  - Adds `dfly` role recognition, `hy_v4_flash` `mmproj`/`dfly` companion
    discovery and `supported_speculative`, and exposes `dspark`/`dflash2`/`mtp`
    for `inkling2`.
- **Admin UI sync** (`src/cli/serve/ui/model_admin.html` and materialized
  `src/cli/serve/model_admin_ui.cpp`): resolved 64-line drift, fixing the
  compiled `q8 (0.5-bit grid)` typo to `q8 (INT8 K/V)`, restoring disabled
  single-option KV dropdowns, accurate MLA labels/tooltips, `VISION`/`AUDIO`/
  `MTP` badges, removing stale `laguna`/`hy_v4_flash`/`inkling2` KV caps, and
  keeping `hf_auth_required` handling in both files.

### Verification

- Static gates: `check-kv-codec.py` (`0` violations, `55` grandfathered),
  `contract_audit.py --check` (`14/14` golden, `baseline_ok=12`, `exempt=2`,
  `unexempt_gap=0`), `check-docs.py` (`176` md / `804` links OK).
- Live GPU matrix (`tools.mbufo.verify`):
  - **`hy4_flash`**: **5/5 PASS** (`k8v4` `15/15` `900 B` `16874 MiB` free,
    `q8` `15/15` `612 B` `17027 MiB` free, `k4v8` `15/15` `868 B`
    `16936 MiB` free, `q4` `15/15` `324 B` `17218 MiB` free, `f16` `13/13`
    `1152 B` `17103 MiB` free).
  - **`inkling`** (`UD-Q4_K_XL`, `Q8_0` `lm_head`, DSpark BF16): `k4v8`
    **`18/18` PASS** (`576/1088 B`); `q4` `17/18` (`576/576 B`, tools `4/4`,
    cache `2/2`, vision, draft, admin PASS; `chat_stream_greedy` reasoning
    4-gram repetition `0.74` under Q4 keys); `f16`/`q8`/`k8v4` verified
    loading with exact strides and clean text output. Note: `h6-lbf16-UD-Q4_K_M`
    (`Q6_K` `lm_head`) fails `dspark` (`lm_head QuantGemmPrefill` scratch too
    small) and emits repeated `!` under `f16` with speculative off.

## v1.9.1 (2026-12-27) - 5-mode quantized KV across non-MLA engines, OOP convergence, and live-gate fixes

Patch release since v1.9.0. Merges PR #16 (`feat/oop-ab-convergence`) and the
`golden-loop` verification runner. Figures are Strix Halo (`gfx1151`, 120 GiB
GTT) unless noted.

### New features

- **5-mode quantized KV (`f16`, `q8`, `k8v4`, `k4v8`, `q4`)** wired across all
  non-MLA engines (`gemma4`, `glimmer`, `gptoss`, `laguna`, `lfm3`, `llama`,
  `nemochonk`, `qwen`, `qwen35moe`, `qwen38_flash_next`). `inkling` enforces
  `f16`/`q8`/`k8v4` (`k4v8`/`q4` rejected at load). MLA engines
  (`deepseek_v4_flash`, `deepseek41flash`, `hy4_flash`) stay native `f16` with
  formal exemptions.
- Added **`ReasoningFamily::kNemoChonk`** matching the template's native
  `low`/`high`/`max` effort levels (`default: high`, `can_disable: false`,
  `supports_budget: false`).
- Added **`PinnedRingCopier`** in `src/core/hip/pinned_copy.hpp`
  (double-buffered async `hipEvent_t` upload ring) and migrated
  `qwen_image_21`, `glimmer_runner`, `inkling/engine`, and `inkling/dspark`
  (legacy staging scan reduced 25 -> 14 -> 2).
- Added **`RuntimeConfig` / `ProcessRuntimeConfig()`**
  (`src/core/engine/runtime_config.hpp`) and migrated 9 core behavioral flags
  (`ResolveArchKv` explicit KV 4-bit options, `text_model_runner.{hpp,cpp}`,
  `text_generation_scheduler.cpp`, `inkling_runner.cpp`, and
  `qwen38_flash_next/kernels/rocm/batch.cpp`).
- Added **golden-loop verification runner** (`tools/ci/verify_golden_loop.py`,
  `tools/mbufo/verify/loop.py`, `tests/tools/verify_golden_loop_test.py`) with
  per-engine JSON reports.
- Extracted 10 pure-data **`src/models/<arch>/contract_descriptors.hpp`**
  headers and decoupled `src/cli/serve/` from all L0 `engine_adapter.hpp`
  includes (CI-locked at `0`, leaving only `hy4_flash::ServingModel`).
- Registered **`nemochonk-mtp`** and **`hy4-dfly`** in `DraftRegistry`
  (registered backends 5 -> 7).
- Added `docs/OOP_CONVERGENCE_STATUS.md` and `docs/MMQ_FORK_AUDIT.md`, and
  updated `docs/NEW_ENGINE_GUIDE.md` with explicit B-4 keep/close decisions and
  revisit triggers.

### Bug fixes

- Fixed **`hy4_flash` text-only prompts returning empty output**:
  `Hy4FlashTextRunner::PreparePrompt` now renders and tokenizes text-only
  requests instead of returning `std::nullopt` (guarded by CI).
- Fixed **`lfm3` failing attention-contract validation on all KV modes**:
  non-KV conv layers in `DescribeAttentionGeometry` are now declared as
  `AttentionKind::kLinearRecurrent`.
- Fixed **Admin KV dropdown and defaults** for `deepseek4`, `deepseek41`,
  `hy_v4_flash` (locked to native `f16` with MLA labels), `laguna`, and
  `inkling2` (removed unsupported `k4v8`).
- Fixed **`chat_dialect.cpp` `kJsonOpeners`**: removed duplicate and bare
  `<tool_call` / `<tool_calls` prefixes; replaced with explicit delimited
  openers including `<tool_call:opensource>` / `<tool_calls:opensource>`.
- Fixed **`ParsedToolCall::id` boundary guard**: empty IDs fall back to
  `RandomId("call_")` at serialization and streaming boundaries.
- Fixed **`verify_live_gate.py`**: detects leaked Hy4
  `<tool_call:opensource>` / `<tool_calls:opensource>` tags and queries
  `/v1/models` modalities automatically when `vision` runs without `discovery`.
- Removed 39 unused cross-model `engine_adapter.hpp` includes from runners and
  reverted the experimental GPU mode panel commits (PR #15).

### CI / contracts

- Enforced hard CI checks in `tools/ci/contract_audit.py` and
  `.github/workflows/oop-contracts.yml`: KV baseline compliance
  (`unexempt_gap=0`), `model_mapping.json` chat `kv_cache` parity (24/24),
  `ToolFormat()` override & `IChatDialect` cross-check (13/13 runners),
  `kJsonOpeners` delimiter check, `PreparePrompt` `!has_images` guard,
  `src/cli/serve/` zero L0 `engine_adapter.hpp` includes, backdoor registry
  caps (`MAX_BEHAVIORAL_ENV_VARS = 163`, `MAX_B19_LEGACY_STAGING_HITS = 2`,
  `MIN_REGISTERED_DRAFT_BACKENDS = 7`, `MAX_SNAPSHOT_BLOB_RUNNERS = 10`,
  `B15` exhaustive `WarmupRequestFor`), and `check-kv-codec.py` (0 new
  violations).

### Verification

- **L1 CI**: all PR #16 checks passed (`CPU contracts & repository checks`,
  `OOP contracts, docs, and verification suite checks`,
  `Conventional Commit title`).
- **L2 CPU CTests**: passed (`attention_contract_test`, `kv_defaults_test`,
  `openai_chat_test`, `text_model_runner_test`,
  `text_generation_scheduler_test`).
- **L3 HIP build**: built and deployed on Linux `gfx1151`.
- **L4 / L5 live GPU matrix**:
  - **5/5 KV modes (`f16`/`q8`/`k8v4`/`k4v8`/`q4`) verified**: `gemma4`,
    `laguna`, `glimmer`, `qwen`, `qwen38_flash_next`, `nemochonk`, `lfm3`
    (with vision), `llama` (`f16` vs `k8v4` A/B confirmed zero KV regression).
  - **`gptoss`**: `f16`/`q8`/`k8v4`/`q4` passed (`f16` vs `k8v4` A/B confirmed
    Harmony greedy repetition is not a KV regression; `k4v8` leaked
    `commentary<|message|>` at 256 tokens).
  - **`inkling`**: 3/3 supported modes (`f16`/`q8`/`k8v4`) passed with vision
    and DSpark; `k4v8`/`q4` rejected at load.
  - **`hy4_flash` (`f16`, MLA exempt)**: text 8/8, tools 4/4 (zero
    `<tool_call:opensource>` leaks), vision, and admin passed; `k8v4` rejected
    at load; prompt cache reports 100% recompute (`prefix_reuse=false`).
  - **`deepseek41`**: load returned HTTP 409 (insufficient memory for
    142 GiB model on 120 GiB host). `deepseek_v4_flash` (4.0) stays MLA `f16`
    exempt.

## v1.9.0 (2026-12-27) - Neutrino-2 trellis engine, Eagle3 drafting, and GPU mode panel

Minor release since v1.8.0. Figures are Strix Halo (`gfx1151`, 120 GiB GTT)
unless noted.

### New features

- Added **Neutrino-2** (Fermion Research) support on the shared `inkling`
  engine (`neutrino-2`, GGUF arch `inkling2`): 26.4B looped MoE
  (128 experts, Top-8), trellis-packed experts (~1.34 bits/weight, ~6.0 GB
  GGUF) with a dense reference mode, text-only (131K runtime context).
- Added **Eagle3 speculative drafting** for Neutrino-2 and Inkling-2-Mini
  (`eagle3_v2_nf4_g128_v2`, ~245 MB draft); companion draft depth defaults
  to 4. Measured on Radeon 860M / gfx1152 (Windows HIP, experimental):
  12.7-12.9 tok/s plain -> 13.8-16.3 tok/s with Eagle3 (51-66% acceptance),
  prefill 315.5 tok/s at a 4,816-token prompt.
- Added **GPU mode panel** (`tools/gpu-mode-panel/`) with strata model
  switching and an explicit confirm press for mode switches (PRs #13, #14).
- Model catalog and READMEs (EN / zh-Hant / zh-CN) list Neutrino-2; docs
  cards under `docs/models/neutrino-2/` (README, IDENTITY, RUNBOOK,
  DRAFT_CONSUMER). Recommendation: on **Strix Point** and **Gorgon Point**,
  prefer Neutrino-2 with Eagle3 drafting for GPU LLM workloads.

### Performance / kernels

- Trellis routed-MoE kernels (`trellis_moe.hip`: slots / split-K / grouped /
  WMMA prefill), trellis codec (`trellis_codec.hpp`), narrow Q8 GEMV and
  wave32 sdot4 GEMV, router + loop-gate optimizations, and packed-pair
  scramble via `v_pk_mul_lo_u16`.

### Bug fixes / CI

- Fixed `contract_audit_test.py` hardcoded engine count (13 -> 14): main has
  shipped 14 LLM engines since v1.8.0 (`hy4_flash`), so the A3 invariant test
  had been failing every push since the v1.8.0 merge.
- `contract_audit.py` golden-baseline reporting now tracks the 14-engine
  baseline and reports `llm_kv_loaders` coverage (uncovered=0).

### Notes

- The Neutrino-2 branch's CI workflow additions (`oop-contracts.yml`,
  `ci.yml` edits) were intentionally left out of the merge: the push token
  lacks the `workflow` scope. Re-land them after `gh auth refresh -s workflow`
  if desired.
- Production target remains Linux `gfx1151` (Strix Halo); Neutrino-2 packed
  mode runs attention/output in Q8_0 (native NF dequant is a later phase).

## v1.8.0 (2026-12-27) - Hy4-Flash & Hy4.1-Flash support, prefill optimizations, and Phase A0-A3 contracts

Minor release since v1.7.1. Figures are Strix Halo (`gfx1151`, 120 GiB GTT).

### New features

- Added `hy4_flash` OOP engine supporting **Hy4-Flash** and **Hy4.1-Flash**
  (`hy_v4_flash`, 220B-A12B LatentMoE + hybrid Sparse MLA/SWA + SSD-streamed
  Engram N-gram memory + native DFly2-B6 KV/Index-share speculative decoding).
- Added automatic `Hy4.1-Flash` display-name detection in
  `ServingModel::ModelDisplayName()`.
- Added model cards and benchmark reports under `docs/models/hy4-flash/` and
  `docs/models/hy4.1-flash/`, plus side-by-side Hy4 family tables in
  `README.md`, `README.zh-Hant.md`, `README.zh-CN.md`, `docs/BENCHMARKS.md`,
  and `docs/MODEL_CATALOG.{md,zh-Hant.md,zh-CN.md}`.
- Completed Phase A0-A3 engine contract convergence (`kv_codec` enforcement,
  unified `kArchLoaders` table, `AttentionDeclaration` / `SplitKOrigin`,
  B-interface execution convergence, and `contract_audit.py` baseline 14/14).

### Performance

- **Hy4.1-Flash (`Q4_K_M` + DFly2-B6, `-c 262144`):**
  - Prefill (`v2fast_bench.py`): 886.3 tok/s @2K, 976.3 @4K, 950.3 @8K,
    956.5 @16K, 933.7 @32K, 898.0 @64K, 841.6 @128K, 762.1 @250K
    (single-pass 8K peak: 1,021.7 tok/s).
  - Decode (`v2fast_bench.py`): 21.1 prose, 48.2 fibonacci, 26.2 json,
    50.1 greedy code, 57.4 repetitive tok/s.
  - Multi-stream (`serving_bench.py throughput`, C1-C8): 29.3 / 36.7 / 53.4 /
    **64.2** output tok/s (52.6 / 65.7 / 95.8 / **115.2** incl. prompt).
- Key `gfx1151` prefill optimizations: `KLoop::kAhead = 1` (routed `Q6_K`
  occupancy 7->8, `Q4_K` 8->9), double-buffered `regw_q8_ag_kernel` extended to
  DSA `attn_gate` and SWA `wq_b`, specialized `dense_q8_wo_kernel`, fused-Q
  `MlaPrefill32_T32_2WG` (`__launch_bounds__(256)`), `IndexerScoreWmma`,
  `MlaAbsorbT` fused `q_rope`, BF16 `iHC` residual with FP16 intermediates, and
  balanced multi-pass prompt chunking.
## v1.7.1 (2026-12-26) - Inkling 2 Mini reads images correctly

Patch release since v1.7.0. Figures are Strix Halo.

### Bug fixes

- Inkling 2 Mini reads colors, positions and text in images correctly, at the
  image's own size and up to 4096 tokens per image.
- Inkling 2 Mini: asking the same question about a different image no longer
  reuses the previous image's cache, and follow-up turns after an image reuse
  the conversation cache.

### Tools

- `tools/ci/verify_live_gate.py` checks a running server: drafts, clean output,
  tools, prompt cache and images.
## v1.7.0 (2026-12-26) - Drafts on by default; no more GPU stalls under memory pressure

Minor release since v1.6.2. Figures are Strix Halo.

### New features

- A model loads with its matching draft when the draft file is present. Choose
  "off" to load without one.
- The model configuration dialog has a Speculative Draft setting with the
  matching draft file selected.
- The model catalog finds the drafts of Mistral 5 Nano, Swift, Inkling 2 Mini,
  Qwen3.8 27B, Qwen3.8 Flash-Next and DeepSeek V4 Flash.

### Bug fixes

- Requests no longer hang while the system reclaims memory. GPU stall time of
  Mistral 5 Nano with 14 conversations of 21.7k tokens: 7.4 s to 0.3 s.
- LFM3: a restored conversation reads the right cached keys and values.
## v1.6.2 (2026-12-26) - Faster Gemma 4 with concurrent requests

Patch release since v1.6.1. Figures are Strix Halo.

### Performance

Gemma 4 drafts for all concurrent requests together, and only the drafts most
likely to be accepted are verified. Total output with short article prompts,
v1.6.1 to v1.6.2:

| Model | 1 client | 2 clients | 4 clients | 8 clients |
| --- | ---: | ---: | ---: | ---: |
| Gemma 4 12B | 18.2 to 69.0 tok/s | 24.1 to 107.9 tok/s | 24.1 to 144.5 tok/s | 22.8 to 172.9 tok/s |

- Gemma 4 26B-A4B: 26.9 to 93.5 tok/s with one client.
- Gemma 4 requests with a temperature use drafts too.
- Gemma 4 sessions share one draft model, which saves about 465 MB for each
  additional session.

### Bug fixes

- Gemma 4: concurrent requests with drafts on no longer fail with HTTP 500.
- Gemma 4: drafts with F16 KV read the right layer, so they are accepted again.

### Documentation

- Concurrent throughput for Gemma 4 12B and 26B-A4B.

## v1.6.1 (2026-12-26) - Faster drafting for concurrent requests; two conversation mix-up fixes

Patch release since v1.6.0. Figures are Strix Halo.

### Bug fixes

- Qwen: a conversation that shares cached history with another one no longer
  changes the other's history when it writes over it.
- Qwen3.8 Flash-Next and Qwen4: a conversation that takes over another's
  session no longer sees leftovers of the old one.

### Performance

Concurrent requests draft together, and only the drafts most likely to be
accepted are verified. A single request is as fast as before. Total output with
the benchmark prompt, v1.6.0 to v1.6.1:

| Model | 2 clients | 4 clients | 8 clients |
| --- | ---: | ---: | ---: |
| Muse Glimmer 1.5 | 61.7 to 65.3 tok/s | 63.2 to 84.8 tok/s | 71.8 to 91.1 tok/s |
| Qwen3.8 27B | 46.9 to 45.1 tok/s | 56.1 to 62.6 tok/s | 67.0 to 79.0 tok/s |
| Mistral 5 Nano | 89.0 to 102.2 tok/s | 99.6 to 121.8 tok/s | 143.3 to 152.1 tok/s |
- **Qwen4-35B-A3B, Swift and Qwen3.8 Flash-Next**: requests with a temperature
  gain about 10% with eight clients.

### Documentation

- Concurrent throughput for Swift Qwen4-35B-A3B, and refreshed numbers for the
  other models.

## v1.6.0 (2026-12-25) - Drafts for concurrent requests; MCP on by default

Minor release since v1.5.0. Figures are Strix Halo.

### New features

- **MCP is on by default** in new installations; a saved setting is kept.
- **MCP lists every tool while it is on**: a model loaded after the client
  started, such as opencode, is usable without a restart. Calling a tool
  without a loaded model returns a hint.

### Performance

- **Inkling-2-Mini**: concurrent requests share one forward pass and draft
  together; only proposals the draft model is confident in are verified.
  Repeating code goes from 34.5 to 55.3 tok/s for one client and from 90 to
  165 tok/s in total for eight.
- **Muse Glimmer 1.5**: faster joint speculative decoding for concurrent
  requests.
- **Qwen3.8 27B**: prompts that arrive together are prefilled in one pass.
- **Qwen3.8 Flash-Next**: drafts at every client count and shares wide
  verification passes.

### Bug fixes

- Inkling no longer picks unused vocabulary entries, which dropped words from
  replies and could derail the rest of the answer.
- Inkling uses its draft model for requests with tools or a reasoning budget.
- Glimmer requests that stop in the middle of a shared round no longer fail
  with HTTP 500.
- The admin page shows the same memory card title on every machine.

### Documentation

- Concurrent throughput at 1, 2, 4 and 8 clients for six models, measured
  with one prompt that is built into `tools/bench/serving_bench.py`.

## v1.5.0 (2026-12-25) - Faster NPU models ahead of FLM; request batching on the NPU; one text-encoder engine

Minor release since v1.4.1. Figures are Strix Halo unless a line says otherwise.

### New features

- **NPU batching**: embedding, reranking and decision requests that wait
  at the same time run as one batch, and vision-language models write up
  to four replies together.
- **mbufo-mcp server** in the repository, with Windows support, voice
  cloning in one `mbufo_speak` call and model parameters opened from the
  loaded model cards.
- **Mandatory warm-up interface** for every in-process NPU model: weights
  are prepared at load, and the packed weights are kept on disk after a
  download.
- **Image defaults**: 512x512 with Q4 text encoders, 5 steps for
  Z-Image and 9 for MOSS-Image.
- **Official sampling defaults** for Glimmer, Inkling and Mistral 5 Nano.
- **Swift Qwen4-35B-A3B** model card and catalog entry; Qwen4-35B keeps
  thinking at low effort or above.

### Performance

- **Qwen3.5-4B**: output 16 -> 23.1 tok/s, first token 1.04 -> 0.86 s,
  four clients 19 -> 39.5 tok/s in total; ahead of FLM v1.0.16 in every
  measured case.
- **Qwen3.5-2B**: output 36 -> 51 tok/s; **Qwen3-VL-2B** 36 -> 51.5 tok/s.
- **Decode on the CPU in int8** on machines with more than 16 threads,
  which also take a share of each prompt; smaller machines decode on the
  NPU.
- **Speech**: Qwen3-ASR 1.18 -> 0.87 s for 11 s of speech; Qwen3-TTS RTF
  1.45 -> 0.45, and faster than real time on Krackan.
- **Vision towers** run on the shared matrix and attention cores, up to 11
  times faster on Krackan.
- **Embedding, reranking and D3-Decide** run on a shared encoder flow;
  D3 decisions are 1.5 to 2.6 times faster.
- **Image generation**: VAE decode on the NPU, long matrix rows on all 32
  cores; at the new defaults FLUX.2-klein takes about 11.6 s and Z-Image
  about 20 s. On Krackan FLUX.2-klein went from 27.0 to 13.9 s and
  Z-Image from 41 to 22.5 s.
- **GPU models**: faster prefill for Inkling, Muse Glimmer and Qwen, and
  drafts for sampled requests on Glimmer, Inkling and Mistral 5 Nano.

### Bug fixes

- 4-bit KV values are stored without rotation, and each model keeps the
  KV layout chosen at its load.
- Repeated TTS requests finish; stale rows of the NPU decode cache are
  cleared. Speech stays on the text.
- Wide Inkling prefill no longer overwrites loop-layer inputs.
- Sampled and constrained Qwen requests use DFlash2 again.
- NPU vision honours the request's thinking controls and reports
  truncation and token usage.
- Client disconnects are detected on Windows, and the server opts out of
  Windows background power throttling.

### Internal

- The image text encoder runs on the shared Qwen decoder; the separate
  engine is gone and images are byte-identical.
- DiT image, ASR and TTS engines share one pipeline each.
- Documentation holds current numbers and usage only. The experiment logs
  and old baselines were removed; commit `2213363a` still has them.
- Personal paths were removed from sources, tools and documents.

## v1.4.1 (2026-12-24) - Inkling tool-call restoration; Gemma4 thought-channel hardening

Patch release since v1.4.0.

### Bug fixes

- **Inkling tool calling restored**: the constraint vocabulary
  builder returned null, so every tool request silently degraded
  to unconstrained generation - the model narrated intent instead
  of invoking, garbled its invoke JSON at minimal reasoning
  effort, and `tool_choice:"required"` requests failed. The
  vocabulary is now built from the tokenizer per-token copy
  (Laguna pattern, ~23 ms at load); the native invoke grammar
  binds again at every effort level, buffered and streamed.
- **Streamed Inkling tool calls aborted mid-response**: the
  invoke garble-repair also ran on partial streaming parses,
  completing a bogus call from key literals that final
  validation then rejected. Repair is now gated on segment end;
  streams complete with a single valid tool call.
- **Gemma4 thought channels stripped on every content path**:
  thought-channel markers re-opened after the first reply leaked
  into content, reasoning and tool arguments; one shared channel
  normalizer now covers the buffered, streamed and dialect paths.
- **Windows HIP build fixes**: no `M_PI` dependency in the Gemma4
  vision encoder, and explicit `uint32` casts for flash-decode
  arguments so clang-cl accepts the NemoChonk kernels.

## v1.4.0 (2026-12-24) - Gemma4 vision/audio completion; prompt-cache, thinking-leak and image-TE hardening

Minor release since v1.3.4.

### New features

- **Gemma4 multimodal completion**: encoder-free vision projector
  with soft-token splice, the 26B SigLIP2 tower path (gemma4v), and
  native audio (gemma4ua raw-waveform frames; the gemma4a conformer
  tower for E2B/E4B with mel frontend, subsampling convs, chunked
  attention/RPE and light-conv modules). Path-only loads auto-attach
  the supported mmproj/MTP companions; catalog badges derive from
  the mmproj actually present (26B correctly claims no AUDIO).
- **Forced reasoning-envelope interface** for every dialect and NPU
  vision kind: unknown kinds fail loudly instead of leaking raw
  think markup into content.

### Bug fixes

- **Gemma4 session reuse served stale prefixes** after decode
  (empty replies): the zero-delta Sync shortcut now requires the
  state frontier to equal the ledger length, and runner
  invalidation resets the engine session so a previous image's KV
  cannot survive under identical soft-token ids.
- **Prompt cache actually engages for large prompts**: capture cap
  scaled to snapshot budget/16, WriteSnapshot copies compacted SWA
  rows from slot 0, restore rebases from payload origins, and the
  intermediate-checkpoint cap scales the same way (a 12K-token
  opencode prompt repeats at 0.3s vs 14.4s; q8 reuse via the
  2048-grid checkpoint).
- **MTP blocked-mirror fault on long q8 prompts**: the mirror
  dequantized from `origin+from` instead of compacted slot `from`,
  reading past the window-sized SWA allocation (GPU fault).
- **Thinking leaks, again**: structured generation honors the
  dialect envelope; legacy `/v1/completions` routes through the
  dialect split; the streaming filter no longer latches the
  Harmony parser on Gemma `<|channel|>` emissions (shape-based
  latch) and watches mid-content thought channels (repeated
  open/close loops and stray closers are swallowed, never prose);
  buffered Gemma splitting strips subsequent envelope pairs.
  SentencePiece detokenization replaces every U+2581 marker and
  decodes `<0xXX>` byte pieces.
- **Admin UI**: an HF `401 hf_auth_required` (gated repo without a
  server token) no longer pops the Web UI unlock overlay; the
  download modal now explains how to download manually into the
  model directory.
- **Catalog honesty**: files under `draft/` directories classify
  as drafts regardless of name; split-GGUF cards report expected/
  present shard counts and `actionable=false` when shards are
  missing instead of advertising an unloadable model.
- **`reasoning_effort: minimal`** on families whose native steps
  start at low now disables thinking instead of collapsing to
  brief-thinking (small Qwen3.5 models looped inside it forever).
- **NPU vision**: Qwen3-VL-2B / LFM3-VL-2B use the closed
  empty-think generation prompt (they previously answered inside
  a forced-open think block and produced empty completions).

### Performance

- **Image text encoders cache packed weights across requests**
  (TeDecodeConfig.cache_weights plumbed through; enabled on all
  three NPU image backends): warm `prompt_ms` drops roughly
  17s -> 0.4-1.2s per image.
- **MOSS**: SiTU activation and hidden-compaction threaded
  (256px 2-step 39.0s -> 23.4s); default steps lowered 50 -> 12
  after a quality ladder sweep (12 steps visually lossless vs the
  50-step reference at 512px; explicit `steps` still overrides).
- **Gemma4 decode/prefill**: Q6_K routed through the single-token
  GEMV kernel, 16-wave blocks for d512 flash-WMMA prefill
  (pp32k 672 -> 813 tok/s), row-chunk split-K decode for d512
  group-16 full layers (tg-after-32K ~0.5 -> 20.7 tok/s class),
  W8A8 prefill on by default.

### Documentation

- **Glimmer benchmarks refreshed** with the standard harness
  (`tools/bench/v2fast_bench.py`, 2026-12-24): prefill 498 tok/s
  @2K decaying to 314 @250K (completing through 250K), decode
  12.5 tok/s plain and 55-60 tok/s structured with DFlash2.
  Model card, card README and root README tables updated.

### Validation

- Full model-card harness (55 catalog entries: GPU
  chat/embed/rerank, NPU vision, sidecars) with per-model eject +
  RAM-return checks, prompt-cache repeat checks, vision/audio
  probes where claimed; opencode CLI tool ladder (disk/CPU queries
  through bash) for the configured gufo-provider models.
- DeepSeek-V4.1-Flash IQ1_M/IQ1_S/IQ2_XXS shards completed from
  a local archive and size-verified; all three refuse to load on
  the validation host (409 insufficient_memory; IQ1_S is ~1.9 GiB
  short of the estimator threshold) and are recorded as such.

## v1.3.4 (2026-12-23) - Glimmer speculative prefill stall fix; refreshed benchmark cards

Patch release since v1.3.3 (`5dbb65eb`). Deployed to production on Strix Halo
(port 8741) as `mbufo-v1.2.0-r18`.

### Bug fixes

- **Shared agent tool-call layer hardening**: unified parser dispatch
  (`TryParseSpecialGeneration`/`SelectToolDialect`) across constrained and
  unconstrained paths so a dialect cannot be wired into only one of them;
  added the `kHarmony` grammar format with the native commentary-channel
  instruction (the generic `<tool_call>` instruction made GPT-OSS stop
  after analysis with no call when many tools were listed); harmony calls
  naming undeclared tools are now rejected; tools-only requests on
  runners without a constraint vocabulary (Laguna, LFM3) degrade to
  parser-extracted native calls instead of failing with HTTP 400
  (declared `response_format` stays strict); LFM3 declares its native
  Qwen-style XML call format; Laguna renders prior assistant tool calls
  into multi-turn history.
- **GPT-OSS tool calls leaked as raw harmony markup**: the structured
  generation path never dispatched to the harmony parser, so commentary
  tool calls reached clients as plain text instead of structured
  `tool_calls`. Fixed (with generated call ids).
- **Mistral 5 Nano MTP never engaged above temperature 0**: the runner
  did not opt into constrained speculative decode, so the NVI gate routed
  every non-greedy request to single-token decode despite the draft
  backend supporting lossless sampled proposals. Prose/fibonacci at
  temp 0.4 now run at 48.8 / 65.1 tok/s (was plain-speed 36.7 / 36.6).
- **Glimmer speculative prefill stalled on long prompts** (64K spec-on did
  not finish within 600 s while plain took 137 s): prompt-snapshot captures
  on the request path copied the whole KV (+ prompt features) through
  pageable staging with a synchronous fence per chunk, at every prefill
  step boundary. Snapshot/restore copies, DFlash tap captures, and draft
  FuseRows uploads now stage through pinned slabs, and snapshot captures
  with payloads over 256 MiB are skipped on the request path (final
  prompt-cache retention for huge prompts is traded for bounded latency).
  After the fix, 64K spec-on prefill completes in 143 s (450 tok/s).
  Layer-major prefill is also enabled at full context (hidden-stream gate
  raised), and flash-attention prefill gained a split-KV path for long
  contexts (adaptive query tiles retained).

### Documentation

- Rewrote the Qwen4-35B-A3B, Qwen3.8 Flash-Next, Muse-Glimmer-1.5 and
  Inkling-2-Mini benchmark cards from fresh single-stream measurements
  (`tools/bench/v2fast_bench.py --phase all`, KV F16, speculative on,
  262144 context) in the Mistral card's format.
- Mistral 5 Nano multi-stream section re-measured (MXFP4_MOE, MTP on,
  KV F16, C1-C8): aggregate 64.8 -> 117.6 tok/s (1.81x), essentially
  unchanged from the KV-q8 pass. Single-stream numbers unchanged.
- README Benchmarks section replaced with the five-model tables
  (Qwen4-35B, Mistral 5 Nano, Muse Glimmer 1.5, Qwen3.8 Flash-Next,
  Inkling-2-Mini; speculative on, KV F16).

## v1.3.3 (2026-12-22) - Q8_0/Q5_1 routed experts take the WMMA path

Patch release since v1.3.2 (`a8db478`), confined to the Qwen4-Flash-Next executor routing gate. Deployed to production.

### Bug fixes

- **Q8_0 experts bypassed the WMMA routed GEMM**: `WmmaExperts` omitted `kQ8_0` (and `kQ5_1`) gate types, so Q8_0 models fell back to the MMQ grouped kernels with separate Swiglu/epilogue passes (~2150 tok/s prefill at 37K on Strix Halo). Both types are now admitted (the routed F16 kernel already implements them, and the gate-type mapping gains the missing arms): prefill 2265 -> 2858 tok/s with KV f16, on par with MXFP4_MOE (2868), and the MoE epilogue now defers into the fused HcCombineMoeF16 kernel.

### Validation (Strix Halo, Qwen4-35B-A3B, KV f16)

- PP 37.8K cold: Q8_0 2265 -> 2858 tok/s; MXFP4_MOE 2868 tok/s; UD-Q4_K_M (KV q8) 2781 tok/s.
- TG (MTP speculative): Q8_0 ~90 tok/s post-fix.
- rocprofv3 PP breakdown post-fix: RoutedF16GEMM 22.6%, WMMA causal attention 13.2%, DenseF16 GEMM ~21%, fused HcCombineMoeF16 8.2%.
- Standard bench (`tools/bench/v2fast_bench.py --phase all`, KV f16, 262K ctx, DFlash2): PP ladder 2809.9 (2K) / 2857.6 (32K) / 2674.0 (128K) / 2498.3 (250K) tok/s; TG prose 65.8 / fibonacci 113.5 / JSON 87.1 / code 137.8 / repetitive 71.4 tok/s.
- CI fixes so the tag passes check-pr (63/63): copy-path tool arms consume the envelope '>' via a shared entry wrapper (prose entries fall back to prose on deviating bytes, strict entries keep masking); DSML span derives its closing envelope from the actual opener tag; salvage paths no longer resurrect truncated, conflicting, or nested-literal calls; DeepSeek TC_SEPARATOR and partial-marker-as-prose handling restored.

## v1.3.2 (2026-12-22) - Cross-engine grammar prefix forcing, dialect salvage parsers

Patch release since v1.3.1 (`95b3846`), confined to the shared chat grammar/dialect/parser layer. Deployed to production.

### Bug fixes

- **Grammar prefix transition (Qwen/DeepSeek/JSON formats)**: prose automata now transition on the envelope prefix and the call arm consumes the closing bracket first, so malformed envelopes (pythonic kwargs, fused invoke names, replaced characters) are masked at generation instead of leaking as content. Extends the v1.3.1 ATEM/Gemma fix to the remaining formats.
- **Dialect opener widening**: qwen/gemma/deepseek/mistral/llama openers are prefixes, so malformed blocks still route to their parsers; every dispatch front-comparison uses the same prefix constants.
- **Parser salvage (Qwen/Mistral/Llama)**: lenient fallbacks convert pythonic kwargs, single-quoted JSON, and missing-tag variants into structured calls when they unambiguously name one known tool.
- **DeepSeek DSML lenient scan**: whitespace-tolerant invoke/parameter tags (spaced `<｜DSML｜ invoke ...>` variants) now convert to structured calls.
- **DeepSeek checkpoint common-prefix extension** (both runtimes): sync truncates the checkpoint to the longest valid prefix instead of resetting the session when the rendered continuation diverges from generated tokens.

## v1.3.1 (2026-12-22) - Glimmer prompt-cache corruption fix, tools speculative decoding, slow-prefill slicing

Patch release with one commit since v1.3.0 (`8e82fb494`), confined to the Muse Glimmer 1.5 runner/engine and the shared generation scheduler. Deployed to production as `mbufo-v1.2.0-r8`.

### Bug fixes

- **Glimmer prompt-cache restore leaked response header tokens** (`8e82fb494`): a fully restored prompt never reaches `Prefill`, so the recipient output translator (`glimmer_v15::OutputTranslator`) was never reset and inherited the previous request's stream state; the next response's `to=self<|message|>` header passed through verbatim and every answer on a reused lane started with it. `RestoreOrFork` now resets the translator. Reproduced with identical prompts against a warm-cache server (speculative on and off); snapshot KV/logits were verified identical -- the bug was output-stage state, not the snapshot.
- **Multi-turn prompts resynced in full every turn** (`engine.cpp`): speculative rounds dropped the Sync ledger (KV surgery cleared `synced_`, `TruncateTo` cleared it again, and the serial `Evaluate` path never maintained it), so on a retained lane the next turn's `Sync` saw an empty ledger and re-forwarded the entire ~10K prompt (~20-25 s TTFT despite a ~100% prompt-cache hit, `prefill_tps` < 1). All forward paths now maintain the ledger -- rebuild at speculative commit, append when valid, resize on truncate -- and `Sync` extends from the longest valid KV prefix when the ledger diverges from the rendered prompt partway (retained frontier snapshots carry model-generated tokens whose rendered form differs). Warm-turn TTFT at 10-13K tokens: ~24.5 s -> ~0.2 s.
- **Malformed tool-call envelopes leaked as plain text**: when the model emitted a call in pythonic form (`<atem:function_calls(command="...", timeout=...)>`) or with a fused/missing invoke tag, the strict atem parser rejected it and the block streamed as content with `finish=stop` (no structured `tool_calls`), intermittently depending on execution-path numerics. The atem dialect marker is now the `<atem:function_calls` prefix so such blocks reach the parser, which salvages pythonic kwargs (tool inferred from the unique parameter-set match) and malformed XML envelopes into structured calls.
- **Invoke-direct envelope salvage + namespaced invoke names**: blocks whose envelope close was lost or replaced (`<atem:function_calls\ufffd<atem:invoke name="shell.shell">`) now parse via the invoke-direct salvage path, and namespaced invoke names (`namespace.tool`) normalize to the registered tool. Verified end-to-end against production Glimmer: the connection task now yields a structured shell call whose execution result round-trips into the next turn.
- **Synced-ledger enforcement across engines**: Glimmer's token ledger is now an encapsulated `SyncedLedger` (no `clear()`; speculative rounds run under a Surgery guard that must Commit the forwarded tokens before scope exit). Gemma 4 rebuilds its ledger at MTP commit (previously cleared every round, forcing a full resync next turn) and its Sync extends from the longest valid prefix; Qwen and DeepSeek (both runtimes) Sync likewise extends from the common prefix instead of resetting when the rendered reply diverges from generated tokens. Gemma 4 speculative stop-token accounting also fixed (position counted the unpublished stop token, failing the commit checkpoint check with HTTP 500).
- **Bare-parameter envelope salvage**: invoke/parameter tags dropped entirely now parse by parameter-set inference.
- **Pending anchor forwarded at step-budget end** (`8e82fb494`): the speculative step forwarded the pending token whenever a round filled the per-step `max_tokens` budget, which is not request end; it now forwards only on an actual stop, with the session truncated to exactly the visible history (`Session::TruncateTo`) so prompt-cache snapshots cover the published tokens.

### New features

- **Glimmer speculative decoding for greedy `tools` requests** (`8e82fb494`): rounds run while the lazy tool grammar admits the full vocabulary, with a sampler-following selector applying the mask at any verify row where it closes; a restrictive position ends speculation for the rest of the request. Measured on Strix Halo (Glimmer Q4, tools, greedy): **12.7 -> 19.5-25.0 tok/s**, with identical tool name/arguments (plain-text continuations may diverge at near-tie tokens due to verify-batch numerics, as with any batched decode).
- **Draft priming from prompt-cache snapshots** (`8e82fb494`): snapshots now carry the prompt tap features (bf16) alongside KV, so a restored prefix primes the DFlash draft again instead of decoding plainly; a full-hit restore primes lazily at first decode (`Session::SyncedTokens`). Cache-hit requests now speculate at the cold rate (identical draft counts; ~44 tok/s vs ~13 tok/s plain on the reference prompt). Snapshots whose features do not cover the retained rows leave the draft unprimed rather than priming on gaps.
- **Slow-prefill slicing for lone requests** (`8e82fb494`, scheduler): models measured below 1000 tok/s prefill now step in ~3 s slices on multi-session servers so admission/cancellation is not blocked behind a single 12K-25K pass (a 10-token request once waited 11.5 s behind a Glimmer 6K prompt). Fast models are unaffected after the first bounded step learns the rate: Mistral 5 Nano prefill re-measured 2024 / 2121 / 2136 tok/s at 2K / 16K / 64K (vs 2040 / 2114 / 2147 in v1.3.0).

### Validation (Strix Halo, Glimmer Q4)

- Cold/warm x speculative on/off outputs identical; 4-concurrent and sequential cache-hit outputs match r7 (one section differs only by a batch-vs-serial greedy tie-break; both variants are r7 outputs).
- `tools/bench/verify_suite.py` (speculative on): OVERALL PASS -- semantic 3/3, tools-noop 3/3, tool ladder 12/12.

## v1.3.0 (2026-12-21) - Concurrent prefill, Glimmer 1.5 & Mistral 5 Nano vision/speculative, NPU prefix cache & rotated KV

Major release covering **57 commits** since the `v1.2.0` tag (`362f8074`), bringing multimodal vision and default speculative decoding to both **Muse Glimmer 1.5** and **Mistral 5 Nano**, all-engine concurrent prefill (`PrefillChunks`), unified **NPU prefix cache + shared sampling/JSON constraints + adaptive Hadamard-rotated KV quantization** with fused AVX-512 attention, and consolidated benchmark/documentation standards.

### Highlights

- **Muse Glimmer 1.5 30B**: GPU vision encoder on by default, DFlash2 auto-loading by default, two-stage top-k (`6.3 -> ~1 ms`), 8-row draft attention launches, joint DFlash2 verify across concurrent sessions (**4 clients `38.4 -> 51.7 tok/s`**), and prefill lifted **`460 -> 525-535 tok/s`**.
- **Mistral 5 Nano (95B-A7B Preview)**: renamed everywhere user-facing from NemoChonk-Nano, Pixtral GPU vision tower on by default (`mmproj-*.gguf`), MTP speculative decoding on by default (`~74 vs ~38 tok/s`) with snapshot/fork/prefix reuse, and `PrefillChunks`.
- **All-engine concurrent prefill (`multi-prefill` always on)**: unified `PrefillChunks` / `PrefillMany` / `TryStepMultiPrefill` across Glimmer, Mistral 5 Nano, Qwen, Llama, GPT-OSS, Gemma 4, Laguna, Inkling, and LFM3, plus short shared-prefix reuse (`min 64, slack 16`).
- **NPU foundation parity & KV quantization (`MBUFO_NPU_KV_CACHE_FORMAT`)**: HIP-free `Qwen3NpuSnapshot` (`MNPS` v1 + SHA-256) and `NpuPrefixCache` (LRU `ResourceLedger` + atomic `.mnps` disk cache), shared `sampling` + `json_constraint` + `reasoning.hpp` on `/v1/vision`, canonical shared Hadamard+sign rotation extracted into `blocked_kv_codec.hpp`, and fused AVX-512 CPU attention with pre-rotated Q and dual-accumulator V (zero per-token inverse FWHT).

### New features

#### GPU engines & serving
- **Muse Glimmer 1.5 vision** (`4fc35c62`): image input on by default (`mmproj-*.gguf` beside the model). GPU encoder (50-layer ViT with window/global attention, Q8_0 weights dequantised to F16, Lanczos preprocess in `core/image_resize`); `Session::SetInputRows` injects image features at placeholder positions and includes image features in prompt-cache identity (~1 s encode for 726 tokens). Encoder weights load lazily on the first image request (loading at startup faulted the last session on the 4th request; root cause open). Prefill merging (`PrefillChunks` / mixed batch) is skipped for lanes carrying images.
- **Mistral 5 Nano Pixtral vision** (`1c244847`): image input on by default via companion `mmproj-*.gguf` using a dedicated HIP encoder (WMMA flash attention, 30 layers, 2-D RoPE, 2x2 merge; ~1 s typical, ~5 s for 1540x1540 class). Features are cached per image so follow-up questions prefill only new text.
- **Architecture-based companion defaults** (`99fd4b5a`, `34c9fdf6`): `companion_defaults.hpp` auto-loads `dflash-*` drafts for Muse Glimmer 1.5 (`12.2 -> 37.9 tok/s` single stream) and `mtp-*.gguf` sidecars for Mistral 5 Nano (`~38 -> ~74 tok/s`); explicit `--speculative` / `speculative` / `draft_model_path` flags still take precedence.
- **Mistral 5 Nano prompt cache & MTP snapshot reuse** (`b33d5cb4`, `34c9fdf6`): session snapshot, fork, and prefix reuse enabled both standalone and under MTP (repeat/shared-prefix requests prefill only the tail, `1670 -> 8` tokens). `SharedCheckpointSlack` default tightened `16 -> 4`.
- **`/v1/models` vision capability** (`3937ec3f`): advertises image input whenever a loaded model has vision support.
- **Mistral 5 Nano naming alignment** (`f8875ec0`, `d34c64c7`, `0652385a`, `f2fb2e47`): renamed user-facing labels and docs from `NemoChonk-Nano` to **Mistral 5 Nano**; model folder moved from `docs/models/nemochonk-nano/` to `docs/models/mistral-5-nano/`.
- **Multi-prefill always on & short shared-prefix reuse** (`aad80a19`, `f4f97692`, `a7fd4ec3`, `bd374635`): concurrently admitted prompts prefill in one pass (`TextModelRunner::PrefillChunks`, `TextRunnerPool::Request::PrefillMany`, scheduler `TryStepMultiPrefill`; `MBUFO_MULTI_PREFILL=0` disables). Prefill steps expand to `max(--prefill-chunk, 2048)` while only prefills wait (`MBUFO_PEER_PREFILL_TOKENS` overrides). `SharedPrefixMinTokens` lowered `512 -> 64`, `SharedCheckpointSlack` `64 -> 16` (`MBUFO_SHARED_PREFIX_MIN` / `MBUFO_SHARED_CHECKPOINT_SLACK` override).
- **`PrefillChunks` engine coverage**:
  - `qwen` (`2c57e8a1`): merged cold prefill for chunks >= 512 rows (F16 KV); adds `PrefillMany` for joining at capture frontiers.
  - `gptoss` (`4532cc31`): `PrefillBatch` with per-session arithmetic identical to `Extend`; adds `prefill_chunks_at_frontier` capability (qwen only).
  - `nemochonk` / Mistral 5 Nano (`4a89d6f0`): per-lane `Prefill` in one call; first-token logprobs identical.
  - `llama` (`65d58a6c`): `LlamaSession::PrefillBatch` / `PrefillChunks`; greedy output unchanged.
  - `gemma4`, `laguna`, `inkling`, `lfm3` (`5b527ba1`, `8a5c41c9`): `PrefillLanesViaPrefill` (`MBUFO_NO_LANE_PREFILL=1` disables); LFM3 extension prefill runs in one pass reading rolling conv state (`3044`-token prompt `8.2 s -> 0.51 s`, identical output).
- **Catalog correction** (`41b22cbd`): `gpt-oss-20b` certified quant updated to `Q4_K_M` (`UD-Q4_K_XL` does not load).

#### NPU engines & cross-platform foundation
- **NPU prefix cache & state snapshots** (`482b12ad`): new HIP-free `npu_snapshot.hpp` (`MNPS` v1 + SHA-256 checksum, FP32 `gdn_state` / `gdn_conv` / `lfm_conv_state` / `last_hidden`) and `npu_prefix_cache.{hpp,cpp}` (`mbufo::cache::ResourceLedger` LRU eviction + atomic `.mnps` disk persistence wired to `--cache-disk` / `MBUFO_NPU_CACHE_DIR`). Two-tier caching in `NpuVisionService` (`image_prefix` skips ViT + image prefill; `full_prefix` skips ViT + 100% prefill). `CaptureSnapshot`, `RestoreSnapshot`, `PrefillAppend`, and `ContinuationDeclaration` added to `Qwen3NpuDecoder` and `VlmLanguageModel`.
- **Shared `sampling` + `json_constraint` + `reasoning.hpp` on `/v1/vision`** (`482b12ad`): wired through `HostLmHeadQ4::Logits()`, `Qwen3NpuDecoder::ComputeLogits()`, `VlmLanguageModel::GenerateWithOptions()`, and `NpuVisionService` while preserving the greedy `Argmax()` fast path. Pads `ConstraintVocabulary` to `vlm_lm->vocab()` (Qwen3.5 tokenizer `248,077` vs LM head `248,320`) and emits `<think>\n</think>\n` opener for JSON-constrained reasoning requests.
- **Shared adaptive Hadamard+sign KV rotation (`blocked_kv_codec.hpp`)** (`7f82475b`): extracted `KvRotSign` (`0xA5A5F0F3u`), `KvFwht32`, `KvForwardRotate32`, `KvInverseRotate32`, and `KvMaybeRotateBlock` (`mode=2`: `peak/RMS > 3.5`, negated f16 scale flag, zero extra metadata) from `blocked_kv.hip.cpp` so GPU and NPU share one canonical definition.
- **NPU blocked KV formats & fused AVX-512 attention** (`7f82475b`, `ac97114f`): `npu_snapshot.hpp` supports `f32` (default for exact parity), `q8_blocked`, `q8_rot`, `k8v4`, `k8v4_rot`, `q4_blocked`, and `q4_rot` via `MBUFO_NPU_KV_CACHE_FORMAT`, with `PoolFor` parallel pack/unpack and separate K/V `row_bytes` for `K8V4`. New `npu_blocked_kv_attn.hpp` provides zero-copy `BlockedKvCache` and fused AVX-512 attention (`DecodeHeadBlocked`, `PrefillAppendAttnBlocked`, `DecodeHeadWindowF32`, `PrefillAppendAttnF32`) using pre-rotated Q (`(1/32) * KvForwardRotate32(q)`) and dual V accumulators (zero per-token inverse FWHT). Fused `.xclbin` layers skip redundant runtime `blocked_kv_` writes while retaining compressed `.mnps` snapshots.
- **NPU engine guide & `gdn_1d` hardware diagnostics** (`25c9b030`, `5d2ddb9a`, `fe4ef1c9`): added `docs/NEW_NPU_ENGINE_GUIDE.md` with GPU<->NPU parity map; fixed duplicate `inline` and `extern "C"` tail in `gdn_1d_op.py`; documented Strix Halo persistent udev rule `99-amdxdna-no-runtime-pm.rules` and why `MBUFO_NPU_GDN_1DISP` stays OFF (deadlock is inside `hybrid_attn` on `gdn_1d -> hybrid.xclbin` switch).
- **Unit tests** (`482b12ad`, `7f82475b`): added `tests/core/npu_prefix_cache_test.cpp` covering Q8/K8V4/Q4 + adaptive rotation cosine, `DecodeHeadBlocked` / `PrefillAppendAttnBlocked` parity (`< 1e-4`), zero-copy import/export, `MNPS` integrity/compat rejection, `ResourceLedger` LRU + disk restart persistence, `ContinuationContract`, deterministic seeded sampling, and `JsonConstraint` masking.

### Performance

#### Strix Halo (`gfx1151`, greedy)
- **Muse Glimmer 1.5 prefill: `460 -> ~525-535 tok/s`** (`64a4fd42`, 3.7K & 9K prompts; target 550 not reached):
  - `DequantRowsF16Tiled` Q4_K kernel decodes scale/min once per 8-element chunk (`157 -> 215 GB/s`, bit-identical).
  - Reuses F16 activation copy across K/V, attention gate, and FFN up.
  - `SiluMul` / `SigmoidMul` write F16 GEMM operand directly (bit-identical); vectorized `F32ToF16`.
- **Muse Glimmer 1.5 DFlash2 decode & concurrency** (`c8a82c09`, `69a19414`, `91ca9b79`, `a11ef71d`, `ad83d560`):
  - Two-stage draft top-k (`6.3 -> ~1 ms/round`, identical selection) and up to 8 block rows per draft attention launch.
  - Short prompt (thinking on, DFlash2 both sides): **`148` vs llama.cpp `139 tok/s` (+6%)**; 4.7K prompt `52-54` tied; cold prefill **`520` vs `423 tok/s` (+23%)**.
  - Joint DFlash2 verify across concurrent sessions (2+ active lanes draft per lane and verify in one target pass, <= 32 rows total): **4 clients x 200 tokens `38.4 -> 51.7 tok/s`** vs llama.cpp `46.8-47.1` (1 client `27.8` vs `29.4`).
  - Int8 dp4a skinny-row Q4_K GEMV (`gemv_q8_multi.hip`, 2..4 rows) with merged QKV-gate and FFN gate/up launches (`~+5%` 4-client decode; `MBUFO_GLIMMER_Q8_MULTI=0` disables).
- **Concurrent prefill scaling**:
  - Glimmer 4 concurrent requests: `242 -> 355-380 tok/s`; short shared prefix `1.9 s -> 0.54 s`; single 184-token request `0.78 s -> 0.21 s`.
  - Mistral 5 Nano 4 concurrent long prompts: `1351-1440 -> 1679-1829 tok/s` (single-stream parity).
  - GPT-OSS 4 concurrent ~1K prompts: `2258-2319` vs single `2204-2274 tok/s`.
  - Qwen merged cold prefill: `2310-2440` vs serial `2203-2348 tok/s`.
  - Llama 4 short cold prompts: `890-990 -> 1077-1120 tok/s` (`1337-1567` with `LLAMA_PREFILL_CHUNK=2048`).
  - LFM3 continuation prefill (3044 tokens): **`8.2 s -> 0.51 s`** (bit-identical).

#### Krackan Point (Windows, NPU prefix cache & fused AVX-512 KV)
- **Prefix cache + zero-copy `PrefillAppendAttnF32` / direct `kv_` commit** (`chart.png`):
  - `qwen3.5-2b-npu` (`f32`): cold `20,282 ms` -> `full_prefix` **`4,713 ms`** (prior `5,828 ms`, **-19%**, overall **4.3x**), `image_prefix` **`2,796 ms`** (prior `3,984 ms`, **-30%**), `IDENTICAL`; `json_schema` `1,469 ms` exact `{"A": 28, "B": 83, "C": 15}`; disk hit across restart `6,375 ms`.
  - `qwen3.5-4b-npu` (`f32`): cold `47,735 ms` -> `full_prefix` **`10,545 ms`** (prior `12,094 ms`, **-13%**, overall **4.5x**), `image_prefix` **`7,087 ms`** (prior `8,500 ms`, **-17%**), `IDENTICAL`.
- **Adaptive Hadamard+sign rotated KV (`mode=2`) & fused AVX-512 attention**:
  - Outlier cosine (`peak/RMS >> 3.5`): `q8_blocked` `0.999927` -> `q8_rot` **`0.999994`** (12x less error); `k8v4` V `0.983365` -> `k8v4_rot` **`0.997966`** (8.2x less error, `4.92x` KV ratio); `q4_blocked` `0.984610` -> `q4_rot` **`0.998118`** (`7.11x` KV ratio).
  - AVX-512 microbench (`d=128`): `seq=4096` `f32` `119.9 us` -> `k8v4_rot` **`62.6 us` (1.91x)**, `q4_rot` **`77.2 us` (1.55x)**; `seq=16384` `f32` `903.4 us` -> `q8_blocked` **`450.8 us` (2.00x)**, `q8_rot` `605.7 us` (1.49x).
  - `lfm3-vl-2b-npu` (non-fused CPU attention + sliding-window): `f32` `62,917 / 60,676 / 26,325 ms` (`63.77 MiB`) -> **`q8_rot`** `19.44 MiB` (`3.28x`, **`IDENTICAL`** — fixes unrotated `q8_blocked` `DIFF@344`), **`k8v4_rot`** `h1=44,515 ms` (**-27%**), `h2=19,448 ms` (**-26%**), `15.66 MiB` (`4.07x`, **`IDENTICAL`**), **`q4_rot`** `c1=46,491 ms` (**-26%**), `h1=43,852 ms` (**-28%**), `11.89 MiB` (**`5.36x`**, **`IDENTICAL`**).

### Documentation, Benchmarks & CI
- **Standardized benchmarks** (`47a514e0`, `3a1745ac`, `b00d9519`, `e28419ba`, `62031c72`, `92008584`, `6d03ad31`): consolidated to two standard harnesses (`v2fast_bench` PP ladder to 250K + decode scenarios, and `fairness_probe` TTFT/ITL under prefill); README performance tables ordered newest-to-oldest with Glimmer 1.5 (plain + DFlash2) and Mistral 5 Nano rows across EN / TW / CN.
- **README & guides** (`4d53fa36`, `8ecd12ca`, `9e5d2210`, `163b58fb`, `ac97114f`): aligned `§1`–`§4` links across EN / TW / CN, split NPU multimodal LLM from pure VLM rows, documented NPU LLM/VLM KV quantization support in all three READMEs, added GPU `§2.10` interface map, and clarified `IWeightSource` is NPU-only.
- **CI & link fixes** (`c588bf0b`, `f7c4435e`): fixed 5 broken doc links (`check-docs.py` **PASSED: 159 files / 853+ links**), added `pkgsSys.libsndfile` to `staticAnalysisCheck` and `mkTestCheck` in `flake.nix`, and decoupled `formatCheck` from `prCheck` (kept as explicit `.#checks.<sys>.format`) until the deferred repo-wide formatting pass lands after concurrent engine branches merge.

### Known limitations & notes
- **Concurrent Glimmer DFlash2**: 2 of 4 test prompts are byte-identical to single-stream; the other 2 drift after ~500 chars due to different row counts in the batched verify pass.
- **NPU `MBUFO_NPU_GDN_1DISP`**: remains **OFF** (passing with `MBUFO_NPU_NO_HYBRID=1`, but regresses warm latency `+39–56%` without `hybrid.xclbin`).
- **NPU fused `.xclbin` device KV**: runtime `q4`/`k8v4` compressed KV currently applies to non-fused CPU-attention models (e.g., `LFM3-VL-2B`) and `.mnps` snapshots; in-kernel `.xclbin` device KV BO compression remains future kernel geometry work.
- **Formatting check**: `nix build .#checks.x86_64-linux.format` remains available as an explicit target; the repo-wide 577-file `clang-format` sweep is deferred until concurrent engine branches merge.
- **Glimmer prefill experiments not adopted**: alternate WMMA tile shapes (`128x128`, `128x256`, K-step 64, min 2 blocks/CU), mid-step LDS stores, fusing F32->F16 into GEMM B load, dual-stream dequant overlap, and 4096/8192 prefill chunks (all slower or flat vs the `256x128` tile at ~36 TFLOPS; see `docs/models/muse-glimmer-1.5/BENCHMARKS.md`).

## v1.2.0 (2026-12-21) - Mistral 5 Nano and Glimmer 1.5 engines, MTP/DFlash2 speculative decoding

### New features
- **Mistral 5 Nano (95B-A7B Preview) engine** (`feat(nemochonk)`): GPU engine built on the mbufo runner foundation (`HipTextModelRunner`, `TextModelRunner` NVI contract), no upstream-only code paths. 40 layers of hybrid GDN + MQA/indexer attention, 512 experts / 10 routed, tekken tokenizer, Mistral v15 chat template. Loads `MXFP4_MOE` and `UD-Q4_K_XL`, including the F16 mix weights and Q8_0 indexer projection of the MXFP4 file (widened on upload).
- **Mixed-batch scheduling for Mistral 5 Nano**: batched decode for 2..8 sessions (`batched-w2..w8` plans), layered prefill with yield points so decoders keep running during a long prompt, and the shared mixed prefill/decode capability flags.
- **Mistral 5 Nano MTP speculative decoding** (`--speculative mtp --mtp-model <sidecar> -d 5`): the Mistral 5 Nano MTP sidecar (nextn block) drives verification through the shared `SpeculativeVerifier`; greedy output is identical to plain decoding on the three tested prompts.
- **Mistral v15 tool calls** (`[TOOL_CALLS]name[ARGS]{json}`): new `ToolFormat::kMistral`, `MistralDialect`, a streaming-safe parser and the runner hook. Tool-call markers without a `<` are now found by `EarliestMarker`.
- **Muse Glimmer 1.5 30B**: chat template and sliding-window attention for the 1.5 line, IQ3_XXS / IQ3_S / IQ2_S weight support, DFlash2 draft binding (community `dflash-*` drafts), model card.
- **`docs/NEW_ENGINE_GUIDE.md`**: rules for adding an engine on the mbufo foundation.
- Catalog: `nemochonk-nano-95b-a7b` registered in `model_mapping.json` and the three model catalogs; Glimmer entry lists the new quants.

### Performance (Strix Halo gfx1151, greedy)
- **Mistral 5 Nano MXFP4_MOE**: prefill **1,600-2,100 tok/s** (512-8K prompts); decode 38 tok/s plain, **62-100 tok/s with MTP** (acceptance 56-87%); 4 concurrent clients **97 tok/s** aggregate (2.5x).
- **Glimmer 30B Q4_K_XL**: prefill **460-470 tok/s** (llama.cpp HIP: 439 at 2K, 388 at 8K); decode 12.8 tok/s plain (llama.cpp 14.1); with the `dflash-Q4_K_M` draft **30-66 tok/s** (median 50) on three prompts.
- **Glimmer joint decode pass** (`Session::DecodeBatchJoint`): batched sessions now share one weight read for QKV, FFN and the output head; 4 clients 13.1 -> 35.5 tok/s (llama.cpp 47.9).

### Bug fixes
- Tool calls written inside an unclosed reasoning block (ATEM and Mistral headers are self-identifying) were left in `reasoning_content`; they are now parsed as calls.
- `tools/bench/verify_suite.py` and `tool_ladder.py`: token budgets were too small for reasoning models (empty content with `finish=length`); raised to 768 / 1024.

### Verification
- `verify_suite.py` semantic, tools_noop and tool_ladder (0 / 2048 / 8192 tokens) pass on Mistral 5 Nano MXFP4_MOE with MTP (9/9 ladder) and on Glimmer Q4_K_XL, plain and with DFlash2 (ladder 9/9 and 6/6).
- Not covered: the numeric and bench suites (`mbufo bench` only supports the Qwen executor), vision/mmproj for Mistral 5 Nano, prefix-cache snapshots for Mistral 5 Nano, UD-Q4_K_XL under MTP, and the full `model-bench.py` harness (no llama.cpp reference exists for the `nemochonk` architecture).

### Known limitations
- Glimmer prefill target of 550 tok/s was **not reached** (460-470): 73% of prefill time is the tiled F16 WMMA GEMM at about 35 TFLOPS; a hipBLASLt A/B gave +1%. Per-chunk weight dequantization costs another 11% because prefix-cache boundaries split long prompts into 2,048-token passes.
- Glimmer with DFlash2: speculation applies to a lone stream; with two or more active requests the lanes fall back to plain joint batched decode (4 clients: 35.5 tok/s aggregate, up from 8 tok/s before the fix). Plain batched decode is still below llama.cpp (47.9 tok/s at 4 clients).
- Glimmer greedy output with DFlash2 diverges from plain decoding at near-tied logits in 2 of 3 prompts (batched verification numerics); not bit-identical.
- No split-K or flash-attention changes were made in this release: Glimmer already uses the shared WMMA flash prefill and Split-K decode readers, and Mistral 5 Nano keeps its own attention kernels.
- `mbufo.service` on Strix Halo still sets `LD_LIBRARY_PATH=/opt/rocm/lib`; the NPU node there is wedged and needs a driver reset.

## v1.1.0 (2026-12-17) - LFM3 speed pass, admin download worker, memory-bar truth fixes

### New features
- **Admin model downloads, card-driven** (`feat(admin)`): series picker shows the card name only; the second step offers certified quant tiers with whole-bundle downloads (model + mmproj/draft companions land in the card directory, no partial shard/fragment offers, no preselected groups, target-subdir field removed). Every model card is certified in `model_mapping.json` (ROCmFP4 joins the flash-next certified set). A built-in download worker replaces the external `hf` CLI dependency; `model_mapping.json` is found beside the exe and pasted HF links are normalized in the download dialog.
- **LFM3-VL-2B / Qwen3.5-4B model cards** (`feat(serve)`): HF links and native contexts (128K / 256K), mmproj sidecars attached, native-max context as the UI default, and official sampling presets (Qwen3.5 thinking 1.0/0.95/top_k 20, non-thinking 0.7/0.8 + presence 1.5; LFM3 temp 0.1, top_p 1.0, top_k 50, repeat 1.1). Dense Qwen3.5 and LFM3-VL mmproj auto-selection opened in the catalog gate.
- **Windows tray launcher** (`feat(windows)`): sunshine-style `mbufo-tray` with autostart toggle, first-run shortcuts, bison logo and English menu; `mbufo.ico` embedded via rc and tracked as a build dependency.

### Performance
- **LFM3 decode/prefill kernel pass** (profile-driven, ring by ring): WMMA flash attention for prefill and decode, 4-row gated narrow decode, multi-target QKV+gate narrow decode, fused Q/K norm+rope(+store), fused gated FFN, fused conv decode step, batched dual FFN GEMM, int2 vec_dot loads, branchless scale lookup. Two correctness bugs found and fixed along the way (grouped-attention broadcast NaN, fused-QK partner write-write race, token-slot drain). Detailed A/B records in `docs/baselines/post-v0.49.0/`.
- **Serve defaults**: `serve llm` is always registry-backed (single-model mode dropped); k8v4 KV default restored in UI/docs with the adaptive tail-loop sampling guard.

### Bug fixes
- **Admin reload SIGFPE (crash on Confirm & Reload)**: retained cache Sessions were destroyed after the backend released the Model, reading a freed config and dividing by a zero `full_attention_interval`. Retained caches are now cleared before any device-memory release (registry Remove, eject, reload, LRU eviction), with zero-guards in `SessionBytes`/`IsLinearLayer`/`SparseMaskWords` as defense in depth.
- **Memory bar System & KV segment vanished**: segments now use true residency (engine-reported device bytes; sidecar pid RSS from `/proc/<pid>/status`) instead of file-size/peak-RSS estimates that overstated totals and drove the residual negative; the residual is anchored on the OS-reported used total and always renders.
- **Total RAM always OS-detected**: Linux now reads total/available through the shared `platform::QueryHostMemory()` (/proc/meminfo + sysconf fallback) like Windows (GlobalMemoryStatusEx); the hardcoded 126976 MiB UI fallback and the never-emitted device-total fallback are gone — undetected totals display as unknown.
- Windows: narrow job args converted to wide with CP_ACP; curl via schannel (OS cert store); HF URLs accepted in the download dialog; version derived from `version.txt` for manual release builds; real memory values on Windows; lfm3 MinGW/clang-cl compile breaks fixed.
- Sampling: kQwen38 non-thinking defaults restored to presence_penalty 1.5 with temp 0.7 / top_p 0.95 (llama.cpp stability); harness loop guard removed, replaced by the serve-level adaptive guard.

### Verification
- Linux (Strix Halo gfx1151): reload E2E (load 32K -> chat -> reload 256K -> chat, process alive, context applied), memory-bar payloads against live `/proc` truth, catalog mmproj auto-selection for LFM3/Qwen3.5-4B, HF card links resolve.
- Windows (Kraken Point): per the merged v0.50.0/v0.51.0 lines and tray PR #10.


## v1.0.0 (2026-12-16) - unified release: Windows HIP/NPU port + perf line merge

### New features
- **LFM3-VL-2B GPU runtime** (`feat(lfm3)`): HIP GGUF text+vision engine with serve runner, HF-to-GGUF converter (text + mmproj); ships as BF16/F16 (~3527 pp / ~36 tg) or Q8_0 (~5214 pp / ~89 tg measured token-identical generation). Gated-conv prefill parallelized (+19% pp) and narrow Q8 prequant decode wired at all projection sites (+6-7% tg).
- **Qwen3.5-4B GPU vision**: encoder templatized for the 24L/1024 ViT alongside Qwen3.8 (mmproj BF16, 676 MB); verified chart reading and regression smoke on Qwen3.8-27B.
- **Fused llama.cpp tensor naming** (`attn_qkv_gate`, `ssm_beta_alpha`): binder slices fused rows, so current llama.cpp-converted Qwen3.5 files (incl. MTP `block_count=33`) load and generate correctly; row order verified against HF safetensors.
- **Inkling2 DFlash2 drafter port**: incoai 5-layer DFlash2 behind the existing DraftBlock contract (fc-mixed context injection, dynamic-conv layers, exact top-64 + codebook selector walk), verified against a Python dequant reference; serve acceptance at DSpark parity (~40-45%, coding 33.4 vs DSpark 36.3 tok/s, prose 37.1 vs 36.0). Catalogs/README presets corrected.
- **DS41 sidecar tools**: expert-tails packer and histogram generator ported to `tools/models/deepseek41flash/`; real histogram generated and deployed (histogram-only; tails measured net-negative on this host and are not enabled).
- **Windows HIP + NPU port** (merged from fork main v0.50.0/v0.51.0): `windows-hip` preset (GNU clang frontend; clang-cl path measured ~100x slower), `windows-npu` supported configuration, platform leaves (fs/pages/sockets), MSVC HIP compile across the tree, Kraken Point (gfx1152) verified end-to-end; Linux auto-detects Kraken and defaults HIP on.

### Bug fixes
- **F16 decode garble (Qwen family)**: `QuantWarpBlockDot` had no kF16 case - F16 weights fell into the sub-16 default and returned zero projections in decode while prefill (dequant+BLAS) stayed correct, so token 1 was right and everything after garbled. Central kF16 case + dense F32/BF16 cases + `qk==0` row-pointer guard in both quant_ops mirrors. Decode FFN scratch aliasing fixed (gate/up spans were aliased to the activation buffer, corrupting the F16 SwiGLU branch).
- MOSS-Image production launch: hybrid TE in the NPU decoder, parameterized VAE decoder, `MossDitNpu` Q8/Q4 quant modes, ImageJob API for all image backends; sidecar live in production config.
- DS41: whole-prefix VMM grant fixes the gfx1151 driver rejection of lone-segment `hipMemSetAccess`; interval/total log units were ms/token, not reads/token (labels corrected).

### Verification
- Linux (Strix Halo gfx1151) and Windows (Kraken Point): generation smokes pass (F16 coherent under bench, prompt and serve); see docs/baselines for detailed measurements.
- Windows (Kraken Point): per v0.50.0/v0.51.0 notes.


## v0.51.0 (2026-12-16) - Windows HIP builds, Kraken Linux HIP default, NPU vision smoke

### New features
- **Windows HIP backend** (`windows-hip` preset, `docs/WINDOWS_NPU_PORT.md`): one source tree now builds the HIP backend on Windows against an AMD TheRock dist in `HIP_PATH` for gfx1150 (Strix Point), gfx1151 (Strix Halo) and gfx1152 (Kraken Point; `MBUFO_HIP_ARCH` selects, CMake auto-detects the chip on non-Windows). The chainloaded toolchain in `cmake/toolchains/windows-therock.cmake` drives the dist clang in GNU driver mode (the hipcc path) for all languages — the clang-cl frontend's AMDGPU defaults ran the same kernels ~100x slower under the Windows driver. Verified on Kraken Point (860M, gfx1152): Qwen3.5-0.8B via `prompt`/`bench`/`serve llm` at pp128 ~2500 tok/s and tg ~72 tok/s, chat completions including tool calls.
- **Linux Kraken Point defaults HIP on**: auto-detection maps Kraken (incl. the Ryzen AI 7 350 ES OPN `100-000000713`) to HIP arch gfx1152 instead of forcing NPU-only; Windows still defaults to the supported `windows-npu` configuration.
- **Windows NPU vision/OCR/embedding verified end-to-end** (Kraken Point, via `/admin/load` + HTTP): PP-OCRv5 (`/v1/ocr`, exact text at 0.985+ confidence), InternVL2.5-1B (`/v1/vision`), SigLIP-Base image embeddings (768-d, `/v1/embeddings`), and EmbeddingGemma2 text embeddings over HIP.

### Bug fixes
- Windows path-B BO-table cap (6 entries per submission in the HRX MCDM ABI): deferred batches flush early, macro slots are clamped, and the 12-binding gemv4 kernels stay unloaded on Windows (decode falls back to the 3-binding q8_gemv kernels).
- `CpuSkinnyGemm` no longer uses OpenMP: clang-cl misaligned `__m512` stack slots in outlined target-attributed regions (`vmovaps` fault) on every host-conv call in MSVC builds; parallelization now goes through `ParallelForTasks`.
- Platform-aware defaults for the quant-kernel directory (`$MBUFO_NPU_QUANT_KERNELS`, then `C:/mnt/...` on Windows) and NPU vision model roots (`$MBUFO_VISION_MODELS_DIR` / `$MBUFO_VISION_GRAPHS_DIR`, `%USERPROFILE%` fallback); both Windows presets stage `libopenblas.dll` via `$MBUFO_OPENBLAS_DLL`.
- EmbeddingGemma2 HIP kernels are `extern "C"`: Windows `hipLaunchKernelGGL` symbol lookup disagrees with anonymous-namespace mangling across host/device passes.
- MSVC HIP compile fixes across the tree (POSIX guards and platform helpers for getpid/isatty, `VirtualAlloc` anonymous-host copies, `VirtualQuery`-guarded prefault, Winsock `ws2_32` linking, OpenSSL linkage for the DeepSeek-V4.1 target, field-wise `Iq2Tab` init so the Windows HIP linker accepts the __shared__ arrays).

### Verification
- Windows (Kraken Point): `windows-hip` full build links; LLM prompt/bench/serve correct; OCR/vision/embedding smokes above pass; MinGW `windows-npu` regression build green.
- Linux (Strix Halo): same model measures pp128 6919 tok/s / tg 212 tok/s for comparison.

## v0.50.0 (2026-12-16) - Windows NPU support: one tree for Linux + Windows

### New features
- **Windows x86-64 NPU-only builds** (`docs/WINDOWS_NPU_PORT.md`, Path B): the same HRX backend serves both OSes (Linux amdxdna via `libhrx.so.0`, Windows MCDM/KMT via `hrx.dll`). CMake auto-detects Strix Halo / Strix Point / Kraken Point from the host CPU string (`-DMBUFO_TARGET_CHIP=` overrides) and defaults HIP arch/on-off per chip/OS; presets `windows-npu`, `windows-npu-test` and `linux-npu` are driven by `FASTFLOW_SDK_DIR` / `VCPKG_ROOT`. `src/core/platform/fs_windows.cpp` and `pages_windows.cpp` added (adapted from upstream gufo, MIT); `MBUFO_PLATFORM_ONLY` builds just the leaves + smoke test. Dependencies via the new `vcpkg.json` manifest (ICU, curl+OpenSSL, PNG, JPEG, webp, libsndfile) on `x64-mingw-static`.
- **Whisper NPU serve verified on Windows** (Kraken Point): existing Strix-Halo-built kernel bundles load and dispatch unchanged; `serve whisper` transcribes jfk.wav correctly end to end (encoder on NPU, decoder on CPU/OpenBLAS).

### Bug fixes
- Whisper CPU decoder no longer calls through a null OpenBLAS function pointer when the library is absent (clean `failed_` error instead; latent on BLAS-less Linux hosts too).
- HIP-off full builds fixed: bench.cpp model includes/helpers, runners.hpp engine includes, `expert_stream::Store` forward declaration, unguarded `moe_contract.hpp` include in the serve backend — the cpu-test tree now links the full `mbufo` executable (pre-existing breakage on main).

### Verification
- Windows (Kraken Point): full tree builds and links (MinGW + vcpkg), platform smoke 17/17, Whisper end-to-end transcription correct, kernel bundles bit-exact on the add kernel probe.
- Linux (Strix Halo): HIP-off full build green, `gguf_reader_test` / `gguf_identity_test` / `platform_publish_test` / `platform_prefault_test` pass, HIP `mbufo_llm_cli` compile green.

## v0.49.0 (2026-12-16) - DS41 component cache, YuE2 + image job APIs, MOSS-Image NPU

### New features
- **DeepSeek V4.1 Flash now runs on the component cache** (`5ad49b793`): upstream continuation adapter ported to the fork tree, expert-cache claim sized against RAM with prompt-cache headroom, wide-prefill scratch management, and lookup statistics in both decode paths. Root-caused a gfx1151 driver rejection of per-segment `hipMemSetAccess` (grants now cover the whole mapped prefix), which had capped the expert cache at 0.36 GiB; warm AR measures 17.65 tok/s (ctx16384) vs upstream 18.48 on the same host class.
- **YuE2 music generation** (`8bd6b4d14`, `f8f41bf8d`): upstream YuE2-3B ported in-tree (MOT backbone, flow-matching acoustic stage, VAE vocoder) behind `serve audio-generation` (one-shot WAV/plan CLI, byte-stable for a seed) plus an HTTP job API (`POST /v1/audio/generations`, poll, WAV download with Range, cancel; queue 1, TTL artifacts, completed-job recovery). Unset sampling falls back to the loaded model defaults, so HTTP and CLI outputs are byte-identical for the same seed (sha256-verified).
- **Async image job API** (`1e6a9a045`): `POST /v1/images/jobs` queues generation on a worker thread for every image backend; `GET /v1/images/jobs/{id}` polls, `/content` downloads the PNG (Range supported), `DELETE` cancels. Artifacts persist under `--jobs-root` for `--jobs-ttl` seconds and survive restarts. `serve image` gains `--jobs-root`/`--jobs-ttl`.
- **MOSS-Image-SFT on the XDNA2 NPU** (`42dfded2e`): new `MossDitNpu` (42-layer joint DiT, shared AdaLN modulation, SiTU FFN, 4-axis RoPE, negative-branch layer-22 skip) and a Qwen3.5 hybrid text encoder in the shared NPU decoder (Gated DeltaNet host recurrence with NPU projections, partial rotary 0.25, per-head output gate, zero-centered RMSNorm). Quant modes `kQ8Bfp16` (default) and `kQ4Q4nx` (`MBUFO_MOSS_QUANT=q4`). FLUX.2-shaped VAE decoder channels are now read from `decoder_block_out_channels`. Verified layerwise against fp32 python references (TE cos ≥ 0.999, DiT blocks cos 1.0) and end to end at 512² (Q8/Q4) and 1024²/50 steps warm in 2845.6 s.
- **Scheduler/cache groundwork** (`76e3d7d85`, `857...`, `e9f9c6718`, `366b99945`, `6c152f825`, `65a2245d6`, `d529bdf44`): SPF prefill with aging, layered prefill yield beside decoders, demand-mapped session pages, shared checkpoint pages on restore, continuous-batching Qwen3-ASR live transcription (LocalAgreement-2), `cache_capture` for read-only prefix reuse, generated-token logprobs on chat/completions/responses, `/tokenize` + `/apply-template` + token details, 128 MiB default request body, and TTFT/throughput histograms on `/metrics`.

### Bug fixes
- DS41: split-shard EOF header handling, IQ1/IQ2 GGUF types, deferred-anchor speculative step acceptance, stale HIP error clearing (`dd015b817`, `0c3dbb46c`).
- Batched prefill gate unified and F16 KV strides fixed for dense models (`3e9ca1061`); demand-mapped KV pages now back the batched prefill path (`97be9fd1b`).
- `mbufo_core` HIP compiles at `-O3` without `-ffast-math` to preserve bit-exact RMSNorm (`04a11556e`, `0a1ab47a9`); disk-cache listing once at startup with orphan-only sweep (`7605ee1a7`); bind address-in-use reported fast (`858da125f`).
- Qwen3-ASR accepts FLAC/MP3/Ogg uploads via libsndfile (`6428bd39e`).

### Refactoring
- Cache identity keyed on GPU architecture; NPU vision stubbed for NPU-off builds so one binary serves both (`35f4640ee`).
- `--cache-ram-reserve-bytes` makes the cache ceiling an automatic budget (`bd58bb455`).

### Verification
- Long/warm greedy runs match AR hashes for DS41 (short, long-prose, warm-code); YuE2 HTTP vs CLI WAV sha256 identical; MOSS TE/DiT layerwise parity vs fp32 references and visual end-to-end checks in Q8 and Q4; existing `npu_core_test` / `npu_servable_contract_test` green after the VAE decoder parameterization. Production instance untouched throughout.

## v0.48.0 (2026-12-13) - k8v4 default KV, adaptive K/V rotation, output-freeze goldens

### New features
- **KV default is now k8v4** (8-bit keys + 4-bit values) from a single constant (`src/cli/serve/kv_defaults.hpp`) shared by the CLI, Admin API and admin_ops, replacing three drifted q4/q8 sites. At the same 832 B/position as k4v8, k8v4 measured better decode KL (0.120 vs 0.258 max) and argmax agreement (93.2% vs 90.5%) in `docs/KV-V4.md`; rotated-K4 quality remains unmeasured and the GPU matrix is pending. Loads that supply no KV value fall back to f16 only for f16-only architectures (laguna, deepseek4); explicitly supplied values are never rewritten.
- **Adaptive K4 rotation is the shipped code default**: unset `MBUFO_KV_Q4_ROT` now means adaptive (mode 2, peak/RMS > 3.5) instead of off, so a release without environment setup still rotates. The parser (`KvKeyRotateModeFor` in `core/compute/attention/kv_rotate_mode.hpp`) is shared by the Flash-Next executor and the mixed-batch gate; `0/off/false` disables, `1` rotates every block.
- **Adaptive rotation for 4-bit V blocks**: the Flash-Next blocked-KV writer mirrors the K-side Hadamard+sign transform on the 4-bit value grid with the same negated-scale flag; dequant and the scalar attention value path inverse-rotate, and the dispatcher refuses Split-K in rotated mode (its kernel never honored the flag). 8-bit values (k4v8) stay unrotated; other engines keep their previous behavior.

### Refactoring
- `openai_chat.cpp` (5,153 lines) split into request/generation/streaming/responses/anthropic TUs behind `chat_internal.hpp`; public API, SSE shapes and tool parsing unchanged (`openai_chat_test` green).
- **True multi-TU modularization (replaces include-segment splits)**:
  Flash-Next ROCm kernels (`kernels.hip.cpp` + 7 `.hip.hpp` segments) are now
  seven independent HIP translation units (`kernels_{norm,act,hc,gdn,attn,moe}`)
  behind `kernels_common.hpp`, and the NPU built-in ops are three TUs
  (device/host/norm) behind factory functions. Segments only reach each other
  through declared launchers in `kernels.hpp` — no more hidden cross-segment
  include-order dependencies (several were found and fixed in the process,
  including a Split-K path that ignored rotated KV blocks).
- Frozen-output baseline skeleton at `docs/baselines/v0.48.0/` (manifest with commit/toolchain/llama.cpp references and primary model sha256; GPU matrix explicitly pending).

### Verification
- CPU goldens: sampling defaults table, KV default + rotation mapping, repeated-history dedup behavior, Qwen chat-template effort snapshots; `openai_chat_test` regression green.
- Production (Qwen4-35B-A3B): k4v8 / k8v4 / q4 loads; each mode's greedy output matches that mode's own frozen baseline (the modes do not share one hash: k8v4 outputs differ by the known 4-bit-value grid effect), `[kv-rot] mode=2` in the journal, eject returns device memory to baseline.

## v0.47.0 (2026-12-13) - Per-model context/KV, eject release contract, full-matrix fixes

### New features and architecture
- **Per-model catalog from GGUF headers** (backend + Admin UI): each card now carries `architecture`, `native_context`, rope-scaling facts, `yarn_extension_supported` and `kv_cache_options` read from the file itself. YaRN is offered only where the runtime can extend (Flash-Next past its 262144 native); Qwen4-class native-1M models no longer mislabel 512K/1M as YaRN, and the ctx ladder is capped at each model's native (including non-power-of-two natives like 40960).
- **Compliant eject release contract**: new `core::engine::DeviceMemoryOwner` pure-virtual `ReleaseAllDeviceMemory()` on every engine model, pure-virtual `ReleaseAllDeviceMemory()` on `TextModelRunner`/`EmbeddingRunner`/`RerankRunner`, and pure-virtual `ReleaseDeviceMemory()` on `TextGenerationBackend`. A new engine or runner does not compile until it implements compliant release, so eject can no longer silently leak device residency. `InferenceBackend` forwards the call before dropping the runner; sidecar and in-process NPU paths keep their `Stop`/`Unload` semantics.
- **Cooperative load cancellation**: `POST /admin/load/cancel` plus a Cancel button in the loading banner; the cancel token is threaded through `InferenceBackend::load` and the laguna/glimmer upload paths (499 `load_cancelled`).
- **Explicit default semantics**: `is_default` now means an explicitly configured default (startup primary or `set_default`); the first-ready fallback is reported separately as `is_implicit_default`. Encoder left-cards synthesize their single execution slot instead of reporting `total_sessions=0`.

### Bug fixes
- **Gemma4 eject leak**: the weight arena in `UploadWeights` was allocated but never registered, and six `allocations.clear()` sites dropped live device buffers; session arenas were likewise never freed. All allocations are now registered, owned by the model, and freed on release (verified: repeated eject leaves `device_free` stable at ~122GiB instead of draining 5–14GiB per cycle).
- **HIP mempool retention**: backend construction now sets `releaseThreshold=0` for the whole lifetime so frees return blocks to the OS; destroying/recreating the default pool is avoided (it failed under live streams and leaked the old reservation each cycle).
- **DeepSeek V4 session creation**: `fill_f32_kernel` launches consistently failed with `hipErrorInvalidArgument`; state tensors are now filled via chunked staged `hipMemcpy`.
- **Laguna-S load stall**: the `total<=32GiB` gate skipped pinned registration for the 68GiB model, forcing slow pageable copies that made tail layers appear hung for minutes. Registration is now whole-region per shard, the Q6_K→Q8_0 convert launches in bounded chunks, and the mirror copy is chunked/async with cancel checks (full load ~25s). The compliant bartowski Q4_K_M quant (Q4_K/Q6_K throughout) replaces the official poolside file whose blk.40–47 routed experts are BF16; mapping links updated accordingly.
- **Qwen3-Reranker F16**: embedding/projection F16 weights now load and run on HIP (dequant-to-BF16 prefill route + dedicated F16 GEMV) instead of aborting on first rerank.
- **Admin catalog honesty**: `gptoss-LLAMAREF` (invalid GGUF magic) delisted; `npu_capable` single-sourced from the architecture gate and aligned with `model_mapping.json`; GPU device filter correctly flips unloaded dual-capable models to the GPU default.
- **D3 sidecar shadowing**: port-shared d3 tiers no longer shadow each other on eject/load.

### Verification
- Full Admin matrix (50 models × ALL/GPU/NPU = 150 cases, laguna-s included): eject-all precondition with device-free gate, left-card parameter fidelity (backend/ctx/kv/sessions/default), functional smoke, eject-release check. 150/150 PASS.
- Download probe: all 57 mapped HuggingFace repos start, progress, and cancel cleanly with no on-disk residue.

## v0.46.1 (2026-12-12) - NPU vision models, K4 key rotation, switch cleanup

### K4V4 KV cache with adaptive key rotation (kernel work by muse)
- **Adaptive Hadamard + sign rotation for 4-bit keys** in the GPU engine, with peak/RMS threshold detection so only blocks that need it are rotated. The inverse rotation runs inside the WMMA prefill kernel (fused into `load_k`, over a compact list of rotated blocks), and mixed-batch stays enabled under K4 rotation through a staging route.
- **`mbufo serve` now defaults the KV cache quantization to K4V4 (q4).**

### Tokenization and tools
- Exact-match memo wired into `EncodeRendered` (per-tokenizer cache), `TokenIdMemoCache` and `TokenIdPrefixCache` for prefix reuse in the Qwen flash-next text runner.
- Disk eviction policy simulation tool; experiment notes updated.

### NPU + CPU heterogeneous vision models
- **New engine pieces**: `PaddleGraphRunner` (graph.json + safetensors, NHWC, NPU flash attention for long sequences), `NpuPpOcr` (PP-OCRv5 det + rec), `VlmLanguageModel` on the Qwen3 NPU decoder (qkv bias, optional qk-norm, external M-RoPE tables, DeepStack injection, zero-padding to multiples of 256), host conv, export scripts and eval drivers.
- **Verified against transformers fp32 / Paddle** (details in `docs/models/`): SigLIP base and so400m retrieval identical to torch (so400m 132.5 s -> 80.9 s per 100 images with NPU attention); Qwen3-VL-2B 50/50 identical token streams; InternVL2.5-1B 39/50 identical streams with the same counting and choice scores; GOT-OCR2 8/10 pages identical, CER 8.98% vs 9.10%; PP-OCRv5 recognition CER 1.63% vs 1.49% (Paddle).
- Limits: InternVL is single 448 px tile only, greedy decoding only, GOT SAM attention and PP-OCR convolutions run on the host.
- New model cards: PP-OCRv5, SigLIP, InternVL2.5-1B, GOT-OCR2, Qwen3-VL-2B.

### Cleanup
- **Removed finished A/B probe switches**: `MBUFO_NPU_NO_DEFER` (and `MBUFO_NPU_DEFER`), `MBUFO_NPU_NO_DEV_KV`, `MBUFO_NPU_NO_OVL_ATTN`, `MBUFO_NPU_NO_OVL_PF`, `MBUFO_NPU_NO_GEMM_PIPE`, `MBUFO_NPU_NO_LONGK`, `MBUFO_NPU_NO_GEMV_MERGE`. The optimized paths they guarded are the only paths now. Still available: `NO_OVERLAY`, the GEMV family (`NO_GEMV`, `NO_GEMV4`, `NO_GEMV_KSCALE`, `NO_GEMV_ADAPT`) and `NO_WIDE_NEW`, which are still being tuned. Checked with `npu_builtin_ops_test`, `npu_thinker_decode_test`, `npu_conv2d_test`, `npu_device_gemm_test`, `npu_engine_contract_test`.

## v0.46.0 (2026-12-11) - NPU + CPU heterogeneous compute

Headline: MBufo now runs each model component on whichever of the XDNA2 NPU or the CPU is faster, instead of forcing everything onto one. The NPU keeps what it wins (encoders, prefill, long inputs, big GEMMs) and the CPU takes what it wins (single-token decode GEMVs, short inputs, vocoder), chosen by measurement. Includes everything that was in the untagged v0.45.11 (`reasoning_options` on `/v1/models`, below).

### NPU + CPU heterogeneous placement (Stages 56-66, 2026-12-11)
- **Placement by measurement** (Stage 66): `CpuPackScope` packs single components host-only, so only the parts where the CPU is faster move off the NPU. **Whisper decoder** now defaults to the CPU (jfk request 1.90 s -> 1.72 s, same transcript; `MBUFO_WHISPER_DECODER=npu` reverts). **TTS talker / predictor / vocoder** default to the CPU (70 frames 11.1-11.9 s -> 8.6-9.4 s; speaker encoder, ICL speech encoder and text projection stay on the NPU; `MBUFO_TTS_ALL_NPU=1` reverts). Qwen3 decoder weights are packed lazily, so the decoder remembers the scope chosen at `Open`.
- **Embedding length router**: bge-m3, Qwen3-Embedding and EmbeddingGemma 2 keep a host-fp32 twin of the graph for short inputs (<=12 / 24 / 128 tokens run on the CPU, longer on the NPU; measured crossovers in docs). `MBUFO_EMB_CPU_MAX_TOKENS=<n>` overrides, `0` disables. New `npu_graph_models_test emb-route` measures the crossover.
- **Q8 GEMV**: K-extended GEMV (K = 1024/2048/4096 in one xclbin) with an adaptive K split per N block count: ASR request -8.5%, `lm_head` 11.0 -> 9.6 ms/step, TTS -2.5%, identical transcripts. `MBUFO_NPU_GEMV_TRACE=1` prints per-shape GEMV time; `MBUFO_NPU_NO_GEMV_KSCALE=1` / `MBUFO_NPU_NO_GEMV_ADAPT=1` disable.
- **Host paths**: AVX-512 attention / RoPE / SiLU for the Qwen3 thinker (ASR 7.8 s -> 4.9 s), blocked AVX-512 SWA attention for EmbeddingGemma 2, shared host op library (L2 norm, GroupNorm, depthwise conv1d, gated RMSNorm, adaLN, GeGLU, Snake), VAE decodes with exact host fp32 GEMM by default (`MBUFO_VAE_NPU=1` for the NPU), wide Q4 GEMM kernels, opt-in macro instruction streams, `MBUFO_ASR_PROF` / `MBUFO_WHISPER_PROF` / `MBUFO_TTS_PROF` timers.

### Admin console and serve fixes
- **Admin: HuggingFace model download UI restored** (browse repo files, background `hf download` jobs, cancel, progress), with a searchable keyword-filtered repo dropdown instead of the native datalist; full-repo downloads go through the Browse bundle group.
- **Serve: collapse consecutive repeated chat history units** so a run of identical tool call + result no longer acts as a pattern a non-thinking model keeps continuing (observed in production: one bash call repeated 2134 times). Only consecutive repeats collapse, system/developer turns and image messages never do; `MBUFO_DEDUP_REPEATED_HISTORY=0` disables. Follow-up fixes close dedup escapes; tests added.
- **Serve: fix thinking leaking into the reply on streams whose first token is a bare `<`.** The streaming filter latched Harmony mode on any prefix of `<|channel|>`, so the start of `<think>` sent the whole stream through the Harmony parser (leaked thinking, dropped tail). Only a full `<|channel|>` selects Harmony now; fixes `openai_chat_test` "interruption within a thinking tag preserves the admitted phase".
- **Model mapping**: `d3-decide`, `whisper-v3-turbo` and `inkling-2-mini` point at public Hugging Face download sources.
- **Docs**: new agent client configuration guide (`docs/AGENT_CLIENTS.md`).

### All-NPU serving on XDNA2 (2026-12-10)

Our own NPU engine (no flm / no GPU in the serving path) now serves speech and image models through the normal HTTP routes. NPU models are never autostarted: pick and load them from the `/admin` console.

### NPU models served over HTTP (own engine)
- **Whisper-V3-Turbo** (`mbufo serve whisper`, `whisper-turbo-npu` sidecar): encoder and decoder GEMMs on the NPU. Fixed a repeated-word bug (language detection left a stale self-attention KV entry; `Decode()` now clears it). Verified against whisper.cpp teacher-forced (35/35 next-token agreement).
- **Qwen3-ASR 1.7B** (`MBUFO_ASR_BACKEND=npu`, `qwen3-asr-1.7b-npu`): audio tower + 28-layer thinker + full-vocab LM head on the NPU (Q8 only; Q4 is banned, cos 0.968).
- **Qwen3-TTS 1.7B Base** (`MBUFO_TTS_BACKEND=npu`, `qwen3-tts-1.7b-npu`): talker, code predictor, vocoder, **speech-tokenizer encoder (ICL) and ECAPA-TDNN speaker encoder** all on the NPU; `voice_clone_mode=icl` supported (needs `reference_text`). No HIP encoder remains in the NPU TTS path.
- **Z-Image-Turbo / FLUX.2-klein-4B** (`z-image-turbo-npu`, `flux2-klein-4b-npu`): image backend abstraction (gpu/npu) on `/v1/images/generations`; DiT, text encoder and VAE on the NPU (Q8 only).

### Admin console
- NPU variants appear as loadable sidecar cards; loading spawns the sidecar, ejecting terminates it and releases all memory. No ROCm dtype options on NPU cards.
- New **Routes** button on every loaded card (GPU, LLM, NPU, sidecar): lists the endpoint URLs with copy-URL / copy-curl and an editable base URL.
- Strict id routing: an exact sidecar id (e.g. `z-image-turbo-npu`) only reaches that sidecar (503 if it is not loaded); a family name routes to the same family, so a `z-image-turbo` request no longer lands on the NPU build by accident.

### NPU kernels / engine
- Small-M (GEMV) Q8 kernel and 4-block variant with the block count as a runtime parameter: M<=16 GEMMs 1.6-1.9x faster per decode token, no padding for 1-3 block GEMMs.
- D3 host speed-up (conv1d, attention), EmbeddingGemma 2 host speed-up and all-NPU default (dedicated Q8 runtime below 400 tokens, op graph above).

### Measured (NPU vs CPU is the yardstick; GPU is not compared)
- Whisper decoder ~15 ms/token vs CPU 7.4 ms/token, Qwen3-ASR thinker ~180 ms/token, TTS talker+predictor ~315 ms/frame: all three remain **NPU experiments** (bound by the ~0.09 ms per 1024-block dispatch floor), but run entirely on the NPU. Encoders / embedding / rerank models are the NPU wins (see README NPU table).
- TTS speaker encoder: NPU 118 ms vs HIP 137 ms (cos 0.9999); ICL speech encoder 1.5 s for 11 s audio.
- Known limits: cloned-voice similarity not auditioned; production `mbufo.service` needs the new binary and a restart to expose these routes.

## v0.45.11 (2026-12-10)

### models.dev-shaped `reasoning_options` on `/v1/models`
- **Add `ReasoningOptionsJson()` (`src/core/reasoning.hpp`)**: derives a models.dev-standard `reasoning_options` array from the same per-family `ReasoningCapability`, so OpenAI-compatible clients that read models.dev can expand their effort menu without a per-provider table:
  - effort-capable families: `[{"type":"effort","values":[...]}, {"type":"budget_tokens","min":1,"max":...}]` — `none` prepended when `can_disable`, `max` null when unbounded.
  - toggle-only families (native, no effort selection): `[{"type":"toggle"}]`.
- **Wire into both `/v1/models` builders (`src/cli/serve/http_server.cpp`)**: single-backend `ListModels` and multi-model `RegistryModels` now emit `reasoning` (rich native shape, unchanged) **and** `reasoning_options` (models.dev shape), covering all 32 registry models via `CapabilityForFamily`.

## v0.45.10 (2026-12-10)

### Qwen4-35B-A3B MXFP4 Fused Gate+Up MMVQ Default-ON
- **Enable MXFP4 fused gate+up MMVQ by default**  (`MBUFO_MOE_FUSED_GATE_UP`): removes one Swiglu launch per expert group, bit-exact against legacy pair+Swiglu path.
  - Verified: harness tokens=1..8 bit-exact, release 91/91, validate-prefill 128 identical, greedy hash match, tool_ladder 18/18, clean tg128 67.70→69.57 (+2.8%), pp2048 neutral.
  - Rollback: set `MBUFO_MOE_FUSED_GATE_UP=0` to restore legacy pair+Swiglu bit-identically.

## v0.45.9 (2026-12-07)

### Qwen4-35B-A3B Docs & Recommended Quantization Update
- **Restore `UD-Q4_K_M` as recommended quantization** in `model_mapping.json`, `README*.md`, and `docs/models/qwen4-35b-a3b/README.md`, and remove experimental label from `UD-Q4_K_XL`.
- **Update `MXFP4_MOE` benchmarks** in `docs/models/qwen4-35b-a3b/BENCHMARKS.md` with post-`qwen4`-tokenizer-fix (`v0.45.9`) results.

### Qwen4-35B-A3B (`qwen4`) Tokenizer Pre-Split & `ignore_merges` Fix
- **Recognize `tokenizer.ggml.pre == "qwen4"` in `QwenTokenizer` (`src/models/qwen/tokenizer.hpp`, `src/models/qwen/tokenizer.cpp`)**:
  - Map `"qwen4"` to `PreTokenizer::kQwen35` and enable `ignore_merges_ = true` (matching upstream `llama.cpp` `LLAMA_VOCAB_PRE_TYPE_QWEN35` + `ignore_merges = true`), resolving the fallback to `PreTokenizer::kNone` that previously bypassed pre-tokenization and merged multi-digit numbers, whitespace/newlines, and paths into out-of-distribution tokens.
  - Verified exact 1:1 token count match against `llama-latest` on an 83K-token OpenCode conversation (`83331 == 83331`) and restored `5/5` `.config` path accuracy on `r685` (`temp=0.4, top_p=0.8`).

## v0.45.8 (2026-12-07)

### Model-Family Default Sampling Presets (`src/core/text_sampling_defaults.hpp`)
- **`kQwen38` (`Qwen4-35B-A3B` `UD-Q4_K_XL` & `UD-Q4_K_M` + `Qwen3.8-Flash-Next`)**:
  - Added `repeat_penalty = 1.05F` default when `temperature > 0.0F` (preserving `temp=0` deterministic greedy paths and explicit `repeat_penalty` client overrides), alongside `top_k = 20`, `min_p = 0.0F`, thinking (`temp = 1.0F, top_p = 0.95F`), and non-thinking (`temp = 0.7F, top_p = 0.8F, presence_penalty = 1.5F`).
- **`kGemma4` & `kGptOss` presets**:
  - `gemma4`: `temp = 1.0F, top_p = 0.95F, top_k = 64, min_p = 0.0F, repeat_penalty = 1.0F`.
  - `gpt-oss`: `temp = 1.0F, top_p = 1.0F, top_k = 0, min_p = 0.0F, repeat_penalty = 1.0F`.

## v0.45.7 (2026-12-07)

### Qwen4-35B-A3B (`qwen4exp`) Chat Template Alignment & Long-Context Tool Stability
- **Fix Qwen4 (`qwen4_reasoning`) chat template divergence from official GGUF Jinja template (`src/models/qwen/chat_template.cpp`)**:
  - Emit leading `<|im_start|>system\nReasoning effort is set to {off|low|high|xhigh}.` + Qwen4 `# Tools` block (without the legacy `<IMPORTANT>` natural-language pre-call reasoning hint that caused leaked prose/hallucinations at 60K with `--think off`), keeping client `system`/`developer` messages as separate system blocks.
  - Render `tool` role messages as `<|im_start|>tool\n...\n<|im_end|>\n` instead of Qwen3.8's `<|im_start|>user\n<tool_response>...</tool_response>`, and remove extra `\n\n` / `\n` separators around `assistant` `tool_calls`.
  - Verified on `Qwen4-35B-A3B-UD-Q4_K_XL` (`:8741`, MTP): 60K greedy `trial=0,2,8` now matches `llama.cpp` (`content=None`, clean `read_step('a.txt')`), 60K `think_off` (`temp=0.4, pp=0`) improved from `9/10` to **`10/10 PASS`**, and 60K multi-turn tool loop (`a.txt -> NOT_FOUND -> b.txt -> 42719`) passes cleanly.
- **Verification suite (`tools/bench/verify_suite.py`)**:
  - Added `tool_loop` suite (60K multi-turn tool-call loop + sampled stability check, configurable via `--loop-ctx-reps` / `--loop-trials`).
## v0.45.6 (2026-12-06)

### Qwen4-35B-A3B: speculative decoding under concurrency (`UD-Q4_K_M`, Q8 KV)
- **MTP draft policy calibrated for C2..C8.** The cost table behind the draft-length controller was measured on
  Flash-Next (2026-09-20): it priced one draft at 1.55x a plain step at C8, on Qwen4 it is 1.8x (1.4x at C2), so
  sampled requests (which use the per-session controller and that static table) speculated where it lost, and
  stalled 16 tokens after every doubtful acceptance estimate where it won. Per-draft acceptance was never the
  problem (prose 53-62 %, code 71-85 % at every C); the draft count per token was. Added a Qwen4 cost profile
  (selected by hidden size 2048; Flash-Next's table is unchanged) and an occupancy-dependent backoff window
  and break-even bias (<= 4 requests: 2 tokens / 0.90; >= 6: 64 tokens / 1.0). Total tok/s before -> after:
  prose C2 95.5 -> 104.4, C3 111.1 -> 117.8, C6 139.5 -> 145.6, C8 141.6 -> 156.4; code C2 112.6 -> 116.1,
  C3 133.3 -> 138.4, C6 147.9 -> 153.1, C8 161.7 -> 167.7. Calibration knobs: `MBUFO_MTP_FORCE_WIDTH`,
  `MBUFO_MTP_RETRY`, `MBUFO_MTP_BIAS`.
- **DFlash2 no longer collapses with concurrency.** At a fixed width its acceptance fell with the occupancy
  (code, six drafts: 47 % at C1, 32 % at C2, 17 % at C4; two sessions with the same prompt show the same drop):
  the drafter conditions on the verify pass's hidden features, which are only faithful for one session on the
  C1-exact routes. Splitting the verify rows into groups of at most 8 gave 41-45 % back but nothing beat plain
  decoding by more than 5 %, so a cohort of two or more sessions now decodes plainly and skips the drafter
  (`MBUFO_D2_ROW_BUDGET=N` shares N rows per cohort, 0 = no limit; `MBUFO_D2_FORCE_WIDTH` and
  `MBUFO_D2_SERIAL_PROPOSE` are calibration switches). Prose total tok/s at C2 / C4 / C8: 80 / 86 / 100 -> 91 /
  129 / 164, equal to AR; a single stream keeps DFlash2 (prose 79, code 79 against 63 for AR). The root cause in
  the batched verify path is not fixed.
- `docs/models/qwen4-35b-a3b/BENCHMARKS.md`: concurrency table rewritten (AR, MTP and DFlash2 before / now, prose
  and code, Q8 KV, driver `tools/bench/mtp_conc.py`); the previous table was F16 KV, one prompt, 128 tokens.
- Not covered: long contexts (cost rows beyond 4K scale by an assumed +1..4 %), greedy-output bit comparison with
  the previous policy.

## v0.45.5 (2026-12-06)

### Qwen4-35B-A3B (`qwen38_flash_next`) Correctness & Performance
- **Fix `Q4_0` MoE prefill corruption & quantization bias (`UD-Q4_K_M`)**:
  - Removed `GgmlType::kQ4_0` from `paired_gate_type` / `RoutedGatedF16Gemm` (`kPair=true`) in `executor.cpp`, which previously left `own_scale` uninitialized and mis-decoded `Q4_0` nibbles on layers 0-7 (`IQ4_XS` converted to `Q4_0`); unpaired `Q5_K` down projections now use `down_tile_rows = 48` with matching `gate_tile_rows`.
  - Fixed double-rounding bias in `CopyConvertedQ4_0` (`device_model.cpp`: `std::lround(x * id + 8.5F)` -> `static_cast<int>(x * id + 8.5F)`).
  - `UD-Q4_K_M` now passes `tool_ladder.py` (`0..32K`) **15/15** (AR, DFlash2, and live `:8741` MTP + Q4 KV) and `--validate-prefill 128` (`cosine=0.99`, `rmse=0.50`), alongside `UD-Q4_K_XL` (**15/15**).
  - Post-fix `UD-Q4_K_M` DFlash2 decode (F16 KV): prose **81.0**, fibonacci **105.0**, JSON **110.0**, greedy code **103.8**, repetitive **218.5** tok/s (`0.989` acceptance).
- **Prefill & DFlash2 throughput**:
  - Added `Q6_K` WMMA routed MoE, wired `F16`/`BF16` dense WMMA, and reduced `HcCombine` VGPR pressure (3,290 tok/s `pp2048` on `UD-Q4_K_M`, 3,234 tok/s on `UD-Q4_K_XL` in `mbufo bench`; HTTP 2K-250K ladders 3,074 -> 2,599 tok/s).
  - Ported DFlash2 speculative decoding (`--speculative dflash2 --dflash-model`) for `Qwen4-35B-A3B`.
- **Fix DFlash2 high-concurrency GPU page fault (`C>=4`)**:
  - Clamped `bi == 0x7fffffff` fallback in `k_top16_of_list` and added `n_vocab` bounds guard in `DequantRows256` / `k_dequant256` (`dflash2.hip`, `dflash2.cpp`), preventing `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` under multi-stream DFlash2 (`C=4..8`).
  - Added DFlash2 `C1..C8` concurrency (`UD-Q4_K_M`: `72.0 -> 129.4` tok/s; `UD-Q4_K_XL`: `68.6 -> 121.1` tok/s) and generic `tools/bench/verify_suite.py` (5-in-1 numeric, semantic, tools no-op, tool ladder, and configurable PP ladder + concurrency).
- **Benchmarks & Docs**:
  - Added `C1..C8` HTTP concurrency benchmarks (`UD-Q4_K_M`, AR, Q8 KV, `--sessions 8`: wall **59.6 -> 142.2 tok/s** from C=1 to C=8; server decode avg **64.7 -> 22.9 tok/s** per session).
  - Refreshed `README.md`, `README.zh-Hant.md`, `README.zh-CN.md`, and `docs/models/qwen4-35b-a3b/BENCHMARKS.md` with Qwen4 single-stream, llama.cpp comparison, and concurrency tables.

## v0.45.4 (2026-12-05)

### MTP for sampled and penalised requests (Flash-Next / Qwen4)
- `QwenFlashNextTextRunner` now declares `SupportsConstrainedSpeculative()`. The engine already verifies drafts against the full sampler, but the decode gate sent every non-greedy-unmodified request to single-token decode, so Qwen's non-thinking defaults (temperature 0.7, presence penalty 1.5) never used MTP. Measured on Qwen4-35B-A3B Q4_K_M, `temperature 0` + presence penalty 1.5: 35.5 / 61.8 / 63.7 tok/s (AR) against 86.0 / 63.8 / 78.7 tok/s (MTP).

### Docs
- Qwen4-35B-A3B model pages, prefill/decode comparison with llama.cpp (AR and MTP), refreshed Inkling throughput, zh family count (21), `docs/PUBLIC_CLAIMS.md`.
- Internal NPU/Halogen handoff notes are no longer tracked.

## v0.45.3 (2026-12-05)

### Release
- Release alignment on top of v0.45.2; no functional changes.

## v0.45.2 (2026-12-05)

### Admin UI: Thinking Controls
- The model reload dialog gains a Thinking / Reasoning section showing each loaded model's capability contract (support level, always-on flag, native effort steps) alongside its effective defaults.
- Enabled, Effort, and Budget tokens can be applied live per model without reloading; reloading a model resets them to the server default. Switching off is refused on always-think families.

## v0.45.1 (2026-12-05)

### NPU Engine
- Qwen3-ASR audio tower running on the NPU (stem convolutions through 24 pre-LN layers and projection), plus an opt-in NPU audio encoder path (`MBUFO_ASR_ENCODER=npu`) with host-fp32 parity (cosine 0.998-0.9995).
- Pipelined host/NPU overlap in the generic quantized GEMM (double-buffered; +9-12% wall time at M>=1024 with bit-identical results; disable with `MBUFO_NPU_NO_GEMM_PIPE=1`).
- Qwen3-4B text encoder on the engine; multithreaded EmbeddingGemma2 host path with device-path analysis.
- VAE decoder fully on NPU convolutions; 2D convolution via im2col GEMM; SwiGLU and attention overlay kernel variants; device-side KV append and wide-N LM head.
- New tests: NPU ASR encoder parity, strided conv2d, op-graph models, VAE decode.

### Inference Performance (Qwen4-35B-A3B)
- Cached RmsNorm kernels and Q4_0/Q4_1/Q5_1 decode copy paths; generalized mixing with WMMA experts.
- Refreshed 2K-context AR benchmarks in README.

### Chat Template and Capability Fixes
- Llama: interleaved RoPE pairs, no duplicate BOS in rendered prompts.
- DeepSeek: runner advertises snapshot and fork capabilities.
- Laguna/GPT-OSS: reasoning and tool-call parsing fixes, Harmony channel parsing in streams.

## v0.45.0 (2026-12-05)

### Reasoning Capability Contract (`src/core/reasoning.hpp`, serve)
- **Every model family declares a machine-readable thinking contract** (`ReasoningCapability`): support level (`native`/`unknown`/`none`), off switch, effort steps, budget enforcement, defaults, ceiling.
- **Compile-time enforcement**: `TextModelRunner::reasoning_capability()` is pure virtual (implemented by all nine runners: Qwen, DeepSeek, FlashNext, GPT-OSS, Inkling, Laguna, Llama, Glimmer, Gemma4), so a new model family cannot compile without declaring its contract and agents never silently misfire.
- **Per-request enforcement on chat, Messages, Responses, and token counting**: explicit requests to disable thinking on always-on families fail fast with `invalid_reasoning` (protecting models like Inkling and GPT-OSS from degenerate no-think states); a soft server-level default off yields to the model instead of failing; requested efforts collapse to the nearest supported native step (reported); token budgets clamp to the family ceiling.
- **Discovery and feedback**: `/v1/models` and `/admin/models` advertise each loaded model's `reasoning` block; every chat completion carries `metadata.reasoning_applied` plus an `X-Mbufo-Reasoning-Applied` header, so agents can verify the applied settings instead of trusting them blindly.
- **Admin surface**: new `GET /admin/reasoning` (per-model capability plus effective defaults) and `POST /admin/reasoning` (override a loaded model's defaults live: `enabled`, `effort` (`none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`), `preserve_thinking`, `budget_tokens`).
- **Accepted request dialects** (unchanged, now resolved against the capability): `thinking.type`, `reasoning_effort`, `chat_template_kwargs.*`, Responses-style `reasoning`, `reasoning_budget_tokens`/`thinking_budget_tokens`.
- Family matrix: Qwen/FlashNext `{low, medium, xhigh}`, default xhigh; DeepSeek `{low, high, max}`, default high; GPT-OSS `{low, medium, high}`, always-on; Inkling continuous levels, always-on; Laguna/Glimmer/Gemma4 pass-through with budget enforcement; Llama pass-through.

## v0.44.1 (2026-12-04)

### Admin VRAM Estimate & UI
- **Exclude SSD-streamed PLE table from VRAM estimate** (`src/cli/serve/model_admin_api.cpp`):
  - `EstimateResidentBytes()` now parses GGUF shard headers to subtract `per_layer_token_embd.weight` (which `NgramTable` streams from NVMe SSD rather than pinning in GPU VRAM).
- **Display estimated VRAM in Admin UI** (`src/cli/serve/model_admin_ui.hpp`):
  - Catalog cards, loaded model badges, memory bar, and hover gate now prefer `estimated_resident_mib` (actual GPU VRAM estimate) over raw `file_size_mib`.

## v0.44.0 (2026-12-04)

### Qwen4-35B-A3B (`qwen4exp`) Support & Admin Card
- **Model & Fused Tensor Support** (`src/models/qwen38_flash_next/{config.cpp,weights.cpp,kernels/rocm/device_model.cpp}`):
  - Enabled `Qwen4-35B-A3B` (`qwen4exp`, 40 trunk + 1 nextn layers, `hidden=2048`, `hc_low_rank=256`, `16` heads / `2` kv heads, `256` experts top-8, `expert_ff=512`, `ssm_inner=4096`) via the existing `qwen38_flash_next` engine and shared `src/core/compute/` interfaces (FlashAttention, Split-K, MoE, KV quant).
  - Added `SplitRows` helper in `weights.cpp` to unpack llama.cpp/Unsloth fused tensors (`hc_*_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`) cleanly; enabled `Q4_K`, `Q5_K`, and `IQ4_XS` (`CopyConvertedQ4_0` at load) formats.
  - Fixed `ple_conv1d` upload in `device_model.cpp` to use `CopyF32()` when GGUF stores `F16` weights (`PleConv` reads `.f32()`).
- **Admin Catalog & Card** (`model_mapping.json`, `src/cli/serve/model_admin_api.cpp`):
  - Added `qwen4-35b-a3b` card (`unsloth/Qwen4-35B-A3B-GGUF`, recommended `UD-Q4_K_XL`, MTP + Vision `mmproj-BF16.gguf` pairing, `q8`/`f16`/`k8v4`/`k4v4` KV).
- **Verified Benchmarks (Strix Halo gfx1151)**:
  - `mbufo bench` (MTP): `UD-Q4_K_M` `pp512 1748.20` / `pp2048 1909.74` / `tg128 79.45 t/s`; `UD-Q4_K_XL` `pp512 1734.18` / `pp2048 1861.89` / `tg128 87.09 t/s`.
  - HTTP server (`F16` KV, `-j 1`, `-c 262144`, MTP): `UD-Q4_K_XL` prefill `1554.4` (1.3K) – `1352.2` (162K) tok/s, decode `52.3` prose / `84.8` greedy code / `162.4` repetitive tok/s; `UD-Q4_K_M` prefill `1409.7` – `1617.9` tok/s, decode `57.8` prose / `101.2` greedy code / `186.8` repetitive tok/s.
  - `tools/bench/tool_ladder.py` (`0..32K`): **18/18 PASS** on both `UD-Q4_K_M` and `UD-Q4_K_XL`; Vision (`mmproj-BF16.gguf`) verified.

## v0.43.0 (2026-12-01)

### Continuation Contract (Snapshot / Prefix Reuse)
- **Every model backend must declare its continuation support** (`src/core/engine/continuation_contract.{hpp,cpp}`):
  - `EngineModel::Continuation()` is pure virtual and returns a three-tier declaration: engine-session `snapshot`, serve-layer `runner_prefix_reuse`, and `component_cache` (`cache::Adapter`). A tier is either `Yes()` or `No(reason)`; a missing reason, or `component_cache` without `snapshot`, is rejected when the model is registered (`ValidateContinuationContract`).
  - Declarations: Qwen27B / Flash-Next yes on all three; DeepSeek snapshot + runner reuse; Gemma4, GPT-OSS, Laguna, Llama, Glimmer snapshot + runner reuse; Inkling and QwenMoe runner reuse only.

### Snapshot / Prefix Reuse for More Models
- **Llama, GPT-OSS, Laguna, Gemma4, Glimmer** gain host-memory session snapshots (KV rows, last logits, and the synced-token ledger), restored bit-identically to a cold prefill when the restore point lies on the prefill grid. The serve pool now reuses a cached prefix for these models (verified end to end: a repeated request is served fully from cache, an extended request reuses the first 2048 tokens, and outputs equal the cold run).
- All of them inherit `ISnapshotCapable` so the capability flags always match the implementation. Glimmer splits into a plain runner (snapshot enabled) and a DFlash-draft runner (no snapshot: the primed draft state lives outside the session).
- **Gemma4 + MTP:** the payload carries the last final-norm hidden row the MTP draft head reads, so snapshots work with an MTP head attached (refused only mid speculative round).
- **Gemma4 4-bit KV (K8V4 etc.):** the 4-bit V grid is sensitive to prefill chunk shape, so snapshots are taken only on the prefill grid (positions that are a multiple of the chunk); a repeated request then reuses the grid prefix and recomputes the rest.
- Llama and GPT-OSS prefill is now incremental on the canonical grid (`PrefillTarget`), so mixed and separate scheduler runs stay bit-identical.
- Tests: `continuation_contract_test` (CPU), per-model `*_snapshot_roundtrip_test`, `gemma4_mtp_snapshot_test`, and `tests/functional/prefix_reuse_e2e.py` (private-port end-to-end check).

## v0.42.1 (2026-11-28)

### Serve Cache (Shared Layer)
- **Unified deferred disk persistence hook across all models** (`src/cli/serve/text_model_runner.cpp`):
  - Added `PendingDiskSave` + `QueueDiskSave()` / `FlushPendingDiskSaves()` on `TextRunnerPool::Request::Impl`.
  - Both `FinishPromptSnapshot()` and `CaptureBoundarySnapshot()` now enqueue `ContinuationDiskStore::CaptureReservation` (preserving queue-capacity preflight accounting) and defer `disk_store->SaveAsync(...)` until `TextRunnerPool::Request::Commit()`, matching `ComponentTextCache::Lease::Commit()`.
  - Cancelled/aborted requests drop queued saves cleanly without NVMe I/O. Every snapshot-capable model (`Inkling`, `DeepSeek`, `Gemma4`, `Qwen`, `Glimmer`, `Laguna`, `Llama`) now benefits automatically with zero model-specific code.

## v0.42.0 (2026-11-28)

### Serve Cache & Prefill
- **Defer disk cache persistence until `Commit()`** (`src/cli/serve/component_text_cache.cpp`):
  - Memory snapshot admission in `PublishComponentSnapshot` stays immediate, while `PersistenceQueue::Persist()` is deferred to `ComponentTextCache::Lease::Commit()` after generation completes.
  - Eliminates `--cache-disk` contention during prefill and decode without sacrificing disk persistence.
- **Deduplicate `stable` vs `prompt` snapshots within 32 tokens** (`src/cli/serve/text_model_runner.cpp`):
  - In `AdvancePromptTarget()`, when `fallback_position > 0` and `prompt.size() - fallback_position <= 32`, skip capturing a second full-state snapshot for the trailing framing tokens.
  - Raises live `serve` 4K prefill (`ROCmFP4-FAST-v2q8k` + `Q8 KV` + `MTP` + `--cache-disk`) to `1703.2 tok/s` (`captures=2`).

## v0.41.3 (2026-11-28)

### Serve Cache
- **Preserve full prefill chunks across grid checkpoints** (`src/cli/serve/component_text_cache.cpp`):
  - Filtered out non-required `splits_pass` grid checkpoints in `ComponentTextCache::Lease::PlannedCaptures` so a 4K prompt is no longer cut into two ~2K chunks (`2048` + remainder) on 4096-chunk models like `Qwen3.8-Flash-Next`.
  - Raises live `serve` 4K prefill (`ROCmFP4-FAST-v2q8k` + `Q8 KV` + `MTP` + `--cache-disk`) from `1611.1` to `1669.4 tok/s` (`chunks=1`).

## v0.41.2 (2026-11-28)

### Qwen3.8-Flash-Next
- **Q8 KV prefill regression fix** (`src/models/qwen38_flash_next/kernels/rocm/executor.cpp`):
  - Bypassed `AttentionQ8Gemm` (`kQ8Out=true` instantiation of `DenseF16GEMMKernel`, which `rocprofv3` measured at 327.2 ms vs <42 ms for the F16 epilogue across 24 calls at 3.88K tokens) in favor of `Dense` + `PrepareAttentionKv`.
  - Restores Q8 KV `serve` prefill parity with FP16 KV (+130–136 tok/s on `ROCmFP4-FAST-v2q8k` MTP, ~1611–1669 tok/s vs ~1483–1536 tok/s).

## v0.41.1 (2026-11-28)

### Inkling
- **Cross-request prompt cache snapshots (`ISnapshotCapable`)** (`src/models/inkling/dspark.{hpp,hip}`, `src/models/inkling/engine.{hpp,cpp}`, `src/cli/serve/inference_backend.cpp`):
  - Added `DsparkSession::Snapshot` and `inkling::SessionSnapshot` (`SnapshotBytes`, `SaveSnapshot`, `RestoreSnapshot`) with `hipHostMalloc` pinned staging buffers so full KV, SConv, and DSpark state survive session eviction.
  - Wired `InklingTextRunner` to `ISnapshotCapable` (`.snapshot = true`, `.fork = true`) and implemented `Snapshot` -> `CaptureSnapshot`, `SnapshotPayloadBytes`, and `RestoreOrFork`.
  - Fixed `GptOssTextRunner::Descriptor()` back to `.snapshot = false, .fork = false`.
- **Fast load (`ParallelForTasks`)** (`src/models/inkling/engine.cpp`):
  - Parallelized `ConvertLoadTimeFormats` using `::mbufo::quant::ParallelForTasks(..., 16)` (cuts `Inkling-2-Mini` load time from ~125s to ~13.8s).
- **Checkpoint position contract fix** (`src/cli/serve/inference_backend.cpp`):
  - Changed `InklingTextRunner::CheckpointPosition`, `SnapshotPayloadBytes`, and `CaptureSnapshot` to use `st.position()` instead of `session().CheckpointLength()`, resolving the `DecodeStep` NVI speculative position mismatch when `frontier_active_` is set.

## v0.41.0 (2026-11-28) (OOP contract Phase 1: Tasks 1-4)

### Refactoring (compile-time / startup enforcement, behavior-preserving)
- **Task 1 — `DecodeStep` NVI gate** (`src/cli/serve/text_model_runner.*`, `inference_backend.cpp`):
  - `TextModelRunner::DecodeStep` is now `final`; constrained requests (grammar constraint, reasoning budget, forced token, constraint mask) fall back to single-token `SelectNext`+`Advance` unless a runner opts in via `SupportsConstrainedSpeculative()` (default `false`).
  - Six runners override `DecodeSpeculativeImpl` instead of `DecodeStep`.
  - Fixed: Glimmer double `sampler.Accept` (repetition-penalty corruption); Inkling `position += block.size()` off-by-1 on stop break (now `selections.size()`); NVI position contract check (committed count vs actual advance).
- **Task 4 — shared parallel helper + SWA contract** (`src/core/quant/parallel.hpp`, `src/core/engine/attention_contract.*`):
  - New `ParallelForTasks` converging the ad-hoc jthread/thread pools; Inkling `CopyMappedRegion` uses it (behavior-preserving).
  Follow-ups converge the remaining pools onto it (NPU `PackMatrixKN` x3, Qwen `CopyMappedWeights`, Laguna `CopyMappedRegion`).
  - New `ValidateChunkAgainstWindow`; Inkling `Session::Init` enforces `kChunk(512) < sliding_window(1024)` at load.
- **Task 2 — snapshot capability contract** (`text_model_runner.hpp`, `ValidateRunner`):
  - New `ISnapshotCapable` pure interface (serve layer); DeepSeek inherits it (`Snapshot` -> `CaptureSnapshot`).
  - `ValidateRunner` rejects snapshot/fork capability drift at startup. `PinnedStagingBuffer` resolved as reuse of existing `HostAllocations` (no new class).
- **Task 3 — Sync prefix contract** (`src/core/engine/engine_backend.hpp`):
  - Nine-engine comment fix; new `SyncPrefix` + `ClassifySyncPrefix` shared helper (extend-vs-reset policy). Inkling `Session::Sync` already conforms.

### Tests
- New `oop_contract_test` (`tests/core/oop_contract_test.cpp`, labels `cpu;core;oop`): covers `ParallelForTasks`, `ValidateChunkAgainstWindow`, `ClassifySyncPrefix`.

## v0.40.1 (2026-11-28)

### Serving, Speculative Decoding, Vision, Cache & DeltaNet Optimizations
- **GPU Warm-up & Turn-Boundary Stop Guard (`src/cli/serve/serve.cpp`, `text_generation_scheduler.cpp`)**:
  - Added short startup GPU warm-up (`event=gpu_warmup_completed`) after model load so first-request HIP Graph capture / lazy buffer init latency is absorbed before serving.
  - Added `<|im_start|>user` / `assistant` / `system` turn-boundary stop-sequence guard preventing hallucinated multi-turn continuation when `<think>` or tool-call output hits EOT early.
- **Grammar / Schema-Forced Drafter (`src/core/json_constraint.*`, `src/core/sampling.*`, `src/models/qwen38_flash_next/engine.cpp`)**:
  - Host constraint state machine injects up to 8 deterministic single-candidate tokens directly into the speculative draft batch, skipping draft-model steps for deterministic JSON syntax (`draft_n=105 accepted=92`, `TG=56.0 tok/s`).
- **Smart Prompt Lookup (`src/core/speculative/prompt_lookup.hpp`, `src/models/qwen38_flash_next/engine.cpp`)**:
  - Added `NormalizeToolPromptText` (line-number prefix stripping + JSON `
`/`"`/`\`/`	` un-escaping) and a non-ABI-breaking shadow n-gram index built once at prefill (`lookup_accepted=807/868` 93.0% on line-numbered code rewrite, `303/327` 92.7% on JSON-escaped tool output, `92.4–93.3 tok/s` decode).
- **End-of-Reply RAM Auto-Cache & Long-Conversation Anti-Eviction (`src/cli/serve/component_text_cache.cpp`, `component_cache_metrics.hpp`, `src/cache/retention.*`)**:
  - Automatically captures a non-pinned, RAM-only (`persist=false`, `cache->budget / 2` single-slot cap) continuation checkpoint at reply completion so follow-up turns hit cached replies even after GPU `LiveFrontier` slots are flushed (`305/329` cached tokens, `140.9 ms` TTFT).
  - Replaced pure request-count LRU eviction with work-vs-length protection (`work_tokens_` vs `checkpoint->Boundary()`), preserving a 58.8K-token conversation in 4 GiB RAM cache across 30 intervening short requests (`ttft_ms` `55619.7 ms` → `128.5 ms`).
- **Qwen Vision Encoder WMMA FlashAttention (`src/models/qwen/vision/encoder.hip`)**:
  - Replaced tiled `hipblasGemmStridedBatchedEx` + `Softmax` + `AttentionRows` with a fused `gfx1151` `FlashAttentionWmma` kernel (`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`, register online softmax, `uint4` coalesced K/V loads), cutting `1280×1280` (`6400` patches) vision encoding from `2796.7 ms` to `873.81 ms` (**3.20x speedup**).
- **MTP Depth Tuning, Q4_0 MTP Experts & FP16 DeltaNet Recurrent State (`src/models/qwen38_flash_next/`)**:
  - Benchmarked `-d 5` vs `-d 7` and `MBUFO_MTP_GATE_P`: retained `-d 5` (`54.72` vs `53.76 tok/s`).
  - Added load-time `Q8_0` → `Q4_0` conversion for MTP routed experts (`MBUFO_MTP_Q4_EXPS=1` default), saving `1,194 MiB` VRAM (`77,055` → `75,861 MiB`) at `55.70 tok/s` aggregate decode.
  - Reduced Gated DeltaNet `kRecurrent` state from FP32 to FP16 (`__half`) with FP32 register accumulation (`cache_snapshot_bytes` `~279` → `221.9 MB`) and bumped `state_abi` / `ContinuationMetadata` version (`2` → `3`) for clean disk-cache rebuild.

## v0.40.0 (2026-11-28)

### Added (merged prefill+decode for every runner that can keep bit-identity; see `docs/MIXED_BATCH.md`)
- `TextModelRunner` batch entry points (`DecodeBatch`, `AdvanceBatch`, `AdvanceBatchWithPrefillChunk`, `DecodeBatchWithPrefillChunk`) are pure virtual: a runner must declare a native implementation or an explicit `MBUFO_RUNNER_*` fallback (serial or no-merge), so a new model cannot silently inherit "no batching". `docs/MIXED_BATCH.md` lists the status of each runner.
- Native `AdvanceBatch` and merged advance+prefill chunk for Gemma 4, Muse Glimmer, GPT-OSS, Laguna, Llama (packed lanes, incremental prefill), Inkling (lanes and chunk on one in-order stream) and Qwen (lanes on the unchanged advance path, chunk on the unchanged `Prefill`; F16 and blocked-Q8 KV), plus `DecodeBatchWithPrefillChunk` for Qwen with DFlash2. Each was checked for identical completions against `MBUFO_MIXED_BATCH=0`. DeepSeek V4 Flash keeps the serial fallback (it needs a new layer-major engine forward). Merging gives the lanes more steps while another request prefills; it does not by itself make a step faster except on Flash-Next MTP.
- `MBUFO_MIXED_TRACE=1` prints one stderr line per merged step.

### Added (embedding and reranking)
- `EmbeddingRunner` / `RerankRunner` interfaces (`src/cli/serve/encoder_runner.hpp`) with a pure-virtual batch entry point; EmbeddingGemma 2, bge-m3, Qwen3-Embedding, bge-reranker, Qwen3-Reranker and the NPU Qwen3 encoders implement them. `/v1/embeddings` with an array input runs as one batch.
- EmbeddingGemma 2 (text path, `tools/convert/embeddinggemma2_to_gguf.py`): one fused device forward over many sequences (32 short texts 2.7x faster than one request each); bge-m3 uses the padded batch forward (3.9x for 32 short texts); Qwen3-Embedding fused segmented prefill (4.9x for 32 short texts). Batched vectors match single-text vectors (cosine >= 0.999998).
- Qwen3-Reranker prefills the shared query framing once per request (identical scores) and scores documents through a small executor pool.

### Fixed
- Flash-Next plain merged chunk: it never reaches the prompt frontier (no logits there, which made the completion a single `!`), and both merged paths leave a chunk that would end at a snapshot/checkpoint frontier to the legacy path so merged and unmerged chunk partitions (and therefore outputs) match. `TextRunnerPool::PrefillWithCoworkers` no longer refuses every prompt with snapshot tokens, so plain merged steps fire on snapshot-capable runners.
- Laguna: prompts shorter than about 512 tokens failed with "logit distribution contains no finite values": the routed-expert activation `silu(gate)*up` overflowed F16 in layers 38 and 39 for position 0; affected tokens are now recomputed on the F32 decode MoE path.
- Gemma 4 E2B / E4B: the generation prompt no longer adds the empty thought channel (only the 12B and 26B-A4B templates do), which removes stray `<channel|>` markers and runaway generation.
- Qwen: two or more concurrent decoders on blocked-Q8 KV (the default) failed with "blocked-Q8 attention does not support batched decode"; `AdvanceBatch` now falls back to the per-session decode cores. Batched decode on F16 KV is bit-identical to solo decode again (the Q8_0 `ssm_alpha`/`ssm_beta` projections took the INT8-activation kernel in the batch path).
- Inkling conversations through OpenAI-compatible clients (opencode agent loops): `Session::Sync` extends the stream instead of restarting from position 0 on every 512-token chunk (a concurrent 8.6K prefill went 67 s to 12 s); the prompt frontier is reused across agent turns (7.3K-token turn 7.3 s to 1.3 s, `cached_tokens` 7439 of 7455); without a tool grammar the runner forces the assistant header, restricts the token after it to the thinking/text kinds, forces the text header after a thinking message and ends the turn after a text message, which fixes empty replies, `<|end_message|>` runs and stray tokens (sampled requests drew a stray token there about half the time, now 1 of 115 flagged); real opencode 2.1.4 passes all three cases of `tests/functional/opencode_agent.py`; new `tools/ci/verify_inkling_agent.py`.

### Changed (Inkling speed)
- DSpark draft length adapts to the measured acceptance per round and sampled (T>0) requests now use lossless speculative sampling (greedy prose 25.7 to 32.2 tok/s, T=0.7 repeat 31 to 42 tok/s); `MBUFO_DSPARK_ADAPT=0` restores the fixed length (greedy output then equals the previous build). The GPU wait polls with a 50 us sleep instead of spinning (CPU 161% to 66% while decoding, 191% to 93% while prefilling; `MBUFO_SYNC_SLEEP_US=0` restores the spin).
- Use `Inkling-2-Mini-h6-lbf16-UD-Q4_K_M` with the BF16 DSpark draft; the deprecated Q4_K_XL file loops on `<|end_message|>` and emits stray tokens.

### NPU (XDNA2) work included in this release
- Everything from the NPU line of work since v0.39.0, including: shared decoupled seams and the `NpuScheduler` pump (P0), thinker prefill and KV decode (P1), Qwen3 decoder core and TTS talker/code-predictor decode (P2), shared Qwen3-4B text-encoder encode (P3), FLUX.2-klein and Z-Image-Turbo DiT (P4, P5, pipeline-faithful port with 4-axis RoPE tables), the in-process servable contract with warmup and eject (`INpuServable`, `Close` on every NPU model, `npu_servables` in `/admin/models`, guarded eject that retries and reports a failed remove, heap trim after eject), EmbeddingGemma 2 / bge-m3 / bge-reranker / Qwen3 embedding and reranker on the op graph, and the quantization policy (Q8 only for ASR, TTS, FLUX and Z-Image; bge on the op graph). These were validated by their authors; this release's own tests did not exercise an NPU device.

## v0.39.4 (2026-11-27)

### 48-Plane Loop KV Cache, SWA Ring Fix, K8V4 (`Q4`) KV + WMMA Prefill & Streaming Fixes
- **48-Plane Loop-MoE KV Cache + SWA Ring Fix (`src/models/inkling/engine.cpp`)**:
  - Allocated 48 independent KV cache planes (`24` base + `12` pass-2 + `12` pass-3) so `L6..L17` loop passes 2 and 3 read their own historical KV during decode instead of pass-1's KV (fixing multi-step decode corruption and repetition loops).
  - Removed redundant per-chunk `kv_backup_` copies; reduced `kChunk` from `2048` to `512` (`< sliding_window=1024`) with ring-wrapped `KvSlot` so local layers never self-overwrite within a chunk while keeping 256K-context KV compact (~3.56 GB total).
- **Shared Blocked-KV Codec & `K8V4` (`Q4`) Value Cache (`src/core/compute/attention/`, `src/models/inkling/`)**:
  - Unified `KvCodecQ8`/`Fp8`/`Q4` in `blocked_kv_codec.hpp` and added `K8V4` (`Q8` keys 34B/block, `Q4` values 18B/block) with per-model `q4` override over global `--kv-quant q8`.
  - Added `BlockedDequant8Half` and `InklingAttnWmmaPrefillBlockedKernel` (`kernels.hip.cpp`) for `Q8`/`K8V4` prefill: **1269.7 / 1248.7 / 1141.5 / 1048.1 tok/s** (`2K / 9K / 18K / 27K`, up from `228–643 tok/s`).
- **Tokenizer, Streaming Filter & Default BF16 Draft (`src/models/qwen/tokenizer.cpp`, `src/cli/serve/`)**:
  - Routed `PreTokenizer::kInkling` through `LlamaPieceEnd` (`\p{N}{1,3}` matching `tokenizer.json`).
  - Added `StreamingTextFilter::PushInkling` (`openai_chat.cpp`) with `InklingPart` state tracking to strip control tags, route `<|content_thinking|>` / `<|content_text|>` / `<|content_invoke_tool_json|>`, and prevent tool names from leaking into `reasoning_content` or `content`; fixed `ParseInklingGeneration` when the leading `<|message_model|>` tag is omitted.
  - Fixed constrained Inkling tool calling: `InklingTextRunner::DecodeStep` (`inference_backend.cpp`) bypasses unconstrained `SpeculativeRound` whenever `sampler.config().constraint != nullptr`, and `JsonConstraint::WithTools` (`json_constraint.cpp`) enforces `<|message_model|>` transitions directly at turn start and after `<|end_message|>`.
  - Included `GgmlType::kNVFP4` (`40`), hid deprecated `Inkling-2-Mini-UD-Q4_K_XL` from catalog, and preferred `BF16` DSpark draft GGUFs (`dspark-Inkling-2-Mini-BF16.gguf`) by default in `model_admin_api.cpp`.
- **Verified (`Inkling-2-Mini-h6-lbf16-UD-Q4_K_M`, `q4` KV, `dspark-Inkling-2-Mini-BF16`, gfx1151)**:
  - Arithmetic & reasoning (`1234 + 5678 = 6912`) matches HF BF16 reference at **43.8 tok/s** decode; streaming `"Hi"` emits clean `reasoning_content` with zero leaked control tags.
  - Tool calling (`tools/bench/tool_ladder.py`, 500–16K tokens, + OpenCode streaming `bash` test): 12/12 valid single `tool_calls` (`finish=tool_calls`, zero `no-call`, zero `text-json`, zero malformed JSON).

## v0.39.3 (2026-11-25)

### Shared Core Quantization + Inkling-2-Mini 48-Layer Small-Op Fusion
- **Shared Core Quantization (`src/core/quant/ggml_dequant.*`)**:
  - Moved host-side NVFP4 dequant/re-quantization (`DequantizeNvfp4ToF16`, `DequantizeNvfp4ToF32`, `ConvertNvfp4ToQ4_0`, `ConvertNvfp4ToQ8_0`, `QuantizeQ4_0`) and K-quant conversion helpers (`ConvertKQuantToQ8_0`, `ConvertKQuantToF16`) into shared `mbufo::quant`.
- **Inkling-2-Mini 48-Layer Small-Op Fusion (`src/models/inkling/`)**:
  - Added `StaticSconvSmallNKernel` / `DynamicSconvSmallNKernel` (`n <= 8`) collapsing `sconv` + prefix snapshot + state update into one launch.
  - Added `MultiQueryResAttnDirectKernel` eliminating redundant `SnapPush` writes across `depth_mix` layers and fusing 3-query global attention mix into one launch.
  - Generalized `FusedPairNormDownKernel` to `n <= 8` for DSpark verification.
  - Promoted `h6-lbf16-UD-Q4_K_M` as the primary supported Inkling-2-Mini build and dropped `UD-Q4_K_XL` from supported model metadata/docs.
  - Verified (`Inkling-2-Mini-h6-lbf16-UD-Q4_K_M`, `--think off`, gfx1151): bare decode **33.19 / 32.78 tok/s** (coding/prose, vs `29.42 / 29.53`, **+12.8% / +11.0%**); DSpark (`-d 5`) **60.52 tok/s** coding (63.4% acc), **35.67 tok/s** prose (30.9% acc), **50.62 tok/s** at 16K (74.6% acc).

## v0.39.2 (2026-11-25)

### Performance & Speculative Decoding Fixes (Shared Core GEMM + Inkling-2-Mini)
- **Shared Core GEMM (`src/core/compute/gemm/`)**:
  - Added `LaunchNarrowQ80MultiDecode` (`gemv_narrow_q8.hip`) to fuse up to 6 shared-input `Q8_0` projections into a single kernel launch.
  - Added `LaunchMoeWaveGateUpQ8` and `LaunchMoeWaveDownQ8` (`moe_decode_wave.hip`) using prequantized `Q8_1` + coalesced `__builtin_amdgcn_sdot4` for `n <= 8` MoE decode/verify.
- **Inkling-2-Mini Attention & DSpark Fixes (`src/models/inkling/`)**:
  - Allocated missing `d_attn_splitk_` scratch buffer and added `InklingAttnWmmaSplitKKernel` (`16x16x16` WMMA Split-K for `n=2..16` verify) + `InklingAttnSplitKGqaKernel` (GQA=3 shared KV reads with 4x unrolled prefetch).
  - Removed `<16K` `dspark_adapt_cooldown_` desync that skipped `CaptureContext` and degraded draft acceptance.
  - Verified (`Inkling-2-Mini-h6-lbf16-UD-Q4_K_M` + `dspark-Inkling-2-Mini-BF16`, `-d 5`, `--think off`, gfx1151): **50.90 tok/s** (`4K`, 65.8% acc), **47.27 tok/s** (`16K`, 72.3% acc), **43.52 tok/s** (`30K`, 75.4% acc), **34.91 tok/s** (`60K`, 74.8% acc).

## v0.39.1 (2026-11-25)

### Added & Fixed (Inkling-2-Mini Loop-MoE + Vision + DSpark MTP + Tool Calling)
- **Inkling-2-Mini Engine (`src/models/inkling/`)**: Full HIP inference support for `inkling2` Loop-MoE architecture (`h6-lbf16-UD-Q4_K_M`, primary), including `Q4_K`/`Q5_K`/`Q6_K` load conversion (`Q8_0` MoE experts, `F16` output head, K-quant `GemvDecode` fallback), `mmproj-BF16.gguf` Vision encoder integration, and multimodal chat completions.
- **DSpark MTP Speculative Decoding (`dspark.hpp`, `dspark.hip`)**: Implemented RNN/GRU Markov head (`joint_proj` + `markov_w1`/`w2`), Interleaved RoPE in `HeadRmsNormRopeF16StoreKernel` and `StoreCtxKvF16Kernel`, and zero-rerun `sconv` prefix snapshots (`SaveSconvPrefixesKernel` / `RestoreSconvPrefix`) eliminating redundant 48-layer rollback passes. Fixed `n > 1` multi-token `GemvDecode`/`LaunchNarrowQ80*` verify path by restricting narrow decode kernels to `n == 1`.
- **Native Tool Calling & Reasoning (`ToolFormat::kInkling`)**: Added `JsonConstraint::WithTools` grammar and `ParseInklingGeneration` parser for `<|message_model|>`, `<|content_thinking|>`, `<|content_text|>`, `<|content_invoke_tool_json|>`, `<|end_message|>`, and `<|content_model_end_sampling|>`, plus `Thinking effort level: 0` when `--think off`.
- **Admin UI Discovery & Load (`model_admin_api.cpp`, `model_mapping.json`)**: Registered `inkling-2-mini` with `dspark` speculative decoding, `mmproj` vision sidecar detection, `VISION`/`TOOLS` badges, and `/admin/models/load` support.
- **Verified Benchmarks (gfx1151, `--think off`)**:
  - `Inkling-2-Mini-h6-lbf16-UD-Q4_K_M` + `dspark-Inkling-2-Mini-BF16` (`-d 5`, `c=8192`): coding **43.90 tok/s** (vs `31.25` off, **+40.5%**), prose **51.32 tok/s** (vs `30.78` off, **+66.7%**), 2.7K **24.98 tok/s** (vs `23.14` off, **+8.0%**).
  - `tools/bench/tool_ladder.py` (`--speculative dspark -d 3`, Vision enabled): **12/12 pass (100%)** across `0` / `500` / `2000` / `8000` context lengths.

## v0.38.1 (2026-11-22)

### Changed (Full English Localization & UI Polish)
- Fully translated all remaining Chinese UI strings, form placeholders, badges, modal descriptions, toast notifications, and confirmation prompts in `src/cli/serve/model_admin_ui.hpp` into clean, professional English.
- Updated HTML document root element language attribute to `<html lang="en">`.
- Added comprehensive release documentation in `CHANGELOG.md` covering `v0.37.0`, `v0.37.1`, `v0.38.0`, and `v0.38.1`.

## v0.38.0 (2026-11-22)

### Added (Multi-Model Startup Auto-Load & UI Streamlining)
- Replaced single `default_model` with `startup_models` array in `ServerConfig` (`src/cli/serve/admin_ops.{hpp,cpp}`, `src/cli/serve/serve.cpp`), enabling automatic boot-time loading of multiple GGUF/NPU models and sidecars across system reboots.
- Added `Auto-Load` / `Unpin` toggle button directly on loaded model cards to easily pin/unpin live models for startup.
- Added `Auto-Load on Startup (persist across reboot)` checkbox in the model load configuration modal (`#load-modal`).
- Streamlined Settings modal Tab 1: replaced redundant configuration form with a clean `Startup Auto-Load Models` card group showing currently configured boot models, primary status, and quick configure/remove controls.
- Normalized `fp16` to `f16` in `serve.cpp` CLI validation to guarantee persistent config arguments pass option verification.
- Removed redundant Web UI `Lock` button (`btn-logout`) and implemented a pre-load auth gate (`body.auth-pending`) that completely hides control plane DOM elements until `/admin/auth/status` authentication succeeds.

## v0.37.1 (2026-11-22)

### Fixed (ROCm HSA Queue Stability on Linux 6.13+ / 7.1+ Kernels)
- Resolved `rocr::AMD::GpuAgent::CreateInterceptibleQueue` segfault when launching PyTorch ROCm diffusers image sidecars on modern Linux kernels by injecting `/opt/rocm/lib/libhsa-runtime64.so.1` via `LD_PRELOAD` in `npu_sidecar_proxy.cpp`.

## v0.37.0 (2026-11-22)

### Added (Control Plane & Persistent Server Config)
- Added persistent configuration file `~/.config/mbufo/server_config.json` managed via `ServerConfig` in `src/cli/serve/admin_ops.{hpp,cpp}` and loaded by `serve.cpp`.
- Added Settings Modal (`#settings-modal`) in Web UI with 4 dedicated management tabs:
  1. Startup & Default Models configuration
  2. Security & Web UI Password configuration (SHA-256 password hashing with salt, `POST /admin/auth/password`)
  3. Network & Router Port configuration (`POST /admin/config/port`)
  4. Disk Cache Inspector & Safe Deletion (`GET /admin/cache/summary`, `POST /admin/cache/delete`)
- Added Hot-Reload API endpoint `POST /admin/reload` and UI button on loaded model cards to seamlessly reconfigure context length, parallel sessions, KV quantization, and speculative/MTP sidecars without server downtime.
- Added dual-layer authentication: session cookie authentication for Web UI and Bearer token support for `/v1/*` inference endpoints.
- Added Disk Cache Manager: displays exact file-by-file breakdown of live KV caches and weights with per-file and batch deletion APIs.
- Added Local `model_mapping.json` cache support and tag-based GitHub version update checker (comparing semver release tags rather than commit hashes).
- Added ROCm diffusers image sidecars for `flux2-klein-4b` and `z-image-turbo` with dedicated route handlers and UI badges.

## v0.36.0 (2026-11-21)

### Added (NPU/XDNA2 backend: scheduler, device, kernels, proxy, admin)
- Shared admission queue (`src/core/admission_queue.hpp`, header-only): bounded queue, per-client caps, round-robin fairness, timeout/deadline, cancel-all, device-lost fuse. `TextGenerationScheduler` now runs admission through it (prefill/decode/MTP phase machine unchanged); the P3 batched/draft tests are re-enabled and the `text_generation_scheduler_test` DISABLED marker is removed.
- `NpuScheduler` pump (`src/core/compute/npu/npu_scheduler.hpp`): single owner thread holds `NpuDeviceLock`, admits 1..N compatible same-lane/same-key requests (`max_coalesce_batch`), runs them under one lock acquisition, then `Finish()` + publish. `RunLaneSync` + `TicketHandle` (Wait/Cancel) API.
- NPU lanes wired end to end (default kNone, HIP behavior unchanged): bge-m3 `EngineSession::Sync` (`SetNpuScheduler`/`SetNpuLaneConfig`), bge-reranker `Score()`, embeddinggemma2 CPU + HIP `Embed()`, D3 decide (`RunDecideSync`). Router sidecar proxy (`src/cli/serve/npu_sidecar_proxy.{hpp,cpp}`): `/v1/systemone` → `:8766`, `/v1/audio/transcriptions` → `:8764`, `/v1/audio/speech` + `/v1/audio/voices` → `:8765`, with `MBUFO_SIDECAR_PROXY` / `MBUFO_*_UPSTREAM` overrides and 502 on disconnect. Admin catalog gains 5 NPU sidecar entries (D3-Lite/Nano/Mini/Turbo/Ultra); `/v1/audio/*` and `/v1/systemone` work with no model loaded.
- HrxBind is real behind `MBUFO_ENABLE_NPU` (`npu_device_hrx.{hpp,cpp}` + CMake `mbufo_npu` lib): open → register xclbin → sync, verified on silicon (`HRX_PROBE_PASS dev=amdxdna`).
- NPU op registry up to 11 ops with guards (`mha_softmax`, `softmax`, `rope`, `q4nx_dequant` incl. m_tile=64 + 64 KiB L1 check; `RefRmsNormRows` / `RefSoftmaxRows` / `RefRopeTwoHalves`CPU goldens); `npu_kernels_attn.hpp` (GQA/SWA/B-slot/BRnd DMA checks, `RefBidirectionalGqaAttention`, `ValidatePrefillFv`); `aie_linalg_aie2p_conv_even.patch` so non-emulated bf16 MMUL uses round-to-nearest-even (fixes a -0.158 systematic floor-bias).
- IRON assets on NPU2 silicon: `e06_ffn.py` (EmbGemma2 24-layer FFN chain 3.02 ms, cos 0.9999754), `e07_attn.py` (4 standalone sub-kernels + 24-layer mixed chain S=128 17.387 ms / S=512 119.578 ms), `e08_transformer_e2e.py` (+P4 real-weights 768-d cos 0.9998656), `e09_bge_gemm.py` (64x1024x1024 bf16, cos 0.9999882), `e10_quant_gemm.py` (Q8 bfp16ebs8 EBS8-block + Q4 q4nx on-core dequant, 4 prebuilt xclbins under `npu-kernels/quant_gemm/`); `npu_safetensors_bridge` (1.49 GB model.safetensors → 146.82 MiB packed shards, HF parity bit-exact).
- Unified model list: README §3 in all three languages now shows the 22 GPU families first, a separator line, then 9 NPU entries (device / format / route / served vs runtime-verified status).

### Added (NPU Q8/Q4 shared engine across 5 models, all NPU2-silicon verified)
- New `e10` AIE2P 16-core quantized GEMM core (`q8_256x256` / `q8_1024x1024` / `q4_256x256` / `q4_1024x1024` prebuilt xclbins): Q8 bfp16ebs8 W8A16 (56.25% size) and Q4 q4nx W4A16 per-group-32 with on-core L1 dequant fusion (31.25% size), `NpuQuantGemmEngine` with reusable DMA stage BO pool.
- `npu_quant_models_test` (`ALL_5_MODELS_NPU_Q8_Q4_TESTS_PASS`): EmbGemma2 24L (Q8 88.05 ms cos 0.999601 / Q4 93.12 ms cos 0.993148), Qwen3-TTS (Q8 65.77 ms / Q4 64.16 ms, wav artifacts), Qwen3-ASR (Q8 42.32 ms top-1 match), FLUX.2-klein-4B (Q8 280.09 ms / Q4 304.52 ms, PNG artifacts), Z-Image-Turbo (Q8 2028.57 ms / Q4 2127.15 ms, PNG artifacts); `MBUFO_NPU_QUANT=q8|q4` selects the path in `NpuEmbGemma2Runtime`.
- Weights/models staged under `<models-dir>/` (embeddinggemma-2-gguf, qwen3-tts-1.7b-base→`qwen3-tts-1.7b`, qwen3-asr-1.7b, flux2-klein-4b, z-image-turbo) plus NPU artifacts under `npu-kernels/` and `npu-quant/`.

## v0.35.0 (2026-11-21)

### Added (EmbeddingGemma 2 text encoder)
- New model kind `embedding_gemma2` served on `/v1/embeddings` (`src/models/embeddinggemma2/`, `tools/convert/embeddinggemma2_to_gguf.py`; the converter takes the checkpoint directory plus any Gemma 4 GGUF as the tokenizer donor). Bidirectional Gemma-4-style transformer: 20 sliding-window (+-512) and 4 full-attention layers (head_dim 256 / 512, 4 query heads, 2 / 1 KV heads), q/k/v norms, RoPE (10000 local / 1e6 full), per-layer input embeddings, layer scalars, mean pooling and the 768-d output projection. Weights are uploaded as F16 (range-checked); the residual stream is F32; attention runs through strided-batched hipBLAS with a masked softmax per 1024-row query chunk. Windows up to 8192 tokens.
- Validation: cosine 1.000000 against an independent PyTorch implementation on six texts of 4 to 908 tokens (the token ids match too). A request takes about 10 ms for 15 to 23 tokens and 76 ms for 908 tokens; the PyTorch implementation on 32 CPU threads (FP32) takes 24.7 ms and 364 ms (PyTorch ROCm does not run on the test machine). llama.cpp has no EmbeddingGemma 2 support.
- The Gemma 4 tokenizer path also serves `embedding_gemma2` GGUFs.

### Changed (Qwen3-Reranker)
- A request's pairs share the system / instruction / query framing; on dense models (`qwen3`, `qwen2`) it is prefilled once and every document continues from that KV (`start_pos`), instead of recomputing it per pair. Scores are identical; 64 documents of about 150 words go from 35.8 to 41.1 docs/s (+46% over llama.cpp). `MBUFO_QWEN_RERANK_NO_PREFIX=1` restores per-pair prefill; hybrid models keep it.

### Changed (encoders: bge-m3, bge-reranker, Qwen3-Embedding, Qwen3-Reranker)
- bge-m3 / bge-reranker device path: input lengths are bucketed to a small set of GEMM shapes (about 12% steps, with exact key masking in a flash kernel that now takes a valid length and a batch dimension), tuned hipBLASLt picks persist across restarts (`MBUFO_TUNE_CACHE`), the GELU uses single-precision `erff` above the bitwise-guarded short range (the double-precision erf was 24% of a long prefill), and padded rerank batches use the flash kernel instead of materialized score tiles and are cut into length-sorted chunks. The device window is the model's native 8192 tokens (it was 2048). Output vectors / scores match the previous build (cosine >= 0.99997, reranker top-10 order unchanged). bge-m3 is now 2.2-2.9x llama.cpp, bge-reranker about 2.0-2.1x.
- Qwen3-Embedding / Qwen3-Reranker (head_dim 128 dense prefill): the core WMMA flash kernel replaces the fused-FA kernel (about 3 TFLOPs on these shapes); embedding requests take 35-60% less time and are now 2.1-2.6x llama.cpp, the reranker +46% (see below). `MBUFO_QWEN_NO_WMMA128=1` keeps the previous route.

### Changed (README benchmarks re-measured)
- The Benchmarks section (Flash-Next and 27B prefill up to 250K / 128K and decode scenarios, HTTP server, F16 KV) was measured again. The llama.cpp table now notes that MBufo ran at its default Q8 KV cache (Flash-Next 1158 tok/s prefill, 1662 with F16 KV). Figures that were not re-run (mixed batch, fairness, engine comparison under load, int8 WMMA, agentic suite) are marked as coming from earlier releases.

## v0.34.0 (2026-11-21)

### Changed (README performance table re-measured)
- The comparison with llama.cpp was re-run from scratch on one node (llama.cpp `5d9e5ac30`, identical weights, greedy): MBufo through its HTTP server, llama.cpp at its best batch size. Prefill leads are smaller than the old table claimed (Gemma 4 26B-A4B +56%, Qwen3.6-35B-A3B +73%, GPT-OSS 120B +13%, Muse Glimmer 30B +30%, DeepSeek V4 Flash +586%), decode is at parity or better except Muse Glimmer (-5%), and bge-m3 embeddings are slower than llama.cpp (-29..-33%). The old Flash-Next row could not be reproduced (llama.cpp does not support that architecture).

### Changed (README)
- README intro rewritten (many model families, many quantization formats, efficient KV-cache compression; no longer presented as a fork), and a "Supported Quantization Formats" section in all three languages.

### Added (more quantization formats; see docs/QUANT_FORMATS.md)
- **gpt-oss experts beyond MXFP4**: Q4_0 / Q8_0 / Q5_1 (and Q4_K / Q5_K where the row width allows) decode through the core lane-geometry MoE (`LaunchMoeWaveGateUp` gained SwiGLU-OAI + per-expert biases; `device::SwigluOaiOne` is shared with the fused MXFP4 kernels) and the type-keyed routed GEMM. Q4_0 and Q8_0 experts match llama.cpp token for token on most prompts at -3..-4% speed. K-quants cannot encode gpt-oss experts (rows are 2880 wide), which the loader now says.
- **Flash-Next dense Q4_K / Q5_K / Q4_0 / Q4_1 / Q5_0 / Q2_K / Q3_K / IQ4_XS / IQ4_NL**: converted to Q8_0 at upload through the new shared host dequantizer (`core/compute/gemm/host_dequant.hpp`, every format in the row-dot registry plus the ggml host dequantizers).
- **Flash-Next routed experts in Q4_0 / Q2_K / Q3_K / Q6_K**: mmvq decode vectors and tiled routed GEMMs (the vendored mmq tiles already existed for them).
- **Shared registry gains Q3_K, IQ4_NL and IQ4_XS** (`core/quant/quant_traits.hpp`, checked against the ggml oracles by `tools/bench/quant_traits_check`). This also fixes embedding gathers of IQ4_XS-embedded models: a Qwen 27B all-IQ4_XS file used to abort with `unsupported token_embd type 23`, now 13.9 tok/s vs llama.cpp 14.0.

## v0.33.0 (2026-11-21)

### Changed (project renamed gufo -> MBufo)
- Code, targets and docs use the MBufo name: namespaces `mbufo::`, CMake targets / libraries `mbufo_*`, the `mbufo` binary, the `MBUFO_*` environment prefix, the `usage.mbufo` JSON block of API responses, `mbufo.service`. A legacy `GUFO_<X>` environment variable is still honored as `MBUFO_<X>` when the new name is unset. Upstream links and attribution to `gufo-org/gufo` are unchanged.
- Bench / check scripts no longer carry machine-specific paths, hosts or credentials: they take `MBUFO_REPO`, `MBUFO_MODELS_DIR` and `sudo -n`.


### Added (attention contract)
- `core/engine/attention_contract.{hpp,cpp}`: every engine model must implement `AttentionCapable` (attention geometry per layer group: kind softmax-GQA / MLA / linear-recurrent, heads, kv_heads, head_dim, window, sink, KV format; plus decode/prefill kernel origin core vs model-private with a mandatory reason). `EngineRegistry::Create` refuses an engine without it or with an invalid declaration (`EngineBackendInfo::attention = false` opts out). Core decode paths must be row invariant (row t of an n-row call == the row alone, bitwise); prefill row invariance is informational. Wired into gemma4, gptoss, llama, glimmer, qwen (27B + MoE), flash-next and deepseek (MLA, private with reason).
- `tools/bench/moe_contract_check/mc_test` now also checks the attention contract (`+gpu` runs the kernel conformance: row-chunk split-K decode is bit-identical batch vs single-row; `flash_wmma_large` prefill is reported as row dependent, which is not required).

### Changed (gemma4 decode)
- `RmsNormAddNorm`: the residual update that ends a layer and the next RmsNorm are one kernel (bit-identical; `GEMMA4_NO_FUSE_NORM=1` opts out). ~+0.7% E4B decode. A HIP-graph probe of the whole decode step gave 0% (eager 19.26 ms vs graph 19.26 ms/step on E4B; 17.25 vs 17.25 on 26B): the remaining gap to llama.cpp is GPU-side kernel/gap time, not launch overhead, so no graph was added.
- **qwen35moe decode MoE (+9~10%)**: the decode MoE kernel (one 256-thread block per slot, ~8 of 40 CUs busy, ~100 GB/s) is now a gate/up launch plus a down launch over many row tiles with 16-byte vector loads of Q4_K/Q5_K blocks, bit-identical to the old kernel. Qwen3.5-35B-A3B 53.6 -> 58.8 tok/s, Qwen3.6-35B-A3B 51.8 -> 56.7 tok/s, greedy text unchanged.
- **Row-dot layer (`core/quant/row_dot_traits.hpp`)**: one definition of the quantized inner product per packed format, shared by dense and MoE kernels. `quant::AllFormats` now registers 17 formats (adds Q4_1, Q5_0, Q5_1, Q2_K, IQ2_XXS, MXFP4, ROCmFP4 x2, ROCmFP3) and every registered format gets both reduction geometries (thread `DotRow`, wave `LaneDot`) through a generic fallback; tuned formats specialize (K-quant thread/tile decode, Q4_0/Q8_0/F16/BF16/F32 lane dots, MXFP4 block math, quantized-activation `QLane`/`QIntDot`/`QTail` for Q4_0 and Q8_0 with `core/quant/int_dot.hpp`). `device::WaveRowTileDot`, gpt-oss MXFP4 MoE, the K-quant WMMA multi-token GEMV, the Q8_1 multi-token / grouped-MoE kernels (Q4_0 and Q8_0 now one kernel template) and gemma4 single-token MoE decode (`moe_decode_wave.hip`) use it. Every migration is bit-identical to the previous kernel (old-vs-new tests compiled with the library's flags: `tools/bench/{row_dot,moe_decode,kquant,wave32,qdot}_check`); kernels whose migration changed floating-point results (QuantGemvSingle, GemvGateUpSwigluBatched, two legacy gemma4 kernels) were left as they were.
- **Long-context decode attention (qwen blocked-Q8, Gemma 4 global layers)**: the blocked-Q8 read of the Qwen engines ran one block per query head (16 blocks), about 15 GB/s at 32K (2.2 ms per layer, 60% of a qwen35moe decode step); Gemma's d = 512 global layers ran a per-key wave kernel at 55 GB/s (2.1 ms per layer at 28.7K). Both now use a row-chunk Split-K kernel: a row's split depends only on its own length (about 24-32 splits, never fewer than 128 keys per chunk), the key tiles are dealt to 4 waves per block with lane-per-key scores, and the waves fold in a fixed order through one LDS buffer, so a row gives the same result alone and inside a verify batch (tested bit for bit) and one HIP graph captured below 128 tokens stays valid. Qwen: core `blocked_splitk::AttentionBlockedSplitKRowChunk` (d = 256, any group size incl. 27B's 24/4 heads, batches wider than 8 rows run in groups, also the MTP/DFlash verify read); Gemma: `AttentionRowChunkF16Kernel` (n_tokens <= 8). Qwen3.5-35B-A3B Q4_K_M q8 KV, ms/token at 6K/16K/30K: 21.3/28.6/38.5 -> 17.6/18.6/19.4; Qwen3.8-27B at 16K 95.0 -> 78.0; Qwen3.5-9B at 6K 32.1 -> 29.7; Gemma 4 26B-A4B at 10K/23K 22.3/26.7 -> 20.2/21.7. Short contexts are unchanged in speed. The summation order differs from the old kernels, so greedy text can flip at near-ties (Qwen3.5-35B first differs at char 20 of a 6K sample, same content; Qwen3.5-9B, Qwen3.8-27B and Gemma at <= 2.6K produce identical text). Opt out: `MBUFO_QWEN_BLOCKED_NO_SPLITK=1`, `GEMMA4_NO_ROWCHUNK_ATTN=1`. Glimmer, llama and gpt-oss keep their kernels unchanged (the row-chunk code is a separate template instantiation).
- **Large-head WMMA flash prefill (`core/compute/attention/flash_wmma_large`, head_dim 256 / 512, any heads / kv_heads ratio incl. MHA, causal + exact window, F16 and blocked-Q8 KV)**: a head row of 256 / 512 does not fit one wave's registers, so every (head, 16-query block) group is served by head_dim / 128 waves that each own 128 dims of the QK reduction and of the output (partial S through LDS, summed in slice order, softmax redundantly per wave); 11-18 TFLOPS causal at 2K tokens. Wired in for the shapes that used scalar kernels: Gemma 4 E2B/E4B global (d512, 8 heads) and sliding-window (blocked Q8, exact window) layers, and Qwen3.5-35B-A3B (16 heads over 2 kv heads; the 27B tile kernels never served it). Prefill tok/s at 2K / 6K (llama.cpp b-latest in brackets): Gemma 4 E4B 887 / 444 -> 2240 / 2167 (2225 / 1994), E2B -> 4195 / 3968 (3498 / 3153), Qwen3.5-35B-A3B 1516 / 700 -> 2263 / 2266 (1106 / 1019) and 221 -> 2137 at 12K. `GEMMA4_NO_LARGE_WMMA=1`, `MBUFO_QWEN_NO_LARGE_WMMA=1` restore the scalar kernels. E4B decode also gained 3 ms/token by keeping the Q6_K embedding / LM head packed (it had been expanded to a 1.34 GB F16 copy): 23.5 -> 20.3 ms (49 tok/s; llama.cpp 59.8 - decode is still behind there).
- **Gemma 4 E2B / E4B (Q4_0 QAT) are served** (`gemma4` engine): per-layer embeddings (`per_layer_token_embd` Q6_K gather, F16 `per_layer_model_proj`, the per-layer `inp_gate` / `proj` / `post_norm` block applied before `layer_output_scale`, llama.cpp gemma4.cpp parity), shared KV layers (the last `shared_kv_layers` layers read layer `n_kv - 2` (sliding) / `n_kv - 1` (full)), scalar `head_count_kv` / per-layer `feed_forward_length` (E2B double-wide MLPs), Q6_K embedding / LM head through the multi-token WMMA kernel (`Q6KGemm`, 205-212 GB/s at the LM-head shape; no Q8 mirror of it). Next-token distributions agree with llama.cpp (E4B: p(top) 0.408 / 0.317 vs 0.418 / 0.319 on a story prompt, 0.993 vs 0.998 on code; E2B within a few points except one code prompt, 0.61 vs 0.95). Fixed on the way: the WMMA prefill attention kernels are compiled for 16 query heads (over 8 / 2 kv heads) and silently produced wrong results for any other head count (now gated), and generation did not stop at `<turn|>` for any gemma4 model (now a stop token). Global-layer decode attention for 8-head models (group of 4 / 8) uses the row-chunk kernel: E4B ms/token at 3K/12K/24K 86.6/266.6/504.1 (generic kernel) -> 24.3/26.0/27.7. Downloaded from `google/gemma-4-E4B-it-qat-q4_0-gguf` and `google/gemma-4-E2B-it-qat-q4_0-gguf` into a local models directory (`gemma-4-e4b`, `gemma-4-e2b`).
- **gpt-oss decode attention reads the blocked Q8 cache directly** (`blocked_splitk::AttentionBlockedSinkRowChunk`, d = 64 / 128, sink + optional window, row-chunk Split-K): the previous route dequantized the WHOLE cache into F16 staging every decode step (also for the window-128 layers) and then ran the F16 flash-sink kernel, ~3x the bytes. One layer, one token at 30K: 1340 -> 207 us (global), 625 -> 14 us (window 128); gpt-oss-20B Q4_K_M ms/token at 3K/11K/20K: 15.2/21.9/30.8 -> 13.6/14.6/15.5. The direct read is also closer to the double-precision reference (the F16 staging rounded K/V). `GPTOSS_NO_Q8_DIRECT=1` restores the staged route.
- **Gemma 4 sliding-window layers use the core row-chunk Split-K for n <= 8 rows** (Q8 blocks, d = 256; 38 -> 18 us per layer at 1K keys), and the global-layer kernel targets 30 splits (+5% at 28K). Gemma 4 26B-A4B ms/token at 3K/12K/26K: 19.4/22.8/27.7 -> 18.5/19.6/21.4. `GEMMA4_NO_ROWCHUNK_ATTN=1` restores both. Measured while at it: the Gemma LM head (Q8_0 token_embd, 784 MB) already runs at 228 GB/s, and the Q4_0 / Q8_0 Q-activation GEMV at LM-head shapes at 221 / 229 GB/s (`tools/bench/wave32_check/lm_ab.sh`), so there is nothing to tune there.
- **Glimmer DFlash draft keeps its Q6_K matrices packed** (`RowDot<Q6_K>` register tile decode, run through `QuantGemvMulti`; `MBUFO_DRAFT_NO_PACKED_Q6K=1` restores the F16 copies): the draft's ffn_down/attn_v were dequantized to F16 (2 B/weight, F16 `SmallGemm` at 69 GB/s for 16 rows); packed they are 0.82 B/weight at 145 GB/s, 3.9 ms -> 0.74 ms per ffn_down at 16 rows. DFlash on Glimmer UD-Q4_K_XL (q8 KV, greedy, 200 tokens): code 30.4 -> 34.5, prose 20.4 -> 23.5, list 68.5 -> 80.3, json 66.8 -> 77.1 tok/s; output text identical. The weights decode to exactly F16(reference) (122880 elements); `Traits<Q6_K>::kDecode` stays `kNone`, so no other engine's Q6_K routing changes.
- **qwen35moe is now a registry engine**: `QwenMoeEngineModel` wraps the Qwen runner, implements `MoeCapable` and is registered as an MoE engine; it refuses dense GGUFs and the dense `qwen3.8-27b` engine refuses MoE GGUFs.
- **MoE engine contract (`core/engine/moe_contract.hpp`)**: every MoE engine declares geometry, expert formats and kernel origin (`MoeCapable`); `EngineBackendInfo::moe` is enforced by `EngineRegistry::Create`, and `mbufo serve` validates the declaration at load for gemma4, gpt-oss, qwen35moe, Flash-Next and DeepSeek (logging one `[moe-contract]` line with the implied routed-expert bytes per token). Core-kernel engines must use formats the row-dot registry serves; private-kernel engines (Flash-Next, DeepSeek) carry a recorded reason.
## v0.32.0 (2026-11-20)
- **Muse Glimmer DFlash speculative decoding in serve** (`--speculative dflash2 --dflash-model <dflash-kquant.gguf>`): greedy requests speculate with a per-state draft session, others decode plainly. Pending-anchor flow (the last committed token stays unforwarded, so no bonus forward), 32-row batched verify with one head GEMM, multi-row draft scoring, draft weights kept packed (Q4_K) or F16 instead of F32 (propose 104 -> 33 ms). Default 15 draft tokens (16 verify rows = one WMMA token tile). Decode on `mbufo serve` (q8 KV, temperature 0): AR 13.0 -> prose 21.0 / fib 54.7 / json 44.4 / code 52.0 / zh 22.1 tok/s (llama.cpp DFlash: 17.3 / 54.4 / 43.2 / 39.2 / 18.8). Fixed an abort when the draft head scored Q5_K via `GemvBatched` (now `GemvDecode`).
- **K-quant GEMV in core**: single-token `QuantGemvSingle` (2 rows per wave share the activation load) and multi-token WMMA kernel (Q4_K/Q5_K, 2..32 tokens, in-register dequant; grouped 33..192 tokens through `GemvDecode`). Glimmer Q4 decode 12.0 -> 13.3 tok/s, short-prompt TTFT 0.25 s, and short prompts no longer dequantize the whole model. Env switches: `MBUFO_NO_SINGLE_GEMV`, `MBUFO_NO_MULTI_GEMV`.
- **WMMA flash attention (`flash_wmma_gqa`)**: S-transposed formulation with register-resident softmax, vectorized V transpose and 2 query blocks per block: 2.2-2.4x kernel speedup. Now shared by llama and gpt-oss prefill (head_dim 64/128, sinks, sliding window) together with the shared `PreDequant` layer-major prefill helper (llama layer-major prefill). Env switches: `LLAMA_NO_WMMA_PREFILL`, `LLAMA_NO_LAYER_MAJOR`, `LLAMA_PREFILL_CHUNK`, `GPTOSS_NO_WMMA_PREFILL`, `GPTOSS_PREFILL_CHUNK`.
- **DeepSeek V4 Flash**: `EngineRegistry` adapter (`engine_adapter`, registered as `deepseek_v4_flash`) plus registry pilot test; adapter, native and registry paths produce identical greedy tokens. Model, kernels and serve path unchanged.
- Validation: AR path (`--speculative off`) unchanged for Glimmer (same text, decode 13.2/12.9/12.7 tok/s at 108/2153/6347 context); non-greedy requests fall back to AR; streaming, multi-turn and 6.4K prompts checked. Speculation is not bit-identical to AR where top logits nearly tie (batched verify kernel vs single-token F32 path).
- DFlash through the multi-model `/admin/load` path validated on Glimmer UD-Q4_K_XL (load, draft rounds, 146/769 and 120/1134 accepted drafts, 30/20 tok/s on two non-quoted-prose prompts). Fixed: an omitted `max_draft_tokens` meant a zero draft limit (dflash2/mtp/dspark loaded through `/admin/load` ran every round with an empty draft and no speedup); it now falls back to the serve default.
## v0.31.0 (2026-11-19)
- **Muse Glimmer 30B on K-quant GGUFs (Q4_K / Q5_K / Q6_K / Q4_0)**:
  - Fixed the GPU memory fault on load of `Muse-Glimmer-30B-UD-Q4_K_XL`: the embedding kernel only decoded Q8_0/F16, prefill handed K-quant weights to a Q8_0-only dense GEMM (out-of-bounds read), and `GemvBatched` decoded every unknown type as Q4_0. Unknown types are now refused (`GemvBatched` aborts, core dispatch returns `Status::kUnsupportedType`) instead of producing garbage.
  - Decode 11.5~12.1 tok/s (Q8_0: 6.5~7.5; llama.cpp Q4: 11.9~13.4).
  - **Prefill 151 -> 503 tok/s** (6.3K cold prompt, 42.1 s -> 12.6 s, llama.cpp ~406 tok/s), greedy text unchanged: new core WMMA flash attention for head_dim 128 (`flash_wmma_gqa128`, any even GQA ratio, causal + sliding window, F16 or blocked-Q8 KV via an F16 staging plane); tiled-weight WMMA GEMM (`TiledF16Gemm`, 37~40 TFLOPS vs 12~25 for the row-major layout, whose 13~40 KB row stride starved the memory system) with a coalesced tiled dequant; prompts split evenly into 2048-token chunks (no short tail chunk); **layer-major prefill** (each layer's weights dequantized once for the whole prompt instead of once per chunk). Env switches: `GLIMMER_NO_WMMA_PREFILL`, `MBUFO_NO_TILED_GEMM`, `GLIMMER_NO_LAYER_MAJOR`, `GLIMMER_PREFILL_CHUNK`.
- **Shared decode attention (core)**:
  - `FlashSinkDecode` (lane-per-key split-K) is now `template<head_dim>` (64/128), sink optional; llama and Glimmer F16-KV decode use it. Decode at ~8.8K context: llama-3.1-8B 2.15 -> 9.14 tok/s, Glimmer Q4 3.63 -> 11.63 tok/s. `LLAMA_NO_FLASH_DECODE` / `GLIMMER_NO_FLASH_DECODE` restore the old path.
  - `blocked_splitk` (q8 / 4-bit KV) gets a GQA-grouped kernel (one wave serves a whole KV group, K/V read once; head_dim 128/256): llama-8B 8.8K 6.81 -> 9.25 tok/s, Glimmer 8.4K 9.03 -> 11.32 tok/s. `MBUFO_BLOCKED_SPLITK_LEGACY=1` restores the old kernel.
- **GPT-OSS decode**: lane-per-key flash-sink kernel (attention 70 -> 12.6 us/layer) fixes a latent bug where the attention sink was counted once per split when merging (context > 256 keys); dense attention weights decode from native Q5_0 (wq, wk) and Q4_K (wo) via new `gemv_narrow_quant.hip` instead of a lossy Q8_0 conversion (`GPTOSS_NO_NATIVE=1` to disable). 120B decode 43~47 -> 50~55 tok/s (llama.cpp tg128 56.4).
- **Core unification with enforced interfaces**: `core/quant/quant_traits.hpp` (one `Traits` per packed format, `QuantFormat` concept, `AllFormats` dispatch, exhaustive `DecodePath` / `PrefillPath` switches) behind `GemvDecode`, `QuantGemmPrefill`, `DequantRowsF16(Tiled)` and a single `EmbedGather` family used by gptoss, llama, gemma4, qwen 27B, flash-next and Glimmer (bit-identical to the previous per-engine kernels; scaled-embedding order preserved via `ScaledElement`).
- **Tooling**: `tools/bench/tool_ladder.py` (non-zero exit on failure), `tools/bench/regress` (same cold prompts on a base and a new binary across models, speed + text diff), float64-reference checks for dequant, quant dispatch, flash decode, blocked split-K, narrow quant, WMMA flash attention and the tiled GEMM.
- Validation: cross-model regress (llama-8B, gpt-oss-20B, Glimmer Q8_0/Q4_K_XL, Gemma-4 26B, Qwen3.8-27B, flash-next) shows identical greedy text and unchanged decode speed; the production Qwen3.8-Flash-Next path is unchanged.
## v0.30.0 (2026-11-15)
- **Heterogeneous Multi-Model Co-Residency & Dynamic Hot-Loading (`--multi-model`)**:
  - Unlocked full heterogeneous GGUF co-residency on a single unified port (`:8741` / `:8080`): multiple distinct model families (e.g., `Qwen3.8-Flash-Next` MoE + `Qwen3.8-27B` Dense + `Gemma-4-26B-A4B` + `Muse-Glimmer-30B`) can remain simultaneously loaded in Strix Halo Unified Memory (UMA) and serve concurrent requests via OpenAI `/v1/chat/completions` and Anthropic `/v1/messages` based on the request `"model"` ID or alias.
  - Added per-model runtime configuration on `POST /admin/load`, including custom `aliases`, context length (`max_context`), parallel session count (`session_count`), KV cache quantization (`kv_cache_quant`: `q8`/`fp16`/`fp8`), Vision `mmproj` sidecar, Speculative Decoding mode (`mtp`/`dflash2`/`dspark`/`off`) with `draft_model` sidecar, and primary model promotion (`set_default` / `POST /admin/default`).
  - Added zero-model standby mode: `mbufo serve llm --multi-model` can start without `--model` (~86 MiB RSS) and load/manage all models on demand via the Web UI or Admin API.
  - Refined UMA resident memory estimation and safety gate (`MBUFO_MULTI_SAFETY_MIB`, default 2048 MiB) with automatic LRU eviction of idle non-primary models when `"allow_evict": true`.
- **Embedded `/admin` Web UI Control Plane & Local GGUF Catalog**:
  - Built-in dark-mode management dashboard at `GET /admin` (also served by `LoadingResponder` during initial model startup).
  - Features a sticky Unified Memory & VRAM Gate bar with live per-model UMA segments and single-line hover fit/eviction preview, real-time per-slot session telemetry, recursive local GGUF catalog scanner (`GET /admin/catalog`, `MBUFO_MODELS_DIR`) with automatic `mmproj` and `MTP`/`DFlash2` sidecar pairing, and an interactive multi-model streaming Playground.

## v0.29.1 (2026-11-13)
- **Qwen3.8-Flash-Next Q8 KV Prefill Acceleration (131K Context)**:
  - Fixed quadratic redundant dequantization in chunked prefill: moved KV staging buffers from shared `Session` scope into per-layer `Session::AttentionState`. Each of the 9 full-attention layers now maintains its own buffer and `kv_stage_valid_` cursor, eliminating ~17M redundant token dequantizations across 30 chunks at 131K context.
  - Preallocated staging buffers directly to `max_context` during `CreateSession` (9 layers total ~1.125 GiB), avoiding frequent synchronous `hipMalloc`/`hipFree` calls and memory fragmentation during prefill.
  - Prefill speed with blocked Q8 KV reaches 1461~1471 tok/s at 123K/131K tokens (97.2% of native F16 baseline 1514 tok/s, up from 1246 tok/s; -14.4s wall time per turn).
  - Validation: passed `tool_ladder.py` context degradation benchmarks up to 128k context (23/24 pass, 100% on tool-calling accuracy).
- **Blocked KV In-Register F16 Dequantization (`MBUFO_KV_I8=2`)**:
  - `WmmaCausalAttentionKernel` gains `kBlkF16` in-place execution: reads K and V directly from blocked int8 (`q8`) or packed 4-bit (`q4`) caches and performs exact in-register F16 dequantization, eliminating context-sized F16 staging allocations entirely (~12-15 GiB GTT memory saved across 8 sessions).
  - Uses packed F16 instructions (`v_pk_mul_f16`, converting 8 codes per register) with single-rounding arithmetic bit-identical to the staging route.
  - Now the default for the Q8 KV codec (`MBUFO_KV_I8=2`). Yields +14.8% (Q8) and +16.0% (Q4) prefill throughput improvements over integer WMMA, maintaining bit-identical attention outputs across dense and sparse windows.
- **Mixed-Batch Attention & MTP Verification Alignment**:
  - Corrected packed mixed-batch attention for blocked Q8/Q4 rows: explicit `1/sqrt(head_dim)` scaling, omitted fused gate on blocked rows with post-launch `SigmoidMul`, and registered explicit codecs.
  - Speculative MTP verify chains now join packed attention by default (`MBUFO_MIXED_SPEC=1`), matching per-item baselines within 2e-6 on F16 KV and byte-for-byte on Q8/K4V4 while preserving 83-88% acceptance.
- **64-Row Verify-Batch Grouping (`MBUFO_VERIFY_BATCH_ROWS=64`)**:
  - Packaged verify cohorts up to 64 rows, eliminating multiple short ForwardBatch invocations per step that restreamed MoE experts.
  - Increased tokens per round from 2.52 to 3.17, reduced verify rounds by 20%, and increased aggregate C4 decode throughput from 88.5 to 96.5 tok/s (+9%).
  - Fixed `target_hidden` staging for chunked prefill items exceeding `max_speculative`.
- **Merged MTP Decode + Prefill Chunk & Wide ForwardBatch (`MBUFO_MIXED_MTP=1`)**:
  - Merged MTP decode with trailing prefill chunks: decoders execute an MTP step with the arriving prefill chunk riding the same verify pass (`Session::DecodeBatchWithChunk`, `DecodeBatchWithPrefillChunk`, `TryStepMixedMtp`), enabled by default.
  - Added wide `ForwardBatch` mode for trailing prefill chunks (rows > 64): row-wise execution runs `ForwardBody`'s fused arithmetic over every row (`WideMixer`, `WideFfn`, `WideChunkCore`). Fixed `MoeBatch` and `DenseBatch` for rows > 64 to use prefill GEMM/WMMA routes.
  - Mitigates decoder interruption during long prompt arrivals mid-decode: merged pass latency reduced from ~670 ms to ~523 ms, inter-token decode latency drops from 176-216 ms to 133-172 ms, and decoder token throughput during concurrent prefill increases by +33% (48 -> 64 tokens).
- **Disk Cache Linear Orphan Reclamation & Clean Shutdown**:
  - Replaced quadratic `DiskStore::Impl::Reclaim` component walks over ~400K-file stores with one-pass referenced file set indexing and O(log n) file lookups.
  - Reclamation on 99 GB / 405K-file cache finishes within 3 s of readiness (down from minutes of holding store mutex).
  - Added atomic stop flag in destructor; process stop exits in 2.3 s (resolves previous >45 s timeout and SIGABRT during service restart). Prompt restoration from disk tier verified across restarts (27K cached tokens).

## v0.29.0 (2026-11-10)
- **Gemma-4-12B dense bring-up (new usable GGUF)**: wired onto the existing gemma4 engine path (no dedicated serve backend yet); `bench` pp/tg dispatch; fixed an n>1092 prefill GPU fault (x_slab staged only max(qdim,hidden) while the MLP down-projection reads n*shared_ff - now max(qdim,hidden,shared_ff)); load-time K-quant->Q8 preconvert engages the WMMA Q8 prefill route (K-quant types used to fall through to hipBLAS) - pp512 158->778 tok/s, pp2113 122->462 tok/s, greedy generation byte-identical to the old path. Full-512 layers stay F16 (gemma4-wide limit).
- **Qwen3.5 family**: 35B-A3B verified on the existing qwen35moe path; Qwen3.8 template pin gate no longer misfires on Qwen3.5 geometry (name-based exemption, smaller 0.8/2/4/9/27B siblings keep the LegacyChatMl path). Known limit stands: stay under 60K tokens above 64K context (driver MODE2 reset risk).
- **Integration**: merge-all2 base plus q35a-onboard (35B-A3B docs, 12B engine/bench/fault-fix/Q8) and q35small-onboard (template fix); release binary builds clean.

## v0.28.0 (2026-11-09)
- **New usable GGUF (8 families)**:
  - Qwen3.6-35B-A3B MoE (Q6_K→Q8_0 load, HIP routed core with CPU reference and order-preserving split-K router GEMV; engine/bench path, no dedicated serve backend, no ladder pilot or draft yet).
  - GPT-OSS 20B/120B MoE (native MXFP4 routed GEMM with fused decode MoE/QKV/wo/router paths, zero-copy streaming upload and chunked H2D mirrors for 120B; serve text backend plus registry pilot, no speculative draft).
  - Muse Glimmer 30B (NeoX RoPE, W8A8/Q8_0 and MQB-first attention; serve backend with ATEM tools and kv-quant plus prompt path, DFlash end-to-end speculative draft).
  - Llama-3.1-8B dense GQA (serve text backend plus EngineRegistry pilot adapter, no draft).
  - Qwen3-Embedding-0.6B (dense Qwen attention path; served via POST /v1/embeddings single-prefill Embed, prefill-only so ladder/draft N/A).
  - bge-m3 encoder (XLM-R, CLS pooling, F16 hipBLASLt path with fused QKV, Q4_K_M loader and per-shape autotune; served via /v1/embeddings, prefill-only so no draft).
  - bge-reranker-v2-m3 cross-encoder (shared rerank scoring heads, padded ScoreBatch batching; served via /v1/reranking BERT dispatch, scoring-only so no draft).
  - Qwen3-Reranker yes/no head (served via /v1/reranking Qwen dispatch, scoring-only so no draft).
- **Faster than llama.cpp (gfx1151, same weights, greedy)**: flash-next prefill +52%; 35B prefill +52.5% with decode at parity-or-better; bge-m3 long-doc prefill +35~50%; Qwen3-Embedding long-doc +41~50%; reranker batched scoring +15% over target; GPT-OSS 120B prefill +62% with decode -17% (structural gap: decode stays memory-bound on this path, stated as-is).
- **ModelRouter + serve**: multi-model router over the L0/L1 EngineRegistry factory (adapters for 27B, flash-next, gemma4, glimmer, llama) with per-request `model` dispatch, empty-model → default, unknown-id rejection, free-memory gate with LRU eviction (`allow_evict:false` → 409) and drain-on-eject; new POST /v1/embeddings (cached single-prefill executor) and POST /v1/reranking (BERT+Qwen dispatch); ATEM/Gemma/Qwen tool-call mapping; Qwen `--kv-quant` explicit flag now overrides `QWEN_KV_QUANT`; serve backends for 27B, gemma4, llama, glimmer and gptoss.
- **Known limits**: qwen35 above 64K context should stay under 60K tokens (driver MODE2 reset risk); DSpark stays legacy; gemma4 full-512 layers stay F16; Glimmer DFlash sits at ~89% (E4 falsified as non-bug).

## v0.27.0 (2026-11-02)
- **Shared attention core (one dispatcher, three models)**: new attention dispatcher routes decode/prefill by KV layout — shared blocked-KV codecs with a WMMA prefill reader and a Split-K decode reader, plus a unified varlen mixed-batch attention interface. 27B attention layers, flash-next decode attention, and gemma4 SWA layers all resolve through it; F16 paths are untouched.
- **Shared GEMM core (sdot4, MoE, W8A8, narrow, quantize)**: wave32 sdot4 GEMV, fused/routed MoE, host-side 16-split W8A8 varlen GEMM, narrow-Q8 prequant scratch moved to caller arenas and shared with the flash Q8_1 prequantize core, and tiled quantize — relocated verbatim from the flash-next/gemma4 launchers into `src/core/compute/gemm`.
- **Three-model rewiring, byte-identical f16**: 27B decode GEMV, flash-next decode attention plus prefill W8A8, and gemma4 GEMM launchers now call the shared cores. Note: routing flash Q8_0 narrow decode GEMV through the shared sdot4 core regressed tg32 34.2 -> 30.6 tok/s (-10.6%) and was reverted in-unit; the MMQ Q8_1 route stays.
- **Unified speculative interface plus three draft backends**: a new draft-backend registry drives MTP propose/rollback for flash-next and gemma4 plus dflash2/dspark; flash-next speculative verify cohorts are capped to single-path rows (concurrent acceptance 0.640 vs single-path 0.630; plain cohorts keep the single launch bit-exact).
- **Serve backends**: the 27B serve path honors `QWEN_KV_QUANT` (q8 switch); new Gemma4 HTTP backend with blocked KV and native tool calls; the Gemma4 MTP sidecar is wired into HTTP decoding (`--speculative mtp --mtp-model`, pure-greedy `SpeculativeRound`, `multi_token_decode` capability).
- **MTP/DFlash2 unblocked under q8**: 27B supports DFlash2 speculative decoding with blocked-Q8 KV (verify appends to the blocked sidecars; continuation cache and serve disk identity carry them bit-exactly); gemma4 MTP drafts from a per-session F16 mirror of blocked KV rows, generalized to 4-bit grids (the Q4 draft reject is gone; DSpark stays legacy).
- **Validation**: release binary builds clean (`ninja mbufo`); short-sentence greedy smoke (temperature 0, spec off) byte-identical to the v0.26.1 binary on all three models; tool-calling ladder 4x21/21 green.

## v0.26.1 (2026-11-02)
- **Shared blocked-KV core (no more per-model KV rewrites)**: new `src/core/compute/attention/` library (`mbufo_core_blocked_kv`) holding the blocked KV codecs, writer, scalar direct reader (`blocked_kv`), WMMA prefill reader (`blocked_wmma`), and Split-K decode reader (`blocked_splitk`). Quantized KV is now a shared capability: Q8 blocked layout (32 elements + f16 per-32-block scale), 4-bit K/V grids, score-scale parameterized. F16 default paths are untouched everywhere.
- **flash-next routed to the shared core, zero regression**: `PrepareAttentionKv`/`QuantizeKvRows`/`AttentionKv` moved verbatim into the core; the model keeps thin forwarding wrappers. Measured on ROCmFP4-FAST-v2q8k (spec off, sessions 1): prefill-16K within +/-2% run noise, decode identical across f16/q8/Q4/V4.
- **gemma4 SWA layers on shared Q8 (full-512 layers stay F16)**: prefill -2.8% (1842 vs 1896 tok/s @16K, WMMA direct-read, no staging), decode -6.4% with the new shared Split-K reader (was -8.0% scalar). F16 output byte-identical to pre-move binary.
- **27B attention layers on shared Q8 (SSM layers untouched)**: decode direct-read, prefill reuses the F16 plane as staging (zero WMMA changes). Measured @16K: prefill -1.3%, decode -1.0%. `QWEN_KV_QUANT=q8` refuses speculative decoding explicitly; `QWEN_CTX` env overrides prompt context (default 4096 unchanged).
- **Benchmark method**: `mbufo prompt -v` (gemma4/27B) and serve-log `prefill_tps`/`decode_tps` (flash-next), all cache-miss, greedy.

## v0.26.0 (2026-11-01)
- **Gemma 4 26B-A4B engine (new supported model family, complement to the Qwen3.8 Flash-Next primary)**: a dedicated gfx1151 engine for Gemma 4 (Q4_0 weights, 30 layers, 128-expert MoE, hybrid sliding-window + full attention, MTP draft head). Full tool-calling recall through 24k context — the `tools_Ladder` suite is **15/15 PASS (0–16k, up to 23,986 tokens)** with flawless argument extraction; serves to the native 262k context with ~10.7 GiB KV and zero OOM. Prefill reaches **2444 tok/s** on p8k (vs llama.cpp 1323, +85%). Details: [docs/models/gemma-4-26b/BENCHMARKS.md](docs/models/gemma-4-26b/BENCHMARKS.md).
- **Gemma 4 MTP speculative decoding is now a net win (was a regression)**: after the async-GPU draft rewrite and a single-forward verify path, decode reaches **74–86 tok/s** — **+50% at long KV** (p2k 56.9→86.2, p8k 50.2→75.7 with `d=3`), up from the earlier 8–10 tok/s that lost to baseline. Best draft depth is `d=3` (highest net throughput, 1.74–1.78 accepted/round); `d=4` reaches the highest raw acceptance (1.98) at slightly higher verify cost.
- **Gemma 4 engine performance work**: Q8 prefill GEMM with one-time Q4→Q8 dense preconvert (eliminates 210 per-chunk dequant launches), fused decode GEMV family (batched gate/up/qkv for n≤8), fused norm/residual/epilogue kernels, Split-K flash-decoding attention, device-side greedy argmax, and a SWA sliding-window KV skip in the WMMA attention (p8k prefill 1321→1446 tok/s, byte-identical output). Deterministic decode fixed (in-place GEMV race + a missing vec-MoE memset).
- **Multi-model router (new, opt-in, in development)**: `serve llm --multi-model` hosts many GGUF models on one HTTP port, routed per request by its `model` field; the startup model is the default. New admin API on the same port — `GET /admin/models`, `POST /admin/load` (load at runtime), `POST /admin/eject` (drop at runtime). Each load runs a **free-memory gate** (`hipMemGetInfo`) against an estimate of resident bytes and, under pressure, **LRU-evicts** the least-recently-used non-default models (`allow_evict:false` fails with `409 insufficient_memory` instead); the default is never evicted. Ejecting frees GPU memory only after in-flight requests drain (shared_ptr lifetime). Without `--multi-model` the server is byte-for-byte the single-model build. This makes MBufo a high-concurrency mixed-batch **multi-model** inference engine.
- **`openai_chat` default-model routing**: a request with an empty `model` field now uses the dispatched (default) backend instead of a hard `400 missing_model`, so the router's default model is reachable without naming it.

## v0.25.7 (2026-10-28)
- **Upstream v0.26.0 catch-up wrap-up**: the full merge was reverted entirely because #758 (chunked DeltaNet rewrite) regressed gfx1151 FN FP4 prefill by 29-46% (measured 1243→857 tok/s@64K); switched to cherry-picking the safe small fixes #732 (accept neutral llama.cpp sampler fields) + #736 (`--served-model-name` repeatable). Pure compatibility fix, zero gfx1151 performance regression.

## v0.25.4 (2026-10-28)
- **Fixed `serve llm` silently ignoring `--sessions`/`-j` (real bug)**: the default-4 guard checked the wrong parser — `-j`/`--sessions` are parsed by the subcommand parser (`llm_parser`), but the guard queried `server_parser.WasSupplied("-j")` (which never sees the flag) → always concluded "not supplied" → forced `session_count=4`. Consequence: `serve llm -j 8` actually ran only 4 ways (`max batch_width=4`), the 5th+ stream fell to a second wave, TTFT showed a staircase cliff, and high-concurrency decode throughput was halved. Production `-j 4` was accidentally unaffected since the default is 4. Fix: the guard now queries `llm_parser`, which actually receives the flag.
- **gfx1151 measurements (FP4 + MTP, ctx 32K, before/after)**: `-j 8` now honestly reports `sessions=8`, `max batch_width=8`; the TTFT staircase is gone (all 8 streams ~165ms). True 8-stream decode total throughput: merge-lists **124.5 → 148.2**, fib **121.1 → 144.4**; decode now scales monotonically with concurrency (no more fake 4+4 saturation).
- **Upstream marketing-number comparison (same method: isolated prefill + summed per-stream decode_tps + greedy tg128)**: mixed 8-stream, my FP4 **158.5** beats upstream Q4's 127.02 (+25%); upstream's touted 194/245 come from **repetitive** scenarios (acceptance ~100%, upstream MTP commits longer chains on repetitive text), not mixed real-world numbers.

## v0.25.3 (2026-10-27)
- **Scheduler fairness, second cut: SRTF prefill selection + starvation decode-priority preemption (near-done gate)**. Fixes long prefills squeezing short-request TTFT (5-into-4 anti-starvation scenario), keeping greedy byte-identical throughout and not touching `cache::LeasedSlot` overbooking / busy cache entries / mixed-speculative steps (avoiding the three documented admission-nest death causes from v0.25.2). gfx1151 measurements (FP4 + f16 + MTP + sessions 4, same harness): fairness-A degradation ratio **160 → 7.32**, fairness-B **856 → 191** (short TTFT 3.4s → 0.7s), ITL unchanged, greedy-output sha comparison passes (24K prefill alone vs concurrent produce the same sha).
  - `PickPrefill()`: a near-done prefill with ≤1 chunk remaining is scheduled ahead of long-prefill continuation chunks (FIFO on ties).
  - Starvation decode-priority: while requests queue for a session slot, long prefill chunks are deferred and resident decode is drained instead (a completion frees its slot), so waiters get admitted as soon as any resident finishes; bounded to ≤32 rounds to prevent prefill starvation.
  - Near-done gate: preemption triggers only when some resident decoder is within ≤64 tokens of `token_limit` (slot about to free), avoiding pointless prefill delay when all residents are long-output decoders (this gate restored fairness-A from 76.5 back to 7.32).

## v0.25.2 (2026-10-27)
- **`serve llm` default changes (recommended values into the CLI)**: `--sessions` default 1→4, `--kv-quant` default f16→q8 (llm path only; tts/asr keep 1/f16; explicit `-j`/`--kv-quant` still wins). Based on gfx1151 (124G unified memory) measurements: q8 KV halves KV bytes with quality retained; sessions 4 fixes long prompts starving short requests (fairness-A degradation ratio 2950 → ~15); decode/prefill throughput unchanged (65.2→66.5, 1329→1337 tok/s); greedy output byte-identical verification passes.
- **New `MBUFO_MTP_GATE_P` env var (default 0 = off)**: MTP speculative-chain confidence early stop — truncate the chain when a draft position's top-1 candidate probability falls below the threshold. Measured on ROCmFP4-FAST: all thresholds 0.5–0.9 cost -26% decode TPS (this model's head has inherently low top-1 probability, so the chain is cut to 1–2 tokens while MTP overhead is still paid); hence off by default, kept as a tuning hook for future models. Verification math untouched; temp 0 output byte-identical (sha comparison passes).
## v0.25.1 (2026-10-27)
- **Fixed MTP speculative-decoding draft-acceptance collapse under high concurrency (root cause)**: gfx1151 concurrency benchmarking found that with MTP on, draft acceptance at batch_width>1 collapsed from ~85% single-stream to 39–49%, making concurrent decode throughput and stability lose to the upstream same-weights build. Same Q4_K_XL weights with only the binary swapped confirmed it was neither ROCmFP4 nor client-side measurement.
- **Root cause**: `qwen38_flash_next`'s mixed-batch attention (`WmmaMixedAttention`) folded the speculative verify chain into the packed WMMA kernel; that kernel reads the mixed decode/prefill row family, whose logits differ from the single-session path the MTP draft relies on (the "chunk family noise" documented in `docs/MIXED_BATCH.md`), so target argmax and draft disagreed and rejected en masse.
- **Fix**: the mixed-batch gate in `ForwardBatch` excludes speculative items (`std::any_of(... it.speculative)`) — batches containing speculative verify now take the legacy per-session attention cores (the verified-correct path); non-speculative (prefill/pure decode) batches still get the mixed-batch speedup. No effect on prefill/MoE/non-speculative concurrency.
- **gfx1151 measurements** (27B-Flash-Next Q4_K_XL + MTP, default env, temp 0 greedy, same-weights comparison): batch_width 2/3/4 acceptance **48.8/38.9/41.7% → 88.7/91.6/89.5%**, and no longer decays with batch size (upstream decays 95→82→68; this build stays steady ~90%); per-stream decode **27/22/19 → 49/37/33 tok/s**; aggregate throughput **97/111/133** overtakes upstream (70/105/112) at every width.

## v0.25.0 (2026-10-27)
- **New `MBUFO_NO_BATCHED_VERIFY` env var**: when set, speculative decoding switches to per-session serial verification (`use_batched_verification=false`); unset = batched verification, default behavior unchanged.
- **Background (high-concurrency MTP acceptance collapse)**: gfx1151 high-concurrency benchmarking found MBufo with MTP on saw draft acceptance at batch_width>1 collapse from 85% single-stream to 46–55%, making concurrent decode throughput and stability lose to the upstream same-weights build (upstream held 68–95%). Swapping only the binary with the **same Q4_K_XL weights** confirmed it was not the ROCmFP4 quantization but a regression in the fork's batched speculative verification path.
- **Mitigation effect** (same weights, same binary, same requests, only the switch toggled, temp 0 greedy): batch_width 2/3/4 acceptance **48.8/38.9/41.7% (ON) → 60.0/53.8/53.4% (OFF)**, roughly +10–15pt at every width; set `MBUFO_NO_BATCHED_VERIFY=1` to get this fallback.
- **Follow-up**: even with batched verification off, acceptance still trails upstream, and Flash-Next MTP uses a model-specific speculative engine (not the generic `speculative_verifier` path); the exact kernel line is not yet pinned down, left for later.

## v0.24.1 (2026-10-26)
- **Fixed 27B ROCmFP4 decode collapse with DFlash2 speculative decoding**: the speculative verify (batch≤8) weight matmuls went through `LaunchBatchedQuantGEMMFp32`, but ROCmFP4 was not included in the batch≤8 small-batch GEMM routing (neither `SupportsExactSharedProjection` nor `IsNativeWmmaQuant` listed FP4), so `batched_decode.cpp` fell to a per-row `LaunchGEMV` loop — re-reading the entire weights per token, making FP4 decode slower with spec on than off (short 5.8 vs spec-off 13.2).
- **Fix**: include `kQ4_0_ROCMFP4(_FAST)` in the verify batch≤8 routing — `SupportsExactSharedProjection` allows FP4, the `LaunchBatchedQuantGEMMFp32` batch≤8 branch allows FP4, and `LaunchKQuantSmallBatchByType` gains an FP4 case, reusing the existing `SmallBatchKQuantExactFp32GEMMKernel` (its `DecodeQuantSub16` already supports FP4 with `offset=0`, same as the verified IQ4_XS no-offset path). `IsNativeWmmaQuant` itself is unchanged, so prefill/MoE routing is unaffected.
- **gfx1151 measurements** (27B FP4 + DFlash2, cold KV, temp 0): decode short/prose/code/json **5.8/5.6/13.2/11.9 → 22.9/19.5/56.2/52.3 tok/s (+248–340%)**; acceptance completely unchanged (33.3/26.5/88.3/78.6%) → output correct. After the fix, FP4 dflash2 decode matches UD-Q4_K_XL (20.9/22.9/57.0/51.5), reversing the previous situation where FP4 with speculation was actually slower.

## v0.24.0 (2026-10-26)
- **Fixed 27B ROCmFP4 `half_prefill` correctness**: prefill runs **FP16 WMMA**; output is stable across different token counts for the same prompt. Verified: exact-repeat 29–2962 tokens all pass; WMMA vs fallback bit-identical character-by-character (batch 13–200); tool_ladder 72 cases up to 128K with **0 failures**.
- **ROCmFP4 prefill threshold lowered**: `UseQwen27bFp16Prefill` for FP4 from batch≥1024 down to **≥8** (Q4_K keeps 1024; `MBUFO_HALF_PREFILL_MIN_BATCH` overrides). Lets the in-kernel-decode FP16 WMMA cover nearly all prefill, avoiding the sub-threshold `dequant→BF16` full-weight re-decode path — short-prompt fixed cost **2.5s→1.55s**; 256–1023-token prefill **+63–79%**.
- **Magic dequant** (`PackHalves`): FP4 nibble→half2 now uses the `0x64646464` magic + `hfma2` (aligned with the flash-next `kFastCodebook` path), marginal prefill **+3–4%**.
- **DIAG dead-code cleanup**: removed accuracy-diagnostic leftovers; diff converges back to 4 files.

## v0.23.1 (2026-10-25)
- **Hooked up the ROCmFP4-FAST HIP kernels** (completing the prefill GEMM marked "not yet wired" in v0.23.0):
  - **Large-batch prefill**: `RoutedF16GEMMKernel` gains a FAST decode branch — FAST blocks (16B codebook codes + 1B UE4M3 scale) are expanded in `fetch_stage` via a perm LUT into Q8-shaped int8 codebook bytes, after which the whole Q8_0 dequant (1152 magic) + fp16 WMMA core is reused as-is; `WmmaExperts()` allows FAST down experts, so the entire MoE (gate/up Q4_K + down FAST) runs on fp16 matrix cores instead of falling back to generic `mul_mat_q`.
  - **Medium batch**: down experts FAST takes int8 MMQ (`load_tiles_rocmfp4_fast` + `vec_dot_rocmfp4_fast_q8_1_mma`, codebook LUT + UE4M3 scale, Q8_1 activations).
  - On gfx1151, int8 and fp16 WMMA peak at the same throughput (57.3 TFLOP/s, 1.00x), so prefill uses fp16, reusing the production `RoutedF16GEMMKernel` path.
- Performance (vs the UD-Q4_K_XL production baseline): prefill 1891/5041 tokens at **1563.7/1367.6 tok/s** (prod 1555.9/1323.6, +0.5%/+3.3%); decode 48.5 tok/s with no regression; 64k tool ladder Q4/Q8 both **30/30**; 12-question greedy faithful to the MMQ path (same fp16-rounding-level differences).
- `projection_ops_test` oracle fix: FAST scale uses `d=amax/127` (aligned with the kernel); added FAST mini/real-shape/FP64 oracle assertions.

## v0.23.0 (2026-10-24)
- **Ported the ROCmFP4 / ROCmFPx quantization family** (spec and reference implementation: agentionai/llama.cpp, MIT):
  - `GgmlType` gains `kQ4_0_ROCMFP4=100` (18B/32, dual UE4M3 scales), `kQ4_0_ROCMFP4_FAST=101` (17B/32, single scale = 4.25bpw), `kQ3_0_ROCMFPX=104` (14B/32 = 3.5bpw, 8 codes packed in 3 bytes).
  - CPU reference path: `DequantizeQ4_0_ROCMFP4[_FAST]`/`DequantizeQ3_0_ROCMFPX` + DotProduct + scale verification; codebook (E2M1 top tier 12→10 AMD tuning) and UE4M3 scale copied bit-for-bit from rocmfp4.c/rocmfpx.c; golden vectors generated directly by the reference implementation (bit-exact comparison).
  - NgramTable supports the type-104 table (PLE 3.5bpw); O_DIRECT unaligned 70B rows take the existing page-window read path, tests include unaligned offsets and counter identities.
  - Flash-Next loader whitelist allows ROCmFP4-FAST artifacts (experts/mixer/dense/ssm/ple); `cpu_ops` dequant dispatch gains the three types.
  - `tools/qwen-flash/rocmfp4_v2_repack.cpp`: offline v2-artifact Q6_K→Q8_0 repack (mbufo kernels do not accept Q6_K embedding/dense/routed; decoding uses mbufo's own `DequantizeQ6_K`, requantization follows q8_0 reference semantics, lossless with respect to Q6_K content).
- HIP kernels (down-experts FAST GEMV, prefill GEMM) not yet wired; loading and weight verification pass (v2q8 94.5G, sessions 2, 262144, MTP).

## v0.22.2 (2026-10-24)
- **Fixed 100% crash with blocked(q8) KV × MTP × 2+ concurrent decoding** (GPU page fault, addressing ~0x212000). Root cause: batched MTP catch-up (the cache-only projection in `MtpForwardBatch`) wrote draft K/V into the F16 draft cache, but under blocked KV that pointer is null, so the kernel wrote unmapped pages outright. Single sessions go through per-session `MtpForward` (which has a blocked branch), so production serial runs never hit it; two resident sessions switch to `DraftCatchUpBatch` and it always crashes. Fix: write into the blocked draft rows (`k_cache_kv`/`v_cache_kv`) according to `KvBlocked`, with codec/range/block bytes consistent with the single-session path.
- Defensive hardening: `RoundsGuard` (recursive mutex + outermost entry stream sync) serializes round submission — the pinned host staging (control/tokens/logits) is shared across sessions and read by work launched asynchronously.
- Verification: C2/C4@2K, C4@16K, **C4×250K four-way 262K concurrency** all with 0 errors 0 faults (before the fix, C2 crashed 100%); 64k tool ladder 6/6; stdbench no regression (decode 46.8 tok/s, 16K cache turn2 1.46s).

## v0.22.1 (2026-10-23)
- Merged upstream `gufo-org/gufo` v0.22.0 (v0.21.0 + v0.22.0, 14 commits total):
  - #714 indexer BF16 projections now sum in pure K order — token scores no longer depend on batch position / prefill chunk boundaries (near-tie top-k no longer picks a different key due to KV reuse).
  - #707 per-HIP-stream dedicated qfn_mmq scratch arena.
  - #350 opt-in YaRN long context; when YaRN is enabled KV is forced to f16 (the blocked Q8 kernel does not yet support YaRN frequency scaling).
  - #703 unseeded sampled MTP drafts priced at current decode occupancy.
- Snapshot header now carries both rope fields and `kv_format` (`payload_bytes` offset 112); `kSnapshotPayloadVersion` 19→20 (old snapshots always rejected).
- 64k tool-ladder regression: production config (`MBUFO_KV_WMMA=1 MBUFO_KV_I8=1 MBUFO_KV_V4=1`) **30/30**.


## v0.20.8 (2026-10-23)
- Fixed the **double-gate** on the blocked-WMMA path: `WmmaCausalAttentionKernel` already applies `SigmoidF(gate)` inside the kernel (kernel line 5583 notes "epilogue apply sigmoid output gate"), but after blocked-WMMA finished it fell into `executor.cpp:3088`'s `SigmoidMul` and got gated again — output shrank to ~1/4, corr 0.88, 64k tool calls 22/30 (27% failure). Fix: skip that `SigmoidMul` when WMMA ran (`wmma_used`) (the fused `AttentionKv` signature has no gate parameter and relies on it gating exactly once). The f16 early-return returns before `SigmoidMul` (single application inside the kernel, correct); decode (`rocm::Attention`, no gate) is unaffected.
- Fixed the K4V8 (`MBUFO_KV_Q4` without V4, K18/V34) GPU page fault (signal 6): the `AttentionQ8Gemm` fused-projection path hard-codes the 34-byte Q8_0 K block; K4 (18-byte K rows) wrongly entered `fused_projection` → 256 B overflow per token → out-of-bounds abort around 30k tokens. Fix: add `!KvKeyIs4Bit(...)` to the `fused_projection` switch (mirroring the V4 exclusion); K4V8 now takes `Dense` + `PrepareAttentionKv` (independent K/V block sizes, handles mixed layouts correctly).
- Verification (64k tool ladder N=10, `MBUFO_KV_WMMA=1 MBUFO_KV_I8=1`, fixed binary): K8V8 / K8V4 / K4V4 / K4V8 all **30/30**; production instance (`+MBUFO_KV_V4=1`) 9/9 pass. Prefill keeps WMMA speed (64k full prefill ~1350 tok/s; fused path ~990 tok/s).


## v0.20.6 (2026-10-22)
- Fixed continuity snapshots under `MBUFO_KV_V4` **using the key-row width (544 B) for value rows**: `ContinuationLayout` now takes key/value row widths separately (288 B for V4); capture/restore no longer reads past the value cache.
- Symptom: requests with prompt ≥ ~139k tokens (beyond `max_context × 288 / 544`) returned 200 and then the server SIGABRT'd with `Memory access fault ... Page not present` in the log; still reproducible with the decode copy disabled. Root cause: the value snapshot read 256 B extra per row, crossing the 72 MiB V-cache allocation at 154k.
- After the fix, a 154k prompt captures completely (snapshot 3.11 GB → 2.60 GB) and restores normally (turn2 0.32 s, correct answer). `kSnapshotPayloadVersion` 18 → 19; old snapshots auto-invalidate.
- Verification: 154k prefill + two-turn conversation, 154k snapshot restore, 16K cache tests all pass; `build/gpu-test` fails only `kernel_resources_test` (WMMA scratch baseline), unrelated to this fix.

## v0.20.5 (2026-10-22)
- Large dense projections during decode now read Q4_1 copies (`ssm_in/out`, `attn_qkv/out`, 20 B/block, 41% fewer bytes than Q8_0; prefill still uses Q8_0). `MBUFO_DECODE_Q4=0` switches to Q5_1 copies; `MBUFO_DECODE_Q5=0` disables copies (pure Q8_0).
- Measured (UD-Q4_K_XL, MTP on, pure decode 256 tok × 5 median): Q4_1 **47.68 tok/s** vs Q8_0 40.63 tok/s (**+17.4%**); 4 exact-answer questions unchanged; copies 1.56 GiB.

## v0.20.4 (2026-10-21)
- Prefill chunk tile is now tunable via `MBUFO_PREFILL_TILE` (default 4096, override without rebuild). Verified 8192 vs 4096 on 24K/48K prompts differs within noise (±2%), so the 4096 default stands.

## v0.20.3 (2026-10-21)
- Merged upstream `origin/main` v0.20.0 (incl. #699 MTP sampling overhead, #702 bench interruption fix). Resolved the `gpu_probe.cpp` argparse conflict; release + gpu-test all green.

## v0.20.2 (2026-10-21)
- Fixed small q8 prefills wrongly entering the fused projection and crashing config C: added a `q8_fused_ok` gate (`kv_format==kQ8` requires `n_tokens>=1024`). `attention_ops` passes in 33s; 28-token prefill output correct.

## v0.20.1 (2026-10-20)
- Decode adaptive key-tile splits (splitting narrow attention batches, `use_splits`). Overnight-restart A/B +6.9% (41.7→44.6 tok/s); config A decode mean 43.65.

## v0.20.0 (upstream base)
- Aligned with upstream v0.20.0; MTP default draft depth 5; #690 wide prefill fully on; F16 GEMM relaxed to `n_tokens==0`.

## Before v0.19.0 (fork mainline)
- **int8 WMMA**: blocked-KV causal prefill goes straight to int8 WMMA (`MBUFO_KV_WMMA`).
- **Q8 KV**: per-32-block scale (K34/V34 8-bit + scale@32, K18/V18 4-bit + scale@16).
- **4-bit KV**: `MBUFO_KV_Q4` (4-bit key), `MBUFO_KV_V4` (4-bit value pack 18B).
- **Mixed batch**: P0–P3 (envelope 32 sessions/1024 rows, MTP parity, mixed on by default).
- **MTP**: draft depth, ngram prefetch, sampling-overhead optimization.
- Only KV recommendation is `q8` (`--kv-quant fp8` removed; gfx1151 has no fp8 WMMA, and Q8 + Q4_1 copies already deliver +17% decode).

## Environment switch quick reference (config A = all on by default)
`MBUFO_KV_WMMA=1`, `MBUFO_KV_I8=1`, `MBUFO_KV_Q4=1`, `MBUFO_KV_V4=1`;
`MBUFO_DECODE_Q4/Q5` control decode copies; `MBUFO_PREFILL_TILE` controls prefill chunking;
`MBUFO_MIXED_BATCH=0` disables mixed; MTP `-d 5` (measured `-d 7` no gain, loader rejects `-d 9`).
# Changelog

Notable user-facing changes are recorded here. MBufo follows
[Semantic Versioning](https://semver.org/) under the compatibility policy in
[the release guide](docs/RELEASING.md).

## [0.22.0](https://github.com/gufo-org/gufo/compare/v0.21.0...v0.22.0) (2026-10-23)


### Features

* **platform:** add the net leaf ([#711](https://github.com/gufo-org/gufo/issues/711)) ([7c81965](https://github.com/gufo-org/gufo/commit/7c8196527ad02ac4c585a32b1131fab7e70509d0))
* **platform:** add the publish and prefault leaves ([#729](https://github.com/gufo-org/gufo/issues/729)) ([ddc31dc](https://github.com/gufo-org/gufo/commit/ddc31dc7685101b1d2336328a293b72fab0bed70))
* **platform:** add the shutdown_signal leaf ([#713](https://github.com/gufo-org/gufo/issues/713)) ([79c2dcc](https://github.com/gufo-org/gufo/commit/79c2dcc56f00c69d4085e52bde6d290b74a99ccd))


### Bug Fixes

* **cache:** free RAM before writing oversized checkpoints to disk ([#677](https://github.com/gufo-org/gufo/issues/677)) ([8a79230](https://github.com/gufo-org/gufo/commit/8a79230617490ff374b38edc002a8e68d241cf68))
* **qwen38-flash-next:** give each HIP stream its own qfn_mmq scratch arena ([#707](https://github.com/gufo-org/gufo/issues/707)) ([68ff41a](https://github.com/gufo-org/gufo/commit/68ff41a86f1e76bfd61ca85e47722ae78c17f05e))
* **qwen38-flash-next:** sum BF16 indexer projections in K order for every token ([#714](https://github.com/gufo-org/gufo/issues/714)) ([6c8b2ff](https://github.com/gufo-org/gufo/commit/6c8b2ff4c7d6c7c2e00835f84e6d4b4cee1c7226))
* **serve:** accept standard image detail values as automatic detail ([#722](https://github.com/gufo-org/gufo/issues/722)) ([9fa3645](https://github.com/gufo-org/gufo/commit/9fa36451facdf2b231d52afec72670a0fe2543b5))


### Performance

* **qwen38_flash_next:** price unseeded sampled MTP drafts at the decoding occupancy ([#703](https://github.com/gufo-org/gufo/issues/703)) ([1167a94](https://github.com/gufo-org/gufo/commit/1167a94475ad888534a99c9fb72401636cd9f7e7))

## [0.21.0](https://github.com/gufo-org/gufo/compare/v0.20.0...v0.21.0) (2026-10-22)


### Features

* **platform:** add the os_info leaf ([#709](https://github.com/gufo-org/gufo/issues/709)) ([3aa068b](https://github.com/gufo-org/gufo/commit/3aa068b419e6272482298c1c6daccafb122764fa))
* **qwen-flash:** opt-in YaRN context extension ([#350](https://github.com/gufo-org/gufo/issues/350)) ([2947624](https://github.com/gufo-org/gufo/commit/2947624b9e65f52d4b4fdd96297f39e040a0ed24))


### Bug Fixes

* **bench:** stop the benchmark server when startup is interrupted ([#702](https://github.com/gufo-org/gufo/issues/702)) ([53ebb51](https://github.com/gufo-org/gufo/commit/53ebb51ed0c0b24dbe7c1e35dce6c97d82740bfe))


### Performance

* **qwen:** reduce Flash-Next sampled decoding overhead ([#699](https://github.com/gufo-org/gufo/issues/699)) ([e060aee](https://github.com/gufo-org/gufo/commit/e060aeed923730b74ea3f4116c3c39de55741370))

## [0.20.0](https://github.com/gufo-org/gufo/compare/v0.19.0...v0.20.0) (2026-10-21)


### Features

* **cache:** add Qwen 27B AR and DFlash2 cache continuation ([#540](https://github.com/gufo-org/gufo/issues/540)) ([da5d5a2](https://github.com/gufo-org/gufo/commit/da5d5a2b237c654bc0523e33fdee10465240da0c))


### Bug Fixes

* **rocm:** let DeepSeek V4 Flash load when weights exceed the device pool ([#609](https://github.com/gufo-org/gufo/issues/609)) ([a7ca5f0](https://github.com/gufo-org/gufo/commit/a7ca5f0fc143203219dc71e079683d16642c6f15))
* **serve:** answer Expect: 100-continue before reading the body ([#686](https://github.com/gufo-org/gufo/issues/686)) ([f020bd3](https://github.com/gufo-org/gufo/commit/f020bd3a037d58aa42138ca11fa895524e43cdd6))
* **serve:** report no content for whitespace between parallel tool calls ([#676](https://github.com/gufo-org/gufo/issues/676)) ([9a9717c](https://github.com/gufo-org/gufo/commit/9a9717c1dae67a2623ba862b775bd9ba24633e0a))


### Performance

* **cache:** avoid repeated resets and full checkpoint lookups ([#680](https://github.com/gufo-org/gufo/issues/680)) ([887c38a](https://github.com/gufo-org/gufo/commit/887c38a17896d7c01095dfd0cf4b990378442846))
* **qwen-flash:** prefetch n-gram rows across cache checkpoints ([#683](https://github.com/gufo-org/gufo/issues/683)) ([62c840e](https://github.com/gufo-org/gufo/commit/62c840ee71cf203f2d1d0078f010bb0fec49b759))
* **qwen38_flash_next:** take the vector-load small projection path for F16 and BF16 weights ([#681](https://github.com/gufo-org/gufo/issues/681)) ([ae9ec69](https://github.com/gufo-org/gufo/commit/ae9ec6918350a97f78eeb680ae4ebf8fc0e9ad86))

## [0.19.0](https://github.com/gufo-org/gufo/compare/v0.18.0...v0.19.0) (2026-10-20)


### Features

* **serve:** report model, build, context, sessions and vision in /props ([#669](https://github.com/gufo-org/gufo/issues/669)) ([4862410](https://github.com/gufo-org/gufo/commit/4862410edc6852305e3b0f1b226332591fc56948))


### Bug Fixes

* **ci:** refresh the release app token after waiting for release checks ([#665](https://github.com/gufo-org/gufo/issues/665)) ([270b533](https://github.com/gufo-org/gufo/commit/270b53338829d25ea05dab633fb924621d9168f9))
* **ds4:** stop the batched greedy DSpark frontier before an accepted EOS ([#668](https://github.com/gufo-org/gufo/issues/668)) ([1b0a5a8](https://github.com/gufo-org/gufo/commit/1b0a5a845f18ad67fde0920d44785c2ffa1bd7d5))
* **qwen-flash:** store d*sum(q) as the q8_1 block sum ([#667](https://github.com/gufo-org/gufo/issues/667)) ([86730bd](https://github.com/gufo-org/gufo/commit/86730bda292fc15d8fbbb37cc89e1268431f3b48))


### Performance

* **qwen-flash:** let sampled requests use the small MTP draft head on multi-session servers ([#655](https://github.com/gufo-org/gufo/issues/655)) ([b6a671c](https://github.com/gufo-org/gufo/commit/b6a671c813f6ff35d9a2a0d2a57f59dad870c1a4))
* **qwen27b:** run verification attention rows &gt; 1 as wave64 with shared per-head steps ([#660](https://github.com/gufo-org/gufo/issues/660)) ([d1830de](https://github.com/gufo-org/gufo/commit/d1830de7df21815ace54ecc76df738ed04e7d5c7))
* **qwen38_flash_next:** price greedy MTP drafts at the decoding occupancy ([#664](https://github.com/gufo-org/gufo/issues/664)) ([2caf2a8](https://github.com/gufo-org/gufo/commit/2caf2a82f5620d8de77661cb64e5af1bed044a89))


### Documentation

* note Claude Code is unsupported with Qwen ([#672](https://github.com/gufo-org/gufo/issues/672)) ([8775189](https://github.com/gufo-org/gufo/commit/877518953c153b2aac57f7b77fc904e8540b1fde))

## [0.18.0](https://github.com/gufo-org/gufo/compare/v0.17.1...v0.18.0) (2026-10-19)


### Features

* **serve:** honor the Messages thinking budget ([#524](https://github.com/gufo-org/gufo/issues/524)) ([295f26c](https://github.com/gufo-org/gufo/commit/295f26ce63e93b288a47b1bb54d8d823a93e8c0d))
* **serve:** prepare the structured-output vocabulary before serving ([#638](https://github.com/gufo-org/gufo/issues/638)) ([e773094](https://github.com/gufo-org/gufo/commit/e77309421b0013d44d62ec0824be63c057a970e5))


### Bug Fixes

* **cache:** keep disk-cache snapshots out of the page cache ([#477](https://github.com/gufo-org/gufo/issues/477)) ([bff0eec](https://github.com/gufo-org/gufo/commit/bff0eec6f1eaaa5847d00712787153a3de78a4a0))
* **ci:** keep the devlab report when later jobs start ([#659](https://github.com/gufo-org/gufo/issues/659)) ([fbfc712](https://github.com/gufo-org/gufo/commit/fbfc712586c8972b2209bd6c13c69c8146311b81))
* **qwen-flash:** pin square-accumulation order in all HcCombineMoeF16Kernel instantiations ([#624](https://github.com/gufo-org/gufo/issues/624)) ([43b829d](https://github.com/gufo-org/gufo/commit/43b829d4dee5574d66fbd499640e56f40cbf4baa))
* **qwen:** reuse historical image preprocessing ([#645](https://github.com/gufo-org/gufo/issues/645)) ([f948ddd](https://github.com/gufo-org/gufo/commit/f948ddd371bf2a3f7360b7069fc703badbbc07ed))
* **serve:** reclaimable page cache is available in cgroup space ([#637](https://github.com/gufo-org/gufo/issues/637)) ([9e1afaa](https://github.com/gufo-org/gufo/commit/9e1afaaa4da0f36e3638ac88bf12b054d2a1114a))
* **tools:** preserve optional arguments in native calls ([#643](https://github.com/gufo-org/gufo/issues/643)) ([a802cc7](https://github.com/gufo-org/gufo/commit/a802cc77c795e26388e45cacec94aafcd69d12b4))


### Performance

* **flash-next:** reduce prompt and decode stalls ([#653](https://github.com/gufo-org/gufo/issues/653)) ([3462aa9](https://github.com/gufo-org/gufo/commit/3462aa96d0c02da3a6a511e0be197e186bd9f36a))
* **qwen:** fork the recurrent state across two buffers instead of copying it ([#650](https://github.com/gufo-org/gufo/issues/650)) ([95ba1ea](https://github.com/gufo-org/gufo/commit/95ba1eae63f62fd8a4576f6313ffa6be05f1e83b))

## [0.17.1](https://github.com/gufo-org/gufo/compare/v0.17.0...v0.17.1) (2026-10-18)


### Bug Fixes

* **cache:** reject capacity retries before reading payloads ([#636](https://github.com/gufo-org/gufo/issues/636)) ([778061d](https://github.com/gufo-org/gufo/commit/778061d453ff4cf863c47059f8ea63142c7f5ca1))
* **inference:** reduce Flash-Next cache and cold-prompt stalls ([#633](https://github.com/gufo-org/gufo/issues/633)) ([1f97092](https://github.com/gufo-org/gufo/commit/1f97092333af10f29887b098d9cb8a041610004a))


### Performance

* **qwen-flash:** copy repeated context into MTP drafts ([#613](https://github.com/gufo-org/gufo/issues/613)) ([8497711](https://github.com/gufo-org/gufo/commit/8497711eb154ecff55ef4119a01ace214149e276))
* **qwen-flash:** cut prefill and decode attention cost at depth ([#626](https://github.com/gufo-org/gufo/issues/626)) ([5a1669a](https://github.com/gufo-org/gufo/commit/5a1669a6c15129917a4e91b77bd36ddaa3e7b0d8))

## [0.17.0](https://github.com/gufo-org/gufo/compare/v0.16.0...v0.17.0) (2026-10-17)


### Features

* **serve:** prepare the Qwen vision sidecar before serving ([#616](https://github.com/gufo-org/gufo/issues/616)) ([0604e9e](https://github.com/gufo-org/gufo/commit/0604e9ebc41388ab610ed0bed198e49ef96a6a82))


### Bug Fixes

* **cache:** bound publication waits by observed prefill cost ([#621](https://github.com/gufo-org/gufo/issues/621)) ([e8e508f](https://github.com/gufo-org/gufo/commit/e8e508f51826c86d567ed3b7ea6bf2b1eaeb1ab5))
* **cache:** let disk eviction wait for startup orphan reclamation ([#625](https://github.com/gufo-org/gufo/issues/625)) ([78248de](https://github.com/gufo-org/gufo/commit/78248de23cc279b1a5d4443cef816a6059bde189))
* **serve:** keep the decimal spelling of integer JSON numbers ([#614](https://github.com/gufo-org/gufo/issues/614)) ([22e3676](https://github.com/gufo-org/gufo/commit/22e36769f9b25a57963a9215003eae0f5f9c15d6))
* **serve:** preserve cache reuse when tool choice changes ([#623](https://github.com/gufo-org/gufo/issues/623)) ([23d970d](https://github.com/gufo-org/gufo/commit/23d970d0ca0ef694dafec64131269f9c24590940))


### Performance

* **qwen-flash:** compact sparse attention selections once per row ([#622](https://github.com/gufo-org/gufo/issues/622)) ([baf5a1b](https://github.com/gufo-org/gufo/commit/baf5a1bbab5b99a8278c4869122fd173b205671b))

## [0.16.0](https://github.com/gufo-org/gufo/compare/v0.15.1...v0.16.0) (2026-10-16)


### Features

* **serve:** keep /health answering while the model and disk tier load ([#610](https://github.com/gufo-org/gufo/issues/610)) ([f6ca085](https://github.com/gufo-org/gufo/commit/f6ca085a5091eed23541cde6fa1ff282cbd4c68b))


### Performance

* **cache:** reduce long-context checkpoint overhead ([#615](https://github.com/gufo-org/gufo/issues/615)) ([f8be547](https://github.com/gufo-org/gufo/commit/f8be5474228095dd0eec6cec14cbc6ba7f070f90))
* **qwen-flash:** score MTP drafts over request vocabulary ([#603](https://github.com/gufo-org/gufo/issues/603)) ([51a8b00](https://github.com/gufo-org/gufo/commit/51a8b00d9dc5360688fc8642df94dfe1387ec2ca))


### Code Refactoring

* **serve:** move tool-call dialect parsing next to its renderers ([#592](https://github.com/gufo-org/gufo/issues/592)) ([b6ba33d](https://github.com/gufo-org/gufo/commit/b6ba33d48c7a2749a2e0b98e891a22e27d17cbdb))

## [0.15.1](https://github.com/gufo-org/gufo/compare/v0.15.0...v0.15.1) (2026-10-15)


### Bug Fixes

* **cache:** avoid artifact hashing for RAM-only Flash-Next ([#602](https://github.com/gufo-org/gufo/issues/602)) ([43ad9a5](https://github.com/gufo-org/gufo/commit/43ad9a5a7133dabc820a66a825247331c5503bf4))
* **cache:** repair flash-next functional cache regressions ([#596](https://github.com/gufo-org/gufo/issues/596)) ([ec69aa3](https://github.com/gufo-org/gufo/commit/ec69aa328ea78f00090c42a78034cc012eae151e))

## [0.15.0](https://github.com/gufo-org/gufo/compare/v0.14.0...v0.15.0) (2026-10-13)


### Features

* **serve:** accept IPv6 listen addresses ([#585](https://github.com/gufo-org/gufo/issues/585)) ([a690704](https://github.com/gufo-org/gufo/commit/a690704b99ce7f8b962e1b6004c07c7af24e0ce3))


### Bug Fixes

* **cache:** pin Flash-Next cache pages without compacting host memory ([#589](https://github.com/gufo-org/gufo/issues/589)) ([10c40b0](https://github.com/gufo-org/gufo/commit/10c40b0d09b6a58f0932c1f73e08318647b75474))
* **serve:** accept response schemas without additionalProperties ([#582](https://github.com/gufo-org/gufo/issues/582)) ([c406e40](https://github.com/gufo-org/gufo/commit/c406e40e97fcee008e47e3447b71f82066def6a7))


### Performance

* **qwen-flash:** speed up wide prefill kernels ([#571](https://github.com/gufo-org/gufo/issues/571)) ([a33e989](https://github.com/gufo-org/gufo/commit/a33e989cf49e533e3cb591a9f0483c67c590ba50))

## [0.14.0](https://github.com/gufo-org/gufo/compare/v0.13.0...v0.14.0) (2026-10-13)


### Features

* **cache:** wire Flash-Next serving to the component cache ([#573](https://github.com/gufo-org/gufo/issues/573)) ([058d6e8](https://github.com/gufo-org/gufo/commit/058d6e80c21089b8e3af76b6ae3c7b31a01d541f))
* **rocm:** managed-alloc fallback ([#460](https://github.com/gufo-org/gufo/issues/460)) ([248d902](https://github.com/gufo-org/gufo/commit/248d902e206be118216d8a3627718824816b0ab2))


### Documentation

* update readme ([#574](https://github.com/gufo-org/gufo/issues/574)) ([8d4e1a2](https://github.com/gufo-org/gufo/commit/8d4e1a2b74c94752b9b16b1dda153cbf52638443))

## [0.13.0](https://github.com/gufo-org/gufo/compare/v0.12.0...v0.13.0) (2026-10-12)


### Features

* **serve:** exit as device_lost when generation stops making progress ([#541](https://github.com/gufo-org/gufo/issues/541)) ([2b4daed](https://github.com/gufo-org/gufo/commit/2b4daede679e4fd46cc77e5658606306ed5ed2f0))


### Bug Fixes

* **serve:** accept a boolean or null stream on compatibility routes ([#544](https://github.com/gufo-org/gufo/issues/544)) ([ccf3463](https://github.com/gufo-org/gufo/commit/ccf3463f028bc97e5082cb2c612cf40da9cf77c4))
* **serve:** honor cache_prompt on raw completion routes ([#557](https://github.com/gufo-org/gufo/issues/557)) ([956f3d6](https://github.com/gufo-org/gufo/commit/956f3d62386a80d327aea9610310fef105c31b95))


### Performance

* **qwen-flash:** use 128 n-gram readers as documented ([#551](https://github.com/gufo-org/gufo/issues/551)) ([f37fb01](https://github.com/gufo-org/gufo/commit/f37fb012281bbd58054b1082933153bbec303106))


### Documentation

* **cache:** warn that the automatic RAM budget ignores later co-resident servers ([#556](https://github.com/gufo-org/gufo/issues/556)) ([113d42f](https://github.com/gufo-org/gufo/commit/113d42fbfecd57b3b18126a22e62a04dd4a4b51d))
* **qwen-flash:** record rejected fork prefill kernels ([#565](https://github.com/gufo-org/gufo/issues/565)) ([1834991](https://github.com/gufo-org/gufo/commit/1834991317745b095ea42fc21370d594fabd519c))

## [0.12.0](https://github.com/gufo-org/gufo/compare/v0.11.0...v0.12.0) (2026-10-11)


### Features

* **cache:** add Flash-Next continuation adapter ([#536](https://github.com/gufo-org/gufo/issues/536)) ([95d7619](https://github.com/gufo-org/gufo/commit/95d76191e9d2cd434bc13defb971bf26e3c9e3f0))
* **serve:** accept image blocks in Messages user turns and tool results ([#510](https://github.com/gufo-org/gufo/issues/510)) ([6a1b136](https://github.com/gufo-org/gufo/commit/6a1b136aba5982e5a35c628824f2380280766d46))
* **serve:** implement /v1/messages/count_tokens ([#512](https://github.com/gufo-org/gufo/issues/512)) ([8ca0c4a](https://github.com/gufo-org/gufo/commit/8ca0c4a0b06310b522cb045a0ed820e635204845))


### Bug Fixes

* **json:** keep mixed string and number enum values reachable ([#535](https://github.com/gufo-org/gufo/issues/535)) ([d8efa54](https://github.com/gufo-org/gufo/commit/d8efa542cf5a991bf5fd293cba2602e8605529ac))
* **qwen:** keep Flash-Next snapshots within device headroom ([#549](https://github.com/gufo-org/gufo/issues/549)) ([eada056](https://github.com/gufo-org/gufo/commit/eada0564b000a8e630118d10dbdd5bfcd6dc13d7))
* **serve:** exclude cache reads from Messages input_tokens ([#530](https://github.com/gufo-org/gufo/issues/530)) ([2a3b09e](https://github.com/gufo-org/gufo/commit/2a3b09e187208c3895eee7391ca0a6a3179a2efc))
* **serve:** keep listening WebSocket clients connected past the idle timeout ([#527](https://github.com/gufo-org/gufo/issues/527)) ([15ecb0c](https://github.com/gufo-org/gufo/commit/15ecb0c2ce5d98e49423a2cab7eb148754488d44))
* **serve:** name max_completion_tokens in its Chat validation error ([#545](https://github.com/gufo-org/gufo/issues/545)) ([fc760f2](https://github.com/gufo-org/gufo/commit/fc760f2075cf6b812089794b69feaa66597cd8af))
* **serve:** refuse images before reading when model is text-only ([#550](https://github.com/gufo-org/gufo/issues/550)) ([3323e7c](https://github.com/gufo-org/gufo/commit/3323e7c789e7cdf56466602e032e24e8c01df0a8))
* **serve:** reject HTTP header names that are not tokens ([#533](https://github.com/gufo-org/gufo/issues/533)) ([da827bd](https://github.com/gufo-org/gufo/commit/da827bd244fe277913bd9f98801b0117e02748ac))
* **serve:** report non-string models and documented reasoning efforts in Chat errors ([#546](https://github.com/gufo-org/gufo/issues/546)) ([8fa2369](https://github.com/gufo-org/gufo/commit/8fa2369f3de015a2281f86428b4b1eac30078c50))
* **serve:** stream native tool-call arguments incrementally ([#534](https://github.com/gufo-org/gufo/issues/534)) ([0377339](https://github.com/gufo-org/gufo/commit/037733911b8526b45ddcdf35df96508eea4fe25b))


### Documentation

* **cache:** note the final user turn an unchanged retry prefills ([#552](https://github.com/gufo-org/gufo/issues/552)) ([d03c8fc](https://github.com/gufo-org/gufo/commit/d03c8fcc8309e949357f9bba8d6a5fc1a1eebd3f))
* **server:** allow top_p zero and scope cache_prompt to its endpoints ([#548](https://github.com/gufo-org/gufo/issues/548)) ([d0f7c3a](https://github.com/gufo-org/gufo/commit/d0f7c3a023a11af81161264eeb24e9a97aa7498a))

## [0.11.0](https://github.com/gufo-org/gufo/compare/v0.10.0...v0.11.0) (2026-10-10)


### Features

* **cache:** add committed HIP backing and transfer pools ([#504](https://github.com/gufo-org/gufo/issues/504)) ([e6c850d](https://github.com/gufo-org/gufo/commit/e6c850d3df61578bf878db2ad1fc96266d8bc07d))
* **cache:** define disk manifests and metadata startup index ([#507](https://github.com/gufo-org/gufo/issues/507)) ([9024101](https://github.com/gufo-org/gufo/commit/9024101b12a59ffe8e067dfad25250236f57d1b9))
* **cache:** preserve borrowed rows while slots are idle ([#505](https://github.com/gufo-org/gufo/issues/505)) ([525d9c4](https://github.com/gufo-org/gufo/commit/525d9c4dbd4b126ed092bad2c736382392a8a4a1))
* **cache:** publish checkpoints with crash-safe recovery ([#509](https://github.com/gufo-org/gufo/issues/509)) ([d65addf](https://github.com/gufo-org/gufo/commit/d65addfb0ea246726640f1d149c6960fca5adbb9))
* **cache:** select and evict resident and durable checkpoints ([#517](https://github.com/gufo-org/gufo/issues/517)) ([92aaed5](https://github.com/gufo-org/gufo/commit/92aaed5d30cd82e5730e43be3501775b77c26e5e))
* **cache:** stream checkpoints through bounded transfer pieces ([#515](https://github.com/gufo-org/gufo/issues/515)) ([081e8a0](https://github.com/gufo-org/gufo/commit/081e8a048afe6611517fcac86c6c2e759f45e021))


### Bug Fixes

* **cache:** keep a live frontier when a branch restores its borrowed checkpoint ([#476](https://github.com/gufo-org/gufo/issues/476)) ([7def5ad](https://github.com/gufo-org/gufo/commit/7def5adcb8b2e13262eeed8bfc98d81a040cd84f))
* **ci:** match GitHub anchors and relative links in the docs check ([#528](https://github.com/gufo-org/gufo/issues/528)) ([b869dd0](https://github.com/gufo-org/gufo/commit/b869dd056f6d068839858c96eb34c20d2479fcf7))
* **ci:** require exact dependency inventory rows ([#531](https://github.com/gufo-org/gufo/issues/531)) ([3f53952](https://github.com/gufo-org/gufo/commit/3f53952e9ee68e3a64828a752d7bbac322135a58))
* **gguf:** decode 8- and 16-bit integer metadata arrays ([#532](https://github.com/gufo-org/gufo/issues/532)) ([3fac1bb](https://github.com/gufo-org/gufo/commit/3fac1bb51c97ef3606bf0bc662bf778344414cb4))
* **qwen-image:** stage weight uploads through pinned buffers ([#499](https://github.com/gufo-org/gufo/issues/499)) ([eb91daa](https://github.com/gufo-org/gufo/commit/eb91daa2b8ae2b2e35c11dc26c1cb08becb972cf))
* **serve:** log the cause of generic generation failures ([#520](https://github.com/gufo-org/gufo/issues/520)) ([b0af357](https://github.com/gufo-org/gufo/commit/b0af357b34a7b34055a155eb77168a4b10d6b0b2))
* **serve:** preserve images in tool results ([#506](https://github.com/gufo-org/gufo/issues/506)) ([5f0b194](https://github.com/gufo-org/gufo/commit/5f0b19403b1b9cecb018db2c39b9272daf6c0ab2))


### Performance

* **qwen-flash:** faster decode kernels ([#518](https://github.com/gufo-org/gufo/issues/518)) ([7e4621c](https://github.com/gufo-org/gufo/commit/7e4621c37079ab1bc62c1fd07ca03c37b85831cc))


### Documentation

* **cache:** mark implemented cards done in the card index ([#526](https://github.com/gufo-org/gufo/issues/526)) ([a41e88d](https://github.com/gufo-org/gufo/commit/a41e88da229441f31b49cef5ea1cbfc5f2704dc3))


### Code Refactoring

* **cache:** add coherent prefix index and lookup ([#500](https://github.com/gufo-org/gufo/issues/500)) ([e17e2d1](https://github.com/gufo-org/gufo/commit/e17e2d1dd1d05c0be14f0e9cc309a82f510de68d))
* **cache:** add common adapter contracts and fake adapter ([#493](https://github.com/gufo-org/gufo/issues/493)) ([c875a5b](https://github.com/gufo-org/gufo/commit/c875a5bd37eb390b1e08383459882085ce193a3b))
* **cache:** add resource ledger and transactional reservations ([#496](https://github.com/gufo-org/gufo/issues/496)) ([c8d3ab5](https://github.com/gufo-org/gufo/commit/c8d3ab550d20df3e5b3d244318e8c4757625dd5a))
* **cache:** add shared chunks and checkpoint provenance ([#498](https://github.com/gufo-org/gufo/issues/498)) ([087c192](https://github.com/gufo-org/gufo/commit/087c192d9f74b8557646699d6fc55bc23b37f25e))
* **cache:** add slot leases and transactional mutation guards ([#501](https://github.com/gufo-org/gufo/issues/501)) ([7035ebb](https://github.com/gufo-org/gufo/commit/7035ebbf70489bdc469dc1c701fea5295757297e))
* **cache:** port retention policy and replayable events ([#503](https://github.com/gufo-org/gufo/issues/503)) ([51ceefc](https://github.com/gufo-org/gufo/commit/51ceefc1989cb8689008628f64c1d3b988df7d5c))

## [0.10.0](https://github.com/gufo-org/gufo/compare/v0.9.1...v0.10.0) (2026-10-09)


### Features

* **serve:** support tools and streaming on /v1/messages ([#469](https://github.com/gufo-org/gufo/issues/469)) ([50900eb](https://github.com/gufo-org/gufo/commit/50900eb717925cc8e85ed952e1a75e522958a7f6))


### Performance

* **ds4:** keep the 8-row IQ2 gate/up tiles out of scratch ([#482](https://github.com/gufo-org/gufo/issues/482)) ([e9b0f0b](https://github.com/gufo-org/gufo/commit/e9b0f0b34b41b1968dcf6eb2f215cbfd53ae4ebe))
* **qwen-flash:** accelerate prefill and MTP catch-up ([#485](https://github.com/gufo-org/gufo/issues/485)) ([fd747a5](https://github.com/gufo-org/gufo/commit/fd747a51951ccd09eda20de5c34313670dc9b9d3))
* **qwen-image:** unroll the fused attention value halves ([#481](https://github.com/gufo-org/gufo/issues/481)) ([b2438a4](https://github.com/gufo-org/gufo/commit/b2438a4a12717cd0970b46bb293875eaf31d9839))


### Documentation

* **cache:** add cache redesign implementation cards ([#489](https://github.com/gufo-org/gufo/issues/489)) ([d221a01](https://github.com/gufo-org/gufo/commit/d221a01c74052737a04148ef86a47e1db3e270b7))
* **cache:** propose continuation cache redesign RFC ([#488](https://github.com/gufo-org/gufo/issues/488)) ([b3facce](https://github.com/gufo-org/gufo/commit/b3facce1180e4bb44ac25c8f8a0fee348ae36da9))

## [0.9.1](https://github.com/gufo-org/gufo/compare/v0.9.0...v0.9.1) (2026-10-08)


### Bug Fixes

* **cache:** drop the fixed 1 GiB cap on automatic disk staging ([#473](https://github.com/gufo-org/gufo/issues/473)) ([b39c530](https://github.com/gufo-org/gufo/commit/b39c530e70e87f4340e2230a155fd16d066d19f3))


### Performance

* **hip:** keep prefill GEMMs spill-free on clang 23 ([#459](https://github.com/gufo-org/gufo/issues/459)) ([f17e37b](https://github.com/gufo-org/gufo/commit/f17e37b8bb7df5fb83ea7ce6d4dc4ef6d6677253))
* **qwen-flash:** 4096-token prefill chunks with an overlapped n-gram gather ([#470](https://github.com/gufo-org/gufo/issues/470)) ([47b6391](https://github.com/gufo-org/gufo/commit/47b639159315fcdba17e6a144d67e273de9ead6e))


### Code Refactoring

* **qwen:** centralize control-token literals in one header ([#464](https://github.com/gufo-org/gufo/issues/464)) ([7701ba7](https://github.com/gufo-org/gufo/commit/7701ba769f454a580ffcbaa29538d65e7f33b38c))

## [0.9.0](https://github.com/gufo-org/gufo/compare/v0.8.1...v0.9.0) (2026-10-07)


### Features

* **server:** add opt-in --trace for text request content ([#458](https://github.com/gufo-org/gufo/issues/458)) ([ba97a2b](https://github.com/gufo-org/gufo/commit/ba97a2b33f3ab0ca3864b9b7b51c62dff199268f))


### Bug Fixes

* **cache:** exclude free CMA pages from the automatic RAM budget ([88d2139](https://github.com/gufo-org/gufo/commit/88d213943e4f97c292f1561ccae32bb42e2b35c3))
* **cache:** keep learned branch points under RAM pressure ([#466](https://github.com/gufo-org/gufo/issues/466)) ([7da04cd](https://github.com/gufo-org/gufo/commit/7da04cd37f70eb1c455fae7ceb2306f0cbbf4173))
* **serve:** default the per-client queue cap to --max-pending ([#467](https://github.com/gufo-org/gufo/issues/467)) ([04205d4](https://github.com/gufo-org/gufo/commit/04205d44611fdccca2be0ae70e685894fbd0d19a))
* **server:** hoist mid-conversation system messages to the leading block ([#449](https://github.com/gufo-org/gufo/issues/449)) ([05688f9](https://github.com/gufo-org/gufo/commit/05688f94aec4ecae21ea9be0d9eb5c6516e18829))


### Performance

* **qwen-flash:** reduce prefill work at long context ([#463](https://github.com/gufo-org/gufo/issues/463)) ([33d1b20](https://github.com/gufo-org/gufo/commit/33d1b208a72e9664fdc1267ae1c0d465cfb9b8f9))
* **qwen:** avoid flash-next prompt checkpoint copies ([#445](https://github.com/gufo-org/gufo/issues/445)) ([82711d8](https://github.com/gufo-org/gufo/commit/82711d8c8ceb8bda9024914b6e7ac8495ba41742))

## [0.8.1](https://github.com/gufo-org/gufo/compare/v0.8.0...v0.8.1) (2026-10-06)


### Bug Fixes

* **server:** keep tool calls in native model syntax ([#441](https://github.com/gufo-org/gufo/issues/441)) ([21d6e64](https://github.com/gufo-org/gufo/commit/21d6e64f137f6bcbc5a8bf63f900cab648188df7))
* **server:** remove leading answer blank lines after reasoning ([#446](https://github.com/gufo-org/gufo/issues/446)) ([4ec92f2](https://github.com/gufo-org/gufo/commit/4ec92f2d48bf594503f06917a5d96e9da2978aa7))
* **vision:** accept image histories within model context ([#447](https://github.com/gufo-org/gufo/issues/447)) ([167bad6](https://github.com/gufo-org/gufo/commit/167bad69e8ac45f0fdf4bb376959a10caca2844c))

## [0.8.0](https://github.com/gufo-org/gufo/compare/v0.7.1...v0.8.0) (2026-10-05)


### Features

* OpenAI Responses compatibility ([#434](https://github.com/gufo-org/gufo/issues/434)) ([d921a4b](https://github.com/gufo-org/gufo/commit/d921a4bd956424241e3e050cf981023b5b81e475))

## [0.7.1](https://github.com/gufo-org/gufo/compare/v0.7.0...v0.7.1) (2026-10-05)


### Bug Fixes

* **cache:** keep the stable checkpoint before replaced trailing user context ([#407](https://github.com/gufo-org/gufo/issues/407)) ([3d73237](https://github.com/gufo-org/gufo/commit/3d732377e5ac257fa3f1a59f57a17163e65763b5))
* **serve:** accept the reasoning fields Claude Code sends to /v1/messages ([#405](https://github.com/gufo-org/gufo/issues/405)) ([56383be](https://github.com/gufo-org/gufo/commit/56383be0718ea0ce203fc42a55581304f0bbc253))
* **serve:** preserve active disk-cache writes during startup ([#392](https://github.com/gufo-org/gufo/issues/392)) ([207bb4e](https://github.com/gufo-org/gufo/commit/207bb4e0bf6cd0c666674794ec1f0dcf0eb49cb9))
* **serve:** reclaim output capacity from abandoned streams ([#394](https://github.com/gufo-org/gufo/issues/394)) ([d85fb0f](https://github.com/gufo-org/gufo/commit/d85fb0fcd3fb906ea845f6e1404222d686b74e07))
* **server:** end DeepSeek tool output after the call block ([#397](https://github.com/gufo-org/gufo/issues/397)) ([0df6ba3](https://github.com/gufo-org/gufo/commit/0df6ba3e1b5eade79782aacac559a02ea5468c2b))
* **server:** keep DeepSeek client markup as content, as llama.cpp does ([#420](https://github.com/gufo-org/gufo/issues/420)) ([a72fc1e](https://github.com/gufo-org/gufo/commit/a72fc1e58c8d4784e7b824b4aad93a76b5a197b1))
* **server:** keep tool-call framing out of assistant content ([#400](https://github.com/gufo-org/gufo/issues/400)) ([d910b92](https://github.com/gufo-org/gufo/commit/d910b92f9d722ee4a0ed8770c16749dea472afe2))
* **server:** preserve literal reasoning tags when thinking is disabled ([#391](https://github.com/gufo-org/gufo/issues/391)) ([6c0d493](https://github.com/gufo-org/gufo/commit/6c0d493eb3cbcbc8571648260d952a3198fab784))


### Performance

* **qwen-flash:** faster prefill projections, attention and indexer ([#421](https://github.com/gufo-org/gufo/issues/421)) ([653a318](https://github.com/gufo-org/gufo/commit/653a31830447be5068a448a0284e43669d52f436))
* **sampling:** skip vocabulary blocks that cannot change the selected tokens ([#415](https://github.com/gufo-org/gufo/issues/415)) ([b945d0a](https://github.com/gufo-org/gufo/commit/b945d0afdb26e4b790b8cb260762105e167ee1a3))


### Code Refactoring

* **serve:** keep Messages reasoning parsers together ([#428](https://github.com/gufo-org/gufo/issues/428)) ([c3f4a9c](https://github.com/gufo-org/gufo/commit/c3f4a9c26031b04f34b84a96f4d8cfc8f4337ad2))

## [0.7.0](https://github.com/gufo-org/gufo/compare/v0.6.0...v0.7.0) (2026-10-04)


### Features

* **serve:** learn shared-prefix boundaries in the RAM cache ([#386](https://github.com/gufo-org/gufo/issues/386)) ([2ba3be2](https://github.com/gufo-org/gufo/commit/2ba3be24039186e00d2cecdb969f99ad695e1161))
* **serve:** let an explicit RAM cache limit exceed the automatic budget ([#384](https://github.com/gufo-org/gufo/issues/384)) ([53c5906](https://github.com/gufo-org/gufo/commit/53c590649295edf63abcc06117231cdc890b69c7))
* **serve:** report live sessions and llama.cpp-compatible metrics ([#389](https://github.com/gufo-org/gufo/issues/389)) ([1b4e682](https://github.com/gufo-org/gufo/commit/1b4e6825f2cf6fa2203af3b4b3596bf25e4bfa4e))
* **server:** export speculative verification round metrics ([#403](https://github.com/gufo-org/gufo/issues/403)) ([8bdde80](https://github.com/gufo-org/gufo/commit/8bdde807e57fadfe57f4a1005707559ae6afc82f))


### Bug Fixes

* **server:** detect idle GPU loss and defer streaming success ([#406](https://github.com/gufo-org/gufo/issues/406)) ([6a9ea9f](https://github.com/gufo-org/gufo/commit/6a9ea9f263de4598a4c49954f10c5d285bcf7635))
* **server:** parse tool output using the admitted request format ([#393](https://github.com/gufo-org/gufo/issues/393)) ([c33e050](https://github.com/gufo-org/gufo/commit/c33e050eced6389852617994fe7349367df4c900))
* **server:** reuse replayed tool turns with union and typed arguments ([#404](https://github.com/gufo-org/gufo/issues/404)) ([ea06418](https://github.com/gufo-org/gufo/commit/ea064189976242f33f54bac92be6e0cdbd33fc48))

## [0.6.0](https://github.com/gufo-org/gufo/compare/v0.5.0...v0.6.0) (2026-10-03)


### Features

* **serve:** share in-flight prefixes between concurrent requests ([#382](https://github.com/gufo-org/gufo/issues/382)) ([c1eba3d](https://github.com/gufo-org/gufo/commit/c1eba3de7ffc1f71c9ad6e395138f9bf89ddcc7b))


### Bug Fixes

* **serve:** exit and report device_lost when the GPU context is lost ([#390](https://github.com/gufo-org/gufo/issues/390)) ([ee2bff3](https://github.com/gufo-org/gufo/commit/ee2bff34d8cbb95a29f8abe85e046dd49382b5c9))
* **server:** improve error messaging on streaming generation failure ([#385](https://github.com/gufo-org/gufo/issues/385)) ([bf60539](https://github.com/gufo-org/gufo/commit/bf605399477b694c19adb6313952ecbf0986d8be))
* **server:** preserve JSON string ownership during tool recovery ([#396](https://github.com/gufo-org/gufo/issues/396)) ([2c6a106](https://github.com/gufo-org/gufo/commit/2c6a1064f39a4d3ea0b8d92efea0beedf18150f1))
* **serve:** separate Messages thinking blocks and accept the thinking field ([#380](https://github.com/gufo-org/gufo/issues/380)) ([b27f1ec](https://github.com/gufo-org/gufo/commit/b27f1ec0189e5410028029f249915dfa8813b749))

## [0.5.0](https://github.com/gufo-org/gufo/compare/v0.4.0...v0.5.0) (2026-10-02)


### Features

* **server:** accept WebP and other spellings of image data URLs ([#352](https://github.com/gufo-org/gufo/issues/352)) ([d707143](https://github.com/gufo-org/gufo/commit/d707143223c52b91da3f0fb231ba85ac3eab247c))


### Bug Fixes

* **cache:** keep cache reuse advancing as conversations grow ([#358](https://github.com/gufo-org/gufo/issues/358)) ([9afdd48](https://github.com/gufo-org/gufo/commit/9afdd4802fbe4f4afeb5607a8cc4da905f8e4d70))
* **cache:** keep cached conversations independent of execution sessions ([#369](https://github.com/gufo-org/gufo/issues/369)) ([d7cf7ee](https://github.com/gufo-org/gufo/commit/d7cf7ee4b8e3a506ee1ec9c301e8a3efd10c6c94))
* **cache:** retain prefixes across conversation history edits ([#362](https://github.com/gufo-org/gufo/issues/362)) ([68e8475](https://github.com/gufo-org/gufo/commit/68e8475dbdf9dcddbe0a3ea645646b453b0bb89c))
* **qwen-image:** prevent source-noise reuse in image edits ([#377](https://github.com/gufo-org/gufo/issues/377)) ([1071b36](https://github.com/gufo-org/gufo/commit/1071b361eb69e561125543382ebbf3f212c2cc5a))
* **server:** advertise loaded model input modalities ([#367](https://github.com/gufo-org/gufo/issues/367)) ([5451525](https://github.com/gufo-org/gufo/commit/54515255300de99a8cbbae192d25b42959b5c973))
* **server:** keep literal tool markers inside constrained reasoning ([#361](https://github.com/gufo-org/gufo/issues/361)) ([2ab0c4b](https://github.com/gufo-org/gufo/commit/2ab0c4b70ffec6be8c306a6ed299acef76c903e7))
* **server:** preserve native tool schemas and historical calls ([#373](https://github.com/gufo-org/gufo/issues/373)) ([594a623](https://github.com/gufo-org/gufo/commit/594a623913b4109e4499885e9f73ed4d4ad3698e))


### Performance

* **serve:** skip checkpoints that barely advance a prefix ([#348](https://github.com/gufo-org/gufo/issues/348)) ([93af45d](https://github.com/gufo-org/gufo/commit/93af45d48a712d2c14105ef5a9347942e2260f14))

## [0.4.0](https://github.com/gufo-org/gufo/compare/v0.3.0...v0.4.0) (2026-10-01)


### Features

* **serve:** expose live token and request metrics ([#351](https://github.com/gufo-org/gufo/issues/351)) ([03d7c72](https://github.com/gufo-org/gufo/commit/03d7c727c48c62960549ef5f27cd2ea9897c873e))
* **serve:** report cache eviction and retained snapshot capacity ([#353](https://github.com/gufo-org/gufo/issues/353)) ([bda078c](https://github.com/gufo-org/gufo/commit/bda078c3c3b087bd4bf5a9b09f4fd38653eb2e94))
* **server:** make log verbosity configurable with --log-level ([#319](https://github.com/gufo-org/gufo/issues/319)) ([6a32726](https://github.com/gufo-org/gufo/commit/6a32726068f21f94db0761edba1da00eefe99c4b))
* **server:** support llama-server return_progress on streaming completions ([#344](https://github.com/gufo-org/gufo/issues/344)) ([741722b](https://github.com/gufo-org/gufo/commit/741722b04eb474b3d75c7e2c0a4d727ae21f6577))


### Bug Fixes

* **qwen-flash:** preserve seeded MTP replay across cache reuse ([#330](https://github.com/gufo-org/gufo/issues/330)) ([a917b79](https://github.com/gufo-org/gufo/commit/a917b790df8d5fd98205abddd3b7c1afd0ca9458))
* **serve:** preserve native tool calls during constrained decoding ([#324](https://github.com/gufo-org/gufo/issues/324)) ([b26de0d](https://github.com/gufo-org/gufo/commit/b26de0d30caa363cc6694bddd094af9bd88ec62b))
* **server:** keep SSE streams alive during generation ([#334](https://github.com/gufo-org/gufo/issues/334)) ([c6e1069](https://github.com/gufo-org/gufo/commit/c6e10690c7532a99257b58319ca619a52351ddca))


### Performance

* **qwen-flash:** accelerate greedy penalties and fix sampling ranges ([#332](https://github.com/gufo-org/gufo/issues/332)) ([7e450e8](https://github.com/gufo-org/gufo/commit/7e450e8c0bc5458d056b34675e6d7f844d0ef23f))


### Documentation

* explain how the KV cache works in mbufo ([#360](https://github.com/gufo-org/gufo/issues/360)) ([446cb14](https://github.com/gufo-org/gufo/commit/446cb141f8b312befdbfb58945c01db3897ba09a))

## [0.3.0](https://github.com/gufo-org/gufo/compare/v0.2.0...v0.3.0) (2026-09-30)


### Features

* **cli:** print startup banner on interactive commands ([#323](https://github.com/gufo-org/gufo/issues/323)) ([f783fed](https://github.com/gufo-org/gufo/commit/f783fedb9bea2ec7de941f6da4e02f4a4596b29e))


### Documentation

* update readme with link to mbufo forks ([#327](https://github.com/gufo-org/gufo/issues/327)) ([8eedee6](https://github.com/gufo-org/gufo/commit/8eedee6fd904b8e6812f740f777fe84940f341c5))

## [0.2.0](https://github.com/gufo-org/gufo/compare/v0.1.1...v0.2.0) (2026-09-29)


### Features

* **sampling:** use official text-model defaults ([#282](https://github.com/gufo-org/gufo/issues/282)) ([eb91584](https://github.com/gufo-org/gufo/commit/eb915840ffb62a8ec4b5c1adb41b04b5c1c75892))


### Bug Fixes

* **serve:** bound hardware compute queues per server ([#317](https://github.com/gufo-org/gufo/issues/317)) ([9da89d6](https://github.com/gufo-org/gufo/commit/9da89d64b03c13f76085f6221074e927f9d91472))
* **server:** accept dotted and namespaced tool names ([#314](https://github.com/gufo-org/gufo/issues/314)) ([fee9d2a](https://github.com/gufo-org/gufo/commit/fee9d2a4c17ea2ff43d36672d9e693029bb810d4))

## [0.1.1](https://github.com/gufo-org/gufo/compare/v0.1.0...v0.1.1) (2026-09-28)


### Bug Fixes

* **server:** handle repeated tool-call parameters ([30392d5](https://github.com/gufo-org/gufo/commit/30392d5bbe96dc925f81e955d9e0285f4351ff34))

## [0.1.0] - 2026-09-28

Initial public development release for AMD Strix Halo (`gfx1151`).

### Features

- Native text inference and OpenAI-compatible serving for Qwen3.8 27B,
  Qwen3.8 Flash-Next and DeepSeek V4 Flash.
- Speech recognition with Qwen3-ASR and speech synthesis and voice cloning
  with Qwen3-TTS.
- Image generation with Qwen-Image-2.1 and experimental MiniMax H3
  video/audio generation.
- Continuous batching, request cancellation and conversation caching as
  first-class serving workloads.
- Reproducible Nix and CMake production builds specialized for Strix Halo.

### Performance

- Model-owned HIP kernels and speculative decoding paths for DFlash2, MTP and
  DSpark, with published matched quality and performance reports.

[0.1.0]: https://github.com/gufo-org/gufo/releases/tag/v0.1.0
