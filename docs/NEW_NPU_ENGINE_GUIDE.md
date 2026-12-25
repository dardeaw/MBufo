# New NPU engine guide (read before adding or porting any NPU model)

This is the NPU counterpart to [NEW_ENGINE_GUIDE.md](NEW_ENGINE_GUIDE.md). Read
it before adding a new XDNA2 model, porting an NPU runtime, optimizing a CPU+NPU
split, or bringing an NPU engine up to parity with the GPU foundation.

It joins four things in one checklist:

1. Repository layering and production hygiene ([AGENTS.md](../AGENTS.md),
   [DEVELOPMENT.md](DEVELOPMENT.md), [REFACTOR-LAYERING.md](REFACTOR-LAYERING.md)).
2. The **CPU+NPU heterogeneous playbook**
   ([NPU_HETEROGENEOUS_PLAYBOOK.md](NPU_HETEROGENEOUS_PLAYBOOK.md)).
3. The **shared NPU foundation contracts** in `src/core/compute/npu/` and
   `src/cli/serve/`.
4. Dual-OS parity between **Linux Strix Halo (8-col)** and **Windows Krackan
   (4-col)** ([WINDOWS_NPU_PORT.md](WINDOWS_NPU_PORT.md)).

The foundation is ours. Upstream code, Python reference graphs, and standalone
runners are raw material: adapt them onto these shared helpers and contracts,
never bolt them on beside them.

## 0. Ground rules

- **Dual-OS production target**: Linux x86-64 (Strix Halo, Zen 5, XDNA2 8-col)
  and Windows x86-64 (Krackan, XDNA2 4-col, `windows-hip` build). Any NPU change
  must preserve compatibility with both platforms, including the **Windows HRX
  MCDM 6-BO binding cap** per kernel submission.
- **Artifact determines device**: Safetensors in-process models run on NPU only.
  GGUF models may support GPU, NPU, or both depending on real runtime support.
  Do not add per-backend sidecar detours or expose invalid device/quant options
  in `/admin`.
- **Reuse shared helpers before writing new code**: Search
  `src/core/compute/npu/` before writing a BF16 packer, norm, activation, host
  GEMV, attention loop, or shard loader. Common CPU+NPU kernels belong in
  `src/core/compute/npu/`, not duplicated inside a model runtime.
- **Use `PoolFor` everywhere — never mix `#pragma omp` and `PoolFor`**:
  Mixing `libgomp` with `HostPool` causes spin-wait contention on Linux, and
  Windows `windows-hip` builds without OpenMP silently drop `#pragma omp` loops
  to 1 thread.
- **Layering**: Dependencies point down only. `src/core/compute/npu/*` never
  includes `src/cli/*`. Virtual dispatch lives in orchestration (`INpuServable`,
  `IPrefillLayerOp`, `IDecodeLayerOp`); host math and SIMD loops stay plain
  structs and free functions.
- **GCC target-attribute trap**: A lambda inside `PoolFor(...)` does **not**
  inherit the enclosing function's `__attribute__((target(...)))`. Put AVX-512 /
  VNNI inner loops in standalone `static` helper functions.
- **`defer_win` invariant**: Only enable deferred dispatch chaining (`SetDeferred`
  / `defer_ok_`) when **every** decode layer is fused (`all_fused`). Any model
  with `FallbackDecodeLayerOp` layers (e.g., LFM3, InternVL, GOT-OCR2) must
  flush before host reads or it will read stale BO data and emit garbled tokens.
- **Production switches stay honest**: Keep proven optimizations on by default.
  Temporary `MBUFO_*` A/B probes must be removed before shipping unless
  explicitly retained as a documented operator policy flag (such as
  `MBUFO_NPU_Q4_HEAD=1` fast mode or `MBUFO_NPU_REQUIRE_FUSED=1` gate). Keep
  `MBUFO_NPU_GDN_1DISP` **OFF**: `gdn_1d` itself passes when paired with
  `MBUFO_NPU_NO_HYBRID=1`, but switching away from `hybrid.xclbin` regresses
  warm latency by +39–56% (and pairing `gdn_1d` with `hybrid.xclbin` deadlocks
  at `L3` `hybrid_attn` polling `col=7, row=0, reg=0x1d22c`).
- **Never touch production `:8741` while developing**: Test on an isolated free
  port with your own PID and stop only what you started (`:8742` is MCP on the
  dev box). Verify `/health` on `:8741` before and after.
- **Weights and caches never enter git**: Weights live under
  `/mnt/nvme-data/mbufo-models/` (Linux) and `C:/mnt/nvme-data/mbufo-models/`
  (Windows; symlink/junction mirror may also exist). Note that `.gitignore`
  ignores `docs/NPU_*.md` (except `!docs/NPU_HETEROGENEOUS_PLAYBOOK.md`);
  `docs/NEW_NPU_ENGINE_GUIDE.md` is intentionally tracked.

## 1. GPU <-> NPU parity map

This table maps the GPU foundation contracts in
[NEW_ENGINE_GUIDE.md](NEW_ENGINE_GUIDE.md) to their current NPU equivalents and
explicit gaps so future engine work can systematically close parity gaps.

| Capability / concept | GPU foundation ([NEW_ENGINE_GUIDE.md](NEW_ENGINE_GUIDE.md)) | NPU equivalent | Parity status / gap |
| --- | --- | --- | --- |
| Model & lifecycle | `EngineModel`, `EngineSession`, `EngineRegistrar` (`src/core/engine/engine_backend.hpp`) | `INpuServable` + `NpuServableTracker` (`src/core/compute/npu/npu_servable.hpp`), `NpuServableState` (`Unloaded -> Loading -> Warming -> Ready \| Failed`) | **Aligned** (ready = resident + warmed). Model registration is still split across `npu_vision_service.cpp`, `npu_sidecar_proxy.cpp`, and `serve.cpp` rather than one `EngineRegistrar`. |
| Attention contract | `AttentionCapable` (`attention_contract.hpp`), `blocked_kv.hpp`, split-K | `NpuFlashAttention` (`npu_flash_attention.hpp`), `NpuQuantGemmEngine::FlashAttentionD64`, `FusedDecodeLayerOp` | **Partial**: No `AttentionCapable`-style declarative contract validator yet; `head_dim` padding vs native export is verified per-kernel (`d=64`, `d=128`). |
| MoE contract | `MoeCapable` (`moe_contract.hpp`), `RowDot<F>` | N/A (current NPU lineup is dense, hybrid GDN+attn, encoder/decoder, or DiT) | **N/A** until an MoE NPU engine is added. |
| Quantization traits | `core/quant/quant_traits.hpp`, `QUANT_FORMATS.md` | `NpuQuantMode` (`kBf16`, `kQ8Bfp16`, `kQ4Q4nx` in `npu_quant_gemm.hpp`), plus host `HostLmHead` (Q8) / `HostLmHeadQ4` (Q4 `G=64` VNNI) / `HostQ8Mat` | **Partial**: Formats are verified per model; Q4 is banned on accuracy-sensitive paths (ASR cos `0.968`, TTS cos `0.981`, FLUX cos `0.853`, Z-Image cos `0.975`). |
| KV cache layout | `f16` / `q8` / `k8v4` / `k4v8` / `q4` (`kv_defaults.hpp`), blocked Q8, adaptive Hadamard+sign rotation (`KvMaybeRotateBlock`) | Host `kv::GqaKvCache` synced via `SyncKvFromHost()` into fused decode layer device KV BO (bounded by `max_seq`); **canonical shared `blocked_kv_codec.hpp`** (`KvCodecQ8`, `KvCodecQ4`, `KvForwardRotate32`, `KvInverseRotate32`, `KvMaybeRotateBlock` `mode=2` `peak/RMS > 3.5`) powers `q8_blocked` / `q8_rot` / `k8v4` / `k8v4_rot` / `q4_blocked` / `q4_rot` snapshots **and** runtime fused AVX-512 CPU attention (`npu_blocked_kv_attn.hpp`: pre-rotated Q + dual-acc V, zero per-token inverse FWHT) on non-fused / sliding-window layers | **Aligned (codec + CPU runtime)**; `f32` default for 100% exact parity, `q8_rot`/`k8v4_rot`/`q4_rot` opt-in via `MBUFO_NPU_KV_CACHE_FORMAT`. In-kernel `.xclbin` `q4`/`k8v4` device KV BO remains future `.xclbin` geometry work. |
| Continuation / snapshots | `continuation_contract.hpp`, `SnapshotCapable`, `ISnapshotCapable`, `cache::Adapter`, persistent disk cache | `Qwen3NpuSnapshot` (`npu_snapshot.hpp`, `MNPS` v1 + SHA-256), `NpuPrefixCache` (`npu_prefix_cache.{hpp,cpp}`, `cache::ResourceLedger` LRU + atomic `.mnps` disk persistence wired to `--cache-disk` / `MBUFO_NPU_CACHE_DIR`), `CaptureSnapshot` / `RestoreSnapshot` / `PrefillAppend` / `Continuation()` on `Qwen3NpuDecoder` & `VlmLanguageModel`, 2-tier cache (`image_prefix`, `full_prefix`) in `NpuVisionService` | **Aligned (VLM / multimodal LLM)**: Verified 100% `IDENTICAL` cold-vs-hit parity across `qwen3.5-2b-npu`, `qwen3.5-4b-npu`, and `lfm3-vl-2b-npu` (`f32` default), plus disk cache hit across server restart. ASR/TTS/DiT still use modality-specific caches. |
| Sampling / JSON / reasoning | `src/core/sampling.hpp`, `src/core/json_constraint.hpp`, `src/core/reasoning.hpp` | `HostLmHeadQ4::Logits()`, `Qwen3NpuDecoder::ComputeLogits()`, `VlmLanguageModel::GenerateWithOptions()` / `DecodeFromHidden()`, `NpuVisionService`, and `/v1/vision` HTTP handler reuse shared `SamplerState`, `ConstraintVocabulary` (padded to `vlm_lm->vocab()`), and `reasoning.hpp` (`<think>\n</think>\n` opener for JSON-constrained Qwen3.5/LFM3), keeping greedy `Argmax()` fast-path intact | **Aligned (VLM / multimodal LLM)**: Deterministic seeded sampling and strict `json_schema` verified live on Krackan. |
| Speculative decoding | `IDraftBackend`, `IDraftBackendSnapshot`, `ISpeculativeTargetExecutor`, `DraftBackendRegistry` | None yet | **Gap**: Candidate future work once target decode stability & bandwidth headroom are profiled. |
| Serving runner & batching | `HipTextModelRunner`, `TextRunnerCapabilities`, `DecodeBatch`, `PrefillChunks`, mixed prefill+decode | `NpuVisionService`, `QAsrNpuRunner`, `QTtsNpuRunner`, `mbufo serve whisper\|d3`, serialized via `NpuAdmissionQueue` / `NpuScheduler` (`npu_admission.hpp`, `npu_lane.hpp`, `npu_scheduler.hpp`) | **Intentional divergence**: XDNA2 executes serialized 1-at-a-time per device (`NpuDeviceLock` + admission queue). Embedding and reranking requests that wait together run as one batch (`NpuBatchJob`); generation has no cross-request batching yet. |
| Device execution & chaining | HIP streams, graph capture, async queues | `HrxSession` (`npu_device_hrx.hpp`): `LoadIronKernel`, `RunKernelSync`, `RunKernelChain`, `SetDeferred` / `FlushPending` | **Hardware-bound**: Must stay `<= 6` BO bindings per submission for Windows HRX MCDM. |
| Weight loading | Per-engine strict GGUF loader (`weights.{hpp,cpp}`) | `IWeightSource` (`engine/npu_op.hpp`, **NPU-only**), `NpuShardReader` (`npu_shard_reader.hpp`), `npu_safetensors_bridge.hpp` | **Divergent**: Safetensors multi-shard + GGUF paths coexist; `IWeightSource` is NPU-only. |
| Single-source `/admin` truth | `model_mapping.json` + `model_admin_api.cpp` | `model_mapping.json` (`supported_backends`, `recommended_backend`, `npu_quants`, `recommended_npu_quant`, `npu_spec`) + `model_admin_api.cpp` (`execution_kind`, `npu_capable`, `allowed_devices`, `allowed_npu_quants`) | **Aligned** (artifact-driven; do not duplicate backend guesses in UI). |
| Layering & contracts | `engine_adapter.cpp` + `src/models/<model>` | `src/core/compute/npu/*` + `src/cli/serve/{npu_*,qwen_*_npu_*}` | **Gap**: NPU models share `src/core/compute/npu/` rather than isolated `src/models/<model>` packages; migrating or adding per-model `README.md` cards keeps metadata discoverable. |

## 2. Work order

1. **Discover**: Dump tensor names, shapes, dtypes, `head_dim`, `vocab`, sliding
   window / hybrid layer pattern, and activation bounds from the reference
   model and checkpoint (`config.json` or GGUF header).
2. **Declare the CPU+NPU heterogeneous split** using
   [NPU_HETEROGENEOUS_PLAYBOOK.md](NPU_HETEROGENEOUS_PLAYBOOK.md):
   - `M > 1` prefill / encoder GEMM -> **NPU**.
   - `M = 1` decode with a compiled fused layer `.xclbin` -> **NPU** (`<= 6`
     BOs).
   - Large vocab LM head (`vocab >= 50k`) -> **CPU** (`HostLmHead` Q8 default,
     `HostLmHeadQ4` opt-in fast mode).
   - Convolutions with many output steps or pixels -> **NPU**, several per
     matrix row (`NpuTtsVocoder::StepsPerRow`, `WindowConv2d` for images): the
     kernels work in 1024 x 1024 blocks, so one per row leaves narrow ones
     almost empty.
   - Small decoders (e.g., Whisper 4L) -> **CPU** (`PoolFor` + `HostQ8Mat`).
   - Norm / residual / RoPE / GELU / BF16 pack -> **CPU** (`PoolFor` +
     `npu_host_bf16.hpp`).
3. **Export or reuse `.xclbin` kernels** (section 4). Always match native
   `head_dim` (e.g., `d=64` instead of padding to `d=128`) and verify the 6-BO
   cap before assuming Windows compatibility.
4. **Implement on shared helpers** (section 3). Fill out the foundation feature
   table in `docs/models/<model>/README.md`.
5. **Wire `/admin` and serve** (section 5) using artifact-driven single-source
   truth — zero UI guessing.
6. **Verify** correctness and same-session `FLM v1.0.16` performance on both
   Linux (Strix Halo) and Windows (section 6).
7. **Document and launch**: Update catalog, benchmarks, and model card; keep
   `docs/NPU_HETEROGENEOUS_PLAYBOOK.md` updated if a reusable optimization or
   hardware trap is discovered.

## 3. Foundation feature and interface map (fill this in for every NPU engine)

Mirroring `§2.10` of the GPU engine guide, every new or changed NPU engine must
state for **each row below** either `native` (with test/benchmark evidence) or
`not supported: <reason>`. Copy the completed table into
`docs/models/<model>/README.md`.

### Serve-level

| Interface / component | Where | What it means and the traps |
| --- | --- | --- |
| `INpuServable` / `NpuServableTracker` | `src/core/compute/npu/npu_servable.hpp` | Unified lifecycle (`Unloaded -> Loading -> Warming -> Ready \| Failed`). `Ready` requires resident weights **and** one completed warmup inference. |
| `npu_servable_host.hpp` | `src/cli/serve/npu_servable_host.hpp` | Serve-side host wrapper adapting NPU servables into `/admin` load/eject/health flows and quant validation. |
| `npu_sidecar_proxy` / `npu_sidecar_routes.hpp` | `src/cli/serve/npu_sidecar_proxy.{hpp,cpp}` | Routes native `mbufo serve <modality>` processes (e.g. whisper, d3). Do not reintroduce legacy FLM HTTP sidecars or GPU safetensors sidecars. |
| `npu_vision_service` (`BuildSpecs()`) | `src/cli/serve/npu_vision_service.{hpp,cpp}` | Registers safetensors VLM/OCR/multimodal-LLM specs with explicit fixed `cfg.mode` (`kQ8Bfp16` / `kQ4Q4nx`). Update spec table when adding a vision model. |
| `npu_image_backend` | `src/cli/serve/npu_image_backend.{hpp,cpp}` | Serves DiT image generation (`FLUX.2`, `Z-Image`, `MOSS-Image`). |
| `NpuAdmissionQueue` / `NpuLaneConfig` / `NpuScheduler` | `src/core/compute/npu/npu_admission.hpp`, `npu_lane.hpp`, `npu_scheduler.hpp` | Serializes NPU hardware access across requests (`NpuDeviceLock` + admission queue) and merges waiting jobs of one model into a batch (`NpuBatchJob`). |
| `npu_warmup.hpp` | `src/cli/serve/npu_warmup.hpp` | Warmup helper so the first real request does not pay cold-start / xclbin load latency. |
| `model_mapping.json` | `model_mapping.json` | Catalog metadata: `supported_backends`, `recommended_backend`, `npu_quants`, `recommended_npu_quant`, `npu_spec`, `http_routes`, `format`, `engine`. Only list `npu_quants` the runtime truly honors (e.g., `EmbeddingGemma 2` supports `["bf16","q8","q4"]`; fixed-Q8 encoders list `["q8"]`). |
| `model_admin_api.cpp` | `src/cli/serve/model_admin_api.cpp` | Emits authoritative `execution_kind`, `npu_capable`, `allowed_devices`, `allowed_npu_quants` and rejects invalid device/quant requests server-side. |

### Core / layer / helper-level

| Interface / helper | Where | Purpose and traps |
| --- | --- | --- |
| `IWeightSource` | `src/core/compute/npu/engine/npu_op.hpp` | **NPU-only** weight lookup abstraction (`Find(name, WeightView*)`). |
| `NpuShardReader` | `src/core/compute/npu/npu_shard_reader.hpp` | Streaming safetensors shard reader without full duplicate host copies. |
| `HrxSession` | `src/core/compute/npu/npu_device_hrx.hpp` | Device open/kernel load/sync/chain (`LoadIronKernel`, `RunKernelSync`, `RunKernelChain`, `SetDeferred` / `FlushPending`, `defer_ok_`, `pending_xclbin_`). Must respect Windows 6-BO limit. |
| `NpuQuantGemmEngine` | `src/core/compute/npu/npu_quant_gemm.hpp` | Quantized GEMM (`NpuQuantMode`: `kBf16`, `kQ8Bfp16`, `kQ4Q4nx`), fused QKV packing, `FlashAttentionD64(..., src_row_stride)`. |
| Long-K GEMM (`QuantWeightMatrix::k_spans`) | `src/core/compute/npu/npu_quant_gemm.{hpp,cpp}`, `assets/e40_gemm_c8_longk_export.py` | `Gemm` runs up to 4 K blocks x 256 rows per dispatch on all 32 cores, for every engine and without a code change, when `{q8,q4}_c8_1024x1024_m256*` is in the kernel directory (otherwise the 16-core kernels). Needs the 1024 blocks of one N column next to each other, which `UploadBlocks` ensures. The K sum is float32 in the cores: do not move it back to BF16, the error then grows with K. Not used with the overlay image. |
| `SafetensorsIndex::ReadInto` | `src/core/compute/npu/npu_safetensors_bridge.hpp` | One shared handle per file, positional reads from any thread. Opening the file again for each piece halves the disk's speed on Windows. |
| `PackCachedNK` / `NpuShardReader::PackKey` | `src/core/compute/npu/npu_quant_gemm.{hpp,cpp}`, `npu_packed_weights.{hpp,cpp}` | Packs a matrix once and keeps the packed bytes in `<weights dir>/.mbufo-npu/*.npuw`; later loads read them straight into the device buffer (Z-Image-Turbo ready in 19 instead of 57 s). Use it for every resident matrix. Put whatever changes the values before packing into `prep`, bump `kPackedWeightVersion` when the tile format or block order changes. A copy with another size, time, layout or version is packed again; the directory can be deleted at any time. Skipped when less than 20 GB would stay free. |
| `SidecarManager::PrepareModel` | `src/cli/serve/npu_sidecar_proxy.{hpp,cpp}` | After an `/admin` download, starts the NPU sidecar of that directory once with its warm-up and stops it, so the conversion happens then. Needs a `KnownSidecars()` entry with a measured `estimated_resident_mib`. |
| `NpuFlashAttention` | `src/core/compute/npu/npu_flash_attention.hpp` | Native `head_dim` FlashAttention wrapper supporting zero-copy `src_row_stride`. |
| `IPrefillLayerOp` | `src/core/compute/npu/npu_prefill_layer.hpp` | Per-layer prefill contract (`FallbackPrefillLayerOp` and device-resident prefill ops; `<= 6` BOs). |
| `IDecodeLayerOp` | `src/core/compute/npu/npu_decode_layer.hpp` | Per-layer decode contract (`DecodeLayerSpec`, `DecodeStepContext`, `SyncKvFromHost`, `Step`, `bo_bindings_per_dispatch() <= 6`). Implementations: fused full-attn, fused GDN (`npu_gdn_decode_layer.hpp`), `FallbackDecodeLayerOp`. |
| `npu_host_bf16.hpp` | `src/core/compute/npu/npu_host_bf16.hpp` | Shared AVX-512 BF16 pack / unpack / accumulate with tail-only memset. Reuse here — never hand-roll scalar BF16 loops. |
| `npu_host_lm_head.hpp` | `src/core/compute/npu/npu_host_lm_head.hpp` | Shared CPU LM head & small-matrix helpers: `HostLmHead` (Q8, `Argmax(x, limit)`), `HostLmHeadQ4` (Q4 `G=64` VNNI, `MBUFO_NPU_Q4_HEAD=1`), `HostQ8Mat` (small CPU decoders). |
| `npu_host_threads.hpp` | `src/core/compute/npu/npu_host_threads.hpp` | `PoolFor` parallel loop dispatcher. Always use instead of `#pragma omp`. |
| `HostYieldScope` | `src/core/compute/npu/npu_host_threads.hpp` | For a thread that works beside token decode (the TTS vocoder): while its flag is true, that thread's `PoolFor` regions run on it alone, so the pool and the memory bandwidth stay with the decoder. Put its large matrices on the NPU. |
| `NpuQuantGemmEngine::Gemm(FillRow, ...)` | `src/core/compute/npu/npu_quant_gemm.{hpp,cpp}` | Activations written straight into the device buffer as BF16. For convolutions: convert the input once, then copy the overlapping windows. NPU Gemm calls from two threads are serialised. |
| `npu_host_{norm,act,conv1d,conv2d,adaln,math,attention}.hpp` | `src/core/compute/npu/` | Shared host norms (incl. fused `ResidLayerNorm`), activations, convolutions, AdaLN, math, and reference attention. |
| `npu_snapshot.hpp` | `src/core/compute/npu/npu_snapshot.hpp` | HIP-free `Qwen3NpuSnapshot` (`MNPS` v1 + SHA-256) and `SnapshotKvFormat` (`kF32` exact default; `kQ8Blocked`, `kQ8RotBlocked`, `kK8V4Blocked`, `kK8V4RotBlocked`, `kQ4Blocked`, `kQ4RotBlocked` reusing `src/core/compute/attention/blocked_kv_codec.hpp` with adaptive `mode=2` rotation & negated f16 scale flag; `PoolFor` parallel pack/unpack). Recurrent (`gdn_state`, `gdn_conv`) and `lfm_conv_state` stay FP32. |
| `npu_blocked_kv_attn.hpp` | `src/core/compute/npu/npu_blocked_kv_attn.hpp` | HIP-free `BlockedKvCache` (zero-copy snapshot import/export) and fused AVX-512 attention (`DecodeHeadBlocked`, `PrefillAppendAttnBlocked`, `DecodeHeadWindowF32`, `PrefillAppendAttnF32`). Pre-rotates Q once per head (`(1/32) * KvForwardRotate32(q)`) and uses dual V accumulators so `KvInverseRotate32` runs once per 32-element output block (zero per-token FWHT). |
| `npu_prefix_cache.{hpp,cpp}` | `src/core/compute/npu/npu_prefix_cache.{hpp,cpp}` | HIP-free prefix cache backed by `mbufo::cache::ResourceLedger` (RAM budget + LRU eviction) and optional atomic `.mnps` disk persistence (`--cache-disk` / `MBUFO_NPU_CACHE_DIR`). |
| `npu_vision_bundle_gen.hpp` | `src/core/compute/npu/npu_vision_bundle_gen.hpp` | Generated kernel bundle table; do not hand-edit generated entries. |

New shared NPU helpers or contracts must be added to this section in the same
change that introduces them.

## 4. `.xclbin` export and kernel cache hygiene

- **Clean IRON build caches before every geometry compile**: stale artifacts in
  `build/aie2p`, `~/build/aie2p`, `build/Qwen3_FusedDecode_*`, or
  `build/Qwen3_Gdn_*` can silently link wrong shapes or instructions. Delete
  them before exporting and verify output timestamps and file sizes.
- **Native `head_dim` exports**: Export matching kernel dimensions (e.g.,
  `FLASH_D=64 ~/venv-npu/bin/python e16_flash_mha_export.py <out_dir> 20:1536`)
  instead of padding `head_dim=64` tensors up to `128`.
- **Mandatory `MM2S` `fill(..., wait=True)` rule**: Any multi-fill IRON design
  must pass `wait=True` on every `MM2S` fill so `txn_gen` emits `txn_append_sync`
  (missing `wait=True` caused the `gdn_1d` `L2` deadlock: `ert state 8`,
  `fence=4` on both 2B and 4B).
- **Canonical kernels directory & Dual-OS sync**:
  - Default `DefaultKernelsDir()` path on Windows is
    `C:/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm` (overridable via
    `MBUFO_NPU_KERNELS_DIR`, which should be persisted as a User env var on
    Windows).
  - After validating a new `.xclbin` on Strix Halo, sync `fused_layer/*.xclbin` and
    new attention/GEMM bundles to Windows and re-verify 6-BO compatibility.
- **Check `Q4NX` vs `Q8` before exporting**: On compute-bound block GEMMs (such
  as Whisper encoder `M=1500`), `Q4NX` gives no speedup over `Q8` while hurting
  accuracy. Measure before adopting.

## 5. Serve and `/admin` registration touch points

When adding or modifying an NPU model, inspect every site below:

| Place | What |
| --- | --- |
| `src/cli/serve/npu_vision_service.cpp` | `BuildSpecs()` entry and explicit `NpuQuantMode` (`kQ8Bfp16` / `kQ4Q4nx`) for safetensors vision/VLM/OCR/MLLM models |
| `src/cli/serve/npu_sidecar_proxy.{hpp,cpp}`, `npu_sidecar_routes.hpp` | Native `mbufo serve <modality>` spec and HTTP routes |
| `src/cli/serve/npu_image_backend.{hpp,cpp}` | DiT image generation models |
| `src/cli/serve/model_admin_api.cpp` | `execution_kind`, `npu_capable`, `allowed_devices`, `allowed_npu_quants`, request validation, and startup config override |
| `src/cli/serve/ui/model_admin.html` **and** `src/cli/serve/model_admin_ui.cpp` | Keep both copies strictly in sync; UI renders backend-supplied capabilities without guessing |
| `src/cli/serve/serve.cpp`, `admin_ops.cpp`, `model_registry.hpp` | Persistence of `startup_device` / `startup_npu_quant`; reject/override stale incompatible values on restart |
| `model_mapping.json` | `id`, `task`, `params`, `engine`, `format`, `supported_backends`, `recommended_backend`, `npu_quants`, `recommended_npu_quant`, `npu_spec`, `http_routes`, `status` |
| `docs/MODEL_CATALOG.md` + `.zh-Hant.md` + `.zh-CN.md` | Keep all three languages aligned |
| `docs/BENCHMARKS.md`, `docs/models/<model>/BENCHMARKS.md` | NPU benchmark section, `FLM v1.0.16` delta, and correctness notes |
| `README.md` + `.zh-Hant.md` + `.zh-CN.md` | `§1 Supported Models` NPU rows (grouped by task, newest-first, no quant clutter) |

Startup in production (`startup_models`) is operator-owned and is not changed
by the developer.

## 6. Verification matrix and launch checklist

### Verification matrix

| Layer | Evidence |
| --- | --- |
| Kernel / quantizer | Unit or microbench check vs FP32 reference; declared cosine / max-abs-error limit (note Q4 bans below) |
| Head quant (`Q8` vs `Q4` vs `FP32`) | Logit cosine, top-1 agreement, and end-to-end 256-token task parity (e.g., chart reading, ASR transcript, D3 prob delta) |
| Whole model correctness | Verbatim transcript (ASR/Whisper), exact chart/OCR strings (VLM/OCR), prob delta (D3), or image similarity (DiT) |
| `defer_win` / sliding window | Verify `all_fused` models chain safely and non-fused / sliding-window models (`lfm3-vl-2b-npu`, `InternVL`, `GOT-OCR2`) emit clean UTF-8 across multi-turn / multi-request runs |
| Same-session `FLM v1.0.16` benchmark | Record PP + TG (LLM/VLM) or cold + warm latency (ASR/Whisper/D3/DiT) against `FLM v1.0.16` in the same session, release build, per-request timings |
| Dual-OS smoke | Linux (Strix Halo) isolated port **and** Windows `windows-hip` build + `tools/windows/smoke.ps1` + 6-BO check (e.g., `MBUFO_NPU_REQUIRE_FUSED=1` for fused LLM) |
| `/admin` artifact truth | Card badge, modal lock/hidden controls, API rejects bad `device` / `npu_quant`, reload/restart overrides stale config |
| Kernel & driver health | Strix Halo `dmesg` / `journalctl -k` free of `amdxdna` Oops, `IO_PAGE_FAULT`, or `D`-state tasks |

A skip caused by a missing model or device is not a pass. "It returned 200" is
not a pass. Record metric, threshold, date, binary revision, OS/hardware, and
exact command.

### Launch checklist

- [ ] [NPU engine checklist](WINDOWS_NPU_PORT.md#npu-engine-checklist-for-new-models)
      read, and the same seeded request sent twice gives the same output.
- [ ] Section 3 table filled in for every row (`native` + proof, or
      `not supported: <reason>`).
- [ ] CPU+NPU split declared and cross-checked against
      [NPU_HETEROGENEOUS_PLAYBOOK.md](NPU_HETEROGENEOUS_PLAYBOOK.md).
- [ ] No `#pragma omp` mixed with `PoolFor`; AVX-512 / VNNI lambdas extracted to
      standalone `static` helpers.
- [ ] `defer_win` strictly gated on `all_fused`; sliding-window `attn_min_k == 0`
      checked where applicable.
- [ ] Windows 6-BO limit respected (`bo_bindings_per_dispatch() <= 6`) and
      `tools/windows/smoke.ps1` passes.
- [ ] `docs/MODEL_CATALOG{,.zh-Hant,.zh-CN}.md`, `docs/BENCHMARKS.md`, and
      `docs/models/<model>/` updated; missing cells marked TODO.
- [ ] No stray diagnostic hooks, temporary scripts, or unexplained `MBUFO_*`
      switches remain.
- [ ] `tools/ci/check-docs.py` introduces no new errors.
- [ ] Production `:8741` healthy before and after on both hosts; all test
      servers terminated.

## 7. Known hardware and driver guardrails

- **Strix Halo `amdxdna` Runtime PM wedge risk**: On Strix Halo (`7.1.4`,
  `amdxdna 0.8.0`), PCI device `0000:c8:00.1` (`0x1022:0x17f0`) defaults to
  `power/control=auto` (`autosuspend_delay_ms=5000`). Previous wedge root cause
  in `journalctl -b -1` was `amdxdna_pm_resume` -> `aie2_hw_start: Allocate async
  events failed, ret -12` -> `Oops: aie2_hwctx_resume_cb`. Never try to kill
  `D`-state tasks or mask `/dev/accel/accel0` in production; persistent udev
  rule `/etc/udev/rules.d/99-amdxdna-no-runtime-pm.rules` locks
  `ATTR{power/control}="on"` (installed on Strix Halo).
- **Strix Halo hardware watchdog**: `/etc/systemd/system.conf.d/watchdog.conf` must
  use **`RuntimeWatchdogSec=60s`** / **`RebootWatchdogSec=10min`** (not
  `USec`, which systemd ignores), paired with
  `/etc/sysctl.d/99-mbufo-watchdog.conf` (`kernel.panic=10`,
  `softlockup_panic=1`, `hardlockup_panic=1`, `hung_task_panic=1`).
- **`gdn_1d` (`MBUFO_NPU_GDN_1DISP`)**: Keep **OFF**. After rebuilding on Strix Halo
  with `wait=True` (`sync 400→404` 2B / `576→580` 4B), `gdn_1d` passes all 18
  GDN layers (`L0..L22`) when paired with `MBUFO_NPU_NO_HYBRID=1`, proving the
  `0x1aa` / `0x2ca` deadlock is inside `qwen35_{2b,4b}_hybrid_attn`
  (`col=7, row=0, reg=0x1d22c`) on `gdn_1d.xclbin -> hybrid.xclbin` switch.
  However, disabling `hybrid.xclbin` loses zero-switch pipelining (`2B` warm
  `12.67` vs `8.10 s`; `4B` `17.15` vs `12.30 s`), so 2-dispatch
  `hybrid.xclbin` remains the production default until `gdn_1d` is merged into
  `hybrid.xclbin`.
- **`MBUFO_NPU_Q4_HEAD=1` policy**: Keep `Q8` as default (higher logit cosine);
  expose `MBUFO_NPU_Q4_HEAD=1` as opt-in fast mode (beats `FLM v1.0.16` on
  `qwen3.5-2b-npu` `39.73` vs `28.36` and `qwen3.5-4b-npu` `17.39` vs `17.24`).
- **Q4 accuracy bans (do not enable without new validation)**:
  - `qwen3-asr-1.7b` (cos `0.968`)
  - `qwen3-tts-12hz-1.7b` (cos `0.981`)
  - `FLUX.2-klein-4B` (cos `0.853`)
  - `Z-Image-Turbo` (cos `0.975`)
- **Non-fused & sliding-window VLM guard**: `qwen3_decoder_npu.hpp` scopes
  `defer_win` to `all_fused` and guards `fast_host && !append_kv` with
  `attn_min_k == 0` so `lfm3-vl-2b-npu`, `InternVL2.5`, and `GOT-OCR2` stay
  corruption-free.
- **Prefix cache / snapshot KV format & Krackan verification (`2026-12-21`)**:
  - `MBUFO_NPU_KV_CACHE_FORMAT` defaults to **`f32`** (100% `IDENTICAL`
    cold-vs-hit parity across `qwen3.5-2b-npu`, `qwen3.5-4b-npu` GDN hybrid,
    and `lfm3-vl-2b-npu` sliding-window + short-conv).
  - Opt-in **`MBUFO_NPU_KV_CACHE_FORMAT=q8`** (or `q8_blocked`) reuses
    `blocked_kv::KvCodecQ8` (`cos_k=0.999986`, `cos_v=0.999986`, **`3.76×`**
    smaller KV; `.mnps` on disk: `2B` `~31.4–32.0 MiB`, `4B` `~82.2–83.7 MiB`,
    `LFM3` `~6.3–6.8 MiB`). Exact on `2B`; minor 1-word phrasing drift inside
    greedy `<think>` on `4B` (char `326`) and `LFM3` (char `344`) with identical
    extracted values.
  - Verified Krackan timings (`chart.png`, `q8_blocked` run):
    - `qwen3.5-2b-npu`: cold(nc) `20,282 ms` -> `full_prefix` hit `5,828 ms`
      (`vis=0, rst=4.4, pf=0`) -> `image_prefix` hit `3,984 ms` (vs Q2 cold
      `10,391 ms`, **2.6× faster**); `json_schema` `1,469 ms` exact
      `{"A": 28, "B": 83, "C": 15}`; seeded sampling deterministic
      (`1,750 / 1,781 ms`); disk cache hit across restart `6,375 ms`
      (`vis=0, rst=4.0, pf=0`).
    - `qwen3.5-4b-npu`: cold(nc) `47,735 ms` -> `full_prefix` hit `12,094 ms`
      (`vis=0, rst=11.0, pf=0`) -> `image_prefix` hit `8,500 ms`
      (`vis=0, rst=8.3, pf=1,032`).
    - `lfm3-vl-2b-npu`: cold(nc) `66,812 ms` -> `full_prefix` hit `55,515 ms`
      (`vis=0, rst=1.8, pf=0`) -> `image_prefix` hit `1,547 ms`
      (`vis=0, rst=1.7, pf=440`, clean UTF-8).
  - **Tokenizer vs LM-head vocab trap**: Qwen3.5 `tokenizer.json` reports
    `248,077` tokens while LM head logits are padded to `248,320`; always pad
    `ConstraintVocabulary` to `vlm_lm->vocab()` with empty/non-stop pieces.
- **Adaptive Hadamard+sign rotated KV & fused AVX-512 attention (Krackan, `2026-12-21`)**:
  - `KvRotSign` (`0xA5A5F0F3u`), `KvFwht32`, `KvForwardRotate32`,
    `KvInverseRotate32`, and `KvMaybeRotateBlock` (`mode=2`: `peak/RMS > 3.5`)
    now live once in `src/core/compute/attention/blocked_kv_codec.hpp` and are
    shared by GPU `blocked_kv.hip.cpp` and NPU `npu_snapshot.hpp` /
    `npu_blocked_kv_attn.hpp`.
  - Unit test outlier cosine (`peak/RMS >> 3.5`): `q8_blocked` `0.999927` ->
    `q8_rot` **`0.999994`** (12× less error); `k8v4` V `0.983365` -> `k8v4_rot`
    **`0.997966`** (8.2× less error, `4.92×` KV ratio); `q4_blocked` `0.984610`
    -> `q4_rot` **`0.998118`** (`7.11×` KV ratio).
  - AVX-512 microbench (`d=128`, `npu_prefix_cache_test`):
    - `seq=4096`: `f32` `119.9 us/head` | `k8v4_rot` **`62.6 us` (`1.91×`)** |
      `q4_rot` **`77.2 us` (`1.55×`)**.
    - `seq=16384`: `f32` `903.4 us/head` | `q8_blocked` **`450.8 us` (`2.00×`)**
      | `q8_rot` `605.7 us` (`1.49×`) | `k8v4_rot` `672.0 us` (`1.34×`) |
      `q4_rot` `711.0 us` (`1.27×`).
  - End-to-end Krackan (`chart.png`, after zero-copy `PrefillAppendAttnF32` /
    direct `kv_` commit / fused `DecodeHeadBlocked`):
    - `qwen3.5-2b-npu`: `f32` `c1=12,686 / h1=4,713 / h2=2,796 ms`
      (`137.18 MiB`, `IDENTICAL`) | `q8_rot` `93.05 MiB` `IDENTICAL` |
      `k8v4_rot` `89.29 MiB` `IDENTICAL` | `q4_rot` `h1=4,602 / h2=2,771 ms`
      (`85.54 MiB`, `DIFF@310` trailing period).
    - `qwen3.5-4b-npu`: `f32` `c1=24,191 / h1=10,545 / h2=7,087 ms`
      (`361.28 MiB`, `IDENTICAL`) | `q8_rot` `243.60 MiB` (`DIFF@111`) |
      `k8v4_rot` `233.58 MiB` (`DIFF@111`) | `q4_rot`
      `h1=9,467 / h2=5,996 ms` (`223.57 MiB`, `IDENTICAL`).
    - `lfm3-vl-2b-npu` (non-fused CPU attention + sliding-window):
      `f32` `c1=62,917 / h1=60,676 / h2=26,325 ms` (`63.77 MiB`, `IDENTICAL`) |
      `q8_rot` `19.44 MiB` (`3.28×`, **`IDENTICAL`** — rotation fixed unrotated
      `q8_blocked` `DIFF@344`) | `k8v4_rot` `h1=44,515 / h2=19,448 ms`
      (`15.66 MiB`, `4.07×`, **`IDENTICAL`**) | `q4_rot`
      **`c1=46,491 / h1=43,852 / h2=21,979 ms`** (`11.89 MiB`, **`5.36×`**,
      **`IDENTICAL`**).
