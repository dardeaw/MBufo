# Windows NPU Port (Path B: HRX on both platforms)

Status (2026-12-19): one MBufo codebase builds and runs on Linux (production)
and on Windows with the same model/engine code on both. Windows has two exe
flavors: `windows-npu` (NPU-only, `ENGINE_ENABLE_HIP=OFF`, no HIP imports) and
`windows-hip` (GPU LLM + the same in-process NPU services; this is what the
local production server on port 8741 runs). Milestones 1-5 are done and every
modality passes a correctness smoke on Windows (`tools/windows/smoke.ps1`).
What remains is **speed, not correctness** (see "Handoff status" and "Windows
performance findings" below), plus release packaging (zip + tag).

Division of labor while Linux kernel work is in flight on the Strix Halo box:
`src/core/compute/npu/` kernels, xclbin designs and `CMakeLists.txt` are owned
there; Windows-side changes stay in platform leaves, serve code, docs and tools.

## Backend policy (2026-12-18)

Modality-to-backend assignment is fixed by design, not by preset:

- **GPU = LLM only.** The HIP backend serves chat/completions and nothing
  else. GPU time/memory must not be consumed by audio/vision workloads.
- **NPU+CPU = everything else.** ASR, TTS, Whisper, vision, embedding,
  rerank and image run on the HRX NPU backend with CPU heterogeneous
  offload (host decode layers, `CpuPackScope` host GEMM, KV/norms on host).
  CPU is always present, so this path needs no HIP code at all.

Consequences:

- NPU builds (`windows-npu`/`linux-npu`, `ENGINE_ENABLE_HIP=OFF`) compile
  no HIP code: HIP sources are excluded at build time (compile firewall),
  not merely disabled by a runtime switch. The hip/npu preset axis is
  being retired in favor of per-OS presets with capability auto-detection
  (`FASTFLOW_SDK_DIR` -> NPU, ROCm presence -> HIP) and runtime hardware
  probing for defaults (e.g. gfx1151 -> GPU default, gfx1152 -> NPU).
- **Artifact-driven routing (updated 2026-12-19, `0bc9e7e9` / `b9f5bee4`).**
  Device placement comes from the artifact kind in `model_mapping.json`
  (`gpu_hip` / `npu` / `npu_sidecar`), not from legacy backend env vars.
  `MBUFO_ASR_BACKEND`, `MBUFO_TTS_BACKEND`, and `MBUFO_IMAGE_BACKEND` have been
  removed; dev/diagnostic flags (`MBUFO_NPU_NO_FUSED`, `MBUFO_NPU_CPU_BASELINE`,
  `MBUFO_TTS_ALL_NPU`, `MBUFO_TTS_ALL_HOST`, `MBUFO_HOST_THREADS`,
  `MBUFO_ASR_FP32_HEAD`, `MBUFO_ASR_OLD_HEAD`) and path vars
  (`MBUFO_*_MODELS_DIR`, `MBUFO_VISION_GRAPHS_DIR`) remain.
- GPU+NPU heterogeneous serving (encoder on GPU + decoder on NPU, GPU
  prefill + NPU decode) is a future opt-in `--backend hybrid`, not a
  default; on small iGPUs (gfx1152) sync/transfer costs likely erase the
  gain.

Windows findings (2026-12-18, Krackan dev machine, windows-npu build):

- **HIP isolation verified**: `objdump -p build/windows-npu/mbufo.exe` imports zero HIP/ROCm/rocBLAS DLLs; `serve asr/tts --backend gpu` fails fast with a clear error on HIP-off builds.
- **Whisper NPU**: transcribes `jfk.wav` verbatim (`3732 ms`).
- **Qwen3-ASR NPU (`--backend npu`)**: fixed prefill bug in `Qwen3NpuDecoder::RunLayersImpl` (`else if (fast_host && !append_kv)` so AVX-512 hosts do not fall into `T=1` `DecodeHead` during prefill). Transcribes `jfk.wav` verbatim (`14130.2 ms`).
- **Qwen3-TTS NPU (`--backend npu`)**: fixed by the same prefill branch fix; Base ICL synthesis completes cleanly (`HTTP 200`, `41718.2 ms`, `161324` bytes WAV).
- **Qwen3.5-4B Vision NPU (`qwen3.5-4b-npu`)**: fixed three Windows/VLM issues:
  1. `npu_vision_service.cpp` now shares `hrx_rt.quant()` instead of opening a second `HrxSession`.
  2. `npu_quant_gemm.cpp` disables `ovl.xclbin` auto-overlay on `_WIN32` (pipelined overlap was disabled too, until sliced staging buffers replaced it) (plus `runlist` fallback in `HrxSession::FlushPending`), eliminating Windows MCDM `0xc01e0200`.
  3. `qwen3_decoder_npu.hpp` disables the broken `GdnHeadChunk64Avx512` path (`GdnHeadStep128Avx512` active), fixing VLM garble.
  Chart smoke (`chart.png`) passes accurately (`A: 28`, `B: 83`, `C: 15`, `214` tokens).

## Handoff status (2026-12-19)

Everything below was measured on the Krackan dev machine (Ryzen AI 7 350,
XDNA2) through the production server on :8741 (`windows-hip` build). The Strix
Halo box (.55) was offline during this work and is expected back on
2026-12-20; the table separates what Windows closed from what waits for it.

| Area | State | Next owner / action |
|---|---|---|
| Correctness, all modalities | Done. `tools/windows/smoke.ps1` passes against :8741 (health, llm, whisper, asr, tts, vision). | - |
| NPU memory after eject | Fixed on Windows (see "Memory after ejecting"). Linux behavior with a device restart is unverified. | .55: run the load/request/eject cycle once on Linux |
| Speed of Whisper, ASR, TTS, vision | Not a bug. Every GEMM is one synchronous NPU dispatch because the Windows kernel directory has no `fused_layer/` xclbins. | .55: copy the compiled `fused_layer/*.xclbin` set; Windows then loads them through `hrx.dll` |
| TTS reference speed | No baseline: FLM v1.0.16 has no TTS model and Linux was never measured for the same request. | .55: time the same voice-clone request on Linux |
| Autostart | Statically verified (HKCU Run `MBufoTray` points at an existing exe, the user environment variables are persisted, and a server started with only the registry environment serves the full catalog). A real reboot has not been done yet. | Reboot once, then run the smoke test |
| Vision graph generator | `build_qwen35_graph.py` exists only in `/tmp` on the Linux host. | .55: copy it into `tools/` |
| Merge risk | `033196ce` (13 CPU-opt files) and `0bc9e7e9`/`b9f5bee4` (serve routing) are pushed to `origin/main` and do not touch `.55`'s uncommitted kernel files. Older additive edits (`ShutdownHrxDevice`, `SharedQuantEngineIdle`) touched `npu_device_hrx.*` and `npu_op_graph.*`. | .55: `git pull` cleanly; resolve only trivial context conflict in `npu_device_hrx.*` if any |

## Windows performance findings (2026-12-19, `windows-hip` build serving :8741)

All modalities are correct; the gap to Linux/FLM is speed. Measured warm unless
noted:

| Modality | Before CPU-opt (2026-12-19 AM) | After `033196ce` (8T `PoolFor` + OMP fix + Q8 head) | Reference | Notes |
|---|---:|---:|---|---|
| Whisper-V3-Turbo, 11 s clip | 3.8–4.5 s | **3.56 s** (standalone, warm) | FLM 1.66 s | encoder 3.12 s (GEMM 2.47, attention 0.50, LN 0.05, GELU 0.03, conv 0.03); decoder 0.34 s for 26 tokens |
| Qwen3-ASR-1.7B, 11 s clip | 7.4–11.1 s | **6.58 s** (standalone, warm) | Whisper 3.56 s | verbatim transcript; `head` (26 tok) 2,496 → **222 ms** (Q8) |
| Qwen3-TTS-1.7B voice clone, 4.16–4.48 s audio | 53–55 s (cold 66 s) | **45.3 s warm / 52.8–56.0 s cold** | none (FLM has no TTS model, Linux not measured) | `prompt+spk` cold 5.46 → **2.16 s**, warm **41 ms** (cached); `vocoder` warm 4.51 → **2.75 s**; remaining ~39 s is `npu_quant_gemm.cpp` CPU FP32 `sgemm` |
| Qwen3.5-4B vision, chart.png | 7.8 s prefill + 0.65–0.7 s/tok (1.5 tok/s) | not re-measured after `033196ce` | Linux fused decode 67 ms/tok (14.9 tok/s) | first request adds ~14 s lazy pack; reading correct (A 28, B 83, C 15) |
| Qwen3.5-0.8B GGUF on iGPU (gfx1152) | decode 68–73 tok/s | unchanged | - | HIP path, no NPU involved |

### Where the time goes

NPU workloads are primarily dispatch/GEMM-bound on the NPU once host ops are
parallelized, **but** before `033196ce` Windows also suffered severe host-side
single-threading because `windows-hip` builds without OpenMP (`HostThreads()`
returned `1`, leaving 12 `#pragma omp` loops single-threaded). After fixing
that (see "Host CPU 異構優化指南與交接清單" below), the remaining gaps are:

- **Vision decode** (`MBUFO_VISION_PROF=1`, ms per generated token): `gateup-gemm`
  226, `o-gemm+kvcopy` 186, `down-gemm` 112, `qkv-gemm` 32, attention about 1.
  NPU time is 93% of the GEMM wall and host work 7%.
- **TTS** (`MBUFO_TTS_PROF=1`, one 52-frame request, 85 s in total): prompt and
  speaker encoding 5.7 s, talker+predictor generate 73.8 s, vocoder 5.8 s.
  Inside generate, the 780 decode calls spend `gateup-gemm` 14.1 s, `qkv-gemm`
  13.2 s, `down-gemm` 13.1 s and `o-gemm+kvcopy` 12.7 s (53 s of GEMM);
  attention is 0.5 s and every host step is below 0.1 s.
- **Whisper**: the encoder GEMM is 2.34 s of the 3.8 s, and the sidecar adds
  nothing over the standalone run.

Causes found in the code and kernel directory:

- The Windows kernel directory has no `fused_layer/` xclbins (`FusedDecodeLayerOp`,
  `FusedGdnDecodeLayerOp`, hybrid and LM-head kernels are Linux build artifacts), so
  every layer runs `FallbackDecodeLayerOp` with one synchronous dispatch per GEMM.
- The 12-binding `q8_gemv4_kv` kernels cannot load under the 6-entry BO-table cap,
  so decode uses the 3-binding `q8_gemv` fallback.
- `ovl.xclbin` auto-overlay is disabled on `_WIN32` (the `0xc01e0200`
  workaround). Pipelined overlap was disabled as well; it is enabled again since
  its second buffer set is sliced from one allocation (see the checklist below).

Next steps for Windows speed, in order: copy the compiled `fused_layer/*.xclbin`
set (5-BO full-attention, 4/5-BO GDN and hybrid, LM-head) from the Linux build host
into the Windows kernel directory and load them through `hrx.dll` (their BO count
is within the 6-entry cap).

Open observation (not yet explained): an earlier :8741 process ran every NPU
modality about 1.5-2x slower than the same exe run standalone (Whisper 5.9 vs
3.85 s, ASR 13.2 vs 7.4 s, TTS 114 vs 53 s, vision 1.2 vs 0.65 s/token) while
process power throttling (EcoQoS) was off; after a restart the slowdown is gone,
so it looks like process or NPU state that degraded over a long uptime rather
than a build difference. If it comes back, restart the server and compare before
profiling. It also appeared once right after a fresh restart on 2026-12-19 (full
smoke on a just-built exe: Whisper 3.8 s and ASR 7.8 s normal, but TTS 85 s and
vision 383 s against 55 s and 157 s earlier the same day), so it is not tied to
uptime alone; the long TTS/vision requests are the ones that stretch. Whether it
is thermal or power state, or contention with another NPU client, is still open.

> Update 2026-12-24: the fused decode kernels are now installed on the Windows
> test machine and used by Qwen3-TTS. Statements in this file that Windows has no
> `fused_layer/` xclbins describe the state before that.

## NPU engine checklist for new models

Learned while speeding up MOSS-Image, FLUX.2-klein, Z-Image-Turbo and Qwen3-TTS.
The first two items only cost time on Windows, so a Linux-only test does not show them.

1. **Count buffer objects, not slices.** Windows accepts at most 6 buffer objects
   per submission. Separate allocations for each activation and result slice split
   a GEMM chain into many submissions. Take them from one allocation with
   `AllocSliced` (`npu_quant_gemm.cpp`). Q4 GEMM at M=1046: 12.28 to 9.09 ms and
   62.63 to 48.93 ms, same output. The second buffer set for pipelined overlap is
   sliced the same way, which saves about another 15% at M=1536.
2. **Write AVX-512 guards for clang too.** Use
   `(defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)`. Windows
   clang does not define `__GNUC__`, so a `__GNUC__`-only guard compiles the
   scalar loop without a warning. `target_clones` stays Linux-only.
3. **Vectorize and thread element-wise host work.** A scalar `std::exp` over
   `tokens x hidden` is slow enough to show up in the profile. Reuse `Exp512` (`npu_host_math.hpp`),
   `SwigluRow` and `HeadNormRope` (`dit_host_ops.hpp`) and `GroupNormChannelsLast`
   (`npu_host_norm.hpp`), and run rows through `PoolFor`.
4. **Reuse scratch buffers.** Allocating and zeroing them in every block costs page
   faults. Keep them in the engine and free them with `ReleaseScratch()` after the
   last step.
5. **Check the attention kernel length.** Time follows `heads x padded length^2`.
   `NpuFlashAttention` runs several passes of a shorter kernel when that is cheaper:
   30 heads at 1056 tokens took about 103 ms padded to 4608 and take 20 ms in two
   passes of a 1536 kernel. Set `NPU_FLASH_PROF=1` to see the padding per call.
6. **Budget resident memory.** On a 22 GB Windows host, Z-Image failed with
   `0xc01e0200` while the text encoder stayed resident next to the DiT (about
   11 GB) and works when it is released, also with a Q4 encoder. That this is a
   limit of half the host memory is an assumption that fits this one machine.
   After such a failure every later request in the process failed too, so
   retrying does not help. `TeRetention` (`npu_image_backend.cpp`) keeps the
   encoder when both fit and otherwise alternates it with the DiT; give it the
   packed sizes of the new model.
7. **Compute what is constant once.** Cache prompt embeddings and caption
   refinement across steps and requests.
8. **Test more than one shape.** Include a long prompt and a non-square size: both
   were broken in Z-Image (captions over 32 tokens overran a buffer, and position
   ids assumed a fixed grid width).
9. **Clear cache rows the kernel can still read.** The fused decode kernel masks
   attention scores past the current position but still multiplies the value rows
   in the same 16-row block. Large values left there by the previous request share
   its block exponent and cost precision. `FusedDecodeLayerOp` clears stale rows
   on every sync and rewind; a new kernel with a device-side cache must do the
   same. This made the second Qwen3-TTS request run on without an end token.
10. **Send the same request twice.** Same seed, same output. A one-request test
    does not show state carried over between requests.
11. **Size and flush only what is used.** Give a cache `max_seq` rows plus block
    padding, not a fixed 128 MB per layer (Qwen3-TTS has 33 layers), and flush
    only the rows written.
12. **Do not keep a caller's error pointer.** Store errors in the object; the
    string passed to `Open()` may be gone when a later call fails.
13. **Poll `cancelled` in every generation loop,** so a disconnected client does
    not hold the NPU until the token limit. On Windows pass only `POLLIN` to
    `WSAPoll`: with `POLLERR` or `POLLHUP` in `events` the call fails, and no
    disconnect is ever seen.
14. **Run one to four rows on the host in int8** (`HostQ8Rows`) when a layer has no
    fused kernel. A dispatch per small matrix costs more than the multiply:
    InternVL2.5 decode went from about 55 to 16 ms per token, with the same text.
15. **Do not assume the compiler vectorizes a dot product.** Without `-ffast-math`
    a float reduction stays scalar. Explicit AVX-512 made host attention 9 to 11
    times faster at 600 tokens, within 1.2e-6 of the scalar result.
16. **Never fall back to another device for a long input.** Handle the model's whole
    window or return an error. Test past every length limit in the code.
17. **Measure a CPU/NPU crossover on the machine that runs it.** A threshold taken
    on one host made short embeddings 3 to 5 times slower on another.

Set `NPU_DIT_PROF=1` for the time split per denoising run. Compare output with
the previous build (cosine or fixed-seed image) before keeping a change.

## Memory after ejecting an in-process NPU model (fixed 2026-12-19, Windows)

Cause: HRX keeps freed buffer memory in its device heap (128 MB slabs) for
reuse and never returns it while the device lives, so after one inference
request an ejected Qwen3.5-4B vision model left about 4.7 GB committed
(2.7 GB resident) in the server. It was not a growing leak: a load/eject cycle
without a request returned to baseline, and retention was flat across cycles.
Not the cause (each tried and measured): returning freed CRT heap (`HeapCompact`
/ `_heapmin`), emptying the `HrxNpuRuntime` matrix pool, synchronising the
stream, clearing the loaded iron kernels (the last one also breaks flash
attention for the next request).

Fix: `NpuVisionService::Unload` now, once the last in-process model is gone,
shuts down the runtime and, when no other model holds the shared quant engine
(`graph::SharedQuantEngineIdle()`), the HRX device itself
(`npu::ShutdownHrxDevice()`); the next load starts it again. Windows only: the
Linux amdxdna path has not been checked with a device restart.

Measured on a throwaway server (vision load, request, eject, three cycles) and
on 8741 after the full smoke test:

| After eject                  | Before | After          |
| ---------------------------- | ------ | -------------- |
| Resident (working set)       | 2.7 GB | 0.3-0.5 GB     |
| Committed (private bytes)    | 4.7 GB | 2.3-2.6 GB     |

What the remaining ~2.3 GB of commit is (traced 2026-12-19 by hooking
NtAllocateVirtualMemory and matching the surviving addresses): not HRX and not
a leak. HRX itself holds nothing at shutdown (a tracker on every owning BO showed
0 live). The 16 untouched 128 MiB regions are OpenBLAS's per-thread work buffers
(libopenblas.dll, 16 threads set in `npu_host_math.hpp`), allocated by the
host sgemm path and kept until the DLL unloads; OpenBLAS exports no way to free
them. They are bounded (threads x 128 MiB), do not grow across cycles and are
almost all paged out (the whole process has a ~50 MB working set 10 s after eject).
Lowering the thread count would shrink them but slows host sgemm (the FLUX.2 VAE
took 9.1 s with 8 threads and 6.9 s with 16), so it was left alone. Ejecting a sidecar model (ASR/TTS/Whisper) is unaffected because it
stops its process.

Known limitation (2026-12-20): on the `windows-npu` build, GGUF loads through
the llm server's admin API (embedding/reranker/chat) fail with
"HTTP inference requires the HIP backend" — the embedding branches of
`InferenceBackend::load()` sit inside the `#if ENGINE_ENABLE_HIP` guard.
Use the `windows-hip` build (the :8741 production server) for GGUF
embedding/rerank loads until the guard is restructured; NPU servables
(sidecars, vision, ASR/TTS/Whisper/D3 devices) are unaffected.

## Operating notes (Windows)

- **Environment.** Start the server from a shell that has the user environment
  (`MBUFO_MODELS_DIR`, `MBUFO_VISION_MODELS_DIR`, `MBUFO_VISION_GRAPHS_DIR`).
  A tray started from a shell without them serves an empty catalog (only the
  sidecars). The `MBufoTray` autostart entry in HKCU Run gets the right
  environment at logon.
- **Sidecar logs.** Sidecar stdout/stderr, including the profile lines above,
  goes to `<drive>:\tmp\mbufo-sidecars\<model-id>.log`, or `MBUFO_SIDECAR_LOG_DIR`
  when set.
- **GGUF load and `max_context`.** Loading a GGUF with the default
  `max_context` (the model maximum, 262144 for Qwen3.5) needs about 4 GB of
  session memory, and the machine shares 21.7 GB between host and iGPU. A second
  `mbufo serve` process next to :8741 therefore failed with `bad allocation` at
  the sessions phase (131072 and lower load, and `sessions=1` does not help at
  262144), while :8741 itself loads it. The failure depends on free memory at that
  moment: right after a fresh :8741 start the same default load succeeded on a
  second server. The error text is now "out of memory while allocating Qwen
  sessions for max_context=N; free memory or load with a smaller max_context". It
  was observed live (2026-12-19) with :8741 holding the Qwen3.5-4B vision model
  (about 9.7 GB still available) and a second server loading the 0.8B GGUF at the
  default context. Pass `max_context` to `/admin/load` on throwaway servers. The earlier
  check in `/admin/load` (`insufficient_memory`, estimated from weights only) does
  not account for the session memory of a large `max_context`.
- **Build tree.** `C:\mt\mbufo-latest` is a plain copy of this repository (the
  toolchain needs an ASCII path). `powershell -File tools\windows\sync-build-tree.ps1
  [-DryRun]` copies only files whose content differs (ignoring CRLF/LF) and stamps
  them with the current time so ninja rebuilds them. Copy-Item alone keeps the old
  mtime and the build silently skips the change. The final `mbufo-server` symlink
  step of the build fails without symlink privilege and is harmless.
- **Formatting.** `tools/ci/check-format.py` needs the Nix-pinned clang-format and
  its file list is too long for a Windows command line. With a local clang-format
  (other version than CI), check only the files you touched.

## Smoke test

`tools/windows/smoke.ps1` drives a running server over HTTP and checks every
modality: `llm` (GPU chat), `whisper`, `asr`, `tts` (voice clone from a
reference clip), `vision` (Qwen3.5-4B chart reading). Each NPU model is loaded
through `/admin/load` and ejected afterwards, models that were already loaded
are left alone, and nothing is killed. Exit code 0 means every selected check
passed.

```
powershell -File tools\windows\smoke.ps1                      # all checks against :8741
powershell -File tools\windows\smoke.ps1 -Only whisper,asr    # a subset
powershell -File tools\windows\smoke.ps1 -Skip tts,vision     # skip the slow ones
```

TTS and vision take minutes on Windows today (see the table above); the
defaults wait up to 15 minutes per request.

## D3 decide (native, replaces FLM sidecar)

Contract: upstream `d3-code-readout-v1`, wire-compatible with FastFlowLM's
`/v1/systemone` so existing clients keep working.

- `POST /v1/systemone` `{"state": any, "questions": {id: {type, criteria,
  instructions?}}, "model"?}` → `{"model", "answers", "usage"}`.
- `choice`: `criteria {key: description|null}` (1..255) →
  `{"type":"choice","choice":key,"probabilities":{key:p},"confidence":1-H/ln(n)}`.
- `noul`: optional criteria for `"false"`/`"true"` →
  `{"type":"noul","noul":P(true)}`.
- `score`: `criteria [level, ...]` (2..10) →
  `{"type":"score","score":Σ i·pᵢ,"probabilities":{"0":p,...},"confidence":...,"legend":{...}}`.
- `usage`: `{"input_tokens": N, "output_tokens": 0}`. Malformed questions →
  HTTP 422 `{"detail": ...}` (native returns a plain message; upstream's
  `invalid_questions` map is a documented difference).

Implementation (`src/cli/serve/d3_service.cpp`, engine
`src/core/compute/npu/npu_d3.hpp`):

- Loads the HF safetensors package (`vllm-sr/d3-*`) directly — no FLM model
  files involved. Tower: Qwen3.5 backbone (hybrid GDN causal scan + full
  attention NON-causal for D3), weights packed Q8 (default) or Q4 on the NPU
  engine; readout (`readout.safetensors`, [255, hidden]) on host.
- Prompt bytes are pinned by `d3_format.py` semantics: fixed system prompt,
  `State:` / `Question:` / `Options:` rendering with codes `A..` assigned in
  option order, closing line, empty think block. Tokenized with the package
  `tokenizer.json`.
- Readout: last-token hidden → 255 code logits → subset softmax over the
  question's options (temperature from `decision_config.json`, default 1.0).
  The readout GEMV itself uses the shared `RowQ8Head` quantization tier
  (see Backend policy) once the device-kernel tier is unavailable.
- Images/videos: not supported by the native runner yet (422 with message);
  text-only is the verified path. Admin specs `d3-*-npu` launch
  `mbufo serve d3` (kind `kMbufoDecide`); the FLM `--decision` spawn route
  has been removed. Model dirs: `<models root>/d3-{lite,nano,mini,turbo,ultra}`
  (override `MBUFO_D3_MODEL_DIR`).
- Verification status: FLM-vs-native battery done (choice/noul/score
  agree, max |Δp| <= 0.069 pre-readout-Q8; readout Q8 vs FP32 diff
  0.0008); lite/mini spot-checked. turbo/ultra (51 GB) not yet smoked
  on the 21 GB Windows box.

## Qwen3-VL-2B bundle self-generation (2026-12-20)

`qwen3-vl-2b-npu` bundles are generated locally by
`tools/build_qwen3vl_bundle.py` from the stock HF checkpoint
(`Qwen/Qwen3-VL-2B-Instruct`); the loader does not auto-generate this
family yet (kQwen35 only). Key details: same ViT block topology as
Qwen3.5 plus DeepStack merger branches after blocks 5/11/17 (fetches
ordered main, ds0, ds1, ds2); axial 2D rope (h-angle dims 0-15, w-angle
dims 16-31, duplicated to 64); pos/rope rows must be permuted to the
host patchify's spatial-merge token order. Verified end-to-end on
Windows (chart values correct).

GOT-OCR2 vision bundle is generated by `tools/build_got_bundle.py`
from the stock checkpoint (`ucaslcl/GOT-OCR2_0`): SAM-style ViTDet
encoder (patch-16, 64x64 tokens, 12 blocks with window-14 attention
except global blocks 2/5/8/11), decomposed relative-position biases
baked into `[H*H, 64]` tables for the runner's `sam_attn` op, neck
(1x1 conv + LN2d + 3x3 conv + LN2d), stride-2 net_2/net_3, flatten to
256 tokens, `mm_projector_vary` on top. The LM dir `got-ocr2-hf` is
assembled by `tools/build_got_hf.py` (key remap to
`language_model.model.*`, tied head, GOT-resident tokenizer.json:
Qwen2.5 BPE base with GOT added_tokens `<img>`=151857 etc.).
Verified end-to-end on Windows: `/v1/ocr` on the chart fixture reads
the values correctly (32s wall).

## Head quantization verification addendum (2026-12-20)

Shared host head: `HostLmHead` (`npu_host_lm_head.hpp`; the old
`RowQ8Head` header is a compat shim) exposes `Argmax` (greedy),
`Logits` (full vocab; caller applies temperature/top_k/top_p/
repetition penalty), `TopK`, and `EmbedRow` (tied lookup). Tier order
is unchanged everywhere: device lm_head kernel first, host Q8 second,
FP32 last — the host tier never overrides an available device kernel
(Windows simply has no compiled kernels, so host Q8 is the default
there). Instances are model-State members built at load (no statics);
eject frees them with the instance.

Memory policy: after `Build`, tied tables drop FP32 and serve lookups
via `EmbedRow`. Servable ASR does this by default (sidecar log:
`fp32 1188.0 MB released, q8 resident 297.3 MB` for the
151936x2048 embed; transcripts identical on both fixtures, eject +
reload rebuilds). Untied heads keep FP32 only when their A/B env
fallback is set at load. Decoder-side caches never held FP32 copies.

Servable Qwen3-ASR (`qwen_asr_npu_runner.cpp`) does not use the shared
decoder `LogitsTop1` tiers; it has its own head path with no device
lm_head tier: default shared `RowQ8Head`, `MBUFO_ASR_FP32_HEAD=1`
inline FP32 argmax, `MBUFO_ASR_OLD_HEAD=1` legacy full `HeadLogits`.
Measured via admin-loaded `qwen3-asr-1.7b-npu` on `jfk.wav`
(identical transcript in all three): Q8 12.84s, FP32 13.13s,
OLD 14.21s wall.

Group-wise Q8 (64/128 dims per scale) exists in `HostLmHead` for
logit-sensitive paths, gated on verification: logit cosine + top-1
agreement on REAL hidden rows (dumped via `MBUFO_HEAD_DUMP` from an
FP32 run) plus an end-to-end A/B. Synthetic-hidden mirrors are not a
sufficient gate — they rated group128 better on the TTS tables, but
on real talker hiddens (n=46) per-row had lower top-1 logit MAE
(0.0129 vs 0.0157; top-1 agreement 100% both) and end-to-end sampled
TTS matched FP32 under per-row while group128 diverged (111360 vs
88320 frames, both runs). So: D3 readout is wired group128
(probabilities match per-row within 0.002 e2e); TTS talker/predictor
stay per-row; greedy ASR/Whisper/VLM stay per-row (verified
identical outputs). Revisit group wiring only with real-hidden dumps
from the target path.

TTS determinism caveat: wav hashes are load-dependent (FP32 greedy
run-to-run hashes differ at identical frame counts; sampled matches
FP32 under matched back-to-back conditions: SHA-256 `55fa1bd9…`,
88320 frames). Judge TTS modes by frames/decoded content + the
real-hidden gate, not single-run hashes. The greedy codec-token
divergence documented under Backend policy remains, hence
`MBUFO_TTS_FP32_HEAD=1` stays as the escape hatch while Q8 stays
default-on per product decision.

## Vision bundles (graph_ref)

The NPU vision models need two things under the vision roots:

- weights under `$MBUFO_VISION_MODELS_DIR` (the Hugging Face checkpoint as-is,
  for example `qwen3.5-4b/` with the sharded safetensors, tokenizer and config);
- a generated graph bundle under `$MBUFO_VISION_GRAPHS_DIR` (for example
  `qwen35_4b/` holding `graph.json` and an FP32 `model.safetensors`, about
  1.3 GB for the 4B ViT and merger).

On the dev machine both variables are user environment variables
(`C:\mt\mbufo-models` and `C:\mt\vision-graphs\graph_ref`). Bundles are
platform-independent artifacts, so copy them from the Linux build host
(`/home/dardeaw/testsets/graph_ref/<name>`) instead of regenerating them on
Windows. The generator is not in this repository: it was a one-off script
(`build_qwen35_graph.py`, run against the stock checkpoint; the 2B bundle
`qwen35_2b` is identical except for the merger output width 2048) that only
existed in `/tmp` on the Linux host. Recover it from there, or rebuild it from
`docs/models/qwen3.5-4b/README.md` (graph layout) before the next new vision
model, and check it into `tools/` at that point.

## Decision: B (keep the HRX backend) over D (switch to XRT)

Two candidate routes existed for Windows NPU support:

- **B — port the existing HRX backend** (`src/core/compute/npu/`,
  `HrxSession` over `libhrx`/`hrx.dll`). Linux keeps amdxdna via
  `libhrx.so.0`; Windows links the FastFlow SDK's `hrx.dll`/`hrx.lib`
  (MCDM/KMT provider) from the relocatable `fastflow-sdk-windows-x86_64.zip`.
- **D — replace the device seam with upstream gufo's XRT layer**
  (`src/platform/npu`, `gufo::npu`) and dispatch through `xrt_coreutil.dll`.

B won on evidence gathered 2026-12-16 on the development machine
(Ryzen AI 7 350 / Krackan, NPU driver 32.0.20101.3760):

1. **The HRX seam already fits our engine.** `HrxSession` exposes
   `LoadIronKernel` (`hrx::build_executable`), `AllocBo` (`hrx::ext::bo` with
   `bind_offset_` sub-slicing), `RunKernelSync`/`RunKernelChain`
   (`hrx::run`/`runlist`). The GEMM streaming design (one resident BO, bind
   slices at offsets, macro instruction streams) depends on `bind_offset_`.
   Upstream `gufo::npu::Buffer` binds whole buffers by kernel argument index
   (opcode-3 convention) with no offset slicing, so D means redesigning the
   device layer, not swapping it.
2. **The `hrx_cpp` C++ API is identical on Linux and Windows** (mlir-aie
   documents backend selection by environment variable, design code
   unchanged; the Windows SDK self-test dispatch passes on this machine).
   The only known API skew is `build_executable`: Linux SDK headers
   (fastflowlm wheel `0.1.0.dev20261110`) take 4 arguments, Windows SDK zip
   v0.1.0 takes 5 (adds `xclbin_digest`). Handled by a CMake feature-detect
   (`MBUFO_HRX_DIGEST_API`), not by forking the source.
3. **HRX on Windows is proven working today** on this machine: `fastflow
   probe/doctor/self-test` all pass, golden-output dispatch is byte-exact,
   and FLM v1.0.16's HRX build serves `qwen3:0.6b` (median decode
   80.3 tok/s vs XRT build 96.0 tok/s — XRT is faster today; see below).
4. **One backend on both platforms** satisfies the "same MBufo" requirement
   with a single seam to maintain: Linux = `/dev/accel` amdxdna HAL,
   Windows = MCDM/KMT HAL, same `libhrx` C++ surface above it.

Known cost of B (accepted): raw decode throughput trails XRT by ~16-20% on
dispatch-bound small models (measured 2026-12-16, FLM qwen3:0.6b:
HRX 80.3 vs XRT 96.0 tok/s; TTFT 0.987s vs 0.931s; serving RSS within 50 MB).
MBufo's GEMM-dominated shapes amortize dispatch overhead better than
FLM's 0.6B decode loop, and macro-stream batching already exists in
`HrxSession`. Revisit D only if profiling of MBufo models on Windows shows
the gap dominates.

## Why the core port is tractable

The platform layer was already designed for Windows (leaf headers document
Windows semantics: volume serial/file index in `fs.hpp`, `HANDLE`-based
`PlatformFile`, `%LOCALAPPDATA%`, overlapped I/O notes):

| Leaf | Linux | Windows status |
|---|---|---|
| `mapped_file` | `mapped_file.cpp` (internal `_WIN32` branches) | present |
| `net` | `net.cpp` (internal `_WIN32` branches) | present |
| `publish` | `publish.cpp` (internal `_WIN32` branches) | present |
| `os_info` | `os_info.cpp` (internal `_WIN32` branches) | present |
| `shutdown_signal` | `shutdown_signal.cpp` (internal `_WIN32` branches) | present |
| `prefault.hpp` | header dual-platform (SEH touch on Windows) | present |
| `fs` | `fs_posix.cpp` | `fs_windows.cpp` (adapted from upstream, MIT) |
| `pages` | `pages_posix.cpp` | `pages_windows.cpp` (adapted from upstream, MIT) |

Remaining non-leaf POSIX surface is patterned and small: direct `mmap` in a
few loaders (`gguf_reader.cpp`, safetensors loaders go through
`RawMappedFile`), `unistd.h` for `getpid`/`access`/`isatty` in CLI files,
`fcntl.h` open flags. These get platform helpers or `_WIN32` shims, never
per-file forks.

## Milestones

1. **Kernel compat probe (decisive)**: load + dispatch MBufo's existing
   Strix-Halo-built bundles (`add_bf16_262144`, `colsum_*`, `argmax_*`,
   `q8_256x256`) through Windows `hrx.dll` on Krackan (npu2, 8 columns,
   firmware 1.1.2.64). Both targets are AIE2P; if bundles load and produce
   correct results, no IRON recompilation is needed for Windows. If not,
   the IRON designs in `src/core/compute/npu/assets/` must be recompiled
   for the Windows target (FastFlow SDK compiler wheel provides the
   toolchain on Windows).
   **Verdict (2026-12-16): PASS.** `add_bf16_262144`, `colsum_c8_bf16`,
   `argmax_bf16_152064`, `gelu_bf16_262144`, `overlay_q8/ovl` and
   `flash_c128_h16_p1024` all `LOAD_OK` through Windows `hrx.dll` on
   Krackan; `add_bf16_262144` dispatches bit-exact over all 262144
   elements (~126 us per sync dispatch at default powermode). No IRON
   recompilation needed. (Probe contract note: retain the executable
   before each `hrx::run`, exactly as `HrxSession::RunKernelSync` does —
   the run destructor releases its reference.)
2. **Build skeleton**: CMake gate accepts Windows x86-64; WIN32 defines;
   `fs_windows.cpp`/`pages_windows.cpp`; NPU block links `hrx.lib` (no
   rpath; `hrx.dll` staged beside executables); digest feature-detect.
   Linux build untouched and re-verified on .55 after each step.
   **Done (2026-12-16):** `MBUFO_PLATFORM_ONLY` builds `mbufo_platform` +
   `tests/platform/platform_smoke.cpp`; 17/17 checks pass on Windows
   (MinGW g++ bring-up toolchain; MSVC Build Tools install to be retried
   with a long timeout — first attempts died on a 30 s tool timeout and a
   winget 0x8A15002E). One portability fix landed in `mapped_file.cpp`
   (`isatty` spelling under MinGW vs MSVC `_isatty`).
3. **First model**: smallest NPU model runtime + a CLI/test driver builds
   and runs on Windows (target: bge-m3 embedding or the op-graph test
   drivers under `tools/bench/`).
   **Done (2026-12-16):** `serve whisper` on NPU transcribes jfk.wav
   correctly on Kraken Point under Windows (encoder on NPU, decoder on
   CPU/OpenBLAS; ~3.6 s end-to-end). One latent crash found and fixed on
   the way: the CPU whisper decoder called through a null OpenBLAS
   function pointer when the library was absent.
4. **Serve**: full `gufo serve` (NPU-only, HIP off) on Windows with
   vcpkg-provided ICU/CURL/OpenSSL/PNG/JPEG/webp.
   **Done in progress:** the full `mbufo` executable builds and serves on
   Windows (MinGW g++ + vcpkg `x64-mingw-static`; CMake stages `hrx.dll`
   beside the exe). Remaining: release packaging (zip + tag).
5. **Vision/OCR/embedding smoke** (NPU vision service, Windows):
   PP-OCRv5 (`/admin/load` + `/v1/ocr`), InternVL2.5-1B
   (`/v1/vision`), SigLIP-Base (`/v1/embeddings`, 768-d) all verified
   end-to-end on Kraken Point (2026-12-16), via the `windows-hip` exe
   (the HTTP text path requires HIP; NPU vision service runs in-process).
   Fixes landed: platform-aware quant-kernel/vision-model paths,
   `MBUFO_OPENBLAS_DLL` staging in both Windows presets, a Windows
   BO-table cap (6 entries/submission — deferred batches flush early;
   the 12-binding gemv4 kernels stay unloaded on Windows and decode
   falls back to 3-binding q8_gemv), and the clang-cl OpenMP/AVX-512
   outlined-region misalignment crash in `CpuSkinnyGemm` (now
   `ParallelForTasks`). Text embedding (EmbeddingGemma2, HIP) also
   verified; its kernels are `extern "C"` because Windows
   `hipLaunchKernelGGL` name lookup disagrees with anonymous-namespace
   mangling across host/device passes.

## Non-goals (for now)

- Production HIP/GPU backend on Windows. An experimental opt-in exists
  (`windows-hip` preset via TheRock, see below); the supported Windows
  configuration remains NPU + CPU host ops.
- Merging upstream gufo main (divergence is ~900/800 commits across the
  Oct-2026 refactor; upstream is used as reference for leaf semantics, not
  as a merge base).
- XRT backend (Path D) unless milestone 1 or profiling forces it.

## Environment (development machine)

- Windows 11, Ryzen AI 7 350 (Krackan NPU, `PCI VEN_1022&DEV_17F0`),
  AMD driver 32.0.20101.3760, XRT 2.21 (driver-bundled), firmware 1.1.2.64.
- FastFlow SDK Windows zip v0.1.0 (`fastflow-sdk-windows-x86_64.zip`):
  `MBUFO_NPU_HRX_INCLUDE_DIR=<sdk>/include` (holds `hrx/`),
  `MBUFO_NPU_INCLUDE_DIR=<sdk>/share/fastflow-sdk/gemma4e/src/include`
  (holds `hrx_cpp/`, `npu_utils/`), `MBUFO_NPU_LIB_DIR=<sdk>/lib`.
- Verified 2026-12-16: `fastflow probe` reports 1 usable device
  (`IpuMcdmDriver`, `windows-kmt`, npu2, 8 columns); `self-test` passes
  with byte-exact golden output; FLM HRX `validate` passes on this driver
  (the documented 32.0.203.311 floor is not enforced by v1.0.16 validate).

## Installing from source (auto-detect)

One source tree serves all three chip families on both OSes. CMake detects
the chip from the host CPU string (`-DMBUFO_TARGET_CHIP=strix-halo|
strix-point|kraken-point` overrides) and defaults the HIP architecture and
on/off per chip/OS; the NPU backend is the same HRX code everywhere
(Linux: amdxdna; Windows: MCDM/KMT), and the same compiled kernel bundles
load on every family (milestone 1).

| Chip | GPU (HIP) | NPU | Linux preset | Windows preset |
|---|---|---|---|---|
| Strix Halo (Ryzen AI Max) | gfx1151 | XDNA2 npu5 | `linux-npu` (HIP+NPU) or `release` | `windows-npu` (NPU-only) |
| Strix Point (Ryzen AI 9 HX) | gfx1150 | XDNA2 npu2 | `linux-npu` (auto gfx1150) | `windows-npu` (NPU-only) |
| Kraken Point (Ryzen AI 7 350) | gfx1152 (RDNA 3.5; PCI 1002:1114) | XDNA2 npu2 | `linux-npu` (auto: HIP gfx1152 + NPU) | `windows-npu` (NPU-only); experimental `windows-hip` |

### Windows

Prereqs: CMake + Ninja, a C++20 compiler (MinGW-w64 g++ or MSVC; PATH must
find it first), git. Then:

```
git clone https://github.com/Microsoft/vcpkg %VCPKG_ROOT%   (any path, ASCII recommended)
%VCPKG_ROOT%\bootstrap-vcpkg.bat -disableMetrics
# extract fastflow-sdk-windows-x86_64.zip (FastFlow SDK release) -> %FASTFLOW_SDK_DIR%
vcpkg install --triplet x64-mingw-static --host-triplet x64-mingw-static ^
  --x-manifest-root=.          # uses this repo's vcpkg.json; run from the repo root
cmake --preset windows-npu-test   # or windows-npu for a tests-off build
cmake --build build\windows-npu-test
```

Notes:

- MinGW's GNU toolchain cannot work under a non-ASCII user profile path
  (its own driver/linker mangle it): keep the toolchain, vcpkg checkout,
  the FastFlow SDK extraction and the build tree on ASCII-only paths
  (e.g. `C:\dev\...`). Dependencies are statically linked for MinGW; the
  exe still needs `hrx.dll` beside it (distribute from
  `%FASTFLOW_SDK_DIR%\bin`) or `%FASTFLOW_SDK_DIR%\bin` on PATH.
- GPU compute is not used on Windows in this port (no HIP backend for
  these gfx revisions there); models run on the NPU with CPU host ops.
- CPU fallback GEMMs soft-load OpenBLAS by name (`libopenblas.dll`); the
  whisper CPU decoder fails cleanly without it. Stage the official
  OpenBLAS mingw64 `libopenblas.dll` (0.3.29+ x64 zip, `bin/`) beside the
  exe, or pass `-DMBUFO_OPENBLAS_DLL=<path>` at configure time — CMake
  stages both `hrx.dll` and it beside the executable automatically.
- `mbufo diagnose` on Windows reports unknown GPU/CPU inventory (its
  sysfs/HIP probes are Linux-only) rather than the reference Strix Halo
  machine; use `fastflow probe` for the NPU truth on Windows.
- `mbufo-tray.exe` (staged beside `mbufo.exe`) is a Sunshine-style tray
  launcher: icon in the notification area, click opens the Admin UI,
  right-click menu restarts/quits the server it spawned. Double-clicking
  it with no `mbufo-tray.ini` beside it auto-starts the server in
  multi-model mode (`serve llm --multi-model`) so models can be
  downloaded/loaded from the Admin UI catalog; an ini (see
  `tools/windows/mbufo-tray.ini.example`) overrides `port=` /
  `serve_args=`, and an ini with empty `serve_args` monitors only a
  server started elsewhere.
- Kernel/model bundles: point the server at the same model directory the
  Linux install uses (e.g. `/mnt/nvme-data/mbufo-models` equivalent) —
  bundles are platform-independent artifacts.

### Linux

Prereqs: ROCm (HIP chips), ICU/curl/OpenSSL/PNG/JPEG/webp/libsndfile
system packages, CMake + Ninja, and the FastFlow SDK (pip wheels
`fastflow-sdk-runtime` + `fastflow-sdk-fastflowlm` in a venv, or the
extracted `fastflow-sdk-linux-x86_64` archive) with `FASTFLOW_SDK_DIR`
pointing at the tree that holds `include/`, `lib/` and
`share/fastflow-sdk/gemma4e/src/include/`:

```
export FASTFLOW_SDK_DIR=/path/to/fastflow-sdk-linux-x86_64
cmake --preset linux-npu
cmake --build build/linux-npu
```

`release` (HIP without NPU) and `cpu-test` presets are unchanged.

## Experimental Windows HIP (TheRock, opt-in)

`windows-hip` builds the HIP backend on Windows against an AMD TheRock
dist (`therock-dist-windows-gfx115X-all-<ver>.tar.gz` from
`https://stable.repo.amd.com/rocm/core/tarball/`; gfx1152 Kraken /
gfx1150 Strix Point / gfx1151 Halo). This is validation-in-progress, not
the supported Windows configuration — `windows-npu` remains the tested
Windows build. Requires MSVC BuildTools (vcvars environment) for the
host STL, the dist's clang-cl toolchain (chainloaded), and a one-time
SDK header patch:

```
# extract therock-dist-windows-gfx1152-<ver>.tar.gz -> %HIP_PATH%
python tools\windows\patch_sdk_math.py %HIP_PATH%
:: vcvars64 environment, then:
set MBUFO_HIP_ARCH=gfx1152
cmake --preset windows-hip
cmake --build build\windows-hip --target mbufo
```

Verified 2026-12-16 on Kraken Point (860M, gfx1152): full `mbufo.exe`
builds and links; Qwen3.5-0.8B generates on the iGPU via `prompt`,
`bench`, and `serve llm` (chat completions incl. tool calls correct),
at pp128 ~2500 tok/s / tg ~75 tok/s. Performance note: the toolchain
file deliberately uses clang/clang++ in GNU driver mode for all
languages — the clang-cl frontend's AMDGPU defaults made the same
kernels ~100x slower under the Windows driver (tg ~1 tok/s, GPU event
time 1.16 s/token vs ~12 ms). Known gaps: `diagnose` does not probe
the Windows GPU yet, and on small-heap iGPUs `serve llm` needs an
explicit `-c <context>` (and `-j 1`) so per-session state fits
`hipMemGetInfo` free memory.

## Host CPU 異構優化指南與交接清單 (2026-12-19)

以下為本機 Windows（8C/16T AMD APU，DDR5 實測頻寬 **57.6 GB/s**，`windows-hip` 無 OpenMP）實戰整理出的通用優化訣竅，未來新增模型或移植到 Windows/Linux 皆可直接照做。

### 核心優化訣竅（Playbook）

1. **別相信 `#pragma omp` 在 Windows 有生效**
   - `windows-hip`（Clang + HIP）未找到 `OpenMP_CXX_FLAGS`，因此所有 `#pragma omp parallel for` 會靜默退化成**單執行緒**，且 `HostThreads()` 原先在 `!defined(_OPENMP)` 分支直接回傳 `1`。
   - **準則**：所有 host 平行迴圈統一走 `mbufo::core::npu::PoolFor()`（不依賴 OpenMP、重用常駐 worker pool、無重複建執行緒開銷）。若要保留跨平台可調性，預設以**實體核心數**（`hardware_concurrency() / 2`，避免 SMT spin-wait 競爭）為主，並保留 `MBUFO_HOST_THREADS` 環境變數覆寫。

2. **優先將高頻呼叫的 `ParFor` 換成 `PoolFor`**
   - `ParFor()` 每次呼叫都會 `emplace_back` + `join` 一批 `std::thread`。在多層 Transformer / Conv（如 Whisper 32 層、ASR 11 chunk × 3 conv、TTS 編碼器/vocoder）會累積數十至上百次執行緒建立開銷。
   - **準則**：除非確定可能有多個呼叫者同時搶用（如 NPU engine 內部管線），一律改用 `PoolFor()`。

3. **Decode 頻寬瓶頸：禁止用 FP32 跑大矩陣 GEMV，改用量化權重（Q8/Q4）**
   - 本機 DDR5 實測頻寬約 **57.6 GB/s**（由 Qwen3-ASR `head` `1.245 GB / 21.6 ms` 反推）。
   - 以 1.7B LLM 為例：FP32 每 token 讀 `6.8 GB`（理論上限 `8.5 tok/s`），而 **Q8 僅 `1.8 GB`（理論 `32 tok/s`）**、**Q4 僅 `0.95 GB`（理論 `60 tok/s`）**。
   - **實例**：Qwen3-ASR `head`（`151,936 × 2,048`）由原本走 `HeadLogits` + `logits` 配置（`2,496 ms`/26 tok）→ 多執行緒 FP32 argmax（`575 ms`）→ **per-row Q8 `int8` + `float scale`**（`222 ms` = `8.5 ms/tok`，**總計 11.24x**；首次建表僅 `173 ms`，文字輸出完全一致）。

4. **異構切分原則（NPU vs CPU）**
   - **Prefill / Encoder**：實測 NPU 全面贏過 CPU FP32（Qwen3-ASR encoder `2.18x`、prefill `1.38x`），一律優先放 NPU。
   - **Decode**：
     - 已有 fused NPU xclbin 時走 NPU fused decode layer。
     - 尚未有 fused kernel 時，**不可**直接整顆丟給 `MBUFO_NPU_CPU_BASELINE=1`（FP32 `sgemm` 會讓 Qwen3-ASR 整體慢 25%）；但大矩陣（如 `gateup-gemm`）CPU 已能贏過非 fused NPU，長期正解是 **CPU Q8/Q4 GEMV** 或補齊 **NPU fused decode**。

5. **小細節累積加速**
   - **Hoist 不變量**：如 TTS Vocoder `Rope()` 將 `inv_freq` 與 `sin`/`cos` 外提到 head 迴圈之外（減少 16 倍計算）。
   - **去堆疊/重複配置**：將迴圈內的 `std::vector<float>`（如 `normed`、`logits`、Vocoder `sc[72]`）移出迴圈或改用固定大小堆疊陣列。
   - **參考音訊快取**：如 TTS `prompt+spk` 以音訊 FNV-1a hash 快取（cold `2,161 ms` → warm **`41 ms`**）。
   - **跳過無效計算**：`HostAttention` 在 causal/window 條件下直接略過 mask 外的點積。

6. **測速鐵律**
   - Windows APU 的 boost/TDP 波動大，前後跨時段比較容易失真；**必須同一次腳本內背靠背 A/B**（例如用 `MBUFO_HOST_THREADS=1` vs `8`、`MBUFO_ASR_FP32_HEAD=1` vs Q8），並同時檢查輸出文字或 WAV byte size 完全一致。

### 已驗證成果（`033196ce`，`jfk.wav` 同條件實測）

| 模型 | 關鍵指標 | 1T (舊預設) | 優化後 (8T + PoolFor + OMP修復 + Q8) | 加速 |
|---|---|---:|---:|---:|
| **Whisper NPU** | warm total / encoder | `4,519 / 4,022 ms` | **`3,560 / 3,118 ms`** | **1.27x / 1.29x** |
| **Whisper NPU** | `ln` / `gelu` / `att_call` | `309 / 143 / 664 ms` | **`52 / 32 / 422 ms`** | **5.94x / 4.47x / 1.57x** |
| **Qwen3-ASR NPU** | warm total | `11,092 ms` | **`6,575 ms`** | **1.69x** (`-4.52s`) |
| **Qwen3-ASR NPU** | `head` (26 tok) | `2,496 ms` | **`222 ms`** (`8.5 ms/tok`) | **11.24x** |
| **Qwen3-ASR NPU** | encoder total / layers | `1,173 / 758 ms` | **`501 / 222 ms`** | **2.34x / 3.41x** |
| **Qwen3-TTS NPU** | `prompt+spk` cold / warm | `5,457 / 41 ms` | **`2,161 / 41 ms`** | **2.53x** (warm 快取) |
| **Qwen3-TTS NPU** | `vocoder` warm | `4,508 ms` | **`2,750 ms`** | **1.64x** |

### 待 `.55` 回歸後接手處理（本輪為避免衝突未修改）
- `src/core/compute/npu/qwen3_decoder_npu.hpp:1764` 存在 `if (false && fast_host && append_kv)`，啟用後預期可再大幅縮短 ASR/TTS/VLM prefill attention（目前 ASR `482 ms` / TTS `428 ms`）。
- Qwen3-TTS `generate` 剩餘 `~39s` 主要位於 `src/core/compute/npu/npu_quant_gemm.cpp` 的 CPU FP32 `sgemm`，可朝 Q8/Q4 CPU GEMV 或 NPU fused layer 推進。
- 將 `.55` 已編譯的 `fused_layer/*.xclbin`（full-attention、GDN、hybrid、LM-head）同步到 Windows kernel 目錄，並將 GDN ↔ FullAttn 切換瓶頸收斂。
- 補量並優化**全品類**待辦模型（不可漏掉 **DiT/VAE、Reranker、Embedding、Decision/D3、OCR/Vision Encoder**，見下表）。

### 全模型 CPU ↔ NPU 異構優化總表與待辦清單（2026-12-19 盤點自 `model_mapping.json` + `npu_vision_service.cpp` + `npu_sidecar_proxy.cpp`）

> **更新提醒**：下表反映 **2026-12-19**（`033196ce` + `da1902f4`，未同步最新 `fused_layer/*.xclbin` 前）的狀態。
> **待 `.55` 回歸並完成所有待辦 xclbin / kernel 優化後，必須逐項重測並更新此表。**

**核心切分原則**：
- **要「還給 NPU」的 CPU 工作**（算力密集、`M > 1` 或已 Fuse 成單一 dispatch）：
  1. 無 fused xclbin 的 LLM/VLM/ASR/TTS `M=1` Decode GEMV（補齊對應 shape 的 Fused `.xclbin` 後整層還給 NPU）。
  2. `prompt` / `denoise` 的長序列 Attention（TE prefill attention、DiT joint `[txt; img]` attention）→ 交給 FlashAttention / wide GEMM xclbin。
  3. DiT **VAE `im2col Conv GEMM`**（目前 `npu_gemm_=false` 留 CPU；待 Block FP16 / wide GEMM 變強後重測 `MBUFO_VAE_NPU=1`）。
  4. 大詞表 LM Head（僅在實作 **on-chip device argmax**、不搬整包 logits 回 host 時才值得還給 NPU）。
- **8T `PoolFor` 優化後「留 CPU / 丟 CPU」的工作**（頻寬受限或延遲受限）：
  1. 獨立小算子（Norm、RoPE、SiLU/GELU、Snake、殘差相加、Upsample、`im2col`/pack/unpack）— 除非被 fuse 進同一顆 xclbin 的 SRAM 裡。
  2. 未有 fused xclbin 前的 `M=1` Decode 與大詞表 Argmax → **走 CPU 量化（Q8/Q4）**（禁止整顆丟 FP32 `sgemm`）。
  3. 小形狀/串行遞迴（TTS 5L Predictor、單步 GDN recurrence、小 batch D3 決策頭）、控制邏輯、Tokenizer、Mel、參考音訊快取（TTS `41 ms`）。

| 類別 | 模型 ID（含 `*-npu` 變體） | 已完成 CPU 優化 (`033196ce` / `da1902f4`) | 現況實測 | 待測：要**還給 NPU** | 待辦：留/丟 **CPU (8T+量化)** |
|---|---|---|---|---|---|
| **VLM / LLM** | `qwen3-vl-2b-npu` | `HostThreads()` 8T、`HostAttention`、`PoolFor` | `.55` fused `25.5 tok/s`；Windows 無 xclbin | 同步 fused xclbin、修 garble (M-RoPE/DeepStack)、開 `qwen3_decoder_npu.hpp:1764` | 獨立 Norm/RoPE/控制邏輯 |
| **VLM / LLM** | `qwen3.5-2b-npu` / `qwen3.5-4b-npu` / `qwen3.5-4b-opus-distilled-npu` | 同上（`PoolFor` + `npu_op_graph.cpp`） | `.55` 2B `19.8 tok/s`、4B `11.6 tok/s`；Windows 4B `1.5 tok/s` | GDN+FullAttn 合併 `.xclbin` 消切換、GDN PP、同步 xclbin | 非 fused 過渡期改 Q8/Q4；host GDN 若無 1-disp |
| **VLM / OCR** | `internvl2.5-1b-npu` / `got-ocr2-npu` | `npu_op_graph.cpp` 6 處 OMP→`PoolFor` | 待 `.55` 重測 | Fused decode 補 `qkv_bias=true` 支援 | Vision patch 後處理、Norm/RoPE |
| **VLM** | `lfm3-vl-2b-npu` | `npu_op_graph.cpp` + `HostAttention` | 待 `.55` 重測 | Wide prefill GEMM / 後續評估 fused | 結構差異大（sandwich norm+conv+SWA+gate），decode 先走 CPU Q8/Q4 |
| **ASR** | `qwen3-asr-1.7b` | **Q8 `head` (11.24x)**、`npu_asr_encoder` `PoolFor`、`npu_op_graph` | warm **`6.58 s`**（原 `11.09 s`；`head 222 ms`） | Thinker Fused xclbin、`prefill attn` (`482 ms` 開 `line 1764`) | Mel、Q8 `head`（除非有 device argmax） |
| **ASR** | `whisper-v3-turbo` | `npu_whisper_encoder` + `npu_flash_attention` OMP 修復 | warm **`3.56 s`**（原 `4.52 s`；`att_call 422 ms`） | Encoder GEMM/FlashAttn 對齊 FLM (`1.66 s`) | Decoder（26 tok 僅 `0.34 s`）與 LN/GELU/prep 留 CPU（A/B 後再決定） |
| **TTS** | `qwen3-tts-12hz-1.7b` | 音訊快取（warm `41 ms`）、`vocoder` + `speaker`/`speech` encoder `PoolFor` + RoPE 外提 | cold **`52.8 s`** / warm **`45.3 s`**；`vocoder 2.75 s` | Talker 28L 接 fused xclbin（與 `Qwen3-VL-2B` 同幾何）、Vocoder 大 Conv 重測 NPU | Predictor 5L 改 CPU Q8/Q4（目前 `npu_quant_gemm` FP32 `~39 s`）、Snake/DW/RoPE/快取留 CPU |
| **Embedding** | `bge-m3` | `npu_bge_runtime.cpp` OMP→`PoolFor` + `npu_device_gemm.cpp` | 待重測 | Wide GEMM / FlashAttn xclbin（比對 `.55` lemonade） | Tokenize、pooling、L2 norm 留 CPU |
| **Embedding** | `embeddinggemma-2` (`bf16`/`q8`/`q4`) | `npu_embgemma2_runtime.cpp` OMP→`PoolFor` | 待重測 | Wide GEMM + 三種量化精度對齊 NPU vs FLM | PLE / small ops / pooling 留 CPU |
| **Embedding** | `qwen3-embedding-0.6b` | `HostThreads()` 8T + `npu_op_graph.cpp` | 待重測 | Prefill wide GEMM 加速、對比 FLM | 小模型/短句 latency-bound 評估是否直接走 CPU Q8 |
| **Reranker** | `bge-reranker-v2-m3` | `npu_bge_runtime.cpp` / `npu_op_graph.cpp` OMP→`PoolFor` | 待重測 | Batch cross-encoder wide GEMM（比對 `.55` lemonade） | Softmax / score 排序留 CPU |
| **Reranker** | `qwen3-reranker-0.6b` | `HostThreads()` 8T + `npu_op_graph.cpp` | 待重測 | Prefill wide GEMM 加速、對比 FLM | 短 pair score head / 控制邏輯留 CPU |
| **Vision / OCR** | `siglip-base-npu` / `siglip-so400m-npu` / `ppocrv5-npu` | `npu_op_graph.cpp` / `npu_device_gemm.cpp` / `npu_host_conv2d.hpp` | 待重測 | ViT/Conv wide GEMM 與 FlashAttn | 影像 resize/preprocess、CTC/box 解碼留 CPU |
| **Decision** | `d3-decide` (`d3-lite-npu` / `d3-nano-npu` / `d3-mini-npu`) | `npu_host_threads.hpp` (`PoolFor` 已在 `npu_d3.hpp` 啟用) | 待重測（對標 FLM） | 主幹 GEMM / Attention wide xclbin 加速 | 小形狀/短序列 `M=1` 評估 CPU Q8/Q4 vs NPU 延遲 |
| **DiT + VAE** | `flux2-klein-4b` | `npu_vae_decoder` (`gn_cache_` + memcpy + `PoolFor`)、`npu_host_norm` 單次串流、`dit_npu_common` | **本機已驗** `512×512` 4-step warm **`61.17 s`**（`prompt 20.61` / `denoise 34.58` / `vae 5.98 s`） | TE prefill attn、DiT joint attn、**重測 `MBUFO_VAE_NPU=1`**（Conv GEMM） | GroupNorm/SiLU/Upsample/AdaLN/RoPE/Residual 留 CPU |
| **DiT + VAE** | `z-image-turbo` | 同 `flux2-klein-4b` + `zimage_dit_npu.cpp` `PoolFor` | 待 `.55` 或拉取驗證 | 30L DiT wide GEMM、joint attn、重測 `MBUFO_VAE_NPU=1` | 同上 |
| **DiT + VAE** | `moss-image-sft-npu` | 同 `flux2-klein-4b` + `moss_dit_npu.cpp` `PoolFor` | Q4 峰值約 12 GiB；22 GB RAM 的本機可跑，記憶體不足時編碼器自動改為串流 | DiT wide GEMM、attn、重測 `MBUFO_VAE_NPU=1` | 同上 |

*(註：`qwen3.8-flash-next`、`qwen4-35b-a3b`、`qwen3.8-27b`、`gemma-4-*`、`qwen3.5-35b-a3b`、`qwen3.6-35b-a3b`、`gpt-oss-*`、`llama-3.1-8b`、`deepseek-v4-flash` 等 GGUF chat 模型與 `qwen-image-2.1` / `minimax-h3` 走 GPU HIP，不列入本 NPU/CPU 異構表。)*

## .55 Linux Phase 1–5 實測與異構洗牌定案 (2026-12-20)

> 對應 `.55`（`192.168.68.55`，Strix Halo Zen 5，`/home/dardeaw/DSHProject/gufo-work`）`HEAD 2e3d41b7c` + 本機 kernel work + Phase 1/3/VNNI 編輯（已編譯 `build/linux-npu`，**未 commit / 未 push / 未部署生產 `/home/dardeaw/mbufo-prod/`**）。完整細節見 `.55` `docs/NPU_FUSED_LAYER_HANDOFF.md` Section 10 與 `%TEMP%\opencode\windows-npu-progress.md`。

### Phase 5 異構洗牌結論（實測翻轉舊假設）

1. **LM Head 還給 CPU Q8 `HostLmHead`（AVX-512 VNNI `vpdpbusd`）**：`qwen3.5-2b-npu` 實測 **`35.85 tok/s`**（原 `NpuLmHeadOp` `29.71 tok/s`，**+6.1 tok/s**，零 `.xclbin` 切換），並消除 `qwen3.5-4b-npu` 第 2 請求 `ERT_CMD_CHAIN ert state 1` 錯誤（`MBUFO_NPU_USE_DEV_LM_HEAD=1` 保留作 A/B）。
2. **DiT VAE 確定留 CPU**：即使在 `.55` Strix Halo，`FLUX.2-klein-4B`（CPU `2,508.6 ms` vs NPU `4,745.1 ms`，**1.89x**）與 `Z-Image-Turbo`（CPU `2,472.8 ms` vs NPU `4,859.7 ms`，**1.97x**）均為 CPU 勝出。
3. **Prefill Host Norm / Residual / Pack / `npu_quant_gemm` 統一改 `PoolFor` + `RmsNormRowAvx512`**：消除 `HostPool` 與 `libgomp` 競爭；`in-norm 20–33 → 2–3 ms`、`resid+post-norm 30–42 → 3–5 ms`。
4. **留 NPU**：所有 `M > 1` Prefill / Encoder GEMM（Qwen3.5、VL、ASR、Whisper、BGE、EmbGemma2、Reranker）與已 Fuse 的 `M=1` Decode Layer。
5. **留 GPU (HIP)**：大型 GGUF Chat LLM（新 GPU 引擎軌道）。

### `.55` 實測總表（vs `FLM v1.0.16` 同機基準）

| 模型 | `.55` MBufo 實測（warm） | `FLM v1.0.16` 基準 | 關鍵結論 |
|---|---|---|---|
| `qwen3.5-2b-npu` (`pt=496`) | PP **`473 ms` (`1,048.6 tok/s`)**｜TG wall **`36.35`** / true **`35.85 tok/s`** (`27.89 ms/tok`) | PP `944.7 tok/s`｜TG `28.36 tok/s` | **PP +11.0%、TG +28.2%** |
| `qwen3.5-4b-npu` (`pt=496`) | PP **`1,195 ms` (`415.1 tok/s`)**｜TG wall **`16.24`** / true **`16.12 tok/s`** (`62.02 ms/tok`) | PP `686.6 tok/s`｜TG `17.24 tok/s` | 零 `ERT_CMD_CHAIN`；TG 差 **`4.0 ms/tok`** |
| `qwen3-vl-2b-npu` (`pt=496`) | PP **`468 ms` (`1,059.8 tok/s`)**｜TG **`31.17 tok/s`** | — | **無亂碼**（`戊 28, 乙 83, 甲 10, 丙 75`），較 `25.50` 再 +22.2% |
| `qwen3-asr-1.7b` (`jfk.wav`) | **`1,176 ms`**（`head 76 ms` = `2.92 ms/tok`，`-891 MiB` RSS） | — | `head` 較 FP32 (`291 ms`) **3.78x**，逐字一致 |
| `whisper-v3-turbo` (`jfk.wav`) | **`1,461 ms`**（`decode 102 ms` Q8 vs `120 ms` BF16；`enc 1,304 ms`） | `1,170 ms` (cold `2.301 s`) | 差 `291 ms`（主要在 encoder） |
| `qwen3-tts-1.7b-base` (128 frames) | cold `18.41 s`｜warm **`15.47 s`**（RTF `1.45x`） | — | 首次 Linux 基準；`prompt+spk 9 ms`、`voc 2,369 ms` |
| `d3-lite` (`119 tok`) | **`100.2 ms`**（`yes=0.99648`, `conf=0.96622`） | `98.9 ms`（`yes=0.99622`） | **平手（`1.3 ms`）**，機率差 `0.00026` |
| `embeddinggemma-2` (`dim=768`) | cold `94.1 ms`｜warm **`75.7 ms`** | `170.7 ms` (`embed-gemma:300m`) | **快 2.25x** |
| `bge-m3` / `qwen3-embedding` | warm **`59.9 ms`** / **`77.0 ms`** | — | NPU Q8 基準完成 |
| `bge-reranker-v2-m3` / `qwen3-reranker` | warm **`144.0 ms`** / **`271.3 ms`**（3 docs, `/v1/reranking`） | — | NPU Q8 基準完成 |
| `flux2-klein-4b` (`512×512`, 4 steps) | CPU VAE **`2,508.6 ms`**（總 **`23.59 s`**）vs NPU VAE `4,745.1 ms`（`25.60 s`） | — | **CPU 勝 1.89x** |
| `z-image-turbo` (`512×512`, 4 steps) | CPU VAE **`2,472.8 ms`**（總 **`34.99 s`**）vs NPU VAE `4,859.7 ms`（`36.47 s`） | — | **CPU 勝 1.97x** |

### 後續非阻斷待辦

- 4B `HostLmHead` Q4 選項：Zen 5 microbench（`248,320 × 2,560`, 16T）已測得 Q4 AVX-512 **`3.16 ms`**（`318 MB/tok`）vs Q8 VNNI **`5.43 ms`** / `fp32cvt_4acc` `6.09 ms`，可望將 4B TG 壓到打平/超越 FLM `17.24 tok/s`。
- 4B `gdn_1d` (`1-dispatch`) 安全測試：須先於 `.55` 裝設 watchdog drop-in（現 `RuntimeWatchdogUSec=0`）。
- 將 `.55` `fused_layer/*.xclbin` 同步至 Windows kernel 目錄並驗證 6-BO 相容。
- 決定是否將 `.55` 未提交編輯（9 檔：`npu_host_lm_head.hpp`、`npu_whisper_decoder.hpp`、`qwen3_decoder_npu.hpp`、`npu_lm_head.hpp`、`npu_quant_gemm.cpp`、`npu_conv2d.hpp`、`npu_paddle_graph.cpp`、`npu_builtin_host.cpp` 與既有 `CMakeLists.txt` 等）commit / push / 部署生產。
