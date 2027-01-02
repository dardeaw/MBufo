# NPU on Windows and Linux

One source tree and one set of compiled kernels serve both systems. Windows has two builds:
`windows-npu` (NPU and CPU only) and `windows-hip` (GPU chat models as well).

## Backends

- **GPU (HIP)**: chat models from GGUF files.
- **NPU + CPU**: ASR, TTS, Whisper, vision, OCR, embedding, reranking, decision and image models.

The kind of each entry in `model_mapping.json` (`gpu_hip`, `npu`, `npu_sidecar`) selects the backend.

## Build

CMake detects the chip from the CPU name; `-DMBUFO_TARGET_CHIP=strix-halo|strix-point|kraken-point`
overrides it.

| Chip | GPU (HIP) | NPU | Linux preset | Windows preset |
|---|---|---|---|---|
| Strix Halo (Ryzen AI Max) | gfx1151 | XDNA2 npu5 | `linux-npu` (HIP + NPU) or `release` | `windows-npu` or `windows-hip` |
| Strix Point (Ryzen AI 9 HX) | gfx1150 | XDNA2 npu2 | `linux-npu` | `windows-npu` or `windows-hip` |
| Krackan Point (Ryzen AI 7 350) | gfx1152 | XDNA2 npu2 | `linux-npu` | `windows-npu` or `windows-hip` |

### Windows

Needs CMake, Ninja, git and a C++20 compiler (MinGW-w64 g++ or MSVC).

The NPU backend is **ON by default** (`MBUFO_ENABLE_NPU=ON`): ASR, TTS, vision,
embedding, reranking and image paths need it, so it is never silently left out.
With `FASTFLOW_SDK_DIR` pointing at the extracted SDK root, CMake picks up the
SDK include/lib dirs automatically. If the SDK is missing, configure warns with
install guidance and builds without the NPU backend for that run only (never a
silent GPU-only build); installing the SDK and re-running cmake enables it. Opt
out explicitly with `-DMBUFO_ENABLE_NPU=OFF`.

```
git clone https://github.com/Microsoft/vcpkg %VCPKG_ROOT%
%VCPKG_ROOT%\bootstrap-vcpkg.bat -disableMetrics
# extract fastflow-sdk-windows-x86_64.zip (FastFlow SDK release) -> %FASTFLOW_SDK_DIR%
vcpkg install --triplet x64-mingw-static --host-triplet x64-mingw-static ^
  --x-manifest-root=.
cmake --preset windows-npu
cmake --build build\windows-npu
```

- Keep the toolchain, vcpkg, the SDK and the build tree on ASCII-only paths.
- `hrx.dll` and `libopenblas.dll` must sit beside the executable. CMake copies both when
  `-DMBUFO_OPENBLAS_DLL=<path>` is set.
- Use `fastflow probe` to check the NPU; `mbufo diagnose` does not inspect it on Windows.
- `tools\windows\sync-build-tree.ps1 [-DryRun]` copies changed files to a separate build tree and
  updates their time stamps so that ninja rebuilds them.

### Windows with the GPU

Needs MSVC BuildTools and an AMD TheRock dist (`therock-dist-windows-<gfx>-<ver>.tar.gz`, one per GPU, from
`https://stable.repo.amd.com/rocm/core/tarball/`):

```
# extract the dist -> %HIP_PATH%
python tools\windows\patch_sdk_math.py %HIP_PATH%
:: vcvars64 environment, then:
set MBUFO_HIP_ARCH=gfx1150;gfx1151;gfx1152;gfx1153
cmake --preset windows-hip
cmake --build build\windows-hip --target mbufo
```

`MBUFO_HIP_ARCH` lists the GPUs the executable runs on; name one chip for a faster build. The
rocBLAS and hipBLASLt files beside the executable must cover the same chips.

Set `-c <context>` and `-j 1` when a small GPU cannot hold the default context.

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

## Run

`mbufo-tray.exe`, beside `mbufo.exe`, starts the server and opens the Admin UI. Without a
`mbufo-tray.ini` it runs `serve llm --multi-model`; see `tools/windows/mbufo-tray.ini.example` for
`port=` and `serve_args=`.

| Variable | Contents |
| --- | --- |
| `MBUFO_MODELS_DIR` | Model files |
| `MBUFO_VISION_MODELS_DIR` | Hugging Face checkpoints of vision models |
| `MBUFO_VISION_GRAPHS_DIR` | Generated vision graph bundles |
| `MBUFO_NPU_KERNELS_DIR` | Compiled NPU kernels |
| `MBUFO_HOST_THREADS` | CPU threads |
| `MBUFO_SIDECAR_LOG_DIR` | Logs of the ASR, TTS, Whisper and image services; default `<drive>:\tmp\mbufo-sidecars` |

Set them as user environment variables so that they survive a restart. If a GGUF model fails with
"out of memory while allocating Qwen sessions", load it with a smaller `max_context`.

## Vision bundles

Vision models need the checkpoint under `$MBUFO_VISION_MODELS_DIR` and a graph bundle
(`graph.json` and `model.safetensors`) under `$MBUFO_VISION_GRAPHS_DIR`. Bundles work on both systems.

| Model | Generator |
| --- | --- |
| Qwen3-VL-2B | `tools/build_qwen3vl_bundle.py` |
| GOT-OCR2 | `tools/build_got_bundle.py`, `tools/build_got_hf.py` |

## Smoke test

`tools/windows/smoke.ps1` checks `llm`, `whisper`, `cohere`, `asr`, `tts` and `vision` against a running server.
Exit code 0 means every selected check passed.

```
powershell -File tools\windows\smoke.ps1
powershell -File tools\windows\smoke.ps1 -Only whisper,asr
powershell -File tools\windows\smoke.ps1 -Skip tts,vision
```

## NPU engine checklist for new models

1. **Count buffer objects, not slices.** Windows accepts at most 6 buffer objects per submission. Take
   staging slices from one allocation with `AllocSliced` (`npu_quant_gemm.cpp`).
2. **Write AVX-512 guards for clang too**: `(defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)`.
   Windows clang does not define `__GNUC__`. `target_clones` is Linux-only.
3. **Vectorize and thread element-wise host work.** Reuse `Exp512` (`npu_host_math.hpp`), `SwigluRow` and
   `HeadNormRope` (`dit_host_ops.hpp`) and `GroupNormChannelsLast` (`npu_host_norm.hpp`), and run rows
   through `PoolFor`. OpenMP is not available in every Windows build.
4. **Reuse scratch buffers** and free them with `ReleaseScratch()` after the last step.
5. **Check the attention kernel length.** Time follows `heads x padded length^2`. `NPU_FLASH_PROF=1`
   prints the padding per call.
6. **Budget resident memory.** `TeRetention` (`npu_image_backend.cpp`) keeps the text encoder when it fits
   beside the DiT and otherwise alternates them; give it the packed sizes of the new model.
7. **Compute what is constant once**, such as prompt embeddings across steps and requests.
8. **Test more than one shape**, including a long prompt and a non-square size.
9. **Clear cache rows the kernel can still read.** The fused decode kernel reads the rest of the current
   16-row block; clear stale rows on every sync and rewind.
10. **Send the same seeded request twice.** The output must be the same.
11. **Size and flush only what is used**: `max_seq` rows plus block padding, and only the rows written.
12. **Do not keep a caller's error pointer.** Store errors in the object.
13. **Poll `cancelled` in every generation loop.** On Windows pass only `POLLIN` to `WSAPoll`.
14. **Run one to four rows on the host in int8** (`HostQ8Rows`) when a layer has no fused kernel.
15. **Write explicit AVX-512 for dot products.** Without `-ffast-math` a float reduction stays scalar.
16. **Never fall back to another device for a long input.** Handle the model's whole window or return an
    error.

Set `NPU_DIT_PROF=1` for the time split per denoising run. Compare output with the current build (cosine or
a fixed-seed image) before keeping a change.

## D3-Decide API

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
  `mbufo serve d3` (kind `kMbufoDecide`). Model dirs: `<models root>/d3-{lite,nano,mini,turbo,ultra}`
  (override `MBUFO_D3_MODEL_DIR`).
