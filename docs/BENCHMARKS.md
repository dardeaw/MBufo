# MBufo Benchmarks

Latest results only. Details of each model are in its card,
`docs/models/<model>/BENCHMARKS.md`.

## Contents

- [1. GPU (HIP, `gfx1151` Strix Halo)](#1-gpu-hip-gfx1151-strix-halo)
- [2. NPU (+ CPU Heterogeneous, XDNA2)](#2-npu--cpu-heterogeneous-xdna2)
  - [VLM / Multimodal](#vlm--multimodal)
  - [Audio (ASR / TTS)](#audio-asr--tts)
  - [Decision, Embedding, Reranker & Vision Encoders](#decision-embedding-reranker--vision-encoders)
  - [Image Generation](#image-generation)
- [3. Methodology](#3-methodology)
  - [Reporting rules](#reporting-rules)
  - [Measurement tools](#measurement-tools)
  - [DeepSeek V4 Flash note](#deepseek-v4-flash-note)
- [Standard benchmark scripts](#standard-benchmark-scripts)

---

## 1. GPU (HIP, `gfx1151` Strix Halo)

| Model | Weights and mode | Prefill (tok/s) | Decode (tok/s) | Reference | Correctness | Details |
| --- | --- | --- | --- | --- | --- | --- |
| Flint v1.1 (39.8B-A2.5B) | `UD-Q4_K_XL`, DFlash2 | 3,393 @2K, 3,351 @8K, 2,666 @32K, 2,026 @64K, 1,353 @128K, 827 @258K | **63–125** (plain 66–67); 8 clients **218 in total** | Not supported by llama.cpp | [Pass](models/flint-v1.1/QUALITY.md) | [Card](models/flint-v1.1/BENCHMARKS.md) |
| Hy4.1-Flash (220B-A12B) | `Q4_K_M`, DFly2-B6 | 886 @2K, 976 @4K, 950 @8K, 762 @250K (single-pass 8K peak: 1,022) | 21–57; 8 clients 64 output (116 incl. prompt) | Not supported by llama.cpp | [Pass](models/hy4.1-flash/QUALITY.md) | [Card](models/hy4.1-flash/BENCHMARKS.md) |
| Hy4-Flash (220B-A12B) | `Q4_K_M`, DFly2-B6 | 873 @2K, 969 @4K, 961 @8K, 753 @250K (single-pass 8K: 1,013) | 19–52; 8 clients 60 output (107 incl. prompt) | Not supported by llama.cpp | [Pass](models/hy4-flash/QUALITY.md) | [Card](models/hy4-flash/BENCHMARKS.md) |
| Mistral 5 Nano (95B-A7B Preview) | `MXFP4_MOE`, MTP | 1,894 @2K, 2,189 @32K, 1,930 @250K | 54–78, 64 after 128K; 8 clients 149 in total | Not supported by llama.cpp | [Pass](models/mistral-5-nano/QUALITY.md) | [Card](models/mistral-5-nano/BENCHMARKS.md) |
| Muse Glimmer 1.5 (30B dense) | `UD-Q4_K_XL`, DFlash2 | 550 @2K, 361 @250K | 19–60; 8 clients 123 in total | llama.cpp `3f4c934` | [Pass](models/muse-glimmer-1.5/QUALITY.md) | [Card](models/muse-glimmer-1.5/BENCHMARKS.md) |
| Qwen4-35B-A3B | `UD-Q4_K_M`, DFlash2 | 2,940 @2K, 2,609 @250K | 83–204; 8 clients 192 in total | llama.cpp `4066b9d40` | [Pass](models/qwen4-35b-a3b/QUALITY.md) | [Card](models/qwen4-35b-a3b/BENCHMARKS.md) |
| Swift Qwen4-35B-A3B | `Q4_K_XL`, MTP | 2,803 @2K, 2,274 @250K | 77–96 | — | [Pass](models/swift-qwen4-35b-a3b/QUALITY.md) | [Card](models/swift-qwen4-35b-a3b/BENCHMARKS.md) |
| Agnes 3.1 Flash (42B MoE) | `Q4_K_M`, MTP | 2,440 @2K, 2,047 @250K | 63–110 (plain 56–57); 8 clients 129 in total | llama.cpp `4066b9d40` | Pass; greedy repetition is a [model limitation](models/agnes-3.1-flash/QUALITY.md) | [Card](models/agnes-3.1-flash/BENCHMARKS.md) |
| Inkling-2-Mini | `UD-Q4_K_M`, Eagle3 | 2,091 @2K, 1,019 @250K | 48–64; 8 clients 105 in total | Not supported by llama.cpp | [Pass](models/inkling-2-mini/QUALITY.md) | [Card](models/inkling-2-mini/BENCHMARKS.md) |
| Qwen3.8 Flash-Next | ROCmFP4, MTP | 1,416 @2K, 1,461 @250K | 43–83; 8 clients 112 in total | — | [Pass](models/qwen3.8-flash-next/QUALITY.md) | [Card](models/qwen3.8-flash-next/BENCHMARKS.md) |
| Qwen3.8 27B | `UD-Q4_K_XL`, DFlash2 | 564 @2K, 391 @128K | 22–54; 8 clients 79 in total | llama.cpp `b11069` | [Pass](models/qwen3.8-27b/QUALITY.md) | [Card](models/qwen3.8-27b/BENCHMARKS.md) |
| DeepSeek V4 Flash | `IQ2XXS` | 485 @2K, 280 @128K | 16.3 plain, 18–27 with DSpark | antirez/ds4 `0aaea5a2` | [Pass](models/deepseek-v4-flash/QUALITY.md) | [Card](models/deepseek-v4-flash/BENCHMARKS.md) |
| Gemma 4 26B-A4B | `Q4_0`, MTP | — | — | llama.cpp | [Limited checks](models/README.md#quality-status) | [Card](models/gemma-4-26b/BENCHMARKS.md) |
| Gemma 4 12B | `Q4_K_M`, MTP | — | — | — | [Pass](models/gemma-4-12b/QUALITY.md) | [Card](models/gemma-4-12b/BENCHMARKS.md) |
| GPT-OSS 20B | — | — | — | — | Pass; greedy repetition is a [model limitation](models/gpt-oss-20b/QUALITY.md) | [Card](models/gpt-oss-20b/BENCHMARKS.md) |
| Laguna XS 2.1 | — | — | — | — | [Pass](models/laguna-xs-2.1/QUALITY.md) | [Card](models/laguna-xs-2.1/BENCHMARKS.md) |
| Llama 3.1 8B | — | — | — | — | [Limited checks](models/README.md#quality-status) | [Card](models/llama-3.1-8b/BENCHMARKS.md) |
| Qwen-Image-2.1 | Image generation | — | — | — | Full run not measured yet | [Card](models/qwen-image-2.1/BENCHMARKS.md) |
| MiniMax H3 | Video generation | — | — | — | Full run not measured yet | [Card](models/minimax-h3/BENCHMARKS.md) |

---

## 2. NPU (+ CPU Heterogeneous, XDNA2)

Strix Halo, both servers at their defaults, the same requests over HTTP on one machine. "vs FLM" is how many times
faster MBufo is than FLM v1.0.16; below 1 it is slower. "N/A": FLM does not support the model. Windows (Krackan)
results are in the cards.

### VLM / Multimodal

A new 640 × 480 image in every request; the first token includes the vision tower. Sampling is Qwen's
recommendation for the FLM comparison (temperature 1.0, top-p 0.95, top-k 20). FLM turns the image into 300 tokens,
MBufo into 200.

| Model | Metric | MBufo | FLM v1.0.16 | vs FLM | Correctness | Details |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Qwen3.5-4B | First token | **0.86 s** | 1.26 s | **1.5x** | [Limited checks](models/README.md#quality-status) | [Card](models/qwen3.5-4b/BENCHMARKS.md) |
| | Output | **23.1 tok/s** | 17.2 tok/s | **1.34x** | | |
| | 4 clients, total | **39.5 tok/s** | 15.3 tok/s | **2.6x** | | |
| Qwen3.5-2B | First token | **0.51 s** | 1.06 s | **2.1x** | [Limited checks](models/README.md#quality-status) | [Card](models/qwen3.5-4b/BENCHMARKS.md) |
| | Output | **51.3 tok/s** | 28.0 tok/s | **1.8x** | | |
| | 4 clients, total | **72 tok/s** | 23 tok/s | **3.1x** | | |
| Qwen3-VL-2B | First token | 0.53 s | N/A | — | [Pass](models/qwen3-vl-2b/QUALITY.md) | [Card](models/qwen3-vl-2b/BENCHMARKS.md) |
| | Output | 51.5 tok/s | N/A | — | | |
| LFM3-VL-2B | First token | 1.06 s | N/A | — | [Pass](models/lfm3-vl-2b/QUALITY.md) | [Card](models/lfm3-vl-2b/BENCHMARKS.md) |
| | Output | 56.5 tok/s | N/A | — | | |
| InternVL2.5-1B | First token | 0.45 s | N/A | — | [Pass](models/internvl2.5-1b/QUALITY.md) | [Card](models/internvl2.5-1b/BENCHMARKS.md) |
| | Output | 161 tok/s | N/A | — | | |
| GOT-OCR2 | First token | 0.79 s | N/A | — | [Pass](models/got-ocr2/QUALITY.md) | [Card](models/got-ocr2/BENCHMARKS.md) |
| | Output | 155 tok/s | N/A | — | | |

### Audio (ASR / TTS)

| Model | Metric | MBufo | FLM v1.0.16 | vs FLM | Correctness | Details |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Whisper-V3-Turbo | First request | **1,117 ms** | 2,294 ms | **2.05x** | [Limited checks](models/README.md#quality-status) | [Card](models/whisper-v3-turbo/BENCHMARKS.md) |
| | Warm | **1,114–1,123 ms** | 1,169 ms | 1.04x | | |
| Cohere Transcribe 2 Nano | 10 s of speech | **84 ms** | 208 ms | **2.48x** | [Pass](models/cohere-transcribe-2-nano/QUALITY.md) | [Card](models/cohere-transcribe-2-nano/BENCHMARKS.md) |
| | 85 s of speech | **342 ms** | 675 ms | **1.97x** | | |
| | 300 s of speech | **1.08 s** | 2.30 s | **2.13x** | | |
| Qwen3-ASR 1.7B | 11 s of speech | 870 ms | N/A | — | [Pass](models/qwen3-asr/QUALITY.md) | [Card](models/qwen3-asr/BENCHMARKS.md) |
| Qwen3-TTS 12Hz 1.7B | 5.9 s of speech | 2.7 s (RTF 0.45) | N/A | — | [Pass](models/qwen3-tts/QUALITY.md) | [Card](models/qwen3-tts/BENCHMARKS.md) |

### Decision, Embedding, Reranker & Vision Encoders

With 16 clients FLM refused 24 of 64 requests; its rate counts the finished ones.

| Model | Metric | MBufo | FLM v1.0.16 | vs FLM | Correctness | Details |
| --- | --- | ---: | ---: | ---: | --- | --- |
| D3-Decide (`d3-lite`) | One decision | **66–74 ms** | 102 ms | **1.4–1.5x** | [Pass](models/d3-decide/QUALITY.md) | [Card](models/d3-decide/BENCHMARKS.md) |
| | 16 clients | **26 req/s** | 10 req/s | **2.6x** | | |
| EmbeddingGemma 2 | One text | **21 ms** | 168 ms | **8x** | [Pass](models/embeddinggemma-2/QUALITY.md) | [Card](models/embeddinggemma-2/BENCHMARKS.md) |
| | 10 texts | **161 ms** | 1,729 ms | **10.7x** | | |
| | 16 clients | **69–75 req/s** | 6 req/s | **12x** | | |
| BGE-M3 | 3 texts | 36 ms | N/A | — | [Pass](models/bge-m3/QUALITY.md) | [Card](models/bge-m3/BENCHMARKS.md) |
| Qwen3-Embedding 0.6B | 3 texts | 48 ms | N/A | — | [Pass](models/qwen3-embedding/QUALITY.md) | [Card](models/qwen3-embedding/BENCHMARKS.md) |
| BGE-Reranker-v2-M3 | 3 documents | 51 ms | N/A | — | [Limited checks](models/README.md#quality-status) | [Card](models/bge-reranker-v2-m3/BENCHMARKS.md) |
| Qwen3-Reranker 0.6B | 3 documents | 54 ms | N/A | — | [Pass](models/qwen3-reranker/QUALITY.md) | [Card](models/qwen3-reranker/BENCHMARKS.md) |
| PP-OCRv5 | One page | 2.7 s | N/A | — | [Pass](models/ppocrv5/QUALITY.md) | [Card](models/ppocrv5/BENCHMARKS.md) |
| SigLIP `base` / `so400m` | 100 images | 9.4 s / 80.9 s | N/A | — | [Pass](models/siglip/QUALITY.md) | [Card](models/siglip/BENCHMARKS.md) |

FLM serves EmbeddingGemma as `embed-gemma:300m`.

### Image Generation

One image at each model's default size and steps, model already loaded.

| Model | Size | Steps | MBufo | FLM v1.0.16 | Correctness | Details |
| --- | --- | ---: | ---: | --- | --- | --- |
| FLUX.2-klein-4B | 512×512 | 4 | 11.2–12.0 s | N/A | [VAE only](models/flux2-klein-4b/QUALITY.md) | [Card](models/flux2-klein-4b/BENCHMARKS.md) |
| Z-Image-Turbo | 512×512 | 5 | 19.8–20.2 s | N/A | [VAE only](models/z-image-turbo/QUALITY.md) | [Card](models/z-image-turbo/BENCHMARKS.md) |
| MOSS-Image-SFT | 512×512 | 9 | 52.3 s | N/A | [Pass](models/moss-image/QUALITY.md) | [Card](models/moss-image/BENCHMARKS.md) |

---
## 3. Methodology

### Reporting rules
- **A model is listed here only with its own card**: every new model adds a row to the table of its backend section (newest first) and a `docs/models/<model>/BENCHMARKS.md` that records the engine and quant, the reference engine and build (or why none exists), correctness against that reference (greedy text parity, `tools/bench/verify_suite.py` results), and the single-stream table (prefill at 2K / 8K / 32K / 64K / 128K, decode for prose, Fibonacci, JSON, greedy code and repetitive text) plus the 4-client aggregate.
Cells that were not measured are written as "—" and named as pending in the card.
- **Always separate execution path, mode, and cache state**: NPU fused vs fallback, AR vs speculative (MTP/DFlash2/DSpark), cold vs warm, and CPU thread count (`MBUFO_HOST_THREADS`).
- **Compare same machine, same session**: NPU models compare against **`FLM v1.0.16`**; GPU GGUF models compare against **`llama.cpp`** (or `antirez/ds4` for DeepSeek).
- **Correctness is mandatory alongside speed**: record transcript match (ASR/Whisper), chart read / token parity (VLM/OCR), probability delta (D3), cosine similarity / PSNR (embeddings/image), and valid playable WAV/PNG output. A numerical mismatch or device error is never a passing result.
- **Keep raw traces outside Git**: logs, captures, and generated media stay in ignored `artifacts/` or temp directories.

### Measurement tools
- **GPU LLM driver**: `tools/bench/model-bench.py` (writes per-table JSON under `docs/models/<model>/artifacts/` and renders `<!-- bench:<id> -->` sections).
- **Cross-model concurrent table updater**: `python3 tools/ci/sync_conc_tables.py` (updates the `<!-- bench:conc-throughput -->` section in `README.md` in-place from `docs/benchmarks/concurrent_throughput.json`; pass `--check` in CI to catch drift).
- **Serving HTTP benchmark**: `tools/serving/mbufo-serving-bench.py` (supports `--endpoint-profile openai` for external servers).
- **Direct CLI**: `mbufo bench` measures the model path directly.
- **Quality method (matched-token, per position)**: feed teacher and candidate identical predetermined history and record KL divergence, NLL, top-1 agreement, and cosine similarity (see [TESTING.md](TESTING.md)).
- **Windows NPU smoke**: `tools/windows/smoke.ps1` validates health, LLM, Whisper, ASR, TTS, and Vision against `:8741`.
- **Kernel profiling**: `mbufo-kernel-bench` (GPU HIP) and `MBUFO_VISION_PROF=1` / `MBUFO_TTS_PROF=1` (NPU).

### DeepSeek V4 Flash note
DeepSeek's HTTP payload omits pp/tg durations; `model-bench.py` reads the pinned server's stage timers from its log. See [DS4 method](models/deepseek-v4-flash/QUALITY.md#benchmark-method).

## Standard benchmark scripts

Two standard harnesses produce the numbers in this document. Quote them, not fixture guesses:

- **`tools/bench/v2fast_bench.py` — single-stream PP/TG.** Cold prefill ladder 2048→250000 tokens (context 262144, unique-nonce filler so no prefix reuse) + five decode scenarios (prose/fib/json/code/repeat); reads server-side `prompt_tokens_per_second` / `completion_tokens_per_second`.
  ```bash
  python3 tools/bench/v2fast_bench.py --url http://127.0.0.1:8741/v1/chat/completions \
      --model <served-model-name> --out bench-out --phase all
  ```
- **`tools/bench/serving_bench.py` — multi-stream throughput + fairness/ITL.** Two modes:
  - `throughput`: concurrency sweep (aggregate tok/s + per-request TTFT/ITL distributions) via `tools/mbufo/serving_bench.py`. Every request sends `MIXED_PROMPT` from the script (repeat code, then write an article) unless a prompt or suite is given.
  - `fairness`: S1 anti-starvation probe — short-request TTFT and resident-decoder inter-token latency (ITL median/max) while a long prefill runs; reports degradation ratios.
  ```bash
  python3 tools/bench/serving_bench.py throughput --base-url http://127.0.0.1:8741 --model <served-model-name> ...
  python3 tools/bench/serving_bench.py fairness --url http://127.0.0.1:8741 --model <served-model-name>
  ```
- `tools/bench/verify_suite.py` — correctness suites only (numeric prefill validation, semantic, tools_noop, tool ladder). Speed measurement moved to the two harnesses above.
- `tools/bench/model-bench.py` — renders the per-model tables under `docs/models/<model>/BENCHMARKS.md` from artifacts (depth sweeps, multi-user, loading, memory); its multi-user tables run on the serving_bench engine.
