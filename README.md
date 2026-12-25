# MBufo

A high-concurrency inference engine for AMD Strix Halo (`gfx1151`), built for fair production serving across multiple models and quantization formats, with FlashAttention, Split-K decode attention and efficient KV-cache compression.

Originally derived from [gufo](https://github.com/gufo-org/gufo), since heavily rewritten.

> [繁體中文版](README.zh-Hant.md) · [简体中文版](README.zh-CN.md)

## Headline models

MBufo's flagship models are **Qwen4-35B-A3B**, **Qwen3.8 Flash-Next** and **Mistral 5 Nano** (95B-A7B Preview).

| Model | Prefill | Decode | Notes |
| --- | --- | --- | --- |
| **Qwen4-35B-A3B** Q4_K_XL | 3,051 tok/s (2K) / 2,735 (128K) | 87 tok/s prose, MTP/DFlash2 speculative | Single-stream table in [§2](#2-performance--high-concurrency-architecture). |
| **Qwen3.8 Flash-Next** (125B-A6B) ROCmFP4 | 1,733 tok/s (2K) / 1,585 (128K) | 54 tok/s prose, 78 repetitive (MTP) | Single-stream table in [§2](#2-performance--high-concurrency-architecture). |
| **Mistral 5 Nano** (95B-A7B) MXFP4_MOE / UD-Q4_K_XL | 2,040 (2K) / 2,012 (32K) / 2,079 (128K) tok/s | **78.5 JSON / 72.9 code / 67.3 repetitive (temp 0, MTP)**; plain 38 tok/s; 8 clients: 115 tok/s aggregate | Preview. Mixed-batch decode, layered prefill, Mistral tool calls; no llama.cpp reference exists for this architecture. [Model card](docs/models/mistral-5-nano/README.md), [benchmarks](docs/models/mistral-5-nano/BENCHMARKS.md). |

Mistral 5 Nano: MXFP4_MOE was measured end to end; UD-Q4_K_XL decodes at the same 38 tok/s plain (prefill and MTP not measured).
<img width="1276" height="830" alt="image" src="https://github.com/user-attachments/assets/ef64e236-27fc-438b-91aa-80b2a6fb5a0f" />

**Key features**

- **Multiple models, one port** ([§1](#1-supported-models), [§4](#4-setup-admin--mcp-guides)): 45 `model_mapping.json` entries (`29` GPU, `21` NPU-capable, overlapping) served side by side, hot-swapped from `/admin`.
- **High concurrency** ([§2](#2-performance--high-concurrency-architecture)): a single Strix Halo node serves 16+ concurrent streams with up to 256K tokens of context each, with anti-starvation fairness (short-request TTFT stays sub-second under a 250K-token prefill batch).
- **Fair scheduling** ([§2](#2-performance--high-concurrency-architecture)): prefill and decode share one mixed batch under anti-starvation scheduling, so no request is starved under load.
- **Speculative decoding** ([§2](#2-performance--high-concurrency-architecture)): MTP (Flash-Next, Qwen4, Mistral 5 Nano, Tiel-Coder, Gemma 4 26B), DFlash2 (27B, Glimmer) and DSpark (DeepSeek V4 Flash, Inkling-2-Mini) drafting; see the Speculative Draft column in [Model Catalog](docs/MODEL_CATALOG.md).
- **FlashAttention and Split-K attention** ([§3](#3-low-precision-compute--memory-optimization)): WMMA flash-attention prefill and Split-K decode attention keep long-context decode bandwidth-bound, from short prompts to 256K.
- **Efficient KV cache** ([§3](#3-low-precision-compute--memory-optimization)): blocked INT8 and compact 4-bit layouts that roughly halve KV memory (256K session: 6.44 GB F16 → 3.42 GB Q8 → 1.81 GB Q4).
- **Low-precision compute & quantization** ([§3](#3-low-precision-compute--memory-optimization)): K-quants, IQ4, MXFP4, ROCmFP4 and more reduce memory traffic and cost; see [Model Catalog](docs/MODEL_CATALOG.md).
- **Multi-model MCP Server** ([§4](#4-setup-admin--mcp-guides)): unified MCP integration exposing loaded chat, vision, OCR, ASR, TTS, decision, embedding, reranking, and image-generation models from one endpoint ([Setup & MCP Guide](docs/SETUP_AND_MCP.md)).
- **AMD APU & NPU family coverage**: supports Strix Halo (gfx1151), Gorgon Halo (Ryzen AI Max+ 400 series), Strix Point (gfx1150, Ryzen AI 9 HX), and Kraken Point / Krackan (gfx1152, Ryzen AI 7 350) with XDNA2 NPU support.
- **Dual-OS support (Linux & Windows)**: runs natively on Linux (Strix Halo) and Windows (Krackan / Strix Halo, with `mbufo-tray` system-tray launcher), sharing the same `/admin` console, OpenAI-compatible API, and XDNA2 NPU kernels ([Windows NPU Port](docs/WINDOWS_NPU_PORT.md)).
- **NPU + CPU heterogeneous optimization**: native XDNA2 fused decode layers, `d=64`/`d=128` FlashAttention, fused QKV, and AVX-512 BF16/VNNI `HostLmHead` (Q8/Q4) + `PoolFor` CPU offloading — against `FLM v1.0.16` at defaults: Qwen3.5-2B 1.28x output and 2.9x with four clients, D3-Decide 1.4x, embeddings 8x, Whisper-V3-Turbo level when warm and 2x on the first request; Qwen3.5-4B output is 6–9% behind ([Benchmarks](docs/BENCHMARKS.md)).

**Contents:** [Models](#1-supported-models) · [Concurrency](#2-performance--high-concurrency-architecture) · [Compute & Memory](#3-low-precision-compute--memory-optimization) · [Setup & MCP](#4-setup-admin--mcp-guides) · [Benchmarks](#2-performance--high-concurrency-architecture) · [Build](#build-from-source) · [Docs](#documentation-index) · [Limits](#compatibility--limits)

---

## 1. Supported Models

Models are split by execution backend (**GPU** and **NPU**) and category, ordered from **newest to oldest release**. For full details and supported quantization formats, see **[Model Catalog](docs/MODEL_CATALOG.md)**.

### GPU (HIP)

| Category | Models (newest → oldest) |
| --- | --- |
| **Chat / Coding / Reasoning** | Mistral 5 Nano (95B-A7B) · Muse Glimmer 1.5 (30B) · Qwen4-35B-A3B · Swift Qwen4-35B-A3B · Inkling-2-Mini (26B-A5.4B) · DeepSeek V4.1 / V4 Flash · Tiel-Coder / Cyber-Tiel-Coder (35B-A3B) · Ornith-1.5-35B-A3B · Qwen3.8 Flash-Next (125B-A6B) · Qwen3.8 27B · Laguna 2.1 (XS / S) · Qwen3.6-35B-A3B · Gemma 4 (26B-A4B / 12B / E4B / E2B) · Qwen3.5 (35B-A3B / 9B / 4B / 2B / 0.8B) · GPT-OSS (120B / 20B) · Llama-3.1-8B |
| **Vision (VLM)** | LFM3-VL-2B *(GGUF + mmproj)* |
| **Embedding & Reranking** | EmbeddingGemma 2 · Qwen3-Embedding 0.6B · Qwen3-Reranker 0.6B · bge-reranker-v2-m3 · bge-m3 |
| **Image / Video / Music** | Qwen-Image-2.1 · YuE2-3B · MiniMax H3 |

### NPU (+ CPU Heterogeneous, XDNA2)

| Category | Models (newest → oldest) |
| --- | --- |
| **Multimodal LLM** *(via `/v1/vision`)* | Qwen3.5-4B Opus-Distilled v2 *(reasoning distill + stock ViT)* · Qwen3.5 (4B / 2B) |
| **Vision (VLM)** | LFM3-VL-2B · Qwen3-VL-2B · InternVL2.5-1B |
| **OCR** | PP-OCRv5 · GOT-OCR2 |
| **Audio (ASR / TTS)** | Qwen3-ASR 1.7B · Qwen3-TTS 12Hz 1.7B · Whisper-V3-Turbo |
| **Decision** | D3-Decide (lite / nano / mini / turbo / ultra) |
| **Embedding & Reranking** | EmbeddingGemma 2 · Qwen3-Embedding 0.6B · Qwen3-Reranker 0.6B · bge-reranker-v2-m3 · bge-m3 · SigLIP (base / so400m) |
| **Image Generation** | **FLUX.2-klein-4B** (recommended) · Z-Image-Turbo · MOSS-Image-SFT |

---

## 2. Performance & High-Concurrency Architecture

### Benchmarks (gfx1151 Strix Halo)

Benchmark overview and per-model cards: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

All models measured 2026-12-22 through the HTTP server with speculative decoding on and F16 KV, one session, context 262,144 (`tools/bench/v2fast_bench.py`); Inkling-2-Mini re-measured 2026-12-24 on commit `8991ae11`, Muse Glimmer 1.5 on 2026-12-25 (64K and up on 2026-12-24).

### Prefill (tok/s, higher is better)

| Context Size | Qwen4-35B Q4_K_M | Mistral 5 Nano MXFP4_MOE | Muse Glimmer 1.5 Q4_XL | Qwen3.8 Flash-Next ROCmFP4 | Inkling-2-Mini Q4_K_M | Qwen3.8 27B Q4_K_XL |
|---:|---:|---:|---:|---:|---:|---:|
| **2K** | 3000 | 2040 | 550 | 1416 | 1974 | 564 |
| **8K** | 3082 | 1982 | 565 | 1651 | 1759 | 582 |
| **32K** | 2969 | 2012 | 551 | 1620 | 1702 | 529 |
| **64K** | 2870 | 2147 | 512 | 1579 | 1547 | 476 |
| **128K** | 2730 | 2079 | 459 | 1523 | 1288 | 391 |
| **250K** | 2524 | 1957 | 361 | 1461 | 1001 | — |

### Decode (tok/s, speculative on)

| Scenario | Qwen4-35B Q4_K_M | Mistral 5 Nano MXFP4_MOE | Muse Glimmer 1.5 Q4_XL | Qwen3.8 Flash-Next ROCmFP4 | Inkling-2-Mini Q4_K_M | Qwen3.8 27B Q4_K_XL |
|---|---:|---:|---:|---:|---:|---:|
| Prose generation (temp 0.4) | 77.0 | 48.8 | 18.6 | 43.2 | 33.8 | 21.5 |
| Fibonacci generation (temp 0.4) | 121.3 | 65.1 | 68.2 | 53.8 | 33.8 | 50.6 |
| JSON constraints (temp 0) | 80.5 | 79.1 | 54.6 | 57.4 | 36.6 | 42.0 |
| Greedy code /128 (temp 0) | 133.0 | 70.9 | 33.3 | 68.2 | 33.2 | 52.6 |
| Repetitive text /256 (temp 0) | 69.5 | 65.7 | 42.3 | 82.6 | 36.9 | 54.2 |

Inkling thinking is always on, so its decode rates include reasoning tokens.
Muse Glimmer and Qwen3.8 27B (measured 2026-12-25 with DFlash2) decode with their
official sampling (temp 1.0) in every row, not the temperature in the first column.

### Recommended Configurations

- **Mistral 5 Nano** (MXFP4_MOE + MTP): best aggregate throughput under concurrency (C1-C8: 64.8 → 117.6 tok/s; see its card).
- **Qwen4-35B-A3B** (Q4_K_M + DFlash2): fastest single-stream prefill and decode in this table.
- **Qwen3.8 Flash-Next** (ROCmFP4 + MTP): flat ~1.5-1.7K tok/s prefill out to 250K in a ~94 GB footprint.

In high-concurrency serving, raw throughput is only half the equation. Usability under sustained load depends on two crucial metrics:

- **ITL (Inter-Token Latency)**: The gap between consecutive tokens once streaming has begun. Freezing active streams during long prefill cycles degrades interactive user experience.
- **Fairness**: No single session, client, or prompt may monopolize device resources. A 250K-token prompt arriving mid-conversation must not starve concurrent short chats.

While upstream bounds prefill chunks (`--prefill-chunk`) and prioritizes active decoders, traditional architectures still process chunks and decodes in separate sequential passes over the weights, introducing idle gaps. MBufo eliminates this bottleneck through deep pipeline fusion.

### Unified Mixed-Batch Path

MBufo merges the prefill chunk and decode rows into a single `ForwardBatch` and a shared attention kernel. Every cycle that advances a prefill chunk simultaneously outputs all due decode tokens:

- **2.1x lower token gap**: Streaming token intervals in a 5-row batch drop from 121 ms (two weight passes) to **57 ms** (single pass).
- **Reduced tail latency**: Under 16-way sustained serving, mean elapsed time decreases from 17.0 s to **15.3 s**, with noticeably smoother latency curves.
- **Sustained utilization**: Reaches 99% GPU utilization under 16 concurrent streams with 100% bit-exact outputs and zero errors.
- **Expanded batch envelope**: Scales up to 32 sessions and 1024 rows.

> Mixed batching changes when operations execute without modifying model semantics. It is enabled by default; setting `MBUFO_MIXED_BATCH=0` reverts to traditional scheduling. Architectural invariants and validation details are documented in [docs/MIXED_BATCH.md](docs/MIXED_BATCH.md).

### DecodeBatch & Split-K Attention

The serving layer advances decoders via prepared batches (`StepDecodeBatch` / `ExecutePreparedDecodeBatch`), and attention work routes through a unified Split-K decode reader (`blocked_splitk`). In shared Q8, Gemma 4 SWA layers and 27B attention layers decode with minimal overhead, while F16 paths remain fully bit-exact.


### Engine Comparison Under Load (MTP Enabled)

Benchmarked on identical hardware after warmup across concurrency levels 1 / 2 / 3 / 4 (Total TPS / Per-Session TPS):

| Engine | Total TPS | Per-Session TPS | Fairness A / B |
| --- | --- | --- | --- |
| A (Halogen) | 85 / 82 / 75 / 88 | 85 / 41 / 25 / 22 | 322 / 1140 |
| B (gufo) | 57 / 64 / 108 / 127 | 57 / 32 / 37 / 33 | 15 / 399 |
| **C (MBufo)** | **66 / 83 / 110 / 129** | **66 / 42 / 38 / 33** | **19 / 187** |

MBufo demonstrates superior linear scaling under multi-stream load (scaling smoothly up to 129 TPS with minimal per-session dropoff) while maintaining the best fairness scores.

### Anti-Starvation Fairness Scheduler

To prevent long prefills from degrading the responsiveness of short requests, MBufo employs three cooperative scheduling mechanisms:

1. **SRTF (Shortest Remaining Time First) Prefill**: Requests requiring ≤1 remaining chunk take precedence over long-prefill continuation chunks.
2. **Starvation Decode-Priority Preemption**: When incoming requests are queued for session slots, long prefill steps defer to resident decoders, rapidly clearing slots (bounded to ≤32 rounds to prevent prefill starvation).
3. **Near-Done Gating**: Preemption triggers only when an active decoder is within ≤64 tokens of its limit, avoiding unnecessary prefill delays when all sessions are generating lengthy outputs.

| Metric (gfx1151, FP4 + f16 + MTP + 4 sessions) | Result |
| --- | --- |
| Fairness-A degradation ratio | **160 → 0.7** |
| Fairness-B degradation ratio | **856 → 105** |
| Short-request TTFT | **3.4 s → 0.1 s** |
| ITL | Stable / Unchanged |
| Greedy output correctness | Bit-identical (verified by SHA checksums) |

### NPU Batching

Every dispatch to the NPU has a fixed cost, so embedding, reranking and decision requests that wait at the same time run as one batch. Large matrices go to the NPU while attention stays on the CPU. An idle NPU starts a lone request immediately, without waiting for company.

| 16 clients (gfx1152 Krackan, requests/s) | One at a time | Batched |
|---|---:|---:|
| Qwen3-Embedding 0.6B | 16.8 | **58.9** |
| bge-m3 | 22.1 | **79.0** |
| EmbeddingGemma 2 | 29.8 | **57.8** |
| Qwen3-Reranker 0.6B | 11.5 | **19.7** |
| bge-reranker-v2-m3 | 16.9 | **35.2** |
| D3-Decide lite | 5.8 | **17.1** |

Rerankers score three documents per request.

Vision-language models batch while they write: up to four replies advance together for one pass over the weights. Requests take turns in arrival order, so a long reply does not hold up a new one.

| 4 clients, 200-token replies about an image (gfx1152 Krackan, total tok/s) | One at a time | Batched |
|---|---:|---:|
| InternVL2.5-1B | 93 | **203** |
| LFM3-VL-2B | 28 | **74** |
| Qwen3-VL-2B | 30 | **63** |
| Qwen3.5-2B | 29 | **61** |

### Prefix RAM Cache & Production Session Profiles

- Reusable prompt prefixes are served directly from RAM cache (shared-prefix boundaries with customizable RAM limits).
- Multi-session scheduling is fully aligned, eliminating staircase delays and unlocking parallel throughput.

| Production Target | Configuration | Memory Budget (128 GB Unified) |
| --- | --- | --- |
| 16 streams, high concurrency | `--sessions 16 -c 65536 --kv-quant q8` | ~103 GB (~20 GB headroom) |
| 8 streams, long context | `--sessions 8 -c 131072 --kv-quant q8` | ~101 GB (~21 GB headroom) |
| 4 streams, max 256K context | `--sessions 4 -c 262144 --kv-quant q8` | ~101 GB (~21 GB headroom) |
| 1 stream, max 256K context | `--sessions 1 -c 262144 --kv-quant q8` | Lightweight footprint, peak throughput |
| 1 stream, unquantized precision | `--sessions 1 -c 262144 --kv-quant f16` | Full-precision KV cache |

---

## 3. Low-Precision Compute & Memory Optimization

MBufo delivers measured trade-offs between precision, speed, and memory. The CLI default KV mode is `k8v4` (8-bit keys, 4-bit values); `q8` is the reference-quality setting and the one the quickstart examples pass explicitly. Pair either with ROCmFP4 or Q4_K weights.

### KV Cache: Blocked Q8 & 4-bit Compact Blocks

Keys and values are stored as blocked 8-bit (34 B / 32 elements) or 4-bit (18 B / 32 elements) blocks, shared by the prefill and split-K decode readers.

| Mode (`--kv-quant`) | Status | Bytes/Position | 256K Single Session | Mean KL vs `f16` | Same top token | Description |
| --- | --- | --- | --- | --- | --- | --- |
| `f16` | Baseline | 2048 B | 6.44 GB | 0 | 100% | Unquantized reference KV cache. |
| `q8` | Reference quality | 1088 B | 3.42 GB | 0.0072 | 95.4% | Blocked 8-bit keys and values. |
| `k8v4` | **CLI default** | 832 B | 2.62 GB | 0.0180 | 92.1% | 8-bit keys, 4-bit values. |
| `k4v8` | Optional | 832 B | 2.62 GB | 0.0147 | 92.6% | 4-bit keys, 8-bit values. |
| `q4` (K4V4) | Optional | 576 B | 1.81 GB | 0.0223 | 91.8% | 4-bit keys and values. |

KL and top-token agreement are for Flash-Next ROCmFP4 decoding the same tokens as the `f16` run (961 steps over an English document, C++ code and a Chinese document, ~4K-token prompts); two `f16` runs are identical. Lower KL is better. `k8v4` and `k4v8` cost the same memory and are close: the order changes with the text and the statistic.

Byte counts are for Flash-Next at 256K context; other architectures differ (e.g. Qwen4-35B-A3B keeps KV in only 10 of 40 layers).

- **Which models take which mode**: Flash-Next, Qwen4-35B-A3B and Gemma 4 take every mode. Inkling-2-Mini takes `f16`, `q8` and `k8v4`; its keys never go below 8-bit, so `k4v8` runs as `q8` and `q4` as `k8v4`. Qwen 27B, Muse Glimmer and the other GGUF models run a 4-bit request as `q8`. Laguna and DeepSeek V4 are `f16`-only. Select a mode with `--kv-quant` or per model with `kv_cache_quant`. See [docs/KV-V4.md](docs/KV-V4.md).
- **K4 rotation** (`MBUFO_KV_Q4_ROT=adaptive|1`, experimental): Hadamard-rotates 4-bit key blocks before quantization (adaptive: peak/RMS > 3.5 only). Measured quality impact is small (8 greedy 128-token prompts: mean common-prefix vs F16 adaptive 197 / full 194 / plain K4 200 chars), and prefill speed matches plain K4 on the scalar route (-3..+3%); the in-place WMMA inverse transform costs 20–28% prefill. Details in [EXPERIMENTS.md](docs/models/qwen4-35b-a3b/EXPERIMENTS.md).
- **NPU** (`MBUFO_NPU_KV_CACHE_FORMAT`): same blocked layouts (default `f32`; opt-in `q8` / `k8v4` / `q4` with rotation). Prefix snapshots (`.mnps`) compress on all NPU LLM/VLM models; on Krackan `q4_rot` cuts snapshot size 5.36× and load latency 28% with identical output. See [docs/NEW_NPU_ENGINE_GUIDE.md](docs/NEW_NPU_ENGINE_GUIDE.md).
### Weight & Attention Compute

Quantized weights (ROCmFP4 / ROCmFP4-FAST, MXFP4, Q4_K, W8A8) run through WMMA matrix cores with fused MoE / QKV / projection kernels, so prefill uses matrix hardware instead of scalar fallback. Attention uses a fused split-K decode reader and a direct int8 prefill reader over the blocked KV cache.
### Performance vs llama.cpp (gfx1151)

Same weights, greedy decoding, no speculative decoding unless a row says so, ~2K-token prefill/decode on one Strix Halo node; MBufo through its HTTP server (blocked-Q8 KV), llama.cpp at its best config (F16 KV). Positive delta = MBufo faster. The Qwen3.8 27B and Muse Glimmer rows with DFlash2 on both sides (2026-12-25) run each engine at its own defaults, with no tuning of draft length or batch size; decode is the total over an essay, a code and a JSON request and depends on how predictable the text is.

| Model (weights) | Prefill tok/s: MBufo / llama.cpp | Delta | Decode tok/s: MBufo / llama.cpp | Delta |
| --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B** (UD-Q4_K_XL) | 2999 / 1064 | **+182%** | 61.0 / 41.0 | +49% |
| **Qwen4-35B-A3B** (UD-Q4_K_M) | 3067 / 1088 | **+182%** | 63.5 / 40.6 | +56% |
| **Muse Glimmer 1.5 30B** (UD-Q4_K_XL, DFlash2 on both) | 540 / 392 | **+38%** | 40.4 / 29.5 | **+37%** |
| **Qwen3.8 27B** (UD-Q4_K_XL, DFlash2 on both) | 536 / 362 | **+48%** | 34.5 / 29.1 | **+19%** |
| **Laguna-S-2.1** (Q4_K_M) | 652 / 497 | **+31%** | 26.6 / 26.6 | 0% |
| **Laguna-XS-2.1** (Q4_K_M) | 1586 / 930 | **+71%** | 60.4 / 61.8 | -2% |
| **DeepSeek V4 Flash** (IQ2_XXS mix) | 432 / 63 | **+586%** | 15.8 / 14.2 | +12% |
| **Qwen3.6-35B-A3B** (UD-Q4_K_XL) | 2130 / 1230 | **+73%** | 54.4 / 50.7 | +7% |
| **Gemma 4 26B-A4B** (Q4_0) | 2689 / 1728 | **+56%** | 55.3 / 53.2 | +4% |
| **GPT-OSS 120B** (Q4_K_M) | 1226 / 1089 | **+13%** | 52.3 / 52.4 | 0% |

Embedding and reranking (one request through the HTTP server, lengths in tokens):

| Model (weights) | MBufo / llama.cpp | Delta |
| --- | --- | --- |
| **bge-m3** (Q4_K_M), 0.9K | 16651 / 5663 tok/s | **+194%** |
| **bge-m3** (Q4_K_M), 1.7K | 14101 / 5032 tok/s | **+180%** |
| **bge-m3** (Q4_K_M), 5K | 7426 / 3324 tok/s | **+123%** |
| **bge-m3** (FP16), 1.7K | 13895 / 4962 tok/s | **+180%** |
| **Qwen3-Embedding-0.6B** (Q8_0), 0.9K | 15481 / 7454 tok/s | **+108%** |
| **Qwen3-Embedding-0.6B** (Q8_0), 1.7K | 13981 / 5301 tok/s | **+164%** |
| **Qwen3-Embedding-0.6B** (Q8_0), 3.4K | 11356 / 4700 tok/s | **+142%** |
| **bge-reranker-v2-m3** (Q4_K_M), 64 documents | 76.9 / 38.0 docs/s | **+102%** |
| **bge-reranker-v2-m3** (FP16), 64 documents | 73.1 / 34.3 docs/s | **+113%** |
| **Qwen3-Reranker-0.6B** (Q8_0), 64 documents | 41.1 / 28.1 docs/s | **+46%** |

<sub>Notes: All llama.cpp numbers use that build's best batch size (DeepSeek V4 at its default 512). Correctness is verified, not assumed: outputs are greedy-identical where compared, EmbeddingGemma 2 vectors match an independent PyTorch run (cosine 1.000000), and Qwen3-Reranker scores are unchanged by the shared-prefix prefill (8/8 relevant docs ranked first vs 0/8 for llama.cpp `/rerank` on the same set). Models llama.cpp cannot load (Inkling-2-Mini, EmbeddingGemma 2) are reported MBufo-only. Full ladders and methods are in [Benchmarks](docs/BENCHMARKS.md).</sub>
---

## 4. Setup, /admin & MCP Guides

Detailed model specifications, `/admin` workflows, MCP Server setup, and Agent client configuration live in dedicated guides (English, 繁體中文, and 简体中文):

| Guide | Description |
| --- | --- |
| **[Model Catalog](docs/MODEL_CATALOG.md)** | Full GPU & NPU model matrix and supported quantization formats |
| **[Setup, /admin & MCP](docs/SETUP_AND_MCP.md)** | Startup flags, `/admin` console, REST API, and MCP Server setup |
| **[Agent Clients](docs/AGENT_CLIENTS.md)** | OpenCode, DSH, Codex setup, thinking controls, and anti-loop rules |

Quick launch teaser (see [Setup & MCP Guide](docs/SETUP_AND_MCP.md) for all flags and API examples):

```sh
MBUFO_MODELS_DIR=/path/to/models ./build/release/mbufo serve llm --multi-model -i 0.0.0.0 -p 8741
# Open http://localhost:8741/admin in your browser to load models & configure MCP
```

---

## Build from Source

Target environment: Linux x86-64 on AMD Strix Halo (`gfx1151`). Build commands are standard:

```sh
cmake --preset release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build --preset release --parallel 4
./build/release/mbufo diagnose
```

### Build Dependencies
- **Toolchain**: C++20 compiler (GCC 15.3 recommended), CMake 3.21+, Ninja, pkg-config.
- **Compute Libraries**: ROCm 7.2.3 SDK (HIP, hipBLAS, hipBLASLt, rocBLAS, hipCUB, rocPRIM, rocWMMA). Nix build is also supported (`nix build`).
- **System Libraries**: ICU, libcurl, OpenSSL, libpng, libjpeg, libwebp, FFmpeg.
- **Device Access**: Your user must have read/write permissions to `/dev/kfd` and `/dev/dri`.

For container configurations and system tuning, refer to the [upstream build guide](https://github.com/gufo-org/gufo#build-from-source).

---

## Documentation Index

| File | Summary |
| --- | --- |
| [docs/MODEL_CATALOG.md](docs/MODEL_CATALOG.md) | Complete GPU / GGUF / NPU model catalog and supported quantization matrix |
| [docs/SETUP_AND_MCP.md](docs/SETUP_AND_MCP.md) | Startup modes, entering & using `/admin`, HTTP endpoints, and MCP Server setup |
| [docs/AGENT_CLIENTS.md](docs/AGENT_CLIENTS.md) | Configuring agent clients (OpenCode, DSH, Codex, OpenAI-compatible harnesses): thinking, sampling presets, and loop-safe settings |
| [docs/MIXED_BATCH.md](docs/MIXED_BATCH.md) | Mixed-batch design invariants, scheduling, and validation |
| [docs/KV-CACHE.md](docs/KV-CACHE.md) | Conversation cache and component lifecycle |
| [docs/KV-V4.md](docs/KV-V4.md) | 4-bit KV block layouts and accuracy measurements |
| [docs/SERVER.md](docs/SERVER.md) | HTTP API contracts and endpoints |
| [docs/CLI.md](docs/CLI.md) | Comprehensive command-line reference |
| [docs/QUANT_FORMATS.md](docs/QUANT_FORMATS.md) | Detailed quantization compatibility & loader rules |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Development workflow, presets, and local testing |
| [docs/TESTING.md](docs/TESTING.md) | Continuous integration and local quality suites |
| [docs/models/README.md](docs/models/README.md) | Model-specific configuration guides and benchmarks |
| [CHANGELOG.md](CHANGELOG.md) | Release history and changelogs |

---

## Compatibility & Limits

- **Semantic Invariance**: Mixed batching alters scheduling order, never model calculation logic. Any unsupported layer cleanly falls back to standard execution paths.
- **Precision Trade-offs**: `--kv-quant q8` trades minimal numerical divergence for major memory savings. If strict reference parity is required, use `f16`.
- **KV Format Isolation**: KV state snapshots are keyed to specific quantization formats to prevent cross-format reuse.
- **Model Advisory**: For Qwen 3.5 above 64K context, limit active tokens to 60K for driver stability; Gemma 4 full-512 layers run at F16.

---

## License & Credits

Upstream gufo is licensed under the MIT License. Notices for adapted code and dependencies are maintained in [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and `licenses/`.

MBufo started from [gufo](https://github.com/gufo-org/gufo). Thanks to gufo-org and its contributors, whose work on Q8 KV caching, int8 WMMA and speculative decoding laid the foundation for this project.
