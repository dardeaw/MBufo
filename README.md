# MBufo Fusion

A high-concurrency, multimodal inference engine for AMD Ryzen AI / XDNA2 APUs (**Strix Halo**, **Gorgon Halo**, **Strix Point**, **Kraken Point / Krackan**) on Linux and Windows, built for fair production serving across GPU, NPU, and CPU backends.

> [繁體中文版](README.zh-Hant.md) · [简体中文版](README.zh-CN.md)

## Headline models

MBufo's flagship models are **Qwen4-35B-A3B**, **Qwen3.8 Flash-Next** and **Mistral 5 Nano** (95B-A7B Preview).

| Model | Prefill | Decode | Notes |
| --- | --- | --- | --- |
| **Qwen4-35B-A3B** Q4_K_M | 2,940 tok/s (2K) / 2,741 (128K) | 83 tok/s prose, MTP/DFlash2 speculative | Single-stream table in [§2](#2-performance--high-concurrency-architecture). |
| **Qwen3.8 Flash-Next** (125B-A6B) ROCmFP4 | 1,733 tok/s (2K) / 1,585 (128K) | 54 tok/s prose, 78 repetitive (MTP) | Single-stream table in [§2](#2-performance--high-concurrency-architecture). |
| **Hy4.1-Flash / Hy4-Flash** (220B-A12B) Q4_K_M | 886 / 873 (2K), 950 / 961 (8K), 842 / 835 (128K), 762 / 753 (250K) tok/s | 21–57 / 19–52 tok/s (DFly2-B6); 8 clients: **64.2** / 59.7 output (**115.2** / 106.6 incl. prompt) | LatentMoE + Sparse MLA + SWA + Engram N-gram streamed from SSD; no llama.cpp reference. [Hy4.1-Flash card](docs/models/hy4.1-flash/README.md) ([benchmarks](docs/models/hy4.1-flash/BENCHMARKS.md)), [Hy4-Flash card](docs/models/hy4-flash/README.md) ([benchmarks](docs/models/hy4-flash/BENCHMARKS.md)). |
| **Mistral 5 Nano** (95B-A7B) MXFP4_MOE / UD-Q4_K_XL | 1,894 (2K) / 2,189 (32K) / 2,048 (128K) tok/s | **75.9 JSON / 78.4 code / 69.5 repetitive (temp 0, MTP)**; 64 after a 128K prompt; plain 38 tok/s; 8 clients: 149 tok/s aggregate | Preview. Mixed-batch decode, layered prefill, Mistral tool calls; no llama.cpp reference exists for this architecture. [Model card](docs/models/mistral-5-nano/README.md), [benchmarks](docs/models/mistral-5-nano/BENCHMARKS.md). |

Mistral 5 Nano: MXFP4_MOE was measured end to end; UD-Q4_K_XL decodes at the same 38 tok/s plain (prefill and MTP not measured).
<img width="1276" height="830" alt="image" src="https://github.com/user-attachments/assets/ef64e236-27fc-438b-91aa-80b2a6fb5a0f" />

**Key features**

- **Fusion (GPU + NPU in one model)**: with `--device fusion`, the NPU computes MoE experts while the GPU computes attention, so both work on the same prompt. Available for Neutrino-2: 634 tok/s prefill at 4K and 469 at 64K on a Krackan Point laptop (Radeon 860M). Needs XRT and NPU kernel files that MBufo does not distribute ([benchmarks](docs/models/neutrino-2/BENCHMARKS.md), [requirements](docs/models/neutrino-2/README.md)).
- **Multiple models, one port**: serve GPU and NPU models side by side with hot-swap from `/admin` ([Model Catalog](docs/MODEL_CATALOG.md)).
- **High concurrency & fair scheduling**: 16+ concurrent streams up to 256K context using mixed-batch, anti-starvation scheduling.
- **Speculative decoding**: MTP, DFlash2, and DSpark drafting for faster single- and multi-stream decode.
- **Efficient attention & KV cache**: WMMA FlashAttention, Split-K decode, and blocked Q8/Q4 KV compression that cuts memory to roughly half (Q8) or a quarter (Q4).
- **Low-precision quantization**: K-quants, IQ4, MXFP4, and ROCmFP4 across GPU and NPU backends.
- **Multi-model MCP Server**: expose chat, vision, OCR, ASR, TTS, decision, embedding, reranking, and image-gen models from one endpoint ([Setup & MCP](docs/RECOMMENDED_CONFIG_AND_SETUP.md)).
- **Cross-chip & dual-OS**: native Linux and Windows (`mbufo-tray`) support across Strix Halo, Gorgon Halo, Strix Point, and Kraken Point / Krackan with NPU + CPU heterogeneous execution ([Benchmarks](docs/BENCHMARKS.md)).

**Contents:** [Models](#1-supported-models) · [Concurrency](#2-performance--high-concurrency-architecture) · [Compute & Memory](#3-low-precision-compute--memory-optimization) · [Setup & MCP](#5-setup-admin--mcp-guides) · [Benchmarks](#benchmarks-gfx1151-strix-halo) · [Build](#build-from-source) · [Docs](#documentation-index) · [Limits](#compatibility--limits)

---

## 1. Supported Models

Models are split by execution backend (**GPU** and **NPU**) and category, ordered from **newest to oldest release**. For full details and supported quantization formats, see **[Model Catalog](docs/MODEL_CATALOG.md)**.

### GPU (HIP)

| Category | Models (newest → oldest) |
| --- | --- |
| **Chat / Coding / Reasoning** | Flint v1.1 (39.8B-A2.5B MoE)<br>Neutrino-2 (26B-A5.4B, trellis-packed)<br>Hy4.1-Flash / Hy4-Flash (220B-A12B)<br>Mistral 5 Nano (95B-A7B)<br>Muse Glimmer 1.5 (30B)<br>Qwen4-35B-A3B<br>Swift Qwen4-35B-A3B<br>Agent-Venus (125BA6B / 35BA3B)<br>Agnes 3.1 Flash (42B MoE)<br>Inkling-2-Mini (26B-A5.4B)<br>DeepSeek V4.1 / V4 Flash<br>Tiel-Coder / Cyber-Tiel-Coder (35B-A3B)<br>Ornith-1.5-35B-A3B<br>Qwen3.8 Flash-Next (125B-A6B)<br>Qwen3.8 27B<br>Laguna 2.1 (XS / S)<br>Qwen3.6-35B-A3B<br>Gemma 4 (26B-A4B / 12B / E4B / E2B)<br>Qwen3.5 (35B-A3B / 9B / 4B / 2B / 0.8B)<br>GPT-OSS (120B / 20B)<br>Llama-3.1-8B |
| **Vision (VLM)** | LFM3-VL-2B *(GGUF + mmproj)* |
| **Embedding & Reranking** | EmbeddingGemma 2<br>Qwen3-Embedding 0.6B<br>Qwen3-Reranker 0.6B<br>bge-reranker-v2-m3<br>bge-m3 |
| **Image / Video / Music** | Qwen-Image-2.1<br>YuE2-3B<br>MiniMax H3 |

> **Recommendation:** On **Strix Point** and **Gorgon Point**, prefer **Neutrino-2** with **Eagle3** speculative drafting for GPU LLM workloads.

### NPU (+ CPU Heterogeneous, XDNA2)

| Category | Models (newest → oldest) |
| --- | --- |
| **Multimodal LLM** *(via `/v1/vision`)* | Qwen3.5-4B Opus-Distilled v2 *(reasoning distill + stock ViT)*<br>Qwen3.5 (4B / 2B) |
| **Vision (VLM)** | LFM3-VL-2B<br>Qwen3-VL-2B<br>InternVL2.5-1B |
| **OCR** | PP-OCRv5<br>GOT-OCR2 |
| **Audio (ASR / TTS)** | Qwen3-ASR 1.7B<br>Qwen3-TTS 12Hz 1.7B<br>Whisper-V3-Turbo |
| **Decision** | D3-Decide (lite / nano / mini / turbo / ultra) |
| **Embedding & Reranking** | EmbeddingGemma 2<br>Qwen3-Embedding 0.6B<br>Qwen3-Reranker 0.6B<br>bge-reranker-v2-m3<br>bge-m3<br>SigLIP (base / so400m) |
| **Image Generation** | **FLUX.2-klein-4B** (recommended)<br>Z-Image-Turbo<br>MOSS-Image-SFT |

---

## 2. Performance & High-Concurrency Architecture

### Benchmarks (gfx1151 Strix Halo)

Benchmark overview and per-model cards: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

Measured through the HTTP server with speculative decoding on and F16 KV, one session, context 262,144 (`tools/bench/v2fast_bench.py`).

### Prefill (tok/s, higher is better)

| Context Size | Qwen4-35B Q4_K_M | Flint v1.1 UD-Q4_K_XL | Mistral 5 Nano MXFP4_MOE | Hy4.1-Flash Q4_K_M | Muse Glimmer 1.5 Q4_XL | Qwen3.8 Flash-Next ROCmFP4 | Inkling-2-Mini Q4_K_M | Qwen3.8 27B Q4_K_XL |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2K** | 2940 | **3393** | 1894 | 886 | 550 | 1416 | 2091 | 564 |
| **8K** | 3105 | **3351** | 1871 | 950 | 565 | 1651 | 1820 | 582 |
| **32K** | **2898** | 2666 | 2189 | 934 | 551 | 1620 | 1779 | 529 |
| **64K** | **2933** | 2026 | 2096 | 898 | 512 | 1579 | 1630 | 476 |
| **128K** | **2741** | 1353 | 2048 | 842 | 459 | 1523 | 1333 | 391 |
| **250K** | **2609** | 827 | 1930 | 762 | 361 | 1461 | 1019 | — |

### Decode (tok/s, speculative on)

| Scenario | Qwen4-35B Q4_K_M | Flint v1.1 UD-Q4_K_XL | Mistral 5 Nano MXFP4_MOE | Hy4.1-Flash Q4_K_M | Muse Glimmer 1.5 Q4_XL | Qwen3.8 Flash-Next ROCmFP4 | Inkling-2-Mini Q4_K_M | Qwen3.8 27B Q4_K_XL |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prose generation (temp 0.4) | **83.2** | 62.9* | 54.1 | 21.1 | 18.6 | 43.2 | 32.6 | 21.5 |
| Fibonacci generation (temp 0.4) | **153.5** | 110.3 | 71.1 | 48.2 | 68.2 | 53.8 | 45.6 | 50.6 |
| JSON constraints (temp 0) | 119.5 | **124.7** | 75.9 | 26.2 | 54.6 | 57.4 | 51.5 | 42.0 |
| Greedy code /128 (temp 0) | **139.0** | 86.7 | 78.4 | 50.1 | 33.3 | 68.2 | 47.6 | 52.6 |
| Repetitive text /256 (temp 0) | **203.6** | 70.6 | 69.5 | 57.4 | 42.3 | 82.6 | 63.5 | 54.2 |

*Flint v1.1 (`UD-Q4_K_XL` + DFlash2 `k=7`, plain 65.9-66.9 tok/s): `v2fast_bench.py` runs at server default temp 0 (`lane.start_pos = L` aligned); see [docs/models/flint-v1.1/BENCHMARKS.md](docs/models/flint-v1.1/BENCHMARKS.md).

Mistral 5 Nano uses 8-bit KV and up to 256 tokens in every decode row, reasoning included (median of 3).

Qwen4-35B, Muse Glimmer and Qwen3.8 27B (DFlash2) decode with their
official sampling (temp 1.0) in every row, not the temperature in the first column.

### Concurrent Throughput (total tok/s, speculative on)

<!-- bench:conc-throughput -->
| Clients | Qwen4-35B Q4_K_M | Flint v1.1 UD-Q4_K_XL | Mistral 5 Nano MXFP4_MOE | Hy4.1-Flash Q4_K_M | Muse Glimmer 1.5 Q4_XL | Qwen3.8 Flash-Next ROCmFP4 | Inkling-2-Mini Q4_K_M | Qwen3.8 27B Q4_K_XL |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 123.1 | 113.5 | 92.0 | 29.4 | 69.7 | 64.0 | 46.3 | 33.5 |
| **2** | 138.7 | 129.4 | 120.2 | 38.3 | 106.5 | 83.3 | 52.2 | 49.1 |
| **4** | 167.4 | 180.1 | 127.1 | 54.2 | 122.2 | 99.5 | 64.1 | 67.3 |
| **8** | 191.9 | 218.0 | 148.8 | 64.1 | 123.0 | 112.5 | 104.8 | 78.9 |
<!-- /bench -->

Total output of all clients together, 256 tokens per reply, prompt: copy code, then write an article (`tools/bench/serving_bench.py throughput`).

### Recommended Configurations

- **Qwen4-35B-A3B** (Q4_K_M + DFlash2): fastest single-stream prefill and decode, and the highest total throughput at every client count (192 tok/s with eight clients).
- **Mistral 5 Nano** (MXFP4_MOE + MTP): 149 tok/s in total with eight clients (92 tok/s at C1, 120 at C2, 127 at C4).
- **Qwen3.8 Flash-Next** (ROCmFP4 + MTP): flat ~1.5-1.7K tok/s prefill out to 250K in a ~94 GB footprint.

In high-concurrency serving, raw throughput is only half the equation. Usability under sustained load depends on two crucial metrics:

- **ITL (Inter-Token Latency)**: The gap between consecutive tokens once streaming has begun. Freezing active streams during long prefill cycles degrades interactive user experience.
- **Fairness**: No single session, client, or prompt may monopolize device resources. A 250K-token prompt arriving mid-conversation must not starve concurrent short chats.

While upstream bounds prefill chunks (`--prefill-chunk`) and prioritizes active decoders, traditional architectures still process chunks and decodes in separate sequential passes over the weights, introducing idle gaps. MBufo eliminates this bottleneck through deep pipeline fusion.

### Unified Mixed-Batch Path

MBufo merges the prefill chunk and decode rows into a single `ForwardBatch` and a shared attention kernel. Every cycle that advances a prefill chunk simultaneously outputs all due decode tokens:

- **Short token gap**: **57 ms** between streamed tokens in a 5-row batch, 2.1x shorter than with two weight passes.
- **Stable under load**: 15.3 s mean elapsed time under 16-way sustained serving.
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
| Fairness-A degradation ratio | **0.7** |
| Fairness-B degradation ratio | **105** |
| Short-request TTFT | **0.1 s** |
| ITL | Stable |
| Greedy output correctness | Bit-identical (verified by SHA checksums) |

### NPU Batching

Every dispatch to the NPU has a fixed cost, so embedding, reranking and decision requests that wait at the same time run as one batch. Large matrices go to the NPU while attention stays on the CPU. An idle NPU starts a lone request immediately, without waiting for company.

| 16 clients (Krackan) | Requests/s |
|---|---:|
| Qwen3-Embedding 0.6B | **58.9** |
| bge-m3 | **79.0** |
| EmbeddingGemma 2 | **57.8** |
| Qwen3-Reranker 0.6B | **19.7** |
| bge-reranker-v2-m3 | **35.2** |
| D3-Decide lite | **17.1** |

Rerankers score three documents per request.

Vision-language models batch while they write: up to four replies advance together for one pass over the weights. Requests take turns in arrival order, so a long reply does not hold up a new one.

| 4 clients, 200-token replies about an image (Krackan) | Total tok/s |
|---|---:|
| InternVL2.5-1B | **203** |
| LFM3-VL-2B | **74** |
| Qwen3-VL-2B | **63** |
| Qwen3.5-2B | **61** |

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


Byte counts are for Flash-Next at 256K context; other architectures differ (e.g. Qwen4-35B-A3B keeps KV in only 10 of 40 layers).

- **Model support**: select a mode with `--kv-quant` (or `kv_cache_quant` per model); unsupported 4-bit modes fall back cleanly to `q8` or `f16`. See [docs/KV-V4.md](docs/KV-V4.md).
- **Adaptive rotation** (`MBUFO_KV_Q4_ROT=adaptive`, experimental): rotates only outlier-heavy 4-bit key blocks before quantization to reduce precision loss without slowing normal blocks.
- **NPU** (`MBUFO_NPU_KV_CACHE_FORMAT`): same blocked layouts (default `f32`; opt-in `q8` / `k8v4` / `q4` with rotation). Prefix snapshots (`.mnps`) compress on all NPU LLM/VLM models; on Krackan `q4_rot` cuts snapshot size 5.36× and load latency 28% with identical output. See [docs/NEW_NPU_ENGINE_GUIDE.md](docs/NEW_NPU_ENGINE_GUIDE.md).
### Weight & Attention Compute

Quantized weights (ROCmFP4 / ROCmFP4-FAST, MXFP4, Q4_K, W8A8) run through WMMA matrix cores with fused MoE / QKV / projection kernels, so prefill uses matrix hardware instead of scalar fallback. Attention uses a fused split-K decode reader and a direct int8 prefill reader over the blocked KV cache.
## 4. Performance vs Other Engines

### GPU Performance vs llama.cpp (gfx1151)

Same weights, ~2K-token prefill/decode on one Strix Halo node (MBufo Q8 KV vs llama.cpp F16 KV); positive delta = MBufo faster. DFlash2 rows use each engine's defaults.

| Model (weights) | Prefill tok/s: MBufo / llama.cpp | Delta | Decode tok/s: MBufo / llama.cpp | Delta |
| --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B** (UD-Q4_K_XL) | 2999 / 1064 | **+182%** | 61.0 / 41.0 | +49% |
| **Qwen4-35B-A3B** (UD-Q4_K_M) | 3067 / 1088 | **+182%** | 63.5 / 40.6 | +56% |
| **Agnes 3.1 Flash** (Q4_K_M) | 2525 / 938 | **+169%** | 54.5 / 35.0 | +56% |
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

### NPU Performance vs FLM v1.0.16

Same Strix Halo machine, both servers at their defaults over HTTP. Values show MBufo vs FLM v1.0.16; higher multiplier = MBufo faster.

| Model | Metric | MBufo / FLM v1.0.16 | vs FLM |
| --- | --- | ---: | ---: |
| **Qwen3.5-4B** | First token / Output / 4 clients | 0.86 s / 23.1 tok/s / 39.5 tok/s vs 1.26 s / 17.2 tok/s / 15.3 tok/s | **1.5× / 1.34× / 2.6×** |
| **Qwen3.5-2B** | First token / Output / 4 clients | 0.51 s / 51.3 tok/s / 72 tok/s vs 1.06 s / 28.0 tok/s / 23 tok/s | **2.1× / 1.8× / 3.1×** |
| **Whisper-V3-Turbo** | First request / Warm | 1,117 ms / 1,114–1,123 ms vs 2,294 ms / 1,169 ms | **2.05× / 1.04×** |
| **D3-Decide** (`d3-lite`) | 1 decision / 16 clients | 66–74 ms / 26 req/s vs 102 ms / 10 req/s | **1.4–1.5× / 2.6×** |
| **EmbeddingGemma 2** | 1 text / 10 texts / 16 clients | 21 ms / 161 ms / 69–75 req/s vs 168 ms / 1,729 ms / 6 req/s | **8× / 10.7× / 12×** |

<sub>With 16 clients FLM refused 24 of 64 D3-Decide requests. Full NPU table (including models FLM does not support) is in [Benchmarks](docs/BENCHMARKS.md).</sub>

---

## 5. Setup, /admin & MCP Guides

Detailed model specifications, `/admin` workflows, MCP Server setup, and Agent client configuration live in dedicated guides (English, 繁體中文, and 简体中文):

| Guide | Description |
| --- | --- |
| **[Model Catalog](docs/MODEL_CATALOG.md)** | Full GPU & NPU model matrix and supported quantization formats |
| **[Setup, /admin & MCP](docs/RECOMMENDED_CONFIG_AND_SETUP.md)** | Startup flags, `/admin` console, REST API, and MCP Server setup |
| **[Agent Clients](docs/AGENT_CLIENTS.md)** | OpenCode, DSH, Codex setup, thinking controls, and anti-loop rules |

Quick launch teaser (see [Recommended Configuration & Setup Guide](docs/RECOMMENDED_CONFIG_AND_SETUP.md) for all flags and API examples):

```sh
MBUFO_MODELS_DIR=/path/to/models ./build/release/mbufo serve llm --multi-model -i 0.0.0.0 -p 8741
# Open http://localhost:8741/admin in your browser to load models & configure MCP
```

---

## Build from Source

Primary target: Linux x86-64 on AMD `gfx1150`/`gfx1151`/`gfx1152`/`gfx1153` (production-verified on Strix Halo `gfx1151`); Windows NPU builds are also supported via [docs/WINDOWS_NPU_PORT.md](docs/WINDOWS_NPU_PORT.md). Build commands are standard:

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
| [docs/RECOMMENDED_CONFIG_AND_SETUP.md](docs/RECOMMENDED_CONFIG_AND_SETUP.md) | Startup modes, entering & using `/admin`, HTTP endpoints, and MCP Server setup |
| [docs/AGENT_CLIENTS.md](docs/AGENT_CLIENTS.md) | Configuring agent clients (OpenCode, DSH, Codex, OpenAI-compatible harnesses): thinking, sampling presets, and loop-safe settings |
| [docs/MIXED_BATCH.md](docs/MIXED_BATCH.md) | Mixed-batch design invariants, scheduling, and validation |
| [docs/KV-CACHE.md](docs/KV-CACHE.md) | Conversation cache and component lifecycle |
| [docs/KV-V4.md](docs/KV-V4.md) | 4-bit KV block layouts and accuracy measurements |
| [docs/SERVER.md](docs/SERVER.md) | HTTP API contracts and endpoints |
| [docs/CLI.md](docs/CLI.md) | Comprehensive command-line reference |
| [docs/QUANT_FORMATS.md](docs/QUANT_FORMATS.md) | Detailed quantization compatibility & loader rules |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Development workflow, presets, and local testing |
| [docs/TESTING.md](docs/TESTING.md) | Continuous integration and local quality suites |
| [docs/QUALITY_METHOD.md](docs/QUALITY_METHOD.md) | Model quality: references, samples and thresholds |
| [Quality status](docs/models/README.md#quality-status) | Quality results by model, and models not measured yet |
| [docs/Tools.md](docs/Tools.md) | Reusable user-facing verification, quality, and benchmark entry points |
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
