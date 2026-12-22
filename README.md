# MBufo

A high-concurrency inference engine for AMD Strix Halo (`gfx1151`), built for fair production serving across multiple models and quantization formats, with FlashAttention, Split-K decode attention and efficient KV-cache compression.

Originally derived from [gufo](https://github.com/gufo-org/gufo), since heavily rewritten.

> [繁體中文版](README.zh-Hant.md) · [简体中文版](README.zh-CN.md)

## Headline models

MBufo's flagship models are **Qwen4-35B-A3B**, **Qwen3.8 Flash-Next** and **Mistral 5 Nano** (95B-A7B Preview).

| Model | Prefill | Decode | Notes |
| --- | --- | --- | --- |
| **Qwen4-35B-A3B** Q4_K_XL | 3,051 tok/s (2K) / 2,735 (128K) | 87 tok/s prose, MTP/DFlash2 speculative | Single-stream table in [§2](#2-high-concurrency-architecture). |
| **Qwen3.8 Flash-Next** (125B-A6B) ROCmFP4 | 1,733 tok/s (2K) / 1,585 (128K) | 54 tok/s prose, 78 repetitive (MTP) | Single-stream table in [§2](#2-high-concurrency-architecture). |
| **Mistral 5 Nano** (95B-A7B) MXFP4_MOE / UD-Q4_K_XL | 2,040 (2K) / 2,012 (32K) / 2,079 (128K) tok/s | 37 prose/fibonacci (temp 0.4, draft off), **78.5 JSON / 72.9 code / 67.3 repetitive (temp 0, MTP)**; plain 38 tok/s; 8 clients: 115 tok/s aggregate | Preview. Mixed-batch decode, layered prefill, Mistral tool calls; no llama.cpp reference exists for this architecture. [Model card](docs/models/mistral-5-nano/README.md), [benchmarks](docs/models/mistral-5-nano/BENCHMARKS.md). |

Mistral 5 Nano: MXFP4_MOE was measured end to end; UD-Q4_K_XL decodes at the same 38 tok/s plain (prefill and MTP not measured).

<img width="1429" alt="MBufo Multi-Model Router & Control Plane (/admin)" src="assets/mbufo-admin.png" />

**Key features**

- **Multiple models, one port** ([§1](#1-supported-models), [§4](#4-setup-admin--mcp-guides)): 35 `model_mapping.json` entries plus 10 in-process NPU vision/OCR/image cards served side by side, hot-swapped from `/admin`.
- **High concurrency** ([§2](#2-high-concurrency-architecture)): a single Strix Halo node stays saturated with 16+ concurrent streams, each with up to 256K tokens of context.
- **Fair scheduling** ([§2](#2-high-concurrency-architecture)): prefill and decode share one mixed batch under anti-starvation scheduling, so no request is starved under load.
- **Speculative decoding** ([§2](#2-high-concurrency-architecture)): MTP (Qwen, Mistral 5 Nano), DFlash2 (Qwen, Glimmer 1.5) and DSpark drafting.
- **FlashAttention and Split-K attention** ([§3](#3-low-precision-compute--memory-optimization)): WMMA flash-attention prefill and Split-K decode attention keep long-context decode bandwidth-bound, from short prompts to 256K.
- **Efficient KV cache** ([§3](#3-low-precision-compute--memory-optimization)): blocked INT8 and compact 4-bit layouts that cut the memory each session holds.
- **Low-precision compute & quantization** ([§3](#3-low-precision-compute--memory-optimization)): K-quants, IQ4, MXFP4, ROCmFP4 and more reduce memory traffic and cost; see [Model Catalog](docs/MODEL_CATALOG.md#3-supported-quantization-formats).
- **Multi-model MCP Server** ([§4](#4-setup-admin--mcp-guides)): unified MCP integration exposing loaded chat, vision, OCR, ASR, TTS, decision, embedding, reranking, and image-generation models from one endpoint ([Setup & MCP Guide](docs/SETUP_AND_MCP.md)).
- **Dual-OS support (Linux & Windows)**: runs natively on Linux (Strix Halo) and Windows (Krackan / Strix Halo, with `mbufo-tray` system-tray launcher), sharing the same `/admin` console, OpenAI-compatible API, and XDNA2 NPU kernels ([Windows NPU Port](docs/WINDOWS_NPU_PORT.md)).
- **NPU + CPU heterogeneous optimization**: native XDNA2 fused decode layers, `d=64`/`d=128` FlashAttention, fused QKV, and AVX-512 BF16/VNNI `HostLmHead` (Q8/Q4) + `PoolFor` CPU offloading — beating `FLM v1.0.16` on Qwen3.5-2B/4B and EmbeddingGemma 2, and tying warm Whisper-V3-Turbo (1.93x faster cold) ([NPU Playbook](docs/NPU_HETEROGENEOUS_PLAYBOOK.md), [Benchmarks](docs/BENCHMARKS.md)).

**Contents:** [Models](#1-supported-models) · [Concurrency](#2-high-concurrency-architecture) · [Compute & Memory](#3-low-precision-compute--memory-optimization) · [Setup & MCP](#4-setup-admin--mcp-guides) · [Benchmarks](#benchmarks-gfx1151-strix-halo) · [Build](#build-from-source) · [Docs](#documentation-index) · [Limits](#compatibility--limits)

---

## MBufo Key Highlights

| Highlight | Metric | What it means |
| --- | --- | --- |
| **Instant Response** | **Short-request TTFT 0.7 s** | An anti-starvation fairness scheduler guarantees that short queries arriving during massive 250K-token prefill batches begin generating in 0.7 seconds with bit-exact greedy outputs. |
| **Memory Efficiency** | **KV memory cut by ~50%** | The Blocked-Q8 cache holds a 262,144-token session in just 3.42 GB (compared to 6.44 GB for F16), with 4-bit value/key options reaching down to 1.81 GB. |
| **Unified Serving** | **35 mapping entries** (`28` GGUF, `3` GPU safetensors) + **10 NPU vision/OCR/image cards** | A single HTTP port dynamically hosts and routes chat models, MoE, vision, OCR, ASR, TTS, decision, embeddings, rerankers, and image generation with zero-downtime hot swapping. |

> Figures in §2 and §3 other than the llama.cpp comparison (mixed batch, fairness, the engine comparison under load, int8 WMMA) come from earlier releases and are documented in `docs/MIXED_BATCH.md` and `docs/KV-V4.md`. The llama.cpp comparison and the Benchmarks section were measured again for this release. The Flash-Next Q8 KV prefill figures (v0.41.2: about 1,611–1,669 tok/s) come from that release's CHANGELOG entry and were not re-measured for this README.

---

## 1. Supported Models

Models are split by execution backend (**GPU** and **NPU**) and category, ordered from **newest to oldest release**. For full details and supported quantization formats, see **[Model Catalog](docs/MODEL_CATALOG.md)**.

### GPU (HIP)

| Category | Models (newest → oldest) |
| --- | --- |
| **Chat / Coding / Reasoning** | Mistral 5 Nano (95B-A7B) · Muse Glimmer 1.5 (30B) · Qwen4-35B-A3B · Inkling-2-Mini (26B-A5.4B) · DeepSeek V4.1 / V4 Flash · Tiel-Coder / Cyber-Tiel-Coder (35B-A3B) · Ornith-1.5-35B-A3B · Qwen3.8 Flash-Next (125B-A6B) · Qwen3.8 27B · Laguna 2.1 (XS / S) · Qwen3.6-35B-A3B · Gemma 4 (26B-A4B / 12B / E4B / E2B) · Qwen3.5 (35B-A3B / 9B / 4B / 2B / 0.8B) · GPT-OSS (120B / 20B) · Llama-3.1-8B |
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
| **Image Generation** | MOSS-Image-SFT · FLUX.2-klein-4B · Z-Image-Turbo |

---

## 2. High Concurrency Architecture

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

### Single-Stream Speed: Flash-Next, Qwen4, 27B, and Mistral 5 Nano

One request at a time on one Strix Halo node, cold KV, F16 KV, speculative decoding on (tok/s, measured through the HTTP server for this release). Full tables are in [Benchmarks](#benchmarks-gfx1151-strix-halo).

| Model | Prefill 2K | Prefill 32K | Prefill 128K | Decode (prose) | Decode (repetitive) |
|---|---|---|---|---|---|
| Flash-Next ROCmFP4 | 1733 | 1679 | 1585 | 54.4 | 78.0 |
| Flash-Next Q4_K_XL | 1719 | 1672 | 1587 | 52.1 | 81.7 |
| 27B Q4_K_XL | 533 | 525 | 382 | 24.6 | 55.7 |
| 27B FP4-FAST | 534 | 512 | 392 | 22.5 | 52.5 |
| Qwen4-35B Q4_K_XL | 3051 | 2950 | 2735 | 87.1 | 69.1 |
| Qwen4-35B Q4_K_M | 3074 | 2937 | 2732 | 81.0 | 218.5 |
| Mistral 5 Nano MXFP4_MOE | 2040 | 2012 | 2079 | 37.0* | 67.3 |

Mistral 5 Nano (MXFP4_MOE, MTP on, `-c 262144`, re-measured 2026-12-22, idle machine): prefill flat at ~2.0K tok/s from 2K to 246K (1,689–246,276 actual tokens); decode scenarios via `v2fast_bench.py --phase decode`: prose/fibonacci at temp 0.4 run at plain speed (37.0*, draft disengaged at temp > 0), JSON/code/repetitive at temp 0 double with MTP (78.5 / 72.9 / 67.3). Plain decode is 38 tok/s. Full ladder and C1–C8 throughput in [BENCHMARKS.md](docs/models/mistral-5-nano/BENCHMARKS.md).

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

### High-Efficiency Speculative Decoding

Coordinated through a unified Draft Registry across model families:

- **Flash-Next MTP**: Maintains high acceptance rates of **88.7% / 91.6% / 89.5%** across batch widths 2 / 3 / 4 without degradation as batch size increases, outperforming baseline throughput (97 / 111 / 133 tok/s).
- **27B DFlash2**: Fully compatible with Blocked-Q8 KV cache, writing directly to blocked sidecars with bit-exact continuity.
- **Gemma 4 MTP**: Async-GPU drafting with single-forward verification delivers **74–86 tok/s** decode at long contexts (`d=3` yields 1.74–1.78 accepted tokens/round).
- **Muse Glimmer DFlash**: Sustained end-to-end acceptance rate of **~89%**.
- **Inkling-2-Mini DSpark**: native speculative decoding with the DSpark draft head.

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

MBufo abstracts Blocked-Q8 KV into modular codecs, allowing Key and Value axes to be configured independently as 8-bit (34 bytes / 32 elements) or 4-bit (18 bytes / 32 elements) blocks. The shared compute core integrates blocked writers, direct readers, WMMA prefill readers, and Split-K decode readers.

| Mode (`--kv-quant`) | Status | Bytes/Position | 256K Single Session | Description |
| --- | --- | --- | --- | --- |
| `f16` | Baseline | 2048 B | 6.44 GB | Unquantized reference KV cache. |
| `q8` | Reference quality | 1088 B | 3.42 GB | Blocked 8-bit keys and values. |
| `k8v4` | **CLI default** | 832 B | 2.62 GB | 8-bit keys, 4-bit values; best decode KL/argmax at this size (docs/KV-V4.md). |
| `k4v8` | Optional | 832 B | 2.62 GB | 4-bit keys, 8-bit values. |
| `q4` (K4V4) | Optional | 576 B | 1.81 GB | 4-bit keys and values. |

The byte counts are per position for the Flash-Next layout the table was measured on. Other architectures differ: Qwen4-35B-A3B keeps KV in only 10 of 40 layers (2 KV heads, head_dim 256).

- **`q8`**: the quality reference among the quantized modes; exact-continuity split-K attention.
- **Availability**: per the model catalog, the 4-bit modes are offered for Flash-Next, Qwen4-35B-A3B and Qwen 27B; the other GGUF models take `q8` or `f16`, and Laguna and Inkling run `f16` only. The 4-bit grids are process-global, so they apply to every loaded model.
- **4-bit modes**: selected with `--kv-quant` (or per model in `/admin/load` via `kv_cache_quant`); internally they set the process-global `MBUFO_KV_Q4` / `MBUFO_KV_V4` grids. See [docs/KV-V4.md](docs/KV-V4.md).
- **K4 rotation (`MBUFO_KV_Q4_ROT=adaptive|1`, experimental)**: with a 4-bit key grid, a sign-flipped 32-point Hadamard rotation is applied to key blocks before quantization (`adaptive` rotates only blocks with peak/RMS above 3.5; `1` rotates all) and inverted on read, inside the WMMA prefill kernel. Rotated blocks are flagged by a negated block scale, so the cache layout is unchanged. The rotation helpers live once in `blocked_kv_codec.hpp` and are shared with NPU. Prefill with rotation matches plain K4 (Qwen4-35B-A3B UD-Q4_K_M: 3032 / 2987 / 2773 / 2709 tok/s at 2K / 8K / 32K / 64K against 2970 / 2936 / 2754 / 2695 without it; [EXPERIMENTS.md](docs/models/qwen4-35b-a3b/EXPERIMENTS.md)). A quality benefit on GPU has not been established: in a K-only CPU reference study (446 positions) rotation did not lower KL against unquantized keys, while next-token NLL favored full rotation within large error bars.
- **NPU LLM / VLM support (`MBUFO_NPU_KV_CACHE_FORMAT`)**: NPU language/vision decoders reuse the same `blocked_kv_codec.hpp` layouts (`f32` default for exact cross-model parity; opt-in `q8` / `q8_rot` / `k8v4` / `k8v4_rot` / `q4` / `q4_rot` with adaptive Hadamard+sign rotation, peak/RMS > 3.5). Prefix snapshots (`.mnps`) compress on all NPU LLM/VLM models (`Qwen3.5-2B/4B`, `LFM3-VL-2B`, etc.); non-fused CPU-attention models (e.g., `LFM3-VL-2B`) also run directly on the compressed cache via fused AVX-512 attention (pre-rotated Q + dual-accumulator V, zero per-token inverse FWHT), while fused `.xclbin` models skip duplicate runtime encoding and keep device KV BOs in sync. On `.102` Krackan (`LFM3-VL-2B`): `q4_rot` cuts total `.mnps` size **5.36×** and `full_prefix` latency **28%** (`60.7 s → 43.9 s`) with `IDENTICAL` output; `k8v4_rot` cuts size **4.07×** and latency **27%**. See [docs/NEW_NPU_ENGINE_GUIDE.md](docs/NEW_NPU_ENGINE_GUIDE.md).

### Weight Precision Implementations

- **ROCmFP4 / ROCmFP4-FAST**: 4.25 bpw single-scale FAST down experts decode through fp16 WMMA matrix cores, enabling MoE prefill on matrix hardware rather than generic fallback kernels. On gfx1151, FAST models match or exceed baseline prefill with improved decode speed.
- **MXFP4**: Native MXFP4 routed GEMM for GPT-OSS 20B / 120B with fused decode MoE / QKV / projection kernels; 120B supports zero-copy streaming uploads.
- **Q4_K**: UD-Q4_K_XL serves as the reference build for 27B and Flash-Next; bge-m3 includes a dedicated Q4_K_M loader.
- **W8A8**: Host-side 16-split varlen GEMM supporting Glimmer and Flash-Next prefill.

### Attention Kernel Accelerations

- **int8 WMMA Direct Prefill**: Single-session causal prefill reads blocked int8 KV directly without staging through F16 dequantization, delivering a **+30%** speedup (1085 → 1408 tok/s at 14K context).
- **Split-K Flash-Decoding**: Fused GEMV, fused Norm / Residual / Epilogue kernels, and device-side argmax.
- **Wide Prefill Coverage**: Applies fused projections and matrix core processing to all prefill batches exceeding vector width.

### Performance vs llama.cpp (gfx1151)

Same weights, greedy decoding, release builds, re-measured on one Strix Halo node against llama.cpp `5d9e5ac30` (Qwen4-35B-A3B rows: `4066b9d40`, the newer build that supports that model). MBufo is measured through its HTTP server, so its numbers include tokenization and request overhead; llama.cpp through `llama-bench` / `llama-server` at its best batch size. Prefill is a cold prompt of about 2K tokens; decode is generation at about 2K tokens of context. Speculative decoding is off. MBufo runs at its default blocked-Q8 KV cache, llama.cpp at F16 (the Benchmarks section below uses F16). Positive values mean MBufo is faster.

| Model (weights) | Prefill tok/s: MBufo / llama.cpp | Delta | Decode tok/s: MBufo / llama.cpp | Delta |
| --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B** (UD-Q4_K_XL) | 2999 / 1064 | **+182%** | 61.0 / 41.0 | +49% |
| **Qwen4-35B-A3B** (UD-Q4_K_M) | 3054 / 1088 | **+181%** | 61.1 / 40.6 | +51% |
| **Muse Glimmer 1.5 30B** (UD-Q4_K_XL) | 516 / 398 | **+30%** | 12.6 / 13.2 | -5% |
| **Muse Glimmer 1.5 30B** (UD-Q4_K_XL, DFlash2, thinking on) | 520 / 423 | **+23%** | 148 / 139 | +6% |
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

Notes:
- The DeepSeek V4 reference is the `deepseek4` support of this llama.cpp build, run at its default batch size of 512; the ds4 reference project was not available for this run.
- llama.cpp batch sizes: Gemma 4 and Glimmer at 2048, Qwen3.6 at 1024 (a 2048 run froze the test machine, so its best case may be higher), GPT-OSS through `llama-server` at 8192.
- bge-m3 accepts inputs up to its native 8192 tokens. Input lengths are bucketed to a small set of shapes (about 12% steps) with exact key masking, so requests of different lengths share tuned GEMM plans; tuned picks are cached on disk (`MBUFO_TUNE_CACHE`, default `~/.cache/mbufo/bge_tune_v1.txt`), and the first request of a new shape still pays its one-time tuning.
- Qwen3-Reranker: MBufo applies the prompt template the model requires (about 27% more tokens per document) and prefills the shared system / instruction / query framing once per request instead of once per document (identical scores). The `/rerank` of this llama.cpp build does not, and on a test set of 8 relevant and 40 unrelated documents it put none of the relevant ones in its top 8, while MBufo ranked all 8 first.

- Inkling-2-Mini (UD-Q4_K_M, h6, speculative decoding off, MBufo through its HTTP server): prefill 1,325 tok/s at 2K tokens and 1,053 tok/s at 23K tokens; decode 31.6 tok/s at 2K context. This llama.cpp build cannot load the model's looped architecture, so there is no llama.cpp reference.

- Qwen4-35B-A3B (`UD-Q4_K_M`, F16 KV, HTTP, idle GPU, greedy, 128 tokens, llama.cpp `4066b9d40`): prefill **3,090 / 1,088 tok/s** at 2K and **2,900 / 691 tok/s** at 62K (MBufo / llama.cpp). Decode with speculative decoding off: **62.0 / 40.6 tok/s** at 2K and **60.3 / 30.9 tok/s** at 62K. With DFlash2 speculative decoding, `UD-Q4_K_XL` reaches **116.8 tok/s** on greedy code and `UD-Q4_K_M` reaches **218.5 tok/s** on repetitive text (see [the benchmark page](docs/models/qwen4-35b-a3b/BENCHMARKS.md) for full F16 KV ladders and acceptance).

- EmbeddingGemma 2 (BF16, text path; `tools/convert/embeddinggemma2_to_gguf.py`) is not supported by llama.cpp, so there is no llama.cpp reference. MBufo's vectors match an independent PyTorch implementation (cosine 1.000000 on six texts of 4 to 908 tokens). Through the HTTP server a request takes about 10 ms for 15 to 23 tokens and 76 ms for 908 tokens (11.9K tok/s); the PyTorch implementation on this node's 32 CPU threads (FP32) needs 24.7 ms for 13 tokens and 364 ms for 908 tokens, because PyTorch with ROCm does not run on this machine.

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

## Benchmarks (gfx1151 Strix Halo)

Benchmark overview and per-model cards: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

Conditions (re-measured for this release, through the HTTP server): cold KV (unique prompt per request), `think` disabled, F16 KV, one session (`-j 1`), context 262,144. Speculative engines: 27B and Qwen4-35B use DFlash2, Flash-Next uses MTP. Prefill is the server-reported prompt rate; decode is the median of three runs of a 128 to 256-token completion, so it moves with draft acceptance.

### Prefill (tok/s, higher is better)

| Context Size | 27B Q4_K_XL | 27B FP4-FAST | Flash-Next ROCmFP4 | Flash-Next Q4_K_XL | Qwen4-35B Q4_K_XL | Qwen4-35B Q4_K_M | Mistral 5 Nano MXFP4_MOE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **2K** | 533 | 534 | 1733 | 1719 | 3050.8 | **3074.0** | 2040 |
| **8K** | 551 | 515 | 1708 | 1678 | **3082.4** | 3066.7 | 1982 |
| **32K** | 525 | 512 | 1679 | 1672 | **2949.8** | 2936.6 | 2012 |
| **64K** | 467 | 479 | 1643 | 1637 | **2848.3** | 2847.3 | 2147 |
| **128K** | 382 | 392 | 1585 | 1587 | **2734.6** | 2732.4 | 2079 |
| **250K** | — | — | 1512 | 1518 | 2598.2 | **2598.9** | 1957 |


### Decode (tok/s; speculative enabled where the model has a draft: 27B and Qwen4-35B use DFlash2, Flash-Next uses MTP)

| Scenario | 27B Q4_K_XL | 27B FP4-FAST | Flash-Next ROCmFP4 | Flash-Next Q4_K_XL | Qwen4-35B Q4_K_XL | Qwen4-35B Q4_K_M | Mistral 5 Nano MXFP4_MOE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prose generation (temp 0.4) | 24.6 | 22.5 | 54.4 | 52.1 | **87.1** | 81.0 | 37.0* |
| Fibonacci generation (temp 0.4) | 41.5 | 41.9 | 59.2 | 56.0 | 102.5 | **105.0** | 37.0* |
| JSON constraints (temp 0) | 43.8 | 44.3 | 63.6 | 64.2 | 105.7 | **110.0** | 78.5 |
| Greedy code /128 (temp 0) | 44.2 | 37.9 | 50.6 | 52.7 | **116.8** | 103.8 | 72.9 |
| Repetitive text /256 (temp 0) | 55.7 | 52.5 | 78.0 | 81.7 | 69.1 | **218.5** | 67.3 |

Mistral 5 Nano (MXFP4_MOE, MTP on, `-c 262144`, re-measured 2026-12-22 on an idle machine): prefill flat at ~2.0K tok/s from 2K to 246K; decode via `v2fast_bench.py --phase decode` (256 tokens). *Prose/fibonacci at temp 0.4 run at plain speed — the draft disengages above temp 0 (37.0 tok/s); the temp-0 rows roughly double with MTP (plain decode: 38 tok/s).

Note: Both `Qwen4-35B-A3B` `UD-Q4_K_M` (recommended) and `UD-Q4_K_XL` pass `tool_ladder.py` (`0..32K`) **18/18**.

### Agentic Suite (agent_bench_v2 sandboxed tasks)

_Not re-run for this release: this table comes from an earlier build._

| Test Metric | 27B Q4_K_XL | 27B FP4-FAST | Flash-Next ROCmFP4 | Flash-Next Q4_K_XL |
|---|---:|---:|---:|---:|
| Tasks passed | **8/8** | 7/8 | 7/8 | 7/8 |
| Critical faults | **0** | **0** | **0** | **0** |
| Generation TPS range | 9.1–31.1 | 9.3–21.5 | 16.7–56.6 | 16.8–55.1 |

### Recommended Configurations

- **Qwen 3.8 27B**: **UD-Q4_K_XL** is the reference build; the two builds decode within about 15% of each other in the measurements above.
- **Qwen 3.8 Flash-Next**: **ROCmFP4** decodes as fast as Q4_K_XL (prose 54.4, fibonacci 59.2 tok/s) and fits in ~94 GB (saving ~17 GB over Q4_K_XL).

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
