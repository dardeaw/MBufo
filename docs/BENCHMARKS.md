# MBufo Benchmarks

Per-model measurements, FLM / llama.cpp comparisons, and correctness checks live under `docs/models/<model>/BENCHMARKS.md`. Models are split by their primary execution backend: **GPU (HIP, `gfx1151` Strix Halo)** first, then **NPU (+ CPU heterogeneous, XDNA2)**.

> **Upstream note**: Pre-fork Nix build instructions and duplicated claims (`docs/PUBLIC_CLAIMS.md`) have been removed. NPU-primary models (`qwen3-asr`, `qwen3-tts`) now report MBufo XDNA2 NPU results rather than pre-fork 2026-09 GPU numbers. Pre-fork GPU baselines still retained under GPU models are explicitly dated. Optimization playbook: [NPU_HETEROGENEOUS_PLAYBOOK.md](NPU_HETEROGENEOUS_PLAYBOOK.md).

## 1. GPU (HIP, `gfx1151` Strix Halo)

### Large LLMs & Multimodal Generation

| Model | Baseline / Date | Reference | Status / Details |
| --- | --- | --- | --- |
| Mistral 5 Nano (95B-A7B Preview) | MBufo Dec 2026 (`MXFP4_MOE`, `UD-Q4_K_XL`, AR + MTP) | N/A (llama.cpp has no `nemochonk` architecture) | `verify_suite.py` ladder 9/9; prefill 1,957-2,147 tok/s flat from 2K to 246K (v2fast_bench, 2026-12-22), MTP decode 67-78 tok/s (temp-0 scenarios), multi-stream C8 115 tok/s aggregate; UD-Q4_K_XL cells pending — [BENCHMARKS](models/mistral-5-nano/BENCHMARKS.md) |
| Muse Glimmer 1.5 (30B dense) | MBufo Dec 2026 (`UD-Q4_K_XL`, AR + DFlash2) | `llama.cpp 3f4c934` (HIP) | Parity vs llama.cpp greedy (2026-12-21 pass); 2026-12-25 re-measure (250K on 2026-12-24): prefill 550 tok/s @2K, 551 @32K, 361 @250K, DFlash2 decode 19-68 tok/s (prose to Fibonacci, temp 1.0; plain 12.8); ladder 9/9 (plain) / 6/6 (DFlash2) — [BENCHMARKS](models/muse-glimmer-1.5/BENCHMARKS.md) |
| Qwen4-35B-A3B | MBufo Dec 2026 (`MXFP4_MOE`, `UD-Q4_K_M/XL`) | `llama.cpp 4066b9d40` | AR/MTP + tool ladder 18/18 — [BENCHMARKS](models/qwen4-35b-a3b/BENCHMARKS.md) |
| Swift Qwen4-35B-A3B | MBufo Dec 2026 (`Q4_K_XL`, `Q8_0`, MTP) | — | Prefill 2,803 tok/s @2K, 2,274 @250K, decode 77-96 tok/s; tool ladder 12/12 (`Q4_K_XL`) — [BENCHMARKS](models/swift-qwen4-35b-a3b/BENCHMARKS.md) |
| Inkling-2-Mini | MBufo Dec 2026 (`UD-Q4_K_M`, AR + DFlash2) | N/A (unsupported by llama.cpp) | Parity + DFlash2; 2026-12-24 re-measure: prefill 1,974 tok/s @2K, 1,702 @32K, 1,001 @250K, decode 33-37 tok/s — [BENCHMARKS](models/inkling-2-mini/BENCHMARKS.md) |
| Gemma 4 26B-A4B | MBufo (`Q4_0`, AR + MTP) | `llama.cpp` | Tool ladder 15/15 (0–24k) — [BENCHMARKS](models/gemma-4-26b/BENCHMARKS.md) |
| Gemma 4 12B | MBufo Dec 2026 (`Q4_K_M`, 32K/1-session) | — | Load 16.8s, tool call PASS; 131K/2-session OOMs; vision unsupported in engine (mmproj on NAS, TODO) — [BENCHMARKS](models/gemma-4-12b/BENCHMARKS.md) |
| GPT-OSS 20B | MBufo Dec 2026 (harmony) | — | Tool matrix PASS, CLI multiturn PASS; post-tool loop fixed (`21ae2271a`), one temp-0 degenerate shape open — [BENCHMARKS](models/gpt-oss-20b/BENCHMARKS.md) |
| Laguna XS 2.1 | MBufo Dec 2026 | — | Tool matrix PASS — [BENCHMARKS](models/laguna-xs-2.1/BENCHMARKS.md) |
| Llama 3.1 8B | MBufo Dec 2026 | — | Tool matrix PASS after bare-JSON grammar fix — [BENCHMARKS](models/llama-3.1-8b/BENCHMARKS.md) |
| Qwen3.8 Flash-Next | Oct 2026 (pre-fork baseline, `UD-Q4_K_XL` + MTP) | `llama.cpp b11069 / 6fcaa16f` | [BENCHMARKS](models/qwen3.8-flash-next/BENCHMARKS.md) |
| Qwen3.8 27B | Oct 2026 (pre-fork baseline, Q4/Q8 + DFlash2) | `llama.cpp b11069` | [BENCHMARKS](models/qwen3.8-27b/BENCHMARKS.md) |
| DeepSeek V4 Flash | Sept 2026 (pre-fork baseline, `IQ2XXS` + DSpark) | `antirez/ds4 0aaea5a2` | [BENCHMARKS](models/deepseek-v4-flash/BENCHMARKS.md) |
| Qwen-Image-2.1 | Sept 2026 (2-step control; 40-step TODO) | — | [BENCHMARKS](models/qwen-image-2.1/BENCHMARKS.md) |
| MiniMax H3 | Sept 2026 (component traces; E2E TODO) | — | [BENCHMARKS](models/minimax-h3/BENCHMARKS.md) |

### Dual-Path GPU Numbers (cross-listed above)

- **Qwen3.5-4B (`Q4_K_M` GGUF, HIP, 2026-12-16)**: `pp512 2,715 tok/s` vs `llama.cpp 1,832` (**1.48x**), `tg128 61.5` vs `60.4` — [BENCHMARKS](models/qwen3.5-4b/BENCHMARKS.md)
- **LFM3-VL-2B (`Q8_0` GGUF, HIP, 2026-12-16)**: `pp512 4,808–5,159 tok/s`, `tg128 82.8–85.5 tok/s` — [BENCHMARKS](models/lfm3-vl-2b/BENCHMARKS.md)
- **Qwen3-Reranker 0.6B (`Q8_0` GGUF, HIP, 2026-12-15)**: 3 pairs `45.8 ms` (vs F16 `235.9 ms`) — [BENCHMARKS](models/qwen3-reranker/BENCHMARKS.md)

---

## 2. NPU (+ CPU Heterogeneous, XDNA2)

Primary Strix Halo `.55` measurements are from Phase 1–5 + shared-helper sweep (2026-12-20, `build/linux-npu` with `npu_host_bf16.hpp`, `HostQ8Mat`, `HostLmHead` Q8/Q4 VNNI, `FlashAttentionD64`, `PoolFor`), compared same-machine / same-session against **`FLM v1.0.16`** where supported. See also [WINDOWS_NPU_PORT.md](WINDOWS_NPU_PORT.md) and [MODEL_CATALOG.md](MODEL_CATALOG.md).

The FLM columns are from 2026-12-25: both servers at their defaults, the same requests over HTTP on one machine, in
the order MBufo, FLM, MBufo. Sampling is Qwen's recommendation for both (temperature 1.0, top-p 0.95, top-k 20). First
token includes the vision tower. FLM turns a 640 × 480 image into 300 tokens, MBufo into 200. FLM refuses requests
beyond its queue with HTTP 503; its rates count finished requests only.

### VLM / Multimodal

| Model | MBufo (`.55` warm) | FLM v1.0.16 | Correctness | Details |
| --- | --- | --- | --- | --- |
| Qwen3.5-2B (`qwen3.5-2b-npu`) | New image: first token **0.55 s** / TG **36.1 tok/s**; 4 clients **67 tok/s** in total | 1.04 s / 28.1 tok/s; 4 clients 23 tok/s (**1.9x / 1.28x / 2.9x**) | Invoice numbers read 3/3; chart PASS (`甲10/乙83/丙75/戊28`) | [BENCHMARKS](models/qwen3.5-4b/BENCHMARKS.md) |
| Qwen3.5-4B (`qwen3.5-4b-npu`) | New image: first token **1.04 s** / TG 15.6–16.2 tok/s; 4 clients **19 tok/s** in total | 1.24 s / **17.2 tok/s**; 4 clients 15.6 tok/s (first token 1.2x faster, **TG 6–9% slower**, 4 clients 1.23x) | Invoice numbers read 3/3; chart PASS | [BENCHMARKS](models/qwen3.5-4b/BENCHMARKS.md) |
| Qwen3.5-4B Opus-distilled | PP `595 ms` (`pt=218`) / TG **17.42 tok/s** (Q4 head) | N/A | Chart PASS (`戊/甲/丙`) | [BENCHMARKS](models/qwen3.5-4b/BENCHMARKS.md) |
| Qwen3-VL-2B (`qwen3-vl-2b-npu`) | PP **1,059.8 tok/s** (`468 ms`) / TG **31.17 tok/s**; Krackan 2026-12-25: first token 1.0 s, 4 clients 63 tok/s; `.55` 2026-12-25: first token 0.63 s, TG 35.8 tok/s | N/A | No garble (`戊28/乙83/甲10/丙75`); 50/50 smoke | [BENCHMARKS](models/qwen3-vl-2b/BENCHMARKS.md) |
| LFM3-VL-2B (`lfm3-vl-2b-npu`) | Host vision ~3.5 s / Q4NX `13.0 s` (`279+96` tok); Krackan 2026-12-25: first token 1.8 s, 4 clients 74 tok/s; `.55` 2026-12-25: first token 1.0 s, TG 59.5 tok/s | N/A | ✅ **Fixed** (`defer_win` → `all_fused` + `attn_min_k` guard); reads `A: 28, B: 83, C: 15` | [BENCHMARKS](models/lfm3-vl-2b/BENCHMARKS.md) |
| InternVL2.5-1B | Validated (unfused `qkv_bias`; Phase 5 timing pending); Krackan 2026-12-25: first token 1.0 s, TG 95 tok/s, 4 clients 203 tok/s; `.55` 2026-12-25: first token 0.52 s, TG 161 tok/s | N/A | 39/50 exact, count 15/15, MC 13/15 | [BENCHMARKS](models/internvl2.5-1b/BENCHMARKS.md) |
| GOT-OCR2 | Vision ~5.9 s / page, decode 27–31 ms/tok; Krackan 2026-12-25: first token 1.6 s, TG 83 tok/s; `.55` 2026-12-25: first token 0.77 s, TG 154 tok/s | N/A | 8/10 exact, CER 8.98% (ref 9.10%) | [BENCHMARKS](models/got-ocr2/BENCHMARKS.md) |

### Audio (ASR / TTS)

| Model | MBufo (`.55` warm) | FLM v1.0.16 | Correctness | Details |
| --- | --- | --- | --- | --- |
| Qwen3-ASR 1.7B | **1,176 ms** (`jfk.wav`; `head 76 ms`, RSS −891 MiB) | N/A | Verbatim JFK match | [BENCHMARKS](models/qwen3-asr/BENCHMARKS.md) |
| Whisper-V3-Turbo | **1,114–1,123 ms** warm / **1,117 ms** first request | 1,169 ms warm / 2,294 ms first (**1.04x / 2.05x**) | Same transcript; Win direct `2,498 ms`; native (no `flm`) | [BENCHMARKS](models/whisper-v3-turbo/BENCHMARKS.md) |
| Qwen3-TTS 12Hz 1.7B (Base) | **2.0 s for 4.1 s of speech** (**RTF 0.48**, 2026-12-25; 1.45 before) | N/A | Transcribed back word for word | [BENCHMARKS](models/qwen3-tts/BENCHMARKS.md) |

### Decision, Embedding, Reranker & Vision Encoders

| Model | MBufo (`.55` warm) | FLM v1.0.16 | Correctness | Details |
| --- | --- | --- | --- | --- |
| D3-Decide (`d3-lite`) | **66–74 ms** (`127 tok`); 16 clients **26 req/s** | 102 ms (**1.4–1.5x**); 16 clients 10 req/s, 24 of 64 requests refused | `P(yes)` 0.992–0.996 vs 0.994; Windows `maxpdiff ≤ 0.069` | [BENCHMARKS](models/d3-decide/BENCHMARKS.md) |
| EmbeddingGemma 2 | One text **21 ms**, 10 texts **161 ms**; 16 clients **69–75 req/s** | `embed-gemma:300m`: 168 ms, 1,729 ms (**8x / 10.7x**); 16 clients 6 req/s, 24 of 64 requests refused | PyTorch ref cos 1.000000 | [BENCHMARKS](models/embeddinggemma-2/BENCHMARKS.md) |
| BGE-M3 | **36 ms** (3 texts, `dim=1024`, 2026-12-25) | N/A | Smoke PASS (`.55` & Windows) | [BENCHMARKS](models/bge-m3/BENCHMARKS.md) |
| Qwen3-Embedding 0.6B | **48 ms** (3 texts, `dim=1024`, 2026-12-25) | N/A | Smoke PASS (`.55` & Windows) | [BENCHMARKS](models/qwen3-embedding/BENCHMARKS.md) |
| BGE-Reranker-v2-M3 | **51 ms** (3 docs, `/v1/reranking`, 2026-12-25; 144 ms before) | N/A | Right document first (0.9998) | [BENCHMARKS](models/bge-reranker-v2-m3/BENCHMARKS.md) |
| Qwen3-Reranker 0.6B | **54 ms** (3 docs, `/v1/reranking`, 2026-12-25; 271 ms before) | N/A | Right document first (0.997) | [BENCHMARKS](models/qwen3-reranker/BENCHMARKS.md) |
| PP-OCRv5 | ~2.7 s / page (host-dominated) | N/A | Cos 1.0; rec CER 1.63% (ref 1.49%) | [BENCHMARKS](models/ppocrv5/BENCHMARKS.md) |
| SigLIP (`base` / `so400m`) | 9.4 s / 80.9 s (100 images, NPU attn) | N/A | Recall identical, min cos ≥ 0.99975 | [BENCHMARKS](models/siglip/BENCHMARKS.md) |

### Image Generation (DiT on NPU + VAE on CPU)

| Model | MBufo (`.55` warm, 512×512 4s) | FLM v1.0.16 | Correctness | Details |
| --- | --- | --- | --- | --- |
| FLUX.2-klein-4B | **11.5 s** (2026-12-25; 23.59 s before) | N/A | PNG PASS (`.55` & Windows) | [BENCHMARKS](models/flux2-klein-4b/BENCHMARKS.md) |
| Z-Image-Turbo | **20.0 s** (default steps, 2026-12-25) | N/A | PNG PASS (`.55` & Windows) | [BENCHMARKS](models/z-image-turbo/BENCHMARKS.md) |
| MOSS-Image-SFT | 2,845.6 s (1024×1024, 50s Q8) | N/A | TE L0–30 cos ≥ 0.9993; DiT step-0 cos 0.9994 | [BENCHMARKS](models/moss-image/BENCHMARKS.md) |

### Phase 5 Heterogeneous Split Summary (`.55`)
- **LM Head → CPU Q8 VNNI `HostLmHead`**: beats `NpuLmHeadOp` by `+6.1 tok/s` on `qwen3.5-2b-npu` and eliminates `4B` `ERT_CMD_CHAIN` failure.
- **DiT VAE → CPU `PoolFor`**: beats NPU VAE by `1.89x` (`FLUX.2-klein-4B`) and `1.97x` (`Z-Image-Turbo`).
- **Prefill / Encoder GEMMs & Fused Decode Layers → NPU**.
- **Prefill Norms / Residuals / Pack → CPU `PoolFor` + AVX-512**.

---

## 3. Methodology

### Reporting rules
- **A model is listed here only with its own card**: every new model adds a row to the table of its backend section (newest first) and a `docs/models/<model>/BENCHMARKS.md` that records the engine and quant, the reference engine and build (or why none exists), correctness against that reference (greedy text parity, `tools/bench/verify_suite.py` results), and the single-stream table (prefill at 2K / 8K / 32K / 64K / 128K, decode for prose, Fibonacci, JSON, greedy code and repetitive text) plus the 4-client aggregate. Cells that were not measured are written as "—" and named as pending in the card.
- **Always separate execution path, mode, and cache state**: NPU fused vs fallback, AR vs speculative (MTP/DFlash2/DSpark), cold vs warm, and CPU thread count (`MBUFO_HOST_THREADS`).
- **Compare same machine, same session**: NPU models compare against **`FLM v1.0.16`**; GPU GGUF models compare against **`llama.cpp`** (or `antirez/ds4` for DeepSeek).
- **Correctness is mandatory alongside speed**: record transcript match (ASR/Whisper), chart read / token parity (VLM/OCR), probability delta (D3), cosine similarity / PSNR (embeddings/image), and valid playable WAV/PNG output. A numerical mismatch or device error is never a passing result.
- **Keep raw traces outside Git**: logs, captures, and generated media stay in ignored `artifacts/` or temp directories.

### Measurement tools
- **GPU LLM driver**: `tools/bench/model-bench.py` (writes per-table JSON under `docs/models/<model>/artifacts/` and renders `<!-- bench:<id> -->` sections).
- **Serving HTTP benchmark**: `tools/serving/mbufo-serving-bench.py` (supports `--endpoint-profile openai` for external servers).
- **Direct CLI**: `mbufo bench` measures the model path directly.
- **Quality method (matched-token, per position)**: feed teacher and candidate identical predetermined history and record KL divergence, NLL, top-1 agreement, and cosine similarity (see [TESTING.md](TESTING.md)).
- **Windows NPU smoke**: `tools/windows/smoke.ps1` validates health, LLM, Whisper, ASR, TTS, and Vision against `:8741`.
- **Kernel profiling**: `mbufo-kernel-bench` (GPU HIP) and `MBUFO_VISION_PROF=1` / `MBUFO_TTS_PROF=1` (NPU).

### DeepSeek V4 Flash note
DeepSeek's HTTP payload omits pp/tg durations; `model-bench.py` reads the pinned server's stage timers from its log. See [DS4 method](models/deepseek-v4-flash/QUALITY.md#benchmark-method).


## llama engine: concurrent cold prefill (Meta-Llama-3.1-8B-Instruct Q8_0), 2026-12-21

LlamaSession::PrefillBatch + LlamaTextRunner::PrefillChunks: concurrently admitted prompts whose canonical-grid piece completes in the same call run in one layer-synchronous pass (projections/FFN/norms on the concatenated rows, attention and KV per session). Total rows are capped at the prefill chunk (LLAMA_PREFILL_CHUNK, default 512).
Cold unique prompts, max_tokens=1, no rsync, tok/s over all prompt tokens (gb/pf2.py):
| case | before (one at a time) | after |
|---|---|---|
| 1 client x ~200 tokens | 780-860 | 790-970 (unchanged path) |
| 4 clients x ~230 tokens, default chunk 512 (2 prompts join per pass) | 890-990 | 1077-1120 |
| 4 clients x ~230 tokens, LLAMA_PREFILL_CHUNK=2048 (all 4 join) | - | 1337-1567 |
| 4 clients x ~1000-1500 tokens | 1384-1408 | 1401-1438 (compute bound, no gain) |
Greedy output of 4 distinct prompts (40 tokens) run concurrently equals the same prompts run one by one (4/4). Only short prompts gain; long prompts already fill the GEMMs. Note LLAMA_PREFILL_CHUNK also moves the canonical prefill grid, so it changes prompt arithmetic versus the default.


## gemma4 / gptoss: concurrent cold prefill not implemented, 2026-12-21

gemma-4-12b Q4_K_M, cold unique prompts, max_tokens=1, no rsync, tok/s over prompt tokens: 1 client x ~280 tokens 615-694; 4 clients x ~270 tokens 612-708 (serial, equal to a single stream); 1 client x ~1000 tokens 799-852; 4 clients x ~1000-1200 tokens 724-819. A single stream already runs near the compute ceiling (about 19 TFLOPs at 800 tok/s), so joining prompts could lift only the short case by an estimated 1.2x, while the engine needs per-prompt PLE, shared-KV layers and per-row RoPE split out of ForwardLayerPre. Not worth the change; not implemented.
gpt-oss-20b-UD-Q4_K_XL.gguf does not load in the gptoss engine ("unsupported source type for Q8 conversion: blk.5.attn_output.weight"), so no gptoss measurement or implementation was possible with the weights available (the 120b needs a copy of about 60 GB).


## Scheduler: prefill step size while only prefills wait, 2026-12-21

When no decoder is runnable and peers wait, the step is max(--prefill-chunk, 2048) rows (env MBUFO_PEER_PREFILL_TOKENS) instead of --prefill-chunk (512). With a decoder runnable it stays --prefill-chunk. Mistral 5 Nano 4 concurrent ~1K prompts: 1351-1440 -> 1679-1829 tok/s (single stream 1640-1805). Muse Glimmer 1.5 30B: single 544-549, 4 concurrent ~1K prompts 519-550 (no regression; short prompts keep the multi-prefill gain).


## gptoss: concurrent cold prefill wired (PrefillChunks), 2026-12-21

GptOssSession::PrefillBatch + GptOssTextRunner::PrefillChunks (gpt-oss-20b Q4_K_M from unsloth; the UD-Q4_K_XL file does not load in this engine). Lanes compute whole prefill pieces exactly like Prefill/Extend (from the retained length to the end of its block, one piece per pass) and run one session after another inside the call, since there is no cross-session GEMM stack yet; the interface is wired for a later one. Cold unique prompts, max_tokens=1, tok/s over prompt tokens:
| case | single | 4 clients |
|---|---|---|
| ~1000-1300 tokens each | 2204-2274 | 2258-2319 |
| ~250-330 tokens each | 1843-2354 | 1992-2348 |
First-token top-5 logprobs of 4 concurrent distinct ~700-token prompts versus the same prompts one by one: merged lanes identical (difference 0.0 on lanes 1-3, both repetitions). Lane 0 (the request that starts alone and is not merged) differs by 5e-08 / 0.22 on an alternative token with or without the merge: concurrency changes gptoss numerics for that lane independent of this change (open). Three earlier attempts differed: resuming at the block start instead of the retained length (different partition), and interleaving layers of two prefill sessions (shared per-model state); both are fixed in the final code.


## PrefillChunks wired for gemma4, laguna, inkling, lfm3 (per-lane Prefill in one call), 2026-12-21

`TextModelRunner::PrefillLanesViaPrefill` (opt-in; `MBUFO_NO_LANE_PREFILL=1` turns it off; `MBUFO_MIXED_TRACE=1` prints `[multiprefill-via-prefill] lanes=N`). Every eligible lane runs the engine's own Prefill inside one call, so the arithmetic is the single-session arithmetic and the interface is ready for a real cross-session pass. Cold unique prompts, max_tokens=1, tok/s over prompt tokens, 1 client vs 4 clients (~1000-1500 tokens each):
| engine (model) | single | 4 clients | check |
|---|---|---|---|
| gemma4 (12B Q4_K_M) | 680-824 | 635-811 (short 674-688) | first-token top-5 logprobs identical 4/4 |
| laguna (XS 2.1 Q4_K_M) | 1319-1504 | 1366-1451 (short 891-1076) | first-token top-5 logprobs identical 4/4 |
| inkling (2-Mini UD-Q4_K_XL) | 1082-1173 | 1093-1150 (short 775-909) | no logprobs; first 40 tokens differ for 1-2 of 4 lanes between ANY two cold runs, sequential vs sequential on fresh servers included (see below), so the merge adds nothing |
| lfm3 (VL-2B Q8_0, --kv-quant f16) | 6057-6437 | 6217-6377 (short 4852-5011) | first 40 tokens identical 4/4 |
lfm3 prompts longer than ~2300 tokens used to drop to 180-570 tok/s with or without the merge: see the lfm3 extension fix below. Not wired (could not be tested without risking memory): deepseek41 (IQ2 shards about 95 GB), deepseek (v4 flash, no local weights), flash_next (127 GB). The first gemma4 attempt stalled while another process held GPU queues; rerun clean.

## lfm3: prompts that are split now prefill at full speed, 2026-12-21

Cause: the prompt cache stops a prefill at the shared-prefix boundary, so a prompt of >~2300 tokens arrives as two spans. `Session::Sync` ran the second span (an extension) one token at a time at decode speed (~11 ms/token) because the conv prefill kernel could not read the rolling conv state. Fix: `GatedConvPrefill` takes `has_history`, reads positions before the span from the state, and the state save keeps old rows for short spans; the extension is one pass.
Cold prompts, 1 client: 3044 tokens 8.2 s -> 0.51 s; 2317-3948 tokens now 5755-6017 tok/s (were 184-569). 4 clients x ~1100 words (7-11K tokens): 6000-6113 tok/s every run (were 379-1689 merge on, 698-3287 off). Check: whole prompt (shared-prefix cache off) vs split prompt, 3 prompts of 2023-2689 tokens: first-token logprob and top-5 identical (0.0), 40-token text identical.

## inkling: cold output is not repeatable between runs (open, not caused by the merge), 2026-12-21

4 fixed ~700-word prompts, temperature 0, 40 tokens, fresh server per run: sequential vs sequential differs in 1 of 4 prompts; sequential vs concurrent differs in 1-3 of 4; concurrent vs concurrent differs in 4 of 4. Repeats on one server (prompt cache hits) are identical 4/4. So the engine's cold prefill/decode result varies run to run (not concurrency, not the lane merge: merge off behaves the same). Root cause not found; inkling returns no logprobs, so the first differing step is not located yet.

## Glimmer regression after the scheduler / runner changes, 2026-12-21

`tools/bench/verify_suite.py --url` against a Glimmer 30B server (context 16384): plain `--suites semantic,tools_noop,tool_ladder --tool-lengths 0,2048,8192` 9/9 pass; `--speculative dflash2` (dflash-Q4_K_M draft) `--tool-lengths 0,2048` 6/6 pass.

## Glimmer: speculative decoding on by default, 2026-12-21

`src/cli/serve/companion_defaults.hpp` (`CompanionDefaultsFor`, keyed by GGUF architecture, golden test `companion_defaults_test`) picks the companion draft when the caller names none; `serve llm --model` and `/admin/load` both use it. Muse Glimmer 1.5 30B UD-Q4_K_XL started with no speculative flag: log shows `speculative=dflash2`; greedy, 300 new tokens, single stream, code prompt: 37.9 / 37.8 tok/s (900 draft tokens, 207 accepted per request) vs 12.2 tok/s plain decode.

## Mistral 5 Nano: MTP on by default, cache works with MTP, 2026-12-21

`companion_defaults.hpp` also picks `mtp-*.gguf` (beside the quant folder) for the `nemochonk` architecture. MTP mode previously could not load (the runner implements `ISnapshotCapable` but switched snapshot support off under MTP, which the descriptor check rejects); snapshot, fork and prefix reuse are now advertised in both modes. UD-Q4_K_XL started with no speculative flag: `speculative=mtp`; greedy, 120 new tokens, ~1000-token prompt: 74.1 tok/s (115 draft tokens, 72 accepted) vs ~38 plain. The identical second request hits the cache (1001 cached tokens, 0 prefilled) with identical output and identical draft counts (115/72). A request that only shares a system prompt with an earlier one missed (the shared-prefix snapshot is taken at the divergence, the next request reuses it).

## Standard benchmark scripts

Two standard harnesses produce the numbers in this document. Quote them, not fixture guesses:

- **`tools/bench/v2fast_bench.py` — single-stream PP/TG.** Cold prefill ladder 2048→250000 tokens (context 262144, unique-nonce filler so no prefix reuse) + five decode scenarios (prose/fib/json/code/repeat); reads server-side `prompt_tokens_per_second` / `completion_tokens_per_second`.
  ```bash
  python3 tools/bench/v2fast_bench.py --url http://127.0.0.1:8741/v1/chat/completions \
      --model <served-model-name> --out bench-out --phase all
  ```
- **`tools/bench/serving_bench.py` — multi-stream throughput + fairness/ITL.** Two modes:
  - `throughput`: concurrency sweep (aggregate tok/s + per-request TTFT/ITL distributions) via `tools/mbufo/serving_bench.py`.
  - `fairness`: S1 anti-starvation probe — short-request TTFT and resident-decoder inter-token latency (ITL median/max) while a long prefill runs; reports degradation ratios.
  ```bash
  python3 tools/bench/serving_bench.py throughput --base-url http://127.0.0.1:8741 --model <served-model-name> ...
  python3 tools/bench/serving_bench.py fairness --url http://127.0.0.1:8741 --model <served-model-name>
  ```
- `tools/bench/verify_suite.py` — correctness suites only (numeric prefill validation, semantic, tools_noop, tool ladder). Speed measurement moved to the two harnesses above.
- `tools/bench/model-bench.py` — renders the per-model tables under `docs/models/<model>/BENCHMARKS.md` from artifacts (depth sweeps, multi-user, loading, memory); its multi-user tables run on the serving_bench engine.
