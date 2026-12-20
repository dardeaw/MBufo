# MBufo Model Catalog & Supported Quantization Formats

> **English** · [繁體中文版](MODEL_CATALOG.zh-Hant.md) · [简体中文版](MODEL_CATALOG.zh-CN.md)  
> Back to [README](../README.md) · See also: [Setup, `/admin` & MCP Guide](SETUP_AND_MCP.md) · [Agent Clients](AGENT_CLIENTS.md) · [Benchmarks](BENCHMARKS.md) · [NPU Playbook](NPU_HETEROGENEOUS_PLAYBOOK.md)

A single MBufo HTTP port routes across **34 `model_mapping.json` entries** (`27` GGUF, `28` `gpu_hip`-capable, `11` `npu`-capable) plus the **10 in-process NPU vision/OCR/image safetensors cards** listed below.

Routing is strictly **artifact-driven** (`gpu_hip` / `npu` / `npu_sidecar`); see [QUANT_FORMATS.md](QUANT_FORMATS.md) for loader rules.

---

## 1. GPU (HIP) — GGUF & Safetensors Model Families

| Model | Parameters | Speculative Draft | Backend / Format | Highlights |
| --- | --- | --- | --- | --- |
| **Qwen3.8 Flash-Next** (Primary) | 125B-A6B MoE | MTP | `gpu_hip` GGUF | ROCmFP4-FAST / UD-Q4_K_XL, Blocked-Q8 KV |
| **Qwen4 35B-A3B** (experimental) | 35B-A3B MoE | MTP / DFlash2 | `gpu_hip` GGUF | `qwen4exp`, UD-Q4_K_M (rec.) / MXFP4_MOE / Q8_0 / UD-Q4_K_XL + BF16 Vision |
| **Qwen3.8 27B** | 27B Dense | DFlash2 (inc. Q8) | `gpu_hip` GGUF | Dense + MoE paths; UD-Q4_K_XL recommended |
| **Gemma 4 26B-A4B** | 26B-A4B MoE | MTP (F16 mirror) | `gpu_hip` GGUF | Native tool use, SWA shared Q8 layers |
| **Gemma 4 E4B / E2B** | 4B / 2B effective | — | `gpu_hip` GGUF | Q4_0 QAT; PLE (Q6_K gather), shared-KV, 8 heads × d256/d512 |
| **Gemma 4 12B** | 12B Dense | — | `gpu_hip` GGUF | K-quant preconversion & WMMA Q8 prefill |
| **Qwen3.5-35B-A3B** | 35B-A3B MoE | — | `gpu_hip` GGUF | `qwen35moe` pipeline support |
| **Qwen3.6-35B-A3B** | 35B-A3B MoE | — | `gpu_hip` GGUF | Q6_K→Q8_0 loading, Split-K decode MoE |
| **Ornith-1.5-35B-A3B** | 35B-A3B MoE | — | `gpu_hip` GGUF | `qwen35moe` hybrid + BF16 vision (`width=2048`) |
| **Tiel-Coder / Cyber-Tiel-Coder-35B-A3B** | 35B-A3B MoE | MTP | `gpu_hip` GGUF | `qwen35moe` coding/CTF fine-tunes (`-GGUF-MTP`) |
| **GPT-OSS 20B / 120B** | 20B / 117B MoE | — | `gpu_hip` GGUF | Native MXFP4 GEMM; zero-copy streaming for 120B |
| **Muse Glimmer 30B** | 30B | DFlash2 | `gpu_hip` GGUF | ATEM tool calling, W8A8 / Q8_0 |
| **NemoChonk-Nano 95B-A7B (Mistral 5 Nano)** | 95B-A7B MoE | MTP | `gpu_hip` GGUF | Hybrid GDN + MQA/indexer, 512 experts / top-10, Mistral v15 tool calls; MXFP4_MOE and UD-Q4_K_XL |
| **Llama-3.1-8B** | 8B Dense | — | `gpu_hip` GGUF | Standard dense GQA |
| **DeepSeek V4 / V4.1 Flash** | MoE | DSpark | `gpu_hip` GGUF | MLA decode, IQ2/Q2/Q8 / UD-IQ2_XXS + Engram |
| **Qwen3.5 Dense (0.8B / 2B / 4B / 9B)** | 0.8–9B Dense | — | `gpu_hip` GGUF | Hybrid GDN/attn (`qwen35`); 4B also has NPU safetensors vision card |
| **LFM3-VL-2B (GGUF)** | 2B | — | `gpu_hip` GGUF + `mmproj` | Q8_0 ~4,808–5,159 pp / ~82.8–85.5 tg tok/s |
| **Inkling-2-Mini** | 26B-A5.4B Loop-MoE | DSpark / DFlash2 | `gpu_hip` GGUF | 3× looped core + `mmproj-BF16` Vision |
| **Laguna 2.1 (XS / S)** | 33B-A3B / 118B-A8B MoE | — | `gpu_hip` GGUF | Hybrid 1:3 Global (YaRN) / SWA-512 RoPE |
| **Qwen3-Embedding-0.6B / bge-m3 / EmbeddingGemma 2** | 0.3–0.6B | — | `gpu_hip` GGUF (also NPU) | Dual-capable GGUF encoders |
| **bge-reranker-v2-m3 / Qwen3-Reranker-0.6B** | Cross-Encoder | — | `gpu_hip` GGUF (also NPU) | Dual-capable GGUF rerankers (`/v1/reranking`) |
| **YuE2-3B** | 3B MoT | — | `gpu_hip` safetensors | Music generation (`/v1/audio/generations`) |
| **Qwen-Image-2.1** | DiT | — | `gpu_hip` safetensors | Generation & editing, Qwen3-VL TE, RGBA VAE |
| **MiniMax H3** | 50L DiT | — | `gpu_hip` safetensors | VisualVAE / AudioVAE, MP4 composition |

---

## 2. ⚡ NPU (+ CPU Heterogeneous, XDNA2)

All entries below run **natively in-process** (or via MBufo's own `serve <modality>` child process — **FLM sidecars for Whisper and D3 have been removed**). Default host LM-head quantization uses shared `HostLmHead` (`npu_host_lm_head.hpp`, AVX-512 VNNI); `MBUFO_NPU_Q4_HEAD=1` enables `G=64` Q4 VNNI for Qwen3.5.

| Model | Params | Weights / Quant (NPU + CPU) | HTTP Route | Status |
| --- | --- | --- | --- | --- |
| **Qwen3.5-2B** | 2B hybrid | Safetensors; **Q4NX** fused hybrid + CPU `HostLmHead` Q8/Q4 | `POST /v1/vision` | ✅ **PP +11.0% / TG +40.1% vs FLM v1.0.16** (`39.73 tok/s`) |
| **Qwen3.5-4B** | 4B hybrid | Safetensors; **Q4NX** fused hybrid + CPU `HostLmHead` Q8/Q4 | `POST /v1/vision` | ✅ **TG 17.39 tok/s (beats FLM `17.24`)**; Win 6-BO verified |
| **Qwen3.5-4B Opus-Distilled v2** | 4B hybrid | Stock vision bundle + distilled LM; **Q4NX** fused + CPU `HostLmHead` Q8/Q4 | `POST /v1/vision` | ✅ **TG 17.42 tok/s** (PP `595 ms`, chart PASS) |
| **Qwen3-VL-2B** | ViT + 2B LM | Graph runner + **Q4NX** fused `qwen3_2b` + CPU `HostLmHead` Q8 | `POST /v1/vision` | ✅ **TG 31.17 tok/s**, no garble (`50/50` smoke) |
| **LFM3-VL-2B** | ViT + 2B LM | Host FP32 vision + NPU **Q4NX** fallback (not fused) | `POST /v1/vision` | ✅ **Fixed** (`all_fused` `defer_win` + `attn_min_k` guard); chart PASS |
| **InternVL2.5-1B** | 0.3B ViT + 0.5B LM | Graph runner + NPU **Q8** (`qkv_bias=true`, not fused) | `POST /v1/vision` | ✅ Validated (`39/50` exact, count `15/15`) |
| **GOT-OCR2** | SAM ViT + 0.5B LM | Graph runner + NPU **Q8** (`qkv_bias=true`, not fused) | `POST /v1/ocr` | ✅ Validated (CER `8.98%` vs ref `9.10%`) |
| **Whisper-V3-Turbo** | 0.8B | Native `mbufo serve whisper`; **Q8** enc + **`d=64` Flash** + fused `QKV` + CPU **`HostQ8Mat` VNNI** dec | `POST /v1/audio/transcriptions` | ✅ **Cold 1.93x faster / warm tied vs FLM v1.0.16** (`1,128 ms`) |
| **Qwen3-ASR 1.7B** | 1.7B | Safetensors; NPU **Q8** enc/dec + CPU **`HostLmHead` Q8** | `POST /v1/audio/transcriptions` | ✅ **`1,176 ms`** warm (`head 76 ms`, RSS `−891 MiB`) |
| **Qwen3-TTS 12Hz 1.7B** | 1.7B | Safetensors; NPU **Q8** + CPU `PoolFor` vocoder/cache | `POST /v1/audio/speech` | ✅ **`15.47 s`** warm 128f (RTF `1.45x`, `prompt+spk 9 ms`) |
| **D3-Decide (`lite` / `nano` / `mini` / `turbo` / `ultra`)** | 0.8B–large | Native `mbufo serve d3` (no FLM); group-wise g128 `HostLmHead` readout | `POST /v1/systemone` | ✅ **`100.2 ms`** vs FLM `98.9 ms` (`prob diff 0.00026`) |
| **EmbeddingGemma 2** | ~0.3B | GGUF / NPU (`bf16` / `q8` / `q4` selectable) | `POST /v1/embeddings` | ✅ **`75.7 ms`** vs FLM **`170.7 ms` (2.25x faster)** |
| **bge-m3** | 0.6B XLM-R | GGUF / NPU **Q8** | `POST /v1/embeddings` | ✅ **`59.9 ms`** warm (`dim=1024`) |
| **Qwen3-Embedding 0.6B** | 0.6B | GGUF / NPU **Q8** | `POST /v1/embeddings` | ✅ **`77.0 ms`** warm (`dim=1024`) |
| **bge-reranker-v2-m3** | Cross-Encoder | GGUF / NPU **Q8** | `POST /v1/reranking` | ✅ **`144.0 ms`** warm (3 docs) |
| **Qwen3-Reranker 0.6B** | 0.6B | GGUF / NPU **Q8** (`F32/F16/BF16/Q8_0`) | `POST /v1/reranking` | ✅ **`271.3 ms`** warm (3 docs) |
| **PP-OCRv5** | det + rec | Paddle graph runner (host conv/matmul, NPU attn ≥600 tok) | `POST /v1/ocr` | ✅ Validated (rec CER `1.63%`, ~`2.7 s`/page) |
| **SigLIP (`base` / `so400m`)** | Vision tower | Paddle graph runner + NPU flash attn | `POST /v1/embeddings` | ✅ Validated (`9.4 s` / `80.9 s` per 100 images) |
| **FLUX.2-klein-4B** | 4B DiT | Diffusers safetensors; NPU **Q8** DiT/TE + **CPU `PoolFor` VAE** | `POST /v1/images/generations` | ✅ **`23.59 s`** warm (CPU VAE **1.89x** faster than NPU) |
| **Z-Image-Turbo** | DiT | Diffusers safetensors; NPU **Q8** DiT/TE + **CPU `PoolFor` VAE** | `POST /v1/images/generations` | ✅ **`34.99 s`** warm (CPU VAE **1.97x** faster than NPU) |
| **MOSS-Image-SFT** | 42L DiT + Qwen3.5 TE | Safetensors; NPU **Q8** default (`MBUFO_MOSS_QUANT=q4`) + CPU VAE | `POST /v1/images/generations`, `/v1/images/jobs` | ✅ Validated (`1024²` 50s `2,845.6 s`, cos ≥ `0.9993`) |

> Note: `qwen3-asr-1.7b`, `qwen3-tts-12hz-1.7b`, `flux2-klein-4b`, `z-image-turbo`, and `whisper-v3-turbo` are **NPU-only** (`supported_backends: ["npu"]`) in `model_mapping.json`; legacy GPU sidecars were removed.

Per-model tuning and benchmark folders: [docs/models/README.md](models/README.md) · [docs/BENCHMARKS.md](BENCHMARKS.md).

---

## 3. Supported Quantization Formats

### GPU (HIP) GGUF Engines

| Engine | Dense / attention weights | Routed experts |
| --- | --- | --- |
| **Qwen 27B / Qwen3.5-3.6 MoE** | Q8_0, Q4_K, Q5_K, Q6_K, Q3_K, IQ4_NL, IQ4_XS, IQ3_S, ROCmFP4, ROCmFP4_FAST, BF16 / F32 | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, MXFP4, ROCmFP4, ROCmFP4_FAST |
| **Qwen3.8 Flash-Next / Qwen4-35B-A3B** | Native: Q8_0, Q6_K, ROCmFP4 / FAST, MXFP4, F16 / BF16 / F32 (others→Q8_0) | Q4_K, Q5_K, Q6_K, Q5_1, Q8_0, Q4_0, Q3_K, Q2_K, IQ4_XS (qwen4exp), ROCmFP4_FAST, MXFP4 |
| **Gemma 4 (26B-A4B, E4B, E2B, 12B)** | Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, F16 / BF16 / F32 | same (Q4_0 fast MoE path) |
| **GPT-OSS 20B / 120B** | Q8_0, Q5_0, Q4_K, F16 / BF16 / F32 | MXFP4 (native), Q4_0, Q8_0, Q5_1 |
| **Muse Glimmer, Llama-3.1** | Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, F16 / BF16 / F32 | — |
| **NemoChonk (Mistral 5 Nano)** | MXFP4_MOE, UD-Q4_K_XL (Q8_0 / F16 / F32 norms and mix weights) | MXFP4, Q4_K |
| **DeepSeek V4 / V4.1 Flash** | Mixed IQ2_XXS / Q2_K / Q8_0 (V4.1: UD-IQ2_XXS) | IQ2_XXS, Q2_K, Q4_K (V4.1: streamed IQ1_S) |
| **Inkling-2-Mini** | Q8_0, Q4_K, Q5_K, Q6_K kept (others→F16) | NVFP4→Q4_0; Q4_0, Q8_0 kept; K-quants→Q8_0 |
| **Laguna 2.1 (XS / S)** | Q4_K_M; BF16→F16 at load | Q6_K expert-down→Q8_0 at load |

### NPU (+ CPU Heterogeneous) Engines

| Engine Family | NPU Weight Format | CPU Heterogeneous Tier | Notes |
| --- | --- | --- | --- |
| **Qwen3.5-2B / 4B / Opus-distilled** | `kQ4Q4nx` (fused hybrid 5-BO) | `HostLmHead` Q8 VNNI (default) / **Q4 `G=64` VNNI** (`MBUFO_NPU_Q4_HEAD=1`) | Q4 head beats FLM on both 2B and 4B |
| **Qwen3-VL-2B** | `kQ4Q4nx` (fused `qwen3_2b`) | `HostLmHead` Q8 VNNI | Q8 default; 50/50 exact smoke |
| **InternVL2.5-1B / GOT-OCR2** | `kQ8Bfp16` (fallback; `qkv_bias`) | Host vision / SAM attn | Pending fused `qkv_bias` geometry |
| **Whisper-V3-Turbo** | `kQ8Bfp16` enc + `d=64` Flash + fused `QKV` | `HostQ8Mat` VNNI 4L dec + `Argmax(50258)` VNNI | Q4NX enc tested neutral (`852` vs `841 ms`) |
| **Qwen3-ASR 1.7B / Qwen3-TTS 1.7B** | `kQ8Bfp16` (Q4 banned: cos `0.968` / `0.981`) | ASR `HostLmHead` Q8; TTS `PoolFor` vocoder/cache | Zero FLM sidecar |
| **D3-Decide** | Native NPU (`kQ8Bfp16`) | Group-wise g128 `HostLmHead` readout | Zero FLM sidecar |
| **EmbeddingGemma 2** | Selectable `bf16` / `q8` / `q4` | `PoolFor` + `npu_host_bf16.hpp` | Only NPU encoder with 3 user-selectable quants |
| **bge-m3 / bge-reranker / Qwen3-Emb / Qwen3-Reranker** | `kQ8Bfp16` (GGUF accepts `F32/F16/BF16/Q8_0`) | `PoolFor` + `npu_host_bf16.hpp` | Locked to Q8 in `/admin` UI |
| **FLUX.2-klein-4B / Z-Image-Turbo** | `kQ8Bfp16` DiT/TE (Q4 banned: cos `0.853` / `0.975`) | **CPU `PoolFor` VAE** (1.89x / 1.97x faster) | — |
| **MOSS-Image-SFT** | `kQ8Bfp16` default (`MBUFO_MOSS_QUANT=q4` opt-in) | CPU VAE | — |

Registry (`core/quant/quant_traits.hpp`): `F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ2_XXS, MXFP4, ROCmFP4, ROCmFP4_FAST, ROCmFP3`. KV cache: `f16`, `q8`, `k8v4`, `k4v8`, `q4`.
