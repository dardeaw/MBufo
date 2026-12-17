# MBufo Model Catalog & Supported Quantization Formats

> **English** · [繁體中文版](MODEL_CATALOG.zh-Hant.md) · [简体中文版](MODEL_CATALOG.zh-CN.md)  
> Back to [README](../README.md) · See also: [Setup, `/admin` & MCP Guide](SETUP_AND_MCP.md) · [Agent Clients](AGENT_CLIENTS.md) · [Per-Model Guides](models/README.md)

A single MBufo HTTP port hosts and routes across all supported families — 21 GGUF families, 4 GPU/HIP safetensors families (ASR, TTS, image, audiovisual), and the XDNA2 Strix Halo NPU engines listed below.

For quantization compatibility details and loader rules, see [QUANT_FORMATS.md](QUANT_FORMATS.md).

---

## 1. GPU / GGUF & Safetensors Model Families

| Model | Parameters | Speculative Draft | Architecture Highlights |
| --- | --- | --- | --- |
| **Qwen3.8 Flash-Next** (Primary) | 125B-A6B MoE | MTP | ROCmFP4-FAST / UD-Q4_K_XL, Blocked-Q8 KV |
| **Qwen4 35B-A3B** (experimental) | 35B-A3B MoE | MTP / DFlash2 (optional sidecar) | `qwen4exp` (fused QKV/gate, beta/alpha, HC down_inject), UD-Q4_K_M (recommended) / MXFP4_MOE / Q8_0 / UD-Q4_K_XL + BF16 Vision, Blocked-Q8 KV |
| **Qwen3.8 27B** | 27B Dense | DFlash2 (inc. Q8) | Dense + MoE paths; UD-Q4_K_XL recommended |
| **Gemma 4 26B-A4B** | 26B-A4B | MTP (F16 mirror) | Native tool use, SWA shared Q8 layers |
| **Gemma 4 E4B / E2B** | 4B / 2B effective (per-layer embeddings) | — | Q4_0 QAT; PLE (Q6_K gather), shared-KV layers, 8 heads x d256/d512, WMMA large-head prefill |
| **Gemma-4-12B** | 12B Dense | — | K-quant preconversion & WMMA Q8 prefill |
| **Qwen3.5-35B-A3B** | 35B-A3B MoE | — | `qwen35moe` pipeline support |
| **Qwen3.6-35B-A3B** | 35B-A3B MoE | — | Q6_K→Q8_0 loading, Split-K decode MoE |
| **Ornith-1.5-35B-A3B** | 35B-A3B MoE | — | `qwen35moe` hybrid SSM/attention, ROCmFP4 / Q4_K_M + BF16 vision (`width=2048`) |
| **Tiel-Coder / Cyber-Tiel-Coder-35B-A3B** | 35B-A3B MoE | MTP | Ornith-1.5 (`qwen35moe`) agentic coding & abliterated cyber/CTF fine-tunes; Q3_K/Q4_K/Q5_K/Q6_K/Q8_0 (`-GGUF-MTP`) |
| **GPT-OSS 20B / 120B** | 20B / 117B MoE | — | Native MXFP4 GEMM; zero-copy streaming for 120B |
| **Muse Glimmer 30B** | 30B | DFlash (~89%) | ATEM tool calling, W8A8 / Q8_0 execution |
| **Llama-3.1-8B** | 8B Dense | — | Standard dense GQA support |
| **DeepSeek V4 Flash** | MoE (IQ2/Q2/Q8 mixed GGUF) | DSpark | MLA decode, ds4-parity kernels, ~81 GiB resident |
| **DeepSeek V4.1 Flash** | MoE (UD-IQ2_XXS GGUF + DSpark draft) | DSpark | MLA decode, Engram layers, streamed IQ1_S experts with component-cache claim, wide prefill |
| **Qwen3.5 Dense (0.8B / 2B / 4B / 9B)** | 0.8–9B Dense | — | Hybrid Gated-DeltaNet/attention (`qwen35`) on the Qwen HIP runner; measured on 9B Q4_K_M (see [MIXED_BATCH](MIXED_BATCH.md)); the 4B also serves images on both backends (GPU `mmproj` + HIP runner; NPU vision below) |
| **YuE2-3B** | 3B MoT | — | Music generation: ABC plan → semantic → acoustic flow matching → VAE vocoder; `serve audio-generation` + HTTP job API (`/v1/audio/generations`) |
| **Inkling-2-Mini** | 26B-A5.4B Loop-MoE | DSpark (BF16 / Q8_0) / DFlash2 (Q4_K_M) | 3x looped core + `mmproj-BF16` Vision, WMMA Split-K verify, native tool calling |
| **Laguna 2.1 (XS / S)** | 33B-A3B / 118B-A8B MoE | — | Hybrid 1:3 Global (YaRN) / SWA-512 RoPE, softplus per-head gate, sigmoid+bias top-8/10 MoE + shared expert |
| **Qwen3-Embedding-0.6B** | 0.6B | — | Single-prefill pooled executor |
| **bge-m3** | 0.6B XLM-R | — | CLS pooling, Q4_K_M loader, hipBLASLt autotune |
| **EmbeddingGemma 2** | ~0.3B Gemma-4 encoder (text path) | — | Bidirectional attention: 20 sliding-window (±512) and 4 full layers (`head_dim` 256 / 512), per-layer inputs, mean pooling, 768-d output |
| **bge-reranker-v2-m3** | Cross-Encoder | — | BERT dispatch, padded batching |
| **Qwen3-Reranker 0.6B** | Cross-Encoder | — | Qwen dispatch, shared scoring heads; F16 / Q8_0 GGUF, `/v1/reranking` |
| **Qwen3-ASR 1.7B** | 1.7B | — | BF16 safetensors, deterministic greedy decoding |
| **Qwen3-TTS 12Hz 1.7B** | 1.7B | — | BF16 safetensors, F32 waveform decoder |
| **Qwen-Image-2.1** | Diffusion transformer | — | BF16 safetensors, Qwen3-VL prompt encoder, RGBA VAE |
| **MiniMax H3** | 50-block BF16 transformer | — | HIP transformer, VisualVAE / AudioVAE, MP4 composition |

---

## 2. ⚡ NPU Models (XDNA2 Strix Halo NPU)

| Model | Params | Format / Backend | HTTP Route | Status |
| --- | --- | --- | --- | --- |
| **D3-Lite / Nano / Mini / Turbo / Ultra** | 0.8B / 2B / 4B / — / — | Q4NX (flm NPU2) | `POST /v1/systemone` | ✅ Served (router proxy + `/admin` cards; ⚡ DECIDE only, LLM stays CHAT) |
| **Whisper-V3-Turbo** | 0.8B | Q8 (own NPU engine; flm Q4NX sidecar available) | `POST /v1/audio/transcriptions` | ✅ Served (`whisper-turbo-npu`; encoder on NPU, decoder on CPU by default, `MBUFO_WHISPER_DECODER=npu` reverts) |
| **Qwen3-ASR 1.7B** | 1.7B | Q8 only (Q4 banned, cos 0.968) | `POST /v1/audio/transcriptions` | ✅ Served (`qwen3-asr-1.7b-npu`; audio tower, thinker & LM head GEMMs on NPU) |
| **Qwen3-TTS 12Hz 1.7B** | 1.7B | Q8 only (Q4 banned, cos 0.981) | `POST /v1/audio/speech` | ✅ Served (`qwen3-tts-1.7b-npu`, incl. ICL voice cloning; speech & speaker encoders on NPU) |
| **FLUX.2-klein-4B** | 4B DiT | Q8 only (Q4 banned, cos 0.853) | `POST /v1/images/generations`, `/v1/images/edits` | ✅ Served (`flux2-klein-4b-npu`; E2E cos(pipe)=0.9485 q8) |
| **Z-Image-Turbo** | DiT | Q8 only (Q4 banned, cos 0.975) | `POST /v1/images/generations`, `/v1/images/edits` | ✅ Served (`z-image-turbo-npu`; E2E cos(pipe)=0.9918 q8) |
| **MOSS-Image-SFT** | 42L DiT + Qwen3.5 TE | Q8 default / Q4 (`MBUFO_MOSS_QUANT=q4`) | `POST /v1/images/generations`, `POST /v1/images/jobs` | ✅ Served (`serve image --backend npu`; TE/DiT layer cos ≥0.999 host path) |
| **PP-OCRv5** | det + rec | Paddle graph runner (conv/matmul host, NPU attention) | `POST /v1/ocr` | ✅ Served (`ppocrv5-npu`; admin-loadable + MCP `mbufo_ocr`) |
| **GOT-OCR2** | SAM ViT + 0.5B LM | Graph runner + NPU Q8 decoder | `POST /v1/ocr` | ✅ Served (`got-ocr2-npu`; admin-loadable + MCP `mbufo_ocr`) |
| **InternVL2.5-1B** | 0.3B ViT + 0.5B LM | Graph runner + NPU Q8 decoder | `POST /v1/vision` | ✅ Served (`internvl2.5-1b-npu`; admin-loadable + MCP `mbufo_vision`) |
| **Qwen3-VL-2B** | ViT + 2B LM | Graph runner + NPU Q8 decoder | `POST /v1/vision` | ✅ Served (`qwen3-vl-2b-npu`; admin-loadable + MCP `mbufo_vision`) |
| **Qwen3.5-4B** | 24L ViT + hybrid 4B LM | Graph runner + NPU Q4NX decoder | `POST /v1/vision` | ✅ Served (`qwen3.5-4b-npu`; admin-loadable) |
| **Qwen3.5-4B Claude-4.6-Opus Distilled v2** | 24L ViT + hybrid 4B LM (reasoning-distilled) | Graph runner (stock vision bundle) + NPU Q4NX decoder | `POST /v1/vision` | ✅ Served (`qwen3.5-4b-opus-distilled-npu`; admin-loadable) |
| **Qwen3.5-2B** | 24L ViT + hybrid 2B LM | Graph runner + NPU Q8 decoder | `POST /v1/vision` | ✅ Served (`qwen3.5-2b-npu`; admin-loadable) |
| **LFM3-VL-2B** | conv/attn ViT + LFM3 2B LM | Host FP32 vision + NPU Q4NX decoder; GPU HIP GGUF (text + mmproj; Q8_0 ~4933 pp / ~85 tg tok/s) | `POST /v1/vision`; OpenAI chat on GPU | ✅ Served (`lfm3-vl-2b-npu`; admin-loadable) / GPU `serve llm --mmproj` |
| **SigLIP base / so400m** | Vision tower | Graph runner, NPU attention | `POST /v1/embeddings` | ✅ Served (`siglip-base-npu`, `siglip-so400m-npu`; image embeddings + MCP `mbufo_embed`) |
| **EmbeddingGemma 2** | ~0.3B | Q8 bfp16ebs8 (op graph) / Q4 q4nx | `/v1/embeddings` (NPU lane) | 🧪 NPU for longer inputs; host-fp32 twin serves inputs up to 128 tokens (`MBUFO_EMB_CPU_MAX_TOKENS`) |
| **bge-m3** | 0.6B XLM-R | Q8 (op graph) | `/v1/embeddings` (NPU lane) | 🧪 NPU for longer inputs; host twin up to 12 tokens (encoder cos 0.999924) |
| **bge-reranker-v2-m3** | Cross-Encoder | Q8 (op graph) | `/v1/reranking` (NPU lane) | 🧪 Runtime verified (score diff ~1e-5) |

Per-model tuning and benchmark folders: [docs/models/README.md](models/README.md).

---

## 3. Supported Quantization Formats

Every engine reads GGUF directly; the formats below are what each one accepts (anything else is refused at load with the tensor name and format, never decoded as another format). Details, caveats and how each combination was verified: [QUANT_FORMATS.md](QUANT_FORMATS.md).

| Engine | Dense / attention weights | Routed experts |
| --- | --- | --- |
| **Qwen 27B / Qwen3.5-3.6 MoE** | Q8_0, Q4_K, Q5_K, Q6_K, Q3_K, IQ4_NL, IQ4_XS, IQ3_S, ROCmFP4, ROCmFP4_FAST, BF16 / F32 (F16 is not accepted; projections also take Q8_K) | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, MXFP4, ROCmFP4, ROCmFP4_FAST |
| **Qwen3.8 Flash-Next** | Native: Q8_0, Q6_K, ROCmFP4 / FAST, MXFP4, F16 / BF16 / F32. Converted to Q8_0 at load: Q4_K, Q5_K, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, IQ4_XS, IQ4_NL | Q4_K, Q5_K, Q6_K, Q5_1, Q8_0, Q4_0, Q3_K, Q2_K, ROCmFP4_FAST, MXFP4 |
| **Qwen4-35B-A3B** (`qwen4exp`, on the Flash-Next engine) | as Flash-Next | as Flash-Next, plus IQ4_XS (loaded as Q4_0) |
| **Gemma 4 (26B-A4B, E4B, E2B, 12B)** | Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, F16 / BF16 / F32 | same (Q4_0 takes the fast MoE path) |
| **GPT-OSS 20B / 120B** | Q8_0, Q5_0, Q4_K and F16 / BF16 / F32 attention | MXFP4 (native), Q4_0, Q8_0, Q5_1 (K-quants cannot encode its 2880-wide experts) |
| **Muse Glimmer, Llama-3.1** | Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, F16 / BF16 / F32 | - |
| **DeepSeek V4 Flash** | the published mixed IQ2_XXS / Q2_K / Q8_0 recipe | IQ2_XXS, Q2_K, Q4_K |
| **Inkling-2-Mini** | Q8_0, Q4_K, Q5_K, Q6_K kept; other formats (BF16, F32, ...) converted to F16 | NVFP4→Q4_0; Q4_0, Q8_0 kept; Q4_K, Q5_K, Q6_K→Q8_0 |
| **Laguna 2.1 (XS / S)** | Q4_K_M builds; BF16→F16 at load | Q6_K expert-down→Q8_0 at load |
| **bge-m3, bge-reranker-v2-m3** | F32 / F16 / BF16; projections also Q4_K, Q5_K, Q6_K, Q8_0 | - |
| **Qwen3-Embedding, Qwen3-Reranker (NPU lane)** | F32 / F16 / BF16 / Q8_0 | - |
| **EmbeddingGemma 2** | BF16 (GGUF from `tools/convert/embeddinggemma2_to_gguf.py`) | - |

The embedding gather, row dequantization, row-dot kernels and host dequantizer share one registry (`core/quant/quant_traits.hpp`): F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ2_XXS, MXFP4, ROCmFP4, ROCmFP4_FAST, ROCmFP3. KV cache: F16, or blocked INT8 (Q8) / compact 4-bit layouts (`k8v4`, `k4v8`, `q4`).
