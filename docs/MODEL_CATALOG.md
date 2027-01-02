# MBufo Model Catalog & Supported Quantization Formats

> **English** · [繁體中文版](MODEL_CATALOG.zh-Hant.md) · [简体中文版](MODEL_CATALOG.zh-CN.md)  
> Back to [README](../README.md) · See also: [Recommended Configuration, Startup & MCP Guide](RECOMMENDED_CONFIG_AND_SETUP.md) · [Agent Clients](AGENT_CLIENTS.md) · [Benchmarks](BENCHMARKS.md) · [NPU Playbook](NPU_HETEROGENEOUS_PLAYBOOK.md)

A single MBufo HTTP port routes across **42 `model_mapping.json` entries** (`35` GGUF, `35` `gpu_hip`-capable, `11` `npu`-capable) plus the **10 in-process NPU vision/OCR/image safetensors cards** listed below.

Routing is strictly **artifact-driven** (`gpu_hip` / `npu` / `npu_sidecar`); see [QUANT_FORMATS.md](QUANT_FORMATS.md) for loader rules.

---

## 1. GPU (HIP) — GGUF & Safetensors Model Families

| Model | Parameters | Speculative Draft | Backend / Format | Supported Quantization |
| --- | --- | --- | --- | --- |
| **Hy4.1-Flash 220B-A12B** | 220B-A12B MoE + Engram | DFly2-B6 (DFly2.1-B8 ready) | `gpu_hip` GGUF + `mmproj` | Q4_K, Q6_K, Q8_0, BF16, F32, F8_E4M3 |
| **Flint v1.1** | 39.8B-A2.5B MoE (text-only) | DFlash2 | `gpu_hip` GGUF | BF16, Q8_0, Q4_K, Q5_K, Q6_K (certified: UD-Q4_K_XL) |
| **Hy4-Flash 220B-A12B** | 220B-A12B MoE + Engram | DFly2-B6 | `gpu_hip` GGUF + `mmproj` | Q4_K, Q6_K, Q8_0, BF16, F32, F8_E4M3 |
| **Mistral 5 Nano 95B-A7B** | 95B-A7B MoE | MTP | `gpu_hip` GGUF + `mmproj` | Q8_0, Q4_K, Q6_K, F16, F32, MXFP4 |
| **Qwen4 35B-A3B** | 35B-A3B MoE | MTP | `gpu_hip` GGUF + `mmproj` | Q8_0, Q6_K, ROCmFP4, ROCmFP4_FAST, MXFP4, F16, BF16, F32, Q4_K, Q5_K, Q4_0, Q4_1, Q5_0, Q2_K, Q3_K, IQ4_XS, IQ4_NL, Q5_1 |
| **Swift Qwen4 35B-A3B** | 35B-A3B MoE | MTP | `gpu_hip` GGUF + `mmproj` | Q8_0, Q6_K, ROCmFP4, ROCmFP4_FAST, MXFP4, F16, BF16, F32, Q4_K, Q5_K, Q4_0, Q4_1, Q5_0, Q2_K, Q3_K, IQ4_XS, IQ4_NL, Q5_1 |
| **Agent-Venus-125BA6B** | 125B-A6B MoE | MTP | `gpu_hip` GGUF + `mmproj` | Q8_0, Q6_K, ROCmFP4, ROCmFP4_FAST, MXFP4, F16, BF16, F32, Q4_K, Q5_K, Q4_0, Q4_1, Q5_0, Q2_K, Q3_K, IQ4_XS, IQ4_NL, Q5_1 |
| **Agent-Venus-35BA3B** | 35B-A3B MoE | MTP | `gpu_hip` GGUF + `mmproj` | Q8_0, Q6_K, ROCmFP4, ROCmFP4_FAST, MXFP4, F16, BF16, F32, Q4_K, Q5_K, Q4_0, Q4_1, Q5_0, Q2_K, Q3_K, IQ4_XS, IQ4_NL, Q5_1 |
| **Agnes 3.1 Flash** | 42B MoE + 20B n-gram table | MTP | `gpu_hip` GGUF + `mmproj` | Q8_0, Q6_K, ROCmFP4, ROCmFP4_FAST, MXFP4, F16, BF16, F32, Q4_K, Q5_K, Q4_0, Q4_1, Q5_0, Q2_K, Q3_K, IQ4_XS, IQ4_NL, Q5_1 |
| **Neutrino-2** | 128x1.8B MoE (trellis-packed, text-only) | Eagle3 | `gpu_hip` GGUF | trellis1 (packed), Q4_0/Q8_0 (dense) |
| **Inkling-2-Mini** | 128x1.8B MoE | Eagle3 | `gpu_hip` GGUF + `mmproj` | UD-Q4_K_M, UD-Q4_K_XL, UD-Q8_K_XL, UD-Q3_K_XL, UD-Q2_K_XL, UD-IQ4_XS, UD-IQ3_XXS, UD-IQ2_XXS, UD-IQ1_S, UD-IQ1_M, Q8_0, BF16, Q5_K, NVFP4 |
| **LFM3-VL-2B** | 2B hybrid (conv+attention) | — | `gpu_hip` GGUF + `mmproj` | BF16, F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M, NVFP4, QAD-Q4_0 |
| **EmbeddingGemma 2** | ~0.3B (24L, H=512, F=2048, out=768) | — | `gpu_hip` GGUF (also NPU) | BF16, q8_bfp16, q4_q4nx |
| **Qwen-Image-2.1** | Diffusion Transformer | — | `gpu_hip` Safetensors | BF16 |
| **Ornith-1.5-35B-A3B** | 35B-A3B MoE + BF16 Vision | — | `gpu_hip` GGUF + `mmproj` | ROCmFP4, Q4_K_M, Q8_0, BF16 |
| **Tiel-Coder / Cyber-Tiel-Coder-35B-A3B** | 35B-A3B MoE | MTP | `gpu_hip` GGUF | Q3_K, Q4_K, Q5_K, Q6_K, Q8_0 |
| **Qwen3.8 Flash-Next (Primary)** | 125B-A6B MoE | MTP | `gpu_hip` GGUF + `mmproj` | Q8_0, Q6_K, ROCmFP4, ROCmFP4_FAST, MXFP4, F16, BF16, F32, Q4_K, Q5_K, Q4_0, Q4_1, Q5_0, Q2_K, Q3_K, IQ4_XS, IQ4_NL, Q5_1 |
| **Muse Glimmer 30B** | 30B | DFlash2 | `gpu_hip` GGUF + `mmproj` | BF16, F16, F32, IQ2_S, IQ3_S, IQ3_XXS, Q2_K, Q4_0, Q4_K, Q5_K, Q6_K, Q8_0, W8A8 |
| **Qwen3.8 27B** | 27B Dense | DFlash2 | `gpu_hip` GGUF + `mmproj` | UD-Q4_K_XL, Q8_0, Q4_K, Q5_K, Q6_K, Q3_K, IQ4_NL, IQ4_XS, IQ3_S, ROCmFP4, ROCmFP4_FAST, F16, BF16, F32 |
| **MiniMax H3 FL2VA** | 50-block BF16 Transformer | — | `gpu_hip` Safetensors | BF16 |
| **Laguna-S-2.1** | 118B-A8B MoE | — | `gpu_hip` GGUF | Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16, F32, Q4_0, Q5_1 |
| **Laguna-XS-2.1** | 33B-A3B MoE | — | `gpu_hip` GGUF | Q4_K, Q5_K, Q6_K, Q8_0, F16, BF16, F32, Q4_0, Q5_1 |
| **DeepSeek V4 Flash** | MoE (~81 GiB resident) | DSpark | `gpu_hip` GGUF | IQ2_XXS, Q2_K, Q8_0 |
| **Qwen3.6-35B-A3B** | 35B-A3B MoE | — | `gpu_hip` GGUF | UD-Q4_K_XL, Q8_0, Q4_K, Q5_K, Q6_K, ROCmFP4, ROCmFP4_FAST, F16, BF16, F32, Q4_0, MXFP4 |
| **Gemma 4 26B-A4B** | 26B-A4B MoE | MTP | `gpu_hip` GGUF | Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16, F32 |
| **Gemma 4 E4B** | 4B effective | — | `gpu_hip` GGUF | Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16, F32 |
| **Gemma 4 E2B** | 2B effective | — | `gpu_hip` GGUF | Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16, F32 |
| **Gemma 4 12B** | 12B Dense | — | `gpu_hip` GGUF | Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16, F32 |
| **Qwen3.5-4B** | 4B dense hybrid | — | `gpu_hip` GGUF + `mmproj` | BF16, Q8_0, Q6_K, Q5_K_M, Q5_K_S, Q4_K_M, Q4_K_S, Q4_1, Q4_0, Q3_K_M, Q3_K_S, IQ4_XS, IQ4_NL, UD-Q4_K_XL, UD-Q3_K_XL, UD-Q2_K_XL, UD-IQ3_XXS, UD-IQ2_XXS, UD-IQ2_M |
| **Qwen3.5-35B-A3B** | 35B-A3B MoE | — | `gpu_hip` GGUF + `mmproj` | Q8_0, Q4_K, Q5_K, Q6_K, Q3_K, IQ4_NL, IQ4_XS, IQ3_S, ROCmFP4, ROCmFP4_FAST, F16, BF16, F32, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, IQ2_XXS, MXFP4 |
| **GPT-OSS 120B** | 117B MoE | — | `gpu_hip` GGUF | Q8_0, Q5_0, Q4_K, F16, BF16, F32, MXFP4, Q4_0, Q5_1 |
| **GPT-OSS 20B** | 20B MoE | — | `gpu_hip` GGUF | Q8_0, Q5_0, Q4_K, F16, BF16, F32, MXFP4, Q4_0, Q5_1 |
| **Qwen3-Reranker-0.6B** | Cross-Encoder (0.6B) | — | `gpu_hip` GGUF (also NPU) | Q8_0, Q4_K_M, F16 |
| **Qwen3-Embedding-0.6B** | 0.6B | — | `gpu_hip` GGUF (also NPU) | Q8_0, Q4_K_M, F16 |
| **bge-m3** | 0.6B XLM-R | — | `gpu_hip` GGUF (also NPU) | Q4_K_M, F16, BF16, Q8_0 |
| **bge-reranker-v2-m3** | Cross-Encoder | — | `gpu_hip` GGUF (also NPU) | Q4_K_M, F16, BF16 |
| **Llama-3.1-8B** | 8B Dense | — | `gpu_hip` GGUF | Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16, F32 |
---

## 2. ⚡ NPU (+ CPU Heterogeneous, XDNA2)

All entries below run **natively in-process** (or via MBufo's own `serve <modality>` child process). Default host LM-head quantization uses shared `HostLmHead` (`npu_host_lm_head.hpp`, AVX-512 VNNI); `MBUFO_NPU_Q4_HEAD=1` enables `G=64` Q4 VNNI for Qwen3.5.

| Model | Params | Supported Quantization | Model Type | Strix Halo |
| --- | --- | --- | --- | --- |
| **Qwen3.5-2B** | 2B hybrid | BF16 (safetensors on disk), q8_bfp16 (NPU load-time quant) | Chat / Vision (VLM) | ✅ 51.3 tok/s |
| **Qwen3.5-4B** | 4B hybrid | BF16 (safetensors on disk), q8_bfp16 (NPU load-time quant) | Chat / Vision (VLM) | ✅ 23.1 tok/s |
| **Qwen3.5-4B Opus-Distilled v2** | 4B hybrid | BF16 (safetensors on disk), q8_bfp16 (NPU load-time quant) | Chat / Vision (VLM) | ✅ 23.4 tok/s |
| **Qwen3-VL-2B** | ViT + 2B LM | BF16 (safetensors on disk), q8_bfp16 (NPU load-time quant) | Chat / Vision (VLM) | ✅ 51.5 tok/s |
| **InternVL2.5-1B** | 0.3B ViT + 0.5B LM | BF16 (safetensors on disk), q8_bfp16 (NPU load-time quant) | Chat / Vision (VLM) | ✅ 161 tok/s |
| **LFM3-VL-2B** | ViT + 2B LM | FP32 (host vision tower), q4_q4nx (LM) | Chat / Vision (VLM) | ✅ 56.5 tok/s |
| **GOT-OCR2** | SAM ViT + 0.5B LM | BF16 (safetensors on disk), q4_q4nx (NPU load-time quant) | OCR | ✅ 155 tok/s, CER 8.98% |
| **PP-OCRv5** | det + rec | FP32 (Paddle graph on disk), NPU graph attn >=600 tokens | OCR | ✅ 2.7 s per page |
| **Whisper-V3-Turbo** | 0.8B | Q5_0 | ASR (speech-to-text) | ✅ 1.12 s |
| **Qwen3-ASR 1.7B** | 1.7B | BF16, q8_bfp16, q4_q4nx | ASR (speech-to-text) | ✅ 0.87 s for 11 s of speech |
| **Qwen3-TTS 12Hz 1.7B** | 1.7B | BF16, q8_bfp16, q4_q4nx | TTS (text-to-speech) | ✅ RTF 0.45 |
| **D3-Decide (`lite` / `nano` / `mini` / `turbo` / `ultra`)** | 0.8B / 2B / 4B | Q8, Q4 | Decide (fast router) | ✅ 66–74 ms |
| **EmbeddingGemma 2** | ~0.3B (24L, H=512, F=2048, out=768) | BF16, q8_bfp16, q4_q4nx | Embedding / Reranking | ✅ 21 ms |
| **bge-m3** | 0.6B XLM-R | Q4_K_M, F16, BF16, Q8_0 | Embedding / Reranking | ✅ 36 ms, 3 texts |
| **Qwen3-Embedding 0.6B** | 0.6B | Q8_0, Q4_K_M, F16 | Embedding / Reranking | ✅ 48 ms, 3 texts |
| **bge-reranker-v2-m3** | Cross-Encoder | Q4_K_M, F16, BF16 | Embedding / Reranking | ✅ 51 ms, 3 documents |
| **Qwen3-Reranker 0.6B** | Cross-Encoder (0.6B) | Q8_0, Q4_K_M, F16 | Embedding / Reranking | ✅ 54 ms, 3 documents |
| **SigLIP-Base-224** | Vision tower (768-dim) | FP32/BF16 (safetensors on disk + Paddle graph), NPU flash attn | Embedding / Reranking | ✅ 9.4 s per 100 images |
| **SigLIP-SO400M-384** | Vision tower (1152-dim) | FP32/BF16 (safetensors on disk + Paddle graph), NPU flash attn | Embedding / Reranking | ✅ 80.9 s per 100 images |
| **FLUX.2-klein-4B** | 4B DiT + Qwen3-4B TE | BF16, q8_bfp16, q4_q4nx | Image generation | ✅ 11.2–12.0 s |
| **Z-Image-Turbo** | Single-Stream DiT 30L + Qwen3-4B TE | BF16, q8_bfp16, q4_q4nx | Image generation | ✅ 19.8–20.2 s |
| **MOSS-Image-SFT** | 42L DiT + Qwen3.5 TE | BF16 (safetensors on disk), q4_q4nx (NPU load-time quant, default), q8_bfp16 (MBUFO_MOSS_QUANT=q8) | Image generation | ✅ 52.3 s |

> Note: `qwen3-asr-1.7b`, `qwen3-tts-12hz-1.7b`, `flux2-klein-4b`, `z-image-turbo`, and `whisper-v3-turbo` are **NPU-only** (`supported_backends: ["npu"]`) in `model_mapping.json`.

Per-model tuning and benchmark folders: [docs/models/README.md](models/README.md) · [docs/BENCHMARKS.md](BENCHMARKS.md).
