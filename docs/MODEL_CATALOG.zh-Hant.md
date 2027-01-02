# MBufo 支援模型清單與量化格式總表

> [English Version](MODEL_CATALOG.md) · **繁體中文版** · [简体中文版](MODEL_CATALOG.zh-CN.md)  
> 返回 [README](../README.zh-Hant.md) · 延伸閱讀：[建議配置、雙平台啟動與 MCP 設定指南](RECOMMENDED_CONFIG_AND_SETUP.zh-Hant.md) · [Agent 用戶端設定](AGENT_CLIENTS.zh-Hant.md) · [基準測試總表](BENCHMARKS.md) · [NPU 異構武功秘笈](NPU_HETEROGENEOUS_PLAYBOOK.md)

單一 MBufo HTTP 連接埠統一託管 **`model_mapping.json` 的 42 筆條目**（`35` 個 GGUF、`35` 個支援 `gpu_hip`、`11` 個支援 `npu`），另加上下方列出的 **10 張 in-process NPU 視覺／OCR／生圖 safetensors 卡片**。

路由嚴格由 **artifact 類型決定**（`gpu_hip` / `npu` / `npu_sidecar`）；載入檢查與相容細節請參閱 [QUANT_FORMATS.md](QUANT_FORMATS.md)。

---

## 1. GPU (HIP) — GGUF 與 Safetensors 模型家族

| 模型 | 參數量 | 投機草稿支援 | 後端／格式 | 支援量化 |
| --- | --- | --- | --- | --- |
| **Hy4.1-Flash 220B-A12B** | 220B-A12B MoE + Engram | DFly2-B6（相容 DFly2.1-B8） | `gpu_hip` GGUF + `mmproj` | Q4_K, Q6_K, Q8_0, BF16, F32, F8_E4M3 |
| **Flint v1.1** | 39.8B-A2.5B MoE（純文字） | DFlash2 | `gpu_hip` GGUF | BF16, Q8_0, Q4_K, Q5_K, Q6_K（已認證：UD-Q4_K_XL） |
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
| **EmbeddingGemma 2** | ~0.3B (24L, H=512, F=2048, out=768) | — | `gpu_hip` GGUF（亦可 NPU） | BF16, q8_bfp16, q4_q4nx |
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
| **Qwen3-Reranker-0.6B** | Cross-Encoder (0.6B) | — | `gpu_hip` GGUF（亦可 NPU） | Q8_0, Q4_K_M, F16 |
| **Qwen3-Embedding-0.6B** | 0.6B | — | `gpu_hip` GGUF（亦可 NPU） | Q8_0, Q4_K_M, F16 |
| **bge-m3** | 0.6B XLM-R | — | `gpu_hip` GGUF（亦可 NPU） | Q4_K_M, F16, BF16, Q8_0 |
| **bge-reranker-v2-m3** | Cross-Encoder | — | `gpu_hip` GGUF（亦可 NPU） | Q4_K_M, F16, BF16 |
| **Llama-3.1-8B** | 8B Dense | — | `gpu_hip` GGUF | Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16, F32 |
---

## 2. ⚡ NPU（+ CPU 異構，XDNA2）

下方所有條目皆為 **原生 in-process** 執行（或透過 MBufo 自家 `serve <modality>` 子行程）。主機端 LM Head 預設使用共用 `HostLmHead`（`npu_host_lm_head.hpp`, AVX-512 VNNI）；`MBUFO_NPU_Q4_HEAD=1` 可為 Qwen3.5 啟用 `G=64` Q4 VNNI。

| 模型 | 參數量 | 支援量化 | 模型種類 | Strix Halo |
| --- | --- | --- | --- | --- |
| **Qwen3.5-2B** | 2B hybrid | BF16 (safetensors on disk), q8_bfp16 (NPU load-time quant) | 對話／視覺 VLM | ✅ 51.3 tok/s |
| **Qwen3.5-4B** | 4B hybrid | BF16 (safetensors on disk), q8_bfp16 (NPU load-time quant) | 對話／視覺 VLM | ✅ 23.1 tok/s |
| **Qwen3.5-4B Opus-Distilled v2** | 4B hybrid | BF16 (safetensors on disk), q8_bfp16 (NPU load-time quant) | 對話／視覺 VLM | ✅ 23.4 tok/s |
| **Qwen3-VL-2B** | ViT + 2B LM | BF16 (safetensors on disk), q8_bfp16 (NPU load-time quant) | 對話／視覺 VLM | ✅ 51.5 tok/s |
| **InternVL2.5-1B** | 0.3B ViT + 0.5B LM | BF16 (safetensors on disk), q8_bfp16 (NPU load-time quant) | 對話／視覺 VLM | ✅ 161 tok/s |
| **LFM3-VL-2B** | ViT + 2B LM | FP32 (host vision tower), q4_q4nx (LM) | 對話／視覺 VLM | ✅ 56.5 tok/s |
| **GOT-OCR2** | SAM ViT + 0.5B LM | BF16 (safetensors on disk), q4_q4nx (NPU load-time quant) | OCR | ✅ 155 tok/s, CER 8.98% |
| **PP-OCRv5** | det + rec | FP32 (Paddle graph on disk), NPU graph attn >=600 tokens | OCR | ✅ 每頁 2.7 s |
| **Whisper-V3-Turbo** | 0.8B | Q5_0 | ASR（語音轉文字） | ✅ 1.12 s |
| **Qwen3-ASR 1.7B** | 1.7B | BF16, q8_bfp16, q4_q4nx | ASR（語音轉文字） | ✅ 11 秒語音 0.87 s |
| **Qwen3-TTS 12Hz 1.7B** | 1.7B | BF16, q8_bfp16, q4_q4nx | TTS（文字轉語音） | ✅ RTF 0.45 |
| **D3-Decide (`lite` / `nano` / `mini` / `turbo` / `ultra`)** | 0.8B / 2B / 4B | Q8, Q4 | 決策（快速路由） | ✅ 66–74 ms |
| **EmbeddingGemma 2** | ~0.3B (24L, H=512, F=2048, out=768) | BF16, q8_bfp16, q4_q4nx | 向量／重排 | ✅ 21 ms |
| **bge-m3** | 0.6B XLM-R | Q4_K_M, F16, BF16, Q8_0 | 向量／重排 | ✅ 3 段文字 36 ms |
| **Qwen3-Embedding 0.6B** | 0.6B | Q8_0, Q4_K_M, F16 | 向量／重排 | ✅ 3 段文字 48 ms |
| **bge-reranker-v2-m3** | Cross-Encoder | Q4_K_M, F16, BF16 | 向量／重排 | ✅ 3 篇文件 51 ms |
| **Qwen3-Reranker 0.6B** | Cross-Encoder (0.6B) | Q8_0, Q4_K_M, F16 | 向量／重排 | ✅ 3 篇文件 54 ms |
| **SigLIP-Base-224** | Vision tower (768-dim) | FP32/BF16 (safetensors on disk + Paddle graph), NPU flash attn | 向量／重排 | ✅ 100 張 9.4 s |
| **SigLIP-SO400M-384** | Vision tower (1152-dim) | FP32/BF16 (safetensors on disk + Paddle graph), NPU flash attn | 向量／重排 | ✅ 100 張 80.9 s |
| **FLUX.2-klein-4B** | 4B DiT + Qwen3-4B TE | BF16, q8_bfp16, q4_q4nx | 生圖 | ✅ 11.2–12.0 s |
| **Z-Image-Turbo** | Single-Stream DiT 30L + Qwen3-4B TE | BF16, q8_bfp16, q4_q4nx | 生圖 | ✅ 19.8–20.2 s |
| **MOSS-Image-SFT** | 42L DiT + Qwen3.5 TE | BF16 (safetensors on disk), q4_q4nx (NPU load-time quant, default), q8_bfp16 (MBUFO_MOSS_QUANT=q8) | 生圖 | ✅ 52.3 s |

> 說明：`qwen3-asr-1.7b`、`qwen3-tts-12hz-1.7b`、`flux2-klein-4b`、`z-image-turbo`、`whisper-v3-turbo` 在 `model_mapping.json` 中均為 **NPU-only**（`supported_backends: ["npu"]`）。

各模型專屬調優與實測資料夾：[docs/models/README.md](models/README.md) · [docs/BENCHMARKS.md](BENCHMARKS.md)。
