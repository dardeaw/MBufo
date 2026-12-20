# MBufo 支援模型清單與量化格式總表

> [English Version](MODEL_CATALOG.md) · **繁體中文版** · [简体中文版](MODEL_CATALOG.zh-CN.md)  
> 返回 [README](../README.zh-Hant.md) · 延伸閱讀：[啟動、`/admin` 與 MCP 設定指南](SETUP_AND_MCP.zh-Hant.md) · [Agent 用戶端設定](AGENT_CLIENTS.zh-Hant.md) · [基準測試總表](BENCHMARKS.md) · [NPU 異構武功秘笈](NPU_HETEROGENEOUS_PLAYBOOK.md)

單一 MBufo HTTP 連接埠統一託管 **`model_mapping.json` 的 34 筆條目**（`27` 個 GGUF、`28` 個支援 `gpu_hip`、`11` 個支援 `npu`），另加上下方列出的 **10 張 in-process NPU 視覺／OCR／生圖 safetensors 卡片**。

路由嚴格由 **artifact 類型決定**（`gpu_hip` / `npu` / `npu_sidecar`）；載入檢查與相容細節請參閱 [QUANT_FORMATS.md](QUANT_FORMATS.md)。

---

## 1. GPU (HIP) — GGUF 與 Safetensors 模型家族

| 模型 | 參數量 | 投機草稿支援 | 後端／格式 | 特性與架構亮點 |
| --- | --- | --- | --- | --- |
| **Qwen3.8 Flash-Next**（主力） | 125B-A6B MoE | MTP | `gpu_hip` GGUF | ROCmFP4-FAST / UD-Q4_K_XL、Blocked-Q8 KV |
| **Qwen4 35B-A3B**（實驗性） | 35B-A3B MoE | MTP / DFlash2 | `gpu_hip` GGUF | `qwen4exp`，UD-Q4_K_M（推薦）/ MXFP4_MOE / Q8_0 / UD-Q4_K_XL + BF16 視覺 |
| **Qwen3.8 27B** | 27B Dense | DFlash2（含 Q8） | `gpu_hip` GGUF | 支援 Dense 與 MoE 路徑，推薦 UD-Q4_K_XL |
| **Gemma 4 26B-A4B** | 26B-A4B MoE | MTP（F16 鏡像） | `gpu_hip` GGUF | 原生 Tool 呼叫、SWA 共用 Q8 層 |
| **Gemma 4 E4B / E2B** | 4B / 2B 有效參數 | — | `gpu_hip` GGUF | Q4_0 QAT；PLE（Q6_K gather）、共用 KV 層、8 heads × d256/d512 |
| **Gemma 4 12B** | 12B Dense | — | `gpu_hip` GGUF | K-quant 預轉換與 WMMA Q8 Prefill |
| **Qwen3.5-35B-A3B** | 35B-A3B MoE | — | `gpu_hip` GGUF | `qwen35moe` 架構管線支援 |
| **Qwen3.6-35B-A3B** | 35B-A3B MoE | — | `gpu_hip` GGUF | Q6_K→Q8_0 載入、Split-K MoE 解碼 |
| **Ornith-1.5-35B-A3B** | 35B-A3B MoE | — | `gpu_hip` GGUF | `qwen35moe` 混合架構 + BF16 視覺（`width=2048`） |
| **Tiel-Coder / Cyber-Tiel-Coder-35B-A3B** | 35B-A3B MoE | MTP | `gpu_hip` GGUF | `qwen35moe` 程式開發／CTF 微調版（`-GGUF-MTP`） |
| **GPT-OSS 20B / 120B** | 20B / 117B MoE | — | `gpu_hip` GGUF | 原生 MXFP4 GEMM；120B 支援零拷貝串流 |
| **Muse Glimmer 30B** | 30B | DFlash2 | `gpu_hip` GGUF | ATEM 工具呼叫、W8A8 / Q8_0 |
| **NemoChonk-Nano 95B-A7B（Mistral 5 Nano）** | 95B-A7B MoE | MTP | `gpu_hip` GGUF | 混合 GDN + MQA/indexer、512 專家 / top-10、Mistral v15 工具呼叫；MXFP4_MOE 與 UD-Q4_K_XL |
| **Llama-3.1-8B** | 8B Dense | — | `gpu_hip` GGUF | 標準 Dense GQA |
| **DeepSeek V4 / V4.1 Flash** | MoE | DSpark | `gpu_hip` GGUF | MLA decode、IQ2/Q2/Q8 / UD-IQ2_XXS + Engram |
| **Qwen3.5 Dense（0.8B / 2B / 4B / 9B）** | 0.8–9B Dense | — | `gpu_hip` GGUF | Hybrid GDN/attn（`qwen35`）；4B 另有 NPU safetensors 視覺卡片 |
| **LFM3-VL-2B (GGUF)** | 2B | — | `gpu_hip` GGUF + `mmproj` | Q8_0 約 4,808–5,159 pp / 82.8–85.5 tg tok/s |
| **Inkling-2-Mini** | 26B-A5.4B Loop-MoE | DSpark / DFlash2 | `gpu_hip` GGUF | 3× 循環核心 + `mmproj-BF16` 視覺 |
| **Laguna 2.1 (XS / S)** | 33B-A3B / 118B-A8B MoE | — | `gpu_hip` GGUF | 1:3 全域（YaRN）/ SWA-512 雙 RoPE |
| **Qwen3-Embedding-0.6B / bge-m3 / EmbeddingGemma 2** | 0.3–0.6B | — | `gpu_hip` GGUF（亦可 NPU） | 雙路 GGUF 編碼器 |
| **bge-reranker-v2-m3 / Qwen3-Reranker-0.6B** | Cross-Encoder | — | `gpu_hip` GGUF（亦可 NPU） | 雙路 GGUF 重排器（`/v1/reranking`） |
| **YuE2-3B** | 3B MoT | — | `gpu_hip` safetensors | 音樂生成（`/v1/audio/generations`） |
| **Qwen-Image-2.1** | DiT | — | `gpu_hip` safetensors | 生圖與編輯、Qwen3-VL TE、RGBA VAE |
| **MiniMax H3** | 50L DiT | — | `gpu_hip` safetensors | VisualVAE / AudioVAE、MP4 合成 |

---

## 2. ⚡ NPU（+ CPU 異構，XDNA2）

下方所有條目皆為 **原生 in-process** 執行（或透過 MBufo 自家 `serve <modality>` 子行程——**Whisper 與 D3 的 FLM sidecar 已全數移除**）。主機端 LM Head 預設使用共用 `HostLmHead`（`npu_host_lm_head.hpp`, AVX-512 VNNI）；`MBUFO_NPU_Q4_HEAD=1` 可為 Qwen3.5 啟用 `G=64` Q4 VNNI。

| 模型 | 參數量 | 權重／量化（NPU + CPU） | HTTP 路由 | 狀態 |
| --- | --- | --- | --- | --- |
| **Qwen3.5-2B** | 2B hybrid | Safetensors；**Q4NX** fused hybrid + CPU `HostLmHead` Q8/Q4 | `POST /v1/vision` | ✅ **PP +11.0% / TG +40.1% 贏 FLM v1.0.16**（`39.73 tok/s`） |
| **Qwen3.5-4B** | 4B hybrid | Safetensors；**Q4NX** fused hybrid + CPU `HostLmHead` Q8/Q4 | `POST /v1/vision` | ✅ **TG 17.39 tok/s（贏 FLM `17.24`）**；Win 6-BO 已驗證 |
| **Qwen3.5-4B Opus-Distilled v2** | 4B hybrid | 原廠 vision bundle + 蒸餾 LM；**Q4NX** fused + CPU `HostLmHead` Q8/Q4 | `POST /v1/vision` | ✅ **TG 17.42 tok/s**（PP `595 ms`，chart PASS） |
| **Qwen3-VL-2B** | ViT + 2B LM | 圖執行器 + **Q4NX** fused `qwen3_2b` + CPU `HostLmHead` Q8 | `POST /v1/vision` | ✅ **TG 31.17 tok/s**，無亂碼（`50/50` smoke） |
| **LFM3-VL-2B** | ViT + 2B LM | Host FP32 視覺 + NPU **Q4NX** fallback（未 fuse） | `POST /v1/vision` | ✅ **已修復**（`all_fused` `defer_win` + `attn_min_k` guard）；chart PASS |
| **InternVL2.5-1B** | 0.3B ViT + 0.5B LM | 圖執行器 + NPU **Q8**（`qkv_bias=true`，未 fuse） | `POST /v1/vision` | ✅ 已驗證（`39/50` exact，count `15/15`） |
| **GOT-OCR2** | SAM ViT + 0.5B LM | 圖執行器 + NPU **Q8**（`qkv_bias=true`，未 fuse） | `POST /v1/ocr` | ✅ 已驗證（CER `8.98%` vs ref `9.10%`） |
| **Whisper-V3-Turbo** | 0.8B | 原生 `mbufo serve whisper`；**Q8** enc + **`d=64` Flash** + 融合 `QKV` + CPU **`HostQ8Mat` VNNI** dec | `POST /v1/audio/transcriptions` | ✅ **Cold 快 1.93x / warm 打平 FLM v1.0.16**（`1,128 ms`） |
| **Qwen3-ASR 1.7B** | 1.7B | Safetensors；NPU **Q8** enc/dec + CPU **`HostLmHead` Q8** | `POST /v1/audio/transcriptions` | ✅ **`1,176 ms`** warm（`head 76 ms`，RSS `−891 MiB`） |
| **Qwen3-TTS 12Hz 1.7B** | 1.7B | Safetensors；NPU **Q8** + CPU `PoolFor` vocoder/cache | `POST /v1/audio/speech` | ✅ **`15.47 s`** warm 128f（RTF `1.45x`，`prompt+spk 9 ms`） |
| **D3-Decide（`lite` / `nano` / `mini` / `turbo` / `ultra`）** | 0.8B–large | 原生 `mbufo serve d3`（無 FLM）；group-wise g128 `HostLmHead` readout | `POST /v1/systemone` | ✅ **`100.2 ms`** vs FLM `98.9 ms`（機率差 `0.00026`） |
| **EmbeddingGemma 2** | 約 0.3B | GGUF / NPU（可選 `bf16` / `q8` / `q4`） | `POST /v1/embeddings` | ✅ **`75.7 ms`** vs FLM **`170.7 ms`（快 2.25x）** |
| **bge-m3** | 0.6B XLM-R | GGUF / NPU **Q8** | `POST /v1/embeddings` | ✅ **`59.9 ms`** warm（`dim=1024`） |
| **Qwen3-Embedding 0.6B** | 0.6B | GGUF / NPU **Q8** | `POST /v1/embeddings` | ✅ **`77.0 ms`** warm（`dim=1024`） |
| **bge-reranker-v2-m3** | Cross-Encoder | GGUF / NPU **Q8** | `POST /v1/reranking` | ✅ **`144.0 ms`** warm（3 docs） |
| **Qwen3-Reranker 0.6B** | 0.6B | GGUF / NPU **Q8**（`F32/F16/BF16/Q8_0`） | `POST /v1/reranking` | ✅ **`271.3 ms`** warm（3 docs） |
| **PP-OCRv5** | det + rec | Paddle 圖執行器（卷積／矩陣乘在主機，注意力 ≥600 tok 在 NPU） | `POST /v1/ocr` | ✅ 已驗證（rec CER `1.63%`，約 `2.7 s`/頁） |
| **SigLIP（`base` / `so400m`）** | 視覺塔 | Paddle 圖執行器 + NPU Flash Attn | `POST /v1/embeddings` | ✅ 已驗證（每 100 張 `9.4 s` / `80.9 s`） |
| **FLUX.2-klein-4B** | 4B DiT | Diffusers safetensors；NPU **Q8** DiT/TE + **CPU `PoolFor` VAE** | `POST /v1/images/generations` | ✅ **`23.59 s`** warm（CPU VAE 比 NPU 快 **1.89x**） |
| **Z-Image-Turbo** | DiT | Diffusers safetensors；NPU **Q8** DiT/TE + **CPU `PoolFor` VAE** | `POST /v1/images/generations` | ✅ **`34.99 s`** warm（CPU VAE 比 NPU 快 **1.97x**） |
| **MOSS-Image-SFT** | 42L DiT + Qwen3.5 TE | Safetensors；NPU **Q8** 預設（`MBUFO_MOSS_QUANT=q4`）+ CPU VAE | `POST /v1/images/generations`、`/v1/images/jobs` | ✅ 已驗證（`1024²` 50s `2,845.6 s`，cos ≥ `0.9993`） |

> 說明：`qwen3-asr-1.7b`、`qwen3-tts-12hz-1.7b`、`flux2-klein-4b`、`z-image-turbo`、`whisper-v3-turbo` 在 `model_mapping.json` 中均為 **NPU-only**（`supported_backends: ["npu"]`）；舊版 GPU sidecar 已移除。

各模型專屬調優與實測資料夾：[docs/models/README.md](models/README.md) · [docs/BENCHMARKS.md](BENCHMARKS.md)。

---

## 3. 支援的量化格式

### GPU (HIP) GGUF 引擎

| 引擎 | 稠密／注意力權重 | 路由專家 |
| --- | --- | --- |
| **Qwen 27B / Qwen3.5-3.6 MoE** | Q8_0、Q4_K、Q5_K、Q6_K、Q3_K、IQ4_NL、IQ4_XS、IQ3_S、ROCmFP4、ROCmFP4_FAST、BF16 / F32 | Q4_0、Q4_1、Q5_0、Q5_1、Q8_0、Q2_K、Q4_K、Q5_K、Q6_K、IQ2_XXS、MXFP4、ROCmFP4、ROCmFP4_FAST |
| **Qwen3.8 Flash-Next / Qwen4-35B-A3B** | 原生：Q8_0、Q6_K、ROCmFP4 / FAST、MXFP4、F16 / BF16 / F32（其他→Q8_0） | Q4_K、Q5_K、Q6_K、Q5_1、Q8_0、Q4_0、Q3_K、Q2_K、IQ4_XS（qwen4exp）、ROCmFP4_FAST、MXFP4 |
| **Gemma 4（26B-A4B、E4B、E2B、12B）** | Q4_0、Q8_0、Q4_K、Q5_K、Q6_K、F16 / BF16 / F32 | 同左（Q4_0 走快速 MoE 路徑） |
| **GPT-OSS 20B / 120B** | Q8_0、Q5_0、Q4_K、F16 / BF16 / F32 | MXFP4（原生）、Q4_0、Q8_0、Q5_1 |
| **Muse Glimmer、Llama-3.1** | Q4_0、Q8_0、Q4_K、Q5_K、Q6_K、F16 / BF16 / F32 | — |
| **NemoChonk（Mistral 5 Nano）** | MXFP4_MOE、UD-Q4_K_XL（範數與混合權重為 Q8_0 / F16 / F32） | MXFP4、Q4_K |
| **DeepSeek V4 / V4.1 Flash** | IQ2_XXS / Q2_K / Q8_0 混合（V4.1：UD-IQ2_XXS） | IQ2_XXS、Q2_K、Q4_K（V4.1：串流 IQ1_S） |
| **Inkling-2-Mini** | 保留 Q8_0、Q4_K、Q5_K、Q6_K（其他→F16） | NVFP4→Q4_0；保留 Q4_0、Q8_0；K-quant→Q8_0 |
| **Laguna 2.1（XS / S）** | Q4_K_M；BF16 載入時轉 F16 | Q6_K 專家 down 載入時轉 Q8_0 |

### NPU（+ CPU 異構）引擎

| 引擎家族 | NPU 權重格式 | CPU 異構層 | 備註 |
| --- | --- | --- | --- |
| **Qwen3.5-2B / 4B / Opus-distilled** | `kQ4Q4nx`（fused hybrid 5-BO） | `HostLmHead` Q8 VNNI（預設）／**Q4 `G=64` VNNI**（`MBUFO_NPU_Q4_HEAD=1`） | Q4 head 於 2B 與 4B 雙贏 FLM |
| **Qwen3-VL-2B** | `kQ4Q4nx`（fused `qwen3_2b`） | `HostLmHead` Q8 VNNI | Q8 預設；50/50 exact smoke |
| **InternVL2.5-1B / GOT-OCR2** | `kQ8Bfp16`（fallback；`qkv_bias`） | Host vision / SAM attn | 待補 fused `qkv_bias` geometry |
| **Whisper-V3-Turbo** | `kQ8Bfp16` enc + `d=64` Flash + 融合 `QKV` | `HostQ8Mat` VNNI 4L dec + `Argmax(50258)` VNNI | Q4NX enc 實測中性（`852` vs `841 ms`） |
| **Qwen3-ASR 1.7B / Qwen3-TTS 1.7B** | `kQ8Bfp16`（禁用 Q4：cos `0.968` / `0.981`） | ASR `HostLmHead` Q8；TTS `PoolFor` vocoder/cache | 無 FLM sidecar |
| **D3-Decide** | 原生 NPU（`kQ8Bfp16`） | Group-wise g128 `HostLmHead` readout | 無 FLM sidecar |
| **EmbeddingGemma 2** | 可選 `bf16` / `q8` / `q4` | `PoolFor` + `npu_host_bf16.hpp` | 唯一提供三種量化選擇的 NPU 編碼器 |
| **bge-m3 / bge-reranker / Qwen3-Emb / Qwen3-Reranker** | `kQ8Bfp16`（GGUF 接受 `F32/F16/BF16/Q8_0`） | `PoolFor` + `npu_host_bf16.hpp` | `/admin` UI 鎖定為 Q8 |
| **FLUX.2-klein-4B / Z-Image-Turbo** | `kQ8Bfp16` DiT/TE（禁用 Q4：cos `0.853` / `0.975`） | **CPU `PoolFor` VAE**（快 1.89x / 1.97x） | — |
| **MOSS-Image-SFT** | `kQ8Bfp16` 預設（`MBUFO_MOSS_QUANT=q4` opt-in） | CPU VAE | — |

格式註冊表（`core/quant/quant_traits.hpp`）：`F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ2_XXS, MXFP4, ROCmFP4, ROCmFP4_FAST, ROCmFP3`。KV 快取：`f16`、`q8`、`k8v4`、`k4v8`、`q4`。
