# MBufo 支援模型清單與量化格式總表

> [English Version](MODEL_CATALOG.md) · **繁體中文版** · [简体中文版](MODEL_CATALOG.zh-CN.md)  
> 返回 [README](../README.zh-Hant.md) · 延伸閱讀：[啟動、`/admin` 與 MCP 設定指南](SETUP_AND_MCP.zh-Hant.md) · [Agent 用戶端設定](AGENT_CLIENTS.zh-Hant.md) · [各模型專屬調優目錄](models/README.md)

透過內建多模型路由器，單一 MBufo HTTP 端口即可統一託管下方列出的 21 個 GGUF 家族、4 個 GPU/HIP safetensors 家族（ASR、TTS、圖像、影音）以及 XDNA2 Strix Halo NPU 引擎。

各引擎的量化相容細節與載入檢查規則請參閱 [QUANT_FORMATS.md](QUANT_FORMATS.md)。

---

## 1. GPU / GGUF 與 Safetensors 模型家族

| 模型 | 參數量 | 投機草稿支援 | 特性與架構亮點 |
| --- | --- | --- | --- |
| **Qwen3.8 Flash-Next**（主力） | 125B-A6B MoE | MTP | ROCmFP4-FAST / UD-Q4_K_XL、Blocked-Q8 KV |
| **Qwen4 35B-A3B**（實驗性） | 35B-A3B MoE | MTP / DFlash2（可選 sidecar） | `qwen4exp`（融合 QKV/gate、beta/alpha、HC down_inject）、UD-Q4_K_M（推薦）/ MXFP4_MOE / Q8_0 / UD-Q4_K_XL + BF16 視覺、Blocked-Q8 KV |
| **Qwen3.8 27B** | 27B Dense | DFlash2（含 Q8） | 支援 Dense 與 MoE 路徑，推薦 UD-Q4_K_XL |
| **Gemma 4 26B-A4B** | 26B-A4B | MTP（F16 鏡像） | 具備原生 Tool 呼叫支援、SWA 共用 Q8 層 |
| **Gemma 4 E4B / E2B** | 4B / 2B 有效參數（逐層嵌入） | — | Q4_0 QAT；PLE（Q6_K gather）、共用 KV 層、WMMA 大 head prefill |
| **Gemma-4-12B** | 12B Dense | — | 支援 K-quant 預轉換與 WMMA Q8 Prefill |
| **Qwen3.5-35B-A3B** | 35B-A3B MoE | — | 支援 `qwen35moe` 架構路徑 |
| **Qwen3.6-35B-A3B** | 35B-A3B MoE | — | Q6_K→Q8_0 載入、Split-K MoE 解碼 |
| **Ornith-1.5-35B-A3B** | 35B-A3B MoE | — | `qwen35moe` 混合 SSM/Attention、ROCmFP4 / Q4_K_M + BF16 視覺（`width=2048`） |
| **Tiel-Coder / Cyber-Tiel-Coder-35B-A3B** | 35B-A3B MoE | MTP | 基於 Ornith-1.5（`qwen35moe`）之程式開發與去審查資安微調版；支援 Q3_K/Q4_K/Q5_K/Q6_K/Q8_0（`-GGUF-MTP`） |
| **GPT-OSS 20B / 120B** | 20B / 117B MoE | — | 原生 MXFP4 矩陣核心、120B 支援零拷貝串流 |
| **Muse Glimmer 30B** | 30B | DFlash（約 89%） | ATEM 工具呼叫、W8A8 / Q8_0 支援 |
| **Llama-3.1-8B** | 8B Dense | — | 標準 Dense GQA 支援 |
| **DeepSeek V4 Flash** | MoE（IQ2/Q2/Q8 混合 GGUF） | DSpark | MLA decode、ds4 一致 kernel、約 81 GiB 常駐 |
| **DeepSeek V4.1 Flash** | MoE（UD-IQ2_XXS GGUF + DSpark draft） | DSpark | MLA decode、Engram 層、串流 IQ1_S experts（component-cache claim）、wide prefill |
| **Qwen3.5 Dense（0.8B / 2B / 4B / 9B）** | 0.8–9B Dense | — | Hybrid Gated-DeltaNet/attention（`qwen35`）走 Qwen HIP runner；9B Q4_K_M 已實測（見 [MIXED_BATCH](MIXED_BATCH.md)）；4B 另有 GPU（mmproj）與 NPU vision 入口（見下） |
| **YuE2-3B** | 3B MoT | — | 音樂生成：ABC plan → semantic → acoustic flow matching → VAE vocoder；`serve audio-generation` + HTTP job API（`/v1/audio/generations`） |
| **Inkling-2-Mini** | 26B-A5.4B Loop-MoE | DSpark（BF16 / Q8_0）/ DFlash2（Q4_K_M）| 3x 循環核心 + `mmproj-BF16` 視覺、WMMA Split-K 驗證、原生 Tool Calling |
| **Laguna 2.1 (XS / S)** | 33B-A3B / 118B-A8B MoE | — | 1:3 全域（YaRN）/ SWA-512 雙 RoPE、per-head softplus gate、sigmoid+bias top-8/10 MoE + 共享專家 |
| **Qwen3-Embedding-0.6B** | 0.6B | — | 快取池化 Single-Prefill 執行器 |
| **bge-m3** | 0.6B XLM-R | — | CLS 池化、Q4_K_M 載入器、hipBLASLt 調優 |
| **EmbeddingGemma 2** | 約 0.3B Gemma-4 編碼器（文字路徑） | — | 雙向注意力：20 層滑動視窗（±512）與 4 層全域層（`head_dim` 256 / 512）、逐層輸入、平均池化、768 維輸出 |
| **bge-reranker-v2-m3** | Cross-Encoder | — | BERT 分派、多序列 Padding 批次加速 |
| **Qwen3-Reranker** | Cross-Encoder | — | Qwen 分派、共用 Rerank 評分頭 |
| **Qwen3-ASR 1.7B** | 1.7B | — | BF16 safetensors、決定性 greedy 解碼 |
| **Qwen3-TTS 12Hz 1.7B** | 1.7B | — | BF16 safetensors、F32 波形解碼器 |
| **Qwen-Image-2.1** | Diffusion transformer | — | BF16 safetensors、Qwen3-VL 提示編碼器、RGBA VAE |
| **MiniMax H3** | 50 區塊 BF16 transformer | — | HIP transformer、VisualVAE / AudioVAE、MP4 合成 |

---

## 2. ⚡ NPU 模型（XDNA2 Strix Halo NPU）

| 模型 | 參數量 | 格式／後端 | HTTP 路由 | 狀態 |
| --- | --- | --- | --- | --- |
| **D3-Lite / Nano / Mini / Turbo / Ultra** | 0.8B / 2B / 4B / — / — | Q4NX（flm NPU2） | `POST /v1/systemone` | ✅ 已上線（router 代理＋`/admin` 卡片；⚡ DECIDE 專用，大腦維持 CHAT） |
| **Whisper-V3-Turbo** | 0.8B | Q8（自有 NPU 引擎；flm Q4NX sidecar 仍可用） | `POST /v1/audio/transcriptions` | ✅ 已上線（`whisper-turbo-npu`；編碼器在 NPU，解碼器預設在 CPU，`MBUFO_WHISPER_DECODER=npu` 可還原） |
| **Qwen3-ASR 1.7B** | 1.7B | 僅 Q8（禁用 Q4，cos 0.968） | `POST /v1/audio/transcriptions` | ✅ 已上線（`qwen3-asr-1.7b-npu`；音訊塔、thinker 與 LM head GEMM 在 NPU） |
| **Qwen3-TTS 12Hz 1.7B** | 1.7B | 僅 Q8（禁用 Q4，cos 0.981） | `POST /v1/audio/speech` | ✅ 已上線（`qwen3-tts-1.7b-npu`，含 ICL 聲音複製；語音與說話人編碼器在 NPU） |
| **FLUX.2-klein-4B** | 4B DiT | 僅 Q8（禁用 Q4，cos 0.853） | `POST /v1/images/generations`、`/v1/images/edits` | ✅ 已上線（`flux2-klein-4b-npu`；E2E cos(pipe)=0.9485 q8） |
| **Z-Image-Turbo** | DiT | 僅 Q8（禁用 Q4，cos 0.975） | `POST /v1/images/generations`、`/v1/images/edits` | ✅ 已上線（`z-image-turbo-npu`；E2E cos(pipe)=0.9918 q8） |
| **MOSS-Image-SFT** | 42L DiT + Qwen3.5 TE | Q8 預設 / Q4（`MBUFO_MOSS_QUANT=q4`） | `POST /v1/images/generations`、`POST /v1/images/jobs` | ✅ Served（`serve image --backend npu`；TE/DiT 逐層 cos ≥0.999 host path） |
| **PP-OCRv5** | det + rec | Paddle 圖執行器（卷積／矩陣乘在主機，長序列注意力在 NPU） | `POST /v1/ocr` | ✅ 已上線（`ppocrv5-npu`；可於 `/admin` 載入，並提供 MCP `mbufo_ocr`） |
| **GOT-OCR2** | SAM ViT + 0.5B LM | 圖執行器 + NPU Q8 解碼器 | `POST /v1/ocr` | ✅ 已上線（`got-ocr2-npu`；可於 `/admin` 載入，並提供 MCP `mbufo_ocr`） |
| **InternVL2.5-1B** | 0.3B ViT + 0.5B LM | 圖執行器 + NPU Q8 解碼器 | `POST /v1/vision` | ✅ 已上線（`internvl2.5-1b-npu`；可於 `/admin` 載入，並提供 MCP `mbufo_vision`） |
| **Qwen3-VL-2B** | ViT + 2B LM | 圖執行器 + NPU Q8 解碼器 | `POST /v1/vision` | ✅ 已上線（`qwen3-vl-2b-npu`；可於 `/admin` 載入，並提供 MCP `mbufo_vision`） |
| **Qwen3.5-4B** | 24L ViT + hybrid 4B LM | Graph runner + NPU Q4NX decoder | `POST /v1/vision` | ✅ Served（`qwen3.5-4b-npu`；admin-loadable） |
| **Qwen3.5-2B** | 24L ViT + hybrid 2B LM | Graph runner + NPU Q8 decoder | `POST /v1/vision` | ✅ 已上線（`qwen3.5-2b-npu`；admin-loadable） |
| **Qwen3.5-4B Claude-4.6-Opus Distilled v2** | 24L ViT + hybrid 4B LM（推理蒸餾） | Graph runner（原廠 vision bundle）+ NPU Q4NX decoder | `POST /v1/vision` | ✅ 已上線（`qwen3.5-4b-opus-distilled-npu`；admin-loadable） |
| **LFM3-VL-2B** | conv/attn ViT + LFM3 2B LM | Host FP32 vision + NPU Q4NX decoder；GPU HIP GGUF（text + mmproj；Q8_0 約 4933 pp / 85 tg tok/s） | `POST /v1/vision`；GPU OpenAI chat | ✅ Served（`lfm3-vl-2b-npu`；admin-loadable）／GPU `serve llm --mmproj` |
| **SigLIP base / so400m** | 視覺塔 | 圖執行器，NPU 注意力 | `POST /v1/embeddings` | ✅ 已上線（`siglip-base-npu`、`siglip-so400m-npu`；影像向量嵌入 + MCP `mbufo_embed`） |
| **EmbeddingGemma 2** | 約 0.3B | Q8 bfp16ebs8（算子圖）/ Q4 q4nx | `/v1/embeddings`（NPU lane） | 🧪 較長輸入走 NPU；128 token 以內由主機 fp32 孿生模型服務（`MBUFO_EMB_CPU_MAX_TOKENS`） |
| **bge-m3** | 0.6B XLM-R | Q8（算子圖） | `/v1/embeddings`（NPU lane） | 🧪 較長輸入走 NPU；12 token 以內走主機孿生模型（編碼器 cos 0.999924） |
| **bge-reranker-v2-m3** | Cross-Encoder | Q8（算子圖） | `/v1/reranking`（NPU lane） | 🧪 執行期已驗證（評分差約 1e-5） |

各模型專屬指南與實測資料夾：[docs/models/README.md](models/README.md)。

---

## 3. 支援的量化格式

各引擎均直接讀取 GGUF；下表為各引擎接受的格式（不在清單內的格式會在載入時連同張量名稱一併拒絕，絕不會被當成其他格式解碼）。細節、限制與各組合的驗證方式見 [QUANT_FORMATS.md](QUANT_FORMATS.md)。

| 引擎 | 稠密／注意力權重 | 路由專家 |
| --- | --- | --- |
| **Qwen 27B / Qwen3.5-3.6 MoE** | Q8_0、Q4_K、Q5_K、Q6_K、Q3_K、IQ4_NL、IQ4_XS、IQ3_S、ROCmFP4、ROCmFP4_FAST、BF16 / F32（不接受 F16；投影另接受 Q8_K） | Q4_0、Q4_1、Q5_0、Q5_1、Q8_0、Q2_K、Q4_K、Q5_K、Q6_K、IQ2_XXS、MXFP4、ROCmFP4、ROCmFP4_FAST |
| **Qwen3.8 Flash-Next** | 原生：Q8_0、Q6_K、ROCmFP4 / FAST、MXFP4、F16 / BF16 / F32；載入時轉為 Q8_0：Q4_K、Q5_K、Q4_0、Q4_1、Q5_0、Q5_1、Q2_K、Q3_K、IQ4_XS、IQ4_NL | Q4_K、Q5_K、Q6_K、Q5_1、Q8_0、Q4_0、Q3_K、Q2_K、ROCmFP4_FAST、MXFP4 |
| **Qwen4-35B-A3B**（`qwen4exp`，使用 Flash-Next 引擎） | 同 Flash-Next | 同 Flash-Next，另加 IQ4_XS（載入為 Q4_0） |
| **Gemma 4（26B-A4B、E4B、E2B、12B）** | Q4_0、Q8_0、Q4_K、Q5_K、Q6_K、F16 / BF16 / F32 | 同左（Q4_0 走快速 MoE 路徑） |
| **GPT-OSS 20B / 120B** | Q8_0、Q5_0、Q4_K 及 F16 / BF16 / F32 注意力 | MXFP4（原生）、Q4_0、Q8_0、Q5_1（K 系列無法編碼其 2880 寬的專家） |
| **Muse Glimmer、Llama-3.1** | Q4_0、Q8_0、Q4_K、Q5_K、Q6_K、F16 / BF16 / F32 | - |
| **DeepSeek V4 Flash** | 已發布的 IQ2_XXS / Q2_K / Q8_0 混合配方 | IQ2_XXS、Q2_K、Q4_K |
| **Inkling-2-Mini** | 保留 Q8_0、Q4_K、Q5_K、Q6_K；其他格式（BF16、F32 等）轉為 F16 | NVFP4→Q4_0；保留 Q4_0、Q8_0；Q4_K、Q5_K、Q6_K→Q8_0 |
| **Laguna 2.1（XS / S）** | Q4_K_M 版本；BF16 於載入時轉 F16 | Q6_K 專家 down 於載入時轉 Q8_0 |
| **bge-m3、bge-reranker-v2-m3** | F32 / F16 / BF16；投影另接受 Q4_K、Q5_K、Q6_K、Q8_0 | - |
| **Qwen3-Embedding、Qwen3-Reranker（NPU lane）** | F32 / F16 / BF16 / Q8_0 | - |
| **EmbeddingGemma 2** | BF16（由 `tools/convert/embeddinggemma2_to_gguf.py` 產生 GGUF） | - |

嵌入查表、行反量化、行點積核心與主機端反量化器共用同一份格式註冊表（`core/quant/quant_traits.hpp`）：F32、F16、BF16、Q4_0、Q4_1、Q5_0、Q5_1、Q8_0、Q2_K、Q3_K、Q4_K、Q5_K、Q6_K、IQ4_NL、IQ4_XS、IQ2_XXS、MXFP4、ROCmFP4、ROCmFP4_FAST、ROCmFP3。KV 快取支援 F16、分塊 INT8（`q8`）及緊湊 4-bit 佈局（`k8v4`、`k4v8`、`q4`）。
