# MBufo 支持模型清单与量化格式总表

> [English Version](MODEL_CATALOG.md) · [繁體中文版](MODEL_CATALOG.zh-Hant.md) · **简体中文版**  
> 返回 [README](../README.zh-CN.md) · 延伸阅读：[启动、`/admin` 与 MCP 配置指南](SETUP_AND_MCP.zh-CN.md) · [Agent 客户端配置](AGENT_CLIENTS.zh-CN.md) · [各模型专属调优目录](models/README.md)

通过内置多模型路由器，单一 MBufo HTTP 端口即可统筹托管下方列出的 21 个 GGUF 家族、4 个 GPU/HIP safetensors 家族（ASR、TTS、图像、音视频）以及 XDNA2 Strix Halo NPU 引擎。

各引擎的量化兼容细节与加载检查规则请参阅 [QUANT_FORMATS.md](QUANT_FORMATS.md)。

---

## 1. GPU / GGUF 与 Safetensors 模型家族

| 模型 | 参数量 | 投机草稿支持 | 特性与架构亮点 |
| --- | --- | --- | --- |
| **Qwen3.8 Flash-Next**（主力） | 125B-A6B MoE | MTP | ROCmFP4-FAST / UD-Q4_K_XL、Blocked-Q8 KV |
| **Qwen4 35B-A3B**（实验性） | 35B-A3B MoE | MTP / DFlash2（可选 sidecar） | `qwen4exp`（融合 QKV/gate、beta/alpha、HC down_inject）、UD-Q4_K_M（推荐）/ MXFP4_MOE / Q8_0 / UD-Q4_K_XL + BF16 视觉、Blocked-Q8 KV |
| **Qwen3.8 27B** | 27B Dense | DFlash2（含 Q8） | 支持 Dense 与 MoE 路径，推荐 UD-Q4_K_XL |
| **Gemma 4 26B-A4B** | 26B-A4B | MTP（F16 镜像） | 具备原生 Tool 调用支持、SWA 共用 Q8 层 |
| **Gemma 4 E4B / E2B** | 4B / 2B 有效参数（逐层嵌入） | — | Q4_0 QAT；PLE（Q6_K gather）、共用 KV 层、WMMA 大 head prefill |
| **Gemma-4-12B** | 12B Dense | — | 支持 K-quant 预转换与 WMMA Q8 Prefill |
| **Qwen3.5-35B-A3B** | 35B-A3B MoE | — | 支持 `qwen35moe` 架构路径 |
| **Qwen3.6-35B-A3B** | 35B-A3B MoE | — | Q6_K→Q8_0 加载、Split-K MoE 解码 |
| **Ornith-1.5-35B-A3B** | 35B-A3B MoE | — | `qwen35moe` 混合 SSM/Attention、ROCmFP4 / Q4_K_M + BF16 视觉（`width=2048`） |
| **Tiel-Coder / Cyber-Tiel-Coder-35B-A3B** | 35B-A3B MoE | MTP | 基于 Ornith-1.5（`qwen35moe`）的编程开发与去审查安全微调版；支持 Q3_K/Q4_K/Q5_K/Q6_K/Q8_0（`-GGUF-MTP`） |
| **GPT-OSS 20B / 120B** | 20B / 117B MoE | — | 原生 MXFP4 矩阵核心、120B 支持零拷贝流式 |
| **Muse Glimmer 30B** | 30B | DFlash（约 89%） | ATEM 工具调用、W8A8 / Q8_0 支持 |
| **Llama-3.1-8B** | 8B Dense | — | 标准 Dense GQA 支持 |
| **DeepSeek V4 Flash** | MoE（IQ2/Q2/Q8 混合 GGUF） | DSpark | MLA decode、ds4 一致 kernel、约 81 GiB 常驻 |
| **DeepSeek V4.1 Flash** | MoE（UD-IQ2_XXS GGUF + DSpark draft） | DSpark | MLA decode、Engram 层、流式 IQ1_S experts（component-cache claim）、wide prefill |
| **Qwen3.5 Dense（0.8B / 2B / 4B / 9B）** | 0.8–9B Dense | — | Hybrid Gated-DeltaNet/attention（`qwen35`）走 Qwen HIP runner；9B Q4_K_M 已实测（见 [MIXED_BATCH](MIXED_BATCH.md)）；4B 另有 GPU（mmproj）与 NPU vision 入口（见下） |
| **YuE2-3B** | 3B MoT | — | 音乐生成：ABC plan → semantic → acoustic flow matching → VAE vocoder；`serve audio-generation` + HTTP job API（`/v1/audio/generations`） |
| **Inkling-2-Mini** | 26B-A5.4B Loop-MoE | DSpark（BF16 / Q8_0）/ DFlash2（Q4_K_M）| 3x 循环核心 + `mmproj-BF16` 视觉、WMMA Split-K 验证、原生 Tool Calling |
| **Laguna 2.1 (XS / S)** | 33B-A3B / 118B-A8B MoE | — | 1:3 全局（YaRN）/ SWA-512 双 RoPE、per-head softplus gate、sigmoid+bias top-8/10 MoE + 共享专家 |
| **Qwen3-Embedding-0.6B** | 0.6B | — | 缓存池化 Single-Prefill 执行器 |
| **bge-m3** | 0.6B XLM-R | — | CLS 池化、Q4_K_M 加载器、hipBLASLt 调优 |
| **EmbeddingGemma 2** | 约 0.3B Gemma-4 编码器（文本路径） | — | 双向注意力：20 层滑动窗口（±512）与 4 层全局层（`head_dim` 256 / 512）、逐层输入、平均池化、768 维输出 |
| **bge-reranker-v2-m3** | Cross-Encoder | — | BERT 分派、多序列 Padding 批次加速 |
| **Qwen3-Reranker** | Cross-Encoder | — | Qwen 分派、共用 Rerank 评分头 |
| **Qwen3-ASR 1.7B** | 1.7B | — | BF16 safetensors、决定性 greedy 解码 |
| **Qwen3-TTS 12Hz 1.7B** | 1.7B | — | BF16 safetensors、F32 波形解码器 |
| **Qwen-Image-2.1** | Diffusion transformer | — | BF16 safetensors、Qwen3-VL 提示编码器、RGBA VAE |
| **MiniMax H3** | 50 区块 BF16 transformer | — | HIP transformer、VisualVAE / AudioVAE、MP4 合成 |

---

## 2. ⚡ NPU 模型（XDNA2 Strix Halo NPU）

| 模型 | 参数量 | 格式／后端 | HTTP 路由 | 状态 |
| --- | --- | --- | --- | --- |
| **D3-Lite / Nano / Mini / Turbo / Ultra** | 0.8B / 2B / 4B / — / — | Q4NX（flm NPU2） | `POST /v1/systemone` | ✅ 已上线（router 代理＋`/admin` 卡片；⚡ DECIDE 专用，大脑维持 CHAT） |
| **Whisper-V3-Turbo** | 0.8B | Q8（自有 NPU 引擎；flm Q4NX sidecar 仍可用） | `POST /v1/audio/transcriptions` | ✅ 已上线（`whisper-turbo-npu`；编码器在 NPU，解码器预设在 CPU，`MBUFO_WHISPER_DECODER=npu` 可还原） |
| **Qwen3-ASR 1.7B** | 1.7B | 仅 Q8（禁用 Q4，cos 0.968） | `POST /v1/audio/transcriptions` | ✅ 已上线（`qwen3-asr-1.7b-npu`；音频塔、thinker 与 LM head GEMM 在 NPU） |
| **Qwen3-TTS 12Hz 1.7B** | 1.7B | 仅 Q8（禁用 Q4，cos 0.981） | `POST /v1/audio/speech` | ✅ 已上线（`qwen3-tts-1.7b-npu`，含 ICL 声音克隆；语音与说话人编码器在 NPU） |
| **FLUX.2-klein-4B** | 4B DiT | 仅 Q8（禁用 Q4，cos 0.853） | `POST /v1/images/generations`、`/v1/images/edits` | ✅ 已上线（`flux2-klein-4b-npu`；E2E cos(pipe)=0.9485 q8） |
| **Z-Image-Turbo** | DiT | 仅 Q8（禁用 Q4，cos 0.975） | `POST /v1/images/generations`、`/v1/images/edits` | ✅ 已上线（`z-image-turbo-npu`；E2E cos(pipe)=0.9918 q8） |
| **MOSS-Image-SFT** | 42L DiT + Qwen3.5 TE | Q8 默认 / Q4（`MBUFO_MOSS_QUANT=q4`） | `POST /v1/images/generations`、`POST /v1/images/jobs` | ✅ Served（`serve image --backend npu`；TE/DiT 逐层 cos ≥0.999 host path） |
| **PP-OCRv5** | det + rec | Paddle 图执行器（卷积／矩阵乘在主机，长序列注意力在 NPU） | `POST /v1/ocr` | ✅ 已上线（`ppocrv5-npu`；可于 `/admin` 加载，并提供 MCP `mbufo_ocr`） |
| **GOT-OCR2** | SAM ViT + 0.5B LM | 图执行器 + NPU Q8 解码器 | `POST /v1/ocr` | ✅ 已上线（`got-ocr2-npu`；可于 `/admin` 加载，并提供 MCP `mbufo_ocr`） |
| **InternVL2.5-1B** | 0.3B ViT + 0.5B LM | 图执行器 + NPU Q8 解码器 | `POST /v1/vision` | ✅ 已上线（`internvl2.5-1b-npu`；可于 `/admin` 加载，并提供 MCP `mbufo_vision`） |
| **Qwen3-VL-2B** | ViT + 2B LM | 图执行器 + NPU Q8 解码器 | `POST /v1/vision` | ✅ 已上线（`qwen3-vl-2b-npu`；可于 `/admin` 加载，并提供 MCP `mbufo_vision`） |
| **Qwen3.5-4B** | 24L ViT + hybrid 4B LM | Graph runner + NPU Q4NX decoder | `POST /v1/vision` | ✅ Served（`qwen3.5-4b-npu`；admin-loadable） |
| **Qwen3.5-2B** | 24L ViT + hybrid 2B LM | Graph runner + NPU Q8 decoder | `POST /v1/vision` | ✅ 已上线（`qwen3.5-2b-npu`；admin-loadable） |
| **Qwen3.5-4B Claude-4.6-Opus Distilled v2** | 24L ViT + hybrid 4B LM（推理蒸馏） | Graph runner（原厂 vision bundle）+ NPU Q4NX decoder | `POST /v1/vision` | ✅ 已上线（`qwen3.5-4b-opus-distilled-npu`；admin-loadable） |
| **LFM3-VL-2B** | conv/attn ViT + LFM3 2B LM | Host FP32 vision + NPU Q4NX decoder；GPU HIP GGUF（text + mmproj；Q8_0 约 4933 pp / 85 tg tok/s） | `POST /v1/vision`；GPU OpenAI chat | ✅ Served（`lfm3-vl-2b-npu`；admin-loadable）／GPU `serve llm --mmproj` |
| **SigLIP base / so400m** | 视觉塔 | 图执行器，NPU 注意力 | `POST /v1/embeddings` | ✅ 已上线（`siglip-base-npu`、`siglip-so400m-npu`；图像向量嵌入 + MCP `mbufo_embed`） |
| **EmbeddingGemma 2** | 约 0.3B | Q8 bfp16ebs8（算子图）/ Q4 q4nx | `/v1/embeddings`（NPU lane） | 🧪 较长输入走 NPU；128 token 以内由主机 fp32 孪生模型服务（`MBUFO_EMB_CPU_MAX_TOKENS`） |
| **bge-m3** | 0.6B XLM-R | Q8（算子图） | `/v1/embeddings`（NPU lane） | 🧪 较长输入走 NPU；12 token 以内走主机孪生模型（编码器 cos 0.999924） |
| **bge-reranker-v2-m3** | Cross-Encoder | Q8（算子图） | `/v1/reranking`（NPU lane） | 🧪 执行期已验证（评分差约 1e-5） |

各模型专属指南与实测目录：[docs/models/README.md](models/README.md)。

---

## 3. 支持的量化格式

各引擎均直接读取 GGUF；下表为各引擎接受的格式（不在清单内的格式会在加载时连同张量名称一并拒绝，绝不会被当成其他格式解码）。细节、限制与各组合的验证方式见 [QUANT_FORMATS.md](QUANT_FORMATS.md)。

| 引擎 | 稠密／注意力权重 | 路由专家 |
| --- | --- | --- |
| **Qwen 27B / Qwen3.5-3.6 MoE** | Q8_0、Q4_K、Q5_K、Q6_K、Q3_K、IQ4_NL、IQ4_XS、IQ3_S、ROCmFP4、ROCmFP4_FAST、BF16 / F32（不接受 F16；投影另接受 Q8_K） | Q4_0、Q4_1、Q5_0、Q5_1、Q8_0、Q2_K、Q4_K、Q5_K、Q6_K、IQ2_XXS、MXFP4、ROCmFP4、ROCmFP4_FAST |
| **Qwen3.8 Flash-Next** | 原生：Q8_0、Q6_K、ROCmFP4 / FAST、MXFP4、F16 / BF16 / F32；加载时转为 Q8_0：Q4_K、Q5_K、Q4_0、Q4_1、Q5_0、Q5_1、Q2_K、Q3_K、IQ4_XS、IQ4_NL | Q4_K、Q5_K、Q6_K、Q5_1、Q8_0、Q4_0、Q3_K、Q2_K、ROCmFP4_FAST、MXFP4 |
| **Qwen4-35B-A3B**（`qwen4exp`，使用 Flash-Next 引擎） | 同 Flash-Next | 同 Flash-Next，另加 IQ4_XS（加载为 Q4_0） |
| **Gemma 4（26B-A4B、E4B、E2B、12B）** | Q4_0、Q8_0、Q4_K、Q5_K、Q6_K、F16 / BF16 / F32 | 同左（Q4_0 走快速 MoE 路径） |
| **GPT-OSS 20B / 120B** | Q8_0、Q5_0、Q4_K 及 F16 / BF16 / F32 注意力 | MXFP4（原生）、Q4_0、Q8_0、Q5_1（K 系列无法编码其 2880 宽的专家） |
| **Muse Glimmer、Llama-3.1** | Q4_0、Q8_0、Q4_K、Q5_K、Q6_K、F16 / BF16 / F32 | - |
| **DeepSeek V4 Flash** | 已发布的 IQ2_XXS / Q2_K / Q8_0 混合配方 | IQ2_XXS、Q2_K、Q4_K |
| **Inkling-2-Mini** | 保留 Q8_0、Q4_K、Q5_K、Q6_K；其他格式（BF16、F32 等）转为 F16 | NVFP4→Q4_0；保留 Q4_0、Q8_0；Q4_K、Q5_K、Q6_K→Q8_0 |
| **Laguna 2.1（XS / S）** | Q4_K_M 版本；BF16 于加载时转 F16 | Q6_K 专家 down 于加载时转 Q8_0 |
| **bge-m3、bge-reranker-v2-m3** | F32 / F16 / BF16；投影另接受 Q4_K、Q5_K、Q6_K、Q8_0 | - |
| **Qwen3-Embedding、Qwen3-Reranker（NPU lane）** | F32 / F16 / BF16 / Q8_0 | - |
| **EmbeddingGemma 2** | BF16（由 `tools/convert/embeddinggemma2_to_gguf.py` 生成 GGUF） | - |

嵌入查表、行反量化、行点积内核与主机端反量化器共用同一份格式注册表（`core/quant/quant_traits.hpp`）：F32、F16、BF16、Q4_0、Q4_1、Q5_0、Q5_1、Q8_0、Q2_K、Q3_K、Q4_K、Q5_K、Q6_K、IQ4_NL、IQ4_XS、IQ2_XXS、MXFP4、ROCmFP4、ROCmFP4_FAST、ROCmFP3。KV 缓存支持 F16、分块 INT8（`q8`）及紧凑 4-bit 布局（`k8v4`、`k4v8`、`q4`）。
