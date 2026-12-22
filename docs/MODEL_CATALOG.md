# MBufo Model Catalog & Supported Quantization Formats

> **English** · [繁體中文版](MODEL_CATALOG.zh-Hant.md) · [简体中文版](MODEL_CATALOG.zh-CN.md)  
> Back to [README](../README.md) · See also: [Setup, `/admin` & MCP Guide](SETUP_AND_MCP.md) · [Agent Clients](AGENT_CLIENTS.md) · [Benchmarks](BENCHMARKS.md) · [NPU Playbook](NPU_HETEROGENEOUS_PLAYBOOK.md)

A single MBufo HTTP port routes across **34 `model_mapping.json` entries** (`27` GGUF, `28` `gpu_hip`-capable, `11` `npu`-capable) plus the **10 in-process NPU vision/OCR/image safetensors cards** listed below.

Routing is strictly **artifact-driven** (`gpu_hip` / `npu` / `npu_sidecar`); see [QUANT_FORMATS.md](QUANT_FORMATS.md) for loader rules.

---

## 1. GPU (HIP) — GGUF & Safetensors Model Families

| Model | Parameters | Speculative Draft | Backend / Format | Supported Quantization |
| --- | --- | --- | --- | --- |
| **Mistral 5 Nano 95B-A7B** | 95B-A7B MoE | MTP | `gpu_hip` GGUF + `mmproj` | Dense/Attn: Q8_0, Q4_K, Q6_K, F16, F32; Experts: MXFP4, Q4_K (rec. MXFP4_MOE); certified: MXFP4_MOE, UD-Q4_K_XL |
| **Qwen4 35B-A3B** | 35B-A3B MoE | MTP | `gpu_hip` GGUF + `mmproj` | Dense/Attn: Q8_0, Q6_K, ROCmFP4, ROCmFP4_FAST, MXFP4, F16, BF16, F32, Q4_K, Q5_K, Q4_0, Q4_1, Q5_0, Q2_K, Q3_K, IQ4_XS, IQ4_NL; Experts: ROCmFP4_FAST, MXFP4, Q4_K, Q5_K, Q6_K, Q5_1, Q8_0, Q4_0, Q3_K, Q2_K, IQ4_XS (rec. UD-Q4_K_M); certified: MXFP4, Q4_K_M, Q8_0 |
| **Inkling-2-Mini** | 128x1.8B MoE | DSpark | `gpu_hip` GGUF + `mmproj` | Dense/Attn: UD-Q4_K_M, UD-Q4_K_XL, UD-Q8_K_XL, UD-Q3_K_XL, UD-Q2_K_XL, UD-IQ4_XS, UD-IQ3_XXS, UD-IQ2_XXS, UD-IQ1_S, UD-IQ1_M, Q8_0, BF16; Experts: Q5_K, Q8_0, NVFP4 (rec. UD-Q4_K_M); certified: UD-Q4_K_M |
| **LFM3-VL-2B** | 2B hybrid (conv+attention) | — | `gpu_hip` GGUF + `mmproj` | ✅ **Fixed** (`all_fused` `defer_win` + `attn_min_k` guard); chart PASS |
| **EmbeddingGemma 2** | ~0.3B (24L, H=512, F=2048, out=768) | — | `gpu_hip` GGUF (also NPU) | ✅ **`75.7 ms`** vs FLM **`170.7 ms` (2.25x faster)** |
| **Qwen-Image-2.1** | Diffusion Transformer | — | `gpu_hip` Safetensors | Dense/Attn: BF16 (rec. BF16); certified: BF16 |
| **Ornith-1.5-35B-A3B** | 35B-A3B MoE + BF16 Vision | — | `gpu_hip` GGUF + `mmproj` | Dense/Attn: ROCmFP4, Q4_K_M, Q8_0, BF16; Experts: ROCmFP4, Q4_K_M, Q8_0 (rec. ROCmFP4); certified: ROCmFP4 |
| **Tiel-Coder / Cyber-Tiel-Coder-35B-A3B** | 35B-A3B MoE | MTP | `gpu_hip` GGUF | Dense/Attn: Q3_K, Q4_K, Q5_K, Q6_K, Q8_0 (rec. Q4_K_M); certified: Q4_K_M |
| **Qwen3.8 Flash-Next (Primary)** | 125B-A6B MoE | MTP | `gpu_hip` GGUF + `mmproj` | Dense/Attn: Q8_0, Q6_K, ROCmFP4, ROCmFP4_FAST, MXFP4, F16, BF16, F32, Q4_K, Q5_K, Q4_0, Q4_1, Q5_0, Q2_K, Q3_K, IQ4_XS, IQ4_NL; Experts: ROCmFP4_FAST, MXFP4, Q4_K, Q5_K, Q6_K, Q5_1, Q8_0, Q4_0, Q3_K, Q2_K (rec. ROCmFP4-FAST); certified: ROCmFP4_FAST, MXFP4, UD-Q4_K_XL, ROCmFP4 |
| **Muse Glimmer 30B** | 30B | DFlash2 | `gpu_hip` GGUF + `mmproj` | Dense/Attn: BF16, F16, F32, IQ2_S, IQ3_S, IQ3_XXS, Q2_K, Q4_0, Q4_K, Q5_K, Q6_K, Q8_0, W8A8 (rec. UD-Q4_K_XL); certified: UD-Q4_K_XL, UD-Q2_K_XL |
| **Qwen3.8 27B** | 27B Dense | DFlash2 | `gpu_hip` GGUF + `mmproj` | Dense/Attn: UD-Q4_K_XL, Q8_0, Q4_K, Q5_K, Q6_K, Q3_K, IQ4_NL, IQ4_XS, IQ3_S, ROCmFP4, ROCmFP4_FAST, F16, BF16, F32 (rec. UD-Q4_K_XL); certified: UD-Q4_K_XL, ROCmFP4, ROCmFP4_FAST |
| **MiniMax H3 FL2VA** | 50-block BF16 Transformer | — | `gpu_hip` Safetensors | Dense/Attn: BF16 (rec. BF16); certified: BF16 |
| **Laguna-S-2.1** | 118B-A8B MoE | — | `gpu_hip` GGUF | Dense/Attn: Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16, F32; Experts: Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, Q5_1 (rec. Q4_K_M); certified: Q4_K_M |
| **Laguna-XS-2.1** | 33B-A3B MoE | — | `gpu_hip` GGUF | Dense/Attn: Q4_K, Q5_K, Q6_K, Q8_0, F16, BF16, F32; Experts: Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, Q5_1 (rec. Q4_K_M); certified: Q4_K_M |
| **DeepSeek V4 Flash** | MoE (~81 GiB resident) | DSpark | `gpu_hip` GGUF | Dense/Attn: IQ2_XXS, Q2_K, Q8_0 (rec. IQ2_XXS-mix); certified: IQ2_XXS-mix |
| **Qwen3.6-35B-A3B** | 35B-A3B MoE | — | `gpu_hip` GGUF | Dense/Attn: UD-Q4_K_XL, Q8_0, Q4_K, Q5_K, Q6_K, ROCmFP4, ROCmFP4_FAST, F16, BF16, F32; Experts: UD-Q4_K_XL, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, MXFP4, ROCmFP4, ROCmFP4_FAST (rec. UD-Q4_K_XL); certified: UD-Q4_K_XL, ROCmFP4, ROCmFP4_FAST, MXFP4 |
| **Gemma 4 26B-A4B** | 26B-A4B MoE | MTP | `gpu_hip` GGUF | Dense/Attn: Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16, F32 (rec. Q4_0); certified: Q4_0 |
| **Gemma 4 E4B** | 4B effective | — | `gpu_hip` GGUF | Dense/Attn: Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16, F32 (rec. Q4_0); certified: Q4_0 |
| **Gemma 4 E2B** | 2B effective | — | `gpu_hip` GGUF | Dense/Attn: Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16, F32 (rec. Q4_0); certified: Q4_0 |
| **Gemma 4 12B** | 12B Dense | — | `gpu_hip` GGUF | Dense/Attn: Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16, F32 (rec. Q4_K_M); certified: Q4_K_M |
| **Qwen3.5-4B** | 4B dense hybrid | — | `gpu_hip` GGUF + `mmproj` | ✅ **TG 17.39 tok/s (beats FLM `17.24`)**; Win 6-BO verified |
| **Qwen3.5-35B-A3B** | 35B-A3B MoE | — | `gpu_hip` GGUF + `mmproj` | Dense/Attn: Q8_0, Q4_K, Q5_K, Q6_K, Q3_K, IQ4_NL, IQ4_XS, IQ3_S, ROCmFP4, ROCmFP4_FAST, F16, BF16, F32; Experts: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, MXFP4, ROCmFP4, ROCmFP4_FAST (rec. UD-Q4_K_XL); certified: UD-Q4_K_XL, ROCmFP4, ROCmFP4_FAST, MXFP4 |
| **GPT-OSS 120B** | 117B MoE | — | `gpu_hip` GGUF | Dense/Attn: Q8_0, Q5_0, Q4_K, F16, BF16, F32; Experts: MXFP4, Q4_0, Q8_0, Q5_1 (rec. MXFP4); certified: MXFP4 |
| **GPT-OSS 20B** | 20B MoE | — | `gpu_hip` GGUF | Dense/Attn: Q8_0, Q5_0, Q4_K, F16, BF16, F32; Experts: MXFP4, Q4_0, Q8_0, Q5_1 (rec. MXFP4); certified: Q4_K_M |
| **Qwen3-Reranker-0.6B** | Cross-Encoder (0.6B) | — | `gpu_hip` GGUF (also NPU) | Dense/Attn: Q8_0, Q4_K_M, F16 (rec. Q8_0); certified: Q8_0 |
| **Qwen3-Embedding-0.6B** | 0.6B | — | `gpu_hip` GGUF (also NPU) | Dense/Attn: Q8_0, Q4_K_M, F16 (rec. Q8_0); certified: Q8_0 |
| **bge-m3** | 0.6B XLM-R | — | `gpu_hip` GGUF (also NPU) | ✅ **`59.9 ms`** warm (`dim=1024`) |
| **bge-reranker-v2-m3** | Cross-Encoder | — | `gpu_hip` GGUF (also NPU) | ✅ **`144.0 ms`** warm (3 docs) |
| **Llama-3.1-8B** | 8B Dense | — | `gpu_hip` GGUF | Dense/Attn: Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16, F32 (rec. Q8_0); certified: Q8_0 |
---

## 2. ⚡ NPU (+ CPU Heterogeneous, XDNA2)

All entries below run **natively in-process** (or via MBufo's own `serve <modality>` child process — **FLM sidecars for Whisper and D3 have been removed**). Default host LM-head quantization uses shared `HostLmHead` (`npu_host_lm_head.hpp`, AVX-512 VNNI); `MBUFO_NPU_Q4_HEAD=1` enables `G=64` Q4 VNNI for Qwen3.5.

| Model | Params | Supported Quantization | Model Type | Status |
| --- | --- | --- | --- | --- |
| **Qwen3.5-2B** | 2B hybrid | Disk: BF16 (safetensors on disk); NPU quant: q8_bfp16 (NPU load-time quant) (q8); rec. q8_bfp16; certified: q8_bfp16 | Chat / Vision (VLM) | ✅ **PP +11.0% / TG +40.1% vs FLM v1.0.16** (`39.73 tok/s`) |
| **Qwen3.5-4B** | 4B hybrid | Disk: BF16 (safetensors on disk); NPU quant: q8_bfp16 (NPU load-time quant) (q8); rec. q8_bfp16; certified: q8_bfp16 | Chat / Vision (VLM) | ✅ **TG 17.39 tok/s (beats FLM `17.24`)**; Win 6-BO verified |
| **Qwen3.5-4B Opus-Distilled v2** | 4B hybrid | Disk: BF16 (safetensors on disk); NPU quant: q8_bfp16 (NPU load-time quant) (q8); rec. q8_bfp16; certified: q8_bfp16 | Chat / Vision (VLM) | ✅ **TG 17.42 tok/s** (PP `595 ms`, chart PASS) |
| **Qwen3-VL-2B** | ViT + 2B LM | Disk: BF16 (safetensors on disk); NPU quant: q8_bfp16 (NPU load-time quant) (q8); rec. q8_bfp16; certified: q8_bfp16 | Chat / Vision (VLM) | ✅ **TG 31.17 tok/s**, no garble (`50/50` smoke) |
| **InternVL2.5-1B** | 0.3B ViT + 0.5B LM | Disk: BF16 (safetensors on disk); NPU quant: q8_bfp16 (NPU load-time quant) (q8); rec. q8_bfp16; certified: q8_bfp16 | Chat / Vision (VLM) | ✅ Validated (`39/50` exact, count `15/15`) |
| **LFM3-VL-2B** | ViT + 2B LM | Host FP32 vision tower; LM kQ4Q4nx (NPU) | Chat / Vision (VLM) | ✅ **Fixed** (`all_fused` `defer_win` + `attn_min_k` guard); chart PASS |
| **GOT-OCR2** | SAM ViT + 0.5B LM | Disk: BF16 (safetensors on disk); NPU quant: q4_q4nx (NPU load-time quant) (q4); rec. q4_q4nx; certified: q4_q4nx | OCR | ✅ Validated (CER `8.98%` vs ref `9.10%`) |
| **PP-OCRv5** | det + rec | Disk: FP32 (Paddle graph on disk), NPU graph attn >=600 tokens; rec. FP32 + NPU graph; certified: FP32 | OCR | ✅ Validated (rec CER `1.63%`, ~`2.7 s`/page) |
| **Whisper-V3-Turbo** | 0.8B | Disk: Q5_0; rec. Q5_0; certified: Q5_0 | ASR (speech-to-text) | ✅ **Cold 1.93x faster / warm tied vs FLM v1.0.16** (`1,128 ms`) |
| **Qwen3-ASR 1.7B** | 1.7B | Disk: BF16; NPU quant: q8_bfp16, q4_q4nx (q8); rec. BF16; certified: BF16 | ASR (speech-to-text) | ✅ **`1,176 ms`** warm (`head 76 ms`, RSS `−891 MiB`) |
| **Qwen3-TTS 12Hz 1.7B** | 1.7B | Disk: BF16; NPU quant: q8_bfp16, q4_q4nx (q8); rec. BF16; certified: BF16 | TTS (text-to-speech) | ✅ **`15.47 s`** warm 128f (RTF `1.45x`, `prompt+spk 9 ms`) |
| **D3-Decide (`lite` / `nano` / `mini` / `turbo` / `ultra`)** | 0.8B / 2B / 4B | NPU quant: Q8, Q4; rec. Q8; certified: Q8, Q4 | Decide (fast router) | ✅ **`100.2 ms`** vs FLM `98.9 ms` (`prob diff 0.00026`) |
| **EmbeddingGemma 2** | ~0.3B (24L, H=512, F=2048, out=768) | Disk: BF16; NPU quant: q8_bfp16, q4_q4nx (bf16, q8, q4); rec. BF16; certified: BF16 | Embedding / Reranking | ✅ **`75.7 ms`** vs FLM **`170.7 ms` (2.25x faster)** |
| **bge-m3** | 0.6B XLM-R | Disk: F16, BF16; NPU quant: Q4_K_M, Q8_0 (q8); rec. Q4_K_M; certified: Q4_K_M | Embedding / Reranking | ✅ **`59.9 ms`** warm (`dim=1024`) |
| **Qwen3-Embedding 0.6B** | 0.6B | Disk: F16; NPU quant: Q8_0, Q4_K_M (q8); rec. Q8_0; certified: Q8_0 | Embedding / Reranking | ✅ **`77.0 ms`** warm (`dim=1024`) |
| **bge-reranker-v2-m3** | Cross-Encoder | Disk: F16, BF16; NPU quant: Q4_K_M (q8); rec. Q4_K_M; certified: Q4_K_M | Embedding / Reranking | ✅ **`144.0 ms`** warm (3 docs) |
| **Qwen3-Reranker 0.6B** | Cross-Encoder (0.6B) | Disk: F16; NPU quant: Q8_0, Q4_K_M (q8); rec. Q8_0; certified: Q8_0 | Embedding / Reranking | ✅ **`271.3 ms`** warm (3 docs) |
| **SigLIP-Base-224** | Vision tower (768-dim) | Disk: FP32/BF16 (safetensors on disk + Paddle graph), NPU flash attn; rec. NPU flash attn; certified: FP32/BF16 | Embedding / Reranking | ✅ Validated (`9.4 s` / `80.9 s` per 100 images) |
| **SigLIP-SO400M-384** | Vision tower (1152-dim) | Disk: FP32/BF16 (safetensors on disk + Paddle graph), NPU flash attn; rec. NPU flash attn; certified: FP32/BF16 | Embedding / Reranking | ✅ Validated (`9.4 s` / `80.9 s` per 100 images) |
| **FLUX.2-klein-4B** | 4B DiT + Qwen3-4B TE | Disk: BF16; NPU quant: q8_bfp16, q4_q4nx (q8); rec. q4_q4nx; certified: q4_q4nx | Image generation | ✅ **`23.59 s`** warm (CPU VAE **1.89x** faster than NPU) |
| **Z-Image-Turbo** | Single-Stream DiT 30L + Qwen3-4B TE | Disk: BF16; NPU quant: q8_bfp16, q4_q4nx (q8); rec. q4_q4nx; certified: q4_q4nx | Image generation | ✅ **`34.99 s`** warm (CPU VAE **1.97x** faster than NPU) |
| **MOSS-Image-SFT** | 42L DiT + Qwen3.5 TE | Disk: BF16 (safetensors on disk); NPU quant: q8_bfp16 (NPU load-time quant, default), q4_q4nx (MBUFO_MOSS_QUANT=q4) (q8, q4); rec. q8_bfp16; certified: q8_bfp16, q4_q4nx | Image generation | ✅ Validated (`1024²` 50s `2,845.6 s`, cos ≥ `0.9993`) |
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
| **Mistral 5 Nano** | MXFP4_MOE, UD-Q4_K_XL (Q8_0 / F16 / F32 norms and mix weights) | MXFP4, Q4_K |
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
