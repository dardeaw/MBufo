# Models

MBufo splits models across two primary backends: **NPU (+ CPU heterogeneous, XDNA2)** and **GPU (HIP, `gfx1151` Strix Halo)**. See [docs/BENCHMARKS.md](../BENCHMARKS.md) for the consolidated speed, FLM / llama.cpp comparison, and correctness overview.

Model weights are downloaded separately and are not part of the runtime package.

## NPU (+ CPU Heterogeneous, XDNA2)

| Model | Weights / supported inputs | Guide | Benchmarks |
| --- | --- | --- | --- |
| Qwen3.5-2B / 4B / Opus-distilled v2 | BF16 safetensors; text/images | [Usage](qwen3.5-4b/README.md) | [BENCHMARKS](qwen3.5-4b/BENCHMARKS.md) |
| Qwen3-VL-2B | BF16 safetensors; text/images | [Status](qwen3-vl-2b/README.md) | [BENCHMARKS](qwen3-vl-2b/BENCHMARKS.md) |
| LFM3-VL-2B | BF16 safetensors (also GPU GGUF); text/images | [Usage](lfm3-vl-2b/README.md) | [BENCHMARKS](lfm3-vl-2b/BENCHMARKS.md) |
| InternVL2.5-1B | Original-format safetensors; text/images | [Status](internvl2.5-1b/README.md) | [BENCHMARKS](internvl2.5-1b/BENCHMARKS.md) |
| GOT-OCR2 | HF safetensors; document image to text | [Status](got-ocr2/README.md) | [BENCHMARKS](got-ocr2/BENCHMARKS.md) |
| Qwen3-ASR 1.7B | BF16 safetensors; audio to text | [Usage](qwen3-asr/README.md) | [BENCHMARKS](qwen3-asr/BENCHMARKS.md) |
| Whisper-V3-Turbo | GGUF / native in-process NPU; audio to text | — | [BENCHMARKS](whisper-v3-turbo/BENCHMARKS.md) |
| Cohere Transcribe 2 Nano | Safetensors, Q8 on the NPU; audio to text | [Usage](cohere-transcribe-2-nano/README.md) | [BENCHMARKS](cohere-transcribe-2-nano/BENCHMARKS.md) |
| Qwen3-TTS 12Hz 1.7B | BF16 safetensors; text/reference audio to speech | [Voice modes](qwen3-tts/README.md) | [BENCHMARKS](qwen3-tts/BENCHMARKS.md) |
| D3-Decide (`d3-lite` / `nano` / `mini`) | HF safetensors; `/v1/systemone` decision | — | [BENCHMARKS](d3-decide/BENCHMARKS.md) |
| EmbeddingGemma 2 | GGUF / NPU (`bf16`/`q8`/`q4`); embeddings | — | [BENCHMARKS](embeddinggemma-2/BENCHMARKS.md) |
| BGE-M3 | Q8_0 GGUF; embeddings (`dim=1024`) | — | [BENCHMARKS](bge-m3/BENCHMARKS.md) |
| Qwen3-Embedding 0.6B | Q8_0 GGUF; embeddings (`dim=1024`) | — | [BENCHMARKS](qwen3-embedding/BENCHMARKS.md) |
| BGE-Reranker-v2-M3 | Q8_0 GGUF; `/v1/reranking` | — | [BENCHMARKS](bge-reranker-v2-m3/BENCHMARKS.md) |
| Qwen3-Reranker 0.6B | F16 / Q8_0 `qwen3` GGUF; `/v1/reranking` | [Usage](qwen3-reranker/README.md) | [BENCHMARKS](qwen3-reranker/BENCHMARKS.md) |
| PP-OCRv5 | Paddle det + rec safetensors; image to text | [Status](ppocrv5/README.md) | [BENCHMARKS](ppocrv5/BENCHMARKS.md) |
| SigLIP (`base` / `so400m`) | HF safetensors; image embeddings | [Status](siglip/README.md) | [BENCHMARKS](siglip/BENCHMARKS.md) |
| FLUX.2-klein-4B (recommended for images) | Diffusers safetensors; text to image (CPU VAE) | — | [BENCHMARKS](flux2-klein-4b/BENCHMARKS.md) |
| Z-Image-Turbo | Diffusers safetensors; text to image (CPU VAE) | — | [BENCHMARKS](z-image-turbo/BENCHMARKS.md) |
| MOSS-Image-SFT | BF16 safetensors; text to image | [Usage](moss-image/README.md) | [BENCHMARKS](moss-image/BENCHMARKS.md) |

## GPU (HIP, `gfx1151` Strix Halo)

| Model | Weights / supported inputs | Guide | Benchmarks |
| --- | --- | --- | --- |
| Qwen4-35B-A3B | `qwen4exp` UD-Q4_K_XL / UD-Q4_K_M / MXFP4 GGUF + MTP; text/images | [Usage](qwen4-35b-a3b/README.md) | [BENCHMARKS](qwen4-35b-a3b/BENCHMARKS.md) |
| Swift Qwen4-35B-A3B | `qwen4exp` Q4_K_XL / Q8_0 GGUF + the base model's MTP; text/images | [Usage](swift-qwen4-35b-a3b/README.md) | [BENCHMARKS](swift-qwen4-35b-a3b/BENCHMARKS.md) |
| Agent-Venus-125BA6B | `qwen4exp` Q4_K_M GGUF + the base model's MTP; text/images | [Usage](venus-125b-a6b/README.md) | — |
| Agent-Venus-35BA3B | `qwen4exp` Q4_K_M GGUF + the base model's MTP; text/images | [Usage](venus-35b-a3b/README.md) | — |
| Agnes 3.1 Flash | `qwen4exp` Q4_K_M GGUF + MTP; text/images | [Usage](agnes-3.1-flash/README.md) | [BENCHMARKS](agnes-3.1-flash/BENCHMARKS.md) |
| Inkling-2-Mini | Loop-MoE GGUF; text/images | [Usage](inkling-2-mini/README.md) | [BENCHMARKS](inkling-2-mini/BENCHMARKS.md) |
| Flint v1.1 | Hybrid SWA-513 / NoPE GQA + MoE GGUF + DFlash2; text | [Usage](flint-v1.1/README.md) | [BENCHMARKS](flint-v1.1/BENCHMARKS.md) |
| Gemma 4 26B-A4B | Q4_0 GGUF + MTP; text | — | [BENCHMARKS](gemma-4-26b/BENCHMARKS.md) |
| Gemma 4 12B | Q4_K_M GGUF + MTP; text, image and audio input | — | [BENCHMARKS](gemma-4-12b/BENCHMARKS.md) |
| GPT-OSS 20B | GGUF; text, harmony tool calls | — | [BENCHMARKS](gpt-oss-20b/BENCHMARKS.md) |
| Laguna XS 2.1 | GGUF; text | — | [BENCHMARKS](laguna-xs-2.1/BENCHMARKS.md) |
| Llama 3.1 8B | GGUF; text | — | [BENCHMARKS](llama-3.1-8b/BENCHMARKS.md) |
| Qwen3.8 Flash-Next | Sharded Q4 GGUF + MTP; text/images | [Usage](qwen3.8-flash-next/README.md) | [BENCHMARKS](qwen3.8-flash-next/BENCHMARKS.md) |
| Qwen3.8 27B | Q4/Q8 GGUF + DFlash2; text/images | [Usage](qwen3.8-27b/README.md) | [BENCHMARKS](qwen3.8-27b/BENCHMARKS.md) |
| DeepSeek V4 / V4.1 Flash | Mixed IQ2/Q2/Q8 GGUF + DSpark; text | [Usage](deepseek-v4-flash/README.md) | [BENCHMARKS](deepseek-v4-flash/BENCHMARKS.md) |
| Qwen-Image-2.1 | BF16 safetensors; generation and editing | [Usage](qwen-image-2.1/README.md) | [BENCHMARKS](qwen-image-2.1/BENCHMARKS.md) |
| MiniMax H3 FL2VA | Pinned safetensors; text to audiovisual output | [Usage](minimax-h3/README.md) | [BENCHMARKS](minimax-h3/BENCHMARKS.md) |
| YuE2-3B | BF16 safetensors; text to music | `serve audio-generation` / `/v1/audio/generations` | — |

## Quality status

Method and thresholds: [QUALITY_METHOD.md](../QUALITY_METHOD.md). Each page also lists what was not measured.

Models with a quality page: [Agnes 3.1 Flash](agnes-3.1-flash/QUALITY.md), [bge-m3](bge-m3/QUALITY.md), [Cohere Transcribe 2 Nano](cohere-transcribe-2-nano/QUALITY.md), [D3-Decide](d3-decide/QUALITY.md), [DeepSeek V4 Flash](deepseek-v4-flash/QUALITY.md), [EmbeddingGemma 2](embeddinggemma-2/QUALITY.md), [Flint v1.1](flint-v1.1/QUALITY.md), [FLUX.2 Klein 4B](flux2-klein-4b/QUALITY.md), [Gemma 4 12B](gemma-4-12b/QUALITY.md), [GOT-OCR2](got-ocr2/QUALITY.md), [GPT-OSS 20B](gpt-oss-20b/QUALITY.md), [Hy4-Flash](hy4-flash/QUALITY.md), [Hy4.1-Flash](hy4.1-flash/QUALITY.md), [Inkling-2-Mini](inkling-2-mini/QUALITY.md), [InternVL2.5 1B](internvl2.5-1b/QUALITY.md), [Laguna XS 2.1](laguna-xs-2.1/QUALITY.md), [LFM3-VL 2B](lfm3-vl-2b/QUALITY.md), [MiniMax H3](minimax-h3/QUALITY.md), [Mistral 5 Nano 95B-A7B](mistral-5-nano/QUALITY.md), [MOSS-Image-SFT](moss-image/QUALITY.md), [Muse Glimmer 1.5 30B](muse-glimmer-1.5/QUALITY.md), [Neutrino-2](neutrino-2/QUALITY.md), [PP-OCRv5](ppocrv5/QUALITY.md), [Qwen-Image-2.1](qwen-image-2.1/QUALITY.md), [Qwen3-ASR](qwen3-asr/QUALITY.md), [Qwen3-Embedding](qwen3-embedding/QUALITY.md), [Qwen3-Reranker](qwen3-reranker/QUALITY.md), [Qwen3-TTS](qwen3-tts/QUALITY.md), [Qwen3-VL 2B](qwen3-vl-2b/QUALITY.md), [Qwen3.8 27B](qwen3.8-27b/QUALITY.md), [Qwen3.8 Flash-Next](qwen3.8-flash-next/QUALITY.md), [Qwen4-35B-A3B](qwen4-35b-a3b/QUALITY.md), [SigLIP](siglip/QUALITY.md), [Swift Qwen4-35B-A3B](swift-qwen4-35b-a3b/QUALITY.md), [Agent-Venus-35BA3B](venus-35b-a3b/QUALITY.md), [Z-Image Turbo](z-image-turbo/QUALITY.md).

Models without one:

| Model | What is known |
| --- | --- |
| Agent-Venus-125BA6B | Nothing run yet |
| Gemma 4 26B-A4B | Tool calls up to 24K tokens pass ([card](gemma-4-26b/BENCHMARKS.md)); no gate run or reference |
| Llama 3.1 8B | Tool calls pass ([card](llama-3.1-8b/BENCHMARKS.md)); no gate run or reference |
| Qwen3.5-2B / 4B | Reads an invoice number correctly in 17 of 18 and 18 of 18 replies ([card](qwen3.5-4b/BENCHMARKS.md)); no reference |
| BGE-Reranker-v2-M3 | Same ranking alone and batched ([card](bge-reranker-v2-m3/BENCHMARKS.md)); no reference |
| Whisper-V3-Turbo | Transcript of one clip is verbatim ([card](whisper-v3-turbo/BENCHMARKS.md)); no error rate |
| YuE2-3B | Nothing recorded |

## Directory layout

Each model folder may contain:

- `README.md`: model card, acquisition, usage and modes.
- `BENCHMARKS.md`: latest measurements, FLM / llama.cpp comparisons and correctness.
- `QUALITY.md`: measured quality, reference/scope, replay guarantees and unresolved gaps.
- `artifacts/`: machine-readable results/calibration, when present.

See [benchmark methodology](../BENCHMARKS.md#3-methodology).
