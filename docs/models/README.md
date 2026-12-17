# Models

Linux x86-64 / AMD Strix Halo gfx1151 is the production target. Build with
`nix build`; Python/reference toolchains are development-only. Model weights
are downloaded separately and are not part of the runtime package.

| Model | Weights / supported inputs | Guide |
| --- | --- | --- |
| DeepSeek V4 Flash | Flash 0731 mixed IQ2/Q2/Q8 GGUF; text | [Usage and modes](deepseek-v4-flash/README.md) |
| DeepSeek V4.1 Flash | UD-IQ2_XXS GGUF + DSpark draft; text | [Usage and modes](deepseek-v4-flash/README.md) |
| Qwen3.5 Dense (0.8B–9B) | Q4_K_M GGUF; text | [Usage and verification](qwen3.5-4b/README.md) |
| YuE2-3B (GPU) | BF16 safetensors; text to music | `serve audio-generation` / `/v1/audio/generations` |
| Qwen3.8 27B | Q4/Q8 GGUF; text/images | [Usage and modes](qwen3.8-27b/README.md) |
| Qwen4-35B-A3B | `qwen4exp` UD-Q4_K_XL / UD-Q4_K_M GGUF + MTP sidecar; text/images | [Usage and modes](qwen4-35b-a3b/README.md) |
| Qwen3.8 Flash-Next | Sharded Q4 GGUF; text/images | [Usage and modes](qwen3.8-flash-next/README.md) |
| Inkling-2-Mini | Loop-MoE GGUF; text/images | [Usage and status](inkling-2-mini/README.md) |
| Qwen3-ASR 1.7B | BF16 safetensors; audio to text | [Usage](qwen3-asr/README.md) |
| Qwen3-Reranker 0.6B | F16 / Q8_0 `qwen3` GGUF; yes/no head scoring | [Usage and verification](qwen3-reranker/README.md) |
| Qwen3-TTS 12Hz 1.7B | BF16 safetensors; text/reference audio to speech | [Voice modes](qwen3-tts/README.md) |
| MOSS-Image-SFT (NPU) | BF16 safetensors; text to image | [Usage](moss-image/README.md) |
| Qwen-Image-2.1 | BF16 safetensors; generation and image editing | [Usage](qwen-image-2.1/README.md) |
| MiniMax H3 FL2VA | Pinned safetensors; text to audiovisual output | [Presets and usage](minimax-h3/README.md) |
| PP-OCRv5 (NPU) | Paddle det + rec exported to safetensors; image to text | [Status and results](ppocrv5/README.md) |
| SigLIP base / so400m (NPU) | HF safetensors; image embeddings | [Status and results](siglip/README.md) |
| InternVL2.5-1B (NPU) | Original-format safetensors; text/images | [Status and results](internvl2.5-1b/README.md) |
| GOT-OCR2 (NPU) | HF safetensors; document image to text | [Status and results](got-ocr2/README.md) |
| Qwen3.5-4B (NPU) | BF16 safetensors; text/images | [Usage](qwen3.5-4b/README.md) |
| Qwen3.5-2B (NPU) | BF16 safetensors; text/images | [Usage and verification](qwen3.5-4b/README.md) |
| Qwen3.5-4B Claude-4.6-Opus Distilled v2 (NPU) | Distilled LM safetensors + stock vision bundle; text/images | [Usage and verification](qwen3.5-4b/README.md) |
| LFM3-VL-2B (NPU) | BF16 safetensors; text/images | [Usage](lfm3-vl-2b/README.md) |
| Qwen3-VL-2B (NPU) | bf16 safetensors; text/images | [Status and results](qwen3-vl-2b/README.md) |

Each model folder contains:

- `README.md`: model card, acquisition, usage and modes.
- `BENCHMARKS.md`: current retained measurements, scope/date and TODO cells.
- `QUALITY.md`: measured quality, reference/scope, replay guarantees and unresolved gaps.
- `EXPERIMENTS.md`: short retained/rejected decisions.
- `artifacts/`: only useful machine-readable results/calibration, when present.

Keep executable fixtures with their tests. New logit/trace dumps and local
profiles belong in ignored top-level `artifacts/`; commit only independent
reference evidence needed by a maintained check. Old experiment records remain
in Git history. See [benchmark methodology](../BENCHMARKS.md).

Quality reports distinguish agreement with an independent model implementation
from consistency between MBufo execution modes. Greedy speculative decoding
should reproduce AR; sampled speculation can use different random draws.
Seeded replay is checked within the same execution configuration.
For numerical comparisons, lower KL divergence, total variation, relative L2
and word-error rate are better; higher cosine similarity and image PSNR are
better. These bounded checks are not broad capability or perceptual scores.
