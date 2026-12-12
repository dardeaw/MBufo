# Qwen3-VL-2B (NPU + CPU)

Status: end-to-end validated through `npu_vlm_run`; not yet a `mbufo serve` model.

- Vision: 24-block ViT (patch 16, temporal 2, interpolated position embedding, 2D rotary, merger plus three DeepStack mergers at layers 5/11/17) on the graph runner; NPU attention from 600 tokens.
- Language: Qwen3 (2048/6144, 16/8 heads, head_dim 128, 28 layers, qk-norm, tied, bf16 source weights) on the NPU Q8 decoder with caller-built interleaved M-RoPE tables and DeepStack injection after layers 5/11/17.
- Q8 is the default. bf16 mode diverged from the reference earlier on near-tie tokens.

## Measured (50-item smoke set, 32 new tokens, greedy, against transformers fp32)

| Check | Result |
| --- | --- |
| Identical token streams | 50 of 50 |
| Counting / multiple choice | 15/15 and 12/15, same as reference |
| Text-only LM | identical 8/8 and 24/24 tokens |
| NPU decode | 78 to 128 ms per token |

Timings in the run were contended with other jobs. Greedy only; no video.
