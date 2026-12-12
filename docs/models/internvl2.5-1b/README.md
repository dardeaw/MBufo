# InternVL2.5-1B (NPU + CPU)

Status: end-to-end validated through `npu_vlm_run`; not yet a `mbufo serve` model.

- Weights: `OpenGVLab/InternVL2_5-1B` (original format; no `-HF` repo exists). `e36_hf_vit_export.py` maps it onto the transformers layout.
- Vision: InternViT-300M, 448 px, 1025 tokens, pixel shuffle 0.5, run on the graph runner.
- Language: Qwen2.5-0.5B (hidden 896, 24 layers, qkv bias, no qk-norm, untied lm_head) on the NPU Q8 decoder via `VlmLanguageModel`. Weights are zero-padded to multiples of 256.

## Measured (50-item smoke set, 32 new tokens, greedy, against transformers fp32)

| Check | Result |
| --- | --- |
| Identical token streams | 39 of 50 |
| Counting | 15/15 for both |
| Multiple choice | 13/15 for both |

Differing streams come from near-tie token flips under Q8; task accuracy did not change.

## Not covered

Single 448 px tile only (no dynamic tiling), no video, greedy decoding only. The 32-token cap makes text-item character error rates truncation-biased (NPU 1389, reference 1386 of 1760 characters).
