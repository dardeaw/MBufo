# InternVL2.5-1B benchmarks (NPU + CPU)

Execution path: **XDNA2 NPU** Q8 decoder (`qkv_bias=true`, not yet in `FusedDecodeLayerOp`) + `PaddleGraphRunner` InternViT-300M (448 px, 1025 tokens). FLM v1.0.16 comparison: **N/A**.

## Status

- End-to-end validated through `npu_vlm_run` and Windows HTTP smoke (`34f65530`).
- Not yet re-measured on `.55` after Phase 1–5 `PoolFor` updates (pending `qkv_bias` fused kernel geometry).

## Windows (Krackan XDNA2, 2026-12-25)

Chart question on `/v1/chat/completions`, greedy, one run each. Layers without a
fused kernel now decode on the host in int8 instead of one NPU dispatch per matrix.

| | Before | Now |
| --- | ---: | ---: |
| Repeated image, 56 tokens | about 3.0 s | **0.98 s** |

The answer is unchanged. A first request with a new image takes 9.0 s.

## Correctness (50-item smoke set, 32 new tokens, greedy vs transformers FP32)

| Check | Result |
| --- | --- |
| Identical token streams | **39/50** (near-tie Q8 flips; task accuracy unchanged) |
| Counting | **15/15** (matches reference) |
| Multiple choice | **13/15** (matches reference) |
| Windows smoke | PASS |

## Vision graph on shared cores, batched generation (Krackan XDNA2, 2026-12-25)

New 640 x 480 image on `/v1/chat/completions`; four images, slowest and fastest.

| | Before | After |
| --- | ---: | ---: |
| First token | 4.6 s | **0.98–1.04 s** |
| Vision tower | 4.1 s | **0.55 s** |

### Several clients at once

Every client asks about its own invoice image and gets up to 200 tokens, greedy.
Total output rate, prefill included. Before, replies were written one at a time.

| Clients | Total tok/s |
| ---: | ---: |
| 1 | 92.9 |
| 2 | 132.3 |
| 4 | 202.9 |
| 8 | 203.3 |

Batched replies are identical to those written alone.

## Vision and batching on Linux (`.55` Strix Halo, 2026-12-25)

Four new 640 x 480 images, greedy, 60 tokens at most.

| | |
| --- | ---: |
| First token | 0.52 s |
| Output | 160.6 tok/s |
| 4 clients at once, last reply done | 2.8 s |

The invoice number was read correctly in all eight replies.
