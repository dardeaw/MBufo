# GOT-OCR2 benchmarks (NPU + CPU)

Execution path: **XDNA2 NPU** Q8 decoder + host SAM attention (bias unsupported on NPU flash kernel). FLM v1.0.16 comparison: **N/A**.

## Measured Performance (from [README](README.md) & Windows smoke)

| Platform | Stage | Result | Notes |
| --- | --- | --- | --- |
| Linux (Strix Halo) | Vision (SAM ViTDet, 1024 px) | ~5.9 s / page | Host attention |
| Linux (Strix Halo) | Decode | 27–31 ms / tok | NPU Q8 (`qkv_bias=true`, not fused yet) |
| Windows (`:8741`) | `/v1/ocr` chart (`build_got_bundle.py`) | ~32 s | `1aaca157` |

## Windows (Krackan XDNA2, 2026-12-25)

Chart question on `/v1/chat/completions`, greedy, one run each. Layers without a
fused kernel now decode on the host in int8 instead of one NPU dispatch per matrix.

| | Before | Now |
| --- | ---: | ---: |
| Repeated image, 15 tokens | about 1.0 s | **0.24 s** |

The text is unchanged. A first request with a new image takes about 11 s, mostly the
host vision encoder (7.4 s).

## Correctness

| Check | Result |
| --- | --- |
| Vision graph vs transformers | Cosine **1.0000000** (max diff `3.9e-5`) |
| 10-page set (up to 600 tokens) | **8/10** identical token streams; CER **8.98%** vs transformers FP32 **9.10%** |
| Windows `/v1/ocr` chart smoke | PASS (`B83 / A28 / C15`) |

## Vision graph on shared cores, batched generation (Krackan XDNA2, 2026-12-25)

New 640 x 480 image on `/v1/chat/completions`; four images, slowest and fastest.

| | Before | After |
| --- | ---: | ---: |
| First token | 7.9 s | **1.57–1.73 s** |
| Vision tower | 7.3 s | **1.2 s** |

### Several clients at once

Every client asks about its own invoice image and gets up to 200 tokens, greedy.
Total output rate, prefill included. Before, replies were written one at a time.

| Clients | Total tok/s |
| ---: | ---: |
| 1 | 76.7 |
| 2 | 80.0 |
| 4 | 85.4 |
| 8 | 88.6 |

These pages have 25 tokens only, so the image dominates.

Batched replies are identical to those written alone.

## Vision and batching on Linux (Strix Halo, 2026-12-25)

Four new 640 x 480 images, greedy, 60 tokens at most.

| | |
| --- | ---: |
| First token | 0.77 s |
| Output | 153.9 tok/s |
| 4 clients at once, last reply done | 3.9 s |

The invoice number was read correctly in all eight replies.
