# LFM3-VL-2B benchmarks (NPU LM + host vision / GPU GGUF)

Dual-path model: **NPU** (`lfm3-vl-2b-npu`, safetensors LM on NPU Q4NX + host FP32 vision) and **GPU (HIP)** (`LFM3-VL-2B-Q8_0.gguf` / `BF16.gguf`). FLM v1.0.16 comparison: **N/A**.

## NPU (Strix Halo, from [README](README.md))

- Host vision (1040 patches, thread pool): ~**3.5 s** (down from ~7 s scalar).
- Decode (NPU Q4NX fallback, excluded from `FusedDecodeLayerOp` via `!cfg_.lfm3`): ~**7 tok/s**.
- Not yet re-measured after Phase 1–5 `PoolFor` updates.

## GPU (HIP) (Strix Halo, 2026-12-16, from `perf-2026-12-16.md`)

| Artifact | `pp512` (tok/s) | `tg128` (tok/s) |
| --- | ---: | ---: |
| `LFM3-VL-2B-BF16.gguf` (F16 device) | 3,526 | 36.0 |
| **`LFM3-VL-2B-Q8_0.gguf`** | **4,808–5,159** | **82.8–85.5** |

## Windows (Krackan XDNA2, 2026-12-25)

Chart question on `/v1/chat/completions`, greedy, one run each. Layers without a
fused kernel now decode on the host in int8 instead of one NPU dispatch per matrix.

| | Before | Now |
| --- | ---: | ---: |
| Decode | about 218 ms/token | **44 ms/token** |

The host uses int8 weights made from the FP32 file instead of Q4, so the wording can
differ; the chart values (28, 83, 15) are the same. A first request with a new image
takes 14.7 s, mostly NPU prefill (8.7 s).

## Correctness

| Check | Result |
| --- | --- |
| NPU projector features vs transformers FP32 | Cosine **0.9994** (NPU GEMM rejected at cos 0.40) |
| NPU chart smoke (`chart.png` / `640×420` 「各組得分」) | **Fixed (2026-12-21)**: prior garble (Linux & Windows, across Q4/Q8/FP32 heads) was caused by `qwen3_decoder_npu.hpp` enabling `defer_win` on `!decode_layers_.empty()` even for non-fused fallback layers (reading stale BOs), plus missing `attn_min_k == 0` check on sliding-window decode (`filled >= 256`). After fixing `defer_win` to `all_fused` and guarding `attn_min_k == 0`, reads `A: 28, B: 83, C: 15` cleanly |
| GPU vision layer-by-layer vs transformers | Cosine ≈ **1.000000**, projector **0.999999**; chart reads `戊28 / 乙83 / 甲10 / 丙75` |
| Windows NPU smoke | PASS |

## Vision graph on shared cores, batched generation (Krackan XDNA2, 2026-12-25)

New 640 x 480 image on `/v1/chat/completions`; four images, slowest and fastest.

| | Before | After |
| --- | ---: | ---: |
| First token | 2.5–2.9 s | **1.80–1.92 s** |

### Several clients at once

Every client asks about its own invoice image and gets up to 200 tokens, greedy.
Total output rate, prefill included. Before, replies were written one at a time.

| Clients | Total tok/s |
| ---: | ---: |
| 1 | 27.7 |
| 2 | 45.6 |
| 4 | 73.9 |
| 8 | 72.2 |

Batched replies are identical to those written alone.

## Vision and batching on Linux (Strix Halo, 2026-12-25)

Four new 640 x 480 images, greedy, 60 tokens at most.

| | |
| --- | ---: |
| First token | 1.02 s |
| Output | 59.5 tok/s |
| 4 clients at once, last reply done | 5.2 s |

The invoice number was read correctly in all eight replies.
