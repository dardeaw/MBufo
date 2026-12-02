# NPU attention and a full-NPU diffusion path: measurements and plan

Status of 2026-12-02. Everything marked **measured** was run on the XDNA2 NPU and the host of this repository; everything marked **estimate** is arithmetic on those measurements and has not been run end to end.

## 1. What runs on the NPU today

No model is fully on the NPU. In every NPU model only the linear layers (matrix multiplies) run on the NPU; embeddings, norms, RoPE, attention, activations, residuals, pooling and the VAE run on the host. The one NPU attention kernel (`assets/e07_attn.py`, EmbeddingGemma 2) is fixed at S=128 or S=512, bidirectional and unscaled, and is not wired into the current runtime.

## 2. GEMM: what was wrong and what changed (measured)

The Z-Image DiT ran at about 0.4 TFLOPS equivalent. That was the engine, not the hardware:

| change | effect |
|---|---|
| Zero-pad K and N up to a multiple of 1024 when the cost model says it is cheaper | 2560x2560 0.19 → 0.94 TFLOPS, 3840x3840 0.34 → 1.15 (M=512) |
| Dispatch all chunks of one kernel family together (a hardware-context switch costs about 2 ms) | removes the fixed ~4 ms per 64-row chunk on shapes that mixed 1024 and 256 blocks |
| 256-row kernel `q8_1024x1024_m256` (each streamed B tile reused for four row blocks) | NPU time roughly halves at M ≥ 256 |
| Host-side bf16 conversion and fp32 accumulation threaded, capped at 16 threads | the host share stops dominating; the default 32 threads was ~10x slower |

Result with `npu_gemm_bench` (Q8, M=512): 3840x3840 0.34 → **3.4 TFLOPS**, 2048x2048 1.2 → 3.0, 5376x14336 1.3 → 3.5. Small M (Z-Image runs 96 tokens) gains little beyond the padding step, because a fixed ~38 us per kernel dispatch dominates; the Z-Image DiT test went 30.2 s → 8.4 s, FLUX 3.5 s → 2.3 s. Fewer, larger dispatches (a 4096x4096-block kernel, and a 128-row kernel for M in 65..128) are the next GEMM steps.

## 3. Attention (measured on the host, designed for the NPU)

Host attention (`HostAttention`, `npu_attn_bench`) before and after blocking eight to thirty-two queries per K/V pass and capping threads, 56 heads x 128, bidirectional, per layer:

| tokens | before | after |
|---|---|---|
| 1024 | 0.27 s | 0.09 s |
| 2048 | 1.0 s | 0.4 s |
| 4096 | 7.4 s | 1.9 s |

Results match a double-precision reference to 3e-7 (grouped-query, causal and sliding-window included). This is a stopgap and the baseline an NPU kernel must beat, not the destination.

An NPU attention kernel for diffusion transformers needs, none of which exists yet:

- variable sequence length up to 16384 with K/V streamed from memory in blocks and an online softmax (the SDK `flash_attn_prefill` is causal-only with a fixed scale and `head_dim` fixed at 512);
- bidirectional masking and a free score scale;
- head_dim 128, up to 56 heads, QK-norm and RoPE fused or done by a companion kernel;
- the same bf16 MAC unit the GEMM uses, so the arithmetic is cheap: **estimate** 4*n^2*128*56 flop per layer is 480 GFLOP at n=4096, about 0.14 s at the measured 3.4 TFLOPS if the softmax overlaps. The open risk is the exponential throughput of the AIE2P vector unit, which has to be measured with a prototype before anything else is built on it.

## 4. MiniMax-H3-Image (33.1B DiT) on the NPU

Architecture facts (from the model card): 50 single-stream layers, hidden 5376, FFN 14336, 56 heads x 128, patch 2x2 (one token per 32x32 pixels), 6 steps, no CFG, VAE ViT decoder of 24 fp32 layers, Qwen3-VL text encoder. All dimensions are multiples of 256, so the padded GEMM schedule applies directly.

**Estimate** per step at 2048x2048 (4096 tokens), GEMM at the measured 3.4 TFLOPS: about 1.3 GFLOP per token per layer, 5.4 TFLOP per layer, 1.6 s per layer, about 80 s per step; attention adds 7 s per step on a future NPU kernel or 95 s on the current host code. Six steps: roughly 9 to 18 minutes before the text encoder and the VAE. At 4096x4096 (16384 tokens) the GEMM part is 4x and the attention part 16x, so attention decides the result: about 110 s per step on an NPU kernel against about 25 minutes on the host.

Other things that have to exist or be checked: norm, RoPE, adaLN modulation and SwiGLU fused onto the NPU instead of round-tripping through the host; the VAE ViT decoder and the Qwen3-VL encoder with the same treatment; and memory, since Q8 weights of a 33B model are about 37 GB (the resident-BO pool already runs out at smaller sizes, so weights would be streamed from host memory).

## 5. Order of work

1. GEMM dispatch overhead: larger blocks per dispatch and a 128-row kernel (helps Z-Image directly).
2. Prototype the NPU softmax and a single-head flash-attention kernel at head_dim 128, measure the exponential throughput.
3. Full attention kernel (variable length, bidirectional, GQA), then fusion of the pre- and post-attention elementwise ops.
4. H3 specific: weights streaming, text encoder, VAE.

Reproduce: `build/npu/npu_gemm_bench`, `build/npu/npu_attn_bench`, `src/core/compute/npu/assets/e10_quant_gemm.py` (see [NPU_LANES.md](NPU_LANES.md)).