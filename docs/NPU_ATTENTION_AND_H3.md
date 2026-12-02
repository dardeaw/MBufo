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
- **balanced core usage.** Measured prototype (`assets/e11_attn_proto.py`: the e07 fused QK^T → softmax → PV pipeline at head_dim 128, 4 heads sharing one KV head, no mask, scale folded into Q): correct (cosine 0.9997) but only 0.37 TFLOPS at S=512 and 0.33 at S=1024, about the same as the blocked host code. The stage times of the same pipeline measured separately (`e07_attn.run_subkernels(S=512)`, hardware time, 4 heads): QK^T 1866 us (d=256) and 4732 us (d=512), softmax 283 us, PV 1680 us (d=256) and 3615 us (d=512). Softmax is the cheapest stage (about 1 ns per element per core; the vendor kernel is 32-lane vectorised and uses the hardware exp2), so a custom exponential is not needed. The pipeline puts one core per head on QK^T and one on PV, about 0.07 TFLOPS per core against about 0.2 TFLOPS per core in the GEMM engine, while the softmax core mostly idles. The fix is to spread QK^T and PV over many more cores per head (all 32 cores, softmax on a handful): at the GEMM engine's measured rate the matrix products of 56 heads at n=4096 are 480 GFLOP per layer, about 0.15 s, and the softmax of 940 M elements on 8 cores about 0.12 s, so roughly 0.2 to 0.3 s per layer against 1.9 s for the host (**estimate**, not built).
- **block-fp16 matmul for the attention products (measured, `assets/e12_attn_bfp_stages.py`, S=512, d=128, 4 heads, one core per head).** K and V are packed on the host into the same 64x64 bfp16 tiles the GEMM engine uses and multiplied with `mm_bfp` instead of the plain bf16 matmul. QK^T: 1036 us → 333 us (3.1x, 0.81 TFLOPS), cosine 0.99992, so it is a clear win. PV: 922 us → 364 us (2.5x) but **less accurate**: relative error 10.8% (cosine 0.994) when the attention is flat (logit std 1) and 2.1% when it is peaked (logit std 3), against 0.0001 for the bf16 kernel. Over 50 layers that is not acceptable, so PV stays on the bf16 matmul and has to get its speed from more cores.
- **Fused pipeline built and verified on silicon (`assets/e13_attn_fused.py`, S=512, d=128, MHA, 4 heads, bidirectional, no mask, scale folded into Q): 503 us, 1.07 TFLOPS, cosine 0.9997 against numpy.** That is 2.9x the e07 prototype (1461 us) and about 3 to 4x the blocked host code. What changed against e07: QK^T on the bfp16 matmul with K packed on the host; softmax reads the score rows directly (the mask stream and the mask-add pass are gone, H3 is bidirectional); scores double-buffered so the three stages overlap (e07 fixed the depth at 1 and serialised them); K and V filled once with a stride-0 repeat dimension instead of one fill per strip (that lifts the 16-buffer-descriptor group limit, so all strips run in one group); PV split over two cores per head (even and odd strips share one V pass); softmax output bands of 8 rows to match the bfp16 score layout (8x8 blocks, not the 4-row layout of the bf16 matmul). Dimensions of the strips: M_q must be 16 (`mm_bfp` needs a multiple of 16).
- **Limit: S=512.** A strip of scores and of probabilities (16 x S x 2 bytes each) lives in the L1 of the QK and softmax cores, so S=1024 no longer fits (the compile fails placing the 32 KB probability buffers). The fused-on-chip design cannot reach the 4096 tokens of a 2048x2048 image.
- **Better plan for long sequences than key-blocking: IRON's own flash MHA (measured, `assets/e14_vendor_mha_probe.py`).** The `iron.operators.mha` operator is a complete on-chip flash attention (64x64 blocks, running max and sum, `rescale_O`, up to 8 pipelines, any sequence length). It is causal and limited to d=64, but runs at S=4096: 8 heads, 4 pipelines 13.2 ms (2.6 TFLOPS counting the full n^2, about half of that if the skipped upper triangle is not counted), 16 heads at S=2048 with 8 pipelines 4.1 ms (4.2 TFLOPS counted the same way). It needs no host merge and no K re-packing. For H3 (d=128, bidirectional) it needs three changes, none done: the design assumes d == B_kv (V reuses the K fifo type, and the V and O access patterns are written for (B_q, B_kv)), so O and V become (B_q, d); `matmul_PV` and `rescale_O` in `mha.cc` take a B_q x B_kv output and have to handle 128 columns (or run twice over two 64-column halves sharing P); and the causal skip is the `idx` runtime operand, which would be fixed to "key block below query block" to make it bidirectional. Estimate if it keeps that efficiency: a bidirectional d=128 head does four times the work of a causal d=64 head, so 56 heads at 4096 tokens come to about 0.37 s per layer (against 1.9 s for the blocked host code and about 0.6 s for the key-blocked scheme below).
- **Key-blocked scheme with a host merge (fallback, not built, estimate):** key-blocked attention with a host merge. Run this kernel with the vendor `partial_softmax_bf16` (it exports the row max and exp-sum and leaves the exponentials unnormalised) over blocks of 512 keys for all queries, then merge the block outputs on the host with the usual `m`/`l` rescale in fp32. At 4096 tokens: 8 key blocks x 14 head groups = 112 dispatches per layer, 4.3 GFLOP each at about 1 TFLOPS, so about 0.5 s per layer plus about 0.1 s of host merge and K packing, against 1.9 s for the blocked host code (about 3x). The remaining costs are new work: the partial-softmax variant of the pipeline, the C++ runtime (packing, dispatch schedule, merge), and wiring it into the op graph.

## 4. MiniMax-H3-Image (33.1B DiT) on the NPU

Architecture facts (from the model card): 50 single-stream layers, hidden 5376, FFN 14336, 56 heads x 128, patch 2x2 (one token per 32x32 pixels), 6 steps, no CFG, VAE ViT decoder of 24 fp32 layers, Qwen3-VL text encoder. All dimensions are multiples of 256, so the padded GEMM schedule applies directly.

**Estimate** per step at 2048x2048 (4096 tokens), GEMM at the measured 3.4 TFLOPS: about 1.3 GFLOP per token per layer, 5.4 TFLOP per layer, 1.6 s per layer, about 80 s per step; attention adds about 35 s per step with the key-blocked scheme (estimate, section 3) or 95 s on the current host code. Six steps: roughly 9 to 18 minutes before the text encoder and the VAE. At 4096x4096 (16384 tokens) the GEMM part is 4x and the attention part 16x, so attention decides the result: roughly 4 to 6 minutes per step with the key-blocked scheme against about 25 minutes on the host.

Other things that have to exist or be checked: norm, RoPE, adaLN modulation and SwiGLU fused onto the NPU instead of round-tripping through the host; the VAE ViT decoder and the Qwen3-VL encoder with the same treatment; and memory, since Q8 weights of a 33B model are about 37 GB (the resident-BO pool already runs out at smaller sizes, so weights would be streamed from host memory).

## 5. Order of work

1. GEMM dispatch overhead. The 128-row kernel is done. Decode (M=1) was investigated: it is bound by about 20 GB/s of weight bandwidth into the NPU, not by dispatch count (wider N, a second DMA channel and eight columns were all tried, see NPU_LANES.md), so only fewer weight bytes would help.
2. Attention: the fused kernel is built for S=512 (section 3). Next is the key-blocked variant with the partial softmax and the host merge, then the C++ runtime.
3. Full attention kernel (variable length, bidirectional, GQA), then fusion of the pre- and post-attention elementwise ops.
4. H3 specific: weights streaming, text encoder, VAE.

Reproduce: `build/npu/npu_gemm_bench`, `build/npu/npu_attn_bench`, `src/core/compute/npu/assets/e10_quant_gemm.py` (see [NPU_LANES.md](NPU_LANES.md)).