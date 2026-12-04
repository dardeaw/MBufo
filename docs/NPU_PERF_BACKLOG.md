# NPU performance backlog

All performance problems found during the all-NPU work are collected here and solved together at the end. Nothing in
this file is fixed yet unless a line says so. Add new items at the bottom of the matching section.

## Known items

1. **bge-m3 latency about 310 to 337 ms per request** (target below the host's 80 ms). About 190 xclbin context switches
   per request (about 0.65 ms each at 8 columns) plus GEMM dispatches. Needs an overlay xclbin (hand-merged MLIR) or fewer
   distinct xclbins per layer. See `NPU_ENGINE_ARCHITECTURE.md`, overlay analysis.
2. **bge-reranker about 340 ms per pair**, same cause as item 1.
3. **Per-block dispatch**: every unary op runs one dispatch per 256x1024 block (about 100 us each, mostly fixed cost).
   Batching several blocks into one dispatch or a larger kernel would cut it.
4. **Linear with bias and residual**: 1 GEMM dispatch became 3 (GEMM block, bias block, sum). Fold the bias into the GEMM
   or chain q, k, v in one dispatch (handoff doc, P1 notes).
5. **Tanh, sigmoid, SiLU accuracy**: vendor kernels, max error 0.038 / 0.021. Accuracy, not speed, but a better kernel
   may change dispatch cost too.
6. **DiT linear weights**: `DitNpuLinear::Run` reads fp32 weights from disk and repacks them on every call (outside the
   GEMM statistics). Not measured yet.
7. **Flash attention length change** costs an extra eviction GEMM dispatch (the length is read only at program load).

## Added with the Qwen3 family work

8. **RoPE** (`rope_bf16_hd128_262144`, `..._hd64_...`): 107 us (hd 128) and 172 us (hd 64) per 256x1024 block; the
   hd 64 kernel is slower per element. The angle table is uploaded per 256-position chunk.
9. **RMSNorm and mul**: 107 us and 97 us per block; two dispatches for SwiGLU (SiLU then mul) plus a context switch each.
   A fused SwiGLU kernel (vendor `swiglu_prefill`) would remove one.10. **Qwen3-Embedding-0.6B about 465 ms per request** (28 layers, about 15 ops per layer, one xclbin switch each). Same cause as item 1.
11. **Qwen3-Reranker-0.6B about 0.8 s per pair** on the NPU alone (the 1.6 s in the test includes the host reference run).
12. **Mean pooling** and **L2 normalization** of the output vector run on the caller side; mean pooling has no device kernel.
13. **Decode step cost**: about 150 ms per token with 8 layers (the bidirectional kernel runs a whole 512-row query block for one row, plus a pad-sized copy per layer); a kernel with S_q = 1 would remove it.
14. **Device buffer budget about 700 MiB per process** (capability gap, listed here so it is solved with the rest): needs weight streaming for the full 0.6B decoder with LM head and for every larger model.
15. **Argmax kernel** is a scalar scan on one core: about 5 ms for a 152k vocabulary. A vectorized or multi-core two-stage reduction would bring it under 1 ms. Top-k / temperature / top-p sampling is not built (greedy only).

## 16. 權重串流抖動（2026-12-04）
- 28 層解碼在 300 MiB 預算下每 token 重傳整個模型（~620 ms/token vs 8 層常駐 ~150 ms）。方向：下一層權重預取與當前層運算重疊、Q4 權重（半數位元組）、依預算分層常駐熱層。
