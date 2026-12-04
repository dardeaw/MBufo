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
   A fused SwiGLU kernel (vendor `swiglu_prefill`) would remove one.