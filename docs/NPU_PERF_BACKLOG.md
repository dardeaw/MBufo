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
14. **Device buffer count, not bytes** (resolved for weights 2026-12-04): the process cap is about 1017 buffers (probe: 1017 buffers at every size from 4 KiB to 2 MiB), not ~700 MiB. Weights are now one device buffer per matrix (block views), so the full 0.6B decoder with LM head is resident. Activations/workspaces still allocate many buffers; keep an eye on the count.
15. **Argmax kernel** is a scalar scan on one core: about 5 ms for a 152k vocabulary. A vectorized or multi-core two-stage reduction would bring it under 1 ms. Top-k / temperature / top-p sampling is not built (greedy only).

## 16. 28-layer decode is dispatch-bound (2026-12-04, supersedes the streaming-thrash note)
- With one buffer per weight matrix the full 28 layers plus LM head run resident: ~500 ms/token (Q8 and Q4 alike, so weight bandwidth is not the limit; ~18 ms per layer, 8 layers ~150 ms). Streaming at a 300 MiB budget was ~620 ms. The cost is xclbin switches and per-block dispatches per layer: this is the work item behind roadmap step 2 (fewer-column nonlinear xclbins, batching, one-chain-per-layer).

## 17. 切換成本診斷與「縮欄」實驗（2026-12-04）
- 工具：`HrxSession::chain_stats()`（鏈數、派發數、相鄰派發換 kernel 次數、等鏈時間）；`npu_graph_models_test qwen-decode` 設 `MBUFO_NPU_DISPATCH_STATS=1` 會逐步印出。Qwen3-0.6B 28 層單 token 解碼：431 條鏈、1372 次派發、635 次 kernel 名稱切換（其中 pitch4/sum 與 GEMM 同一 xclbin，不算換映像），等鏈 460 ms / 580 ms。每層約 12 次真正的 xclbin 切換（rms、GEMM、rms128、rope、flash、GEMM、rms、GEMM、silu、mul、GEMM），單次約 0.8 ms。
- **縮欄實驗（`tools/bench/npu_cols_probe.cpp`，`silu_c{1,2,4,8}`）**：silu 單獨跑 1 欄 125 µs、2 欄 100 µs、4 欄 95 µs、8 欄 88 µs；與 4 欄 GEMM 交替一個循環（2 次切換）1 欄 1.75 ms、2 欄 1.74 ms、4 欄 1.92 ms、8 欄 2.12 ms。**縮欄只省約 0.2 ms/循環，驅動並不會讓不同映像的 context 並存**，結論：縮欄不是解法。
- 能真正消除切換的只有「同一個硬體映像」：映像位元組相同、只換指令串流（P1b 的 pitch4/sum 已證明 0.1 ms 級）。設計草案（Overlay xclbin）：8 欄陣列中，欄 0–3 放現有 GEMM 核心，欄 4–7 放一個以 opcode（資料首元素）分派的逐元素核心（silu、mul、rms、rope… 連結進同一 core ELF，需檢查 16 KB 程式記憶體），每種運算只是不同的指令串流。flash attention 另有映像，仍需一次切換/層。預期每層真切換從 ~12 降到 ~2–3。工作量 XL、風險高（IRON 多程式合併、opcode 傳遞），尚未開工。
- 較便宜的局部做法：融合 SiLU·mul（省 1 切換/層，約 4%）、QK-norm+RoPE（省 1/層）；批次（多請求列拼接）可攤平 Linear/norm/激活的切換，但 attention 的序列長度在程式載入時固定，需同長度分桶，尚未評估。

18. Flash attention accuracy at 4096 tokens (low priority): bf16 m/l/O state costs ~0.009 cos end-to-end on Z-Image 1024x1024 and leaves a few tokens with negative cosine; host attention does not. Fix if needed: fp32 O accumulator (kernel change). Also low priority: the encoder maps -0.0 to -1 LSB (old `EncodeBfp16Block8`), which `npu_engine_bge_reranker_test` currently depends on (score diff 0.0013 vs 0.069 with a correct encoder); understand why, then fix both together.

## 17b. Overlay phase 1: element-wise overlay works (2026-12-04)
- `assets/e31_eltwise_overlay.py` builds ONE 8-column xclbin whose cores run add / mul / silu / rms_norm / swiglu (=silu(in1)*in2, two kernel calls) chosen by an RTP (`Buffer(use_write_rtp=True)`) that the instruction stream writes before the data moves; the five variants differ in 5 instruction words per column only. The jit builds give xclbins that differ in ~62 bytes (build ids), so the exporter ships the first xclbin and the other instruction streams (same as the GEMM pitch4/sum variants). `tools/bench/npu_overlay_probe.cpp` loads `ovl_elt.xclbin` with the five insts: all five ops match numpy (cos 1.0000 add/mul/rms, 0.99996 silu/swiglu) and a 4-op cycle (add, mul, silu, rms) costs **0.371 ms** against **2.799 ms** for four separate xclbins (add, mul, gelu, layer_norm): the ~0.6 ms context switch per op disappears, op time itself is ~0.09 ms per 256x1024 block.
- Program memory is not a problem: kernel text sizes are silu 1.9 KB, gelu 2.3 KB, add 1.0 KB, mul 0.9 KB, rms 2.2 KB, rope 2.1 KB, layer_norm 2.2 KB (all under 16 KB together).
- Cache rule for probes: `flush()` inputs and `invalidate()` outputs, otherwise a re-read shows stale zeros.
- Next (phase 2): put the GEMM (4x4 cores on columns 0-3, A broadcast through memtiles of columns 4-7) and this element-wise core set (needs shim channels and cores of columns 4-7) in the same image so GEMM -> silu -> GEMM has no switch. Open: shim DMA channel budget on columns 4-7, rope (extra table input) and rms hd128 (tile 128) in the opcode set.

## 17c. Overlay phase 2: GEMM + element-wise in ONE image works (2026-12-04)
- `assets/e32_gemm_elt_overlay.py` builds the Q8 1024x1024 GEMM (4x4 cores, columns 0-3, unchanged core program) plus four opcode-driven element-wise cores (columns 4-7, row 2: add, mul, silu, rms_norm, swiglu) into one 8-column image; variants `gemm`, `add`, `mul`, `silu`, `rms`, `swiglu` share all workers and fifos and differ only in the runtime sequence (+ the op RTP). A's shim moved from the shims of columns 4-7 to columns 0-3 (their B uses 1 MM2S channel, A the second), which frees every shim DMA channel of columns 4-7 for the element-wise cores. Output: `/mnt/nvme-data/mbufo-models/npu-kernels/overlay_q8/` (`ovl.xclbin` + `ovl_<variant>.insts.bin`).
- Device check (`tools/bench/npu_overlay2_probe.cpp`, one xclbin loaded with six instruction streams): GEMM through the overlay equals the stock `q8_1024x1024` kernel (cos 1.000000) and is slightly faster (0.113 vs 0.121 ms per 64x1024x1024 block); add/mul/rms cos 1.0000, silu/swiglu 0.99996; the mixed cycle gemm, silu, mul, gemm, add costs **0.529 ms on the overlay against 5.671 ms with separate xclbins** (10.7x; each separate image costs ~1 ms of switching).
- Not yet in the overlay: GEMM m128/m256/pitch4/sum/Q4 variants (same trick, more insts), RoPE (extra table input; fits the in2 stream), RMSNorm with 128-wide rows, cross-slice RMSNorm (cols 4-7 are now taken), argmax/top-k, flash attention (own image, one switch per layer stays). Engine integration (kernel-name routing, buffer binding for the element-wise ops, bit-exactness vs the stock kernels) is the remaining work for production use.

## 17d. Overlay in the engine: Qwen3-0.6B decode 510 -> 286 ms/token (2026-12-04)
- `e32_gemm_elt_overlay.py` now builds 12 variants in one 8-column image and all pass on the device: GEMM m64 `gemm/pitch4/sum/sum_pitch4`, and element-wise `add, mul, silu, rms (weighted), swiglu, rms128 (weighted, 8 rows of 128 per tile), rope128, rope64`. The kernels were not too big for one core program (16 KB limit not reached), so no spatial split over the tiles of columns 4-7 was needed; RMSNorm/RoPE come from two row-looping wrapper sources (`assets/overlay/ovl_rms_rows.cc`, `ovl_rope_rows.cc`, separate objects: one source twice gives duplicate symbols). Second operand per op: weights repeated by the shim (zero-stride tap), RoPE tile t reads 1024 elements at t*hd (its first hd are token t's angles; the angle buffer needs 1024 elements of slack), silu a constant 2 KB tile (ignored).
- Engine switch: env `MBUFO_NPU_OVERLAY_DIR=<dir with ovl.xclbin + ovl_<variant>.insts.bin>` (default off) re-points the stock kernel names (`q8_1024x1024[_pitch4|_sum|_sum_pitch4]`, `add/mul/silu/rms_norm/rms_norm_hd128/rope_hd128/rope_hd64_..._262144`) to the overlay image at `NpuQuantGemmEngine::Init`; only silu needs a dummy second operand (`overlay_dummy()`). m128/m256, Q4, 256x256 tails, GELU/LayerNorm, cross-slice RMSNorm, argmax, top-k and flash attention stay separate images.
- Result (`npu_graph_models_test qwen-decode`, Qwen3-Embedding-0.6B Q8, same dispatch counts, same logits cos): 8 layers 168 -> 110 ms/token, **28 layers 510 -> 286 ms/token** (1.78x), accuracy identical (cos 0.9968..0.9955, same tokens). Waiting time on chains for 8 layers 129 -> 70 ms.
- What is left on the 286 ms: ~100 us per dispatch with 713 dispatches per 8-layer step (about 5 per layer-op) and the flash attention image switch per layer. Next levers: fewer dispatches (sum path + pitch4 steps are 520 of 713; GEMM K-block sums, one chain per layer), m128/m256 and Q4 in the overlay, flash attention on columns 4-7 or its own switch per layer.

## 17e. Where the ~0.1 ms per dispatch goes (chain-length sweep, 2026-12-04)
- `npu_overlay2_probe` (overlay image, 64x1024x1024 GEMM, 256x1024 silu/add blocks): a chain of 1 costs 0.103-0.111 ms; each extra dispatch in the chain adds only 0.034 ms (add), 0.047 ms (silu), 0.051 ms (GEMM). So ~55 us is fixed cost per chain (host submit + sync), the rest is per-dispatch device cost, and chaining is already effective: in decode the chains hold 5.4 dispatches on average (713 dispatches in 132 chains per 8-layer step). A mixed chain gemm/silu/mul/rms x16 (64 dispatches) runs at 45 us per dispatch.
- Estimate for the 8-layer step (110 ms, 70 ms waiting): 713 dispatches x ~47 us = 33 ms + 132 chains x ~55 us = 7 ms + ~16 flash image switches x ~0.8 ms = 13 ms: about 53 ms of the 70. Merging chains into ~3 per layer would save at most ~6 ms (5%); the sum/pitch4 steps (520 of 713 dispatches, ~25 ms) and the flash switches are the real remainder. Kernel-side options: K-block sums inside one instruction stream (the sum kernel is a GEMM with an identity selector, ~50 us for what is an add), fewer GEMM K-blocks per linear (K=1024 blocks are the unit; a 3072-wide FFN needs 3 blocks + sums), flash attention onto a few cores of the overlay.

## 17f. Long-K GEMM: K = 2048/3072/4096 accumulated in the core in ONE dispatch (2026-12-04)
- The overlay GEMM core now reads its K tile count from an RTP written by the instruction stream (`krtp`, one per core) behind a `WorkerRuntimeBarrier`: the core waits for `set(1)`, reads the RTP, then **must `release_with_value(-1)`** to re-arm; without the release the next dispatch reads the previous dispatch's stale K (symptom: wrong results and hangs only in a long-lived context, while every variant looked right when run once from a fresh context). New variants `gemm_k2/k3/k4` (K = 1024*S). Taps: A = `[S, 16 K tiles, 16 rows, 64]` with the slice stride = one device block (256x1024 elements; the K slices of a chunk are consecutive blocks), one fill per N tile (the free MB dimension carries the slice, so 4 BDs per shim; carrying the slice as extra fills exceeded the 16 BDs of the shim tile); B = one **composite** stream per column in the order `[N tile][slice][K tile]`, a plain linear tap (a strided per-slice tap needed too many BDs). The output is written once, no pitch4 workspace and no sum.
- Device (`npu_overlay2_probe`, one xclbin, shared with every other variant): K=2048 0.144 ms against 0.338 ms for 2 pitch4 + sum (2.3x), K=3072 0.184 vs 0.452 (2.5x), K=4096 0.217 vs 0.598 (2.8x); cos 0.99996 against a host sum of plain per-slice GEMMs and 0.99994 against the pitch4+sum chain. Qwen3 decode with the rebuilt image is unchanged (284 ms/token): the engine does not use the new variants yet.
- Engine work left for this: (1) repack resident Q8 weights into composite blocks `[N tile][slice][K tile]` for each (N block, group of up to 4 K blocks) - one arena BO region per group; (2) bias and residual currently enter the sum as extra operands through eye-GEMM pitch4 steps; with long-K they need either a sum of (long-K result, residual, bias) or extra K slices (needs contiguous A, so a residual copy next to the activations), to be decided; (3) choose the variant per K (1024 -> plain, 2048-4096 -> k2..k4, more -> k4 chunks + sum); (4) the same for Q4 and m128/m256 images.
