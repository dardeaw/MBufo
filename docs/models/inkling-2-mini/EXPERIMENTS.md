# Inkling 2 Mini experiments (MBufo notes)

Upstream-concept audit (menu item #8, 2026-12-15): upstream `inkling2` perf
commits reviewed against this engine. Only concepts that map onto this
codebase within the ≤3-day budget, with bit-exact verification available,
were taken. Everything else is recorded here so it is not re-litigated.

## Taken

| Upstream change | This engine | Why it fits |
|---|---|---|
| #1618: Q8_0 sink/conv projections take the batched (fused) path via an F32 widened copy | Already the shape here: `inkling_gemm_qin` routes Q8_0 through the narrow-Q8_0 decode/multi kernels, and `attn_sink_proj` even joins a triple decode (`LaunchNarrowQ80TripleDecode`). No PadRowsToF32 widening exists or is needed. | Fork already ahead: upstream widened Q8_0→F32 to reach its F32/F16/BF16-only kernels; fork's Q8_0-native kernels avoid the copy entirely. Nothing to port. |

## Measured, not taken

| Upstream change | Verdict here |
|---|---|
| #1420 far-tile fast path (skip mask/bias/idle rescale when every key is ≥ window behind the block) | Not applicable as written. Upstream's prefill is WMMA-tiled (`attn_prefill_db`) with the bias gather inside the tile loop. Fork's prefill is per-token kernels (`InklingAttnWave32Kernel` / split-K): the rel-bias test `dist < rel_extent` is already a single predicate per key, and hoisting it out of the strided wave loop saves only the branch on far keys — sub-noise by upstream's own ablation ("equal within noise" for the window/near variant, ±0.2% for the decode-side far path). Skipping the rescale (`acc *= exp(m-mn)` when `mn == m`) would also change rounding vs the current unconditional form; not worth it without a profiler showing the branch dominates, which upstream's ablations contradict (global visits bound by neither LDS nor ALU). |
| #1409 fused loop-controller norms (apply also normalises, ≥512 tokens) | Not taken. Fork already fuses what upstream fused: `FusedPairNormDown` + `FuseGateProjApply` (n ≤ 8) / `GateFuseApply` (n > 8) cover pair-norm+down and gate apply. The remaining unfused input RMSNorms (`attn_*_inp_norm` before q/k/v projections) fold into the controller apply only when the controller output *is* the normed input — in fork's layout the norms sit on separate per-stream inputs (`attn_base` / `d_fuse_a/b/c`), so the fusion would need the same k-interleaved BF16 weight copies upstream added (`CtlWeightsK4`), i.e. new kernels + layout work clearly over the 3-day budget for an upstream-measured +0.7% at pp512 and −1% at pp64. |
| #1458 short-ubatch gate tiles (16/32-token tiles below ~900 tokens), padding-wave skips | Not taken. These tune upstream's own WMMA tile shapes (`k_gate_v2<16/32>`, `k_gemm4` padding waves). Fork's short-turn path already uses the narrow-Q8_0 decode kernels at n ≤ 8 and split-K attention from 2K positions; the upstream gains (16 tok: 99→82 ms gate time) are inside kernels this engine does not have. Porting means rewriting the gate GEMM, not stealing a trick. |
| #1401 vision encoder 2–2.5× (926-line rewrite) | Not taken: full rewrite, way over budget. Fork's `vision.hip` (525 lines) would need the same treatment; revisit only if vision latency becomes the measured bottleneck. |
| #1415 4,096-token lone prefill passes, #1589 256-token tiles + fused controllers, #1431 MALL/DLC expert reads, #1452 controller coalesce/576 threads | Not taken: each is entangled with upstream's engine/scratch/cache architecture (state layout, cache adapter, scratch arena). Fork's equivalent knobs (`PrefillChunkTokens`, split-K thresholds) already exist per-path. |

## Numerics traps learned from upstream (adopted as rules)

- `ss += v*v` unrolled accumulation and compiler contraction in fused tails
  are *not* byte-identical; upstream writes explicit FMAs. Fork's hot
  reductions (RMSNorm cached path, attention online softmax) must keep
  their current association order under any future fusion — see also the
  `-ffast-math` regression in `qwen_dflash_gpu_test` (menu item #1 fix):
  fast-math reassociation broke serial-vs-batched bit-exactness.
- "Equal within noise" upstream ablations used ±0.2–3% bands on prefill;
  anything below that is not worth a kernel variant here.
