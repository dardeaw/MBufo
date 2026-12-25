# Inkling 2 Mini experiments (MBufo notes)

Upstream-concept audit (menu item #8, 2026-12-15): upstream `inkling2` perf
commits reviewed against this engine. Only concepts that map onto this
codebase within the ≤3-day budget, with bit-exact verification available,
were taken. Everything else is recorded here so it is not re-litigated.

## Taken

| Upstream change | This engine | Why it fits |
|---|---|---|
| #1618: Q8_0 sink/conv projections take the batched (fused) path via an F32 widened copy | Already the shape here: `inkling_gemm_qin` routes Q8_0 through the narrow-Q8_0 decode/multi kernels, and `attn_sink_proj` even joins a triple decode (`LaunchNarrowQ80TripleDecode`). No PadRowsToF32 widening exists or is needed. | Fork already ahead: upstream widened Q8_0→F32 to reach its F32/F16/BF16-only kernels; fork's Q8_0-native kernels avoid the copy entirely. Nothing to port. |
| #1420: far-tile fast path (skip mask, bias gather and idle rescale on tiles older than the bias extent) | Taken through the shared WMMA prefill (`flash_wmma_bias.hip.cpp`), which replaced this model's own F16 and blocked-KV prefill kernels. The loop over far tiles is compiled separately from the near one. | The bias gather in the tile loop, not the branch, was the cost: it pushed the kernel into VGPR spills on every tile. With it out of the far loop, one full-context layer at 250K keys and 512 queries went from 297 to 68 ms (F16 KV). |
| - | 2,048-token prefill chunks over a linear window, with the residual stream in F16 | Fewer weight reads per token; the linear window also stops a wide chunk from overwriting ring rows that it still has to read. |
| - | Short convolutions add straight into the residual, and only the live bank slots are frozen between loop passes | Removes elementwise passes that were memory-bandwidth bound. |
| - | Sampled requests draft as well; draft policy costs re-measured (plain step 29.4 ms, round 41.6 ms + 5.0 ms per draft) and the probe interval raised from 12 to 64 steps | Drafting never ran above temperature 0. Fibonacci at 0.4 went from 33.8 to 41.7 tok/s. With the old 12-step probe, prose lost 1-2% to drafts that were rejected; at 64 it is level. |

## Measured, not taken

| Upstream change | Verdict here |
|---|---|
| #1409 fused loop-controller norms (apply also normalises, ≥512 tokens) | Not taken. Pair-norm+down (`FusedPairNormDown`, n ≤ 8) and gate projection+apply (`FuseGateProjApply`, F16 rank-64 gates at any n) are already fused. The remaining input RMSNorms (`attn_*_inp_norm`) sit on separate per-stream inputs, so folding them in needs new weight layouts and kernels, for an upstream-measured +0.7% at pp512 and −1% at pp64. |
| #1458 short-ubatch gate tiles (16/32-token tiles below ~900 tokens), padding-wave skips | Not taken. These tune upstream's own gate GEMM shapes; the gate here is a different kernel (`FuseGateProjApplyWmmaPrefillKernel`, 32-token tiles), so the measured upstream gains do not carry over. |
| #1401 vision encoder 2–2.5× (926-line rewrite) | Not taken: full rewrite, way over budget. Fork's `vision.hip` (525 lines) would need the same treatment; revisit only if vision latency becomes the measured bottleneck. |
| #1415 4,096-token lone prefill passes, #1589 256-token tiles + fused controllers, #1431 MALL/DLC expert reads, #1452 controller coalesce/576 threads | Not taken: each is entangled with upstream's engine/scratch/cache architecture (state layout, cache adapter, scratch arena). Prefill here runs 2,048-token chunks; 3,072 and 4,096 were slower (1,766 and 1,778 against 1,790 tok/s at 12K). |
| Q8_0 weights dequantized once per pass for the shared F16 GEMM | Not taken: 2,037 / 2,020 tok/s with it, 2,078 / 2,047 without (pp12288, two runs each). |
| - Loop-layer norms written in place as F16 over their F32 input (saves one buffer) | Rejected: blocks overwrite rows that others still read, so the output changes between runs. With the separate buffer prefill stays within 3% (2,012 / 2,082 / 1,954 to 1,962 / 2,015 / 1,906 tok/s at 2K / 8K / 26K, one run each) and decode at 36 tok/s. |

## Numerics traps learned from upstream (adopted as rules)

- `ss += v*v` unrolled accumulation and compiler contraction in fused tails
  are *not* byte-identical; upstream writes explicit FMAs. Fork's hot
  reductions (RMSNorm cached path, attention online softmax) must keep
  their current association order under any future fusion — see also the
  `-ffast-math` regression in `qwen_dflash_gpu_test` (menu item #1 fix):
  fast-math reassociation broke serial-vs-batched bit-exactness.
- "Equal within noise" upstream ablations used ±0.2–3% bands on prefill;
  anything below that is not worth a kernel variant here.
