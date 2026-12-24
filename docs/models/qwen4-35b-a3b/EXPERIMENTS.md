# Qwen4-35B-A3B experiments

Context: AMD Strix Halo `gfx1151` (128 GB unified memory), `qwen4exp` architecture
(`Qwen4-35B-A3B-UD-Q4_K_M` and `UD-Q4_K_XL`), `mbufo bench` (`pp2048` / `pp4096` /
`tg128`) and HTTP `decode_scenarios.py` / `tool_ladder.py` unless noted.

## Retained changes

| Change | Outcome |
| --- | --- |
| `Q6_K` WMMA routed MoE, `F16`/`BF16` dense WMMA wiring, `HcCombine` VGPR reduction (`78e641fe`) | Retained. `mbufo bench` (`UD-Q4_K_M`): `pp2048 = 3,290.33`, `pp4096 = 3,263.24`, `tg128 = 65.57` tok/s. `UD-Q4_K_XL`: `pp2048 = 3,233.72`, `pp4096 = 3,225.24`, `tg128 = 63.97` tok/s. |
| Fix `Q4_0` MoE paired-dispatch corruption & `CopyConvertedQ4_0` rounding bias (`1ae7d1fb`) | Retained. Removed `kQ4_0` from `RoutedGatedF16Gemm` (`kPair=true`), routed unpaired `Q5_K` down projections to `down_tile_rows = 48`, and replaced `std::lround(x * id + 8.5F)` with `static_cast<int>(x * id + 8.5F)`. `UD-Q4_K_M` `tool_ladder.py` (`0..32K`) went from `8/15` (`5/9` on `0ac41563`) to `15/15 PASS`, `--validate-prefill 128` `cosine = 0.99`, and DFlash2 decode jumped (`json 82.0 -> 110.0`, `greedy_code 83.9 -> 103.8`, `repetitive 155.6 -> 218.5` tok/s). |
| DFlash2 high-concurrency bounds guard (`2fd79b6c`) | Retained. Clamped `bi == 0x7fffffff` fallback in `k_top16_of_list` and added `n_vocab` bounds check in `DequantRows256` / `k_dequant256`, fixing `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` at `C >= 4`. |
| Production default speculative mode (`MTP Q8_0`) | Retained. Matched `F16 KV` `prose` concurrency (`UD-Q4_K_M`, `C=1..8`): DFlash2 wins `C=1` (`85.4` vs `80.7` MTP / `62.2` AR), MTP wins `C=2` (`98.2`) and scales to `148.0` at `C=8`, while AR leads `C=4..8` (`130.8 / 154.9 / 169.0`). Production `:8741` keeps `mtp` as the balanced default. |
| Fused hyper-connection mix launched as 40 blocks (one per compute unit) instead of 96 | Retained. `tg256`, three interleaved rounds: `UD-Q4_K_M` 67.17/67.43/67.21 -> 68.14/68.19/68.11, `Q8_0` 61.08/61.08/61.09 -> 61.88/61.69/61.94 tok/s; greedy MTP output identical. 48 blocks read the same, 64 less. Flash-Next ROCmFP4 `tg128` is unchanged (37.3-37.6). |

## Rejected / reverted experiments

| Experiment | Outcome |
| --- | --- |
| Deeper weight prefetch in the fused hyper-connection mix (8 / 6 units ahead instead of 4) | Rejected; `tg128` 67.1 / 67.2 vs 67.3 tok/s, and the 6-unit variant changed the greedy text. |
| `GdnRowSplitKernel` `kGdnRows = 1` | Rejected; `-25` tok/s regression on prefill. |
| `kDenseF16MaxCols = 4096` | Rejected; `pp4096` `-14` tok/s regression. |
| `kDenseF16MinRows = 256` | Rejected; `pp4096` `-24` tok/s regression. |
| `MBUFO_PREFILL_TILE = 8192` | Rejected; 32K prefill `2,889` vs `2,961` tok/s. |
| Wave 5 `128x128` DenseF16 + `kSsmProjectionTileTokens = 16` | Rejected; `-31` tok/s regression. |
| Chunkwise WY GDN prefill | Rejected; `2,796` vs `3,263` tok/s on `UD-Q4_K_M`. |

| Hadamard+sign rotation for K4 quantization, December 2026 | Rejected: offline analysis on real Qwen4 post-RoPE K blocks (dump-k from reference_probe) shows average L2 error improvement of only 9.6% across all layers, below the 20% stop-loss threshold. Peak/RMS ratio averages 2.61 (close to Gaussian), indicating insufficient heavy-tailed outliers for rotation to help significantly. Synthetic data showed 38.6% improvement but real model behavior differs. Per spec discipline: measurement did not meet threshold, direction stopped without engine changes. |

| Disk eviction policy comparison (LRU vs MRU vs cost-aware), December 2026 | Deferred: Python simulation shows all policies perform identically in simple scenarios, but meaningful evaluation requires full tiered fixture infrastructure with realistic checkpoint sizes and access patterns. Current fake adapter tests don't expose enough control to differentiate policies effectively. Per spec discipline: step-0 measurement inconclusive, direction deferred pending better test harness. |

| Disk eviction policy comparison (LRU vs MRU), December 2026 | Tested: C++ tiered fixture shows LRU baseline achieves ~20% hit rate in rotation scenario with budget fitting N-1 conversations. Python simulation confirms both policies perform identically in simple cases. Meaningful differentiation requires more complex access patterns and realistic checkpoint sizes. Per spec discipline: step-0 measurement inconclusive, direction deferred pending better test harness or production workload data. |

| Adaptive Hadamard+sign K4 rotation in GPU engine (MBUFO_KV_Q4_ROT=adaptive), December 2026 | Implemented opt-in alongside the 4-bit key grid (--kv-quant k4v8): K blocks are sign-flipped and FWHT-rotated before 4-bit quantization when peak/RMS exceeds 3.5, flagged by negating the block scale, and inverse-rotated on scalar-attention and staging-dequant reads; the in-place WMMA kernel inverse-rotates flagged blocks in LDS after staging (single-session prefill stays on WMMA), and mixed-batch stays enabled via its F16 staging sub-route (blocked-direct i8 sub-route gated off). Verified live: two concurrent 256-token decodes under adaptive rotation ran as plan=batched-w2 and finished together in 7.9s wall, one output byte-identical to its sequential run. Quality on 8 greedy 128-token prompts is in the same band as plain K4 (mean common-prefix vs F16: adaptive 197, full 194, plain 200 chars; long prompt exact for all three). Prefill on WMMA in-place with the LDS inverse transform measures 2361/2212/2008/1950 tok/s at 2K/8K/32K/64K vs plain K4 WMMA 2970/2936/2754/2695 (-20..-28%, inverse-transform cost on the critical path); on the scalar route rotation arithmetic itself is within noise of no-rotation (2198/1887/1668/1519 vs 2265/1956/1722/1456). A staging-WMMA variant recovers prefill (2845/2790 tok/s at 32K/64K) but measured worse output agreement (extra F16 staging rounding), so it is used only inside mixed-batch, not single-session prefill. Full rotation (MBUFO_KV_Q4_ROT=1) is also available as a study mode. |
