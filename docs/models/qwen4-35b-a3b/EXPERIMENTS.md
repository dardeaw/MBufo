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

## Rejected / reverted experiments

| Experiment | Outcome |
| --- | --- |
| `GdnRowSplitKernel` `kGdnRows = 1` | Rejected; `-25` tok/s regression on prefill. |
| `kDenseF16MaxCols = 4096` | Rejected; `pp4096` `-14` tok/s regression. |
| `kDenseF16MinRows = 256` | Rejected; `pp4096` `-24` tok/s regression. |
| `MBUFO_PREFILL_TILE = 8192` | Rejected; 32K prefill `2,889` vs `2,961` tok/s. |
| Wave 5 `128x128` DenseF16 + `kSsmProjectionTileTokens = 16` | Rejected; `-31` tok/s regression. |
| Chunkwise WY GDN prefill | Rejected; `2,796` vs `3,263` tok/s on `UD-Q4_K_M`. |
