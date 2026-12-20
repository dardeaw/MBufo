# D3-Decide (`d3-lite` / `d3-nano` / `d3-mini`) benchmarks (NPU)

Native in-process **XDNA2 NPU + CPU heterogeneous** (`mbufo serve d3` / `/v1/systemone`, decoupled from FLM sidecar `kMbufoDecide` in `34f65530`; group-wise g128 `HostLmHead` enabled on D3 readout).

## `.55` Strix Halo (Linux, XDNA2, Phase 4–5, 2026-12-20)

`d3-lite`, `119` prompt tokens, spam `choice` question (same machine, same session vs **`FLM v1.0.16`** `flm serve --decision d3:lite`):

| Metric | MBufo `d3-lite` (warm) | FLM v1.0.16 `d3:lite` (warm) | Delta |
| --- | ---: | ---: | ---: |
| Latency | **100.2 ms** | **98.9 ms** | **+1.3 ms (dead tie)** |
| `P(yes)` | 0.99648 | 0.99622 | **0.00026** |
| Confidence | 0.96622 | 0.96411 | 0.00211 |

## Windows (Krackan XDNA2, `:8741`, 2026-12-20)

- `d3-lite`, `d3-nano`, `d3-mini`: spot-checks and full battery PASS.
- `d3-turbo` / `d3-ultra` (~51 GB): weights downloaded; skipped on local RAM-constrained host.

## Correctness

| Check | Result |
| --- | --- |
| `.55` `d3-lite` vs FLM v1.0.16 `d3:lite` | Prob diff **`0.00026`** (virtually identical) |
| Windows FLM probability battery (`choice` / `noul` / `score`) | PASS — all match, **`maxpdiff ≤ 0.069`** |
| Group-wise g128 readout delta | Δ `0.002` verified PASS |
