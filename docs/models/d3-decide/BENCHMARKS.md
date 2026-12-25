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

### Host path and batching (Krackan, 2026-12-25)

`d3-lite` Q8, best of 5, ms. Attention uses the shared host core, the linear-attention scan runs in vectorised chunks of
64 tokens, and the last layer finishes only the token that is read.

| Prompt tokens | Before | Now |
| --- | ---: | ---: |
| 109 | 161 | **108** |
| 214 | 278 | **168** |
| 496 | 737 | **279** |
| 887 | 1690 | **682** |
| 4 prompts, 445 in all | 498 | **277** |

Requests that wait at the same time run as one NPU batch (`/v1/systemone`, requests/s):

| Clients | 1 question, before | 1 question, now | 3 questions, before | 3 questions, now |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5.4 | **8.0** | 2.1 | **3.9** |
| 4 | 5.8 | **13.0** | 2.2 | **5.3** |
| 16 | 5.8 | **17.1** | 2.1 | **5.4** |

## Correctness

| Check | Result |
| --- | --- |
| `.55` `d3-lite` vs FLM v1.0.16 `d3:lite` | Prob diff **`0.00026`** (virtually identical) |
| Windows FLM probability battery (`choice` / `noul` / `score`) | PASS — all match, **`maxpdiff ≤ 0.069`** |
| New host path in FP32 vs the previous one | Same probabilities to 4 decimals (8 prompts, 103–887 tokens) |
| Q8 on the NPU vs FP32, 64 questions | Same answer 63/64 before and now; mean probability error 0.0056 before, 0.0070 now; largest 0.033 before, 0.029 now |
| Group-wise g128 readout delta | Δ `0.002` verified PASS |

## Against FLM v1.0.16 (`.55` Strix Halo, 2026-12-25)

`d3-lite`, one `choice` question, 127 tokens, `/v1/systemone`, median of eight.

| | MBufo | FLM |
| --- | ---: | ---: |
| Latency | **66–74 ms** | 102 ms |
| `P(yes)` | 0.992–0.996 | 0.994 |
| 16 clients, finished requests/s | **26** | 10 |
| Refused of 64 | **0** | 24 |
