# Swift Qwen4-35B-A3B benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory, measured 2026-12-25 with
`tools/bench/v2fast_bench.py`: MTP on (base model's `Q8_0` sidecar),
`--kv-quant q8`, `-c 262144`, `--sessions 1`, one request per cell. Another
model was loaded but idle on the same machine.

## Prefill (tok/s)

| Target tokens | `Q4_K_XL` | `Q8_0` |
| ---: | ---: | ---: |
| 2048 | 2,803 | 2,692 |
| 4096 | 2,891 | 2,874 |
| 8192 | 2,726 | 2,780 |
| 16384 | 2,716 | 2,657 |
| 32768 | 2,631 | 2,632 |
| 65536 | 2,543 | 2,534 |
| 131072 | 2,425 | 2,428 |
| 250000 | 2,274 | not measured |

## Decode, `Q4_K_XL`

Official sampling (temperature 1.0), thinking at `low`:

| Scenario | Tokens | Decode | Draft accepted / proposed |
| --- | ---: | ---: | --- |
| prose | 256 | 77.0 tok/s | 91 / 174 |
| fibonacci | 256 | 88.8 tok/s | 119 / 170 |
| json | 44 | 84.0 tok/s | 19 / 31 |
| code | 128 | 96.0 tok/s | 65 / 84 |
| repetitive | 256 | 87.3 tok/s | 115 / 156 |

`Q8_0` was not run through these scenarios. In the six check questions it
decoded at 54-81 tok/s, against 60-99 for `Q4_K_XL`.

## Answer length against the base model

Ten everyday questions, two seeds each, both at `xhigh` effort and temperature
1.0. Swift `Q4_K_XL` against Qwen4-35B-A3B `MXFP4_MOE`:

| Tokens over 20 answers | Base | Swift | Change |
| --- | ---: | ---: | ---: |
| Thinking | 13,994 | 14,438 | +3% |
| Answer | 10,847 | 9,264 | -15% |
| Total | 24,841 | 23,702 | -5% |
| Thinking, without the trip-planning question | 6,064 | 4,509 | -26% |
| Answer, without the trip-planning question | 7,506 | 6,560 | -13% |

Both models answered every question with a checkable result correctly. One
open-ended question (planning a two-day trip) took most of the thinking tokens
in both models and longer in Swift. The publisher reports 21-54% fewer median
tokens on its benchmarks, the most on agentic coding; those were not reproduced
here. Twenty answers are too few to put a firm number on the difference.
