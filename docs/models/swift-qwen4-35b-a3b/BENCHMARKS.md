# Swift Qwen4-35B-A3B benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory.
`tools/bench/v2fast_bench.py`: MTP on (base model's `Q8_0` sidecar),
`--kv-quant q8`, `-c 262144`, `--sessions 1`.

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

`Q8_0` decodes at 54-81 tok/s.

## Multi-stream throughput (`serving_bench.py throughput`, C1-C8)

`Q4_K_XL`, `--sessions 8 -c 32768`, kv f16, MTP on. The tool's default prompt
(repeat code, then write an article), 256 output tokens, temp 0, 1 warm-up:

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 1 | 3 | 110.4 | 119.7 | 8.4 / 8.6 ms | 2.31 / 2.37 s | 1,352 |
| 2 | 6 | 123.8 | 72.7 | 13.8 / 16.0 ms | 3.87 / 4.42 s | 1,351 |
| 4 | 12 | 167.0 | 48.3 | 21.6 / 22.9 ms | 6.01 / 6.23 s | 1,336 |
| 8 | 24 | 182.1 | 29.6 | 36.5 / 42.4 ms | 10.20 / 11.33 s | 1,315 |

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

Both models answered every question with a checkable result correctly.
