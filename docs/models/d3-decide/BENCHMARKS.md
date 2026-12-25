# D3-Decide benchmarks (NPU + CPU)

`d3-lite`, `/v1/systemone`.

## Strix Halo

One `choice` question, 127 tokens.

| | MBufo | FLM v1.0.16 | vs FLM |
| --- | ---: | ---: | ---: |
| One decision | **66–74 ms** | 102 ms | 1.4–1.5x |
| 16 clients, finished requests/s | **26** | 10 | 2.6x |
| 16 clients, refused of 64 | **0** | 24 | |

## Windows (Krackan)

| Prompt tokens | Time |
| ---: | ---: |
| 109 | 108 ms |
| 214 | 168 ms |
| 496 | 279 ms |
| 887 | 682 ms |

| Clients | 1 question, requests/s | 3 questions, requests/s |
| ---: | ---: | ---: |
| 1 | 8.0 | 3.9 |
| 4 | 13.0 | 5.3 |
| 16 | 17.1 | 5.4 |

## Correctness

| Check | Result |
| --- | --- |
| `P(yes)` against FLM | 0.992–0.996 / 0.994 |
| Q8 on the NPU against FP32, 64 questions | 63/64 same answer, mean probability error 0.007 |
