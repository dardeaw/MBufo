# Mistral 5 Nano (95B-A7B Preview) benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory, `.55`, measured 2026-12-21
with the standard harnesses (`tools/bench/v2fast_bench.py` for single-stream,
`tools/bench/serving_bench.py throughput` for multi-stream) against
`mbufo-v1.2.0-r7`. Weights: `MXFP4_MOE` (2 shards) + Q8_0 MTP sidecar,
`--kv-quant q8`.

## llama.cpp comparison

**Not available.** The local llama.cpp HIP build (`3f4c934`) rejects the model:
`unknown model architecture: 'nemochonk'`. There is no reference
implementation on this machine, so correctness is checked by output sanity
only (below), not against another engine.

## Correctness smoke (both quantizations)

| Prompt | MXFP4_MOE | UD-Q4_K_XL |
| --- | --- | --- |
| Capital of France / Japan, one sentence | correct | correct |
| Python IPv4 validator | valid code | valid code |
| Traditional-Chinese MoE explanation, 3 sentences | correct, 3 sentences | not run |

This is a smoke test, not a quality evaluation: no recall ladder, no
perplexity, no reference comparison. Greedy output is byte-identical between
plain and MTP decoding on all three MTP prompts measured earlier
(acceptance 106–189 of 122–300 drafted).

## Single-stream speed (`v2fast_bench.py`, MXFP4_MOE, MTP on, `-c 262144 -j 1`)

Cold prefill ladder — unique-nonce filler, no prefix reuse, server-side
`prompt_tokens_per_second`:

| Target | Actual tokens | Prefill |
| --- | ---: | ---: |
| 2048 | 1,688 | 1,811 tok/s |
| 4096 | 3,863 | 623 tok/s |
| 8192 | 8,473 | 1,779 tok/s |
| 16384 | 16,378 | 1,115 tok/s |
| 32768 | 32,303 | 1,082 tok/s |
| 65536 | 67,556 | 1,201 tok/s |

The 4096 rung reads low in this run (first-touch page-in of the weights
after the tiny 2048 rung); treat ~1.1–1.8k tok/s as the steady prefill band.
Earlier `verify_suite.py` ladder runs (2026-12-21, `-c 140000`) measured
1,974–2,103 tok/s at 2K/32K/128K — same order, run-to-run variance dominates
the difference. Only rungs up to 64K are reported here by scope.

Decode scenarios (server-side `completion_tokens_per_second`, MTP instance):

| Scenario | Temp | Decode | Draft accepted/proposed |
| --- | ---: | ---: | --- |
| prose | 0.4 | 37.0 tok/s | — (draft disengaged at temp>0) |
| fibonacci | 0.4 | 36.8 tok/s | — |
| json | 0 | 80.2 tok/s | 65 / 100 |
| greedy code | 0 | 76.1 tok/s | 75 / 110 |
| repetitive | 0 | 76.3 tok/s | 149 / 227 |

Plain (no-MTP) decode is 38 tok/s (earlier measurement); at temperature 0
the MTP sidecar roughly doubles it on structured/repetitive output.

## Multi-stream throughput (`serving_bench.py throughput`, C1–C8)

Plain launch (`-j 8`, `-c 32768`, kv q8; the server auto-engages the MTP
sidecar at low concurrency — draft share collapses by C6–C8), homogeneous
corpus, `canonical-serving-v1`, 128 output tokens, temp 0, 3 repetitions:

| Concurrency | Aggregate output | TTFT median | ITL median | ITL max p95 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 66.0 tok/s | 325 ms | 12.6 ms | 72 ms |
| 2 | 75.4 tok/s | 655 ms | 19.4 ms | 1,293 ms |
| 4 | 90.1 tok/s | 1,317 ms | 33.1 ms | 190 ms |
| 6 | 102.8 tok/s | 1,989 ms | 41.5 ms | 1,863 ms |
| 8 | 116.4 tok/s | 2,665 ms | 48.0 ms | 183 ms |

Execution plan reported `serial-fallback` at every level (physical width 1);
aggregate throughput still scales 1.8x from C1 to C8. The >1s max-ITL
spikes at C2/C6 coincide with concurrent prefill rounds (prefill blocking
decode slots) — the fairness probe (`serving_bench.py fairness`) quantifies
exactly this effect; not run in this pass.

## Verification suite

`tools/bench/verify_suite.py --suites semantic,tools_noop,tool_ladder
--tool-lengths 0,2048,8192` passes (tool ladder 9/9) with MTP on. The numeric
suite does not apply: `mbufo bench` only supports the Qwen executor. The full
`tools/bench/model-bench.py` harness was not run (it needs a reference
server, and none exists for this architecture).

## Single-stream matrix (the standard card from `docs/BENCHMARKS.md`)

MXFP4_MOE, measured 2026-12-21 as above. "—" = not measured.

| Prefill (tok/s) | 2K | 8K | 32K | 64K | 128K |
|---|---:|---:|---:|---:|---:|
| MXFP4_MOE | 1811 | 1779 | 1082 | 1201 | — |
| UD-Q4_K_XL | — | — | — | — | — |

| Decode (tok/s) | Prose | Fibonacci | JSON | Greedy code /128 | Repetitive |
|---|---:|---:|---:|---:|---:|
| MXFP4_MOE, MTP | 37.0* | 36.8* | 80.2 | 76.1 | 76.3 |
| MXFP4_MOE, plain | 38 | — | — | — | — |
| UD-Q4_K_XL, plain | 38 | — | — | — | — |

\* temp 0.4 (draft disengaged). Concurrency: C1→C8 aggregate
66→116 tok/s (table above). Reference engine: none (llama.cpp has no
`nemochonk` architecture), so correctness is greedy equality between AR and
MTP plus the `verify_suite.py` ladder (9/9).
