# Mistral 5 Nano (95B-A7B Preview) benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory, `.55`, measured 2026-12-22
with the standard harnesses (`tools/bench/v2fast_bench.py` for single-stream,
`tools/bench/serving_bench.py throughput` for multi-stream) against
`mbufo-v1.2.0-r7`. Weights: `MXFP4_MOE` (2 shards) + Q8_0 MTP sidecar
(speculative decoding on by default), `--kv-quant q8`, thinking off, quiet
machine (no other benchmark or request running during the runs).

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
plain and MTP decoding on the three MTP prompts measured earlier
(acceptance 106-189 of 122-300 drafted).

## Single-stream cold prefill, 2K to 246K (`v2fast_bench.py`, `-c 262144`, `--sessions 1`)

Unique-nonce filler (no prefix reuse), `max_tokens=1`, server-side
`prompt_tokens_per_second`, one request per rung:

| Target | Actual tokens | Prefill | Wall |
| --- | ---: | ---: | ---: |
| 2048 | 1,689 | 2,040 tok/s | 0.9 s |
| 4096 | 3,864 | 2,021 tok/s | 2.0 s |
| 8192 | 8,600 | 1,982 tok/s | 4.4 s |
| 16384 | 15,694 | 2,114 tok/s | 7.5 s |
| 32768 | 35,314 | 2,012 tok/s | 17.7 s |
| 65536 | 61,805 | 2,147 tok/s | 29.0 s |
| 131072 | 133,093 | 2,079 tok/s | 64.3 s |
| 250000 | 246,276 | 1,957 tok/s | 126.3 s |

Prefill is flat at about 2.0-2.1K tok/s from 2K to 246K tokens (spread
1,957-2,147, +-5%). Prompts under about 1K tokens read lower (1.2-1.8K tok/s)
because of fixed per-pass cost, not throughput.

### Run-to-run stability

An earlier pass of this ladder on the shared production server (other models
resident) read 623-1,811 tok/s with unexplained dips (4K rung 623, 16K-64K
about 1.1-1.2K). That was not reproducible on an otherwise idle machine: this
pass, a repeat on the same build with `--sessions 2`, the production binary and
the release build all gave 1,935-2,127 tok/s on the 2K-16K rungs (about 20
single requests, plus 4-request groups at 1.5K-16K tokens: 1,985-2,123), and the
first request after a fresh model load is not slower (2,062 tok/s). The
engine itself is stable; the earlier dips are consistent with other work
competing for the GPU or unified memory (the host runs close to its RAM limit
with `vm.swappiness=100` and several resident models), but that cause was
not proven. Quote prefill numbers only from an idle machine.

## Single-stream decode scenarios (`v2fast_bench.py --phase decode`)

Server-side `completion_tokens_per_second`, MTP on:

| Scenario | Temp | Tokens | Decode | Draft accepted / proposed |
| --- | ---: | ---: | ---: | --- |
| prose | 0.4 | 256 | 48.8 tok/s | 118 / 300 |
| fibonacci | 0.4 | 256 | 65.1 tok/s | 161 / 251 |
| json | 0 | 103 | 79.1 tok/s | 63 / 96 |
| greedy code | 0 | 128 | 70.9 tok/s | 71 / 115 |
| repetitive | 0 | 256 | 65.7 tok/s | 135 / 237 |

Plain (no-MTP) decode is 38 tok/s. With MTP on, sampled requests speculate
too (the runner now opts into constrained speculative decode): prose and
fibonacci at temp 0.4 run at 48.8 and 65.1 tok/s respectively, and the
temp-0 rows roughly double the plain rate on structured output.

### Draft gate at a low temperature (2026-12-25)

The gate that ends a draft block reads the MTP head's own probability instead
of the temperature-sharpened one. F16 KV, `-c 32768`, 256 tokens, harmonic mean
over 8 seeds (temperature 0.4) or 4 seeds (1.0):

| Prompt | Temp | Before | After | Drafts proposed before / after |
| --- | ---: | ---: | ---: | ---: |
| short story | 0.4 | 47.6 | 49.8 | 2,512 / 1,817 |
| fibonacci | 0.4 | 63.9 | 65.7 | 2,013 / 1,756 |
| LRU cache | 0.4 | 56.6 | 56.6 | 2,275 / 1,860 |
| short story | 1.0 | 48.3 | 48.5 | 892 / 892 |
| fibonacci | 1.0 | 63.6 | 64.1 | 868 / 868 |
| LRU cache | 1.0 | 56.2 | 56.6 | 907 / 907 |

Prefill dispatch variants (one or two blocks per WGP everywhere, half or double
the persistent MoE grid) were no faster: 1,915-2,111 against 2,044-2,135 tok/s
at 2K-16K tokens, with identical output.

## Multi-stream throughput (`serving_bench.py throughput`, C1-C8)

Re-measured 2026-12-22 against `mbufo-v1.2.0-r17` (build `5dbb65eb`).
Server: `--sessions 8 -c 32768`, kv f16, MTP sidecar on. Homogeneous corpus,
`canonical-serving-v1`, 128 output tokens, temp 0, 1 warm-up and 3
repetitions per level:

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 1 | 3 | 64.8 | 78.0 | 13.0 / 13.0 ms | 1.98 / 1.98 s | 1,276 |
| 2 | 6 | 83.0 | 56.1 | 18.7 / 20.7 ms | 2.98 / 3.09 s | 1,269 |
| 4 | 12 | 92.3 | 32.2 | 32.0 / 33.3 ms | 5.39 / 5.55 s | 1,267 |
| 6 | 18 | 108.3 | 25.5 | 40.0 / 40.5 ms | 7.08 / 7.14 s | 1,264 |
| 8 | 24 | 117.6 | 21.5 | 47.4 / 48.1 ms | 8.69 / 8.76 s | 1,260 |

Aggregate output scales 1.81x from C1 to C8, essentially unchanged from the
kv-q8 pass above (115.0 tok/s at C8): KV f16 costs nothing measurable here.
The draft is engaged at low concurrency (C1 229/329 drafted tokens
accepted) and effectively off from C6 (23/36, then 8/12 at C8). TTFT is not
reported by this harness version (columns `-`). The fairness probe
(`serving_bench.py fairness`) was not run.

## Verification suite

`tools/bench/verify_suite.py --suites semantic,tools_noop,tool_ladder
--tool-lengths 0,2048,8192` passes (tool ladder 9/9) with MTP on. Not re-run in
this pass. The numeric suite does not apply: `mbufo bench` only supports the
Qwen executor. The full `tools/bench/model-bench.py` harness was not run (it
needs a reference server, and none exists for this architecture).
