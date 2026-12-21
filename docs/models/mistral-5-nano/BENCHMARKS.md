# Mistral 5 Nano (95B-A7B Preview) benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory, `.55`, 2026-12-21.
Greedy decoding, `-c 16384`, thinking on.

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
perplexity, no reference comparison.

## Speed (single stream)

| Quantization | Decode (plain) | Decode (MTP) | Prefill |
| --- | --- | --- | --- |
| MXFP4_MOE | 38.0 tok/s | **62-100 tok/s** | see ladder below |
| UD-Q4_K_XL | 38.0 tok/s | not measured | not measured |

Prefill ladder (MXFP4_MOE, synthetic text, cold, thinking on, HTTP `usage`):

| Prompt tokens | Prefill |
| --- | --- |
| 658 | 1,605 tok/s |
| 2,562 | 2,074 tok/s |
| 5,102 | 1,651 tok/s |
| 9,944 | 2,109 tok/s |

The earlier 253 tok/s figure came from a 27-token prompt and is dominated by
fixed per-pass cost; it is not the throughput.

## Speculative decoding (MTP)

`--speculative mtp --mtp-model mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf -d 5`,
MXFP4_MOE, `-j 2`, 300 greedy tokens per prompt:

| Prompt | Plain | MTP (client) | Accepted / proposed |
| --- | --- | --- | --- |
| 1 | 38 tok/s | 77.7 tok/s | 189 / 262 |
| 2 | 38 tok/s | 62.0 tok/s | 155 / 300 |
| 3 | 38 tok/s | 100.0 tok/s | 106 / 122 |

Greedy output is byte-identical to plain decoding on all three prompts. MTP
under concurrent clients and with UD-Q4_K_XL was not measured.

## Verification suite

`tools/bench/verify_suite.py --suites semantic,tools_noop,tool_ladder
--tool-lengths 0,2048,8192` passes (tool ladder 9/9) with MTP on. The numeric
and bench suites do not apply: `mbufo bench` only supports the Qwen executor.
The full `tools/bench/model-bench.py` harness was not run (it needs a
reference server, and none exists for this architecture).

## Concurrency (MXFP4_MOE, `-j 4`, 200 tokens each, HTTP)

| Clients | Plan | Aggregate decode |
| --- | --- | --- |
| 1 | serial | 38.3 tok/s |
| 4 | `batched-w4` | 96.9 tok/s (2.5x) |
| 3 decode + one 4k-token prompt | batched, layered prefill | 54.8 tok/s while the prompt prefills; the prompt finishes in 8.5 s |

With `-j 1` the same 4 clients queue one at a time (38.2 tok/s).
Not measured: batched width 8, long contexts, MTP under concurrency.

## Long-context single stream (MXFP4_MOE, MTP on, `-c 140000`, 2026-12-21)

| Prompt tokens | Prefill |
| --- | --- |
| 2,070 | 1,974 tok/s |
| 32,264 | 2,103 tok/s |
| 127,744 | 2,028 tok/s (4 passes of 32,768) |

Decode, 400 greedy tokens with MTP: essay prompt 57.1 tok/s (165 of 367
drafts accepted), "banana x200" prompt 65.4 tok/s (208 of 363). Plain decode
38 tok/s.

## Single-stream matrix (the standard card from `docs/BENCHMARKS.md`)

MXFP4_MOE, MTP on, `-c 140000`, `-j 1`, cold KV, through the HTTP server. "—" = not measured yet (to be filled with `tools/bench/model-bench.py` after the Glimmer GEMM work frees the machine; the 95B weights do not fit next to the production models).

| Prefill (tok/s) | 2K | 8K | 32K | 64K | 128K |
|---|---:|---:|---:|---:|---:|
| MXFP4_MOE | 1974 | — | 2103 | — | 2028 |
| UD-Q4_K_XL | — | — | — | — | — |

| Decode (tok/s) | Prose | Fibonacci | JSON | Greedy code /128 | Repetitive |
|---|---:|---:|---:|---:|---:|
| MXFP4_MOE, MTP | 57.1 | — | — | — | 65.4 |
| MXFP4_MOE, plain | 38 | — | — | — | — |
| UD-Q4_K_XL, plain | 38 | — | — | — | — |

Concurrency: 4 clients, plain batched decode, 97 tok/s aggregate (MXFP4_MOE). Reference engine: none (llama.cpp has no `nemochonk` architecture), so correctness is greedy equality between AR and MTP plus the `verify_suite.py` ladder (9/9).


## Prompt cache (snapshot / fork / prefix reuse), 2026-12-21

Mistral 5 Nano used to report snapshot=false, fork=false, prefix_reuse=false, so every request prefilled its whole prompt. Now (without MTP) a session snapshot (K/V/indexer rows of every MQA block, GDP state + conv of every GDP block, frontier logits; host memory, ~50 MB at 1.7K tokens) is retained and restored by the shared continuation cache. With --speculative (MTP) the cache stays off: the MTP rows / h_last restore path is written but not verified.

Test (MXFP4_MOE, ~1670-token prompt = same long text + different one-line question, greedy, 4 sessions, no MTP):
| request | prefill tokens | cached tokens | wall (48 generated tokens) |
|---|---|---|---|
| A cold | 1672 | 0 | 2.05 s |
| B (shares 1663 tokens with A) | 1670 | 0 | 2.12 s |
| D (shares 1663 with A/B) | 9 | 1663 | 1.28 s |
| E (same) | 8 | 1663 | 1.28 s |
| exact repeat of B | 0 | 1673 | 0.60 s vs 1.47 s cold (24 tokens) |
Greedy output of the cached prefix request E and of the exact repeat equals the cold output byte for byte. Cold prefill itself is unchanged (~1100-1900 tok/s at 1.7K tokens). The first request after a shared prefix still prefills fully; the shared checkpoint is learned from the second one and used from the third on.
Also: SharedCheckpointSlack default 16 -> 4, so a short final message after a long shared system prompt (here a 7-token tail) can create the shared checkpoint.


## Concurrent cold prefill (default scheduler), 2026-12-21

Cold unique prompts, max_tokens=1, no rsync, tok/s over all prompt tokens (gb/pf2.py), MXFP4, --sessions 4, no MTP.
Before: waiting peers capped every prefill step at --prefill-chunk (512 rows); small passes starve the MoE GEMMs.
| case | single stream | 4 clients, before | 4 clients, after (step 2048 when only prefills wait) |
|---|---|---|---|
| ~1000-1250 tokens each | 1640-1805 | 1351-1440 (-18%) | 1679-1829 (tie or better) |
| ~230-350 tokens each | 842-1095 | 844-1073 | 840-972 (tie) |
Greedy output (120 tokens incl. reasoning) of 4 distinct prompts run concurrently equals the same prompts one by one (4/4). Same server with `--prefill-chunk 8192` gave 1671-1759, confirming the cause. A merged multi-request pass (PrefillChunks) is still not implemented and is not needed to reach single-stream speed.


## PrefillChunks wired, 2026-12-21

NemoRunner::PrefillChunks takes every eligible lane's next chunk in one call; each lane runs the unchanged single-session Prefill (same arithmetic and layer yield), so it is parity by construction and the interface is ready for one cross-session MoE pass later (trace: MBUFO_MIXED_TRACE prints `[nemochonk-multiprefill] lanes=N`; 11 merged calls in the run below).
Cold unique prompts, max_tokens=1, MXFP4, no MTP, tok/s over prompt tokens: single stream (~1100-1750 tokens) 1525-1677; 4 clients (~1300-1700 tokens each) 1525-1765. First-token top-5 logprobs of 4 concurrent distinct ~700-token prompts equal one-by-one exactly (difference 0.0, 4/4).
