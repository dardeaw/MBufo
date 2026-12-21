# Muse-Glimmer-1.5-30B benchmarks

AMD Strix Halo `gfx1151`, `.55`, 2026-12-21. Weights `UD-Q4_K_XL`, `-c 8192`,
greedy. Reference: local llama.cpp HIP build `3f4c934`, `-ngl 99 --jinja`.

## Correctness vs llama.cpp

Three short prompts, 160 generated tokens (reasoning included), compared as
text against llama.cpp's greedy output:

| Prompt | Identical prefix |
| --- | --- |
| Capital of France | 502 of 751 chars compared (diverges at a near-tie) |
| First ten primes | 455 of 457 |
| Translate to French | 762 of 764 |

Differences are late, at near-tied logits, as expected between different
kernels. This is not a bit-exact result and not a quality evaluation. The
earlier DFlash2 note (speculative greedy output differing from plain decoding)
still stands.

## Speed

| Case | MBufo | llama.cpp |
| --- | --- | --- |
| 1 client decode | 12.6 tok/s | 13.7 tok/s |
| 4 clients, aggregate | **35.5 tok/s** (was 13.1 before the joint pass) | 47.9 tok/s |
| 3 decode + 4k-token prompt, aggregate | 15.8 tok/s | not measured |

Glimmer is dense, so decode is bound by weight reads (18 GB at about
215 GB/s). Batching only helps if the weights are read once for all sessions.
Before the joint pass the batch shared only attention; QKV, FFN and the output
head ran once per session, so 4 clients gained nothing. `DecodeBatchJoint`
(`src/models/glimmer/engine.cpp`) now runs those GEMMs over all sessions'
rows and keeps RoPE, the KV write and attention per session.

**Still behind llama.cpp** on 4 clients (74%), and the mixed case with a long
prefill is much slower than decode-only. Not yet investigated: whether
`GlimmerGemm` at 2..8 rows picks a skinny kernel or a dequantizing path, and
whether the prefill chunk can ride the joint pass (`DecodeBatchWithChunk`
still uses the per-session loop).

## Prefill

Synthetic text, cold, `-c 16384`, HTTP `usage` (llama.cpp: `llama-server`
`/completion` timings, same prompts):

| Prompt tokens | MBufo | llama.cpp |
| --- | --- | --- |
| about 2.7K | 460-465 tok/s | 439 tok/s |
| about 10K | 462-470 tok/s | 388 tok/s |

Profile of a 10K-token prefill (`rocprofv3 --kernel-trace`): the tiled F16
WMMA GEMM takes 16.0 s of 22 s (73%, about 35 TFLOPS), weight dequantization
2.4 s (11%, repeated for every 2,048-token pass because prefix-cache boundaries
split the prompt), F32-to-F16 activation conversion 1.0 s, flash attention
0.9 s. Routing the same F16 weights through hipBLASLt instead gave 464-469
tok/s (+1%), so the GEMM is near the hardware's F16 rate. The 550 tok/s goal
was not reached.

## Decode with DFlash2

`--speculative dflash2 --dflash-model draft/dflash-Q4_K_M.gguf`, single stream,
300 greedy tokens, three prompts (plain decode: 12.8 tok/s on each):

| Draft | Prompt 1 | Prompt 2 | Prompt 3 |
| --- | --- | --- | --- |
| `dflash-Q4_K_M` | 49.9 tok/s | 29.8 tok/s | **66.5 tok/s** |
| `dflash-Q8_0` | 29.9 tok/s | 17.9 tok/s | 43.8 tok/s |
| `prakhar-Q2_K` | does not load (draft tensors fail to bind) | | |

The earlier 15-18 tok/s measurement (acceptance 17-19%) is superseded by
these runs; the cause of the difference was not isolated. Greedy output matches plain decoding exactly on
prompt 1; on prompts 2 and 3 it diverges after 111 and 559 characters (batched
verification rounds differently from single-row decode at near-tied logits).

DFlash2 is a one-stream accelerator, so with two or more resident requests the
runner now demotes every lane to plain joint batched decode (draft taps off, the
pending token forwarded in one shared pass) instead of serializing drafts. Before
this change 4 concurrent clients reached only 8 tok/s aggregate with the draft on;
now they reach 35.5 tok/s (the same as the draft-off server), while a single
client keeps the full DFlash2 rate (49.5 / 29.5 / 65.5 tok/s). A new request on a
session re-arms the draft taps, so speculation returns once the load drops.

## Verification suite

`tools/bench/verify_suite.py --suites semantic,tools_noop,tool_ladder` passes
plain (ladder 9/9 at 0 / 2048 / 8192 tokens) and with DFlash2 (6/6 at 0 / 2048).
Numeric and bench suites do not apply (`mbufo bench` is Qwen-only).

## Single-stream matrix (the standard card from `docs/BENCHMARKS.md`)

UD-Q4_K_XL, `-j 1`, cold KV, through the HTTP server, reference `llama.cpp 3f4c934`. "—" = not measured yet (to be filled with `tools/bench/model-bench.py` after the GEMM work).

| Prefill (tok/s) | 2K | 8K | 32K | 64K | 128K |
|---|---:|---:|---:|---:|---:|
| MBufo | 460-470 | — | — | — | — |
| llama.cpp | 439 | — | — | — | — |

| Decode (tok/s) | Prose | Fibonacci | JSON | Greedy code /128 | Repetitive |
|---|---:|---:|---:|---:|---:|
| MBufo plain | 12.8 | — | — | — | — |
| MBufo DFlash2 (`dflash-Q4_K_M`) | — | — | — | — | — |
| llama.cpp | 14.1 | — | — | — | — |

Measured on three mixed prompts (not the standard scenarios): plain 12.8 tok/s; DFlash2 49.9 / 29.8 / 66.5 tok/s. Prefill at about 10K tokens: 462-470 tok/s (llama.cpp 388).

Concurrency: 4 clients, plain batched decode 35.5 tok/s aggregate (llama.cpp 47.9); with DFlash2 enabled the lanes now fall back to the same batched decode (before: 8 tok/s).
