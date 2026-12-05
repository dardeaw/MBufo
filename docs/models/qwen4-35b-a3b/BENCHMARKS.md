# Qwen4-35B-A3B benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory, HTTP, greedy unless noted,
thinking off. Targets: Unsloth `UD-Q4_K_XL` and `UD-Q4_K_M`; MTP sidecar
`mtp-Qwen4-35B-A3B-Q8_0.gguf`. **Every row below names its decode mode (AR =
speculative off, MTP = speculative on) and KV type; numbers from different
modes are never comparable.**

llama.cpp reference: `5d9e5ac30` (September build) cannot load `qwen4exp`
(`llama_bench: error: failed to load model`). Upstream added `qwen4exp` later
(`74e7f4465 model: qwen4`, MTP in `a105b1924`); the llama.cpp comparison
below uses that support.

## Retained measurements (v0.44–v0.45.3, not yet re-run on a frozen build)

| Source | Quant | Mode | KV | Metric | MBufo |
| --- | --- | --- | --- | --- | ---: |
| README speed table, 2K prompt | Q4_K_XL | MTP sidecar available; see note | F16 | prefill | 2039.5 tok/s |
| README speed table, 2K prompt | Q4_K_M | idem | F16 | prefill | 1909.7 tok/s |
| README speed table, 250K prompt | Q4_K_XL / Q4_K_M | idem | F16 | prefill | 1537.8 / 1884.1 tok/s |
| README llama.cpp section, 2K | Q4_K_XL / Q4_K_M | AR | blocked-Q8 | prefill | 1,693 / 2,216 tok/s |
| README llama.cpp section, 2K | Q4_K_XL / Q4_K_M | AR | blocked-Q8 | decode | 52.9 / 54.7 tok/s |
| v0.44.0 `mbufo bench` pp2048 / tg128 | Q4_K_XL | MTP | default | prefill / decode | 1861.89 / 87.09 tok/s |
| v0.44.0 `mbufo bench` pp2048 / tg128 | Q4_K_M | MTP | default | prefill / decode | 1909.74 / 79.45 tok/s |

Note on the README speed table: its decode block is headed "speculative
enabled" while the llama.cpp paragraph says "speculative decoding off".
Both statements apply to different runs (F16 KV and MTP versus blocked-Q8 KV
and AR), which is why the two prefill values at 2K differ. The next section
replaces them with one labelled sweep.

## Frozen-build comparison attempt, December 5 (Q4_K_M, F16 KV, HTTP)

Driver: `tools/bench/model-bench.py` (`artifacts/bench.json`), MBufo v0.45.2
(`2833b75c`) against llama.cpp `4066b9d40` (HIP, gfx1151, `-fa on`, context
70,656, upstream `qwen4exp` with `draft-mtp`). Workload "story": pp2048 of
synthetic text plus an instruction to write a long story, tg128, greedy,
thinking off. `UD-Q4_K_M`, MTP sidecar Q8_0. Both sides use the default (F16) KV.

**These are not final numbers.** The host was shared (the Inkling server on
:8742, lemonade embedding services and opencode were running; load average 8
to 9), production :8741 was stopped for the run. MBufo prefill varied from
1,027 to 2,419 tok/s between identical runs, so only decode is repeatable
(53.3 to 59.2 tok/s across four runs, sd 0.14 within one).

| Depth | Mode | MBufo pp / tg tok/s | llama.cpp pp / tg tok/s |
| ---: | --- | --- | --- |
| 0 | AR | 1,202.6 ± 144.8 / 57.96 ± 0.14 (n=3) | 1,029.5 / 40.11 |
| 0 | MTP | not obtained (model ended at 124 of 128 tokens) | 1,005.3 / 41.35 (0.86 accepted per step) |
| 8,192 | AR | not obtained | 876.5 / 38.04 |
| 8,192 | MTP | not obtained | 901.3 / 37.58 |
| 32,768 | AR | not obtained | 616.3 / 33.87 |
| 32,768 | MTP | not obtained | 598.6 / 32.65 |
| 65,536 | AR | not obtained | 455.9 / 29.63 |
| 65,536 | MTP | not obtained | 422.9 / 26.82 |

"Not obtained" means the driver rejected the row: after a cached synthetic
prefix, MBufo's Q4_K_M model answered with a short refusal ("I cannot fulfill
this request ...") and stopped before 128 tokens, 8 to 124 tokens depending on
depth. A direct check shows the same behaviour on cold prompts, and the output
differs between a first and a repeated request, so it is the model reacting to
the word-salad corpus (and numerically sensitive), not a cache fault. llama.cpp
did not stop early on the same prompts, which is itself unexplained: do not
read the missing MBufo cells as measured values. Use a natural-text corpus
or a workload that cannot be refused before rerunning.

The llama.cpp MTP row is 3% slower than its AR row at depth 0 and acceptance is
below one token per step; its MTP gain at this configuration is nil.

## TODO

- [ ] Freeze a release, then rerun the table above on an idle host with a corpus the model does not refuse; fill the MBufo MTP and depth cells.
- [ ] Prose, code and repetition decode workloads per mode.
- [ ] Concurrency (C2/C4) once single-user cells are final.