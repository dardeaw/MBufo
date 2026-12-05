# Qwen4-35B-A3B benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory, HTTP, greedy unless noted,
thinking off. Targets: Unsloth `UD-Q4_K_XL` and `UD-Q4_K_M`; MTP sidecar
`mtp-Qwen4-35B-A3B-Q8_0.gguf`. **Every row below names its decode mode (AR =
speculative off, MTP = speculative on) and KV type; numbers from different
modes are never comparable.**

llama.cpp reference: `4066b9d40` (HIP, gfx1151, `-fa on`) with its `qwen4exp` support and `draft-mtp`.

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

## Prefill and decode, MBufo vs llama.cpp (December 5, Q4_K_M, F16 KV, HTTP)

MBufo v0.45.2 (`2833b75c`) against llama.cpp `4066b9d40`, one server at a time
on an otherwise idle GPU (production :8741 stopped; GPU use 0% before each run).
Driver: `tools/bench/http_pp_tg.py`. Each cell is the median of 3 requests,
each with a different slice of natural text (an English corpus built from the
repository docs) behind a unique id line, so no prompt cache can hit. Raw
`/v1/completions` text, greedy, `presence_penalty` 0, exactly 128 tokens
(`ignore_eos`), thinking off, context 70,656. Rates come from each server's own
`timings`. Prompt sizes are the actual token counts; the three repetitions of a
cell have identical sizes.

**AR (speculative off)**

| Prompt tokens | MBufo pp | llama.cpp pp | MBufo tg | llama.cpp tg |
| ---: | ---: | ---: | ---: | ---: |
| ~2K | 2,473 | 1,088 | 58.4 | 40.6 |
| ~8K | 2,399 | 1,043 | 60.5 | 38.7 |
| ~32K | 2,318 | 851 | 60.3 | 34.8 |
| ~62K | 2,194 | 691 | 58.7 | 30.9 |

**MTP (speculative on, Q8_0 sidecar)**

| Prompt tokens | MBufo pp | llama.cpp pp | MBufo tg (range) | llama.cpp tg (range) | accepted / drafted, MBufo / llama.cpp |
| ---: | ---: | ---: | ---: | ---: | ---: |
| ~2K | 2,448 | 1,025 | 86.7 (82.5-114.3) | 62.3 (56.2-63.0) | 57% / 61% |
| ~8K | 2,301 | 984 | 129.4 (116.1-145.9) | 48.9 (48.1-52.3) | 80% / 47% |
| ~32K | 2,194 | 791 | 91.3 (88.1-97.3) | 40.3 (39.8-42.6) | 63% / 43% |
| ~62K | 2,008 | 631 | 97.7 (88.4-98.0) | 36.1 (35.3-36.4) | 69% / 46% |

Decode with MTP depends on how predictable the text is, so each repetition
differs; read the range, not only the median. AR decode is stable to about 1%.
Prefill medians of the three repetitions are within 1% of each other for every
cell. The prompt cache was disabled on llama.cpp (`--cache-ram 0`,
`--cache-reuse 0`) and never hit on MBufo (`cache_n` 0).

Artifacts: `artifacts/pp-tg-{mbufo,llama}-{ar,mtp}.json` (every repetition,
the exact server command, date).

## Speculative decoding and request sampling

MBufo speculates only when the request is greedy and unmodified, in v0.45.2.
Qwen's non-thinking defaults (`--think off`: temperature 0.7, top-p 0.8,
presence penalty 1.5) therefore decoded at AR speed even with the MTP sidecar
loaded (`draft_rounds` 0), including a greedy request that did not set
`presence_penalty: 0`. The tables above set it explicitly. The runner now
declares that its engine verifies drafts against the full sampler
(`SupportsConstrainedSpeculative`), so penalised and sampled requests speculate:
three prompts, chat endpoint, thinking off, `temperature 0` with presence
penalty 1.5: 35.5, 61.8, 63.7 tok/s in AR against 86.0, 63.8, 78.7 with MTP.
Greedy outputs of AR and MTP agree for the first lines and then diverge at a
near-tie (different batch shapes round differently); exact token equality is
not claimed.

## TODO

- [ ] Rerun on the frozen release; add Q4_K_XL and the blocked-Q8 KV default.
- [ ] Code and repetition decode workloads per mode.
- [ ] Concurrency (C2/C4) once single-user cells are final.