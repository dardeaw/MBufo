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

<!-- bench:single-ar -->
TODO: single-user AR sweep (MBufo and llama.cpp).
<!-- /bench:single-ar -->

<!-- bench:single-mtp -->
TODO: single-user MTP sweep (MBufo and llama.cpp).
<!-- /bench:single-mtp -->

## TODO

- [ ] Freeze a release, then run both sweeps above over HTTP for MBufo and the
      current upstream llama.cpp with `qwen4exp` and its MTP head.
- [ ] Prose, code and repetition decode workloads per mode.
- [ ] Concurrency (C2/C4) once single-user cells are final.