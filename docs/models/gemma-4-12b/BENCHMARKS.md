# Gemma 4 12B benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory. `gemma-4-12b-it-Q4_K_M.gguf`
with the MTP draft head `mtp-gemma-4-12b-it.gguf`.

## Multi-stream throughput (`serving_bench.py throughput`, C1-C8)

`--sessions 8 -c 32768`, kv f16, MTP on. The tool's default prompt
(repeat code, then write an article), 256 output tokens, temp 0, 1 warm-up:

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s | Draft accepted / proposed |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| 1 | 2 | 68.9 | 76.7 | 13.1 / 13.4 ms | 3.71 / 3.77 s | 764 | 396 / 590 |
| 2 | 4 | 105.4 | 63.1 | 16.2 / 16.2 ms | 4.86 / 4.88 s | 758 | 791 / 1,214 |
| 4 | 8 | 136.1 | 43.4 | 23.5 / 24.2 ms | 7.47 / 7.70 s | 739 | 1,573 / 2,462 |
| 8 | 16 | 162.8 | 27.2 | 40.9 / 41.9 ms | 12.51 / 12.62 s | 733 | 2,851 / 3,724 |

## Load

| Context | Sessions | Load time | Estimated resident |
| ---: | ---: | ---: | ---: |
| 32,768 | 1 | 16.8 s | 7,728 MiB |
