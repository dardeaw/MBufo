# Public performance claims

What may be said externally, with the exact mode and source of each number.
A claim without a mode (AR or speculative) is not allowed. Rows marked
**pending** are re-measured on the frozen release before they are quoted.

| Claim | Number | Mode / conditions | Source |
| --- | --- | --- | --- |
| Inkling-2-Mini prefill | 1,325 tok/s at 2K; 1,053 tok/s at 23K | AR, `UD-Q4_K_M` h6, HTTP | [Inkling benchmarks](models/inkling-2-mini/BENCHMARKS.md), README |
| Inkling-2-Mini decode | 31.6 tok/s at 2K | AR, same file | same |
| Inkling-2-Mini decode with DSpark | 60.52 tok/s coding (63.4% acceptance), 35.67 tok/s prose, 50.62 tok/s at 16K | DSpark `-d 5`, `--think off`, v0.39.3 build | [CHANGELOG v0.39.3](../CHANGELOG.md); not in README |
| Qwen4-35B-A3B prefill vs llama.cpp | 2,473 / 1,088 tok/s at 2K; 2,194 / 691 at 62K | `UD-Q4_K_M`, F16 KV, HTTP, idle GPU, llama.cpp `4066b9d40` | [Qwen4 benchmarks](models/qwen4-35b-a3b/BENCHMARKS.md) |
| Qwen4-35B-A3B decode, speculative off | 58.4 / 40.6 tok/s at 2K; 58.7 / 30.9 at 62K | AR, same setup | same |
| Qwen4-35B-A3B decode, MTP | 86.7 / 62.3 tok/s at 2K; 97.7 / 36.1 at 62K | MTP Q8_0 sidecar, text-dependent (range on the page) | same |
| Qwen4-35B-A3B tool ladder | 18/18 over 0 to 32K | `UD-Q4_K_XL` and `UD-Q4_K_M` | [Qwen4 quality](models/qwen4-35b-a3b/QUALITY.md) |
| 21 GGUF model families | 21 | count of GGUF rows in the README family table | README |