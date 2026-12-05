# Public performance claims

What may be said externally, with the exact mode and source of each number.
A claim without a mode (AR or speculative) is not allowed. Rows marked
**pending** are re-measured on the frozen release before they are quoted.

| Claim | Number | Mode / conditions | Source |
| --- | --- | --- | --- |
| Inkling-2-Mini prefill | 1,325 tok/s at 2K; 1,053 tok/s at 23K | AR, `UD-Q4_K_M` h6, HTTP | [Inkling benchmarks](models/inkling-2-mini/BENCHMARKS.md), README |
| Inkling-2-Mini decode | 31.6 tok/s at 2K | AR, same file | same |
| Inkling-2-Mini decode with DSpark | 60.52 tok/s coding (63.4% acceptance), 35.67 tok/s prose, 50.62 tok/s at 16K | DSpark `-d 5`, `--think off`, v0.39.3 build | [CHANGELOG v0.39.3](../CHANGELOG.md); not in README |
| Qwen4-35B-A3B prefill and decode | **pending** | AR and MTP labelled separately | [Qwen4 benchmarks](models/qwen4-35b-a3b/BENCHMARKS.md) |
| Qwen4-35B-A3B vs llama.cpp | **pending** | current upstream with `qwen4exp` | same |
| Qwen4-35B-A3B tool ladder | 18/18 over 0 to 32K | `UD-Q4_K_XL` and `UD-Q4_K_M` | [Qwen4 quality](models/qwen4-35b-a3b/QUALITY.md) |
| 21 GGUF model families | 21 | count of GGUF rows in the README family table | README |