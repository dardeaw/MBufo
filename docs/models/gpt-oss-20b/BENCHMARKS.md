# GPT-OSS 20B benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory. Card for **GPT-OSS 20B**
on the dedicated harmony GPT-OSS engine.

## Hardware & build

| Item | Value |
| --- | --- |
| Device | AMD Ryzen AI MAX+ 395 / Radeon 8060S (`gfx1151`) |
| Engine | MBufo GPT-OSS engine (harmony channels, `GptOssRenderPrompt`) |
| Tool format | harmony `analysis`/`commentary`/`final` channels + native tool calls |

## Measured

| Check | Result |
| --- | --- |
| Greedy equivalence (sha256) | `4634044b71ba6bd0` (stable across IFlashDecodeKernel migration) |
| Tool matrix T1 auto / T2 forced / T3 multiturn / T4 stream | PASS |
| CLI multiturn (opencode run, real shell tool) | PASS — `whoami` + `hostname` as two sequential shell calls |
| Post-tool repetition loop (looptest3 STEP2/STEP3) | PASS after fix `21ae2271a` — stops cleanly (123 tok) instead of looping to cap |
| Cold single-shot long-history/table prompt at temp 0 | **Known gap**: can still degenerate inside the final channel (WITHGREET2 shape loops to cap with no terminator emitted). Warm-cache cases from the original incident all stop. |

## Notes

- Grammar: final span accepts `<|end|>` then strictly requires `<|return|>`.
- Runner stops on final-channel `<|end|>` or a new `<|channel|>` header.
- Snapshot continuation is not bit-identical to cold sync; mitigated by
  unconditional `RollbackTo(0)` recompute when continuing a restored session.
- Residual temp-0 degenerate shape above remains open.
