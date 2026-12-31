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
| Greedy equivalence (sha256) | `4634044b71ba6bd0` |
| Tool matrix T1 auto / T2 forced / T3 multiturn / T4 stream | PASS |
| CLI multiturn (opencode run, real shell tool) | PASS — `whoami` + `hostname` as two sequential shell calls |
| Post-tool repetition loop (looptest3 STEP2/STEP3) | PASS |
| Live gate and tool ladder | Pass, except greedy repetition that llama.cpp shows too ([details](QUALITY.md)) |

## Notes

- Grammar: a final message may end with `<|return|>`, or with `<|end|>` followed by `<|return|>`.
- Runner stops on final-channel `<|end|>` or a new `<|channel|>` header.
- A continued prompt restarts at the last whole prefill block the cache holds, so
  it matches a cold prompt bit for bit (see [Quality](QUALITY.md)). It recomputes
  at most one partial block plus any reused generated tokens.
