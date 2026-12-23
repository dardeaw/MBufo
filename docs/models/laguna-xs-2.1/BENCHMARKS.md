# Laguna XS 2.1 benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory. Card for **Laguna XS 2.1**
served through the shared FlashSink decode kernel.

## Measured

| Check | Result |
| --- | --- |
| Greedy equivalence (sha256) | `6568bb22789805d4` |
| Tool matrix T1 auto / T2 forced / T3 multiturn / T4 stream | PASS |
| Decode attention | `IFlashDecodeKernel` FlashSink singleton (shared with GPT-OSS/Glimmer/Llama) |

## TODO

- [ ] Prefill/decode tok/s ladder vs llama.cpp.
- [ ] Long-context tool ladder.
