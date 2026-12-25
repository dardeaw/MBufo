# Llama 3.1 8B benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory. Card for **Llama 3.1 8B**
on the shared Llama engine path.

## Measured

| Check | Result |
| --- | --- |
| Greedy equivalence (sha256) | `ef35dd2da9888bae` |
| Tool matrix T1 auto / T2 forced / T3 multiturn / T4 stream | PASS |
| Decode attention | `IFlashDecodeKernel` FlashSink singleton |

## TODO

- [ ] Prefill/decode tok/s ladder vs llama.cpp.
- [ ] Long-context tool ladder.
