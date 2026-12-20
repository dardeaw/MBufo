# NemoChonk-Nano-95B-A7B-Preview benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory, `.55`, 2026-12-21.
Greedy decoding, `-c 16384`, thinking on.

## llama.cpp comparison

**Not available.** The local llama.cpp HIP build (`3f4c934`) rejects the model:
`unknown model architecture: 'nemochonk'`. There is no reference
implementation on this machine, so correctness is checked by output sanity
only (below), not against another engine.

## Correctness smoke (both quantizations)

| Prompt | MXFP4_MOE | UD-Q4_K_XL |
| --- | --- | --- |
| Capital of France / Japan, one sentence | correct | correct |
| Python IPv4 validator | valid code | valid code |
| Traditional-Chinese MoE explanation, 3 sentences | correct, 3 sentences | not run |

This is a smoke test, not a quality evaluation: no recall ladder, no
perplexity, no reference comparison.

## Speed (single stream)

| Quantization | Decode | Prefill (27 tokens) |
| --- | --- | --- |
| MXFP4_MOE | 38.0 tok/s | 252.8 tok/s |
| UD-Q4_K_XL | 38.0 tok/s | not measured |

## Concurrency (MXFP4_MOE, `-j 4`, 200 tokens each, HTTP)

| Clients | Plan | Aggregate decode |
| --- | --- | --- |
| 1 | serial | 38.3 tok/s |
| 4 | `batched-w4` | 96.9 tok/s (2.5x) |
| 3 decode + one 4k-token prompt | batched, layered prefill | 54.8 tok/s while the prompt prefills; the prompt finishes in 8.5 s |

With `-j 1` the same 4 clients queue one at a time (38.2 tok/s).
Not measured: batched width 8, long contexts, MTP.
