# Muse-Glimmer-1.5-30B benchmarks

AMD Strix Halo `gfx1151`, `.55`, 2026-12-21. Weights `UD-Q4_K_XL`, `-c 8192`,
greedy. Reference: local llama.cpp HIP build `3f4c934`, `-ngl 99 --jinja`.

## Correctness vs llama.cpp

Three short prompts, 160 generated tokens (reasoning included), compared as
text against llama.cpp's greedy output:

| Prompt | Identical prefix |
| --- | --- |
| Capital of France | 502 of 751 chars compared (diverges at a near-tie) |
| First ten primes | 455 of 457 |
| Translate to French | 762 of 764 |

Differences are late, at near-tied logits, as expected between different
kernels. This is not a bit-exact result and not a quality evaluation. The
earlier DFlash2 note (speculative greedy output differing from plain decoding)
still stands.

## Speed

| Case | MBufo | llama.cpp |
| --- | --- | --- |
| 1 client decode | 12.6 tok/s | 13.7 tok/s |
| 4 clients, aggregate | **35.5 tok/s** (was 13.1 before the joint pass) | 47.9 tok/s |
| 3 decode + 4k-token prompt, aggregate | 15.8 tok/s | not measured |

Glimmer is dense, so decode is bound by weight reads (18 GB at about
215 GB/s). Batching only helps if the weights are read once for all sessions.
Before the joint pass the batch shared only attention; QKV, FFN and the output
head ran once per session, so 4 clients gained nothing. `DecodeBatchJoint`
(`src/models/glimmer/engine.cpp`) now runs those GEMMs over all sessions'
rows and keeps RoPE, the KV write and attention per session.

**Still behind llama.cpp** on 4 clients (74%), and the mixed case with a long
prefill is much slower than decode-only. Not yet investigated: whether
`GlimmerGemm` at 2..8 rows picks a skinny kernel or a dequantizing path, and
whether the prefill chunk can ride the joint pass (`DecodeBatchWithChunk`
still uses the per-session loop).

Decode with the DFlash2 draft (single stream): 15.0-18.2 tok/s, acceptance
17-19%, versus 12.2 tok/s plain.
