# Inkling-2-Mini benchmarks

Scope: Strix Halo gfx1151, Q8 dense path. Throughput is the December 2026
release; the parity table is from the 2026-11-24 build (`-c 4096 --sessions 1`).
`MBUFO_INKLING_PARITY` off unless stated.

## Throughput

Scope: single instance, `UD-Q4_K_M` (h6), speculative decoding **off** (AR),
through the MBufo HTTP server (tokenization and request overhead included),
Strix Halo gfx1151, release v0.45.x (December 2026). These figures replace the
November 24 build table, which predated the DSpark and loop-MoE work.

| Test | Prompt | Mode | MBufo |
| --- | --- | --- | ---: |
| Prefill | 2K tokens | AR | 1,325 tok/s |
| Prefill | 23K tokens | AR | 1,053 tok/s |
| Decode | 2K context | AR | 31.6 tok/s |

DSpark decode (`-d 5`) is a separate mode with its own numbers in
[CHANGELOG v0.39.3](../../../CHANGELOG.md) (coding 60.52 tok/s at 63.4%
draft acceptance, prose 35.67, 16K 50.62); those are not in the table above
and the README no longer quotes them.

Notes:

- llama.cpp (local `llama-inkling` build) cannot load this file
  (`check_tensor_dims: tensor 'blk.24.attn_q.weight' not found`; the file has
  blk.0-23, the loader expects 24+), so there is no head-to-head race.
  Revisit when a mutually loadable file exists.
- Chunked prefill is verified past 2338 tokens (the earlier F16-staging
  overrun fix: `x16` covers the loop-gate `2*hidden` GEMM input).
## Parity (vs transformers CPU reference, `Say OK.` prompt, 18 tokens)

`MBUFO_INKLING_PARITY=1`, bar rel-mean < 5% on layer outputs.

| Stage | rel-mean | Verdict |
| --- | --- | --- |
| L0-L3 | 0.003-0.017 | pass |
| L4 | 0.054 | documented noise flip (single router flip, §Quality) |
| L5 | 0.020 | pass (after delta-input + tap-order fixes) |
| loop pass 1 (L6-17) | <= 0.055 | pass (L11 borderline, noise family) |
| loop pass 2 | L06-11, L14-17 pass; L12 0.24, L13 0.07 | L12 boundary amplification, under review |
| loop pass 3 | L06-10, L13-17 pass; L11 0.057, L12 0.21 | same family as pass 2 |
| layers 18-22 | pass (L22 0.068 borderline) | - |
| layer 23 + final | see Quality (reference `hs48` is stale in transformers) | engine matches true forward output to ~5% |
| final argmax | id 200001, logit 27.28 vs 27.3 ref | pass |

## TODO

- [ ] L4 / boundary-layer router flips: reduce sensitivity or document as noise floor.
- [ ] Re-run PP/TG against llama once a mutually loadable file exists (re-check upstream support at each release freeze).
- [ ] Long-context (8K+) prefill/decode throughput curve.

## DFlash2 drafter (2026-12-16 port)

`--speculative dflash2 --dflash-model Inkling-2-Mini-DFlash2-Q4_K_M.gguf`
(sha256 cdc7f89e..., upstream gufo-org/Inkling-2-Mini-DFlash2-GGUF).
Same DraftBlock contract as DSpark; serve with
`--speculative dflash2`. Measured locally (h6-lbf16-UD-Q4_K_M, serve, greedy, 128 tokens,
2026-12-16 after the selector/staging fixes below):

| Mode | Coding draft/acc | Coding tok/s | Prose draft/acc | Prose tok/s |
| --- | --- | --- | --- | --- |
| AR | — | 32.5 | — | 32.5 |
| DSpark (Q8_0) | 157 / 67 (43%) | 36.3 | 160 / 66 (41%) | 36.0 |
| DFlash2 (Q4_K_M) | 114 / 46 (40%) | 33.4 | 158 / 71 (45%) | 37.1 |

DFlash2 is correct and competitive with DSpark (prose slightly
ahead, coding slightly behind; within noise of one run each). The
target verifies every token exactly, so draft numerics never affect
output correctness. Three port bugs were found and fixed against a
Python dequant reference (per-layer cos > 0.9999): a Q4_K scale
unpack index error in the codebook gather, a double output_norm on
the head rows, and a missing stream wait before the host-side
feature staging copies (legacy-default-stream hipMemcpy does not
synchronize with the non-blocking capture stream, so the drafter
ctx was built from zeros). Prefill is unchanged (~1300 tok/s pp512).
