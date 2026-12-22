# Inkling-2-Mini benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory, `.55`, measured 2026-12-22
with the standard harness (`tools/bench/v2fast_bench.py --phase all`) against
`mbufo-v1.2.0-r17` (build `5dbb65eb`). Weights:
`Inkling-2-Mini-h6-lbf16-UD-Q4_K_M` +
`Inkling-2-Mini-DFlash2-Q4_K_M` sidecar (speculative decoding on),
`--kv-quant f16`, `-c 262144`, `--sessions 1`.

Deviation from the standard conditions: Inkling thinking is always on —
the server rejects `reasoning_effort: "off"` with `invalid_reasoning`
(HTTP 400), so the harness copy used here omits the `reasoning_effort`
field and decode rates include reasoning tokens. Prefill rates are
unaffected (max_tokens=1 rungs).

## llama.cpp comparison

Not available: there is no llama.cpp reference for this architecture on
this machine (the earlier card compared greedy output against a
transformers CPU reference for parity only, not speed). This card records
MBufo only.

## Correctness smoke

All five decode scenarios completed with the token cap hit
(`finish=length`); the JSON scenario produced a full 128-token completion.
No reference-engine output comparison was re-run in this pass.

## Single-stream cold prefill, 2K to 250K (`v2fast_bench.py`, `-c 262144`, `--sessions 1`)

Unique-nonce filler (no prefix reuse), `max_tokens=1`, server-side
`prompt_tokens_per_second`, one request per rung:

| Target | Actual tokens | Prefill | Wall |
| --- | ---: | ---: | ---: |
| 2048 | 1,735 | 1,139 tok/s | 1.6 s |
| 4096 | 4,077 | 1,163 tok/s | 3.6 s |
| 8192 | 8,080 | 1,105 tok/s | 7.4 s |
| 16384 | 16,880 | 1,015 tok/s | 16.8 s |
| 32768 | 31,880 | 889 tok/s | 36.1 s |
| 65536 | 67,423 | 693 tok/s | 97.9 s |
| 131072 | 127,429 | 504 tok/s | 254.0 s |
| 250000 | 253,571 | 322 tok/s | 788.8 s |

Prefill decays superlinearly past about 32K (1,163 tok/s at 4K down to
322 tok/s at 250K); quote the per-rung numbers, not a single rate.

## Single-stream decode scenarios (`v2fast_bench.py --phase decode`)

Server-side `completion_tokens_per_second` (includes reasoning tokens),
DFlash2 on:

| Scenario | Temp | Tokens | Decode | Draft accepted / proposed |
| --- | ---: | ---: | ---: | --- |
| prose | 0.4 | 256 | 31.9 tok/s | none (draft disengaged at temp > 0) |
| fibonacci | 0.4 | 256 | 31.9 tok/s | none |
| json | 0 | 128 | 34.2 tok/s | 33 / 84 |
| greedy code | 0 | 128 | 31.1 tok/s | 6 / 42 |
| repetitive | 0 | 256 | 36.8 tok/s | 80 / 157 |

## Verification suite

Not re-run in this pass. The DFlash2 drafter port (2026-12-16) remains
the reference for draft correctness; see git history.
