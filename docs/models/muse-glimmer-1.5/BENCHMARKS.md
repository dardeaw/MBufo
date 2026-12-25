# Muse-Glimmer-1.5-30B benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory, `.55`, measured 2026-12-24
with the standard harness (`tools/bench/v2fast_bench.py`) on
commit `8991ae11`; prefill up to 32K and all decode rows on 2026-12-25 with the
draft primed on the matrix cores. Weights: `UD-Q4_K_XL` +
`draft/dflash-Q4_K_M` sidecar (DFlash2 on), `--kv-quant f16`,
`-c 262144`, `--sessions 1`, thinking off where the model admits it.

## llama.cpp comparison

Not re-run in this pass. The last qualified comparison (2026-12-21, local
llama.cpp HIP `3f4c934`, greedy) read: identical-prefix correctness on three
short prompts (502/751, 455/457, 762/764 chars compared; differences are
late, at near-tied logits); 1-client decode 12.6 vs 13.7 tok/s; 4-client
aggregate decode 51.7 vs 46.8-47.1 tok/s with DFlash2 on both sides.
Prefill on synthetic cold prompts was 460-470 tok/s against llama.cpp's
388-439 tok/s at 2.7K-10K tokens. See git history for the full card.

## Correctness smoke

All five decode scenarios below completed in a single stream; at temp 0
and at temp 0.4 the DFlash2 draft engages. With one seed, drafts on and off
gave the same text for 6 of 10 prompt/temperature pairs; the others split
after 250 characters or more, where the batched verify rounds differently. No reference-engine output comparison was re-run in this pass.

## Single-stream cold prefill, 2K to 32K (`v2fast_bench.py`, `-c 262144`, `--sessions 1`)

Unique-nonce filler (no prefix reuse), `max_tokens=1`, server-side
`prompt_tokens_per_second`, one request per rung:

| Target | Actual tokens | Prefill | Wall |
| --- | ---: | ---: | ---: |
| 2048 | 1,727 | 550 tok/s (median of 3) | 3.2 s |
| 4096 | 4,114 | 564 tok/s | 7.3 s |
| 8192 | 7,825 | 565 tok/s | 13.7 s |
| 16384 | 16,450 | 560 tok/s | 29.2 s |
| 32768 | 25,315 | 551 tok/s (median of 5) | 45.9 s |
| 65536 | 67,378 | 512 tok/s | 131.3 s |
| 131072 | 123,342 | 459 tok/s | 268.4 s |
| 250000 | 261,426 | 361 tok/s | 723.3 s |

The v1.3.5 card read 498 tok/s at 2K, 420 at 32K, 371 at 128K and 314 at 250K.

With `--kv-quant q8 --sessions 2`, one word-list prompt per length and 256
generated tokens, against `e1b27a0d` (which ran these decodes without drafts):

| Prompt tokens | Prefill before / after | Decode before / after |
| ---: | ---: | ---: |
| 2,092 | 444 / 540 tok/s | 12.1 / 40.1 tok/s |
| 8,092 | 479 / 558 tok/s | 11.8 / 16.9 tok/s |
| 32,092 | 345 / 556 tok/s | 11.2 / 14.1 tok/s |
| 127,192 | 269 / 459 tok/s | 9.0 / 10.3 tok/s |
| 247,192 | did not finish / 374 tok/s | - / 7.2 tok/s |

`e1b27a0d` stopped making progress on the longest prompt (GPU idle, host threads
spinning) in both attempts; the cause was not found. The measured build completed
it in both harnesses.

## Single-stream decode scenarios (`v2fast_bench.py --phase decode`)

Server-side `completion_tokens_per_second`, DFlash2 on, the model's official
sampling (temp 1.0, top-p 0.95, top-k 64):

| Scenario | Tokens | Decode | Draft accepted / proposed |
| --- | ---: | ---: | --- |
| prose | 256 | 18.6 tok/s | 131 / 1,803 |
| fibonacci | 256 | 68.2 tok/s | 222 / 469 |
| json | 66 | 54.6 tok/s | 56 / 165 |
| code | 128 | 33.3 tok/s | 92 / 519 |
| repetitive | 256 | 42.3 tok/s | 200 / 816 |

## Verification suite

Not re-run in this pass. Previously (2026-12-21):
`tools/bench/verify_suite.py --suites semantic,tools_noop,tool_ladder`
passed plain (ladder 9/9 at 0 / 2048 / 8192 tokens) and with DFlash2
(6/6 at 0 / 2048). The numeric suite does not apply (Glimmer is not the
Qwen executor).

## Both engines at their defaults (2026-12-25)

UD-Q4_K_XL, DFlash2 on both sides, greedy, 384 generated tokens, one session. MBufo:
blocked-Q8 KV and its default draft length. llama.cpp `4066b9d40` (HIP): F16 KV,
default batch size and draft length. Nothing was tuned.

| | MBufo | llama.cpp | Delta |
| --- | ---: | ---: | ---: |
| Prefill, ~2K tokens | 540 tok/s | 392 tok/s | +38% |
| Decode, essay | 25.6 tok/s | 26.6 tok/s | -4% |
| Decode, Python class | 39.5 tok/s | 28.0 tok/s | +41% |
| Decode, JSON array | 102.4 tok/s | 35.4 tok/s | +189% |
| Decode, three requests together | 40.4 tok/s | 29.5 tok/s | +37% |

Prefill uses prompts with about 2K tokens of background text. Decode uses the
same requests without that text: with it, llama.cpp copied the text into its
thinking, which is unusually easy to draft, and the engines were no longer
generating comparable output. Outputs still differ between the engines, so read
the decode rows as typical speed, not as an identical-token comparison.
