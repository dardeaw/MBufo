# Qwen4-35B-A3B quality

Weights: `unsloth/Qwen4-35B-A3B-GGUF` revision `e1bd2361` (Unsloth Dynamic v3.5).
Reference: llama.cpp `4066b9d40`.

## Next-token distributions against llama.cpp

Six prompts, 500 greedy steps each, the same token ids on both sides, F16 KV, no
speculation ([raw](artifacts/v35-llama-logits.json)). Total variation is over the
union of both top-10 lists; lower is better.

| Quant | Steps | Same top token | MBufo token outside llama.cpp top 10 | TV mean | TV p99 | TV max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UD-Q4_K_M | 3000 | 94.53% | 0 | 0.0532 | 0.449 | 0.757 |
| UD-Q4_K_XL | 3000 | 95.10% | 0 | 0.0495 | 0.399 | 0.735 |

## Model limitation: greedy repetition

With temperature 0, a request about CPU branch prediction can get stuck repeating
`NT` while the model writes a taken/not-taken example. `UD-Q4_K_XL` did so in the
concurrent draft check of the live gate in three of three runs; `UD-Q4_K_M` passed
that check in three of three. llama.cpp fed the same text also loops, with both
quantizations ([evidence](artifacts/v35-loop-llama.json)). llama.cpp's own run of
that prompt did not loop.

## Functional checks

`verify_live_gate.py` (thinking on, 4096-token budget, q8 KV, MTP, vision) and
`tool_ladder.py` 0 to 16K: `UD-Q4_K_M` gate passed and ladder 12/12;
`UD-Q4_K_XL` gate passed except the concurrent draft check above, ladder 12/12.

Not measured: vision projector parity, MTP against greedy agreement.

## Ledger

## MBufo verification · Qwen4-35B-A3B UD-Q4_K_M v3.5 · passed

- Entry: `20f5cb5fcf3de29b65df3238046a423eb926b12fd12655a27fe3f88c3364534a`  
- Recorded: 2026-12-30T16:20:18.474037+00:00  
- Build: e3d1d6bf55ebc53aba42e98b11c6968abbb30e1225c5f04187543f2cb7cbff8a  
- Environment: `{"gpu":"gfx1151","weights_revision":"e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda"}`  
- Evidence: docs/models/qwen4-35b-a3b/artifacts/v35-gate-UD-Q4_K_M.json (sha256 `4b5f8cfa2f28caf3b84f1660c2c153f5fa98a04e0ca6f9f499274a7aca05c38d`)  
- Conclusion: **passed**; this entry is append-only and does not replace earlier observations.
- Budget: 4096 output tokens, 900 s per request.

## MBufo verification · Qwen4-35B-A3B UD-Q4_K_XL v3.5 · failed

- Entry: `3b8449931b3cc1b2b9f326b0b427fbfd6fac5f859e7b296cad6d2030c9cc1caf`  
- Recorded: 2026-12-30T16:20:18.513564+00:00  
- Build: e3d1d6bf55ebc53aba42e98b11c6968abbb30e1225c5f04187543f2cb7cbff8a  
- Environment: `{"gpu":"gfx1151","weights_revision":"e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda"}`  
- Evidence: docs/models/qwen4-35b-a3b/artifacts/v35-gate-UD-Q4_K_XL.json (sha256 `fabae11aac631bbf0a235234ee29dceae2aac6cc6706ec5a7c0a4ad8c8323d5e`)  
- Conclusion: **failed**; this entry is append-only and does not replace earlier observations.
- Budget: 4096 output tokens, 900 s per request.
- Limitation (model): `draft/concurrent_draft_execution`, same behaviour in llama.cpp 4066b9d40. Greedy repetition of 'NT'; llama.cpp fed the same text loops too.
