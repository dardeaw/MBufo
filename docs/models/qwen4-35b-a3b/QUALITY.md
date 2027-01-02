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

The first token after whole prompts, same comparison
([raw](artifacts/f16-residual.json)):

| Prompts | Same top token | TV mean | TV median | TV max |
| --- | ---: | ---: | ---: | ---: |
| 40 prompts, 2K-19K tokens | 32 | 0.0956 | 0.0818 | 0.4389 |
| 120 prompts, 0.6K-4K tokens | 104 | 0.0930 | 0.0678 | 0.4133 |

## Repeated greedy requests

The same question at temperature 0 gives the same answer from a cold prompt and
from the cache, asked one at a time: 12 of 12 prompts with the DFlash2 draft,
four times each. The live gate passes with DFlash2 as well
([raw](artifacts/dflash2-gate-UD-Q4_K_M.json)).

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

## MBufo verification · Qwen4-35B-A3B UD-Q4_K_M v3.5 · passed

- Entry: `e5c5bba9770434b655ae48654eeb704f9f7b8c3f9713b83cb3ef4de8564f1515`  
- Recorded: 2027-01-02T12:58:19.786985+00:00  
- Build: d4bf5fcc3f68e65b5b1290e0176fdd203472e405d046cfc249ea4b9479a3a440  
- Environment: `{"gpu":"gfx1151","weights_revision":"e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda"}`  
- Evidence: docs/models/qwen4-35b-a3b/artifacts/f16-residual-gate-UD-Q4_K_M.json (sha256 `f6edecfa20d063f9183db50ea6434f0549c813a500d7bf1229e9ea4777696c4f`)  
- Conclusion: **passed**; this entry is append-only and does not replace earlier observations.
- Budget: 4096 output tokens, 900 s per request.

## MBufo verification · Qwen4-35B-A3B UD-Q4_K_M v3.5 DFlash2 · passed

- Entry: `420a9c6ba1ddeda6714b3face6ee042df7f92715c45e5225a4d92167d4d4e417`  
- Recorded: 2027-01-02T13:47:55.493537+00:00  
- Build: 858030a08073191763dad7a1c96f344381879e224fc91b9a566a52235ee9b7b3  
- Environment: `{"gpu":"gfx1151","weights_revision":"e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda"}`  
- Evidence: docs/models/qwen4-35b-a3b/artifacts/dflash2-gate-UD-Q4_K_M.json (sha256 `54477ab535a851dd5a5038edd87ed57b46a20416aca89b527c8711cb056fa70f`)  
- Conclusion: **passed**; this entry is append-only and does not replace earlier observations.
- Budget: 4096 output tokens, 900 s per request.
