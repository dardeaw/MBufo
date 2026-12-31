# GPT-OSS 20B quality

Weights: `gpt-oss-20b-Q4_K_M.gguf`. Reference: llama.cpp `4066b9d40` with the same file.

## Comparison with llama.cpp

| Check | Before | Now | llama.cpp |
| --- | ---: | ---: | ---: |
| Mean difference in log probability, F16 KV | 0.626 | 0.054 | 0.047 (its own GPU against CPU) |
| Mean difference in log probability, Q8 KV | not measured | 0.089 | |
| Numbers copied wrong, out of 40 (Q8 KV) | 15 | 0 | 0 |

The tool prompt was compared byte for byte with the GGUF chat template in
llama.cpp for eight tool schemas. Seven matched; the eighth (`oneOf` with a
default inside a variant) differed by 20 spaces. That was fixed, but the full
comparison was not repeated for it.

## Model limitation: greedy repetition

At temperature 0 the reasoning can repeat one phrase until the token cap. The
live gate's `chat_stream_greedy` check does so in llama.cpp and in MBufo
([llama.cpp gate](artifacts/gate-llama.json)). In a separate test of replies to
five tool results at temperature 0, llama.cpp looped on two and MBufo on three.
At temperature 1, the model default, all ten MBufo replies ended normally.

## Functional checks

`verify_live_gate.py` (4096-token budget, Q8 KV) passes except for the check
above; the tool ladder from 0 to 16K passes 12/12
([raw](artifacts/suite-Q4_K_M.json)).

## Ledger

## MBufo verification · GPT-OSS 20B Q4_K_M · failed

- Entry: `7bf5597058ea0dd02e511420117daa9fc857f93c681409a82e7a9de2de217257`  
- Recorded: 2026-12-31T06:19:10.950999+00:00  
- Build: 09459f5a22b67c7f1b2285a0452288c8d6cd6b5b3da0931770c456302c71f747  
- Environment: `{"gpu":"gfx1151"}`  
- Evidence: docs/models/gpt-oss-20b/artifacts/gate-Q4_K_M.json (sha256 `c6bc929ca3c5d016271a90c0e6844f832034af313cd83ca4a0ac63e5e5b64a0e`)  
- Conclusion: **failed**; this entry is append-only and does not replace earlier observations.
- Budget: 4096 output tokens, 900 s per request.
- Limitation (model): `text/chat_stream_greedy`, same behaviour in llama.cpp 4066b9d40. The reasoning repeats until the token cap in llama.cpp too: same ratio (0.97) and same 2607 4-grams.

## MBufo verification · GPT-OSS 20B Q4_K_M · failed

- Entry: `655619d9bdca96e5442e17c01d5051a977df002c9a4a016a4db31b17f6f5f937`  
- Recorded: 2026-12-31T06:44:11.369328+00:00  
- Build: 09459f5a22b67c7f1b2285a0452288c8d6cd6b5b3da0931770c456302c71f747  
- Environment: `{"draft_model":"none","gpu":"gfx1151"}`  
- Evidence: docs/models/gpt-oss-20b/artifacts/gate-Q4_K_M.json (sha256 `c6bc929ca3c5d016271a90c0e6844f832034af313cd83ca4a0ac63e5e5b64a0e`)  
- Conclusion: **failed**; this entry is append-only and does not replace earlier observations.
- Budget: 4096 output tokens, 900 s per request.
- Limitation (model): `text/chat_stream_greedy`, same behaviour in llama.cpp 4066b9d40. The reasoning repeats until the token cap in llama.cpp too: same ratio (0.97) and same 2607 4-grams.
