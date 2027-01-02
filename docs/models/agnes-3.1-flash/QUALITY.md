# Agnes 3.1 Flash quality

Weights: `Q4_K_M`, `pinkpink96/Agnes-3.1-Flash-GGUF` revision `c4a6e9ae`.
Reference: llama.cpp `4066b9d40` with the same file.

## Prompts

The rendered prompt equals the GGUF's own chat template in nine of nine
conversations: default, low and medium effort, thinking off, a system prompt,
tools, history with reasoning, tool results, and history with thinking off.

## Next token against llama.cpp

Forty prompts of 2K to 19K tokens, F16 KV, no drafts. Total variation is over
both top-10 lists; lower is better.

| Prompts | Same top token | TV mean | TV median | TV max |
| ---: | ---: | ---: | ---: | ---: |
| 40 | 35 | 0.0615 | 0.0579 | 0.2146 |

MBufo's greedy replies were also given to llama.cpp token by token
([raw](artifacts/compare-llama-Q4_K_M.json)). Drafts do not change the result:

| Setting | Replies | Tokens checked | llama.cpp picks the same token |
| --- | ---: | ---: | ---: |
| MTP, Q8 KV | 3 | 1,067 | 87–93% |
| MTP, F16 KV | 1 | 450 | 88% |
| no draft, Q8 KV | 1 | 450 | 88% |
| no draft, F16 KV | 1 | 450 | 88% |

Qwen4-35B-A3B measured the same way gives 82–89%.

## Model limitation: greedy repetition

At temperature 0 the reasoning sometimes rewrites the same draft until the token
cap. "Say hello in five words" does so in every MBufo setting and in llama.cpp
([llama.cpp gate](artifacts/gate-llama-Q4_K_M.json)). Of twelve technical
questions at temperature 0, one looped with MTP and Q8 KV, and none with the
other three settings or in llama.cpp; given the text of that loop, llama.cpp
picks the same next token 90 times in a row. At temperature 1, the model's
default, none of the twelve looped.

## Functional checks

`verify_live_gate.py` (thinking on, 4096-token budget, Q8 KV, MTP, vision)
passes 18 of 19 checks; the other is the repetition above. The tool ladder from
0 to 128K tokens passes 24/24. With thinking off, 14 of 14 short questions,
multi-turn and tool-call requests were answered correctly without reasoning.

Not measured: vision projector parity with llama.cpp, MTP against greedy
agreement, other quantizations.

## Ledger

## MBufo verification · Agnes 3.1 Flash Q4_K_M · failed

- Entry: `733907275982e770b6787f8d68a57aa91b990fe437e0252cc06a52b20bf4f361`  
- Recorded: 2027-01-02T10:06:35.828740+00:00  
- Build: a24de6406be279f9966c6e92f809de99bf02240d54f9e11a0d08311eaabd0544  
- Environment: `{"gpu":"gfx1151","weights_revision":"c4a6e9ae"}`  
- Evidence: docs/models/agnes-3.1-flash/artifacts/gate-Q4_K_M.json (sha256 `8b4dbc0ecb8a906bbc141e32243d8b253bff9c936921237370a9d52441c0c274`)  
- Conclusion: **failed**; this entry is append-only and does not replace earlier observations.
- Budget: 4096 output tokens, 900 s per request.
- Limitation (model): `text/chat_stream_greedy`, same behaviour in llama.cpp 4066b9d40. At temperature 0 the reasoning keeps rewriting the same five-word greeting; llama.cpp does the same.
