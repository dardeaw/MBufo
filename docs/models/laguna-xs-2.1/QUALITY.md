# Laguna XS 2.1 quality

Weights: `Laguna-XS-2.1-Q4_K_M.gguf`. Measured with MBufo v1.9.9 on Strix Halo (`gfx1151`): Q8 KV,
32K context, two sessions, no draft, text only.

## Functional checks

| Check | Passed |
| --- | --- |
| [Live gate](artifacts/gate-Q4_K_M.json): chat, streaming, tools, cache reuse | 19/20, 1 skipped: concurrent drafts, because this model has no draft |
| [Factual answers](artifacts/suite-Q4_K_M.json) | 3/3 |
| Answering without calling a tool | 3/3 |
| Choosing the right tool in prompts of 0 to 16K tokens | 12/12 |

One run each, with a 4096-token limit per answer. These checks show that the
engine and the model work together; they do not score the model's knowledge.

## Not measured

- Next-token probabilities against llama.cpp.
- Devanagari text: its splitting still differs from the reference tokenizer.

## Ledger

The ledger calls the run inconclusive because one check was skipped.

## MBufo verification · Laguna XS 2.1 Q4_K_M · inconclusive

- Entry: `42006e9a601bdc460f6cda57a8a453a2525ebfe93e2889abfc39d1a520948a96`  
- Recorded: 2026-12-31T15:23:28.447662+00:00  
- Build: fdc1b0512f406ffea9c812489946885a50974a945c89ee847c4d7480016fe519  
- Environment: `{"draft_model":"none","gpu":"gfx1151","revision":"670c621e79f5a2d8cdb86f5db390f7af3f1587a1"}`  
- Evidence: docs/models/laguna-xs-2.1/artifacts/gate-Q4_K_M.json (sha256 `39a71ce1c2b4861627dba676c1102875cdcd4f74a41bc55b5ecb2878ecb4f2bc`)  
- Conclusion: **inconclusive**; this entry is append-only and does not replace earlier observations.
- Budget: 4096 output tokens, 900 s per request.
