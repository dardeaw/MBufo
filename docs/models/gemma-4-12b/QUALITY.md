# Gemma 4 12B quality

Weights: `gemma-4-12b-it-Q4_K_M.gguf`. Measured with MBufo v1.9.9 on Strix Halo (`gfx1151`): Q8 KV,
32K context, two sessions, MTP draft, images on.

## Functional checks

| Check | Passed |
| --- | --- |
| [Live gate](artifacts/gate-Q4_K_M.json): chat, streaming, tools, cache reuse, images, drafts | 20/20 |
| [Factual answers](artifacts/suite-Q4_K_M.json) | 3/3 |
| Answering without calling a tool | 3/3 |
| Choosing the right tool in prompts of 0 to 16K tokens | 12/12 |

One run each, with a 4096-token limit per answer. These checks show that the
engine and the model work together; they do not score the model's knowledge.

## Not measured

- Next-token probabilities against llama.cpp.
- Audio input.

## Ledger

## MBufo verification · Gemma 4 12B Q4_K_M · passed

- Entry: `0883b35553569a5cde71f2ecff3114b348d815fb49267b00d6a17bcb2c30eaad`  
- Recorded: 2026-12-31T15:23:28.392097+00:00  
- Build: fdc1b0512f406ffea9c812489946885a50974a945c89ee847c4d7480016fe519  
- Environment: `{"draft_model":"mtp","gpu":"gfx1151","revision":"670c621e79f5a2d8cdb86f5db390f7af3f1587a1"}`  
- Evidence: docs/models/gemma-4-12b/artifacts/gate-Q4_K_M.json (sha256 `ced1dc34a931abe743e2b5bd863b5dd02bcf29c40c400b1c09a42fc442b8f71d`)  
- Conclusion: **passed**; this entry is append-only and does not replace earlier observations.
- Budget: 4096 output tokens, 900 s per request.
