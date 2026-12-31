# Muse Glimmer 1.5 30B quality

Weights: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`. Measured with MBufo v1.9.9 on Strix Halo (`gfx1151`): Q8 KV,
32K context, two sessions, DFlash2 draft, images on.

## Functional checks

| Check | Passed |
| --- | --- |
| [Live gate](artifacts/gate-UD-Q4_K_XL.json): chat, streaming, tools, cache reuse, images, drafts | 20/20 |
| [Factual answers](artifacts/suite-UD-Q4_K_XL.json) | 3/3 |
| Answering without calling a tool | 3/3 |
| Choosing the right tool in prompts of 0 to 16K tokens | 12/12 |

One run each, with a 4096-token limit per answer. These checks show that the
engine and the model work together; they do not score the model's knowledge.

## Problems found and fixed

Earlier runs of these checks failed. The causes were fixed before v1.9.9:

- Extending a cached prompt of 16K tokens or more could corrupt attention and return HTTP 500.
- A tool call drafted in the reasoning and then made for real was run twice.

## Not measured and known gaps

- Next-token probabilities against llama.cpp.
- `UD-Q2_K_XL`.
- Greedy output with the draft is not token-identical to plain decoding (see the [model card](README.md)).

## Ledger

## MBufo verification · Muse Glimmer 1.5 30B UD-Q4_K_XL · passed

- Entry: `8c255b2f8c6f99dee9b7f3e60b1325798bfbce93e12323cb454bbba1750b85bd`  
- Recorded: 2026-12-31T15:23:28.329304+00:00  
- Build: fdc1b0512f406ffea9c812489946885a50974a945c89ee847c4d7480016fe519  
- Environment: `{"draft_model":"dflash2","gpu":"gfx1151","revision":"670c621e79f5a2d8cdb86f5db390f7af3f1587a1"}`  
- Evidence: docs/models/muse-glimmer-1.5/artifacts/gate-UD-Q4_K_XL.json (sha256 `08097e925c7812f8830d405ee90a4d7d08c599d252c2aee350b696e041fce42c`)  
- Conclusion: **passed**; this entry is append-only and does not replace earlier observations.
- Budget: 4096 output tokens, 900 s per request.
