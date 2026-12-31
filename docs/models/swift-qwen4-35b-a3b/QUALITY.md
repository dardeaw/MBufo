# Swift Qwen4-35B-A3B quality

Weights: `Swift-Qwen4-35B-A3B-Q4_K_XL.gguf`. Measured with MBufo v1.9.9 on Strix Halo (`gfx1151`): Q8 KV,
32K context, two sessions, the base model's MTP draft, images on.

## Functional checks

| Check | Passed |
| --- | --- |
| [Live gate](artifacts/gate-Q4_K_XL.json): chat, streaming, tools, cache reuse, images, drafts | 20/20 |
| [Factual answers](artifacts/suite-Q4_K_XL.json) | 3/3 |
| Answering without calling a tool | 3/3 |
| Choosing the right tool in prompts of 0 to 16K tokens | 12/12 |

One run each, with a 4096-token limit per answer. These checks show that the
engine and the model work together; they do not score the model's knowledge.

## Not measured

- Next-token probabilities against llama.cpp. The [base model](../qwen4-35b-a3b/QUALITY.md) was compared.
- `Q8_0`.

## Ledger

## MBufo verification · Swift Qwen4-35B-A3B Q4_K_XL · passed

- Entry: `94ec7624041c7e3471096a5a8319a4213c267d353afa4bfdac377b85169f91cf`  
- Recorded: 2026-12-31T15:23:28.573522+00:00  
- Build: fdc1b0512f406ffea9c812489946885a50974a945c89ee847c4d7480016fe519  
- Environment: `{"draft_model":"mtp","gpu":"gfx1151","revision":"670c621e79f5a2d8cdb86f5db390f7af3f1587a1"}`  
- Evidence: docs/models/swift-qwen4-35b-a3b/artifacts/gate-Q4_K_XL.json (sha256 `353b63b099880681f01be5b5cb540f7a6e9786b527bbcbaa9dae969de9786b54`)  
- Conclusion: **passed**; this entry is append-only and does not replace earlier observations.
- Budget: 4096 output tokens, 900 s per request.
