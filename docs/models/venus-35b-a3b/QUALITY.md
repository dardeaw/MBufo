# Agent-Venus-35BA3B quality

Weights: `Agent-Venus-35BA3B-Q8_0.gguf`. Measured with MBufo v1.9.9 on Strix Halo (`gfx1151`): Q8 KV,
32K context, two sessions, the base model's MTP draft, images on.

## Functional checks

| Check | Passed |
| --- | --- |
| [Live gate](artifacts/gate-Q8_0.json): chat, streaming, tools, cache reuse, images, drafts | 20/20 |
| [Factual answers](artifacts/suite-Q8_0.json) | 3/3 |
| Answering without calling a tool | 3/3 |
| Choosing the right tool in prompts of 0 to 16K tokens | 12/12 |

One run each, with a 4096-token limit per answer. These checks show that the
engine and the model work together; they do not score the model's knowledge.

## Not measured

- Next-token probabilities against llama.cpp. The [base model](../qwen4-35b-a3b/QUALITY.md) was compared.
- `Q4_K_M`.

## Ledger

## MBufo verification · Agent-Venus-35BA3B Q8_0 · passed

- Entry: `21c9677fa664ac8eba82c910e1e1bdea43fe7bf2816508cb8b570e48ff55aac8`  
- Recorded: 2026-12-31T15:23:28.639507+00:00  
- Build: fdc1b0512f406ffea9c812489946885a50974a945c89ee847c4d7480016fe519  
- Environment: `{"draft_model":"mtp","gpu":"gfx1151","revision":"670c621e79f5a2d8cdb86f5db390f7af3f1587a1"}`  
- Evidence: docs/models/venus-35b-a3b/artifacts/gate-Q8_0.json (sha256 `2982ef558058386112d22739d05c00cff0ebdc49d9cf3d4efa21e4b0252429cd`)  
- Conclusion: **passed**; this entry is append-only and does not replace earlier observations.
- Budget: 4096 output tokens, 900 s per request.
