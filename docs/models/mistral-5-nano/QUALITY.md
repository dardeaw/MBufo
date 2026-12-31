# Mistral 5 Nano 95B-A7B quality

Weights: `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE` (GGUF). Measured with MBufo v1.9.9 on Strix Halo (`gfx1151`): Q8 KV,
32K context, two sessions, MTP draft, images on.

## Functional checks

| Check | Passed |
| --- | --- |
| [Live gate](artifacts/gate-MXFP4_MOE.json): chat, streaming, tools, cache reuse, images, drafts | 20/20 |
| [Factual answers](artifacts/suite-MXFP4_MOE.json) | 3/3 |
| Answering without calling a tool | 3/3 |
| Choosing the right tool in prompts of 0 to 16K tokens | 12/12 |

One run each, with a 4096-token limit per answer. These checks show that the
engine and the model work together; they do not score the model's knowledge.

## Not measured

- Comparison with a reference: llama.cpp does not support this model.

## Ledger

## MBufo verification · Mistral 5 Nano 95B-A7B MXFP4_MOE · passed

- Entry: `e28b64dd38f3ef0f88ca7b54f9e15c13104c5985d3f4fa6e5d163b681c6f3a7b`  
- Recorded: 2026-12-31T15:23:28.508970+00:00  
- Build: fdc1b0512f406ffea9c812489946885a50974a945c89ee847c4d7480016fe519  
- Environment: `{"draft_model":"mtp","gpu":"gfx1151","revision":"670c621e79f5a2d8cdb86f5db390f7af3f1587a1"}`  
- Evidence: docs/models/mistral-5-nano/artifacts/gate-MXFP4_MOE.json (sha256 `b3edd1b4584407e208bf0fe7e788f3034e9a339cab184d685d45f72d40361da3`)  
- Conclusion: **passed**; this entry is append-only and does not replace earlier observations.
- Budget: 4096 output tokens, 900 s per request.
