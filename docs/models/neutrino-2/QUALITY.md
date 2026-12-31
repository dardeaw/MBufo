# Neutrino-2 quality

Weights: `neutrino-2-packed.gguf` with the `neutrino-2-draft` draft. Measured on Windows,
Krackan Point (`gfx1152`), on 2026-12-31 with a test build made before v1.9.8.

| Check | Passed |
| --- | --- |
| [Live gate](artifacts/gate-packed-windows.json): chat, streaming, tools, cache reuse, drafts | 20/20 |

## Not measured

- v1.9.9, and Strix Halo.
- The packed weights against the dense GGUF, which is the correctness reference.
- Tool choice in long prompts.

## Ledger

## MBufo verification · Neutrino-2 packed · passed

- Entry: `fc856d6bf57c326c1b49e4ec87149b2ef5b1d2ace9a5a7bb78f7b869f28e8b7e`  
- Recorded: 2026-12-31T15:23:28.700432+00:00  
- Build: not recorded  
- Environment: `{"draft_model":"dspark","gpu":"gfx1152","os":"windows"}`  
- Evidence: docs/models/neutrino-2/artifacts/gate-packed-windows.json (sha256 `57efc51a8e6d2717e1a2e24dbdbeacd0abd1ead2805eaa8d26eb1ced7438b9e7`)  
- Conclusion: **passed**; this entry is append-only and does not replace earlier observations.
- Budget: 4096 output tokens, 900 s per request.
