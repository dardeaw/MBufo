# Agent completion with/without organs — 2026-12-16

First measured agent scorecard for the organ (MCP) line. Brain: production
`Qwen4-35B-A3B-MXFP4_MOE` on :8741. Organs: production `mbufo-mcp` HTTP on
:8742 (pre-`tools/list_changed` build — see Finding 3). Harness:
`/tmp/agent_completion_experiment.py` (OpenAI-tools loop, temperature 0,
max 8 turns). Each task requires at least one organ; success criteria are
mechanical (keyword content, fresh organ-produced file, error-text
rejection).

Conditions: **A** = organ models loaded on 8741 (asr/vision/ocr/tts/image
sidecars+in-process). **B** = all experiment organs ejected.

| Task | Requires | A | B |
|---|---|:-:|:-:|
| vision-chart (chart title + values) | vision | ✅ | ❌ |
| transcribe-jfk (Kennedy quote) | asr | ✅ | ❌ |
| speak-listen (TTS→ASR round trip) | tts+asr | ❌ | ❌ |
| embed-pick (similar pair 1–3) | embedding | ❌¹ | ❌ |
| ocr-text (chart text) | ocr | ✅ | ❌ |
| image-gen (fresh PNG file) | image | ✅ | ❌ |

¹ embed-pick in A failed for harness reasons (wrong model id on first run);
retried alone with `bge-m3-Q4_K_M` loaded: the organ embedded correctly
(dim=1024) but returned only a confirmation — no vectors or scores — so the
agent could not rank pairs. Scored FAIL either way.

**Headline: A 4/6, B 0/6.** In B the agent never fabricated content: every
task ended in an explicit "no model loaded for capability X" report,
matching the organ design rule (never invent what an organ did not return).

## Findings

1. **speak-listen loop**: in A the agent retried `mbufo_speak` 8 times
   (its error handling never advanced to transcribe). The organ presumably
   errored on the chosen voice/params; agent-side retry without diagnosis
   burned all turns. Worth a look at speak error text quality.
2. **embed organ return shape**: `mbufo_embed` reports counts/dimension
   only. An agent cannot compute similarity from that. Either return the
   vectors (small inputs) or compute pair scores server-side. This is the
   one organ whose current output contract cannot complete its own task
   class.
3. **Stale tool list (fixed, deployed same day)**: the :8742 process at
   measurement time listed all organs regardless of loaded state (the
   pre-fix `_list_tools` only checked the admin switch). In B the agent
   therefore discovered unavailability by calling, not by omission.
   `mbufo-mcp` now lists only loaded capabilities and emits
   `notifications/tools/list_changed` on snapshot change
   (`tests/test_list_changed.py`); verified live after restart — empty
   backend lists only `mbufo_status`, loaded organs appear.
4. **embed return contract (fixed, deployed same day)**: `mbufo_embed`
   used to return only a confirmation, so no agent could rank pairs from
   it. It now computes all-pairs cosine in the text summary (and
   `structuredContent.rankedPairs`). Note the model's own ranking puts
   (1,2) "dog/rug ~ feline/carpet" (0.549) above (0,2) — the experiment's
   expected pair was the harness's guess, not ground truth.
5. **speak retry loop (fixed, deployed same day)**: Base voice models
   reject preset-voice calls with a raw 400 naming `reference_audio`;
   the agent retried blindly 8 times. The organ now translates that 400
   into an actionable hint (supply `reference_audio_path` +
   `reference_text`, or check `mbufo_status` voices).

Raw per-task transcripts: `/tmp/agent_completion_results.json` (this run).
Re-running after the :8742 redeploy will supersede the B column.
