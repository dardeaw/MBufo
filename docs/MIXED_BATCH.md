# Mixed batches: decode rows and a prefill chunk in one pass

A mixed batch advances the decoding requests and one prefill chunk of another request together, so decoding
does not wait for a whole prefill. It is on by default; `MBUFO_MIXED_BATCH=0` runs the two steps separately.

## Path

```
scheduler (TryStepMixedBatch) -> pool (PrefillWithCoworkers)
  -> runner (AdvanceBatchWithPrefillChunk) -> engine (EvaluateBatchWithChunk)
```

Every layer may refuse with `MixedBatchRefused`; the scheduler then runs the chunk and the decodes separately.
A batch takes up to 32 sessions and 1,024 rows.

## Rules

1. Validate everything before any state moves. A refusal must leave every session unchanged.
2. Never repeat a completed advance and never sample a prepared decode twice. Poison a session that failed
   halfway and report the error.
3. Cut the chunk at the next snapshot, checkpoint or boundary.
4. Apply the output gate once. The mixed attention kernel already includes it.
5. `prefill_phase` stays false inside a batch.
6. Compare results within one kernel family: a decode row and a prefill row use different arithmetic.

## Runner batch contract

`TextModelRunner` declares four batch entry points as pure virtual functions:
`DecodeBatch`, `AdvanceBatch`, `AdvanceBatchWithPrefillChunk` and
`DecodeBatchWithPrefillChunk`. A runner does not compile until it has chosen,
for each one, a native implementation or an explicit fallback:

| Fallback macro (`text_model_runner.hpp`) | Meaning |
| --- | --- |
| `MBUFO_RUNNER_SERIAL_DECODE_BATCH()` | `DecodeBatch` loops `DecodeStep` over the lanes. |
| `MBUFO_RUNNER_SERIAL_ADVANCE_BATCH()` | `AdvanceBatch` loops `Advance` over the lanes. |
| `MBUFO_RUNNER_NO_MIXED_BATCH()` | Both merged prefill+decode entry points throw `MixedBatchRefused` with nothing mutated, so the scheduler runs the chunk and the decodes as separate steps. |

A native implementation must be reflected in `TextRunnerCapabilities`
(`batched_multi_token_decode`, `mixed_prefill_decode`). Runners that still use a
fallback can be found with `grep MBUFO_RUNNER_ src/cli/serve/inference_backend.cpp`.

| Runner | `DecodeBatch` | `AdvanceBatch` | Merged prefill + decode |
| --- | --- | --- | --- |
| Qwen 27B / Qwen3.5-3.6 | native (verify-fused with a DFlash draft, serial otherwise) | native (2 to 8 lanes on F16 KV; serial per-session decode cores on blocked-Q8 KV) | **yes**: plain advances without DFlash (`AdvanceBatchWithPrefillChunk`), and DFlash steps (`DecodeBatchWithPrefillChunk`: lanes through the unchanged `VerifyBatch` step, then the chunk through the unchanged `Prefill`; F16 and Q8 KV). Both give the same output as the unmerged steps. Prompts that arrive together prefill in one pass of up to 8 lanes and 4096 rows, with or without DFlash |
| DeepSeek V4 Flash | native (serial in some conditions) | native | no (`MBUFO_RUNNER_NO_MIXED_BATCH`) |
| Qwen3.8 Flash-Next / Qwen4-35B-A3B | native, MTP or DFlash2 drafts at every lane count | native | **yes** (`AdvanceBatchWithPrefillChunk`, `DecodeBatchWithPrefillChunk`) |
| Muse Glimmer | native, with or without a draft (`Session::SpeculativeStepBatch`: every lane drafts, one joint verify pass over the drafts most likely to be accepted) | native without a shared draft (bit-identical to serial), serial otherwise | **yes** without a shared draft (`AdvanceBatchWithPrefillChunk`); `DecodeBatchWithPrefillChunk` refuses (DFlash verify is per-session) |
| Gemma 4 | native with the MTP draft (every lane drafts, one joint verify pass over the drafts most likely to be accepted), serial otherwise | native (one pass over the weights for all lanes) | **yes, plain advances** (`AdvanceBatchWithPrefillChunk` via `Session::DecodeBatchWithChunk`: decode lanes and one prefill chunk share one layer pass, lanes on the unified mixed-batch attention launch); `DecodeBatchWithPrefillChunk` refuses explicitly (no MTP verify pass to ride); MTP-enabled runners advertise `mixed_prefill_decode = false` |
| GPT-OSS | serial (no multi-token decode) | native (`Session::EvaluateBatch`, one layer-synchronous pass, every lane on its own single-token decode core) | **yes, plain advances** (`AdvanceBatchWithPrefillChunk` via `Session::EvaluateBatchWithChunk`: lanes and one prefill block share one layer pass, bit-identical to Sync + Evaluate; the chunk stays inside one 256-row Sync block so it may consume fewer tokens than budgeted, and recomputes the rows of that block already prefilled); `DecodeBatchWithPrefillChunk` refuses explicitly |
| Laguna 2.1 | serial (no multi-token decode) | native (`Session::AdvanceBatchWithChunk`, one in-order stream, per-lane decode core) | **yes** plain advances (`AdvanceBatchWithPrefillChunk`; `DecodeBatchWithPrefillChunk` refuses) |
| Llama (Q8_0 weights) | serial | native (packed lanes, up to 8 per pass) | **yes** (`AdvanceBatchWithPrefillChunk`; `DecodeBatchWithPrefillChunk` refuses, no multi-token decode) |
| Inkling | native, with or without a draft (`Session::AdvanceBatchWithChunk`: up to 8 lanes share one forward pass; every lane drafts) | native (same pass) | **yes**, with or without a draft (`AdvanceBatchWithPrefillChunk`, `DecodeBatchWithPrefillChunk`: lanes and chunk are rows of one pass) |

Adding a model: derive from `HipTextModelRunner` and declare all four; the
compiler rejects a runner that leaves one out.

## Per-model notes

- **Qwen**: the lanes run on the decode kernels and the chunk through the unchanged `Prefill`, so the output
  equals the separate steps. Lanes decode more tokens while a prompt prefills and the prompt finishes slightly
  later. DFlash runners use `DecodeBatchWithPrefillChunk`.
- **Qwen batched decode**: on F16 KV, Q8_0 projections that single decode computes with FP32 activations keep them
  in a batch (`MBUFO_QWEN_BATCH_Q8_FLOAT`), so batched and single output are the same.
- **Muse Glimmer**: `StepBatchExact` and `DecodeBatchWithChunk` use the same per-session cores as single decode.
  The chunk is at most 512 rows.
- **Laguna**: all lanes run on one stream, because the decode kernels share device scratch.
- **Llama**: Q8_0 lanes share one weight read. Other weight formats advance serially. Prefill pieces follow a
  512-row grid that depends only on the prompt.
- **Inkling**: all rows share the weight reads; attention, KV and convolution state run per session. Every session
  keeps its draft context current, so drafting resumes when it decodes alone.
- **DeepSeek V4 Flash**: no merged step; decode and prefill rows run through different graphs.

`MBUFO_MIXED_TRACE=1` prints one line per merged step.

## Tests

`tests/models/qwen38_flash_next/` holds the attention, batch and engine checks (`CompareMixed`, `engine_mixed_test`);
`llama_mixed_exact_test` covers Llama. For the other models, compare the completion hashes of
`MBUFO_MIXED_BATCH=1` and `=0` with a long prompt arriving while several streams decode.
