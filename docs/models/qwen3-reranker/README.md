# Qwen3-Reranker (0.6B)

Cross-encoder reranking: one causal prefill of the templated
`[system judge | user <Instruct>/<Query>/<Document> | assistant <think>]`
prompt, then `P(yes)` from the last-token logits at the "yes"/"no"
vocabulary ids (softmax over the two). No decode, no KV retention, no
sampling. The transformer is the shared Qwen dense path, so a standalone
reranker artifact and a Qwen3-Embedding-sized base share the same weights
code (`src/models/qwen_reranker/`).

## Artifacts

| File | Format | Notes |
|---|---|---|
| `Qwen3-Reranker-0.6B.f16.gguf` | F16 (token_embd and head also F16) | Reference precision |
| `Qwen3-Reranker-0.6B-Q8_0.gguf` | Q8_0 | About 5x faster prefill at equal ranking |

Both are 28-layer `qwen3` GGUFs. The pair window is capped at 4096 tokens;
longer pairs are refused explicitly.

## Serving

Load the artifact as a rerank-only model and call the OpenAI-compatible
reranking endpoint:

```sh
mbufo serve llm --model Qwen3-Reranker-0.6B-Q8_0.gguf --port 8080
curl -s localhost:8080/v1/reranking -d '{
  "model": "Qwen3-Reranker-0.6B-Q8_0",
  "query": "What is the capital of France?",
  "documents": ["Paris is the capital of France.",
                "Berlin is the capital of Germany."],
  "top_n": 1}'
```

Quantized reranker artifacts are also accepted by the NPU lane
(`NpuQwen3Encoder`, all documents in one batch); F32/F16/BF16/Q8_0 are the
supported formats there.

## Verification (2026-12-15, gfx1151)

`qwen_rerank_score` driver (BUILD_TESTING), query
"What is the capital of France?" against Paris/Berlin/flour documents
(257 prompt tokens per pair):

| Artifact | P(yes) Paris | Berlin | Flour | Prefill (3 pairs) |
|---|---|---|---|---|
| F16 | 1.00 | 0.00 | 0.00 | 235.9 ms |
| Q8_0 | 0.9978 | 0.00075 | 0.0000085 | 45.8 ms |

Ranking is identical; logits agree to ~0.1. Ties in `ranking` keep input
order.

## Batch-path fixes found during verification (2026-12-15)

The driver exercises the single-pair path; the serve path goes through
`ScoreBatch` -> `ForwardPromptBatchMulti` (unified attention). End-to-end
testing against a live server exposed two bugs in that unified prefill
descriptor (`src/models/qwen/hip/prefill_chunk.cpp`), both fixed:

1. **Output gate on dense models.** The unified descriptor unconditionally
   set `gate` to the session's `d_ssm_gate` buffer. Dense decoders have no
   output-gate rows (the buffer holds stale values), so the fused sigmoid
   multiplied attention output by garbage that changed between runs.
   Fixed by passing `nullptr` for dense attention, matching the legacy
   `PrefillAttentionPost`.
2. **F16 KV plane strides.** The descriptor described the plane as
   head-major (`k_stride = head_dim`, `k_head_stride = max_context *
   head_dim`), but the fused QK-norm/RoPE/KV-write kernel lays the plane
   out row-major `[pos][kv_heads * head_dim]` within a layer. The unified
   kernel therefore read other positions' K/V. Fixed to
   `k_stride = kv_heads * head_dim`, `k_head_stride = head_dim`.

After the fixes, repeated serve requests are bit-stable and agree with the
driver ranking (Paris 0.9973 vs Berlin 0.00087 on the two-document probe).

Worth re-checking: any other consumer of the unified batch path with a
dense-attention model on the F16 plane was exposed to the same two bugs.
Driver/single-pair paths were unaffected.
