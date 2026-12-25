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

## Verification

`qwen_rerank_score` driver (BUILD_TESTING), query
"What is the capital of France?" against Paris/Berlin/flour documents
(257 prompt tokens per pair):

| Artifact | P(yes) Paris | Berlin | Flour | Prefill (3 pairs) |
|---|---|---|---|---|
| F16 | 1.00 | 0.00 | 0.00 | 235.9 ms |
| Q8_0 | 0.9978 | 0.00075 | 0.0000085 | 45.8 ms |

Ranking is identical; logits agree to ~0.1. Ties in `ranking` keep input
order.
