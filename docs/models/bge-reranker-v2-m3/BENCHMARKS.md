# BGE-Reranker-v2-M3 benchmarks (NPU)

Execution path: **XDNA2 NPU** (Q8, `/v1/reranking`; GPU HIP path also available for GGUF).

FLM v1.0.16 comparison: **N/A** (no matching FLM model).

## `.55` Strix Halo (Linux, XDNA2, Phase 4–5, 2026-12-20)

3 documents via `/v1/reranking`:

| Model | Cold | Warm | Notes |
| --- | ---: | ---: | --- |
| `bge-reranker-v2-m3` (NPU Q8) | 177.9 ms | **144.0 ms** | `/v1/reranking` (note: `/v1/rerank` returns `501`) |

## Windows (Krackan XDNA2, 2026-12-25)

Four documents, three short and one of about 550 tokens, over `/v1/reranking`, best of
three: 1,732 ms before, **739 ms** now. The ranking is the same.

## Correctness

| Check | Result |
| --- | --- |
| `.55` `/v1/reranking` smoke (3 docs) | PASS |
| Windows `/v1/reranking` smoke (`pooling_type=4` classification fix, `34f65530`) | PASS |
