# v0.47.0 frozen-output baseline — CPU golden skeleton

Status: **CPU-golden-only / GPU matrix pending**. This directory freezes the
effective defaults and records the exact commits and primary model hashes.
It does not claim that the GPU re-measurement matrix has been run.

## Frozen now

- KV default: `k4v8` from `src/cli/serve/kv_defaults.hpp`; only `laguna`,
  `deepseek4`, and `deepseek4-dspark` fall back to `f16` when no KV value is
  supplied. Explicit unsupported values remain errors.
- Sampling defaults: locked by `sampling_defaults_test`.
- Repeated-history dedup: enabled by default and locked by
  `chat_dedup_test`; `MBUFO_DEDUP_REPEATED_HISTORY=0` remains the opt-out.
- Qwen chat-template effort injections: locked at the rendered-text level by
  the added qwen template golden test. Byte comparison against the official
  Jinja template is still pending.

## Pending before this can be called a measured baseline

1. Tokenizer token-ID comparison against llama.cpp on the fixed corpus.
2. Rendered chat-template bytes against the official GGUF Jinja.
3. Prefill correctness, greedy AR/MTP/DFlash2 hashes, KL, and vision
   alignment.
4. Agent capability and sampled-stability runs under q8, q4, and
   q4+rotation.
5. Speed ladders under the repository 5% / 3 ms per-request rule.

Until those results are committed under `results/`, performance or quality
numbers elsewhere must be treated as historical claims rather than numbers
from this frozen baseline.
