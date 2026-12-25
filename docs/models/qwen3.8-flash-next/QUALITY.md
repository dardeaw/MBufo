# Qwen3.8 Flash-Next quality

These checks establish execution consistency. Parity with the original unquantized model and with the GGUF
conversion is not qualified.

| Check | Result |
| --- | --- |
| Greedy MTP versus isolated AR, C1–C8 | Same text |
| Sampling: target probabilities, acceptance, residual correction, RNG | GPU matches the CPU oracle |
| Prompt checkpoints: rewind, branch, reset, disk restart | Exact logits and drafts |
| API: tools, structured output, reasoning budgets, cancellation, images | Pass |
| Long context, cache reuse and cache pressure suites | Pass |

## Sampling contract

The verifier keeps the best 64 unpenalized logits plus every penalized token, so an omitted token can never enter a
top-k of at most 64. Grammar, larger or unbounded top-k and an excessive penalty history use the full row.
Sampled MTP keeps the target distribution and replays exactly with the same seed on the same build; it need not
match AR's text for the same seed.

## Vision

**One MBufo encoder comparison fails:** relative L2 **6.47%** versus official
Transformers BF16, above the **5%** limit, on a 1024×1024 synthetic texture.
Both use the same converted GGUF weights. Against FP32, MBufo and Transformers
BF16 differ by **7.83% / 8.10%**, respectively. This is numerical drift, not an
image-answer score; **llama.cpp was not tested**. Optimizations retain native
embedding bytes but do not resolve this gap. [Evidence](artifacts/vision-parity.json).

## Extended context (YaRN)

Without `--enable-yarn` the output is unchanged.

| Check | Result |
| --- | --- |
| Needle retrieval | 12/12 at factors 1.5625 and 2.5, up to 585,454 prompt tokens |
| Cache identity | A session is restored only under the same factor |
| Top-1 agreement with llama.cpp, last 64 positions | 61/64 at 297,484 tokens |

| Capacity | Idle GPU memory |
| ---: | ---: |
| 262,144 | 88.5 GiB |
| 409,600 | 92.4 GiB |
| 655,360 | 98.8 GiB |

Prefill beyond 262,144 tokens runs at about 350–375 tok/s. Short-text quality with YaRN on is not measured.

## Reproduce

Tests live in [`tests/models/qwen38_flash_next`](../../../tests/models/qwen38_flash_next).
Use `--batch-only`, `--sampling-only`, `--prefill-only` or `--cache-only` on the
session test; the snapshot test covers persistent image/text state.

`--execution-only 133120` runs the focused deep AR/MTP logit and snapshot-replay
check without the other session suites.

For independent MTP checks:

```sh
nix develop -c cmake --build --preset gpu-test \
  --target qwen38_flash_next_model_tests qwen38_flash_next_gpu_probe
nix develop -c build/gpu-test/tests/models/qwen38_flash_next/qwen38_flash_next_gpu_probe \
  --model "$MODEL" --mtp-model "$MTP" --batch 2048 --mtp-audit
```

The [vLLM](https://github.com/vllm-project/vllm/blob/751f6807d9cb3de50c27a5f27188c4fb04fe0e2b/vllm/models/qwen4_exp/amd/mtp.py)
and [SGLang](https://github.com/sgl-project/sglang/blob/993d1fccbaafe3e79d91567d2fc1d665cc94fa50/python/sglang/srt/models/qwen4_exp_mtp.py)
formulas supply independent predictor checks; pinned Transformers ignores MTP
weights. [Vision reproduction](../qwen3.8-27b/QUALITY.md#vision).

## Benchmark method

`tools/bench/model-bench.py run --target mbufo --fresh`: one warmed sample per point over HTTP, greedy, thinking off,
penalties disabled, `performance` platform profile. Single-user rows use ordered pp2048/tg128 histories at depths 0 to
131,072. C1/2/4/6/8 use the same d0 prompts and sum the individual decode rates. Loading uses cold files with MTP and
capacity 262,144; memory is the peak HIP allocation in C1/AR with capacity 133,121. Commands, identities and samples
are in [artifacts](artifacts/bench.json) and [model identities](artifacts/model-identities.json).
