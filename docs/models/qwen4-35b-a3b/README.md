# Qwen4-35B-A3B

[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md)

MBufo runs Qwen4-35B-A3B (`qwen4exp`: 40 trunk layers plus one next-token
prediction layer, hidden 2048, 16 attention heads with 2 KV heads, 256 routed
experts with top-8, expert width 512, hyper-connection streams with low rank
256, SSM inner width 4096) on Linux gfx1151 (Strix Halo). It shares the
`qwen38_flash_next` engine with Qwen3.8 Flash-Next: FlashAttention, Split-K
decode, WMMA expert GEMMs, KV quantization, MTP and DFlash2 speculative decoding. Model
code lives in [`src/models/qwen38_flash_next`](../../../src/models/qwen38_flash_next).

**Official sampling defaults:** temperature 1.0, top-p 0.95, top-k 20 with thinking; temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5 without. Requests that leave sampling out get the official temperature.

## Model acquisition

| Artifact | Pinned identity |
| --- | --- |
| `Qwen4-35B-A3B-MXFP4_MOE.gguf` | operator-supplied, 39.08 GiB |
| Unsloth `Qwen4-35B-A3B-GGUF`, `UD-Q4_K_M` v3.5 (recommended) | revision `e1bd2361`, 2 shards, 32.77 GiB |
| Unsloth `Qwen4-35B-A3B-GGUF`, `Q8_0` | operator-supplied, 2 shards, 55.87 GiB |
| Unsloth `Qwen4-35B-A3B-GGUF`, `UD-Q4_K_XL` v3.5 | revision `e1bd2361`, 2 shards, 34.10 GiB |
| MTP sidecar `mtp-Qwen4-35B-A3B-Q8_0.gguf` | revision `e1bd2361`, 1.87 GiB |
| DFlash2 sidecar `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` | converted from `RadixArk/Qwen4-35B-A3B-Dflash2` via `tools/models/qwen4_35b_a3b/convert_dflash2.py` |
| Vision projector `mmproj-BF16.gguf` | operator-supplied, optional |

The operator obtains the checkpoints and accepts their terms independently.
MBufo distributes engine code and binaries, without weights. Build,
installation and server startup do not download this model. The admin
catalog card is `qwen4-35b-a3b` (`model_mapping.json`).

Load-time conversions: `IQ4_XS` tensors become `Q4_0`; fused tensors
(`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`) are split at load; an
`F16` `ple_conv1d` is converted to F32.

## Serve

```sh
mbufo serve llm --model <models-dir>/qwen4-35b-a3b/MXFP4_MOE/Qwen4-35B-A3B-MXFP4_MOE.gguf \
  --kv-quant q8 -c 262144 --sessions 2
```

Speculative decoding is **opt-in per launch**: add `--speculative mtp
--mtp-model <sidecar>` or `--speculative dflash2 --dflash-model <sidecar>`;
without it the model decodes autoregressively (AR). Requests with Qwen's default sampling (presence penalty, temperature)
speculate too. [BENCHMARKS.md](BENCHMARKS.md) labels every table AR or MTP and
names the KV type.

KV modes: `q8` (blocked-Q8, used by the production config and the serve example
above), `f16`, `k8v4` (the CLI default), `q4`, `k4v8`.

## Thinking

Qwen4 uses the compact `<think></think>` framing (not the Qwen3.8 form).
Thinking effort follows the Qwen family contract `{low, medium, xhigh}`
(default `xhigh`); `high` collapses to `medium`, reported in
`X-Mbufo-Reasoning-Applied`.

The server never runs this model without thinking. `--think off`,
`enable_thinking: false`, `reasoning_effort: none` or `minimal` and a zero
reasoning budget all run at `low`.

## Status

Text and image chat, tool calling and long context work. On the v3.5 files,
`UD-Q4_K_M` passes the live gate; `UD-Q4_K_XL` passes it except for a greedy
repetition that llama.cpp also shows. Comparison with llama.cpp and the
limitation are in [QUALITY.md](QUALITY.md).
