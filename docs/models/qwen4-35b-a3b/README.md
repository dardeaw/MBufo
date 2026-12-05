# Qwen4-35B-A3B

[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md)

MBufo runs Qwen4-35B-A3B (`qwen4exp`: 40 trunk layers plus one next-token
prediction layer, hidden 2048, 16 attention heads with 2 KV heads, 256 routed
experts with top-8, expert width 512, hyper-connection streams with low rank
256, SSM inner width 4096) on Linux gfx1151 (Strix Halo). It shares the
`qwen38_flash_next` engine with Qwen3.8 Flash-Next: FlashAttention, Split-K
decode, WMMA expert GEMMs, KV quantization and MTP speculative decoding. Model
code lives in [`src/models/qwen38_flash_next`](../../../src/models/qwen38_flash_next).

## Model acquisition

| Artifact | Pinned identity |
| --- | --- |
| Unsloth `Qwen4-35B-A3B-GGUF`, `UD-Q4_K_XL` (recommended) | operator-supplied, 2 shards |
| Unsloth `Qwen4-35B-A3B-GGUF`, `UD-Q4_K_M` | operator-supplied, 2 shards |
| MTP sidecar `mtp-Qwen4-35B-A3B-Q8_0.gguf` | operator-supplied |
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
mbufo serve llm --model <models-dir>/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --kv-quant q8 -c 262144 --sessions 2 --think off
```

Speculative decoding is **opt-in per launch**. Without `--speculative mtp
--mtp-model <sidecar>` the model decodes autoregressively (AR); the model
table's "MTP" means the sidecar is supported, not that every number was
measured with it. The admin catalog card pairs the sidecar, so a model loaded\nfrom the catalog runs MTP, and the production server_config.json sets\nspeculative: mtp. [BENCHMARKS.md](BENCHMARKS.md) labels every table AR or MTP.

KV modes: `q8` (blocked-Q8, the production default), `f16`, `k8v4`, `k4v4`.

## Thinking

Qwen4 uses the compact `<think></think>` framing (not the Qwen3.8 form).
Thinking effort follows the Qwen family contract `{low, medium, xhigh}`
(default `xhigh`); `high` collapses to `medium`, reported in
`X-Mbufo-Reasoning-Applied`.

## Status

Text and image chat, tool calling and long context work. Both quantizations pass
`tools/bench/tool_ladder.py` from 0 to 32K tokens, 18 of 18. There is no
separate numerical-parity report yet; see [QUALITY.md](QUALITY.md).