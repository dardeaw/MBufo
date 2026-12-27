# Hy4.1-Flash

Multimodal LatentMoE model by Tencent (`hy_v4_flash`, ~220B total / ~12B active)
sharing the exact same backbone architecture as [Hy4-Flash](../hy4-flash/README.md):
hybrid Sparse MLA + Sliding-Window attention, Engram N-gram memory,
Identity Hyper-Connections (`iHC`), native **DFly2 / DFly2.1** KV/Index-share
speculative decoding, and a SigLIP2-derived vision encoder.

Model code lives in [`src/models/hy4_flash`](../../../src/models/hy4_flash).
`ServingModel::ModelDisplayName()` identifies `Hy4.1-Flash` automatically from
the loaded GGUF filename.

## Model Acquisition

| Artifact | Source | Size | Notes |
| --- | --- | ---: | --- |
| `Hy4.1-flash-Q4_K_M-00001-of-00002.gguf` | `AngelSlim/Hy4.1-flash-GGUF` | 104.99 GB | Trunk + 512 routed experts + built-in BF16 `nextn` MTP layer (`6.97 GiB`, stays on disk) |
| `Hy4.1-flash-Q4_K_M-00002-of-00002.gguf` | `AngelSlim/Hy4.1-flash-GGUF` | 63.36 GB | Engram N-gram table (`F8_E4M3`, read on demand from SSD) |
| `dfly2-b6/model.safetensors` | `AngelSlim/Hy4-flash-DFly2-B6` | 6.20 GB | Compatible KV/Index-share drafter (used until `Hy4.1-flash-DFly2.1-B8` is published) |
| `mmproj-Hy4-flash-bf16.gguf` | `AngelSlim/Hy4-flash-GGUF` | 1.04 GB | Shared vision encoder (`vision_config` identical to Hy4-Flash) |

Keep the Engram shard (`00002-of-00002.gguf`) on a fast SSD.

## Architecture Comparison vs Hy4-Flash

- **Backbone (identical):** 42 trunk layers (1 dense lead + 41 sparse LatentMoE),
  512 routed experts (top-16 + 1 shared), `H = 3072`, `moe_intermediate_size = 1536`,
  30 SWA layers (64 heads, `window = 512`, learnable sinks) + 12 Sparse MLA layers
  (32 heads, `kv_lora_rank = 512`, `q_lora_rank = 1024`, `index_topk = 2048`, `kpool = 4`),
  Engram layers `[1, 11, 21, 31]`, `hc_mult = 4`, `vocab_size = 120832`, 27L ViT.
- **Trunk quantization (identical):** `gate/up_exps` in `Q4_K`, `down_exps` in
  `19×Q6_K + 22×Q4_K`, dense projections in `Q8_0`, `output.weight` in `BF16`
  (`90.91 GiB` resident).
- **Differences in `Hy4.1-Flash`:**
  - Built-in `blk.42` (`nextn`) MTP layer is stored in **BF16** (`6.97 GiB`, skipped on disk)
    rather than `Q8_0`.
  - Upstream `config.json` targets **DFly2.1-B8** (`block_size = 8`, causal attention,
    logit correction, `dfly_intermediate_size = 9216`, `fuse012` MTP fusion). When paired
    with `Hy4-flash-DFly2-B6` (`--dspark-model`), the default `--draft-tokens 5` maximizes
    code/JSON/multi-stream throughput, while `--draft-tokens 3` improves prose speed
    (`19.0 -> 22.2 tok/s`).

## Hybrid KV Cache & Serving Contracts

Same shared `hy4_flash` engine contracts as [Hy4-Flash](../hy4-flash/README.md):
- Native `f16` KV layout (Sparse MLA latent + compressed indexer + fixed 512-token SWA ring buffers).
- `DFly2-B6` shares target sparse KV and indexer state with zero extra KV VRAM.
- Chat, thinking (`<think:opensource>` / `</think:opensource>`), and XML tool call markers
  are identical to Hy4-Flash. Note that under default thinking mode, short factual answers
  may emit the final answer directly after `</think:opensource>` inside `reasoning_content`
  when `max_tokens` is tight.

## Benchmarks

See [BENCHMARKS.md](BENCHMARKS.md) for single-stream prefill/decode (`v2fast_bench.py`),
multi-stream throughput (`serving_bench.py throughput` C1–C8), and a side-by-side
comparison against Hy4-Flash.
