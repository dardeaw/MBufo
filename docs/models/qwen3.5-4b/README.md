# Qwen3.5-4B (NPU)

Status: end-to-end validated through the NPU vision service (`/v1/vision`).

- Vision: 24-block ViT (patch 16, temporal 2, interpolated position embedding,
  2D rotary, merger to 2560, no DeepStack) on the paddle graph runner as a
  generated bundle (`qwen35_4b`: `graph.json` + FP32 `model.safetensors`,
  built from the HF checkpoint; see `tools/` history in commit `69584bb1c`).
- Language: Qwen3.5 hybrid (2560/9216, 16/4 heads, head_dim 256, 32 layers,
  Gated DeltaNet on linear layers, partial rotary 0.25, attention output gate,
  zero-centered RMSNorm) on the NPU **Q4 (`kQ4Q4nx`)** decoder (default): full-attention layers
  (`6/24` on 2B, `8/32` on 4B) run on the parameterized 5-BO AIE2P IRON
  `FusedDecodeLayerOp` (`qwen3_decode_*_d256_qkn_gate.xclbin`), while GDN
  (`linear_attention`) layers run on host `hybrid_cpu_decode_` pending GDN
  device fusion.
- Input is fixed 448×448 (196 image tokens), same patchify as Qwen3-VL.

Serve it by loading `qwen3.5-4b-npu` from the Admin UI (or `POST /admin/load`),
then:

```sh
curl -s http://127.0.0.1:8741/v1/vision \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-4b-npu","image":"<base64-or-path>","prompt":"Describe this image."}'
```

Weights: `Qwen/Qwen3.5-4B` BF16 safetensors (~9.4 GB) under the vision models
root. The generated graph bundle lives in the graph-ref root (`qwen35_4b`).

## Verification

| Check | Result |
| --- | --- |
| Chart smoke (640×420 「各組得分」) | Title and all four values (28/10/83/75) read correctly |
| Existing NPU tests | `npu_core_test`, `npu_servable_contract_test` green |

## 2B variant (NPU)

Same hybrid family at half size: `Qwen/Qwen3.5-2B` (2048/6144, 8/2 heads,
head_dim 256, 24 layers, attn at 3/7/11/15/19/23, GDN 16k/16v heads), served
as `qwen3.5-2b-npu` (`vision-models/qwen3.5-2b/` + bundle `qwen35_2b`,
generated with `/tmp/build_qwen35_graph.py` from the stock checkpoint; the
graph is identical to the 4B bundle except the merger output width 2048).
It shares the `kQwen35` kind; `ModelSpec.hidden` (2048) selects the 2B
config. Series card: the 2B GGUF repo (`unsloth/Qwen3.5-2B-GGUF`) is registered
in the `qwen3.5-4b` card's `repos` (same series, no standalone card).

Verified 2026-12-17 (linux-npu build, isolated port): chart smoke reads the
title and values; decode slope (128->256 tokens) ~85 ms/token (~11.8 tok/s)
before the GemvKv parallel-accumulate change, ~80 ms/token (~12.5 tok/s)
after; 4B regression slope ~224 ms/token (~4.5 tok/s). FLM's own
Qwen3.5-2B NPU2 measures ~38-49 ms/token decode for comparison — the gap is
dispatch count (ours ~100+ GEMM calls/token vs FLM's whole-token issue).


### Decode Benchmark (ABBA / ABA, 128→256 slope, `kQ4Q4nx` default, isolated port 18761)

Measured 2026-12-17 (`build/linux-npu/mbufo`, `completion_tokens=128/256` full, 1-shot warmup discarded):

| Model / Path | Mode | 128 tok wall | 256 tok wall | Slope (ms/tok) | Speed (tok/s) | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen3.5-2b-npu` (Fused Full-Attn, A1/A2 avg) | Q4 (`kQ4Q4nx`) | 16.20s / 16.49s | 28.06s / 28.23s | 92.13 | 10.85 | 6/24 fused NPU + 18/24 GDN host |
| `qwen3.5-2b-npu` (`MBUFO_NPU_NO_FUSED=1`, B1) | Q4 (`kQ4Q4nx`) | 14.80s | 25.08s | 80.35 | 12.44 | Full hybrid CPU decode (`hybrid_cpu_decode_`) |
| `qwen3.5-4b-npu` (Fused Full-Attn, A1/A2 avg) | Q4 (`kQ4Q4nx`) | 32.22s / 32.18s | 58.07s / 57.22s | 198.77 | 5.03 | 8/32 fused NPU + 24/32 GDN host |
| `qwen3.5-4b-npu` (`MBUFO_NPU_NO_FUSED=1`, B1) | Q4 (`kQ4Q4nx`) | 31.92s | 56.38s | 191.07 | 5.23 | Previous Q8 baseline was ~224 ms/tok (~4.5 tok/s) |
| `Qwen3-VL-2B` (`npu_vlm_run`, Fused A1/A2 avg) | Q4 (`kQ4Q4nx`) | 4.99s / 4.94s | 10.01s / 9.96s | 39.21 | 25.50 | 28/28 fused NPU (1.85x vs Q8 72.48 ms/tok) |
| FLM `Qwen3.5-2B-NPU2` (reference) | Q4NX | — | — | ~38–49 | ~20–26 | Whole-token TXN dispatch + device GDN |

> **GDN on-device evaluation**: On Qwen3.5 (75% GDN + 25% full-attention), fusing only the 6/8 full-attention layers adds per-layer `x_bo_` host sync overhead (~10 ms/tok vs host `hybrid_cpu_decode_`). Surpassing FLM requires fusing GDN decode on NPU + TXN-level whole-token chaining so hidden states remain resident on device across all 24/32 layers.

## Opus-distilled variant (NPU)

Jackrong's Claude-4.6-Opus reasoning-distilled fine-tune of the same
base (`Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-v2`),
served as `qwen3.5-4b-opus-distilled-npu`. The distill touched only LM
weights (152/738 tensors differ; every `model.visual.*` tensor is
byte-identical to stock), so the NPU path reuses the stock vision
bundle (`qwen35_4b`) and swaps in the distilled LM safetensors
(`vision-models/qwen3.5-4b-distilled-lm/`, full HF checkpoint of the
distilled repo). Reasoning-first behavior requires the shared
`<think>` opener after `assistant` (both checkpoints' templates end
the prompt that way); the NPU framing for `kQwen35` now forces it for
stock and distilled alike.

```sh
curl -s http://127.0.0.1:8741/admin/load \
  -d '{"id":"qwen3.5-4b-opus-distilled-npu","device":"npu"}'
curl -s http://127.0.0.1:8741/v1/vision \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-4b-opus-distilled-npu","image":"<base64>","prompt":"Describe this image."}'
```

Verified 2026-12-17 (linux-npu build, isolated port): chart smoke
(640x420 scores chart) reads title "Scores" and the 28/83/10/75 values
in its reasoning trace; repeat call deterministic; unknown model ->
503 `vision_unavailable`, malformed JSON -> 400. GPU oracle first:
the distilled Q4_K_M GGUF + mmproj loads on HIP (prompt CLI
`qwen35.embedding_length=2560` gate aligned) and answers the same
chart correctly.

Known gaps: no tok/s recorded for the distilled NPU path (stock
timings carry over structurally, unmeasured); token-level parity vs
the GPU GGUF path not gated (different LM quant: Q4NX vs Q4_K_M).

## GPU (HIP) path

The same model also serves images on the GPU runner: text =
`Qwen3.5-4B-Q4_K_M.gguf`, vision = `mmproj-Qwen3.5-4B-BF16.gguf` (generated
with llama.cpp's `convert_hf_to_gguf.py --mmproj --outtype bf16` from the HF
checkpoint; 24 blocks, hidden 1024, merger to 2560, no DeepStack). The shared
`models::qwen::vision::Encoder` validates the mmproj against a two-entry
whitelist (Qwen3.8 27L/1152 and Qwen3.5 24L/1024) and templatizes its kernels
per architecture; inference selects the encoder by `qwen35.embedding_length`.

```sh
mbufo serve llm --model Qwen3.5-4B-Q4_K_M.gguf \
  --mmproj mmproj-Qwen3.5-4B-BF16.gguf --host 127.0.0.1 --port 8741
```

Verified: chart smoke through `/v1/chat/completions` reads the title and all
four values (28/83/10/75); Qwen3.8-27B GPU vision regression smoke passes.

Throughput (same Q4_K_M file, Strix Halo, 2026-12-16): MBufo pp512 ~2700
tok/s vs llama.cpp ~1832 (1.48x), tg128 ~62 vs ~60 (small win). Prefill 2x
(llama.cpp ~3665) is not reached; tile/routing variants were exhausted
without beating the (128,128,2,4,1) wave64 configuration - see
`docs/baselines/post-v0.49.0/perf-2026-12-16.md` for the full experiment
record.


## NPU Fused Decode + Chunkwise PP Results
- **PP (`T=256`, `kQ4Q4nx`, `cache_weights=true`, AVX-512 Gemm prep/accum)**: `893.8 ms` (**`286.4 tok/s`**, `npu_ms=476.1 ms`, `host=417.7 ms`), up from `61.5 tok/s` and beating FLM `qwen3.5:4b` (`T=294`: `284.14 tok/s`, `1034.7 ms`).
- **TG (1-xclbin `qwen35_4b_hybrid.xclbin` + `RunGdnHeadLoop(..., T > 1)` + `NpuLmHeadOp`)**: `66.99 ms/tok` (**`14.93 tok/s`**; `layers=56.84 ms + lm_head=10.15 ms`), up from `5.03 tok/s` and beating FLM `qwen3.5:4b` (`14.55–14.66 tok/s`, `68.22–68.71 ms/tok`); `L=4` cycle Fused vs Golden `cos = 0.990481`.
