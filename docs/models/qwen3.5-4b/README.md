# Qwen3.5-4B (NPU)

Status: end-to-end validated through the NPU vision service (`/v1/vision`).

- Vision: 24-block ViT (patch 16, temporal 2, interpolated position embedding,
  2D rotary, merger to 2560, no DeepStack) on the paddle graph runner as a
  generated bundle (`qwen35_4b`: `graph.json` + FP32 `model.safetensors`).
- Language: Qwen3.5 hybrid (2560/9216, 16/4 heads, head_dim 256, 32 layers,
  Gated DeltaNet on linear layers, partial rotary 0.25, attention output gate,
  zero-centered RMSNorm). Prefill runs on the NPU; decode runs on the CPU in int8
  on machines with more than 16 threads and on the fused NPU layers otherwise.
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

[Benchmarks](BENCHMARKS.md)

## 2B variant (NPU)

`Qwen/Qwen3.5-2B` (2048/6144, 8/2 heads, 24 layers) is served as `qwen3.5-2b-npu`
from `vision-models/qwen3.5-2b/` and the bundle `qwen35_2b`. The GGUF repository
`unsloth/Qwen3.5-2B-GGUF` belongs to the same series card.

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
the prompt that way); the NPU framing for `kQwen35` always adds it.

```sh
curl -s http://127.0.0.1:8741/admin/load \
  -d '{"id":"qwen3.5-4b-opus-distilled-npu","device":"npu"}'
curl -s http://127.0.0.1:8741/v1/vision \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-4b-opus-distilled-npu","image":"<base64>","prompt":"Describe this image."}'
```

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
