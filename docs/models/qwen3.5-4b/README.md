# Qwen3.5-4B (NPU)

Status: end-to-end validated through the NPU vision service (`/v1/vision`).

- Vision: 24-block ViT (patch 16, temporal 2, interpolated position embedding,
  2D rotary, merger to 2560, no DeepStack) on the paddle graph runner as a
  generated bundle (`qwen35_4b`: `graph.json` + FP32 `model.safetensors`,
  built from the HF checkpoint; see `tools/` history in commit `69584bb1c`).
- Language: Qwen3.5 hybrid (2560/9216, 16/4 heads, head_dim 256, 32 layers,
  Gated DeltaNet on linear layers, partial rotary 0.25, attention output gate,
  zero-centered RMSNorm) on the NPU **Q4NX** decoder.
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
