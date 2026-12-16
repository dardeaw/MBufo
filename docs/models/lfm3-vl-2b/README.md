# LFM3-VL-2B (NPU LM + host vision)

Status: end-to-end validated through the NPU vision service (`/v1/vision`).

- Vision: 14-layer mixed conv/attention tower (hidden 1024, patch 16,
  temporal 2, axial 2D RoPE, gated depthwise spatial convs, projector
  LayerNorm → 4096 GELU → 2048) implemented on the host in FP32 with the
  official `smart_resize` dynamic grid (e.g. 640×420 → 416×640 → 260 image
  tokens). The NPU GEMM was measured to be unusable here: its BF16 partial
  sums amplify error catastrophically on this tower's cancellation-heavy
  activations (projector cosine 0.40 vs 0.9994 in FP32; root-caused with a
  segment-isolation probe at M=1, stock kernel: each K-segment alone is
  cos 0.90+, the merged sum collapses). Set `MBUFO_LFM3_VISION_Q4NX=1` to
  pack vision GEMMs Q4NX anyway (known-inaccurate).
- Language: LFM3 (2048/7680, 16/4 heads, head_dim 128, 24 layers) with
  gated short-conv layers (width-7 depthwise, rolling state), sandwich
  norms, per-head sigmoid attention gate, sliding-window (256) layers and
  per-type zero-tail RoPE (full: θ=1e6, partial 0.5; sliding: θ=1e4,
  partial 1.0) on the NPU **Q4NX** decoder.

Serve it by loading `lfm3-vl-2b-npu` from the Admin UI, then `POST /v1/vision`
as with the other VLM cards. Weights: `LiquidAI/LFM3-VL-2B` BF16 safetensors
(~3.9 GB) under the vision models root; no graph bundle is needed.

## Verification

| Check | Result |
| --- | --- |
| Projector features vs transformers FP32 | cosine 0.9994 |
| Chart smoke (640×420 「各組得分」) | 28/10/75 read correctly (83 merged by the model itself; same gap in full-FP32 baseline) |
| Fixed cost (vision + prefill) | ~7 s host vision at 1040 patches; decode ~7 tok/s Q4NX |
| Existing NPU tests | green |
