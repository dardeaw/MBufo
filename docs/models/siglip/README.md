# SigLIP (NPU + CPU)

Status: vision tower validated through test drivers; not yet a `mbufo serve` model. The text tower used for retrieval checks ran in torch.

- Weights: `siglip-base` and `siglip-so400m`, exported by `assets/e36_hf_vit_export.py siglip`.
- Engine: `PaddleGraphRunner`; NPU flash attention for long sequences (head_dim 72 is padded to 128 with a pre-scaled q).

## Measured (100 image/caption pairs, `npu_vision_v1`)

| Model | torch i2t / t2i | Runner host | NPU attention | 100 images |
| --- | --- | --- | --- | --- |
| base | 0.99 / 1.00 | identical (embedding cosine 1.000000) | identical recall, min cosine 0.99982 | 9.8 s host, 9.4 s NPU |
| so400m | 0.99 / 0.99 | identical (cosine 1.000000) | identical recall, min cosine 0.99975 | 132.5 s host, 80.9 s NPU |

Captions are English only.
