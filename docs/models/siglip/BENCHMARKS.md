# SigLIP benchmarks (NPU + CPU)

100 images, Strix Halo. FLM does not support this model.

| Model | Time | Recall image to text / text to image | Cosine against FP32 |
| --- | ---: | --- | ---: |
| `siglip-base` | 9.4 s | 0.99 / 1.00, same as PyTorch | 0.99982 or better |
| `siglip-so400m` | 80.9 s | 0.99 / 0.99, same as PyTorch | 0.99975 or better |
