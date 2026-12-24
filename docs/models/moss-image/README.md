# MOSS-Image-SFT (NPU)

In-process XDNA2 NPU image generation for `OpenMOSS-Team/MOSS-Image-SFT`
Apache-2.0 checkpoint: Qwen3.5 hybrid text encoder (final normed hidden
states), a 2-block text projection, a 42-layer joint diffusion transformer
(dim 3072, latent 128, 4-axis RoPE) with CFG 3.0 and the reference
negative-branch layer-22 skip, and the FLUX.2-shaped
`AutoencoderKLFlux2` VAE. No Python/sidecar is involved: every GEMM runs
on the NPU quant engine (`kQ4Q4nx` default, `kQ8Bfp16` via
`MBUFO_MOSS_QUANT=q8`), host FP32 norms/activations/softmax/RoPE.

Downloads are about 27 GB (`text_encoder/` ~16 GB, `transformer/` ~9.5 GB,
`vae/` ~0.25 GB):

```sh
hf download OpenMOSS-Team/MOSS-Image-SFT --local-dir moss-image-sft
nix build
./result/bin/mbufo serve image --model /path/to/moss-image-sft \
  --backend npu --served-model-name MOSS-Image-SFT --port 8080
```

Generate synchronously (OpenAI Images format):

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"MOSS-Image-SFT","prompt":"a red fox in a snowy forest at dawn",
       "size":"1024x1024","steps":12,"seed":42}' > response.json
jq -r '.data[0].b64_json' response.json | base64 --decode > output.png
```

Or queue a job and poll (recommended for 1024²):

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/images/jobs \
  -H 'Content-Type: application/json' \
  -d '{"model":"MOSS-Image-SFT","prompt":"a red fox in a snowy forest at dawn",
       "size":"1024x1024","seed":42}'
curl --fail-with-body http://127.0.0.1:8080/v1/images/jobs/img_xxx
curl --fail-with-body http://127.0.0.1:8080/v1/images/jobs/img_xxx/content \
  -o output.png
curl --fail-with-body -X DELETE http://127.0.0.1:8080/v1/images/jobs/img_xxx
```

| Setting | Behavior |
| --- | --- |
| `size` | Must be a multiple of 16 per side; default 512² (`--default-size` changes it). |
| `steps` | Default 12 (the reference pipeline uses 50); range 2–100 via `steps`/`num_inference_steps`. |
| `seed` | Seeded replay within the same build/quant mode. |
| `model` | Must match `--served-model-name` (family-name matching like the sync API). |

Job objects carry `id`, `object`, `schema`, `created_at`, `status`
(`queued|in_progress|completed|failed|cancelled`), `progress`, `model`,
`completed_at`, `expires_at`, `error`. Queue capacity is 1 (429 when full);
completed artifacts persist under `--jobs-root` (default `image-jobs`) for
`--jobs-ttl` seconds (default 3600) and survive restarts. Content supports
`Range`. Image editing, URL output and `n>1` are not supported by the NPU
backend (jobs take a single prompt/size/seed).

Scheduler note: the reference `MOSSImageScheduler` snaps the shift-5 sigma
grid to the nearest training (shift-1) grid values; this port reproduces
that exactly, including the terminal 0 sigma. The negative CFG branch skips
layer 22 (`uncond_skip_layers=(22,)`) rather than an empty prompt.

For llama-swap, add this model and send the same requests to the proxy:

```yaml
models:
  MOSS-Image-SFT:
    cmd: >
      /path/to/mbufo serve image --model /path/to/moss-image-sft
      --backend npu --served-model-name MOSS-Image-SFT --port ${PORT}
```

`/health`, `/ready` and `/v1/models` are available.

[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md) ·
[Model launch](../../RELEASING.md#model-launch)
