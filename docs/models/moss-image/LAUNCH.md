# MOSS-Image-SFT launch checklist

Everything needed to take MOSS-Image from a checkout to a served model.
The per-model card ([README.md](README.md)) covers day-to-day usage;
this file is the one-time上线 preparation list.

## 1. Weights (27 GB)

Downloaded once to the models root (no repo change needed at runtime):

```sh
hf download OpenMOSS-Team/MOSS-Image-SFT --local-dir /mnt/nvme-data/mbufo-models/moss-image-sft
```

On this host the checkout is already in place, including the three
derived tokenizer files the loader requires but upstream omits
(`vocab.json`, `merges.txt`, `added_tokens_decoder` inside
`tokenizer_config.json`, exported from `tokenizer.json`). If a fresh
download lacks them, regenerate from `tokenizer/tokenizer.json`:
`model.vocab` → `vocab.json`, `model.merges` → `merges.txt` (with the
`#version: 0.2` header), `added_tokens` → `added_tokens_decoder`.

## 2. Build

The NPU backend needs an `MBUFO_ENABLE_NPU=ON` build (production Nix
build enables it). Verify before starting:

```sh
cmake --build --preset release -j 6 --target mbufo   # or nix build
mbufo serve image --model /mnt/nvme-data/mbufo-models/moss-image-sft \
  --backend npu --served-model-name MOSS-Image-SFT --help
```

`--backend npu` on a build without NPU support fails fast with
"this build has no NPU support" (and `--backend gpu` refuses
non-Qwen-Image families with a pointer to this backend).

## 3. Admin card registration (in repo)

`moss-image-sft-npu` sidecar card in
`src/cli/serve/npu_sidecar_proxy.cpp` (port 8790, task
`image_generation`, 50 default steps). It appears in `/admin` once the
binary is deployed; no `server_config.json` edit is needed to see it.
To auto-start it like the other image models, add a `startup_models`
entry with `task: "image_generation"`, `id: "moss-image-sft-npu"`,
`device: "npu"`, `image_steps: 50`, `image_size: "1024x1024"`
(mirror the `z-image-turbo-npu` entry) — deliberately not done here;
production startup config is operator-owned.

## 4. Smoke verification (before declaring上线)

```sh
# sync path
curl -s http://127.0.0.1:8790/health
curl -s http://127.0.0.1:8790/v1/models        # lists MOSS-Image-SFT
curl -s -X POST http://127.0.0.1:8790/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"MOSS-Image-SFT","prompt":"a red fox in a snowy forest at dawn",
       "size":"512x512","steps":12,"seed":42}'
# jobs path
curl -s -X POST http://127.0.0.1:8790/v1/images/jobs \
  -H 'Content-Type: application/json' \
  -d '{"model":"MOSS-Image-SFT","prompt":"a red fox in a snowy forest at dawn",
       "size":"512x512","steps":12,"seed":42}'
```

Expected: valid PNG (fox in snow at dawn) from both paths; jobs
progress `queued → in_progress → completed`, `/content` returns
`image/png`, `DELETE` returns `deleted: true`. Q4 spot-check with
`MBUFO_MOSS_QUANT=q4` in the sidecar environment.

## 5. Docs/index (in repo)

- `docs/models/moss-image/{README,BENCHMARKS,QUALITY,LAUNCH}.md`
- Row in `docs/models/README.md`
- Row in `docs/MODEL_CATALOG.md` (NPU table)

## 6. Known pre-launch gaps (accepted)

- 512×512/50-step warm timing not yet recorded (1024²/50 = 2845.6 s is).
- No PSNR/cos E2E parity gate vs the python pipeline yet; layerwise
  parity (TE ≥0.999, DiT blocks 1.0) is the current gate.
- Q4 parity is visual only.
- Image editing unsupported on this backend.
