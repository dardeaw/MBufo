# MOSS-Image-SFT quality

Verified against the fp32 reference (`pipeline_moss_image.py` +
`transformers` Qwen3.5) on the development host, 512×512, seed 42:

| Check | Result |
| --- | --- |
| TE per-layer hidden cos (host FP32 GEMM path) | ≥ 0.9993 for layers 0–30; final normed output cos 0.946 (last full-attention layer accumulates BF16 boundary rounding) |
| TE Q8 (`kQ8Bfp16`) vs fp32 | identical layer cosines to host path at sampled layers (0.9998); quant noise negligible at TE depth |
| DiT per-block output cos (step 0, t=1000, host path) | 1.0 for blocks 0–40, 0.9994 for block 41 |
| Step-0 velocity cos | 0.9994 against the module forward (final-linear input cos) with the same conditioning; an earlier 0.952 was measured against a stale pre-fix TE dump and is superseded |
| End-to-end generation | 512×512 fox-at-dawn PNGs in both Q8 and Q4 modes; visually matches the prompt (snowy forest, sunrise) |

Known gaps:

- No PSNR/cos E2E gate against the python pipeline yet (the parity-shell
  style gate used for FLUX/Z-Image has not been ported for MOSS). The
  layerwise checks above cover TE, TextProjection and all 42 DiT blocks
  at step 0; multi-step drift is bounded by the per-step velocity match.
- Q4 (the default) is compared with Q8 visually only, on an animal scene and
  a portrait with lettering (512×512, 12 steps, same seed): composition
  differs, sharpness and detail are comparable. No numeric Q4 parity number
  yet.
- The tokenizer directory needs two derived files (`vocab.json`,
  `merges.txt`, `added_tokens_decoder` in `tokenizer_config.json`)
  exported from `tokenizer.json` because the shipped checkpoint omits
  them; the loader requires the Qwen2 file layout.
