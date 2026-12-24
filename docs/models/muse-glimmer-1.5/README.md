# Muse Glimmer 1.5 30B

Dense 52-layer decoder (hidden 6656, 32 heads / 2 KV heads, head_dim 128), sliding-window attention
(window 2048) on a per-layer pattern `[1,1,1,0]×13`, `logit_scale` 0.196, final softcap 20. Runs on the
`glimmer` engine (`src/models/glimmer/`); 1.5 differs from 1.0 in the chat format, the SWA pattern
encoding, the IQ-family quants of the `UD-Q2_K_XL` file, and the DFlash2 companion draft.

**Official sampling defaults:** temperature 1.0, top-p 0.95, top-k 64. Requests that leave sampling out get these values.

## Support matrix

| Item | Status |
|---|---|
| `UD-Q4_K_XL` (15.7 GB) | supported; decode ≈ 12.8 tok/s plain (≈20 tok/s prose, ≈48–71 tok/s code and structured output with DFlash2, sampled or greedy), prefill ≈ 547 tok/s @2K, 553 @32K, 361 @250K (gfx1151, measured 2026-12-24; see BENCHMARKS.md) |
| `UD-Q2_K_XL` (12.4 GB; Q4_K, Q5_K, IQ3_XXS, IQ3_S, IQ2_S) | loads and generates coherently; decode ≈ 10.3 tok/s (slower than Q4: the IQ sub-16 decode is compute-bound), prefill ≈ 129 tok/s. No numeric oracle or quality sweep yet. |
| Chat format | recipient messages (`<|start|>ROLE [to=…]<|message|>…<|eom|>/<|eot|>`); reasoning (`to=self`) is surfaced as `reasoning_content`, tool calls (`<atem:function_calls>`) as `tool_calls` |
| Reasoning effort | `reasoning_effort` maps low 8 / medium 32 / high 256 / xhigh 512 (default xhigh; `enable_thinking=false` → 8) |
| Vision | supported and **on by default**: the `mmproj-*.gguf` beside the model (Q8_0) is picked up automatically (CLI and `/admin/load`); send OpenAI `image_url` parts. Own GPU encoder (50-layer ViT, 32x32-patch windows, 2x2 pixel shuffle); ~1 s for a 800x600 picture (726 image tokens), features cached per image so repeats and follow-up questions skip the encoder. The encoder weights load on the first image request. Checked on a test picture (shapes, colours, text, several requests in a row); not compared number-for-number with llama.cpp |
| DFlash2 draft | supported and **on by default**: a `dflash-*.gguf` beside the model or in its `draft/` folder is loaded automatically (CLI `serve llm --model` and `/admin/load`), Q4_K_M preferred; no flag needed. Name another draft with `--dflash-model`, or turn it off with `--speculative off` / `"speculative":"off"`. See below |

## DFlash2 draft

All published 1.5 drafts (`general.architecture=dflash`) are DFlash2: five layers fed by fused target hidden
states from layers `[2,14,26,38,50]`, a per-layer dynamic short convolution (`attn_conv_*` / `ffn_conv_*`,
kernel 2, group 16), and a selector lattice (`selector_*`, rank 256, top-16) that picks one token per block
position as a greedy chain of up to 15 tokens. They are not compatible with the 1.0 (DFlash1) draft path;
`GlimmerDflashDraftBackend` picks the DFlash2 path from the artifact metadata.

Measured on the Q4_K_XL target, greedy, 400 new tokens, thinking on, `-d 15`, single stream:

| Draft | Acceptance | Decode (code prompt / explanation prompt) | AR baseline |
|---|---|---|---|
| unsloth `dflash-Q4_K_M` (1.88 GB) | 17.7 % / 19.1 % | 15.0 / 18.2 tok/s | 12.2 tok/s |
| unsloth `dflash-Q8_0` (2.96 GB) | 16.9 % / 16.8 % | 12.1 / 16.6 tok/s (first request includes warm-up) | 12.2 tok/s |

Quantizing the draft barely moves acceptance, so draft precision is not the limit. The community
`prakhar-Q2_K` draft needs Q2_K/Q3_K host dequant in the draft loader and has not been run.

Known gap: greedy speculative output is **not** token-identical to plain decode on these prompts (first
divergence mid-text). The draft only proposes, so the difference comes from the target's multi-row verify
kernels rounding differently from the single-row decode kernels at near-ties; it is not specific to DFlash2
and needs its own investigation against the "greedy spec must equal AR" contract in `docs/NEW_ENGINE_GUIDE.md`.

## Open items

- IQ decode speed (Q2 slower than Q4), a host-dequant oracle test for the three new IQ formats, and a Q2-vs-Q4 quality check.
- `reasoning_tokens` in `usage` reads 0 for the recipient format.
- Unit test for the DFlash2 conv kernel against a host reference; `tests/models/glimmer/dflash_test.cpp` covers DFlash1 only.
