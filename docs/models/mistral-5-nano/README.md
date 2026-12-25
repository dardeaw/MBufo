# Mistral 5 Nano (95B-A7B Preview)

GPU engine (HIP, `gfx1151`) for Mistral 5 Nano GGUFs (GGUF architecture
`nemochonk`, the name inside the file). Ported from upstream onto the MBufo foundation
(`src/core/hip/*`, `src/mem/*`, runner on `HipTextModelRunner`).

| Item | Value |
| --- | --- |
| Layers / hidden | 40 / 3072, hybrid GDN (GDP) + MQA-with-indexer attention |
| MoE | 512 experts, 10 routed + 1 shared, latent 768, hyper-connections x3 |
| Context | 1,048,576 (serve with `-c`) |
| Tokenizer | Tekken BPE (`tekken-num3`), Mistral v15 chat template, `[THINK]` reasoning |
| Weights | `MXFP4_MOE` (2 shards) and `UD-Q4_K_XL`, both Q8_0 dense + MXFP4 experts |

```
mbufo serve llm -m NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf -c 16384 -j 4
```

**Official sampling defaults:** temperature 1.0, top-p 1.0, min-p 0.005. Requests that leave sampling out get these values.

## Serving

- **Mixed-batch scheduling**: `SupportedPlans` offers serial and batched widths
  2..8. `AdvanceBatch` runs one token for each of up to 8 sessions in a single
  weight pass (`Engine::DecodeBatch`). Prompt passes are layered
  (`layered_prefill`): the engine yields between block groups so the
  scheduler's decode round runs while a long prompt is prefilling.
- Reasoning effort (`low`/`high`/`max`) maps to `[MODEL_SETTINGS]`; `[THINK]`
  pieces stream as `reasoning_content`.

## Tensor-type notes

The MXFP4_MOE file stores `hc_attn_mix`/`hc_ffn_mix` as F16 and
`indexer.proj` as Q8_0 where UD-Q4_K_XL stores F32. The loader widens them on
the host (`WeightLoader::HostFloats`).

## Not covered yet

Tool-call parsing (`[TOOL_CALLS]` is emitted raw) and disk cache. The runner
refuses the flags that need them.

## On by default

- **Vision**: the `mmproj-*.gguf` beside the quant folders (`nemochonk-nano/mmproj-BF16.gguf`) is loaded
  automatically; send images as OpenAI `image_url` parts (data URL or http). Pixtral tower on the GPU,
  up to 1540 px on the long side (about 2100 image tokens max); the encoded features are cached per
  image, so a repeat or a follow-up question about the same picture only prefills the new text.
  Without an mmproj file the model stays text only and an image request is refused with a clear error.
  Checked on a test picture (shapes plus text) and with two images in one message; not compared
  number-for-number against llama.cpp.
- **MTP speculative decoding**: the `mtp-*.gguf` head beside the quant folders
  (`nemochonk-nano/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`) is loaded
  automatically by `serve llm --model` and `/admin/load`; no flag. Turn it off
  with `--speculative off` / `"speculative":"off"`. Greedy output is identical to
  plain decode (the verifier decides every token).
- **Prompt cache and shared-prefix reuse** work together with MTP (snapshots carry
  the MTP rows and `h_last`). `reasoning_capability` still reports the generic
family.

## Environment note

On Strix Halo the wedged `amdxdna` NPU node makes HSA initialisation hang
(`D` state in `amdxdna_drm_open`). Test servers were started in a private
mount namespace with `/dev/accel/accel0` masked. This is a host problem, not
an engine one; it needs an NPU driver reset or reboot.
