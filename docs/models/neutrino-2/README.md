# Neutrino-2

MBufo runs Neutrino-2 (Fermion Research), a trellis-compressed derivative of
Inkling-2-Mini, on the shared `inkling` engine
([`src/models/inkling`](../../../src/models/inkling)). It is the same network
with a different weight format and modality set — see
[IDENTITY.md](IDENTITY.md) for the canonical identity mapping. Text only:
**no vision, no audio** (use the Inkling-2-Mini backbone for multimodal).

## Model card

| Field | Value |
| --- | --- |
| Canonical id | `neutrino-2` (`model_mapping.json`, engine `inkling`, GGUF arch `inkling2`) |
| Base model | thinkingmachines Inkling-2-Mini (Apache-2.0) |
| Upstream weights | `FermionResearch/Neutrino-2` (`neutrino-2-server.weights`, 4,795,427,584 bytes) |
| Parameter count | 26.4B looped MoE — 128 experts, Top-8 routing |
| Architecture | 24 physical layers; the middle 12 loop 3× (48 layer visits); hybrid sliding/global attention with per-head short-convolution taps |
| Modality | text-only (no vision/audio parts) |
| Context | 131,072 runtime (base architecture max positions 1,048,576) |
| KV cache | `f16` / `q8` / `k8v4` (honored mapping in [IDENTITY.md](IDENTITY.md)) |
| Draft (speculative) | Eagle3 `eagle3_v2_nf4_g128_v2` (`FermionResearch/Neutrino-2-Draft`), 3 layers, restricted vocab of 32,826 tokens |
| License | Weights and converted GGUF derivatives: Fermion Community License 1.1 (must carry the license text and the "Powered by Neutrino, Fermion Research" attribution). MBufo distributes engine code only, without weights. |

## Weight formats

| Mode | GGUF declaration | Experts | Attention / output | File size |
| --- | --- | --- | --- | --- |
| Packed (default) | `neutrino2.packed_experts=true` + per-layer `ffn_*_exps.tb_*` + global `trellis_codebook` | trellis, ~1.34 bits/weight (rates 4–8) | Q8_0 | ~6.0 GB (6,001,596,832 B) |
| Dense (reference) | `neutrino2.packed_experts=false` | Q4_0 / Q8_0 | Q8_0 | ~15.6 GB (15,590,411,872 B) |
| Eagle3 draft | `neutrino2.draft_kind=eagle3_v2_nf4_g128_v2` | NF4 g128 (57 tensors) | — | ~245 MB (244,743,136 B; source `neutrino-2-draft-server.weights` SHA-256 `944a3108…810718`) |

Format is decided by tensor presence; the metadata declaration must agree,
mixed dense/packed layers are refused at load. The trellis codec lives in
[`src/core/quant/trellis_codec.hpp`](../../../src/core/quant/trellis_codec.hpp);
the routed-MoE kernels (slots / split-K / grouped / WMMA prefill) live in
[`src/core/compute/gemm/trellis_moe.hip`](../../../src/core/compute/gemm/trellis_moe.hip).
Packed mode keeps experts trellis-coded and runs attention/output through
the existing dense Q8_0 path.

## Model acquisition

The operator obtains the upstream weights and accepts their terms
independently. MBufo distributes engine code and binaries, without weights,
tokenizer payloads, or converted weights. Build, installation, and server
startup do not download this model.

## Convert to GGUF

Conversion needs the `fermion-research` wheel (tokenizer/constants source)
and llama.cpp's `gguf-py` on `PYTHONPATH`:

```sh
python tools/convert/neutrino2_to_gguf.py neutrino-2-server.weights --verify
python tools/convert/neutrino2_to_gguf.py neutrino-2-server.weights --mode dense  --out ~/.fermion/models/neutrino-2-dense.gguf
python tools/convert/neutrino2_to_gguf.py neutrino-2-server.weights --mode packed --out ~/.fermion/models/neutrino-2-packed.gguf
python tools/convert/neutrino2_to_gguf.py neutrino-2-server.weights --draft neutrino-2-draft-server.weights --out ~/.fermion/models/neutrino-2-draft.gguf
```

`--verify` checks every converted tensor against the source weights. The
dense GGUF is the correctness reference; the packed GGUF needs the trellis
kernel above.

## Serve

```sh
# Packed backbone + Eagle3 draft (draft beside the backbone is picked up
# automatically; target verifies every token, so output is unaffected)
mbufo serve llm \
  --model <models-dir>/neutrino-2/neutrino-2-packed.gguf \
  --speculative dspark --dspark-model <models-dir>/neutrino-2/neutrino-2-draft.gguf \
  -d 4 -c 32768 --kv-quant q8 -j 1 -p 18100 -i 127.0.0.1
```

Without a draft file the server runs the backbone alone (pure decode path);
the absence is reported in the audit output rather than silently falling
back to another draft kind. Unknown `draft_kind` values are refused at load.

## Measured performance

See [BENCHMARKS.md](BENCHMARKS.md). The numbers there come from a Windows
laptop APU (Krackan Point). Strix Halo results are welcome as an issue.

## Limitations

- Text-only: no vision/audio inputs (the base Inkling-2-Mini serves those).
- Packed mode runs attention/output in Q8_0; native NF dequantization of
  attention/output is a later phase.
- Windows HIP on Radeon 860M is experimental; the supported production
  target is Linux gfx1151 (Strix Halo).
- `--device fusion` (GPU and NPU together) needs XRT and NPU kernel files
  (`flm_i8_bf16*`) that MBufo does not distribute.
