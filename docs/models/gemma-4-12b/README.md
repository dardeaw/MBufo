# Gemma 4 12B

Dense 12B decoder on the dedicated Gemma4 engine (`src/models/gemma4/`),
with the encoder-free vision/audio projector and MTP speculative decoding.

## Support matrix

| Item | Status |
|---|---|
| `gemma-4-12b-it-Q4_K_M.gguf` (main weights) | supported |
| Vision | supported: `mmproj-F16.gguf` beside the model is picked up automatically (CLI and `/admin/load`); send OpenAI `image_url` parts. Verified on color/structure probes. |
| Audio | supported: the mmproj audio tower (gemma4ua) is picked up with the same companion file; send `input_audio` parts. Verified by transcription probe. |
| Tools | supported (native `<|tool_call>` format, streamed and buffered) |
| MTP | supported and on by default when `MTP/mtp-gemma-4-12b-it.gguf` sits beside the model (or pass `draft_model_path`); speculative decoding engages automatically |
| Reasoning | thought channel (`<|channel>thought`) is split into `reasoning_content` on every surface (chat stream/buffered, structured tool generation, legacy completions) |

See [BENCHMARKS.md](BENCHMARKS.md) for measured throughput.
