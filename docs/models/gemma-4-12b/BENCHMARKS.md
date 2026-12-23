# Gemma 4 12B benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory. Text-only card for the
**Gemma 4 12B** GGUF on the dedicated Gemma4 engine (same engine family as
[Gemma 4 26B-A4B](../gemma-4-26b/BENCHMARKS.md)).

## Hardware & build

| Item | Value |
| --- | --- |
| Device | AMD Ryzen AI MAX+ 395 / Radeon 8060S (`gfx1151`) |
| Memory | 128 GiB unified |
| Engine | MBufo dedicated Gemma4 engine (HIP) |
| Weights | `gemma-4-12b-it-Q4_K_M.gguf` (7,121,861,440 bytes) |
| Invocation | `POST /admin/load` with `max_context=32768, session_count=1` |

## Measured (2026-12-23, prod port 8741, build `d5d7c1767`)

| Check | Result |
| --- | --- |
| Load (32K ctx, 1 session) | PASS, 16,833 ms, estimated resident 7,728 MiB |
| Tool call (forced, get_weather Paris) | PASS — `finish_reason=tool_calls`, arguments `{"city":"Paris"}` |
| Load (131072 ctx, 2 sessions) | **OOM**: full-length KV/staging allocation exhausts unified RAM; process killed and auto-restarted by systemd. Use 32K/1-session for this model. |
| Vision (image_url request) | **Unsupported in engine**: HTTP layer rejects `--mmproj` for `gemma4` (`inference_backend.cpp`: "Gemma4 HTTP models do not support --mmproj"); returns 400 `model does not support image input`. |

## Vision status / TODO

Gemma 4 12B is natively multimodal upstream, and `mmproj-F16.gguf`
(175,115,840 bytes, unsloth/gemma-4-12B-it-GGUF) has been fetched and stored
next to the weights locally and on NAS
(`/mnt/dardeaw-disk/AI_Model/gemma-4-12b/`). The MBufo Gemma4 engine has no
vision tower path yet (text artifact must not carry `v.`/`mm.` tensors,
`src/models/gemma4/weights.cpp`), so image input stays rejected until the
engine grows a projector/encoder path. The admin catalog must not badge
VISION for Gemma4 until then.

## TODO

- [ ] Prefill/decode tok/s ladder at 32K (pp/tg) vs llama.cpp.
- [ ] Tool ladder 0–24k (same suite as 26B card).
- [ ] Engine vision support (mmproj loader + encoder) — currently text-only.
