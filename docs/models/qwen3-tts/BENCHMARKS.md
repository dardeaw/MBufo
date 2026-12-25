# Qwen3-TTS 12Hz 1.7B benchmarks (NPU)

Active execution path is **XDNA2 NPU + CPU heterogeneous** (`mbufo serve tts` / `/v1/audio/speech`). Historical pre-fork GPU BF16 Nix measurements (2026-09-20, 64 frames `2.018–2.234 s`) are superseded and remain in Git history; see [QUALITY.md](QUALITY.md) for the independent PyTorch oracle checks.

FLM v1.0.16 does **not** ship a TTS model, so there is no FLM comparison baseline.

## `.55` Strix Halo (Linux, XDNA2, Phase 1–5, 2026-12-20)

First Linux NPU baseline: `qwen3-tts-1.7b-base`, **128 codec frames** (`10.67 s` audio), `build/linux-npu`:

| Metric | Cold | Warm | Notes |
| --- | ---: | ---: | --- |
| Total wall | 18.41 s | **15.47 s** | **RTF 1.45x** (lower is better) |
| `prompt + spk` | 1,077 ms | **9 ms** | Reference-audio FNV-1a cache hit |
| `generate` (talker + predictor) | 15,025 ms | **13,084 ms** | `run_layers 10,113 ms`, head+misc `2,971 ms` |
| `vocoder` | 2,302 ms | **2,369 ms** | CPU `PoolFor` |

## Windows (Krackan XDNA2, `:8741` `windows-hip` build, 2026-12-19–20)

`jfk.wav` voice-clone request (`SIZE = 215,084` bytes WAV), no `fused_layer/*.xclbin` synced yet:

| Stage | Before (`1T` / pre-`033196ce`) | After (`8T` `PoolFor` + RoPE hoist + cache) |
| --- | ---: | ---: |
| `prompt + spk` (cold / warm) | 5,457 ms / 41 ms | **2,161 ms / 41 ms** (**2.53x cold**) |
| `vocoder` (warm) | 4,508 ms | **2,750 ms** (**1.64x**) |
| Total (warm) | 47.27 s | **45.30 s** |

### Fused decode kernels installed (2026-12-24)

Same voice-clone request sent twice to a fresh server, seed 42, 64 codec frames
(5.12 s of audio). One run each.

| | v1.4.0 | Now |
| --- | ---: | ---: |
| First request | about 22.5 s | 22.4 s |
| Second request | did not finish before the client timeout | **12.0 s** |
| Vocoder, first / second request | about 3.1 s / not reached | 2.5 s / **1.6 s** |
| Private memory | about 15.6 GB | **11.8 GB** |

The second request failed because values left in the decode cache by the first one
reduced the precision of the next. Both requests now return byte-identical audio,
and Whisper transcribes it as the input text. Running the predictor's short prefills
(up to 4 rows) on the host in int8 then took the two requests to 15.2 s and **9.5 s**
with the same audio bytes. The vocoder no longer synthesizes the
reference audio; the remaining samples match the full decode to within 2e-7.

### Faster than real time (2026-12-25)

Ryzen AI (Krackan, `gfx1152`), warm voice clone with a cached reference voice.
RTF is request time over audio length; lower is better. Ranges cover the runner alone and requests through the server.

| Sentence | Audio | Request | RTF |
| --- | ---: | ---: | ---: |
| English, two sentences | 10.24 s | 8.5 s | **0.83** |
| English, one sentence, 8 runs | 3.5-4.7 s | 3.2-4.2 s | **0.85-0.93** |
| Chinese, six characters | 1.92 s | 2.0-2.1 s | 1.02-1.09 |

The same one-sentence request had an RTF of 1.34 before. A new reference voice adds
about 1.6 s once. Very short sentences stay near 1: the prompt and the last piece of
audio take about 0.6 s whatever the length.

- The vocoder's wide convolutions run on the NPU with several output steps per matrix
  row; the rest of it stays on one CPU thread while codes are generated. Its waveform
  matches the fp32 CPU decode to 38 dB SNR.
- Host threads wait 50 us before they sleep: starting a parallel region costs 1.7 us
  instead of 10.3 us, about 540 times per frame.
- The process opts out of Windows background power throttling. A server started from
  the tray has no window and ran at half speed (7.8 s instead of 3.3 s).
- The code predictor's input projection is int8 and sampling orders only the top k.

`qwen3-asr` transcribes nine of nine syntheses (eight seeds and
one greedy) as the input text.

## Correctness

| Check | Result |
| --- | --- |
| `.55` Base ICL synthesis | HTTP 200, valid 128-frame (10.67 s) WAV |
| Windows Base ICL synthesis | HTTP 200, playable WAV (`215,084 B` warm; smoke `161,324 B`) |
| Q8 vs FP32 head (Windows, sampled `seed=42`, `greedy:false`) | **Byte-identical WAV** (`hash 55fa1bd9`, `88,320` frames) |
| Q8 vs FP32 head (Windows, `greedy:true`) | Diverges (`105,600` vs `111,360` frames); per-row Q8 default, `MBUFO_TTS_FP32_HEAD=1` opt-out |
| Group-wise g128 head evaluation | Rejected for TTS (real-hidden MAE worse, sampled diverged across 2 runs); stays per-row Q8 |
| Pre-fork GPU BF16 reference (2026-09-21) | Talker prompt cos 1.0, Base speaker cos 0.999997; see [QUALITY.md](QUALITY.md) |

## Shared speech pipeline on Linux (`.55` Strix Halo, 2026-12-25)

Voice clone from `jfk.wav`, 51 codec frames, over HTTP: 3.1 s for the first request,
then **2.0 s for 4.1 s of speech** (RTF 0.48). Whisper transcribes it word for word.
