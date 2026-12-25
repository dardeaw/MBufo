# Z-Image-Turbo benchmarks (NPU)

Execution path: **XDNA2 NPU** DiT, text encoder and VAE convolutions; the VAE's
norms and attention run on the CPU. FLM v1.0.16 comparison: **N/A**.

## `.55` Strix Halo (Linux, XDNA2, Phase 4–5, 2026-12-20)

`512×512`, `4` steps, `seed=42` — **CPU VAE vs NPU VAE A/B**:

| VAE placement | VAE time | Warm total | Verdict |
| --- | ---: | ---: | --- |
| **CPU VAE (`PoolFor`)** | **2,472.8 ms** | **34.99 s** | **Winner (1.97x faster VAE)** |
| NPU VAE | 4,859.7 ms | 36.47 s | Rejected |

## Windows (Krackan XDNA2)

22 GB RAM, `seed=42`, `9` steps, 2026-12-24:

| Build | Output | Request | Prompt | Denoise | VAE | Total |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| v1.4.0 | `512×512` | First | — | — | — | Failed at step 0 (`0xc01e0200`) |
| Current | `512×512` | First, incl. weight packing | 19.0 s | 104.8 s | 6.9 s | 130.9 s |
| Current | `512×512` | Second, new prompt | 19.6 s | 58.8 s | 6.4 s | **85.1 s** |
| Current | `768×512` | First, 40+ word prompt | 19.1 s | 147.6 s | 9.4 s | 176.3 s |

The text encoder is released before denoising on this host, so every new prompt
costs about 19 s. Over 1536 tokens, attention uses the 4608 kernel (about 96 ms
per call instead of 22 ms). Speed on Linux has not been re-measured.

## VAE on the NPU (Krackan XDNA2, 2026-12-25)

Each matrix row now computes a patch of output pixels, so the 1024 x 1024
kernels run full. Decode time of the VAE alone:

| Output | Host fp32 | **NPU (default)** |
| --- | ---: | ---: |
| `256×384` | 2.23 s | **0.84 s** |

Images match the host decode at 51.3 dB (`512×512`) and 51.8 dB (`256×384`) PSNR.
The first decode after loading also packs the weights (about 0.6 s); the server's
warm-up does that. The `.55` table above compares the former one-pixel-per-row
NPU path; the new one has not been measured on Linux.

## Default steps and size (2026-12-25)

The NPU defaults are `512×512` and 5 steps, with the text encoder in Q4. Same Windows
host, `seed=42`, prompt already encoded, two prompts (portrait with a sign, night market):

| Steps | Total | Against 9 steps |
| ---: | ---: | --- |
| 7 | 55.0 / 56.4 s | Same quality |
| 6 | 47.9 / 52.0 s | Same quality |
| **5** | **41.2 / 41.9 s** | **Same quality, small background details differ** |
| 4 | 34.4 / 33.6 s | Faint grid in fine texture |
| 3 | 27.8 / 26.8 s | Visible grid |
| 2 | 21.0 / 20.0 s | Clearly degraded |

Peak working set was 10.0 GB at `512×512`. On hosts with enough memory the encoder
stays loaded between prompts; here it alternates with the DiT.

## Correctness

| Check | Result |
| --- | --- |
| `.55` `512×512`, 4 steps, `seed=42` PNG generation | PASS |
| Windows HTTP smoke | PASS |
| Captions over 32 tokens and non-square output | Fixed 2026-12-24; earlier builds overran a buffer and used wrong position ids |

## Linux re-measured (`.55` Strix Halo, 2026-12-25)

`512×512`, default steps, one request over HTTP: **20.0 s** (34.99 s with 4 steps on 2026-12-20).
