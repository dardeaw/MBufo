# Whisper-V3-Turbo benchmarks (NPU + CPU)

`mbufo serve whisper`, `jfk.wav` (11 s of English speech), over HTTP.

| Strix Halo | MBufo | FLM v1.0.16 | vs FLM |
| --- | ---: | ---: | ---: |
| First request | **1,117 ms** | 2,294 ms | 2.05x |
| Later requests | **1,114–1,123 ms** | 1,169 ms | 1.04x |

| Windows (Krackan) | MBufo |
| --- | ---: |
| Later requests | 2.6 s |

## Correctness

Pass: the transcript is verbatim on both platforms.
