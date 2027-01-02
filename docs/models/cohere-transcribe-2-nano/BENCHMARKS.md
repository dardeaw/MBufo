# Cohere Transcribe 2 Nano benchmarks (NPU + CPU)

`/v1/audio/transcriptions`, English, model loaded, median.

| Strix Halo | MBufo | FLM v1.0.16 | vs FLM |
| --- | ---: | ---: | ---: |
| 10 s of speech | **84 ms** | 208 ms | 2.48x |
| 26 s of speech | **155 ms** | 347 ms | 2.24x |
| 85 s of speech | **342 ms** | 675 ms | 1.97x |
| 300 s of speech | **1.08 s** | 2.30 s | 2.13x |

Both servers stayed loaded and took turns on the same file. The GPU was idle.

Windows: not measured.

## Correctness

Pass: 27 of 28 clips in 14 languages match the publisher's transcripts exactly, FLM matches 25. See [QUALITY.md](QUALITY.md).
