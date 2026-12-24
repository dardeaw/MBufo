# Qwen3-ASR 1.7B benchmarks (NPU)

Active execution path is **XDNA2 NPU + CPU heterogeneous** (`mbufo serve asr` / `/v1/audio/transcriptions`, Q8 `HostLmHead` enabled by default). Historical pre-fork GPU BF16 Nix measurements (2026-09-21, `985.67 ms` on 15.05 s audio) are superseded and remain in Git history; see [QUALITY.md](QUALITY.md) for the independent PyTorch oracle checks.

## `.55` Strix Halo (Linux, XDNA2, Phase 1–5, 2026-12-20)

Warm `jfk.wav` (11 s English clip, 26 output tokens), `build/linux-npu` (`2e3d41b7c` + Phase 1/3/VNNI patches):

| Metric | MBufo (Q8 `HostLmHead` + `PoolFor`) | FP32 head baseline | FLM v1.0.16 | Notes |
| --- | ---: | ---: | --- | --- |
| Total (warm) | **1,176 ms** | 1,449 ms | N/A (no Qwen3-ASR) | Earlier 1st-pass Q8 was `1,234 ms`; Whisper reference `1,170 ms` |
| Encoder | 216 ms | — | — | NPU |
| Prefill | 222 ms | — | — | NPU |
| Decode (26 tok) | 654 ms | — | — | — |
| LM head (26 tok) | **76 ms** (`2.92 ms/tok`) | 291 ms | — | **3.78x faster** vs FP32 head |
| RSS | **7,098 MiB** | 7,989 MiB | — | **−891 MiB** after releasing tied FP32 head weights |

## Windows (Krackan XDNA2, `:8741` `windows-hip` build, 2026-12-19–20)

Warm `jfk.wav` (11 s, 26 output tokens), no `fused_layer/*.xclbin` synced yet. (On 2026-12-24 another short clip took 1.57 s with v1.4.0 and 1.41 s now: second request, one run each, same text.)

| Run | Total (warm) | LM head (26 tok) | Notes |
| --- | ---: | ---: | --- |
| 1T baseline (no OpenMP) | 11,092 ms | 2,496 ms | Pre-`033196ce` |
| 8T `PoolFor` + Q8 head (`033196ce`) | **6,575 ms** | **222 ms** (`8.5 ms/tok`) | **1.69x total / 11.24x head**; FP32 head `575 ms` |
| Admin servable (`qwen3-asr-1.7b-npu`) | **12.84 s** (Q8) | — | FP32 `13.13 s`, OLD `HeadLogits` `14.21 s`; identical text |

## Correctness

| Check | Result |
| --- | --- |
| `.55` `jfk.wav` transcript (Q8 vs FP32 head) | Exact verbatim match |
| Windows `jfk.wav` transcript (Q8 / FP32 / OLD) | Exact verbatim match |
| Windows encoder NPU vs host-ref | Cosine **0.99969**; mel/embed/prompt IDs verified byte-exact vs Python |
| Pre-fork GPU BF16 reference (2026-09-21) | 49/49 greedy token IDs vs official PyTorch; see [QUALITY.md](QUALITY.md) |
