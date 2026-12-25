# Whisper-V3-Turbo benchmarks (NPU)

Native in-process **XDNA2 NPU + CPU heterogeneous** (`mbufo serve whisper`, decoupled from FLM sidecar in `34f65530`; zero `flm` process).

Optimizations applied (2026-12-20, `.55` Strix Halo):
1. Native **`d=64, h=20, p=1536`** bidirectional FlashAttention (`flash_d64_h20_p1536`, exported via `FLASH_D=64 e16_flash_mha_export.py`; fixed `e16` filename bug) — eliminates `d=64 → d=128` padding.
2. **AVX-512 BF16** (`_mm512_cvtne2ps_pbh`) + single `PoolFor` wave in `npu_flash_attention.cpp` (`pack 37.7 → 9.6 ms`, `unpack 19.0 → 6.5 ms`).
3. **AVX-512 BF16** `prep` / `accumulate` + tail-only `memset` in `npu_quant_gemm.cpp`.
4. **Fused `Q/K/V` GEMM** (`3840 × 1280`) + **zero-copy `src_row_stride`** straight into `FlashAttentionD64` (eliminates 64 dispatches, 64 `h` repacks, and 736 MB `qkv` split copy).
5. Fused `ResidLayerNorm` (float) + `PoolFor` in `WhisperDecoder::SetEncoder()`.
6. **`Q8Mat` AVX-512 VNNI `dpbusd`** in CPU decoder layers (`MBUFO_WHISPER_DEC_BF16=1` opt-out) + **`HostLmHead::Argmax(h, 50258)` VNNI** (`decode 105 → 80–85 ms`).

## `.55` Strix Halo (Linux, XDNA2, 2026-12-20 Same-Session vs `FLM v1.0.16`)

`jfk.wav` (11 s English clip, 26 output tokens):

| Metric | MBufo (before) | **MBufo (after)** | **`FLM v1.0.16`** (same session) | Verdict |
| --- | ---: | ---: | ---: | --- |
| **Cold total** | 12.26 s (incl. pack) | **1,141 ms** | **2,207 ms** | **MBufo 1.93x faster cold** |
| **Warm total** | 1,461 ms | **1,128–1,138 ms** | **1,119–1,131 ms** | **−333 ms (−22.8%), virtual tie (+9 ms)** |
| Encoder total | 1,286 ms | **982–988 ms** | — | `conv 11`, `gemm 717–724` (`npu 586`, `host 131–138`), `attention 217–218` (`d64+BF16`), `ln 14–15`, `gelu 7` |
| `cross-kv setup` | 51 ms | **36–47 ms** | — | `PoolFor` split |
| Decode (26 tok) | 106 ms | **80–85 ms** | — | `Q8Mat` + `Argmax(50258)` VNNI |

### Remaining Gap Analysis
- **`gemm` (`724 ms`: `npu 586 ms`, `host 138 ms`)** is now 64% of total latency (`M=1500` runs `q8_1024x1024_m256`; `MBUFO_WHISPER_ENC_Q4=1` measured identical at `852 ms` vs Q8 `841 ms` because both are compute-bound inside the same block loop).
- Going decisively below `1,000 ms` requires a **device-resident fused encoder block** eliminating `138 ms` host `qgemm` overhead and 64× `qgemm ↔ flash` xclbin switches.

## Windows (Krackan XDNA2, `:8741` `windows-hip` build, 2026-12-19–21)

Warm `jfk.wav` (11 s clip):

| Run | Total (warm) | Encoder breakdown | Notes |
| --- | ---: | --- | --- |
| 1T baseline (no OpenMP) | 4,519 ms | — | Pre-`033196ce` |
| 8T `PoolFor` + OMP fix (`033196ce`) | 3,560 ms | `ln 309→52 ms`, `gelu 143→32 ms`, `att_call 664→422 ms` | 1.27x total; FLM Windows ref `1,664 ms` |
| Admin sidecar (`mbufo.exe serve whisper`) | 5,416–5,662 ms (pre-`033196ce`) | — | Verified zero `flm.exe` process |
| **`:8741` `smoke.ps1` (new wave, 2026-12-21)** | **3,719 ms** (median of 3) | — | Live `:8741` proxy check, PASS |
| **`serve whisper` direct (`d=64` + QKV + `Q8Mat`, 2026-12-21)** | **2,498 ms** internal (**2,557 ms** wall) | `enc 2,264` (`conv 29`, `gemm 1,869 [npu 1,554, host 314]`, `attn 254 [prep 0, call 254, post 0]`, `ln 39`, `gelu 30`), `cross-kv 63`, `dec 136` | **−1,062 ms (−29.8%)** vs `3,560 ms`; **1.81x** vs 1T |

## Correctness

| Check | Result |
| --- | --- |
| `.55` `jfk.wav` (all stages: Q8, Q4, `d64`, fused `QKV`, `Q8Mat`, VNNI `Argmax(50258)`) | Exact verbatim match: `"And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."` |
| `.55` vs `FLM v1.0.16` transcript | Identical |
| Windows `jfk.wav` (1T vs 8T) | Exact verbatim match; zero `flm.exe` process |

## Against FLM v1.0.16 (`.55` Strix Halo, 2026-12-25)

`jfk.wav`, over HTTP, median of five after the first request.

| | MBufo | FLM |
| --- | ---: | ---: |
| First request | **1,117 ms** | 2,294 ms |
| Later requests | **1,114–1,123 ms** | 1,169 ms |
