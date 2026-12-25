# Qwen3.5-2B / 4B benchmarks (NPU primary + GPU HIP note)

Primary vision/multimodal serving path is **XDNA2 NPU + CPU heterogeneous** (`/v1/vision`, fused `FusedDecodeLayerOp` + `FusedGdnDecodeLayerOp` + CPU `HostLmHead` AVX-512 VNNI — `Q8` default, `Q4` `G=64` via `MBUFO_NPU_Q4_HEAD=1`).

## Strix Halo (Linux, XDNA2, 2026-12-20 Late Update)

### Decode: `HostLmHeadQ4` (`MBUFO_NPU_Q4_HEAD=1`) vs `Q8` vs `FLM v1.0.16`

Clean unique-port A/B (`chart_00.png`, `prompt=235`, `completion=256`, `[vision-prof]` `decode` = 255 steps):

| Model | Head | Decode (255 steps) | `ms/tok` | **TRUE Decode (tok/s)** | Head (`ms/tok`) | Wall (`235+256` / `218+256`) | vs **`FLM v1.0.16`** TG |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`qwen3.5-4b-npu`** | Q8 VNNI | 15,467 ms | 60.65 | 16.49 tok/s | 5.60 ms | 19,977.6 ms | `17.24` (−4.4%) |
| **`qwen3.5-4b-npu`** | **Q4 VNNI (`G=64` + `npu_host_bf16.hpp`)** | **14,665 ms** | **57.51** | **17.39 tok/s** | **3.05 ms** | **19,067.0 ms** | **BEATS FLM (`17.24`, +0.87%)** |
| **`qwen3.5-4b-opus-distilled-npu`** | **Q4 VNNI (`G=64`)** | 9,127 ms (159 steps) | **57.40** | **17.42 tok/s** | ~3.0 ms | 13,542.2 ms (`218+160`) | **BEATS FLM (`17.24`, +1.04%)** |
| **`qwen3.5-2b-npu`** | Q8 VNNI | 7,020 ms | 27.53 | 36.32 tok/s | 4.48 ms | 11,115.2 ms | `28.36` (+28.1%) |
| **`qwen3.5-2b-npu`** | **Q4 VNNI (`G=64` + `npu_host_bf16.hpp`)** | **6,419 ms** | **25.17** | **39.73 tok/s** | **2.42 ms** | **10,367.0 ms** | **+40.1% vs FLM (`28.36`)** |

### Prefill (after AVX-512 BF16 `prep` / `accumulate` in `npu_quant_gemm.cpp`)

| Model | `pt=235` PP | `pt=496` PP (prior Q8/non-SIMD-qgemm) | **`FLM v1.0.16` PP (`pt=460`)** |
| --- | ---: | ---: | ---: |
| `qwen3.5-2b-npu` | **244 ms** (down from 251 ms; linear `214→203 ms`) | **473 ms (1,048.6 tok/s)** | 944.7 tok/s (**+11.0%**) |
| `qwen3.5-4b-npu` | **597 ms** (down from 619 ms; linear `523→508 ms`) | **1,195 ms (415.1 tok/s)** | 686.6 tok/s |

### Additional Strix Halo Results
- **`HostLmHeadQ4` Zen 5 microbench** (`248,320 × 2,560`, 16T): `G=64` (bf16 scales) **`2.61 ms` (`129.4 GB/s`, `cos=0.994041`)**, per-row `2.36 ms` (`135.1 GB/s`, `cos=0.987123`), vs Q8 VNNI `5.43 ms` / `fp32cvt_4acc` `6.09 ms`.
- **LM Head reshuffle (Phase 5)**: CPU Q8 VNNI beat `NpuLmHeadOp` (`35.85` vs `29.71 tok/s` on 2B) and eliminated `4B` req-2 `ERT_CMD_CHAIN` crash; CPU Q4 VNNI pushed 4B past FLM `17.24 tok/s`.
- **`4B` / `2B gdn_1d` (`1-dispatch`) root cause fixed in design**: Both `qwen3.5-2b-npu` and `qwen3.5-4b-npu` reproduced the exact hang at `L2` (`ert state 8`, `fence=4`) on Windows even with `MBUFO_NPU_NO_DEFER_SYNC=1` (and Strix Halo timed out at `45 s` under watchdog protection). Inspecting `qwen35_2b_gdn_1d_txn_gen.hpp` revealed zero `MM2S` `txn_append_sync` tokens for `col=4`/`col=5` because `ih.fill`, `cwh.fill`, and `sih[pr].fill` in `gdn_1d_design.py` omitted `wait=True`. Added `wait=True` to all 4 `MM2S` fills in `gdn_1d_design.py`; **`MBUFO_NPU_GDN_1DISP` stays OFF** until Strix Halo re-exports `qwen35_{2b,4b}_gdn_1d.xclbin` after reboot.
- **`MBUFO_NPU_Q4_HEAD=1` greedy parity decision (Windows Krackan, `chart.png`, 256 tok)**:
  - `qwen3.5-2b-npu`: FP32 `44,580 ms` / Q8 `23,591 ms` / Q4 **`22,067 ms`** (**1.07x vs Q8, 2.02x vs FP32**) — all PASS (`A: 28, C: 15, B: 83`).
  - `qwen3.5-4b-npu`: Q8 `55,402 ms` / Q4 **`53,066 ms`** (**1.04x vs Q8**) — all PASS (`A: 28, B: 83, C: 15`).
  - Exact token-for-token parity is `False` across **all** pairs (`q8==fp32`, `q4==fp32`, `q4==q8` on minor phrasing synonyms such as `"extract"` vs `"identify"`). **Policy**: keep **`Q8` as default** (higher logit cosine) and **`MBUFO_NPU_Q4_HEAD=1` as the supported fast-mode flag** (beats FLM v1.0.16 on both 2B and 4B).
- **4B wide GEMM trace**: all 128 prefill GEMMs hit `q8_1024x1024_m256` (`blks256=0`, no tail bug).

## Windows (Krackan XDNA2, `:8741` `windows-hip` build, 2026-12-20)

After syncing **64 files (`9.45 MiB`)** of `fused_layer/*.xclbin` to `C:\mnt\nvme-data\mbufo-models\npu-kernels\quant_gemm\fused_layer` and persisting User env var `MBUFO_NPU_KERNELS_DIR=C:\mnt\nvme-data\mbufo-models\npu-kernels\quant_gemm` (**6-BO PASS with `MBUFO_NPU_REQUIRE_FUSED=1`!**):

| Model | Before (non-fused fallback) | **After (`fused_layer` 6-BO, warm)** | Speedup | Chart output |
| --- | ---: | ---: | ---: | --- |
| **`qwen3.5-2b-npu`** | 200 tok in `90.4 s` | **`216+128` tok in `9.69 s`** (req 1 decode `63 tok / 3,403 ms` = **`18.5 tok/s`**) | **~9–10x** | PASS (`A: 28, C: 15, B: 83`) |
| **`qwen3.5-4b-npu`** | `7.8 s` PP + `0.65–0.70 s/tok` (~`91–97 s` for 128 tok) | **`216+128` tok in `21.14 s`** | **~4.5x total** | PASS (`A: 28, C: 15`) |

## GPU (HIP) GGUF Path Reference (Strix Halo, 2026-12-16)

From `docs/baselines/post-v0.49.0/perf-2026-12-16.md` (`Qwen3.5-4B-Q4_K_M.gguf`, greedy):

| Metric | MBufo HIP | llama.cpp | Speedup |
| --- | ---: | ---: | ---: |
| `pp512` | **2,715 tok/s** | 1,832 tok/s | **1.48x** |
| `tg128` | **61.5 tok/s** | 60.4 tok/s | 1.02x |

## Correctness

| Check | Result |
| --- | --- |
| Strix Halo `chart_00.png` (`4B`/`2B`, Q8 & Q4 head) | PASS — reads title「各組得分」and labels/values (`戊 28, 甲 10, 乙 83, 丙 75`) |
| Windows `fused_layer` 6-BO `chart.png` (`2B` & `4B`) | PASS (`A: 28, C: 15, B: 83`) with `MBUFO_NPU_REQUIRE_FUSED=1` |
| `qwen3.5-4b-opus-distilled-npu` chart smoke | PASS (reads 28/83/10/75 in reasoning trace); token parity vs GPU GGUF not gated |
| Harness cosine (fused vs fallback, DSH baseline) | Prefill **1.0000**; attn-only step0 `0.9970` → step3 `0.9863`; full fused step0 `0.9856` → final `0.9051` (Q4NX vs Q8+BF16 drift) |
| Q4NX numpy sim vs device | Cosine **0.99994** |
| `qwen3.5-4b-npu` multi-request stability (Strix Halo) | PASS — zero `ERT_CMD_CHAIN` crash with CPU `HostLmHead` (Q8 or Q4) |

## Concurrent cold prefill (multi-prompt prefill), 2026-12-21

Tried wiring TextModelRunner::PrefillChunks to QwenGpuExecutor::ForwardPromptBatchMulti (layer-synchronous, one unified attention launch; the GEMMs are NOT fused across sessions). Qwen3.5-4B Q4_K_M, F16 KV, 4 sessions, max_tokens=1, unique cold prompts, quiet machine:
| clients x prompt | tok/s over all prompt tokens, single path | with PrefillChunks (2-3 lanes joined, traced) |
|---|---|---|
| 1 x ~1000-1350 tokens | 2392-2406 | - |
| 4 x ~1000-1200 tokens | 2356-2418 | 2349-2451 |
| 4 x ~250 tokens | 1548-1618 | 1392-1428 |
No gain (slightly worse on short prompts). Prefill at this size is compute-bound (~2400 tok/s on 4B), one prompt already fills the GEMMs, and the existing multi path shares only attention launches. Not shipped. A real gain would need the projections/FFN GEMMs of several sessions fused into one pass, which only pays for short prompts. Glimmer gained because its old short-prompt path was a 12-pass grouped GEMV.


## Concurrent cold prefill wired (PrefillChunks), 2026-12-21

QwenTextRunner::PrefillChunks runs lanes with a full-size chunk (>= 512 rows, F16 KV) in one ForwardPromptBatchMulti pass (trace: MBUFO_MIXED_TRACE prints `[qwen-multiprefill] lanes=N rows=M`; 3 lanes joined in the 4-client run). Smaller chunks stay serial because the merged pass measured slower there (4 x ~250 tokens: 1392-1428 merged vs 1548-1618 serial). The GEMMs are still per session, so this is parity, not a speedup; the point is that the interface is wired for a later cross-session GEMM stack.
Qwen3.5-4B Q4_K_M, --kv-quant f16, 4 sessions, cold unique prompts, max_tokens=1, tok/s over prompt tokens:
| case | single | 4 clients |
|---|---|---|
| ~900-1300 tokens each | 2203-2348 | 2310-2440 |
| ~250 tokens each (serial path) | - | 1615-1681 |
Greedy output of 4 distinct ~700-token prompts run concurrently equals one by one (4/4). PrefillMany now also lets runners without in-pass checkpoints join when a chunk ends at a capture frontier (captures run after the step as in Prefill).

## Against FLM v1.0.16 at defaults (Strix Halo, 2026-12-25)

Same requests to both servers, in the order MBufo, FLM, MBufo; temperature 1.0,
top-p 0.95, top-k 20. Median of three; every request has a new 640 x 480 image.

| | MBufo 2B | FLM 2B | MBufo 4B | FLM 4B |
| --- | ---: | ---: | ---: | ---: |
| First token, image and question | **0.54–0.55 s** | 1.04 s | **1.03–1.05 s** | 1.24 s |
| First token, image and 40 more tokens | **0.63–0.64 s** | 1.06 s | 1.27–1.29 s | 1.27 s |
| First token, image and 340 more tokens | **0.89–0.90 s** | 1.31 s | 1.98–2.00 s | **1.57 s** |
| Output, tok/s | **36.1** | 28.1 | 15.6–16.2 | **17.2** |
| 4 clients, total tok/s | **67–68** | 22.8 | **19.2–19.3** | 15.6 |

The 4B is behind FLM for one client: its output is 6–9% slower and long text takes
longer to read. With this sampling FLM 2B did not return the right invoice number for
any of the three images; MBufo read all of them.
