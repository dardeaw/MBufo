# Flint v1.1 Benchmarks

Measured on AMD Strix Halo (`gfx1151`, 120 GiB unified GTT memory, ROCm 7.2.4)
with `Flint-v1.1-UD-Q4_K_XL.gguf` (23.38 GiB) and optional
`Flint-DFlash2-Q4_K_M.gguf` (229 MB), `-c 32768`, `--sessions 2`, `--think off`,
no profiler instrumentation.

## Hardware Ceiling & Load Time

- **Measured DRAM bandwidth ceiling:** `237.5 GB/s` (`lm_head` 326 MB achieves
  `236.8 GB/s`).
- **Active decode weight bytes/token (`UD-Q4_K_XL`):** `~2.296 GB`, placing the
  theoretical single-token AR decode floor at `~9.7 ms/tok` (`~102 tok/s` with
  zero KV or launch overhead).
- **Cold server load:** `2.0 s` (`spec=off`), `2.5 s` (with
  `Flint-DFlash2-Q4_K_M.gguf`; `Q4_K_M` stays packed at 229 MB vs `Q8_0`
  dequantizing to F16 at ~800 MB).

## Baseline (`spec=off`) Across KV Modes

Measured via `tools.mbufo.verify` follow-up benchmark (~3,200 words / ~6K prompt
tokens, `max_tokens = 256`, `temperature = 0`):

| KV Mode | 6K Prefill | 6K Decode | Notes |
| --- | ---: | ---: | --- |
| `f16` | 3,534–3,679 tok/s | 58.3–59.3 tok/s | `n=2048` single chunk reaches 3,840–3,916 tok/s |
| `k8v4` | 3,382–3,387 tok/s | 50.0–51.8 tok/s | Default fallback |
| `k4v8` | — | 53.6 tok/s | Decode from verify run |
| `q4` | — | 54.3 tok/s | Decode from verify run |

Short-prompt baseline (`math512` / `code512`, `f16`, `max_tokens = 512`):
`66.0–66.9 tok/s` (`~15.1 ms/tok`).

## DFlash2 Speculative Decoding (`Flint-DFlash2-Q4_K_M.gguf`, `f16`)

| Scenario | Config | Decode | Acceptance | Notes |
| --- | --- | ---: | ---: | --- |
| `quicksort` (32t burst) | `k=7` | **155.2 tok/s** | 25 / 36 (69.4%) | Single 7/7 round reaches `210 tok/s` |
| `avl_1024` (1024t) | `spec=off` | 65.3 tok/s | — | Reference (`15.3 ms/tok`) |
| `avl_1024` (1024t) | `k=3` | **79.7 tok/s** | 590 / 1,297 (45.5%) | `2.36` emit/round, `29.7 ms/round` |
| `avl_1024` (1024t) | `k=7` | **83.6 tok/s** | 700 / 2,252 (31.1%) | `3.17` emit/round, `37.9 ms/round` |
| `math_512` (512t) | `spec=off` | 66.0 tok/s | — | Reference |
| `math_512` (512t) | `k=3` | 66.5 tok/s | — | `30.4 ms/round` |
| `math_512` (512t) | `k=4` | **72.2 tok/s** | 291 / 875 (33.3%) | `2.33` emit/round, `32.2 ms/round` |
| `math_512` (512t) | `k=7` | **74.8 tok/s** | 330 / 1,260 (26.2%) | Smoke run |
| `code_512` (512t) | `spec=off` | 66.1 tok/s | — | Reference |
| `code_512` (512t) | `k=4` | 62.7 tok/s | 256 / 1,016 (25.2%) | Low acceptance falls below AR baseline |
| `code_512` (512t) | `k=7` | 60.5 tok/s | 284 / 1,583 (17.9%) | Smoke run (`k8v4`: `47.9 tok/s`, 275 / 1,637) |

### Per-Stage Verify Profile (`n = 8`, `Q4_K_M`)

| Stage | Latency / round | Notes |
| --- | ---: | --- |
| Draft (`Q4_K_M`, 5L) | 3.71–3.82 ms | Down from `10.4 ms` on `Q8_0` |
| Target verify (`n=8`) | 31.2–32.8 ms | `moe=15.99–17.26`, `qkv=3.20`, `shexp=2.85`, `wo=2.53`, `rtr=1.62`, `lm=1.45`, `attn=0.88–1.36 ms` |
| Commit / prime | 0.38–0.41 ms | Down from `1.23 ms` |

## Upstream Reference (Not Directly Comparable)

Published `incoai/Flint-DFlash2` SGLang BF16 (`block_size = 8`, 4096 tokens)
mean acceptance lengths: GSM8K `4.23`, MATH-500 `4.28`, HumanEval `4.53`,
MBPP `4.33`, MT-Bench `3.49`.
