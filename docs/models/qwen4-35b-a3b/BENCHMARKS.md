# Qwen4-35B-A3B benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory, HTTP, greedy unless noted,
thinking off. Targets: Unsloth `UD-Q4_K_XL` and `UD-Q4_K_M`; MTP sidecar
`mtp-Qwen4-35B-A3B-Q8_0.gguf`. **Every row below names its decode mode (AR =
speculative off, MTP = speculative on) and KV type; numbers from different
modes are never comparable.**

llama.cpp reference: `4066b9d40` (HIP, gfx1151, `-fa on`) with its `qwen4exp` support and `draft-mtp`.

## MXFP4_MOE (December 7, 2026, v0.45.9)

`Qwen4-35B-A3B-MXFP4_MOE.gguf` (`39.08 GiB`, `3.56 s` load, `--validate-prefill 128`: `finite=1`, `scalar_winner_rank=1`, `rmse=0.60`, `cosine=0.99`, `max_error=3.36`):

- **`mbufo bench` (`pp` / AR `tg128`, `v0.45.9`)**:
  - `pp2048`: **3,212.24 tok/s**
  - `pp4096`: **3,109.83 tok/s**
  - `pp8192`: **3,077.75 tok/s**
  - `pp32768`: **2,974.42 tok/s**
  - `tg128` (AR): **66.56 tok/s**
- **HTTP single-stream MTP (`:8741`, `mtp-Qwen4-35B-A3B-Q8_0.gguf`, `v0.45.9`)**:
  - `prose`: **85.6 tok/s**, `fibonacci`: **94.4 tok/s**, `json`: **83.3 tok/s**, `greedy_code`: **113.9 tok/s**, `repetitive`: **151.9 tok/s**.
- **Verification (`verify_suite.py` on `:8741` MTP, `v0.45.9`)**:
  - `tools_noop`: **3/3 PASS**; `tool_ladder` (`0..16K`): **12/12 PASS** (`cache=none 8/8`, `cache=ram 4/4`); `tool_loop` (`60K`): `multi_turn_loop` **PASS**, `sampled_stability` **5/5 PASS**.

## Prefill and decode, MBufo vs llama.cpp (December 5, Q4_K_M, F16 KV, HTTP)

MBufo (`feat/qwen4-pp-dflash2`, `--kv-quant f16`) against llama.cpp `4066b9d40`
(F16 KV), one server at a time on an idle GPU (production :8741 stopped; GPU
use 0% before each run). Driver: `tools/bench/http_pp_tg.py`. Each cell is the
median of 3 requests, each with a different slice of natural text (an English
corpus built from the repository docs) behind a unique id line, so no prompt
cache can hit. Raw `/v1/completions` text, greedy, `presence_penalty` 0,
exactly 128 tokens (`ignore_eos`), thinking off, context 70,656. Rates come
from each server's own `timings`; prompt sizes are the actual token counts.

**AR (speculative off)**

| Prompt tokens | MBufo pp | llama.cpp pp | MBufo tg | llama.cpp tg |
| ---: | ---: | ---: | ---: | ---: |
| ~2K | 3,090 | 1,088 | 62.0 | 40.6 |
| ~8K | 3,099 | 1,043 | 61.8 | 38.7 |
| ~32K | 2,981 | 851 | 61.6 | 34.8 |
| ~62K | 2,900 | 691 | 60.3 | 30.9 |

**MTP (speculative on, Q8_0 sidecar)**

| Prompt tokens | MBufo pp | llama.cpp pp | MBufo tg (range) | llama.cpp tg (range) | accepted / drafted, MBufo / llama.cpp |
| ---: | ---: | ---: | ---: | ---: | ---: |
| ~2K | 2,413 | 1,025 | 94.2 (73.9-100.1) | 62.3 (56.2-63.0) | 59% / 61% |
| ~8K | 2,346 | 984 | 139.2 (133.8-153.8) | 48.9 (48.1-52.3) | 91% / 47% |
| ~32K | 2,265 | 791 | 90.7 (88.7-93.5) | 40.3 (39.8-42.6) | 61% / 43% |
| ~62K | 2,220 | 631 | 127.4 (127.4-130.5) | 36.1 (35.3-36.4) | 90% / 46% |

Decode with MTP depends on how predictable the text is, so each repetition
differs; read the range. AR decode is stable to about 1%. Prefill medians of
the three repetitions agree within 1% in every cell. The prompt cache was
disabled on llama.cpp (`--cache-ram 0`, `--cache-reuse 0`) and never hit on
MBufo (`cache_n` 0). Artifacts: `artifacts/pp-tg-{mbufo,llama}-{ar,mtp}.json`.

## README tables (v0.45.4, F16 KV, DFlash2 on, context 262,144)

MBufo (`feat/qwen4-pp-dflash2`), `--kv-quant f16`, one session, thinking off,
DFlash2 sidecar (`Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`), cold prompts (same
driver as above, 2 repetitions from 2K to 250K). Decode scenarios:
`tools/bench/decode_scenarios.py --speculative dflash2`, chat endpoint with
server defaults, median of 3 after a warm-up.

| Context | Q4_K_XL pp | Q4_K_M pp |
| ---: | ---: | ---: |
| 2K | 3,050.8 | 3,074.0 |
| 8K | 3,082.4 | 3,066.7 |
| 32K | 2,949.8 | 2,936.6 |
| 64K | 2,848.3 | 2,847.3 |
| 128K | 2,734.6 | 2,732.4 |
| 250K | 2,598.2 | 2,598.9 |

| Scenario | Q4_K_XL tg | Q4_K_M tg |
| --- | ---: | ---: |
| Prose (temp 0.4) | 87.1 | 81.0 |
| Fibonacci (temp 0.4) | 102.5 | 105.0 |
| JSON constraints (temp 0) | 105.7 | 110.0 |
| Greedy code /128 (temp 0) | 116.8 | 103.8 |
| Repetitive /256 (temp 0) | 69.1 | 218.5 |

Note on `UD-Q4_K_XL` `Repetitive /256`: `decode_scenarios.py` runs with server
defaults (`presence_penalty` 1.5), under which `UD-Q4_K_XL` stops early at ~62
tokens (DFlash2 acceptance `0.486`, `69.1-69.6 tok/s`), whereas `UD-Q4_K_M`
emits the full 256 tokens (`0.989` acceptance, `218.5 tok/s`).

Artifacts: `artifacts/readme-prefill-*.json`, `artifacts/readme-decode-*.json`.
The 128K and 250K prompts wrap the 80K-word corpus, so their text repeats; only
their prefill rate is used.

## Against llama.cpp at the README's matched setting (speculative off)

MBufo at `--kv-quant q8` (blocked-Q8), llama.cpp at F16, prefill of a cold ~2K
prompt and decode at ~2K context, median of 3.

| Weights | Prefill MBufo / llama.cpp | Delta | Decode MBufo / llama.cpp | Delta |
| --- | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL | 2,999 / 1,064 | +182% | 61.0 / 41.0 | +49% |
| UD-Q4_K_M | 3,054 / 1,088 | +181% | 61.1 / 40.6 | +51% |

## Speculative decoding and request sampling

Before v0.45.4 MBufo speculated only when the request was greedy and unmodified.
Qwen's non-thinking defaults (`--think off`: temperature 0.7, top-p 0.8,
presence penalty 1.5) therefore decoded at AR speed even with the MTP sidecar
loaded (`draft_rounds` 0), including a greedy request that did not set
`presence_penalty: 0`. The tables above set it explicitly. The runner now
declares that its engine verifies drafts against the full sampler
(`SupportsConstrainedSpeculative`), so penalised and sampled requests speculate:
three prompts, chat endpoint, thinking off, `temperature 0` with presence
penalty 1.5: 35.5, 61.8, 63.7 tok/s in AR against 86.0, 63.8, 78.7 with MTP.
Greedy outputs of AR and MTP agree for the first lines and then diverge at a
near-tie (different batch shapes round differently); exact token equality is
not claimed.

## Multi-stream concurrency C1..C8 (December 6, UD-Q4_K_M, F16 KV, matched `prose` chat)

HTTP concurrency against `mbufo serve --sessions 8 --think off --kv-quant f16 -c 65536`
using the same `/v1/chat/completions` `prose` scenario as the single-stream table
(`temperature 0.4`, `128` tokens, unique `[id=...]` prefix so `cache_n = 0`).

| Concurrency | AR total / per-sess (`server_tg_avg`) | MTP total / per-sess (`server_tg_avg`) | DFlash2 total / per-sess (`server_tg_avg`) |
| ---: | ---: | ---: | ---: |
| C=1 | 62.2 / 62.2 (`64.9`) | 80.7 / 80.7 (`85.3`) | **85.4** / 85.4 (`90.4`) |
| C=2 | 87.2 / 43.6 (`46.8`) | **98.2** / 49.1 (`53.6`) | 82.9 / 41.5 (`50.4`) |
| C=4 | **130.8** / 32.7 (`37.0`) | 125.8 / 31.5 (`36.5`) | 87.1 / 21.8 (`26.5`) |
| C=6 | **154.9** / 25.8 (`30.2`) | 144.9 / 24.2 (`28.4`) | 86.7 / 14.4 (`18.1`) |
| C=8 | **169.0** / 21.1 (`25.4`) | 148.0 / 18.5 (`21.8`) | 89.6 / 11.2 (`13.1`) |

## TODO

- [ ] Q4_K_XL llama.cpp comparison beyond the 2K row; numerical parity (QUALITY.md).
- [ ] Code and repetition decode workloads per mode.
- [x] Concurrency (C1..C8) on `UD-Q4_K_M` (AR, Q8 KV).