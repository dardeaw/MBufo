# Flint v1.1 Quality & Verification

Verified on AMD Strix Halo (`gfx1151`, 120 GiB unified GTT memory, ROCm 7.2.4)
with `Flint-v1.1-UD-Q4_K_XL.gguf` and `Flint-DFlash2-Q4_K_M.gguf` on an isolated
server port (`-c 32768 --sessions 2 --think off`).

## Static Contract & Documentation Gates

| Check | Result |
| --- | --- |
| `python tools/ci/contract_audit.py --check` | **PASS** (`behavioral=164`, `diagnostic=52`, `OOP runners=14, unregistered=0, violations=0`, `A1=15/15`, `A2=15/15`, `golden=15/15 (baseline_ok=13, exempt=2, unexempt_gap=0)`, `L0_adapters=11/11`, `snapshots=10/10`, `B15_exhaustive=True`) |
| `python -m unittest tests.tools.contract_audit_test -v` | **PASS** (`6/6 OK`) |
| `python tools/ci/check-kv-codec.py` | **PASS** (`0` violations, `55` grandfathered hits suppressed) |
| `python tools/ci/check-docs.py` | **PASS** |
| `tools/bench/verify_suite.py --suites semantic,tools_noop,tool_ladder --tool-lengths 0,2048,8192` | **PASS** (`semantic 3/3`, `tools_noop 3/3`, `tool_ladder 9/9`, RAM cache `6/6`, DFlash2 `k=7`, `ToolFormat::kFlint`) |

## 5-Mode KV Cache Verification Matrix (`spec=off`)

Verified via `python -m mbufo.verify --suites discovery,text,tools,cache,vision,admin --expect-vision off --max-tokens 1024 --max-recompute-ratio 0.25`:

| KV Mode | Score | `tool_loop_cache` | Notes |
| --- | --- | --- | --- |
| `f16` | 17/17 (16/17 on `1798392914` salt) | PASS (`0.0%` max recompute) | Clean cold/cached parity; see `<think>` digit recall note below |
| `k8v4` | 17/17 (16/17 on `1798393012` salt) | PASS (`0.0%` max recompute) | Default fallback |
| `q8` | 16/17 | PASS (`0.0%` max recompute) | `prefix_reuse` PASS (`0.0%` repeat, `0.3%` extend); `chat_stream_sampled` hit `finish=length` inside `<think>` |
| `k4v8` | 16/17 | PASS (`0.0%` max recompute) | `prefix_reuse` lost middle digits of 10-digit needle on unrotated 4-bit Key NoPE layers |
| `q4` | 16/17 | PASS (`0.0%` max recompute) | Same unrotated 4-bit Key needle-recall degradation as `k4v8` |

## DFlash2 Smoke Matrix (`Flint-DFlash2-Q4_K_M.gguf`)

| Config | Tools (`get_weather`) | EOS & Repeat Cache | Prefix Reuse (`4827165903`) |
| --- | --- | --- | --- |
| `f16`, `spec=off` | PASS (`finish=tool_calls`, 1 call, 57t) | PASS (`cached=11/11`) | PASS (`c2=4942`, `c3=4096`, `hit=True`, `finish=stop`) |
| `f16`, `dflash2 k=7` | PASS (`finish=tool_calls`, 1 call, 57t, `acc=20/161`) | PASS (`cached=11/11`) | PASS (`c2=4942`, `c3=4096`, `hit=True`, `finish=stop`) |
| `k8v4`, `dflash2 k=7` | PASS (`finish=tool_calls`, 1 call, 57t, `acc=23/140`) | PASS (`cached=11/11`) | PASS (`c2=4942`, `c3=4096`, `hit=True`, `finish=stop`) |

## Known Gaps & Caveats

1. **Literal `<think>` block with `--think off`:**
   - Although `FlintTextRunner::InitialOutputState` returns `kContent` when
     `reasoning_effort="off"` is requested, `FlintRenderPrompt` does not
     prefill an empty `<think></think>` block, so the model still emits literal
     `<think>...</think>` inside `content`.
2. **Unrotated 4-bit Key precision (`k4v8`, `q4`):**
   - Full-attention NoPE layers suffer digit loss on long-range 10-digit needle
     recall under unrotated 4-bit Keys. Prefer `f16`, `q8`, or `k8v4` for
     long-context factual retrieval.
3. **10-digit needle recall inside `<think>` (even in cold `f16`):**
   - Flint's tokenizer splits long integers into 2-digit chunks. Some specific
     salts (such as `1798392914`) are misread even on cold `f16` prefill with no
     cache (`1798 39 14`), while other salts (`4827165903`) pass 5/5 across
     cold, repeat, and branched cache reuse.
4. **DFlash2 acceptance variance:**
   - Speculative decode delivers strong gains on high-acceptance code and math
     (`72–83.6 tok/s` sustained, `155–210 tok/s` short code bursts), but can dip
     below `spec=off` (`60.5` vs `66.1 tok/s`) on prompts with low draft
     acceptance.
5. **Single-token tie-breaks under FP accumulation order:**
   - `n=1` (`MoeDecode*Fast`) and `n=4/8` (`MoeVerify*Unique`) accumulate in
     different FP orders, so near-tie logits may diverge occasionally on long
     greedy outputs.
6. **Dense Full-attention prefill scaling:**
   - Flint has 14 dense Full/NoPE attention layers (no sparse indexer), so
     long-context prefill scales quadratically. `FlashWmmaDbl32Kernel` raises
     attention throughput from `28.1` to `36.8 TFLOP/s` (66% of Strix Halo's
     `55.6 TFLOP/s` pure WMMA ceiling).

## Resolved Fixes (Verified Post-Fix)

- **DFlash2 pending-anchor `start_pos` off-by-one (`flint_runner.cpp`):**
  - Fixed `lane.start_pos = L - 1U` -> `L` (and `Rewind(L)` /
    `PrimeRows(verify_fused, commit_rows, L)`) so pending anchor tokens no
    longer overwrite row `L - 1`'s target features or shift draft RoPE by one
    position.
  - Acceptance jumped from 11-27% to 42-54% (`json`: `85.2 -> 124.7 tok/s`,
    `fib`: `64.1 -> 110.3 tok/s`, `serving_bench C1`: `91.4 -> 114.9 tok/s`,
    `avl_512`: `83.6 -> 116.3 tok/s`), matching published BF16 SGLang figures.
  - Verified `Q4_K_M` outperforms `Q8_0` at every scenario and confirmed
    `draft_taps_ = encoded - 1` (`[5, 15, 26, 36, 46]`).

- **True batched multi-stream decode (`ForwardBatch` + `BatchedDecodeCapable`):**
  - Replaced the serial `for` loop in `AdvanceBatchWithChunk()` with shared-weight
    batched decode across all concurrent lanes (`wqkv`, `wo`, `shexp`, `router`,
    dense 0–1, `lm_head`) plus `MoeVerifyQ4KQ5KUnique` routed expert union.
  - `C8` aggregate output rose from `71.9` to `192.7 tok/s` (DFlash2) and
    `63.7` to `187.6 tok/s` (plain); concurrent `C4` coherence returned 4/4
    exact answers.
- **Double-buffered `FlashWmmaDbl32Kernel` (`gfx1151`):**
  - Added `K=32` double-buffered WMMA prefill (`regs=190`, `spill=0`, 32
    waves/WGP) in `flash_wmma_gqa.hip.cpp` with host runtime `gfx1151` dispatch.
  - `64K` prefill `1,836 -> 2,026 tok/s`, `128K` `1,177 -> 1,353 tok/s`, `250K`
    `739 (246K) -> 827 tok/s (258K)`; `verify_suite.py` `9/9` PASS.

- **Native XML tool-call constraint (`ToolFormat::kFlint`):**
  - Replaced `ToolFormat::kJson` with native `<arg_key>/<arg_value>` XML
    constrained decoding in `json_constraint.{hpp,cpp}`, `chat_generation.cpp`
    (`ParseStructuredGeneration`), `flint_runner.cpp`, and `contract_audit.py`.
  - Verified `-0.0` logprobs across `k=4, 5, 7`, `verify_suite.py` `9/9` tool
    ladder pass, and end-to-end `opencode` CLI multi-file generation
    (`lru_ttl.py` + `test_lru_ttl.py`: zero XML delimiter leakage, self-verified
    `9/9` `unittest` pass in `0.206s`).
- **Concurrent `mixed-w1` / pending-token crash:**
  - Serialized `StepDecodeBatch` and guarded `TryStepMixed` in
    `text_generation_scheduler.cpp` when
    `multi_token_decode && !batched_multi_token_decode`, plus defensive
    `speculative_pending_` handling in `flint_runner.cpp`. Zero HTTP 500 errors
    under concurrent `C1-C8` load.
- **Coalesced `FlashSinkVerifySplitKernel128` attention:**
  - Added 4-warp / 8 KB LDS multi-token verify kernel (`n <= 8` share one K/V
    read), cutting ~13.4K round latency from `68.0` to `47.9 ms` (`41.1 tok/s`)
    and ~21.2K from `86.1` to `53.9 ms` (`42.8 tok/s`).
