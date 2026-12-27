# Hy4-Flash Quality & Verification

Verified on AMD Strix Halo (`gfx1151`, 120 GiB GTT unified memory, ROCm 7.2.4)
using `Hy4-flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf` (+ Engram shard 2
`F8_E4M3` on local NVMe) and `AngelSlim/Hy4-flash-DFly2-B6` (`model.safetensors`).

## Static Contract & Layering Gates

| Check | Result |
| --- | --- |
| `tools/ci/check-kv-codec.py --repo .` | **PASS** — `0 violation(s)` |
| `tools/ci/contract_audit.py --repo . --check` | **PASS** — `14/14` LLM engines, `B18=0`, `P0-1=0`, `P0-3=0`, `golden=14/14`, `ReasoningBudgetTags` overrides=`11` |
| Model layering (`src/models/hy4_flash/`) | **PASS** — `0` `src/cli/` or `<gufo/ext/text.hpp>` includes |
| Full `mbufo` HIP binary link | **PASS** — `mbufo` executable built cleanly |

## Numerical & Speculative Parity

- **DFly2-B6 greedy parity vs AR:** `256 / 256` exact token match across all
  draft caps (`cap = 1..5`).
- **Reasoning delimiter separation:** `<think:opensource>` / `</think:opensource>`
  is parsed cleanly into `reasoning_content` over `/v1/chat/completions`.
- **Tokenizer normalization:** Suffixed special tokens normalize cleanly to
  `:opensource` (`vocab = 120832`, `bos = 120000`, `eos = 120025`).

## Serving Gate Checks (Isolated Port)

- **Strict KV Rejection (`--kv-quant q8`):** Rejected with exit code `1`
  before allocating weights (`Engine does not support --kv-quant 'q8' (supported natively: f16; ...)`).
- **Default KV Resolution (unsupplied):** Logged `[kv-contract] hy_v4_flash: default kv mode 'k8v4' unsupported natively (f16); using declared fallback 'f16'`.
- **MoE Contract Load Log:** `[moe-contract] hy4_flash: 41 MoE layers, 512 experts top-16, kernels model-private, routed bytes/token 5.5933 GB`.
- **Cold Load & Warmup:** `load_completed elapsed_ms=15054` (`gpu_device_used_mib=103014 / 122880`), `gpu_warmup_completed elapsed_ms=212.6`.
- **`/health`:** `200 OK` (`{"status":"ok"}`).
- **`/v1/models`:** `200 OK` with `reasoning` contract (`support=native`, `can_disable=true`, `efforts=["high"]`, `default_effort="high"`, `supports_budget=true`).
- **`/v1/chat/completions`:** `200 OK` (`prompt_tps=145.3`, `decode_tps=19.7`, `plan=serial-fallback`, `reasoning_tokens=64`).
- **Clean Shutdown Memory Baseline:** `5.0 GiB` used / `119 GiB` available after stopping the server.
