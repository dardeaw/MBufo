# Flint v1.1

Text-only hybrid MoE model (`flint`, `39.8B` total / `~2.5B` active per token)
combining 2 dense layers and 47 sigmoid-routed MoE layers (256 routed experts,
top-6 + 1 shared expert), interleaved SWA-513/RoPE and Full/NoPE grouped-query
attention with learned per-head attention sinks, component prompt caching, and
optional **DFlash2** speculative decoding (`incoai/Flint-DFlash2-GGUF`).

Model code lives in [`src/models/flint`](../../../src/models/flint) and runner
integration lives in
[`src/cli/serve/runners/flint_runner.cpp`](../../../src/cli/serve/runners/flint_runner.cpp).

## Model Acquisition

| Artifact | Source | Size | Notes |
| --- | --- | ---: | --- |
| `Flint-v1.1-UD-Q4_K_XL.gguf` | `unsloth/flint-v1.1-GGUF` | 23.38 GiB | Recommended target weights (certified) |
| `Flint-DFlash2-Q4_K_M.gguf` | `incoai/Flint-DFlash2-GGUF` | 229 MB | Recommended DFlash2 drafter (packed Q4_K) |
| `Flint-DFlash2-Q8_0.gguf` | `incoai/Flint-DFlash2-GGUF` | 414 MB | Optional Q8_0 drafter (dequantized to F16 at load; slower) |

Place target and draft files under your local models directory (for example
`flint-v1.1/`).

## Architecture & Capabilities

- **Layers & Dimensions:** 49 layers (2 dense + 47 MoE), `hidden_size = 2048`,
  `vocab_size = 150144`, dense FFN intermediate `6144`, MoE routed expert FFN
  `512`, shared expert FFN `1024`.
- **MoE Routing:** 256 routed experts per MoE layer (`top-6` sigmoid routing)
  plus 1 shared expert (`shexp`).
- **Actual Quant Layout (`Flint-v1.1-UD-Q4_K_XL.gguf`):**
  - `attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_*_shexp`, dense layers
    0–1, `token_embd`, and `output`: `Q8_0`.
  - `ffn_gate_exps` / `ffn_up_exps`: `Q4_K` (46 layers) + `Q5_K` (1 layer).
  - `ffn_down_exps`: `Q5_K` (46 layers) + `Q6_K` (1 layer, converted to `Q8_0`
    at load).
  - `ffn_gate_inp` (router): `F32` (converted to `F16` at load).
- **Hybrid Attention:** 35 SWA-513/RoPE layers + 14 Full/NoPE GQA layers
  (`kv_dim = 512`, 4 KV heads × `head_dim = 128`) with learned per-head
  attention sinks.
- **Chat, Thinking & Tool Dialect:**
  - Role markers: `<|system|>`, `<|developer|>`, `<|user|>`, `<|assistant|>`,
    `<|observation|>`.
  - Reasoning tags: `<think>` / `</think>` (`ReasoningFamily::kFlint`).
  - Tool calls: native XML `<tool_call>...<arg_key>...</arg_key><arg_value>...</arg_value></tool_call>`
    constraint (`ToolFormat::kFlint`) and parser (`ParseFlintCalls`), verified
    across `k=4, 5, 7` and `verify_suite.py` (`9/9` tool ladder).
- **Vision:** Text-only; image requests are rejected cleanly with HTTP `400`.
- **Speculative Decoding (`--speculative dflash2`):**
  - Uses the shared `mbufo::models::glimmer::draft` DFlash2 implementation
    (5 layers, `block_size = 8`, `hidden = 2048`, `ffn = 6144`, `heads = 32`,
    `kv_heads = 8`, `head_dim = 128`, `sliding_window = 2048`,
    `rope_theta = 10000.0`, `selector_rank = 256`, `selector_top_k = 16`,
    `mask_token_id = 150019`, 0-based target tap layers `[5, 15, 26, 36, 46]`).
  - Multi-token verify uses unique-expert `Q4_K`/`Q5_K` kernels
    (`MoeVerifyQ4KQ5KUnique`), single-launch `F16AttentionSinkVerify128Kernel`
    for short/mid contexts, and coalesced 4-warp / 8 KB LDS
    `FlashSinkVerifySplitKernel128` for longer contexts (`n <= 8` share one K/V
    read).

## Launch Examples

Baseline (no drafter):

```bash
mbufo serve llm \
  -m /path/to/Flint-v1.1-UD-Q4_K_XL.gguf \
  -c 32768 \
  --sessions 2 \
  --kv-quant f16 \
  -i 127.0.0.1 -p 8741
```

With DFlash2 speculative decoding:

```bash
mbufo serve llm \
  -m /path/to/Flint-v1.1-UD-Q4_K_XL.gguf \
  -c 32768 \
  --sessions 2 \
  --kv-quant f16 \
  --speculative dflash2 \
  --dflash-model /path/to/Flint-DFlash2-Q4_K_M.gguf \
  --draft-tokens 7 \
  -i 127.0.0.1 -p 8741
```

## KV Cache Modes

All 5 KV modes are natively supported (`f16`, `q8`, `k8v4`, `k4v8`, `q4`).
Recommended modes for long-context recall are `f16`, `q8`, and `k8v4`; see
[QUALITY.md](QUALITY.md) for 4-bit unrotated Key behavior on NoPE layers.

## Declared MBufo Contracts & Feature Map

| Feature | Status | Notes |
| --- | --- | --- |
| `ContractDeclarations()` / `AttentionDeclaration()` | native | Verified by `tools/ci/contract_audit.py --check` (`15/15` LLM engines) |
| `KvSupport()` | native | `f16`, `q8`, `k8v4`, `k4v8`, `q4` (default fallback `k8v4`) |
| `MoeCapable` | declared | 47 MoE layers, 256 experts `top-6` + shared (`0.539886 GB/tok` routed) |
| Component Prompt Cache | native | `snapshot`, `prefix_reuse`, `fork` (`0.0%` tool-loop recompute across all 5 KV modes) |
| `ReasoningCapability` / `ReasoningBudgetTags()` | native | `ReasoningFamily::kFlint`, `<think>` / `</think>` |
| `SpeculativeSession` (DFlash2) | native | `--speculative dflash2 --dflash-model <path>` |
| `SupportsConstrainedSpeculative()` | wired | Falls back to single-token decode when `NeedsConstraintMask()` is active |
| Vision | unsupported | Text-only model (HTTP `400` on image payloads) |

## Status

Experimental. Core inference, OOP contract compliance, 5-mode KV cache,
component prompt caching, and DFlash2 speculative decoding are working and
verified on AMD Strix Halo (`gfx1151`). Measured throughput is recorded in
[BENCHMARKS.md](BENCHMARKS.md) and verification status / known gaps are tracked
in [QUALITY.md](QUALITY.md).
