# MMQ Fork Audit (B-3 / B17)

This document records the 4-way SHA-256 comparison across the vendor-derived
`mmq/` directories in this repository:

- `src/models/deepseek41flash/kernels/rocm/mmq/` (17 files)
- `src/models/deepseek_v4_flash/kernels/rocm/mmq/` (23 files)
- `src/models/hy4_flash/kernels/rocm/mmq/` (19 files)
- `src/models/qwen38_flash_next/kernels/rocm/mmq/` (23 files)

## Findings

Normalized line-ending SHA-256 comparison across all 45 distinct relative paths:

| Category | Count | Details |
| --- | ---: | --- |
| Byte-identical across 2+ dirs | 0 | Zero files share an identical hash across all copies |
| Diverged across 2+ dirs | 16 | `VENDOR.md`, `common.hip.hpp`, `ggml-common.h`, `ggml-hip.h`, `ggml-impl.h`, `ggml.h`, `mma.hip.hpp`, `mmid.hip.cpp`, `mmq.hip.hpp`, `mmvq.hip.cpp`, `mmvq.hip.hpp`, `quantize.hip.cpp`, `quantize.hip.hpp`, `unary.hip.hpp`, `vecdotq.hip.hpp`, `vendors/hip.h` |
| Engine-unique files | 29 | Per-engine `*_ggml_stubs.*`, `*_mmq.*`, `ds4_mmq_d2r.*`, `moe_wave64.hip.cpp`, `qfn_mmq_prelude.h`, and `.hpp` variants in `qwen38_flash_next` |

Notable divergence points:

- `ggml-common.h` matches across `deepseek41flash`, `deepseek_v4_flash`, and `hy4_flash`, while `qwen38_flash_next` uses an older/diverged variant.
- `vendors/hip.h` matches between `deepseek_v4_flash` and `hy4_flash`, while `deepseek41flash` and `qwen38_flash_next` carry separate variants.
- Core kernel files (`mmvq.hip.cpp`, `quantize.hip.cpp`, `common.hip.hpp`, `vecdotq.hip.hpp`, `mmq.hip.hpp`) diverge in every copy due to engine-specific quantization types, stubs, and gfx1151 tuning.

## Decision

**Keep the four engine-local `mmq/` forks separated for now (documented exemption for B17).**
Merging them blindly without per-engine GPU numerical parity and throughput benchmarks across all four models risks silent precision or performance regressions. Any future deduplication should proceed one shared header at a time (`ggml-common.h` / `vendors/hip.h` first) gated by model-level `validate-prefill` and decode parity checks.
