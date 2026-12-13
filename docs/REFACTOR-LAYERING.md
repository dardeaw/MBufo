# Layering rules and file-size policy (post v0.47.0 refactor)

## Layering (dependencies point down only)

| Layer | Location | May depend on |
|---|---|---|
| Shared device/math | `src/core/compute/`, `src/core/hip/` | (nothing above) |
| Model kernels | `src/models/<m>/kernels/` | core compute |
| Model engines | `src/models/<m>/{config,weights,engine}.*` | core, own kernels |
| Engine abstraction | `src/core/engine/` | (nothing above) |
| Engine adapters | `src/models/<m>/engine_adapter.*` | core/engine, own model |
| Serve runners | `src/cli/serve/` | adapters, core/engine |
| Backend/scheduler | `src/cli/serve/inference_backend.cpp`, `runners/` | runners, core |

Rules: virtual dispatch only in the host orchestration layer; kernels are
free functions + plain structs. `src/models/*` must not include `src/cli/*`
(except the logging facade exemption below). `src/core/*` must not include
`src/models/*` (exemptions below). Shared device helpers live in
`src/core/compute/` (`device_math.cuh`, `rmsnorm_kernel.cuh`),
`DeviceRope` in `src/core/compute/attention/rope_types.hpp`.

## Documented exemptions (intentional, do not "fix" silently)

1. `core/compute/npu/*` runtime headers (`bge_m3_engine.hpp`,
   `npu_bge_runtime.hpp`, `npu_embgemma2_runtime.hpp`,
   `npu_graph_models.hpp`) include their model engines: the NPU graph
   runtimes are model-specific by construction and live in core for
   target-sharing reasons. Moving them is an architecture change, not a
   refactor.
2. `core/speculative/{draft_backend,speculative_verifier}.hpp` include
   `src/models/qwen/tokenizer.hpp` for `tokenization::TokenId` and the
   Qwen DFlash executor for verification. The TokenId definition belongs
   in core long-term; until then this is a type dependency, not a layer
   leak.
3. `models/deepseek_v4_flash` (3 TUs) includes `src/cli/serve/logging.hpp`
   for the `Logger` facade. Acceptable as a logging-only upward edge.

## File-size policy (1500-line guideline)

New or split owned files target ≤1500 lines. Exempt (do not split for
size alone):

- Upstream-derived files: `mmq.hpp` (qwen38), `mmq.hip.hpp` /
  `ds4_mmq.hip.cpp` (deepseek) — see `UPSTREAM.md`. Splitting invites
  painful resyncs.
- Generated/materialized resources: `model_admin_ui.cpp` (build-time
  copy of `ui/model_admin.html`).
- Include-segment archives whose TU is a single build unit by design
  (e.g. QFN `kernels_moe.hip.hpp`): the segment is kept in one TU to
  preserve anonymous-namespace linkage; splitting further requires
  external-linkage kernels and a symbol audit first.

Existing large files are split opportunistically when touched
(`inference_backend.cpp` 10024 → per-family runner TUs in v0.47.x).
