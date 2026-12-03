# NPU engine architecture (P2)

All NPU inference engines are built on one base in `src/core/compute/npu/engine/`. A model class only
*declares* what it is; the base runs the flow, so a model cannot skip a step or place an op somewhere
the policy forbids.

```
INpuServable            lifecycle (Load / Rewarm / Unload / Status); Open, Warm, Close pure virtual
  NpuEngine             final Open/Warm/Close: build program -> resolve every op -> bind weights -> prepare;
                        Warm = one real run of a tiny valid input; Close releases everything
    NpuEncoderEngine    tokens -> vector   (bge-m3, rerankers, embedding models)
    NpuDecoderEngine    causal LM, KV cache on the device, on-device sampling
    NpuDiffusionEngine  denoise-step program + codec program (FLUX, Z-Image, H3)
      BgeM3Engine       first model written against the base (this slice)
```

## What a model must implement (pure virtual, so it cannot be instantiated without them)

| Where | Method | Meaning |
|---|---|---|
| `NpuEngine` | `Describe()` | id, family, max tokens |
| | `BuildProgram(ProgramBuilder&)` | the op list; no computation, no weights |
| | `Weights()` | the `IWeightSource` the ops ask by name |
| | `WarmupInputs()` | a tiny valid request |
| `NpuEncoderEngine` | `PoolingMode()`, `InputBuffer()`, `OutputBuffer()` | |
| `NpuDecoderEngine` | `KvCacheSpec()`, `BuildDecodeStep()`, `SamplerOutputBuffer()` | sampling is an op, not host code |
| `NpuDiffusionEngine` | `StepCount()`, `BuildDenoiseStep()`, `BuildCodec()` | the codec is a program too |

## Ops

* `INpuOp`: `kind()`, `device()`, `package()`, `Prepare()`, `Run()`, `Release()`.
* `NpuOpLibrary`: factory per `(OpKind, Device)`, spec-aware (an implementation may decline a spec).
  `RegisterBuiltinOps()` fills the default library.
* `package()` names the xclbin family. Ops of one package alternate for free; a different package costs a
  hardware-context switch (~1.25 ms). Prefer instruction-stream variants of an existing xclbin (as the
  sum/bias variants of the GEMM do) to adding a package.

## Placement policy

`PlacementPolicy::kNpuOnly` (default) refuses, at load, any op without an NPU implementation and any
buffer that would cross between host and NPU between two ops. Request inputs and the final output are the
boundary and are exempt. `kAllowHost` exists to port a model op by op: every host op and every crossing
is a line in `engine.placement()` (calls, ms), and `AllOnNpu()` is the acceptance check.

## Status of bge-m3 (`npu_graph_models_test bge-engine`, 4 texts, kAllowHost)

| Kind | Where | Ops | Note |
|---|---|---|---|
| linear (bias + fused residual) | NPU | 144 | residual summed in bf16 on the device |
| gelu | host | 24 | exact erf: the largest host cost (about half of host time) |
| layer_norm | host | 49 | |
| attention | host | 24 | d=64 bidirectional flash build still missing |
| embed, pool | host | 2 | |
| transfers | host | 240 | disappear once the ops above are on the device |

Accuracy vs the host fp32 graph: cos >= 0.996 (the device residual is bf16). NPU-only load is refused, as
intended, until the host rows are gone.

## Next (P2 continued)

1. Device GELU, LayerNorm, mean/CLS pool: evaluate instruction-stream reuse on the GEMM xclbin and an
   overlay xclbin (GEMM on columns 0-3, vector ops on 4-7) before adding any separate xclbin.
2. d=64 bidirectional flash attention export for bge-m3.
3. Then flip bge-m3 to `kNpuOnly` and gate on `PlacementReport::AllOnNpu()`.