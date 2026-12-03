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
| gelu | NPU | 24 | IRON tanh kernel, one 256x1024 block per dispatch |
| layer_norm | NPU | 49 | IRON kernel (no affine) + diagonal-weight Linear for scale and shift |
| embed, CLS pool | NPU boundary | 2 | gather / read of one row: data movement, no kernel |
| attention | host | 24 | needs a d=64 bidirectional flash build and a device-side head re-layout |
| transfers | host | 96 | all around the host attention; disappear with it |

Accuracy vs the host fp32 graph: cos 0.989-0.994. Each device LayerNorm costs about 1e-4 of cosine, the bf16
residual stream about 0.002; the fused scale/shift kernel and a higher-precision residual are the levers.
Latency is now dominated by hardware-context switches: every LayerNorm and GELU is a separate xclbin
(about 2.2 ms per LayerNorm, 0.7 ms per GELU), 216 ms per request against 80 ms with host LayerNorm/GELU.
The overlay xclbin (GEMM and vector ops in one) is what removes it.
NPU-only load is refused, as intended, only because of the attention ops.

## Next (P2 continued)

1. Attention on the device: d=64 flash (or zero-pad head_dim to 128 and fold the sqrt(2) into the Q weights) and
   a head re-layout that stays on the device.
2. Overlay xclbin (GEMM on columns 0-3, GELU / LayerNorm / pool on 4-7) to remove the context switches.
3. Mean pooling (rows summed by the sum-mode GEMM), then flip bge-m3 to `kNpuOnly`, gated on
   `PlacementReport::AllOnNpu()`.
