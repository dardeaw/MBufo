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

## Status of bge-m3 (`npu_graph_models_test bge-engine`, 4 texts)

NPU-only load is accepted: 244 ops, none on the host (`PlacementReport::AllOnNpu()` is true).

| Kind | Where | Ops | Note |
|---|---|---|---|
| linear (bias + fused residual) | NPU | 144 | residual summed in bf16 on the device |
| gelu | NPU | 24 | IRON tanh kernel, one 256x1024 block per dispatch |
| layer_norm | NPU | 49 | custom AIE2P kernel with gamma and beta (`assets/ln_affine/`, `e22_ln_affine_export.py`); the vendor kernel + diagonal Linear remains the fallback when its xclbin is absent |
| attention | NPU | 24 | d=64 bidirectional flash; its DMA reads Q/K/V and writes the context in the device matrix layout |
| embed, CLS pool | NPU boundary | 2 | gather / read of one row: data movement, no kernel |

Accuracy vs the host fp32 graph: cos 0.995-0.997 (Q4_K_M) with the affine LayerNorm kernel (it was 0.990-0.993 with
LayerNorm + diagonal Linear: that pair added two bf16 roundings and a Q8 diagonal weight per LayerNorm). The kernel
normalises as the vendor one does (fp32 statistics, x*s+c from two bf16 limbs), splits the result into two bf16 limbs
and applies gamma and beta in the fp32 accumulator, so a row is rounded to bf16 once. Standalone: cos 0.9999986, 103 us
per 256x1024 block, 3 buffers (x, gamma++beta, y). The remaining loss is the bf16 residual stream. Latency is about
310 ms per request, dominated by hardware-context switches (a separate xclbin per LayerNorm, GELU and attention).

### Device attention

* `assets/flash_mha/design_d128.py` takes `device_layout`: the shim DMA tiles Q, K, V and O in place in the
  device matrix layout (head h = columns [h*d, (h+1)*d)), so no re-layout pass exists. Built with
  `FLASH_D=64 FLASH_LAYOUT=device e16_flash_mha_export.py <dir> 16:512 16:1024 16:1536 16:2048`
  (`e21_flash_device_check.py` checks a build against numpy outside C++).
* Kernel fix found on the way: a key block that lies wholly past the sequence end left the online-softmax
  rescale factor stale, so every such block rescaled the output again (cos 0.97 for 700 of 1024 tokens). It now
  resets the factor to 1. Bundles built before this fix (including the d=128 ones in use by the DiT) are wrong
  for lengths that are not a multiple of the padded length by a block or more and must be rebuilt.
* The cores read the sequence length only when their program is loaded: loading new length words for the
  xclbin that is already resident changes nothing (kernel time stayed 4.0 ms for 700, 900 and 1000 tokens).
  `NpuDeviceFlash` dispatches the GELU xclbin first to evict the program. `NpuFlashAttention` (host layout,
  d=128) has the same latent problem.

### bge-reranker (`npu_graph_models_test rerank-engine`)

Same encoder program (`BgeM3Engine` with a head) plus the classification head on the device: dense Linear, tanh,
the projection to one logit (a 1024x1024 weight whose rows 1.. are zero, so every buffer stays 1024 wide), sigmoid;
the pooled CLS row's element 0 is the score. NPU-only load accepted. Against the host fp32 reranker on five pairs:
max |score diff| 0.0013, ranking preserved, about 340 ms per pair. New device kernels (`e23_activations_export.py`):
`tanh`, `sigmoid` and `silu` (IRON, one xclbin each). Their accuracy is that of the vendor kernels: max abs error
0.038 (tanh), 0.021 (sigmoid), 0.021 (silu) on N(0, 2) inputs.

### Where the 310-340 ms goes, and why an overlay is the lever (measured)

Per request about 190 xclbin switches (8 per layer) at about 0.65 ms each, plus the GEMM dispatches. Measured with two
IRON ops alternating (`gelu`, `add`, 262144 elements): the pair costs 1.54 ms with 8-column xclbins, 0.87 ms with 4
columns and 0.60 ms with 2, against 0.25 ms when run back to back, so the reload cost scales with the columns an
xclbin spans. Two 4-column xclbins did NOT avoid it (the runtime does not keep them resident side by side). IRON has no
way to emit several runtime sequences from one design, so a real overlay (GEMM + LayerNorm + GELU + attention cores in
one xclbin, one instruction stream per op) needs the MLIR merged by hand. Not done.

## Next (P2 continued)

1. Overlay xclbin or fused kernels to remove the context switches (LayerNorm with scale/shift in one kernel also
   removes one Linear and one bf16 rounding per LayerNorm).
2. Accuracy: higher-precision residual stream.
3. Mean pooling (rows summed by the sum-mode GEMM), then the other models on the base (P3-P6).
