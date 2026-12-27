# Upstream

Code this extension copies from elsewhere, and where it came from. Copies are
adapted here, not shared; changes to them are this repository's own.

| files | origin | notes |
| --- | --- | --- |
| `kernels/rocm/mmq/` | `ds41-gufo-extension` `eb8ece9`, itself from llama.cpp `5c0e946` (`ggml/src/ggml-cuda/`, MIT) | quantized matvec and MMQ kernels; symbols renamed `hy4_*`, reduced to the entry points and weight types Hy4 uses; see [VENDOR.md](kernels/rocm/mmq/VENDOR.md) |
| `kernels/rocm/hy4_f16_mm.hip.cpp` | `ds41-gufo-extension` `eb8ece9` (`kernels/rocm/ds41_dense_f16.hip.cpp`); Gufo `b6f963cf` (`src/families/qwen/qwen4exp_engine/rocm/kernels_regw{,_gemm}.hip.*`, #2426) | the dense FP16 matrix-core kernel and its Q6_K/Q8_0 formats; Q4_K, Q5_K, row guards and the homogeneous/mixed routed kernels are this repository's; `regw_q8_kernel` adapts `RegWGemmKernel` for `Q8_0` `K <= 3072` dense prefill |
| `kernels/rocm/hy4_gemv.hip.cpp`, `kernels/rocm/hy4_gemv_tasks.hpp` | `ds41-gufo-extension` `237ba69`, `4f4dd0f` (`kernels/rocm/ds41_gemv.hip.cpp`, `ds41_gemv_tasks.hpp`, `ds41_expert_gemv.hip.cpp`) | the FP32-activation decode GEMVs for Q8_0, Q4_K, Q5_K and Q6_K; launches take a stream and the caller's split scratch, unused task decoders are dropped; `expert_plan_kernel`, `expert_group_lane_kernel` and `expert_group_task_kernel` adapt the on-device grouping, SGPR activation offsets and task-major dispatch, extended for mixed gate/up expert quant types |
| `runtime/tokenizer.{hpp,cpp}` | `ds41-gufo-extension` `eb8ece9` (`runtime/tokenizer.cpp`) | the BPE merge loop |
| `runtime/pretokenizer.{hpp,cpp}` | Gufo `b6f963cf` (`src/models/deepseek41flash/runtime/tokenizer.cpp`, #2228) | the DeepSeek3 pre-tokenizer with Unicode classes from ICU, which Hy4 declares; pieces are returned as views |
| `runtime/hy4_vision_gemm.{hpp,cpp}` | Gufo `0a473ebf` (`src/models/embedding_gemma2/hip/blas.cpp`) | the hipBLASLt candidate timing; tuned once per shape at load and checked per row count, with a bias epilogue and accumulation (E61) |
| `Realign` in `vision_prompt.{hpp,cpp}` | Gufo `45bd5134b` (`src/models/deepseek41flash/vision/prompt.cpp`, #2276) | moves a prompt's images to another tokenization of its text; the spans here exclude the start and end tokens |
| `image_cache.{hpp,cpp}` | Gufo `0a473ebf` (`src/families/qwen/vision/image_cache.cpp`) | the prepared-image cache; keeps the pixel digest too (E62) |
| `image_resize.{hpp,cpp}` | `gemma4-gufo-extension` `52af868` (`vision/resize.cpp`), from Gufo `83b764b4` (`src/core/image.cpp`) | antialiased bicubic RGB8 resize |
| `FusedAttention` in `kernels/rocm/hy4_vision.hip.cpp` | `gemma4-gufo-extension` `52af868` (`vision/encoder.hip`) | scale folded into Q, FP32 output |
| `ContentSpan` and the request-text spans in `chat_template.cpp`, the span check in `Tokenizer::EncodeWithSpecials` | Gufo `0a473ebf` (`src/models/deepseek_v4_flash/chat_template.cpp`: `ContentSpan`, `MarkContent`, `SplitControlTokens`) | a control-token spelling that overlaps request text stays text; Hy4 records the spans through a writer and matches every special token, not a fixed list |
| `stable_prefix_bytes` in `RenderChat` and its use in `PreparePrompt` and `PrepareImagePrompt` | Gufo `0a473ebf` (`src/families/qwen/text/chat_template.cpp`, `src/families/qwen/vision/prompt.cpp`) | the renderer reports what a following user turn keeps and the prompt is tokenized once; Hy4 cuts after a special token and encodes the shorter side |
| `kernels/rocm/hy4_q4k_quant.hip.cpp` | Gufo `a33323f2` (`src/models/qwen38_flash_next/kernels/rocm/draft_head.hip.cpp`) | load-time GPU ggml-exact `quantize_row_q4_K_ref` quantizer, generalized to binary16, bfloat16 and Q8_0 inputs for the DFly2 drafter |
| `hy4_sample_row` in `kernels/rocm/hy4_kernels.hip.cpp` | `ds41-gufo-extension` `239e274` (`kernels/rocm/ds41_v41.hip.cpp`: `ds41_v41_sample_row`) | exact GPU softmax and packed-bitmask grammar-constrained sampling on resident logits, plus masked greedy finish for `temperature <= 0` |
| `kernels/rocm/hy4_head_screen.hip.cpp` | Gufo `b6f963cf` (`src/families/qwen/qwen4exp_mmq/head_sketch.hpp`, `head_screen.hpp`) | the two-bit head sketch, its dither and its bound; 3,072 columns, a BF16 head, FP32 inputs and the Gumbel draws are Hy4's |
| `hy4_read_ahead` in `kernels/rocm/hy4_kernels.hip.cpp`, `Model::ReadAhead` | Gufo `b6f963cf` (`src/families/qwen/qwen4exp_engine/rocm/`: `PrefetchRangesKernel`, `Executor::Prefetch`) | reading weights into the last-level cache on a side stream; spots, amounts and workgroups are Hy4's |
| `exl3/`, `tests/exl3_*` | `gufo-org/qwen38-flash-next-exl3-gufo-extension` `3b3675c` (MIT, adapting Crucible `6c8b36f` Apache-2.0 and ExLlamaV3 `8c593e4` MIT) | EXL3 `mul1` trellis format, safetensors pack loader, host reference and `gfx1151` wave32 GEMV/WMMA-GEMM/Q8-expansion HIP kernels; namespace moved to `gufo::models::hy4_flash::exl3` and `Pack` extended for `hy_v4_flash` and FP8/U8 Engram tensors |
| `tools/engram_split.py` | `ds41-gufo-extension` `51b367e` (`tools/ds41/engram_split.py`) | standalone stdlib script to re-label `split.no` and `split.count` on a reflink copy of an Engram GGUF shard so builds with different shard counts can share one FP8 Engram table |
| `StripNumberedLines`, `PromptLookup::FindIn` in `prompt_lookup.hpp` | Gufo `6cbe6cda9` (`src/runtime/speculative/numbered_lines.hpp`, `prompt_lookup.hpp`, #2140) | strips consecutive line-number prefixes (`cat -n`, read tools) into a secondary prompt-lookup view so code edits copy without line numbers |

The model's reference implementations, which nothing here copies:

- llama.cpp PR #32517 (`cf70454a6`): the text model on the same GGUF, the
  correctness oracle ([docs/QUALITY.md](../../../docs/models/hy4-flash/QUALITY.md)).
- Transformers `hy_v4_vl`: the vision tower and merger, transcribed into a
  numpy reference for the vision checks.
- Tencent's DFly2 release and [AngelSpec](https://github.com/Tencent/AngelSpec)
  (`Hy4-flash-DFly2-B6`): the drafters' configuration, MoE FFN, and attentive
  correction reference.
- vLLM (`hy_v4/nvidia/dfly.py`, `common/dfly_speculator.py`) and SGLang PR
  61121: DFly2.1's anchor-aligned slots, per-slot gates, scaled logit
  correction and confidence input, and causal attention within the block.
