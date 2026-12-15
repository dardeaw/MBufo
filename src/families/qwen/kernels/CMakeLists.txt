# Shared Qwen HIP operators for models that reuse the eager kernels
# (YuE2 backbone). Fork's qwen/hip kernels stay in mbufo_core; this target
# carries the upstream eager kernel units YuE2 links against.
add_library(mbufo_qwen_kernels STATIC
  attention_batched.hip
  attention_decode_graph.hip
  attention_decode.hip
  attention_tile.hip
  attention_wmma.hip
  attention_wmma_decode.hip
  dflash_kernels.hip
  embed.hip
  fused.hip
  gemv.hip
  gemv_quant.hip
  hipblas_gemm.hip
  hipblaslt_gemm.hip
  norm.hip
  prefill_embed.hip
  prefill_fp16.hip
  prefill_gemm.hip
  prefill_norm.hip
  prefill_quant_gemm.hip
  prefill_quant_wave64.hip
  prefill_residual.hip
  prefill_rope.hip
  prefill_ssm.hip
  prefill_swiglu.hip
  prefill_unpack.hip
  qkv.hip
  residual.hip
  rope.hip
  sample.hip
  small_batch_quant16_wave64.hip
  small_batch_wave64.hip
  ssm_decode_recurrence.hip
  ssm.hip
  ssm_recurrence.hip
  ssm_row_split.hip
  swiglu.hip
  unpack.hip
  verify_gemm_27b.hip)

target_include_directories(mbufo_qwen_kernels PUBLIC ${PROJECT_SOURCE_DIR})
target_include_directories(mbufo_qwen_kernels SYSTEM PUBLIC
  ${HIPCUB_INCLUDE_DIR}
  ${ROCPRIM_INCLUDE_DIR})

target_link_libraries(mbufo_qwen_kernels PUBLIC
  mbufo_core
  mbufo_logging
  hip::host
  roc::hipblas
  roc::hipblaslt)

target_compile_definitions(mbufo_qwen_kernels PUBLIC ENGINE_ENABLE_HIP=1)

# HIP helpers must share the kernel's wave size (upstream gufo_qwen_kernels).
set_source_files_properties(
  ${CMAKE_CURRENT_SOURCE_DIR}/small_batch_wave64.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/prefill_quant_wave64.hip
  TARGET_DIRECTORY mbufo_qwen_kernels
  PROPERTIES COMPILE_OPTIONS -mwavefrontsize64)
set_source_files_properties(
  ${CMAKE_CURRENT_SOURCE_DIR}/small_batch_quant16_wave64.hip
  TARGET_DIRECTORY mbufo_qwen_kernels
  PROPERTIES COMPILE_OPTIONS
  "-mwavefrontsize64;-gline-tables-only;-Xarch_device;-mllvm=-amdgpu-sched-strategy=iterative-ilp")
set_property(
  SOURCE
    ${CMAKE_CURRENT_SOURCE_DIR}/prefill_quant_gemm.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/prefill_quant_wave64.hip
  TARGET_DIRECTORY mbufo_qwen_kernels
  APPEND PROPERTY COMPILE_OPTIONS -fno-slp-vectorize)
