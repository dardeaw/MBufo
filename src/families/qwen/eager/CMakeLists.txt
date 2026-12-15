# BF16 eager-parity Qwen3 operators shared by the safetensors models (YuE2).
add_library(mbufo_qwen_eager STATIC
  eager_attention.hip
  blas.cpp
  eager_ops.hip)
set_source_files_properties(eager_attention.hip blas.cpp eager_ops.hip PROPERTIES LANGUAGE HIP)
target_include_directories(mbufo_qwen_eager PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_definitions(mbufo_qwen_eager PUBLIC ENGINE_ENABLE_HIP=1)
target_link_libraries(mbufo_qwen_eager PUBLIC hip::host roc::hipblaslt)
set_source_files_properties(eager_attention.hip
  TARGET_DIRECTORY mbufo_qwen_eager
  PROPERTIES COMPILE_OPTIONS
  "-O3;-ffp-contract=off;-gline-tables-only;-Xarch_device;-mllvm=-amdgpu-sched-strategy=iterative-ilp")
