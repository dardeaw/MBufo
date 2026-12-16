set(DEEPSEEK41FLASH_RUNTIME_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime")
set(DEEPSEEK41FLASH_ROCM_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/rocm")
set(DEEPSEEK41FLASH_MMQ_DIR
  "${DEEPSEEK41FLASH_ROCM_DIR}/mmq")

# Vendored llama.cpp quantized-matmul tier. It carries its own C++17 dialect,
# GGML feature macros, and tile-size knob, so it is compiled as a separate
# target instead of leaking those into the model backend.
# See kernels/rocm/mmq/VENDOR.md for the upstream pin and file inventory.
set(DEEPSEEK41FLASH_MMQ_SOURCES
  ${DEEPSEEK41FLASH_MMQ_DIR}/ds41_ggml_stubs.hip.cpp
  ${DEEPSEEK41FLASH_MMQ_DIR}/ds41_mmq.hip.cpp
  ${DEEPSEEK41FLASH_MMQ_DIR}/mmvq.hip.cpp
  ${DEEPSEEK41FLASH_MMQ_DIR}/quantize.hip.cpp)

add_library(mbufo_deepseek41flash_mmq STATIC
  ${DEEPSEEK41FLASH_MMQ_SOURCES})

set_source_files_properties(${DEEPSEEK41FLASH_MMQ_SOURCES}
  PROPERTIES LANGUAGE HIP)

set_target_properties(mbufo_deepseek41flash_mmq PROPERTIES
  HIP_STANDARD 17
  HIP_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON)

target_compile_definitions(mbufo_deepseek41flash_mmq PRIVATE
  GGML_USE_HIP
  GGML_HIP_NO_VMM
  DS41_ROCM_WMMA_MMQ_Y=64)

target_compile_options(mbufo_deepseek41flash_mmq PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-value;-Wno-unused-command-line-argument>)

target_include_directories(mbufo_deepseek41flash_mmq
  SYSTEM PUBLIC
    ${DEEPSEEK41FLASH_MMQ_DIR})

target_link_libraries(mbufo_deepseek41flash_mmq PUBLIC
  hip::host
  roc::hipblas)

# The whole package keeps -ffast-math: moving code between these flags
# changes rounding, and outputs must stay bit-identical.
add_library(mbufo_deepseek41flash STATIC
  chat_template.cpp
  continuation_adapter.cpp
  engine.cpp
  tool_calls.cpp
  ${DEEPSEEK41FLASH_RUNTIME_DIR}/expert_store.cpp
  ${DEEPSEEK41FLASH_RUNTIME_DIR}/model_data.cpp
  ${DEEPSEEK41FLASH_RUNTIME_DIR}/sampling.cpp
  ${DEEPSEEK41FLASH_RUNTIME_DIR}/tokenizer.cpp
  ${DEEPSEEK41FLASH_RUNTIME_DIR}/v41_decode.cpp
  ${DEEPSEEK41FLASH_RUNTIME_DIR}/v41_dspark.cpp
  ${DEEPSEEK41FLASH_RUNTIME_DIR}/v41_session.cpp
  vision/prompt.cpp
  ${DEEPSEEK41FLASH_ROCM_DIR}/backend.hip.cpp
  ${DEEPSEEK41FLASH_ROCM_DIR}/ds41_dense_f16.hip.cpp
  ${DEEPSEEK41FLASH_ROCM_DIR}/ds41_expert_gemv.hip.cpp
  ${DEEPSEEK41FLASH_ROCM_DIR}/ds41_gemv.hip.cpp
  ${DEEPSEEK41FLASH_ROCM_DIR}/ds41_routed_f16.hip.cpp
  ${DEEPSEEK41FLASH_ROCM_DIR}/ds41_v41.hip.cpp
  vision/encoder.hip
  vision/lt_gemm.hip)

set_source_files_properties(
  ${DEEPSEEK41FLASH_ROCM_DIR}/backend.hip.cpp
  ${DEEPSEEK41FLASH_ROCM_DIR}/ds41_dense_f16.hip.cpp
  ${DEEPSEEK41FLASH_ROCM_DIR}/ds41_expert_gemv.hip.cpp
  ${DEEPSEEK41FLASH_ROCM_DIR}/ds41_gemv.hip.cpp
  ${DEEPSEEK41FLASH_ROCM_DIR}/ds41_routed_f16.hip.cpp
  ${DEEPSEEK41FLASH_ROCM_DIR}/ds41_v41.hip.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/vision/encoder.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/vision/lt_gemm.hip
  PROPERTIES LANGUAGE HIP)

target_compile_definitions(mbufo_deepseek41flash PRIVATE
  _GNU_SOURCE
  DS41_ROCM_BUILD=1
  ENGINE_ENABLE_HIP=1)

target_compile_options(mbufo_deepseek41flash PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3;-ffast-math;-fno-finite-math-only>
  $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)

target_include_directories(mbufo_deepseek41flash PUBLIC ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(mbufo_deepseek41flash SYSTEM PUBLIC
    ${DEEPSEEK41FLASH_RUNTIME_DIR}
    ${DEEPSEEK41FLASH_ROCM_DIR}
    ${DEEPSEEK41FLASH_MMQ_DIR}
    ${ROCWMMA_INCLUDE_DIR})

target_link_libraries(mbufo_deepseek41flash PUBLIC
  mbufo_deepseek41flash_mmq
  hip::host
  roc::hipblas
  roc::hipblaslt
  Threads::Threads
  OpenSSL::Crypto
  ${CMAKE_DL_LIBS})
