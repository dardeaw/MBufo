set(HY4_FLASH_RUNTIME_DIR "${CMAKE_CURRENT_SOURCE_DIR}/runtime")
set(HY4_FLASH_ROCM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels/rocm")
set(HY4_FLASH_MMQ_DIR "${HY4_FLASH_ROCM_DIR}/mmq")

# Vendored llama.cpp quantized-matmul tier (C++17 dialect, GGML macros).
set(HY4_FLASH_MMQ_SOURCES
  ${HY4_FLASH_MMQ_DIR}/hy4_ggml_stubs.hip.cpp
  ${HY4_FLASH_MMQ_DIR}/hy4_mmq.hip.cpp
  ${HY4_FLASH_MMQ_DIR}/mmvq.hip.cpp
  ${HY4_FLASH_MMQ_DIR}/quantize.hip.cpp)

add_library(mbufo_hy4_flash_mmq STATIC ${HY4_FLASH_MMQ_SOURCES})
set_source_files_properties(${HY4_FLASH_MMQ_SOURCES} PROPERTIES LANGUAGE HIP)
set_target_properties(mbufo_hy4_flash_mmq PROPERTIES
  HIP_STANDARD 17
  HIP_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(mbufo_hy4_flash_mmq PRIVATE
  GGML_USE_HIP
  GGML_HIP_NO_VMM
  HY4_ROCM_WMMA_MMQ_Y=64)
target_compile_options(mbufo_hy4_flash_mmq PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-value;-Wno-unused-command-line-argument>)
target_include_directories(mbufo_hy4_flash_mmq SYSTEM PUBLIC ${HY4_FLASH_MMQ_DIR})
target_link_libraries(mbufo_hy4_flash_mmq PUBLIC hip::host roc::hipblas)

# Hy4-Flash / Hy4.1-Flash backend (host + HIP runtime + OOP facade).
set(HY4_FLASH_HIP_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/exl3/rocm/exl3.hip.cpp
  ${HY4_FLASH_ROCM_DIR}/hy4_f16_mm.hip.cpp
  ${HY4_FLASH_ROCM_DIR}/hy4_gemv.hip.cpp
  ${HY4_FLASH_ROCM_DIR}/hy4_kernels.hip.cpp
  ${HY4_FLASH_ROCM_DIR}/hy4_head_screen.hip.cpp
  ${HY4_FLASH_ROCM_DIR}/hy4_q4k_quant.hip.cpp
  ${HY4_FLASH_ROCM_DIR}/hy4_vision.hip.cpp)

add_library(mbufo_hy4_flash STATIC
  chat_template.cpp
  continuation_adapter.cpp
  engine.cpp
  engine_adapter.cpp
  exl3/pack.cpp
  exl3/reference.cpp
  image_cache.cpp
  image_resize.cpp
  probe.cpp
  registration.cpp
  text_contract.cpp
  tool_calls.cpp
  vision_prompt.cpp
  ${HY4_FLASH_RUNTIME_DIR}/hy4_config.cpp
  ${HY4_FLASH_RUNTIME_DIR}/hy4_dfly.cpp
  ${HY4_FLASH_RUNTIME_DIR}/hy4_engram.cpp
  ${HY4_FLASH_RUNTIME_DIR}/hy4_exl3_loader.cpp
  ${HY4_FLASH_RUNTIME_DIR}/hy4_forward.cpp
  ${HY4_FLASH_RUNTIME_DIR}/hy4_model.cpp
  ${HY4_FLASH_RUNTIME_DIR}/hy4_vision.cpp
  ${HY4_FLASH_RUNTIME_DIR}/hy4_vision_gemm.cpp
  ${HY4_FLASH_RUNTIME_DIR}/pretokenizer.cpp
  ${HY4_FLASH_RUNTIME_DIR}/tokenizer.cpp
  ${HY4_FLASH_HIP_SOURCES})

set_source_files_properties(${HY4_FLASH_HIP_SOURCES} PROPERTIES LANGUAGE HIP)

target_compile_definitions(mbufo_hy4_flash PRIVATE
  _GNU_SOURCE
  ENGINE_ENABLE_HIP=1)

target_compile_options(mbufo_hy4_flash PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3;-ffast-math;-fno-finite-math-only>
  $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)

target_include_directories(mbufo_hy4_flash PUBLIC
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(mbufo_hy4_flash SYSTEM PUBLIC
  ${HY4_FLASH_RUNTIME_DIR}
  ${HY4_FLASH_ROCM_DIR}
  ${HY4_FLASH_MMQ_DIR}
  ${ROCWMMA_INCLUDE_DIR})

target_link_libraries(mbufo_hy4_flash PUBLIC
  mbufo_hy4_flash_mmq
  mbufo_core
  mbufo_mem_hip
  mbufo_cache_hip
  hip::host
  roc::hipblas
  roc::hipblaslt
  Threads::Threads
  OpenSSL::Crypto
  ${CMAKE_DL_LIBS})
