# Flint v1.1 (flint) model package: Recursive Flint v1.1 (39.8B-A2.5B) for
# gfx1151. Reuses shared core GEMM, FlashSink/FlashWmmaGqa attention with
# learned sinks, 5-mode blocked KV, component continuation cache, and
# QwenTokenizer (GPT-2 BPE).
add_library(mbufo_flint STATIC
  config.cpp
  weights.cpp)

target_include_directories(mbufo_flint PUBLIC
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(mbufo_flint PUBLIC mbufo_core Threads::Threads)

if (ENGINE_ENABLE_HIP)
  target_sources(mbufo_flint PRIVATE
    kernels/kernels.hip.cpp
    engine.cpp
    continuation_adapter.cpp
    contract_descriptors.cpp)
  set_source_files_properties(kernels/kernels.hip.cpp PROPERTIES LANGUAGE HIP)
  target_compile_options(mbufo_flint PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_link_libraries(mbufo_flint PUBLIC
    mbufo_core_blocked_kv
    mbufo_core_gemm
    mbufo_mem_hip
    mbufo_cache_hip
    mbufo_glimmer
    hip::host roc::hipblas)
endif()
