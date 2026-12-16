# LFM3-VL-2B (lfm3) model package: 24-layer hybrid text decoder (gated
# short-conv / full / sliding attention) plus the 14-layer vision tower,
# gfx1151 HIP. Reuses shared core GEMM launchers, llama elementwise kernels,
# and the Qwen tokenizer (llama-bpe pre-tokenizer mode).
add_library(mbufo_lfm3 STATIC
  config.cpp
  weights.cpp)

target_include_directories(mbufo_lfm3 PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(mbufo_lfm3 PUBLIC mbufo_core Threads::Threads)

if (ENGINE_ENABLE_HIP)
  target_sources(mbufo_lfm3 PRIVATE
    kernels/kernels.hip.cpp
    vision.hip
    engine.cpp
    engine_adapter.cpp)
  set_source_files_properties(kernels/kernels.hip.cpp vision.hip PROPERTIES LANGUAGE HIP)
  target_compile_options(mbufo_lfm3 PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_link_libraries(mbufo_lfm3 PUBLIC
    mbufo_core
    mbufo_llama
    mbufo_core_gemm
    hip::host roc::hipblas)
endif()
