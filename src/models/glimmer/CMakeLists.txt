# Muse Glimmer (muse-glimmer) dense-decoder model package: Glimmer 30B text
# inference for gfx1151. Reuses the shared core GEMM launchers and the Qwen
# tokenizer (extended with the llama4 pre-tokenizer mode).
add_library(mbufo_glimmer STATIC
  config.cpp
  weights.cpp
  vision_preprocess.cpp)

target_include_directories(mbufo_glimmer PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(mbufo_glimmer PUBLIC mbufo_core Threads::Threads)

if (ENGINE_ENABLE_HIP)
  target_sources(mbufo_glimmer PRIVATE
    kernels/kernels.hip.cpp
    kernels/attn_f16_mqb.hip.cpp
    kernels/dflash2.hip.cpp
    vision.hip
    engine.cpp
    draft_model.cpp
    draft_engine.cpp
    draft_backend.cpp)
  set_source_files_properties(kernels/kernels.hip.cpp PROPERTIES LANGUAGE HIP)
  set_source_files_properties(kernels/dflash2.hip.cpp PROPERTIES LANGUAGE HIP)
  set_source_files_properties(vision.hip PROPERTIES LANGUAGE HIP)
  set_source_files_properties(kernels/attn_f16_mqb.hip.cpp PROPERTIES
    LANGUAGE HIP)
  target_compile_options(mbufo_glimmer PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_link_libraries(mbufo_glimmer PUBLIC
    mbufo_core
    mbufo_core_gemm
    mbufo_core_blocked_kv
    mbufo_llama
    hip::host roc::hipblas)
endif()
# L1 registry adapter (EngineModel/SpeculativeSession over glimmer
# Model/Session); HIP-only like the rest of the package.
if (ENGINE_ENABLE_HIP)
  target_sources(mbufo_glimmer PRIVATE engine_adapter.cpp)
endif()
