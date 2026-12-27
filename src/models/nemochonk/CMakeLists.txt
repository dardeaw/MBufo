# NemoChonk-Nano 95B-A7B (hybrid GDN + indexer attention, latent MoE with
# MXFP4 experts) GPU engine for gfx1151.
add_library(mbufo_nemochonk STATIC
  nemochonk_config.cpp
  nemochonk_weights.cpp
  text/nemochonk_unicode.cpp
  text/nemochonk_unicode_tables.cpp
  text/nemochonk_pretokenizer.cpp
  text/nemochonk_gguf_meta.cpp
  text/nemochonk_tokenizer.cpp
  text/nemochonk_json.cpp
  text/nemochonk_chat_template.cpp
  vision_preprocess.cpp)
target_include_directories(mbufo_nemochonk PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(mbufo_nemochonk PUBLIC mbufo_core Threads::Threads)

if (ENGINE_ENABLE_HIP)
  target_sources(mbufo_nemochonk PRIVATE
    nemochonk_engine.cpp
    nemochonk_speculative.cpp
    hip/nemochonk_kernels.hip
    hip/nemochonk_prefill.hip
    hip/nemochonk_sparse_gemv.hip
    hip/nemochonk_head_screen.hip
    hip/nemochonk_draft_head.hip
    vision.hip)
  set_source_files_properties(
    hip/nemochonk_kernels.hip hip/nemochonk_prefill.hip hip/nemochonk_sparse_gemv.hip
    hip/nemochonk_head_screen.hip hip/nemochonk_draft_head.hip vision.hip
    PROPERTIES LANGUAGE HIP)
  target_compile_options(mbufo_nemochonk PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-Wno-unused-command-line-argument>)
  target_link_libraries(mbufo_nemochonk PUBLIC
    mbufo_core mbufo_core_blocked_kv mbufo_mem_hip mbufo_hip_host mbufo_cache_hip
    mbufo_llama mbufo_core_gemm
    hip::host roc::hipblas roc::hipblaslt)
endif()
