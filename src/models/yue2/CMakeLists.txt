# YuE2 music generation: CPU protocol/tokenizer plus HIP backbone and VAE.
add_library(mbufo_yue2 STATIC
  config.cpp
  noise.cpp
  protocol.cpp
  safetensors.cpp
  sampler.cpp
  tokenizer.cpp)

target_include_directories(mbufo_yue2 PUBLIC ${PROJECT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(mbufo_yue2 PUBLIC mbufo_core mbufo_logging ICU::uc)

if (ENGINE_ENABLE_HIP)
add_library(mbufo_yue2_hip STATIC
  hip/backbone.cpp
  hip/vae.cpp
  hip/kernels.hip)

set_source_files_properties(hip/kernels.hip PROPERTIES LANGUAGE HIP)

target_include_directories(mbufo_yue2_hip PUBLIC ${PROJECT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(mbufo_yue2_hip PUBLIC
  mbufo_yue2
  mbufo_qwen_kernels
  mbufo_qwen_eager
  hip::host
  roc::hipblas
  roc::hipblaslt)

target_compile_definitions(mbufo_yue2_hip PUBLIC ENGINE_ENABLE_HIP=1)
endif()
