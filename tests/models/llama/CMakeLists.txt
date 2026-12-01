# Llama registry pilot (needs weights + GPU); explicit-only, not part of the
# default or CI check sets.
if (ENGINE_ENABLE_HIP)
  add_executable(llama_registry_pilot_test EXCLUDE_FROM_ALL
    registry_pilot_test.cpp)
  target_link_libraries(llama_registry_pilot_test PRIVATE mbufo_llama mbufo_core
    hip::host)
endif()

if (ENGINE_ENABLE_HIP)
  add_executable(llama_mixed_exact_test EXCLUDE_FROM_ALL
    mixed_exact_test.cpp)
  target_link_libraries(llama_mixed_exact_test PRIVATE mbufo_llama mbufo_core
    hip::host)
endif()

if (ENGINE_ENABLE_HIP)
  add_executable(llama_snapshot_roundtrip_test EXCLUDE_FROM_ALL
    snapshot_roundtrip_test.cpp)
  target_link_libraries(llama_snapshot_roundtrip_test PRIVATE mbufo_llama mbufo_core
    hip::host)
endif()
