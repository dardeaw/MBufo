# Per-model session snapshot round trips (need weights + GPU); explicit-only, not part of the default or CI sets.
if (ENGINE_ENABLE_HIP)
  add_executable(gptoss_snapshot_roundtrip_test EXCLUDE_FROM_ALL gptoss_snapshot_roundtrip_test.cpp)
  target_link_libraries(gptoss_snapshot_roundtrip_test PRIVATE mbufo_gptoss mbufo_core hip::host)
  add_executable(laguna_snapshot_roundtrip_test EXCLUDE_FROM_ALL laguna_snapshot_roundtrip_test.cpp)
  target_link_libraries(laguna_snapshot_roundtrip_test PRIVATE mbufo_laguna mbufo_core hip::host)
  add_executable(gemma4_snapshot_roundtrip_test EXCLUDE_FROM_ALL gemma4_snapshot_roundtrip_test.cpp)
  target_link_libraries(gemma4_snapshot_roundtrip_test PRIVATE mbufo_gemma4 mbufo_core hip::host)
endif()
