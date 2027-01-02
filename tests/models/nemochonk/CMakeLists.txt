if (ENGINE_ENABLE_HIP)
  add_executable(nemochonk_attention_blocked_kv_test
    attention_blocked_kv_test.cpp)
  target_link_libraries(nemochonk_attention_blocked_kv_test PRIVATE
    mbufo_nemochonk)
  add_test(NAME nemochonk_attention_blocked_kv_test
    COMMAND nemochonk_attention_blocked_kv_test)
  set_tests_properties(nemochonk_attention_blocked_kv_test PROPERTIES
    LABELS "gpu;nemochonk")
endif()
