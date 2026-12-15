# Demand-mapped state memory. The ledger and its host policy build without
# serving, model or HIP code; the page pool and regions are its HIP backend,
# mbufo_mem_hip.
add_library(mbufo_mem STATIC account.cpp ledger.cpp lendable.cpp
  remap_barrier.cpp shared_rows.cpp state_declaration.cpp)
target_include_directories(mbufo_mem PUBLIC ${PROJECT_SOURCE_DIR})
if (BUILD_TESTING)
  target_compile_options(mbufo_mem PRIVATE -UNDEBUG)
endif()
