# Windows host + TheRock HIP SDK toolchain, chain-loaded by vcpkg (see the
# windows-hip preset). HIP_PATH names the SDK root; nothing is hard-coded.
# Adapted from upstream gufo's cmake/toolchains/windows-therock.cmake (MIT).
if (NOT DEFINED ENV{HIP_PATH})
  message(FATAL_ERROR "Set HIP_PATH to the TheRock/HIP SDK root (see docs/WINDOWS_NPU_PORT.md)")
endif()
file(TO_CMAKE_PATH "$ENV{HIP_PATH}" MBUFO_HIP_ROOT)
# TheRock keeps clang under lib/llvm/bin (some builds ship it only as
# amdclang-cl.exe); the HIP SDK installer under bin.
foreach(candidate "${MBUFO_HIP_ROOT}/lib/llvm/bin/clang-cl.exe"
                  "${MBUFO_HIP_ROOT}/lib/llvm/bin/amdclang-cl.exe"
                  "${MBUFO_HIP_ROOT}/bin/clang-cl.exe")
  if (EXISTS "${candidate}")
    set(MBUFO_CLANG_CL "${candidate}")
    break()
  endif()
endforeach()
if (NOT MBUFO_CLANG_CL)
  message(FATAL_ERROR "No clang-cl.exe under HIP_PATH=${MBUFO_HIP_ROOT}")
endif()
set(CMAKE_C_COMPILER "${MBUFO_CLANG_CL}")
set(CMAKE_CXX_COMPILER "${MBUFO_CLANG_CL}")
set(CMAKE_HIP_COMPILER "${MBUFO_CLANG_CL}")
list(APPEND CMAKE_PREFIX_PATH "${MBUFO_HIP_ROOT}")
set(ROCM_PATH "${MBUFO_HIP_ROOT}" CACHE PATH "HIP runtime root")
