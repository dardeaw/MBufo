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
# Prefer clang/clang++ (GNU driver mode, the hipcc path) for every language:
# CMake rejects mixed clang/clang-cl frontends, and clang-cl's AMDGPU
# defaults make the GEMV kernels orders of magnitude slower on gfx11x
# under the Windows driver (measured: 212 tok/s Linux vs ~1 tok/s
# clang-cl; the GNU-mode build restores full speed). The MSVC STL/ABI is
# still targeted when vcvars has run, so host code is unaffected.
if (EXISTS "${MBUFO_HIP_ROOT}/lib/llvm/bin/clang++.exe")
  set(CMAKE_C_COMPILER "${MBUFO_HIP_ROOT}/lib/llvm/bin/clang.exe")
  set(CMAKE_CXX_COMPILER "${MBUFO_HIP_ROOT}/lib/llvm/bin/clang++.exe")
  set(CMAKE_HIP_COMPILER "${MBUFO_HIP_ROOT}/lib/llvm/bin/clang++.exe")
else()
  set(CMAKE_C_COMPILER "${MBUFO_CLANG_CL}")
  set(CMAKE_CXX_COMPILER "${MBUFO_CLANG_CL}")
  set(CMAKE_HIP_COMPILER "${MBUFO_CLANG_CL}")
endif()
# CMake 4.5's MT detection keys off the registry Windows SDK version and
# can miss mt.exe even when vcvars put Kits bin/<ver>/x64 on PATH (leaving
# CMAKE_MT-NOTFOUND and failing vs_link_exe's manifest RC pass). Locate the
# newest installed Kits x64 mt.exe explicitly.
if (WIN32 AND NOT CMAKE_MT)
  file(GLOB _mbufo_kits_bins
    "C:/Program Files (x86)/Windows Kits/10/bin/10.0.*/x64")
  if (_mbufo_kits_bins)
    list(SORT _mbufo_kits_bins)
    list(GET _mbufo_kits_bins -1 _mbufo_kits_bin)
    if (EXISTS "${_mbufo_kits_bin}/mt.exe")
      set(CMAKE_MT "${_mbufo_kits_bin}/mt.exe" CACHE FILEPATH
        "Manifest tool (mt.exe)" FORCE)
    endif()
  endif()
  unset(_mbufo_kits_bins)
  unset(_mbufo_kits_bin)
endif()
list(APPEND CMAKE_PREFIX_PATH "${MBUFO_HIP_ROOT}")
set(ROCM_PATH "${MBUFO_HIP_ROOT}" CACHE PATH "HIP runtime root")
# The GNU clang frontend (above) needs an RC compiler; locate the newest
# installed Kits x64 rc.exe like mt.exe above (PATH alone is unreliable).
if (WIN32 AND NOT CMAKE_RC_COMPILER)
  file(GLOB _mbufo_kits_rc_bins
    "C:/Program Files (x86)/Windows Kits/10/bin/10.0.*/x64")
  if (_mbufo_kits_rc_bins)
    list(SORT _mbufo_kits_rc_bins)
    list(GET _mbufo_kits_rc_bins -1 _mbufo_kits_rc_bin)
    if (EXISTS "${_mbufo_kits_rc_bin}/rc.exe")
      set(CMAKE_RC_COMPILER "${_mbufo_kits_rc_bin}/rc.exe" CACHE FILEPATH
        "Resource compiler (rc.exe)" FORCE)
    endif()
  endif()
  unset(_mbufo_kits_rc_bins)
  unset(_mbufo_kits_rc_bin)
endif()
