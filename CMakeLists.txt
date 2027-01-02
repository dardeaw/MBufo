cmake_minimum_required(VERSION 3.21)
project(mbufo LANGUAGES C CXX)
# Linux x86-64 is the production target (gfx1151 HIP + amdxdna NPU).
# Windows x86-64 is a supported NPU-only build target (HRX over the
# Windows MCDM/KMT provider; see docs/WINDOWS_NPU_PORT.md). Both share
# one source tree; platform differences live in src/core/platform/ leaves
# and in the NPU backend's CMake link rules below.
if (NOT (CMAKE_SYSTEM_NAME STREQUAL "Linux" OR CMAKE_SYSTEM_NAME STREQUAL "Windows")
    OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  message(FATAL_ERROR "MBufo requires Linux or Windows on x86-64 (production: Linux with an AMD gfx1150 to gfx1153 GPU; Windows: NPU-only, -DENGINE_ENABLE_HIP=OFF)")
endif()
if (WIN32)
  # Declared before any subdirectory: windows.h must never define the
  # min/max macros that break std::min/std::max and device headers.
  # PSAPI_VERSION=2 resolves GetProcessMemoryInfo through kernel32.
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN PSAPI_VERSION=2)
endif()
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
option(BUILD_TESTING "Build correctness tests" OFF)
option(MBUFO_BUILD_TOOLS "Build development benchmarks and tuning tools" OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# Single version source: version.txt. --version (MBUFO_RELEASE_VERSION),
# the generated build header (kGitTag/build_sha), and the self-update
# check all derive from it, so they cannot disagree. FORCE is required:
# an existing build dir already caches the old default ("development"),
# and a plain CACHE set would silently keep it forever. When
# version.txt is present it always wins; command-line -D overrides are
# only honored on trees without version.txt.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/version.txt")
  file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/version.txt" _mbufo_version_file LIMIT_COUNT 1)
  string(STRIP "${_mbufo_version_file}" _mbufo_version_file)
endif()
if(_mbufo_version_file)
  set(MBUFO_RELEASE_VERSION "${_mbufo_version_file}" CACHE STRING "MBufo release version" FORCE)
else()
  set(MBUFO_RELEASE_VERSION "development" CACHE STRING "MBufo release version")
endif()
set(MBUFO_REVISION "unknown" CACHE STRING "MBufo source revision")
if(MBUFO_REVISION STREQUAL "unknown")
  execute_process(
    COMMAND git -C "${CMAKE_CURRENT_SOURCE_DIR}" rev-parse --short=8 HEAD
    OUTPUT_VARIABLE _mbufo_revision_git
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
    RESULT_VARIABLE _mbufo_revision_rc)
  if(_mbufo_revision_rc EQUAL 0 AND _mbufo_revision_git)
    set(MBUFO_REVISION "${_mbufo_revision_git}" CACHE STRING "MBufo source revision" FORCE)
  endif()
endif()
include_directories(${CMAKE_SOURCE_DIR})

# Reuse the compiler cache whenever it is installed, as the CPU check
# derivations do. HIP kernels stay uncached: hipcc drive files and bitcode
# paths need their own hit-rate measurement before they join the cache.
find_program(MBUFO_CCACHE_PROGRAM NAMES ccache)
if (MBUFO_CCACHE_PROGRAM)
  set(CMAKE_C_COMPILER_LAUNCHER "${MBUFO_CCACHE_PROGRAM}")
  set(CMAKE_CXX_COMPILER_LAUNCHER "${MBUFO_CCACHE_PROGRAM}")
  message(STATUS "mbufo: compiling C and CXX through ${MBUFO_CCACHE_PROGRAM}")
else()
  message(STATUS "mbufo: ccache not found, compiling without a launcher")
endif()

# Platform leaves: mapped files, fs and page management. *_posix.cpp on
# Linux, *_windows.cpp on Windows (docs/WINDOWS_NPU_PORT.md). Always built
# (not HIP-gated) so Windows NPU-only builds link the same leaves; the HIP
# memory library links this instead of compiling its own copies.
if (WIN32)
  set(MBUFO_PLATFORM_FS_SRC src/core/platform/fs_windows.cpp)
  set(MBUFO_PLATFORM_PAGES_SRC src/core/platform/pages_windows.cpp)
else()
  set(MBUFO_PLATFORM_FS_SRC src/core/platform/fs_posix.cpp)
  set(MBUFO_PLATFORM_PAGES_SRC src/core/platform/pages_posix.cpp)
endif()
add_library(mbufo_platform STATIC
  src/core/platform/mapped_file.cpp
  ${MBUFO_PLATFORM_FS_SRC}
  ${MBUFO_PLATFORM_PAGES_SRC})
target_include_directories(mbufo_platform PUBLIC ${PROJECT_SOURCE_DIR})
if (BUILD_TESTING)
  target_compile_options(mbufo_platform PRIVATE
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-UNDEBUG>)
endif()

# Windows bring-up builds only the platform leaves and their smoke test
# before the full tree is ported (mirrors upstream gufo's
# GUFO_PLATFORM_ONLY). Configure with -DMBUFO_PLATFORM_ONLY=ON.
option(MBUFO_PLATFORM_ONLY
  "Build only the platform leaves and their smoke test" OFF)
if (MBUFO_PLATFORM_ONLY)
  find_package(Threads REQUIRED)
  if (BUILD_TESTING)
    include(CTest)
    add_executable(mbufo_platform_smoke
      tests/platform/platform_smoke.cpp)
    target_link_libraries(mbufo_platform_smoke PRIVATE
      mbufo_platform Threads::Threads)
    add_test(NAME mbufo_platform_smoke COMMAND mbufo_platform_smoke)
  endif()
  return()
endif()

find_package(ICU REQUIRED COMPONENTS uc i18n)
find_package(Threads REQUIRED)
find_package(CURL REQUIRED)
find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)
find_package(PkgConfig REQUIRED)
# Windows has no system pkg-config; vcpkg installs pkgconf under the
# toolchain's installed tree. Locate it before the first pkg_check_modules.
if (WIN32 AND NOT PKG_CONFIG_EXECUTABLE AND DEFINED VCPKG_INSTALLED_DIR
    AND DEFINED VCPKG_TARGET_TRIPLET)
  find_program(PKG_CONFIG_EXECUTABLE NAMES pkg-config pkgconf
    PATHS "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/tools/pkgconf/bin"
    NO_DEFAULT_PATH)
endif()
if (WIN32 AND NOT PKG_CONFIG_EXECUTABLE)
  # Fall back to PATH (MinGW-w64 ships pkgconf.exe; the vcpkg pkgconf port
  # does not build for x64-mingw-static as of 2026-12).
  find_program(PKG_CONFIG_EXECUTABLE NAMES pkg-config pkgconf)
endif()
pkg_check_modules(WEBP REQUIRED IMPORTED_TARGET libwebp)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
set(MBUFO_FFMPEG_EXECUTABLE "ffmpeg" CACHE STRING
  "FFmpeg executable used for generated media")
set(MBUFO_FFPROBE_EXECUTABLE "ffprobe" CACHE STRING
  "FFprobe executable used to validate generated media")

# --- Target auto-detection: one source package, three chip families ---
# The build host identifies the chip; defaults follow. Override with
# -DMBUFO_TARGET_CHIP=strix-halo|strix-point|kraken-point (or directly with
# -DENGINE_ENABLE_HIP / -DCMAKE_HIP_ARCHITECTURES):
#   Strix Halo   (Ryzen AI Max, gfx1151): HIP gfx1151 where available.
#   Strix Point  (Ryzen AI 9 HX 3xx / AI 9 3xx, gfx1150): HIP gfx1150.
#   Kraken Point (Ryzen AI 7 350 class, gfx1152): HIP gfx1152 — the HIP
#     kernels share the gfx1150/gfx1151 RDNA3.5 code paths.
# Windows defaults to NPU-only in this port (HIP is opt-in experimental,
# see below and docs/WINDOWS_NPU_PORT.md).
set(MBUFO_TARGET_CHIP "auto" CACHE STRING
  "Chip family: auto|strix-halo|strix-point|kraken-point")
set_property(CACHE MBUFO_TARGET_CHIP PROPERTY
  STRINGS auto strix-halo strix-point kraken-point)
if (MBUFO_TARGET_CHIP STREQUAL "auto")
  set(_mbufo_chip_name "")
  if (WIN32)
    execute_process(
      COMMAND reg query "HKLM\\HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0" /v ProcessorNameString
      OUTPUT_VARIABLE _mbufo_chip_name OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET)
  elseif (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND EXISTS "/proc/cpuinfo")
    file(STRINGS "/proc/cpuinfo" _mbufo_cpu REGEX "model name")
    if (_mbufo_cpu)
      list(GET _mbufo_cpu 0 _mbufo_chip_name)
    endif()
  endif()
  string(TOUPPER "${_mbufo_chip_name}" _mbufo_chip_upper)
  if (_mbufo_chip_upper MATCHES "RYZEN AI MAX")
    set(MBUFO_TARGET_CHIP_RESOLVED "strix-halo")
  elseif (_mbufo_chip_upper MATCHES "RYZEN AI 9 HX|RYZEN AI 9 3")
    set(MBUFO_TARGET_CHIP_RESOLVED "strix-point")
  elseif (_mbufo_chip_upper MATCHES "RYZEN AI [75] (PRO )?(350|340)|RYZEN AI 7 3[0-9]0")
    set(MBUFO_TARGET_CHIP_RESOLVED "kraken-point")
  elseif (_mbufo_chip_upper MATCHES "100-000000713")
    # Engineering-sample OPN for the Ryzen AI 7 350 (Kraken Point) unit:
    # its CPU string carries no "Ryzen AI" marketing name.
    set(MBUFO_TARGET_CHIP_RESOLVED "kraken-point")
  else()
    # Unknown host: keep the production default (Linux gfx1151). Windows
    # builds are NPU-only regardless of chip, so this only affects the
    # reported default HIP architecture on Linux.
    set(MBUFO_TARGET_CHIP_RESOLVED "strix-halo")
  endif()
  message(STATUS "mbufo: auto-detected chip '${_mbufo_chip_name}' -> ${MBUFO_TARGET_CHIP_RESOLVED}")
else()
  set(MBUFO_TARGET_CHIP_RESOLVED "${MBUFO_TARGET_CHIP}")
endif()
if (MBUFO_TARGET_CHIP_RESOLVED STREQUAL "strix-point")
  set(_mbufo_default_hip_arch "gfx1150")
elseif (MBUFO_TARGET_CHIP_RESOLVED STREQUAL "kraken-point")
  set(_mbufo_default_hip_arch "gfx1152")
else()
  set(_mbufo_default_hip_arch "gfx1151")
endif()
if (WIN32)
  set(_mbufo_default_hip "OFF")
else()
  set(_mbufo_default_hip "ON")
endif()
message(STATUS "mbufo: target chip ${MBUFO_TARGET_CHIP_RESOLVED} on ${CMAKE_SYSTEM_NAME} (HIP default ${_mbufo_default_hip}, arch ${_mbufo_default_hip_arch})")

# CPU-only builds exist for host checks; production targets gfx1151 only.
option(ENGINE_ENABLE_HIP "Build the HIP backend (gfx1150 to gfx1153)" ${_mbufo_default_hip})
# Experimental Windows HIP (gfx1152 Kraken / gfx1150 Strix Point / gfx1151
# Halo via a TheRock dist in HIP_PATH): the kernels target the gfx1150/
# gfx1151 RDNA3.5 code paths, so gfx1152 is validation-in-progress, not
# production. The supported Windows configuration remains NPU-only.
option(MBUFO_WINDOWS_HIP_EXPERIMENTAL
  "Allow experimental HIP builds on Windows (TheRock dist required)" OFF)
if (WIN32 AND ENGINE_ENABLE_HIP AND NOT MBUFO_WINDOWS_HIP_EXPERIMENTAL)
  message(FATAL_ERROR "Windows builds are NPU-only unless the experimental HIP path is enabled: configure with -DENGINE_ENABLE_HIP=OFF, or -DMBUFO_WINDOWS_HIP_EXPERIMENTAL=ON with a TheRock dist in HIP_PATH (see docs/WINDOWS_NPU_PORT.md)")
endif()
if (WIN32 AND ENGINE_ENABLE_HIP)
  message(STATUS "mbufo: EXPERIMENTAL Windows HIP build (arch ${CMAKE_HIP_ARCHITECTURES})")
endif()
# Windows: the driver-reported gcnArchName can differ from the CPU-name
# mapping above (e.g. Radeon 860M "Strix Point" reports gfx1152, and
# kernels built for the wrong arch are rejected by the driver:
# hipErrorInvalidKernelImage). When MBUFO_HIP_ARCH is unset, probe the
# device at configure time and prefer its reported arch.
if (WIN32 AND ENGINE_ENABLE_HIP AND NOT DEFINED ENV{MBUFO_HIP_ARCH} AND DEFINED ENV{HIP_PATH})
  find_program(_mbufo_probe_cc NAMES clang++.exe amdclang++.exe
    HINTS "$ENV{HIP_PATH}/lib/llvm/bin" "$ENV{HIP_PATH}/bin" NO_CACHE)
  if (_mbufo_probe_cc)
    set(_mbufo_probe_exe "${CMAKE_BINARY_DIR}/mbufo_arch_probe.exe")
    execute_process(
      COMMAND ${_mbufo_probe_cc} -x hip --offload-arch=gfx1151 -std=c++17
              -I "$ENV{HIP_PATH}/include"
              "${CMAKE_CURRENT_SOURCE_DIR}/cmake/mbufo_arch_probe.cpp"
              -o ${_mbufo_probe_exe} -L "$ENV{HIP_PATH}/lib" -lamdhip64
      RESULT_VARIABLE _mbufo_probe_build_rc
      OUTPUT_QUIET ERROR_QUIET TIMEOUT 300)
    if (_mbufo_probe_build_rc EQUAL 0 AND EXISTS ${_mbufo_probe_exe})
      execute_process(
        COMMAND ${_mbufo_probe_exe}
        ENVIRONMENT "PATH=$ENV{HIP_PATH}/bin;$ENV{PATH}"
        OUTPUT_VARIABLE _mbufo_probe_arch
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _mbufo_probe_run_rc TIMEOUT 60)
      if (_mbufo_probe_run_rc EQUAL 0 AND _mbufo_probe_arch MATCHES "^gfx115[0-3]$")
        message(STATUS "mbufo: probed HIP arch ${_mbufo_probe_arch} (device-reported, overrides CPU-name default ${_mbufo_default_hip_arch})")
        set(_mbufo_default_hip_arch "${_mbufo_probe_arch}")
      endif()
    endif()
  endif()
endif()
set(CMAKE_HIP_ARCHITECTURES ${_mbufo_default_hip_arch} CACHE STRING "HIP architecture")
# gfx1150 (Strix Point) / gfx1152 (Kraken Point) kernels share the gfx1151
# RDNA3.5 code paths behind __gfx115x__ guards; a fat binary may carry any
# combination of these targets.
if (ENGINE_ENABLE_HIP AND NOT CMAKE_HIP_ARCHITECTURES MATCHES "^gfx115[0-3](;gfx115[0-3])*$")
  message(FATAL_ERROR "CMAKE_HIP_ARCHITECTURES must list only gfx1150, gfx1151, gfx1152 and gfx1153, separated by semicolons")
endif()
# Standard ROCm installations; custom prefixes use CMAKE_PREFIX_PATH.
if (EXISTS /opt/rocm)
  list(APPEND CMAKE_PREFIX_PATH /opt/rocm)
endif()

if (ENGINE_ENABLE_HIP)
  enable_language(HIP)
  find_package(hip REQUIRED)
  find_package(hipblas REQUIRED)
  find_package(hipblaslt REQUIRED)
  find_package(rocblas REQUIRED)
  find_path(HIPCUB_INCLUDE_DIR hipcub/hipcub.hpp REQUIRED)
  find_path(ROCPRIM_INCLUDE_DIR rocprim/rocprim.hpp REQUIRED)
  find_path(ROCWMMA_INCLUDE_DIR rocwmma/rocwmma.hpp REQUIRED)
  message(STATUS "mbufo: HIP target ${CMAKE_HIP_ARCHITECTURES}")
endif()

if (ENGINE_ENABLE_HIP)
  add_subdirectory(src/models/deepseek_v4_flash)
  add_subdirectory(src/models/deepseek41flash)
  add_subdirectory(src/models/hy4_flash)
endif()

# Qwen3.8-Flash-Next — model-private CPU reference plus ROCm runtime.
add_subdirectory(src/models/qwen38_flash_next)

# Qwen3-TTS — CPU reference + HIP kernels (CustomVoice 12Hz).
add_subdirectory(src/models/qwen3_tts)

# Qwen3-ASR — model-private 1.7B speech recognition runtime.
add_subdirectory(src/models/qwen3_asr)

# Shared Qwen HIP kernels (eager) + YuE2 music generation.
add_subdirectory(src/models/yue2)
if (ENGINE_ENABLE_HIP)
  add_subdirectory(src/families/qwen/eager)
  add_subdirectory(src/families/qwen/kernels)
endif()

# Compiler warnings and sanitizers
option(MBUFO_ENABLE_WARNINGS "Enable compiler warnings" ON)
option(MBUFO_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

if (MBUFO_ENABLE_WARNINGS)
  if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
  elseif (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    add_compile_options(/W4)
  endif()
endif()

if (MBUFO_ENABLE_SANITIZERS AND NOT WIN32)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
elseif (MBUFO_ENABLE_SANITIZERS)
  message(WARNING "mbufo: sanitizers are not supported on Windows; ignoring MBUFO_ENABLE_SANITIZERS")
endif()

add_subdirectory(src/cache)
add_subdirectory(src/mem)

if (ENGINE_ENABLE_HIP)
  add_library(mbufo_hip_host STATIC src/core/hip/host_allocations.cpp)
  target_link_libraries(mbufo_hip_host PUBLIC hip::host)
  target_include_directories(mbufo_hip_host PUBLIC ${PROJECT_SOURCE_DIR})
  add_library(mbufo_cache_hip STATIC
    src/core/hip/committed_backing.cpp
    src/core/hip/staging.cpp
    src/core/hip/transfer_pool.cpp)
  target_link_libraries(mbufo_cache_hip PUBLIC mbufo_cache mbufo_hip_host hip::host)
  if (BUILD_TESTING)
    target_compile_options(mbufo_cache_hip PRIVATE -UNDEBUG)
  endif()
  add_library(mbufo_mem_hip STATIC
    src/core/hip/state_region.cpp
    src/core/hip/state_page_pool.cpp
    src/core/hip/scratch_arena.cpp
    src/core/hip/state_lendable_range.cpp
    src/core/hip/state_shared_page.cpp
    src/core/hip/session_state.cpp
    src/core/hip/address_space.cpp
    src/core/hip/remap_barrier_device.cpp
    src/core/hip/expert_stream/store.cpp
    src/core/platform/publish.cpp)
  target_link_libraries(mbufo_mem_hip PUBLIC mbufo_mem mbufo_platform mbufo_hip_host hip::host)
  target_include_directories(mbufo_mem_hip PUBLIC ${PROJECT_SOURCE_DIR})
  target_compile_definitions(mbufo_mem_hip PUBLIC ENGINE_ENABLE_HIP=1)
  if (BUILD_TESTING)
    target_compile_options(mbufo_mem_hip PRIVATE -UNDEBUG)
  endif()
  if (MBUFO_BUILD_TOOLS)
    add_executable(cache_idle_spill_bench tests/cache/idle_spill_bench.cpp)
    target_link_libraries(cache_idle_spill_bench PRIVATE mbufo_cache_hip)
    add_executable(cache_backing_bench tests/cache/backing_bench.cpp)
    target_link_libraries(cache_backing_bench PRIVATE mbufo_cache_hip)
    add_executable(cache_streaming_bench tests/cache/streaming_bench.cpp)
    target_link_libraries(cache_streaming_bench PRIVATE mbufo_cache_hip)
  endif()
endif()

if (ENGINE_ENABLE_HIP)
  # Shared blocked-KV codecs and attention kernels, extracted verbatim from
  # the flash-next ROCm backend. Same HIP dialect as the QFN kernels; the
  # wave32 shuffles mean no -mwavefrontsize64.
  add_library(mbufo_core_blocked_kv STATIC
    src/core/compute/attention/blocked_kv.hip.cpp
    src/core/compute/attention/blocked_wmma.hip.cpp
    src/core/compute/attention/blocked_splitk.hip.cpp
    src/core/compute/attention/mixed_batch_attn.hip.cpp
    src/core/compute/attention/fused_fa_gqa128.hip.cpp
    src/core/compute/attention/flash_wmma_gqa.hip.cpp
    src/core/compute/attention/flash_wmma_bias.hip.cpp
    src/core/compute/attention/flash_wmma_splitk.hip.cpp
    src/core/compute/attention/flash_wmma_large.hip.cpp
    src/core/compute/attention/flash_f16_dense.hip.cpp
    src/core/compute/attention/flash_sink.hip.cpp
    src/core/compute/attention/flash_blas.hip.cpp
    src/core/compute/attention/attention_dispatcher.hpp
    src/core/compute/attention/flash_f16_dense.hpp)
  set_source_files_properties(
    src/core/compute/attention/blocked_kv.hip.cpp
    src/core/compute/attention/blocked_wmma.hip.cpp
    src/core/compute/attention/blocked_splitk.hip.cpp
    src/core/compute/attention/mixed_batch_attn.hip.cpp
    src/core/compute/attention/fused_fa_gqa128.hip.cpp
    src/core/compute/attention/flash_wmma_gqa.hip.cpp
    src/core/compute/attention/flash_wmma_bias.hip.cpp
    src/core/compute/attention/flash_wmma_splitk.hip.cpp
    src/core/compute/attention/flash_wmma_large.hip.cpp
    src/core/compute/attention/flash_f16_dense.hip.cpp
    src/core/compute/attention/flash_sink.hip.cpp
    src/core/compute/attention/flash_blas.hip.cpp PROPERTIES LANGUAGE HIP)
  set_target_properties(mbufo_core_blocked_kv PROPERTIES
    HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON)
  target_compile_definitions(mbufo_core_blocked_kv PRIVATE ENGINE_ENABLE_HIP=1)
  target_compile_options(mbufo_core_blocked_kv PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_include_directories(mbufo_core_blocked_kv PUBLIC ${PROJECT_SOURCE_DIR})
  target_include_directories(mbufo_core_blocked_kv SYSTEM PUBLIC
    ${HIPCUB_INCLUDE_DIR}
    ${ROCPRIM_INCLUDE_DIR}
    ${ROCWMMA_INCLUDE_DIR})
  target_link_libraries(mbufo_core_blocked_kv PUBLIC hip::host roc::hipblas)
endif()

if (ENGINE_ENABLE_HIP)
  # Shared decode GEMV / fused-MoE kernels (Phase B): gemma4 Wave32 sdot4
  # base, 27B block shapes, flash-next SmallGemm + MoE epilogue. Same HIP
  # dialect as the blocked-KV lib; the wave32 shuffles mean no
  # -mwavefrontsize64.
  add_library(mbufo_core_gemm STATIC
    src/core/compute/gemm/gemv_narrow_q8.hip
    src/core/compute/gemm/quantize_q8_1.hip
    src/core/compute/gemm/gemv_wave32_sdot4.hip
    src/core/compute/gemm/moe_fused.hip
    src/core/compute/gemm/w8a8_wmma.hip
    src/core/compute/gemm/hipblaslt_runner.hip
    src/core/compute/gemm/w8a8_tiled.hip
    src/core/compute/gemm/dense_f16.hip
    src/core/compute/gemm/dequant_rows.hip
    src/core/compute/gemm/host_dequant.hip
    src/core/compute/gemm/quant_dispatch.hip
    src/core/compute/gemm/wmma_tiled_gemm.hip
    src/core/compute/gemm/gemv_multi_wmma.hip
    src/core/compute/gemm/gemv_q8_multi.hip
    src/core/compute/gemm/gemv_single_k.hip
    src/core/compute/gemm/gemv_narrow_quant.hip
    src/core/compute/gemm/routed_moe.hip
    src/core/compute/gemm/moe_decode_kq.hip
    src/core/compute/gemm/moe_decode_wave.hip
    src/core/compute/gemm/trellis_moe.hip
    src/core/compute/gemm/router_gemv.hip
    src/core/compute/gemm/argmax.hip
    src/core/compute/gemm/topk.hip
    src/core/compute/pooling/pooling_norm.hip
    src/core/compute/gemm/gemm.hpp
    src/core/compute/gemm/gemm_device.cuh
    src/core/compute/gemm/gemm_dispatcher.hpp
    src/core/compute/gemm/hipblaslt_runner.hpp)
  set_source_files_properties(
    src/core/compute/gemm/gemv_narrow_q8.hip
    src/core/compute/gemm/quantize_q8_1.hip
    src/core/compute/gemm/gemv_wave32_sdot4.hip
    src/core/compute/gemm/moe_fused.hip
    src/core/compute/gemm/w8a8_wmma.hip
    src/core/compute/gemm/hipblaslt_runner.hip
    src/core/compute/gemm/w8a8_tiled.hip
    src/core/compute/gemm/dense_f16.hip
    src/core/compute/gemm/dequant_rows.hip
    src/core/compute/gemm/host_dequant.hip
    src/core/compute/gemm/quant_dispatch.hip
    src/core/compute/gemm/wmma_tiled_gemm.hip
    src/core/compute/gemm/gemv_multi_wmma.hip
    src/core/compute/gemm/gemv_q8_multi.hip
    src/core/compute/gemm/gemv_single_k.hip
    src/core/compute/gemm/gemv_narrow_quant.hip
    src/core/compute/gemm/routed_moe.hip
    src/core/compute/gemm/moe_decode_kq.hip
    src/core/compute/gemm/moe_decode_wave.hip
    src/core/compute/gemm/trellis_moe.hip
    src/core/compute/gemm/router_gemv.hip
    src/core/compute/gemm/argmax.hip
    src/core/compute/gemm/topk.hip
    src/core/compute/pooling/pooling_norm.hip PROPERTIES LANGUAGE HIP)
  # The Wave64 WMMA instantiation needs wavefrontsize64 (the same per-file
  # flag the model libs use for their WMMA TUs); this file holds no wave32
  # shuffles. The scalar tail kernel is wave-size agnostic.
  set_source_files_properties(
    src/core/compute/gemm/w8a8_wmma.hip PROPERTIES COMPILE_OPTIONS
    "-mwavefrontsize64")
  set_target_properties(mbufo_core_gemm PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
  target_compile_definitions(mbufo_core_gemm PRIVATE ENGINE_ENABLE_HIP=1)
  target_compile_options(mbufo_core_gemm PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_include_directories(mbufo_core_gemm PUBLIC ${PROJECT_SOURCE_DIR})
  target_include_directories(mbufo_core_gemm SYSTEM PUBLIC
    ${HIPCUB_INCLUDE_DIR}
    ${ROCPRIM_INCLUDE_DIR}
    ${ROCWMMA_INCLUDE_DIR})
  target_link_libraries(mbufo_core_gemm PUBLIC hip::host roc::hipblaslt roc::hipblas)
endif()

add_library(mbufo_diagnostics STATIC
  src/core/diagnostics/gpu_queues.cpp
  src/core/diagnostics/linux_sysfs.cpp
  src/core/diagnostics/system_inventory.cpp
  src/core/diagnostics/compatibility.cpp
  src/core/diagnostics/fingerprint.cpp
  src/core/diagnostics/artifact_validator.cpp
  src/core/diagnostics/allocation_benchmark.cpp
  src/core/diagnostics/bandwidth.cpp
  src/core/hip/bandwidth.cpp
  src/core/diagnostics/report.cpp
  src/cli/diagnose/diagnose.cpp
)
target_include_directories(mbufo_diagnostics PUBLIC ${CMAKE_SOURCE_DIR})
target_compile_definitions(mbufo_diagnostics PRIVATE
  MBUFO_REVISION="${MBUFO_REVISION}")

if (ENGINE_ENABLE_HIP)
  target_sources(mbufo_diagnostics PRIVATE
    src/core/hip/allocation_benchmark.hip)
  target_compile_definitions(mbufo_diagnostics PRIVATE ENGINE_ENABLE_HIP=1)
  target_link_libraries(mbufo_diagnostics PRIVATE hip::host roc::hipblas roc::rocblas)
endif()

add_library(mbufo_core STATIC
  src/core/platform/net.cpp
  src/core/platform/shutdown_signal.cpp
  src/core/platform/publish.cpp
  src/core/platform/os_info.cpp
  src/core/platform/device_memory.cpp
  src/core/image.cpp
  src/core/image_resize.cpp
  src/core/crypto/sha256.cpp
  src/core/gguf_reader.cpp
  src/core/gguf_identity.cpp
  src/core/json_constraint.cpp
  src/core/json_schema_lexeme.cpp
  src/core/json_schema_regex.cpp
  src/core/sampling.cpp
  src/models/minimax_h3/audio_vae.cpp
  src/models/minimax_h3/denoiser.cpp
  src/models/minimax_h3/dit.cpp
  src/models/minimax_h3/generation.cpp
  src/models/minimax_h3/json.cpp
  src/models/minimax_h3/media.cpp
  src/models/minimax_h3/prompt_encoder.cpp
  src/models/minimax_h3/runtime.cpp
  src/models/minimax_h3/sampling.cpp
  src/models/minimax_h3/sha256.cpp
  src/models/minimax_h3/tokenizer.cpp
  src/models/minimax_h3/video_vae.cpp
  src/testing/compare/logit_comparator.cpp
  src/eval/dataset.cpp
  src/eval/extract.cpp
  src/eval/regrade.cpp
  src/core/hip/hipblaslt_plan_database.cpp
  src/core/quant/ggml_dequant.cpp
  src/core/quant/ggml_gemm.cpp
  src/core/engine/engine_registry.cpp
  src/core/engine/moe_contract.cpp
  src/core/engine/attention_contract.cpp
  src/core/engine/continuation_contract.cpp
  src/core/compute/npu/npu_prefix_cache.cpp
)
target_include_directories(mbufo_core PUBLIC ${CMAKE_SOURCE_DIR})
target_compile_definitions(mbufo_core PRIVATE
  MBUFO_FFMPEG_EXECUTABLE="${MBUFO_FFMPEG_EXECUTABLE}"
  MBUFO_FFPROBE_EXECUTABLE="${MBUFO_FFPROBE_EXECUTABLE}")
target_link_libraries(mbufo_core PUBLIC mbufo_platform mbufo_cache ICU::uc ICU::i18n
  Threads::Threads PNG::PNG JPEG::JPEG PkgConfig::WEBP CURL::libcurl
  OpenSSL::Crypto)
if (WIN32)
  # Winsock for net.cpp/http_server; MinGW links ws2_32 by default, MSVC
  # requires it explicitly.
  target_link_libraries(mbufo_core PUBLIC ws2_32 dxgi pdh)
endif()

add_subdirectory(src/models/qwen)
add_subdirectory(src/models/qwen_image_21)
add_subdirectory(src/models/gemma4)
add_subdirectory(src/models/bge_m3)
add_subdirectory(src/models/embeddinggemma2)
add_subdirectory(src/models/bge_reranker)
add_subdirectory(src/models/qwen_reranker)
add_subdirectory(src/models/llama)
add_subdirectory(src/models/flint)
add_subdirectory(src/models/laguna)
add_subdirectory(src/models/inkling)
add_subdirectory(src/models/glimmer)
add_subdirectory(src/models/nemochonk)
add_subdirectory(src/models/gptoss)
add_subdirectory(src/models/lfm3)

target_link_libraries(mbufo_qwen3_tts PUBLIC mbufo_core)
if (ENGINE_ENABLE_HIP)
  target_link_libraries(mbufo_deepseek_v4_flash PUBLIC mbufo_core)
endif()

find_package(OpenMP)
if (OpenMP_CXX_FOUND)
  target_link_libraries(mbufo_core PUBLIC OpenMP::OpenMP_CXX)
endif()

if (ENGINE_ENABLE_HIP)
  # HIP device code is -O3 across production libraries; dit.hip previously
  # carried a stray per-file -O2 that silently downgraded its kernels.
  target_sources(mbufo_core PRIVATE
    src/models/minimax_h3/audio_vae.hip
    src/models/minimax_h3/denoiser.hip
    src/models/minimax_h3/dit.hip
    src/models/minimax_h3/dense.hip
    src/models/minimax_h3/runtime_hip.cpp
    src/models/minimax_h3/prompt_encoder.hip
    src/models/minimax_h3/sampling.hip
    src/models/minimax_h3/video_vae.hip
    src/models/minimax_h3/attention.hip
    src/core/hip/snapshot_copy.hip
    src/core/hip/weight_upload.cpp
    src/core/speculative/speculative_verifier.cpp
  )
  target_compile_definitions(mbufo_core PUBLIC ENGINE_ENABLE_HIP=1)
  # HIP device code is -O3 in every production library (same options as
  # mbufo_core_blocked_kv / mbufo_core_gemm). Without this, the MiniMax H3
  # .hip TUs and snapshot_copy.hip silently compiled at RelWithDebInfo's
  # -O2; dit.hip even carried a stray per-file -O2 on top.
  # -O3 only, deliberately without -ffast-math: prefill_norm's cached
  # RMSNorm reduction is required to round identically at every batch
  # width (serial vs batched DFlash contexts compare bit-exact), and
  # -ffast-math reassociates that reduction. The other production HIP
  # libraries keep their existing -ffast-math.
  target_compile_options(mbufo_core PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-Wno-unused-command-line-argument>)
  target_include_directories(mbufo_core SYSTEM PRIVATE
    ${HIPCUB_INCLUDE_DIR}
    ${ROCPRIM_INCLUDE_DIR})
  target_link_libraries(mbufo_core PUBLIC mbufo_hip_host hip::host roc::hipblas
    roc::hipblaslt roc::rocblas)
endif()

# XDNA2 NPU backend (Linux: amdxdna via libhrx.so.0; Windows: MCDM/KMT
# via hrx.dll — same hrx_cpp surface, see docs/WINDOWS_NPU_PORT.md).
# Default ON: the NPU serves ASR/TTS/vision/embedding/reranking/image and
# the NPU+CPU chat paths across the tree, so Windows users get it out of
# the box once the open-source FastFlow SDK (hrx headers + libhrx) is
# installed: SDK dirs auto-fill from FASTFLOW_SDK_DIR below. A missing
# SDK warns loudly with install guidance and disables the NPU backend
# for that build only -- never a silent GPU-only build, and never a
# broken configure on SDK-less machines (CI). Opt out explicitly with
# -DMBUFO_ENABLE_NPU=OFF.
option(MBUFO_ENABLE_NPU "Build the XDNA2 NPU backend (needs FastFlow SDK)" ON)
set(MBUFO_NPU_INCLUDE_DIR "" CACHE PATH
  "FastFlow SDK include dir holding hrx_cpp/ and npu_utils/")
set(MBUFO_NPU_HRX_INCLUDE_DIR "" CACHE PATH
  "FastFlow runtime include dir holding hrx/hrx_runtime.h and hrx_amdxdna.h")
set(MBUFO_NPU_LIB_DIR "" CACHE PATH "Directory containing libhrx.so.0 (Linux) or hrx.lib/hrx.dll (Windows)")
if (MBUFO_ENABLE_NPU)
  # Auto-fill unset SDK dirs from FASTFLOW_SDK_DIR (documented install:
  # extract the FastFlow SDK release and point the env var at its root).
  if (NOT "$ENV{FASTFLOW_SDK_DIR}" STREQUAL "")
    if (MBUFO_NPU_HRX_INCLUDE_DIR STREQUAL ""
        AND EXISTS "$ENV{FASTFLOW_SDK_DIR}/include")
      set(MBUFO_NPU_HRX_INCLUDE_DIR "$ENV{FASTFLOW_SDK_DIR}/include"
        CACHE PATH "FastFlow runtime include dir" FORCE)
    endif()
    if (MBUFO_NPU_LIB_DIR STREQUAL ""
        AND EXISTS "$ENV{FASTFLOW_SDK_DIR}/lib")
      set(MBUFO_NPU_LIB_DIR "$ENV{FASTFLOW_SDK_DIR}/lib"
        CACHE PATH "FastFlow lib dir" FORCE)
    endif()
    if (MBUFO_NPU_INCLUDE_DIR STREQUAL "")
      if (EXISTS "$ENV{FASTFLOW_SDK_DIR}/share/fastflow-sdk/gemma4e/src/include")
        set(MBUFO_NPU_INCLUDE_DIR
          "$ENV{FASTFLOW_SDK_DIR}/share/fastflow-sdk/gemma4e/src/include"
          CACHE PATH "FastFlow SDK include dir" FORCE)
      elseif (EXISTS "$ENV{FASTFLOW_SDK_DIR}/include")
        set(MBUFO_NPU_INCLUDE_DIR "$ENV{FASTFLOW_SDK_DIR}/include"
          CACHE PATH "FastFlow SDK include dir" FORCE)
      endif()
    endif()
  endif()
  if (MBUFO_NPU_INCLUDE_DIR STREQUAL ""
      OR MBUFO_NPU_HRX_INCLUDE_DIR STREQUAL ""
      OR MBUFO_NPU_LIB_DIR STREQUAL "")
    if (NOT "$ENV{FASTFLOW_SDK_DIR}" STREQUAL "")
      # User pointed at an SDK that is incomplete: hard error.
      message(FATAL_ERROR
        "FASTFLOW_SDK_DIR is set to '$ENV{FASTFLOW_SDK_DIR}' but the "
        "FastFlow SDK dirs (include/, lib/, share/fastflow-sdk/) were "
        "not found under it. Fix FASTFLOW_SDK_DIR or pass "
        "-DMBUFO_NPU_INCLUDE_DIR=... -DMBUFO_NPU_HRX_INCLUDE_DIR=... "
        "-DMBUFO_NPU_LIB_DIR=... explicitly. Details: "
        "docs/WINDOWS_NPU_PORT.md")
    endif()
    # No SDK installed: warn loudly with install guidance and build
    # without the NPU backend this time (never silent). Installing the
    # SDK and re-running cmake enables it automatically (default ON).
    message(WARNING
      "FastFlow SDK not found -- building WITHOUT the NPU backend. "
      "Install it (open source): download the FastFlow SDK release for "
      "this platform, extract it to an ASCII path, set "
      "FASTFLOW_SDK_DIR=<sdk root> and re-run cmake (the three SDK dirs "
      "are then picked up automatically and NPU stays ON), or pass "
      "-DMBUFO_NPU_INCLUDE_DIR=... -DMBUFO_NPU_HRX_INCLUDE_DIR=... "
      "-DMBUFO_NPU_LIB_DIR=... explicitly. Details: "
      "docs/WINDOWS_NPU_PORT.md. To silence this warning: "
      "-DMBUFO_ENABLE_NPU=OFF")
    set(MBUFO_ENABLE_NPU OFF)
  endif()
  if (MBUFO_ENABLE_NPU)
  add_library(mbufo_npu STATIC src/core/compute/npu/npu_device_hrx.cpp)
  # npu_slice_prefill.cpp needs the HIP headers; only HIP engines call it.
  if (ENGINE_ENABLE_HIP)
    target_sources(mbufo_npu PRIVATE src/core/compute/npu/npu_slice_prefill.cpp)
  endif()
  target_include_directories(mbufo_npu PUBLIC
    ${MBUFO_NPU_INCLUDE_DIR} ${MBUFO_NPU_HRX_INCLUDE_DIR}
    ${MBUFO_NPU_HRX_INCLUDE_DIR}/hrx ${CMAKE_SOURCE_DIR})
  # MBUFO_ENABLE_NPU selects our seam; FLM_USE_HRX selects the HRX (amdxdna)
  # branch inside the FastFlow headers (without it they demand XRT headers,
  # which are not installed).
  target_compile_definitions(mbufo_npu PUBLIC MBUFO_ENABLE_NPU=1 FLM_USE_HRX=1)
  # Linux links libhrx.so.0 and finds it at runtime via rpath; Windows
  # links the hrx.lib import library and loads hrx.dll from beside the
  # executable (during development: SDK bin/ on PATH or beside the exe).
  if (WIN32)
    find_library(MBUFO_HRX_LIB NAMES hrx PATHS ${MBUFO_NPU_LIB_DIR}
      NO_DEFAULT_PATH)
  else()
    find_library(MBUFO_HRX_LIB NAMES libhrx.so.0 hrx PATHS ${MBUFO_NPU_LIB_DIR}
      NO_DEFAULT_PATH)
  endif()
  if (NOT MBUFO_HRX_LIB)
    message(FATAL_ERROR "libhrx not found under ${MBUFO_NPU_LIB_DIR}")
  endif()
  target_link_libraries(mbufo_npu PUBLIC ${MBUFO_HRX_LIB} Threads::Threads)
  if (OpenMP_CXX_FOUND)
    target_link_libraries(mbufo_npu PUBLIC OpenMP::OpenMP_CXX)
  endif()
  if (NOT WIN32)
    target_link_options(mbufo_npu PUBLIC "-Wl,-rpath,${MBUFO_NPU_LIB_DIR}")
  endif()
  # hrx_cpp's build_executable gained an xclbin_digest parameter after the
  # Linux dev-snapshot headers MBufo originally built against (4-arg form);
  # the Windows SDK zip ships the 5-arg form. Probe once so one source
  # compiles with either SDK generation (see docs/WINDOWS_NPU_PORT.md).
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_INCLUDES
    ${MBUFO_NPU_INCLUDE_DIR} ${MBUFO_NPU_HRX_INCLUDE_DIR}
    ${MBUFO_NPU_HRX_INCLUDE_DIR}/hrx)
  set(CMAKE_REQUIRED_LIBRARIES ${MBUFO_HRX_LIB})
  if (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    set(CMAKE_REQUIRED_FLAGS "/EHsc")
  endif()
  check_cxx_source_compiles("
#include <climits>
#include <vector>
#include \"hrx_cpp/hrx_cpp.hpp\"
int main() {
  std::vector<unsigned char> b;
  std::vector<unsigned int> w;
  unsigned int ord = 0;
  hrx_executable_t e = hrx::build_executable(
      b, hrx::compute_xclbin_digest(b), w.data(), w.size(), &ord);
  (void)e;
  return 0;
}
" MBUFO_HRX_HAS_DIGEST_API)
  unset(CMAKE_REQUIRED_INCLUDES)
  unset(CMAKE_REQUIRED_LIBRARIES)
  unset(CMAKE_REQUIRED_FLAGS)
  if (MBUFO_HRX_HAS_DIGEST_API)
    target_compile_definitions(mbufo_npu PUBLIC MBUFO_HRX_DIGEST_API=1)
    message(STATUS "mbufo: hrx_cpp digest build_executable API detected")
  endif()
  target_link_libraries(mbufo_core PUBLIC mbufo_npu)
  # Optional Mike XRT slice device (zero-copy pinned staging on Windows
  # via the AMD driver's xrt_coreutil.dll; HRX import is unimplemented
  # there). Enabled only when the XRT SDK headers+lib are present.
  set(MBUFO_XRT_DIR "C:/xrt/xrt_sdk/xrt" CACHE PATH
    "XRT SDK root holding include/xrt and lib/xrt_coreutil.lib")
  # The XRT SDK headers do not compile with MinGW.
  if (WIN32 AND NOT MINGW AND EXISTS "${MBUFO_XRT_DIR}/include/xrt/xrt_bo.h"
      AND EXISTS "${MBUFO_XRT_DIR}/lib/xrt_coreutil.lib")
    set(MBUFO_NPU_MIKE_XRT ON)
  else()
    set(MBUFO_NPU_MIKE_XRT OFF)
  endif()
  if (MBUFO_NPU_MIKE_XRT)
    target_compile_definitions(mbufo_npu PUBLIC MBUFO_NPU_MIKE_XRT=1)
    # The XRT backend is its own library: the XRT SDK ships hip/ headers
    # that must not leak into other targets' HIP compilations (Mike's
    # module split, kept for the same reason).
    add_library(mbufo_npu_xrt_backend STATIC
      src/core/compute/npu/mike/xrt_backend.cpp)
    target_include_directories(mbufo_npu_xrt_backend PRIVATE
      "${MBUFO_XRT_DIR}/include" ${CMAKE_SOURCE_DIR})
    target_link_libraries(mbufo_npu_xrt_backend PUBLIC
      "${MBUFO_XRT_DIR}/lib/xrt_coreutil.lib" delayimp)
    target_link_options(mbufo_npu_xrt_backend PUBLIC "-Xlinker" "/DELAYLOAD:xrt_coreutil.dll")
    target_link_libraries(mbufo_npu PUBLIC mbufo_npu_xrt_backend)
    target_sources(mbufo_npu PRIVATE
      src/core/compute/npu/mike/mike_npu_gemm.cpp
      src/core/compute/npu/fusion_expert_offload.cpp
      src/core/compute/npu/fusion_xrt_backend.cpp)
    if (ENGINE_ENABLE_HIP)
      target_sources(mbufo_npu PRIVATE
        src/core/compute/npu/mike/mike_kernels.hip
        src/core/compute/npu/fusion_kernels.hip)
    endif()
    message(STATUS "mbufo: Mike XRT slice device enabled (${MBUFO_XRT_DIR})")
  endif()
  # quant_dispatch.hip calls TryNpuSlicePrefill (declared in gemm.hpp,
  # defined in mbufo_npu above); link the edge so the symbol resolves.
  if (TARGET mbufo_core_gemm)
    target_link_libraries(mbufo_core_gemm PUBLIC mbufo_npu)
  endif()
  # npu_slice_prefill.cpp includes gemm.hpp (HIP headers) -- pull the
  # HIP include dirs in through hip::host when the HIP backend is on.
  if (TARGET hip::host)
    target_link_libraries(mbufo_npu PUBLIC hip::host)
  endif()
  target_sources(mbufo_core PRIVATE
    src/core/compute/npu/npu_packed_weights.cpp
    src/core/compute/npu/npu_quant_gemm.cpp
    src/core/compute/npu/npu_wide_gemm.cpp
    src/core/compute/npu/npu_thinker_decode.cpp
    src/core/compute/npu/qwen3_talker_decode.cpp
    src/core/compute/npu/qwen3_predictor_decode.cpp
    src/core/compute/npu/flux_dit_npu.cpp
    src/core/compute/npu/moss_dit_npu.cpp
    src/core/compute/npu/zimage_dit_npu.cpp
    src/core/compute/npu/npu_embgemma2_runtime.cpp
    src/core/compute/npu/npu_bge_runtime.cpp
    src/core/compute/npu/npu_op_graph.cpp
    src/core/compute/npu/npu_text_batch.cpp
    src/core/compute/npu/npu_text_encoder.cpp
    src/core/compute/npu/npu_host_attention.cpp
    src/core/compute/npu/npu_flash_attention.cpp
    src/core/compute/npu/npu_device_flash.cpp
    src/core/compute/npu/engine/npu_engine.cpp
    src/core/compute/npu/engine/npu_builtin_ops.cpp
    src/core/compute/npu/engine/npu_builtin_device.cpp
    src/core/compute/npu/engine/npu_builtin_host.cpp
    src/core/compute/npu/engine/npu_builtin_norm.cpp
    src/core/compute/npu/engine/npu_paddle_graph.cpp
    src/core/compute/npu/engine/npu_ppocr.cpp
    src/core/compute/npu/engine/bge_m3_engine.cpp
    src/core/compute/npu/engine/qwen3_embedding_engine.cpp
    src/core/compute/npu/npu_device_gemm.cpp
    src/core/compute/npu/npu_graph_models.cpp)
  endif()  # MBUFO_ENABLE_NPU after SDK-missing fallback
  if (NOT MBUFO_ENABLE_NPU AND TARGET mbufo_core_gemm)
    target_sources(mbufo_core_gemm PRIVATE src/core/compute/npu/npu_slice_stub.cpp)
  endif()
endif()

add_library(mbufo_llm_cli STATIC
  src/cli/bench/bench.cpp
  src/cli/prompt/prompt.cpp)
target_link_libraries(mbufo_llm_cli PUBLIC mbufo_core mbufo_qwen38_flash_next)
if(ENGINE_ENABLE_HIP)
  target_link_libraries(mbufo_llm_cli PUBLIC mbufo_deepseek_v4_flash mbufo_deepseek41flash mbufo_hy4_flash mbufo_gemma4 mbufo_llama mbufo_flint mbufo_laguna mbufo_inkling mbufo_glimmer mbufo_nemochonk mbufo_gptoss mbufo_lfm3)
endif()

add_library(mbufo_logging STATIC src/cli/serve/logging.cpp src/cli/serve/trace.cpp)
target_include_directories(mbufo_logging PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(mbufo_logging PUBLIC cxx_std_20)
target_link_libraries(mbufo_logging PUBLIC mbufo_platform)

# The imported DeepSeek V4 Flash runtime routes its informational messages
# through the shared logger instead of writing to stderr directly, so it needs
# the threshold that `--log-level` arms.
if (ENGINE_ENABLE_HIP)
  target_link_libraries(mbufo_deepseek_v4_flash PUBLIC mbufo_logging)
endif()

add_library(mbufo_http STATIC
  src/cli/serve/image_api.cpp
  src/cli/serve/image_backend.cpp
  src/cli/serve/dit_pipeline.cpp
  src/cli/serve/npu_sidecar_proxy.cpp
  src/cli/serve/audio_asr_api.cpp
  src/cli/serve/asr_pipeline.cpp
  src/cli/serve/asr_service.cpp
  src/cli/serve/audio_tts_api.cpp
  src/cli/serve/tts_pipeline.cpp
  src/cli/serve/tts_service.cpp
  src/cli/serve/yue2_service.cpp
  src/cli/serve/audio_jobs.cpp
  src/cli/serve/image_jobs.cpp
  src/cli/serve/image_jobs_api.cpp
  src/cli/serve/audio_api.cpp
  src/cli/serve/video_api.cpp
  src/cli/serve/video_jobs.cpp
  src/cli/serve/http_server.cpp
  src/cli/serve/websocket.cpp
  src/cli/serve/asr_websocket.cpp
  src/cli/serve/tts_websocket.cpp
  src/cli/serve/openai_chat.cpp
  src/cli/serve/chat_common.cpp
  src/cli/serve/chat_request.cpp
  src/cli/serve/chat_generation.cpp
  src/cli/serve/chat_streaming.cpp
  src/cli/serve/chat_responses.cpp
  src/cli/serve/chat_responses_input.cpp
  src/cli/serve/chat_anthropic.cpp
  src/cli/serve/chat_dialect.cpp
  src/cli/serve/admin_ops.cpp
  src/cli/serve/memory_estimate.cpp
  # The DeepSeek tool-call scanner lives with its model; its renderer stays in
  # the engine library, so no translation unit is linked twice.
  src/models/deepseek_v4_flash/tool_calls.cpp
)
set(MBUFO_VERSION_FILE "${CMAKE_SOURCE_DIR}/version.txt")
if(NOT EXISTS "${MBUFO_VERSION_FILE}")
  set(MBUFO_VERSION_FILE "")
endif()
add_custom_target(mbufo_build_version ALL
  COMMAND ${CMAKE_COMMAND}
    -DSRC_DIR=${CMAKE_SOURCE_DIR}
    -DOUT_FILE=${CMAKE_BINARY_DIR}/generated/mbufo_build_version.hpp
    -DMBUFO_RELEASE_VERSION=${MBUFO_RELEASE_VERSION}
    -P ${CMAKE_SOURCE_DIR}/cmake/gen_version_header.cmake
  DEPENDS ${MBUFO_VERSION_FILE}
  BYPRODUCTS ${CMAKE_BINARY_DIR}/generated/mbufo_build_version.hpp
)
if(MBUFO_VERSION_FILE)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${MBUFO_VERSION_FILE}")
endif()
add_dependencies(mbufo_http mbufo_build_version)
target_include_directories(mbufo_http PUBLIC ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(mbufo_http PUBLIC mbufo_logging mbufo_core mbufo_qwen3_tts mbufo_qwen3_asr mbufo_qwen_image_21 mbufo_yue2 CURL::libcurl)
if (WIN32)
  target_link_libraries(mbufo_http PRIVATE bcrypt)  # BCryptGenRandom (component cache nonce)
endif()
if(TARGET mbufo_npu)
  target_sources(mbufo_http PRIVATE src/cli/serve/d3_service.cpp src/cli/serve/qwen_asr_pipeline.cpp src/cli/serve/whisper_runner.cpp src/cli/serve/cohere_asr_runner.cpp src/models/cohere_asr/features.cpp src/models/cohere_asr/tokenizer.cpp src/cli/serve/qwen_asr_npu_runner.cpp src/cli/serve/qwen_asr_npu_resident_runner.cpp src/cli/serve/qwen_tts_npu_runner.cpp src/cli/serve/npu_image_backend.cpp src/cli/serve/npu_vision_service.cpp)
  target_compile_definitions(mbufo_http PUBLIC MBUFO_HAVE_D3_NPU=1)
else()
  # NPU-off builds still call GlobalNpuVisionService() unguarded from
  # http_server.cpp / model_admin_api.cpp; link the no-op stub so the
  # release preset links without the FastFlow SDK.
  target_sources(mbufo_http PRIVATE src/cli/serve/npu_vision_service_stub.cpp)
endif()

add_executable(mbufo
  src/cli/main.cpp
  src/cli/banner.cpp
  src/cli/eval/eval.cpp
  src/cli/transcribe/transcribe.cpp
  src/cli/video/video.cpp
  src/cli/serve/serve.cpp
  src/cli/serve/continuation_cache.cpp
  src/cli/serve/continuation_disk_store.cpp
  src/cli/serve/component_text_cache.cpp
  src/cli/serve/device_identity.cpp
  src/cli/serve/text_model_runner.cpp
  src/cli/serve/text_generation_scheduler.cpp
  src/cli/serve/inference_backend.cpp
  src/cli/serve/runners/runner_common.cpp
  $<$<BOOL:${ENGINE_ENABLE_HIP}>:src/cli/serve/runners/qwen_runner.cpp>
  $<$<BOOL:${ENGINE_ENABLE_HIP}>:src/cli/serve/runners/deepseek_runner.cpp>
  $<$<BOOL:${ENGINE_ENABLE_HIP}>:src/cli/serve/runners/deepseek41_runner.cpp>
  $<$<BOOL:${ENGINE_ENABLE_HIP}>:src/cli/serve/runners/hy4_flash_runner.cpp>
  $<$<BOOL:${ENGINE_ENABLE_HIP}>:src/cli/serve/runners/flash_next_runner.cpp>
  $<$<BOOL:${ENGINE_ENABLE_HIP}>:src/cli/serve/runners/gptoss_runner.cpp>
  $<$<BOOL:${ENGINE_ENABLE_HIP}>:src/cli/serve/runners/flint_runner.cpp>
  $<$<BOOL:${ENGINE_ENABLE_HIP}>:src/cli/serve/runners/laguna_runner.cpp>
  $<$<BOOL:${ENGINE_ENABLE_HIP}>:src/cli/serve/runners/inkling_runner.cpp>
  $<$<BOOL:${ENGINE_ENABLE_HIP}>:src/cli/serve/runners/llama_runner.cpp>
  $<$<BOOL:${ENGINE_ENABLE_HIP}>:src/cli/serve/runners/lfm3_runner.cpp>
  $<$<BOOL:${ENGINE_ENABLE_HIP}>:src/cli/serve/runners/glimmer_runner.cpp>
  $<$<BOOL:${ENGINE_ENABLE_HIP}>:src/cli/serve/runners/nemochonk_runner.cpp>
  $<$<BOOL:${ENGINE_ENABLE_HIP}>:src/cli/serve/runners/gemma4_runner.cpp>
  src/cli/serve/encoder_runners.cpp
  src/cli/serve/model_registry.cpp
  src/cli/serve/model_admin_api.cpp
  src/cli/serve/model_admin_ui.cpp
  src/eval/http_client.cpp
)
target_link_libraries(mbufo PRIVATE mbufo_cache mbufo_diagnostics mbufo_core mbufo_llm_cli mbufo_http CURL::libcurl)
target_compile_definitions(mbufo PRIVATE
  MBUFO_RELEASE_VERSION="${MBUFO_RELEASE_VERSION}"
  MBUFO_REVISION="${MBUFO_REVISION}"
  MBUFO_EVAL_SOURCE_DATA="${CMAKE_CURRENT_SOURCE_DIR}/tests/models/deepseek_v4_flash/fixtures/antirez-ds4.json"
  MBUFO_EVAL_INSTALLED_DATA="${CMAKE_INSTALL_PREFIX}/share/mbufo/eval/antirez-ds4.json"
  MBUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json"
  MBUFO_H3_INSTALLED_SOURCE_MANIFEST="${CMAKE_INSTALL_PREFIX}/share/mbufo/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json")

if (ENGINE_ENABLE_HIP)
  # HIP text runners: their factories are declared only under
  # ENGINE_ENABLE_HIP in runners.hpp, and the TUs include HIP headers
  # unconditionally — HIP-off (Windows NPU-only) builds skip them.
  target_sources(mbufo PRIVATE
    src/cli/serve/runners/qwen_runner.cpp
    src/cli/serve/runners/deepseek_runner.cpp
    src/cli/serve/runners/deepseek41_runner.cpp
    src/cli/serve/runners/hy4_flash_runner.cpp
    src/cli/serve/runners/flash_next_runner.cpp
    src/cli/serve/runners/gptoss_runner.cpp
    src/cli/serve/runners/flint_runner.cpp
    src/cli/serve/runners/laguna_runner.cpp
    src/cli/serve/runners/inkling_runner.cpp
    src/cli/serve/runners/llama_runner.cpp
    src/cli/serve/runners/glimmer_runner.cpp
    src/cli/serve/runners/nemochonk_runner.cpp
    src/cli/serve/runners/gemma4_runner.cpp)
  target_link_libraries(mbufo PRIVATE mbufo_cache_hip mbufo_mem_hip mbufo_deepseek_v4_flash mbufo_deepseek41flash mbufo_hy4_flash mbufo_yue2_hip)
endif()
target_link_libraries(mbufo PRIVATE mbufo_qwen3_tts mbufo_qwen3_asr mbufo_yue2)

if (WIN32)
  # Stage runtime DLLs beside the executable: hrx.dll from the FastFlow SDK
  # (bin/ next to the lib dir) and libopenblas.dll when provided (the CPU
  # fallback GEMMs soft-load it by name; see docs/WINDOWS_NPU_PORT.md).
  set(MBUFO_OPENBLAS_DLL "" CACHE FILEPATH
    "Path to libopenblas.dll to stage beside the Windows exe (optional)")
  if (MBUFO_ENABLE_NPU AND EXISTS "${MBUFO_NPU_LIB_DIR}/../bin/hrx.dll")
    add_custom_command(TARGET mbufo POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${MBUFO_NPU_LIB_DIR}/../bin/hrx.dll" $<TARGET_FILE_DIR:mbufo>
      COMMENT "mbufo: staging hrx.dll beside exe")
  endif()
  if (MBUFO_OPENBLAS_DLL)
    add_custom_command(TARGET mbufo POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${MBUFO_OPENBLAS_DLL}" $<TARGET_FILE_DIR:mbufo>
      COMMENT "mbufo: staging libopenblas.dll beside exe")
  endif()
  # Application icon shared by mbufo.exe and the tray launcher below.
  # windres/rc depfiles do not track the .ico referenced from the .rc, so
  # declare it explicitly or icon swaps silently keep the old image.
  set_source_files_properties(tools/windows/mbufo.rc PROPERTIES
    OBJECT_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/windows/mbufo.ico)
  target_sources(mbufo PRIVATE tools/windows/mbufo.rc)
  # System-tray launcher (Sunshine-style): icon only, opens the Admin UI,
  # optionally spawns/stops mbufo.exe serve from mbufo-tray.ini.
  add_executable(mbufo_tray WIN32 tools/windows/mbufo_tray.cpp tools/windows/mbufo.rc)
  target_compile_definitions(mbufo_tray PRIVATE UNICODE _UNICODE)
  if (MINGW)
    target_link_options(mbufo_tray PRIVATE -municode)
  endif()
  target_link_libraries(mbufo_tray PRIVATE shell32 winhttp ole32)
  set_target_properties(mbufo_tray PROPERTIES
    WIN32_EXECUTABLE ON OUTPUT_NAME mbufo-tray)
  add_dependencies(mbufo mbufo_tray)
  add_custom_command(TARGET mbufo POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      $<TARGET_FILE:mbufo_tray> $<TARGET_FILE_DIR:mbufo>
    COMMENT "mbufo: staging mbufo-tray.exe beside exe")
endif()

# Stage the catalog mapping beside the exe so release installs (which run
# outside a repo checkout) still populate the Admin catalog/dropdown.
add_custom_command(TARGET mbufo POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${CMAKE_CURRENT_SOURCE_DIR}/model_mapping.json" $<TARGET_FILE_DIR:mbufo>
  COMMENT "mbufo: staging model_mapping.json beside exe")

# Symlinks need Developer Mode or elevation on Windows.
if (NOT WIN32)
  add_custom_target(mbufo-server ALL
    COMMAND ${CMAKE_COMMAND} -E create_symlink $<TARGET_FILE_NAME:mbufo> ${CMAKE_CURRENT_BINARY_DIR}/mbufo-server
    DEPENDS mbufo
  )
endif()
if (BUILD_TESTING OR MBUFO_BUILD_TOOLS)
  add_library(mbufo_kernel_bench_support STATIC
    src/cli/bench/kernel_bench.cpp)
  target_include_directories(mbufo_kernel_bench_support PUBLIC ${CMAKE_SOURCE_DIR})
endif()

if (ENGINE_ENABLE_HIP AND MBUFO_BUILD_TOOLS)
  find_path(ROCTX_INCLUDE_DIR rocprofiler-sdk-roctx/roctx.h REQUIRED)
  find_library(ROCTX_LIBRARY NAMES rocprofiler-sdk-roctx REQUIRED)
  add_executable(mbufo-kernel-bench
    src/cli/bench/kernel_bench_main.cpp
  )
  target_compile_definitions(mbufo-kernel-bench PRIVATE
    MBUFO_REVISION="${MBUFO_REVISION}")
  target_include_directories(mbufo-kernel-bench SYSTEM PRIVATE
    ${ROCTX_INCLUDE_DIR})
  target_link_libraries(mbufo-kernel-bench PRIVATE
    mbufo_kernel_bench_support
    mbufo_diagnostics
    mbufo_core
    ${ROCTX_LIBRARY})

  add_executable(tune_hipblaslt tools/bench/tune_hipblaslt.cpp)
  target_link_libraries(tune_hipblaslt PRIVATE mbufo_core hip::host)

  add_executable(wmma_layout_test tools/bench/wmma_layout_test.hip)
  target_link_libraries(wmma_layout_test PRIVATE mbufo_core hip::device)
endif()

install(TARGETS mbufo DESTINATION bin)
if (WIN32)
  # The tray launcher carries the application icon and creates the desktop and
  # Start menu shortcuts on first run, so every install must ship it.
  install(TARGETS mbufo_tray DESTINATION bin)
elseif (CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # No tray on Linux: ship the icon and a launcher that opens the Admin UI.
  install(FILES cmake/linux/mbufo.svg DESTINATION share/icons/hicolor/scalable/apps)
  install(FILES cmake/linux/mbufo.desktop DESTINATION share/applications)
endif()
install(FILES model_mapping.json DESTINATION share/mbufo)
install(FILES
  src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json
  DESTINATION share/mbufo/models/minimax_h3)
install(FILES
  tests/models/deepseek_v4_flash/fixtures/antirez-ds4.json
  DESTINATION share/mbufo/eval)
install(FILES LICENSE NOTICE THIRD_PARTY_NOTICES.md DESTINATION share/licenses/mbufo)
install(DIRECTORY licenses/ DESTINATION share/licenses/mbufo/third-party)
install(FILES src/models/deepseek_v4_flash/LICENSE.ds4 DESTINATION share/licenses/mbufo/third-party)
if (NOT WIN32)
  install(CODE "execute_process(COMMAND \"${CMAKE_COMMAND}\" -E create_symlink mbufo \"\$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/bin/mbufo-server\")")
endif()
if (ENGINE_ENABLE_HIP AND MBUFO_BUILD_TOOLS)
  install(TARGETS mbufo-kernel-bench tune_hipblaslt
    DESTINATION bin)
endif()

# CTest integration
include(CTest)

# Test assertions remain active when model code uses production optimization.
if (BUILD_TESTING)
  add_compile_options(-UNDEBUG)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)

  add_subdirectory(tests/cache)

  # Opt-in live process-failure checks, never preloaded into hosted tests or
  # production. No HIP headers are needed for these stable C ABI hooks.
  add_library(device_loss_faults SHARED EXCLUDE_FROM_ALL
    tests/functional/device_loss_faults.cpp)
  target_link_libraries(device_loss_faults PRIVATE ${CMAKE_DL_LIBS} Threads::Threads)
  add_library(cache_disk_faults SHARED
    tests/functional/cache_disk_faults.cpp)
  target_link_libraries(cache_disk_faults PRIVATE ${CMAKE_DL_LIBS})

  add_subdirectory(tests/models/qwen)
  add_subdirectory(tests/models/qwen27b)
  add_subdirectory(tests/models/gemma4)
  add_subdirectory(tests/models/bge_m3)
  add_subdirectory(tests/models/glimmer)
  add_subdirectory(tests/models/gptoss)
  add_subdirectory(tests/models/llama)
  add_subdirectory(tests/models/nemochonk)
  add_subdirectory(tests/models/snapshot)
  mbufo_qwen3_asr_register_tests()
  mbufo_qwen_image_21_register_tests()

  add_test(NAME mbufo_version COMMAND mbufo --version)
  set_tests_properties(mbufo_version PROPERTIES
    LABELS "cpu"
    PASS_REGULAR_EXPRESSION
      "mbufo version ${MBUFO_RELEASE_VERSION} \\(${MBUFO_REVISION}\\)")

  add_test(NAME mbufo_help COMMAND mbufo --help)
  set_tests_properties(mbufo_help PROPERTIES LABELS "cpu")

  add_test(NAME mbufo_probe COMMAND mbufo probe)
  set_tests_properties(mbufo_probe PROPERTIES LABELS "cpu")

  add_test(NAME strix_diagnose_help COMMAND mbufo diagnose --help)
  set_tests_properties(strix_diagnose_help PROPERTIES LABELS "cpu")

  add_test(NAME strix_diagnose_json COMMAND mbufo diagnose --json --section platform)
  set_tests_properties(strix_diagnose_json PROPERTIES LABELS "cpu")

  add_test(NAME strix_prompt_help COMMAND mbufo prompt --help)
  set_tests_properties(strix_prompt_help PROPERTIES LABELS "cpu;server;cli")

  add_test(NAME strix_video_help COMMAND mbufo video --help)
  set_tests_properties(strix_video_help PROPERTIES
    LABELS "cpu;server;cli;minimax-h3")

  add_test(NAME mbufo_transcribe_help COMMAND mbufo transcribe --help)
  set_tests_properties(mbufo_transcribe_help PROPERTIES
    LABELS "cpu;server;cli;qwen3-asr")

  add_test(NAME mbufo_serve_asr_help COMMAND mbufo serve asr --help)
  set_tests_properties(mbufo_serve_asr_help PROPERTIES
    LABELS "cpu;server;cli;qwen3-asr")
  add_test(NAME mbufo_serve_tts_help COMMAND mbufo serve tts --help)
  set_tests_properties(mbufo_serve_tts_help PROPERTIES
    LABELS "cpu;server;cli;qwen3-tts")

  add_test(NAME strix_serve_help COMMAND mbufo serve --help)
  set_tests_properties(strix_serve_help PROPERTIES LABELS "cpu;server;cli")

  add_test(NAME strix_prompt_smoke COMMAND mbufo prompt "Hello world")
  set_tests_properties(strix_prompt_smoke PROPERTIES LABELS "cpu;server;cli")

  add_executable(arg_parser_test
    tests/cli/arg_parser_test.cpp
  )
  target_link_libraries(arg_parser_test PRIVATE mbufo_core)
  add_test(NAME arg_parser_test COMMAND arg_parser_test)
  set_tests_properties(arg_parser_test PROPERTIES LABELS "cpu;cli")

  add_executable(json_constraint_test tests/core/json_constraint_test.cpp)
  target_link_libraries(json_constraint_test PRIVATE mbufo_core)
  target_compile_definitions(json_constraint_test PRIVATE
    MBUFO_LLAMA_TOOL_GRAMMAR_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/llama_cpp_tool_grammar.json")
  add_test(NAME json_constraint_test COMMAND json_constraint_test)
  set_tests_properties(json_constraint_test PROPERTIES LABELS "cpu;json;sampling")

  add_executable(json_test tests/core/json_test.cpp)
  target_link_libraries(json_test PRIVATE mbufo_core)
  add_test(NAME json_test COMMAND json_test)
  set_tests_properties(json_test PROPERTIES LABELS "cpu;json")

  if (ENGINE_ENABLE_HIP)
    add_executable(flash_wmma_bias_test EXCLUDE_FROM_ALL tests/core/flash_wmma_bias_test.cpp)
    target_link_libraries(flash_wmma_bias_test PRIVATE mbufo_core_blocked_kv)
    add_test(NAME core.flash_wmma_bias COMMAND flash_wmma_bias_test)
    set_tests_properties(core.flash_wmma_bias PROPERTIES LABELS "hip;gpu;gfx1151")
  endif()

  add_executable(pooling_norm_test tests/core/pooling_norm_test.cpp)
  target_link_libraries(pooling_norm_test PRIVATE mbufo_core)
  add_test(NAME pooling_norm_test COMMAND pooling_norm_test)
  set_tests_properties(pooling_norm_test PROPERTIES LABELS "cpu;core;embedding")

  # The attention core is only part of mbufo_core with MBUFO_ENABLE_NPU.
  add_executable(npu_core_test tests/core/npu_core_test.cpp
    src/core/compute/npu/npu_host_attention.cpp)
  target_link_libraries(npu_core_test PRIVATE mbufo_core)
  add_test(NAME npu_core_test COMMAND npu_core_test)
  set_tests_properties(npu_core_test PROPERTIES LABELS "cpu;core;npu")

  add_executable(npu_prefix_cache_test tests/core/npu_prefix_cache_test.cpp)
  target_link_libraries(npu_prefix_cache_test PRIVATE mbufo_core)
  add_test(NAME npu_prefix_cache_test COMMAND npu_prefix_cache_test)
  set_tests_properties(npu_prefix_cache_test PROPERTIES LABELS "cpu;core;npu")

  add_executable(npu_servable_contract_test tests/core/npu_servable_contract_test.cpp)
  target_link_libraries(npu_servable_contract_test PRIVATE mbufo_core)
  add_test(NAME npu_servable_contract_test COMMAND npu_servable_contract_test)
  set_tests_properties(npu_servable_contract_test PROPERTIES LABELS "cpu;core;npu")

  if (MBUFO_ENABLE_NPU)
    add_executable(npu_hrx_probe_test tests/core/npu_hrx_probe_test.cpp)
    target_link_libraries(npu_hrx_probe_test PRIVATE mbufo_core mbufo_npu)
    add_test(NAME npu_hrx_probe_test COMMAND npu_hrx_probe_test)
    set_tests_properties(npu_hrx_probe_test PROPERTIES
      LABELS "npu;hardware"
      RESOURCE_LOCK npu)

    add_executable(npu_e2e_model_test tests/core/npu_e2e_model_test.cpp)
    target_link_libraries(npu_e2e_model_test PRIVATE mbufo_core mbufo_npu)
    add_test(NAME npu_e2e_model_test COMMAND npu_e2e_model_test)
    set_tests_properties(npu_e2e_model_test PROPERTIES
      LABELS "npu;hardware;embedding;rerank"
      RESOURCE_LOCK npu)

    add_executable(npu_graph_models_test tests/core/npu_graph_models_test.cpp)
    add_executable(npu_qwen3_decode_bench tests/core/npu_qwen3_decode_bench.cpp)
    target_link_libraries(npu_qwen3_decode_bench PRIVATE mbufo_core mbufo_npu)
    target_link_libraries(npu_graph_models_test PRIVATE mbufo_core mbufo_npu)
    # Hardware accuracy gates for the op-graph Qwen3 models; skipped (77) when
    # the weights are not present on the machine.
    add_test(NAME npu_graph_qwen3_embedding_test
      COMMAND npu_graph_models_test qwen-emb
        /mnt/nvme-data/mbufo-models/qwen3-embedding/Qwen3-Embedding-0.6B-Q8_0.gguf)
    add_test(NAME npu_graph_qwen3_reranker_test
      COMMAND npu_graph_models_test qwen-rerank
        /mnt/nvme-data/mbufo-models/qwen3-reranker/Qwen3-Reranker-0.6B-Q8_0.gguf)
    add_test(NAME npu_engine_bge_m3_test
      COMMAND npu_graph_models_test bge-engine
        /mnt/nvme-data/mbufo-models/bge-m3/bge-m3-Q4_K_M.gguf)
    add_test(NAME npu_engine_bge_reranker_test
      COMMAND npu_graph_models_test rerank-engine
        /mnt/nvme-data/mbufo-models/bge-reranker-v2-m3/bge-reranker-v2-m3-FP16.gguf)
    add_test(NAME npu_engine_qwen3_embedding_test
      COMMAND npu_graph_models_test qwen-emb-engine
        /mnt/nvme-data/mbufo-models/qwen3-embedding/Qwen3-Embedding-0.6B-Q8_0.gguf)
    add_test(NAME npu_engine_qwen3_reranker_test
      COMMAND npu_graph_models_test qwen-rerank-engine
        /mnt/nvme-data/mbufo-models/qwen3-reranker/Qwen3-Reranker-0.6B-Q8_0.gguf)
    add_test(NAME npu_engine_qwen3_decode_test
      COMMAND npu_graph_models_test qwen-decode
        /mnt/nvme-data/mbufo-models/qwen3-embedding/Qwen3-Embedding-0.6B-Q8_0.gguf)
    add_test(NAME npu_graph_bge_m3_test
      COMMAND npu_graph_models_test bge-check
        /mnt/nvme-data/mbufo-models/bge-m3/bge-m3-Q4_K_M.gguf)
    add_test(NAME npu_graph_embgemma2_test
      COMMAND npu_graph_models_test gemma-emb
        /mnt/nvme-data/mbufo-models/embeddinggemma-2-gguf/embeddinggemma-2-bf16.gguf)
    set_tests_properties(npu_graph_qwen3_embedding_test npu_graph_qwen3_reranker_test
      npu_graph_embgemma2_test npu_graph_bge_m3_test
      PROPERTIES LABELS "npu;hardware;embedding;rerank"
      RESOURCE_LOCK npu SKIP_RETURN_CODE 77 TIMEOUT 300)

    add_executable(npu_embgemma2_bench tests/core/npu_embgemma2_bench.cpp)
    target_link_libraries(npu_embgemma2_bench PRIVATE mbufo_core mbufo_npu)
    add_executable(npu_quant_models_test tests/core/npu_quant_models_test.cpp tests/core/npu_quant/npu_quant_models.cpp)
    target_link_libraries(npu_quant_models_test PRIVATE mbufo_core mbufo_npu)
    add_test(NAME npu_quant_models_test COMMAND npu_quant_models_test)
    set_tests_properties(npu_quant_models_test PROPERTIES
      LABELS "npu;hardware;quant"
      RESOURCE_LOCK npu)

    add_executable(npu_thinker_decode_test tests/core/npu_thinker_decode_test.cpp)
    target_link_libraries(npu_thinker_decode_test PRIVATE mbufo_core mbufo_npu)
    add_test(NAME npu_thinker_decode_test COMMAND npu_thinker_decode_test)
    set_tests_properties(npu_thinker_decode_test PROPERTIES
      LABELS "npu;hardware;quant"
      RESOURCE_LOCK npu)

    add_executable(npu_talker_decode_test tests/core/npu_talker_decode_test.cpp)
    target_link_libraries(npu_talker_decode_test PRIVATE mbufo_core mbufo_npu)
    add_test(NAME npu_talker_decode_test COMMAND npu_talker_decode_test)
    set_tests_properties(npu_talker_decode_test PROPERTIES
      LABELS "npu;hardware;quant"
      RESOURCE_LOCK npu)

    add_executable(npu_fused_layer_test tests/core/npu_fused_layer_test.cpp)
    target_link_libraries(npu_fused_layer_test PRIVATE mbufo_core mbufo_npu)

    add_executable(npu_predictor_decode_test tests/core/npu_predictor_decode_test.cpp)
    target_link_libraries(npu_predictor_decode_test PRIVATE mbufo_core mbufo_npu)
    add_test(NAME npu_predictor_decode_test COMMAND npu_predictor_decode_test)
    set_tests_properties(npu_predictor_decode_test PROPERTIES
      LABELS "npu;hardware;quant"
      RESOURCE_LOCK npu)

    add_executable(npu_tts_frame_test tests/core/npu_tts_frame_test.cpp)
    target_link_libraries(npu_tts_frame_test PRIVATE mbufo_core mbufo_npu)
    add_test(NAME npu_tts_frame_test COMMAND npu_tts_frame_test)
    set_tests_properties(npu_tts_frame_test PROPERTIES
      LABELS "npu;hardware;quant"
      RESOURCE_LOCK npu)

    add_executable(npu_te_decode_test tests/core/npu_te_decode_test.cpp)
    add_executable(npu_flux_dit_test tests/core/npu_flux_dit_test.cpp)
    add_executable(npu_flux_block0_test tests/core/npu_flux_block0_test.cpp)
    add_executable(npu_flux_replay_test tests/core/npu_flux_replay_test.cpp)
    target_link_libraries(npu_flux_replay_test PRIVATE mbufo_core mbufo_npu)
    target_link_libraries(npu_flux_block0_test PRIVATE mbufo_core mbufo_npu)
    add_executable(npu_zimage_dit_test tests/core/npu_zimage_dit_test.cpp)
    target_link_libraries(npu_zimage_dit_test PRIVATE mbufo_core mbufo_npu)
    add_test(NAME npu_zimage_dit_test COMMAND npu_zimage_dit_test)
    add_executable(npu_zimage_block0_test tests/core/npu_zimage_block0_test.cpp)
    target_link_libraries(npu_zimage_block0_test PRIVATE mbufo_core mbufo_npu)

    # Standalone NPU GEMM microbenchmark (not a ctest: timing tool, see the header).
    add_executable(npu_asr_encoder_test tests/core/npu_asr_encoder_test.cpp)
    target_link_libraries(npu_asr_encoder_test PRIVATE mbufo_core mbufo_npu)
    add_test(NAME npu_asr_encoder_test COMMAND npu_asr_encoder_test 24 250)
    set_tests_properties(npu_asr_encoder_test PROPERTIES
      LABELS "npu;hardware;quant"
      SKIP_RETURN_CODE 77
      RESOURCE_LOCK npu)

    add_executable(npu_tts_e2e_test tests/core/npu_tts_e2e_test.cpp)
    target_link_libraries(npu_tts_e2e_test PRIVATE mbufo_core mbufo_npu mbufo_qwen3_tts)
    add_executable(npu_d3_test tests/core/npu_d3_test.cpp)
    target_link_libraries(npu_d3_test PRIVATE mbufo_core mbufo_npu)
    add_executable(npu_tts_vocoder_test tests/core/npu_tts_vocoder_test.cpp)
    target_link_libraries(npu_tts_vocoder_test PRIVATE mbufo_core mbufo_npu)
    add_executable(npu_tts_speaker_encoder_test tests/core/npu_tts_speaker_encoder_test.cpp)
    target_link_libraries(npu_tts_speaker_encoder_test PRIVATE mbufo_core mbufo_npu mbufo_qwen3_tts)
    add_executable(npu_tts_speech_encoder_test tests/core/npu_tts_speech_encoder_test.cpp)
    target_link_libraries(npu_tts_speech_encoder_test PRIVATE mbufo_core mbufo_npu mbufo_qwen3_tts)
    add_executable(npu_whisper_encoder_test tests/core/npu_whisper_encoder_test.cpp)
    target_link_libraries(npu_whisper_encoder_test PRIVATE mbufo_core mbufo_npu mbufo_qwen3_asr)
    add_executable(npu_gemm_bench tools/bench/npu_gemm_bench.cpp)
    target_link_libraries(npu_gemm_bench PRIVATE mbufo_core mbufo_npu)
    add_executable(npu_mel_bench tools/bench/npu_mel_bench.cpp)
    target_link_libraries(npu_mel_bench PRIVATE mbufo_core mbufo_npu mbufo_qwen3_asr)
    add_executable(npu_flash_attention_test tests/core/npu_flash_attention_test.cpp)
    target_link_libraries(npu_flash_attention_test PRIVATE mbufo_core mbufo_npu)
    add_test(NAME npu_flash_attention_test COMMAND npu_flash_attention_test)
    set_tests_properties(npu_flash_attention_test PROPERTIES
      LABELS "npu;hardware;attention"
      RESOURCE_LOCK npu)
    if (MBUFO_NPU_MIKE_XRT AND ENGINE_ENABLE_HIP)
      add_executable(fusion_xrt_backend_test tests/core/fusion_xrt_backend_test.cpp)
      target_link_libraries(fusion_xrt_backend_test PRIVATE mbufo_core mbufo_npu)
      add_test(NAME fusion_xrt_backend_test COMMAND fusion_xrt_backend_test)
      set_tests_properties(fusion_xrt_backend_test PROPERTIES
        LABELS "npu;hip;gpu;hardware"
        SKIP_RETURN_CODE 77
        RESOURCE_LOCK npu)
    endif()
    add_executable(npu_device_gemm_test tests/core/npu_device_gemm_test.cpp)
    target_link_libraries(npu_device_gemm_test PRIVATE mbufo_core mbufo_npu)
    add_test(NAME npu_device_gemm_test COMMAND npu_device_gemm_test)
    set_tests_properties(npu_device_gemm_test PROPERTIES
      LABELS "npu;hardware;quant"
      RESOURCE_LOCK npu)
    add_executable(npu_conv2d_test tests/core/npu_conv2d_test.cpp)
    target_link_libraries(npu_conv2d_test PRIVATE mbufo_core mbufo_npu)
    add_test(NAME npu_conv2d_test COMMAND npu_conv2d_test)
    set_tests_properties(npu_conv2d_test PROPERTIES
      LABELS "npu;hardware;quant"
      SKIP_RETURN_CODE 77
      RESOURCE_LOCK npu)
    add_executable(npu_conv_ocr_bench tests/core/npu_conv_ocr_bench.cpp)
    target_link_libraries(npu_conv_ocr_bench PRIVATE mbufo_core mbufo_npu)
    add_executable(npu_paddle_graph_run tests/core/npu_paddle_graph_run.cpp)
    target_link_libraries(npu_paddle_graph_run PRIVATE mbufo_core mbufo_npu)
    add_executable(npu_ppocr_eval tests/core/npu_ppocr_eval.cpp)
    target_link_libraries(npu_ppocr_eval PRIVATE mbufo_core mbufo_npu)
add_executable(npu_vlm_run tests/core/npu_vlm_run.cpp)
    target_link_libraries(npu_vlm_run PRIVATE mbufo_core mbufo_npu)
    add_executable(npu_vae_decode_test tests/core/npu_vae_decode_test.cpp)
    target_link_libraries(npu_vae_decode_test PRIVATE mbufo_core mbufo_npu)
    add_executable(npu_device_flash_causal_test tests/core/npu_device_flash_causal_test.cpp)
    target_link_libraries(npu_device_flash_causal_test PRIVATE mbufo_core mbufo_npu)
    add_test(NAME npu_device_flash_causal_test COMMAND npu_device_flash_causal_test)
    set_tests_properties(npu_device_flash_causal_test PROPERTIES
      LABELS "npu;hardware;attention"
      RESOURCE_LOCK npu)
    add_executable(npu_switch_probe tools/bench/npu_switch_probe.cpp)
    target_link_libraries(npu_switch_probe PRIVATE mbufo_core mbufo_npu)
    add_executable(npu_cols_probe tools/bench/npu_cols_probe.cpp)
    target_link_libraries(npu_cols_probe PRIVATE mbufo_core mbufo_npu)
    add_executable(npu_overlay_probe tools/bench/npu_overlay_probe.cpp)
    target_link_libraries(npu_overlay_probe PRIVATE mbufo_core mbufo_npu)
    add_executable(npu_overlay2_probe tools/bench/npu_overlay2_probe.cpp)
    target_link_libraries(npu_overlay2_probe PRIVATE mbufo_core mbufo_npu)
    add_executable(npu_macro_insts_probe tools/bench/npu_macro_insts_probe.cpp)
    target_link_libraries(npu_macro_insts_probe PRIVATE mbufo_core mbufo_npu)
    add_executable(npu_builtin_ops_test tests/core/npu_builtin_ops_test.cpp)
    target_link_libraries(npu_builtin_ops_test PRIVATE mbufo_core mbufo_npu)
    add_test(NAME npu_builtin_ops_test COMMAND npu_builtin_ops_test)
    set_tests_properties(npu_builtin_ops_test PROPERTIES LABELS "npu;core" TIMEOUT 300)
    add_executable(npu_engine_contract_test tests/core/npu_engine_contract_test.cpp)
    target_link_libraries(npu_engine_contract_test PRIVATE mbufo_core mbufo_npu)
    add_test(NAME npu_engine_contract_test COMMAND npu_engine_contract_test)
    set_tests_properties(npu_engine_contract_test PROPERTIES LABELS "npu;core")
    add_executable(npu_attn_bench tools/bench/npu_attn_bench.cpp)
    target_link_libraries(npu_attn_bench PRIVATE mbufo_core mbufo_npu)
    set_tests_properties(npu_zimage_dit_test PROPERTIES
      LABELS "npu;hardware;quant"
      RESOURCE_LOCK npu)

    target_link_libraries(npu_flux_dit_test PRIVATE mbufo_core mbufo_npu)
    add_test(NAME npu_flux_dit_test COMMAND npu_flux_dit_test)
    set_tests_properties(npu_flux_dit_test PROPERTIES
      LABELS "npu;hardware;quant"
      RESOURCE_LOCK npu)

    target_link_libraries(npu_te_decode_test PRIVATE mbufo_core mbufo_npu)
    add_test(NAME npu_te_decode_test COMMAND npu_te_decode_test)
    set_tests_properties(npu_te_decode_test PROPERTIES
      LABELS "npu;hardware;quant"
      RESOURCE_LOCK npu)
  endif()

  add_executable(rerank_score_test tests/core/rerank_score_test.cpp)
  target_link_libraries(rerank_score_test PRIVATE mbufo_core)
  add_test(NAME rerank_score_test COMMAND rerank_score_test)
  set_tests_properties(rerank_score_test PROPERTIES LABELS "cpu;core;rerank")

  add_executable(layernorm_gelu_test tests/core/layernorm_gelu_test.cpp)
  target_link_libraries(layernorm_gelu_test PRIVATE mbufo_core)
  add_test(NAME layernorm_gelu_test COMMAND layernorm_gelu_test)
  set_tests_properties(layernorm_gelu_test PROPERTIES LABELS "cpu;core;embedding")

  add_executable(heap_placement_test tests/core/heap_placement_test.cpp)
  target_link_libraries(heap_placement_test PRIVATE mbufo_core)
  add_test(NAME heap_placement_test COMMAND heap_placement_test)
  set_tests_properties(heap_placement_test PROPERTIES LABELS "cpu;hip;core")

  add_executable(sampling_test tests/core/sampling_test.cpp)
  target_link_libraries(sampling_test PRIVATE mbufo_core)
  add_test(NAME sampling_test COMMAND sampling_test)
  set_tests_properties(sampling_test PROPERTIES LABELS "cpu;sampling")

  add_executable(continuation_contract_test tests/core/continuation_contract_test.cpp)
  target_link_libraries(continuation_contract_test PRIVATE mbufo_core)
  add_test(NAME continuation_contract_test COMMAND continuation_contract_test)
  set_tests_properties(continuation_contract_test PROPERTIES LABELS "cpu;contract")

  add_executable(attention_contract_test tests/core/attention_contract_test.cpp)
  target_link_libraries(attention_contract_test PRIVATE mbufo_core)
  target_compile_definitions(attention_contract_test PRIVATE
    MBUFO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  add_test(NAME attention_contract_test COMMAND attention_contract_test)
  set_tests_properties(attention_contract_test PROPERTIES LABELS "cpu;contract")

  add_executable(draft_registry_test tests/core/test_draft_registry.cpp)
  target_link_libraries(draft_registry_test PRIVATE mbufo_core)
  add_test(NAME draft_registry_test COMMAND draft_registry_test)
  set_tests_properties(draft_registry_test PROPERTIES LABELS "cpu;speculative")

  add_executable(draft_plan_test tests/core/test_draft_plan.cpp)
  target_link_libraries(draft_plan_test PRIVATE mbufo_core)
  add_test(NAME draft_plan_test COMMAND draft_plan_test)
  set_tests_properties(draft_plan_test PROPERTIES LABELS "cpu;speculative")

  add_executable(openai_chat_test
    tests/cli/openai_chat_test.cpp
    src/cli/serve/logging.cpp
    src/cli/serve/openai_chat.cpp
  src/cli/serve/chat_common.cpp
  src/cli/serve/chat_request.cpp
  src/cli/serve/chat_generation.cpp
  src/cli/serve/chat_streaming.cpp
  src/cli/serve/chat_responses.cpp
  src/cli/serve/chat_responses_input.cpp
  src/cli/serve/chat_anthropic.cpp
    src/cli/serve/chat_dialect.cpp
    src/models/deepseek_v4_flash/chat_template.cpp
    src/models/deepseek_v4_flash/tool_calls.cpp
  )
  target_link_libraries(openai_chat_test PRIVATE mbufo_core)
  add_test(NAME openai_chat_test COMMAND openai_chat_test)
  set_tests_properties(openai_chat_test PROPERTIES
    LABELS "cpu;server;api;openai;streaming;tools")

  add_executable(quote_tracker_test tests/cli/quote_tracker_test.cpp)
  target_link_libraries(quote_tracker_test PRIVATE mbufo_core)
  add_test(NAME quote_tracker_test COMMAND quote_tracker_test)
  set_tests_properties(quote_tracker_test PROPERTIES LABELS "cpu;server;api")

  add_executable(sampling_defaults_test tests/core/sampling_defaults_test.cpp)
  target_link_libraries(sampling_defaults_test PRIVATE mbufo_core)
  add_test(NAME sampling_defaults_test COMMAND sampling_defaults_test)
  set_tests_properties(sampling_defaults_test PROPERTIES LABELS "cpu;server;golden")

  add_executable(kv_defaults_test tests/server/kv_defaults_test.cpp)
  target_link_libraries(kv_defaults_test PRIVATE mbufo_core)
  add_test(NAME kv_defaults_test COMMAND kv_defaults_test)
  set_tests_properties(kv_defaults_test PROPERTIES LABELS "cpu;server;golden")
  add_executable(gpu_arch_test tests/core/gpu_arch_test.cpp)
  target_include_directories(gpu_arch_test PRIVATE ${CMAKE_SOURCE_DIR})
  add_test(NAME gpu_arch_test COMMAND gpu_arch_test)
  set_tests_properties(gpu_arch_test PROPERTIES LABELS "cpu;core")
  add_executable(memory_estimate_test
    tests/server/memory_estimate_test.cpp
    src/cli/serve/memory_estimate.cpp)
  target_link_libraries(memory_estimate_test PRIVATE mbufo_core)
  add_test(NAME memory_estimate_test COMMAND memory_estimate_test)
  set_tests_properties(memory_estimate_test PROPERTIES LABELS "cpu;server;golden")
  add_executable(release_tag_test tests/server/release_tag_test.cpp)
  target_link_libraries(release_tag_test PRIVATE mbufo_core)
  add_test(NAME release_tag_test COMMAND release_tag_test)
  set_tests_properties(release_tag_test PROPERTIES LABELS "cpu;server")
  add_executable(companion_defaults_test tests/server/companion_defaults_test.cpp)
  target_link_libraries(companion_defaults_test PRIVATE mbufo_core)
  add_test(NAME companion_defaults_test COMMAND companion_defaults_test)
  set_tests_properties(companion_defaults_test PROPERTIES LABELS "cpu;server;golden")

  add_executable(chat_dedup_test
    tests/server/chat_dedup_test.cpp
    src/cli/serve/logging.cpp
    src/cli/serve/chat_request.cpp
    src/cli/serve/chat_common.cpp
    src/cli/serve/chat_generation.cpp
    src/cli/serve/chat_dialect.cpp
    src/models/deepseek_v4_flash/chat_template.cpp
    src/models/deepseek_v4_flash/tool_calls.cpp)
  target_link_libraries(chat_dedup_test PRIVATE mbufo_core)
  add_test(NAME chat_dedup_test COMMAND chat_dedup_test)
  set_tests_properties(chat_dedup_test PROPERTIES LABELS "cpu;server;api;golden")

  add_executable(trace_test tests/cli/trace_test.cpp)
  target_link_libraries(trace_test PRIVATE mbufo_logging)
  add_test(NAME trace_test COMMAND trace_test)
  set_tests_properties(trace_test PROPERTIES LABELS "cpu;server;trace")

  # HttpServer references ModelRegistry/ModelAdminService, which are compiled into
  # the mbufo executable rather than mbufo_http, so the test compiles them itself.
  add_executable(http_server_test
    tests/cli/http_server_test.cpp
    src/cli/serve/memory_estimate.cpp
    src/cli/serve/model_admin_api.cpp
  src/cli/serve/model_admin_ui.cpp
    src/cli/serve/model_registry.cpp)
  target_link_libraries(http_server_test PRIVATE mbufo_http)
  add_test(NAME http_server_test COMMAND http_server_test)
  set_tests_properties(http_server_test PROPERTIES LABELS "cpu;server;http" TIMEOUT 30)

  add_executable(image_warmup_test
    tests/cli/image_warmup_test.cpp
    src/cli/serve/memory_estimate.cpp
    src/cli/serve/model_admin_api.cpp
    src/cli/serve/model_admin_ui.cpp
    src/cli/serve/model_registry.cpp)
  target_link_libraries(image_warmup_test PRIVATE mbufo_http)
  add_test(NAME image_warmup_test COMMAND image_warmup_test)
  set_tests_properties(image_warmup_test PROPERTIES LABELS "cpu;server;http;npu" TIMEOUT 30)

  add_executable(dit_pipeline_test
    tests/cli/dit_pipeline_test.cpp
    src/cli/serve/dit_pipeline.cpp)
  target_link_libraries(dit_pipeline_test PRIVATE mbufo_core)
  add_test(NAME dit_pipeline_test COMMAND dit_pipeline_test)
  set_tests_properties(dit_pipeline_test PROPERTIES LABELS "cpu;server" TIMEOUT 30)

  add_executable(asr_pipeline_test
    tests/cli/asr_pipeline_test.cpp
    src/cli/serve/asr_pipeline.cpp)
  target_link_libraries(asr_pipeline_test PRIVATE mbufo_qwen3_asr)
  add_test(NAME asr_pipeline_test COMMAND asr_pipeline_test)
  set_tests_properties(asr_pipeline_test PROPERTIES LABELS "cpu;server;audio" TIMEOUT 30)
  add_executable(cohere_asr_test
    tests/cli/cohere_asr_test.cpp
    src/models/cohere_asr/features.cpp
    src/models/cohere_asr/tokenizer.cpp)
  target_link_libraries(cohere_asr_test PRIVATE mbufo_qwen3_asr)
  add_test(NAME cohere_asr_test COMMAND cohere_asr_test)
  set_tests_properties(cohere_asr_test PROPERTIES LABELS "cpu;server;audio" TIMEOUT 30)
  add_executable(tts_pipeline_test
    tests/cli/tts_pipeline_test.cpp
    src/cli/serve/tts_pipeline.cpp)
  target_link_libraries(tts_pipeline_test PRIVATE mbufo_qwen3_tts)
  add_test(NAME tts_pipeline_test COMMAND tts_pipeline_test)
  set_tests_properties(tts_pipeline_test PROPERTIES LABELS "cpu;server;audio" TIMEOUT 30)

  add_executable(npu_sidecar_proxy_test
    tests/cli/npu_sidecar_proxy_test.cpp
    src/cli/serve/memory_estimate.cpp
    src/cli/serve/model_admin_api.cpp
  src/cli/serve/model_admin_ui.cpp
    src/cli/serve/model_registry.cpp)
  target_link_libraries(npu_sidecar_proxy_test PRIVATE mbufo_http)
  add_test(NAME npu_sidecar_proxy_test COMMAND npu_sidecar_proxy_test)
  set_tests_properties(npu_sidecar_proxy_test PROPERTIES LABELS "cpu;server;http;npu" TIMEOUT 30)
  add_executable(audio_websocket_test
    tests/cli/audio_websocket_test.cpp
    src/cli/serve/memory_estimate.cpp
    src/cli/serve/model_admin_api.cpp
    src/cli/serve/model_admin_ui.cpp
    src/cli/serve/model_registry.cpp)
  target_link_libraries(audio_websocket_test PRIVATE mbufo_http)
  add_test(NAME audio_websocket_test COMMAND audio_websocket_test)
  set_tests_properties(audio_websocket_test PROPERTIES LABELS "cpu;server;audio" TIMEOUT 30)

  add_test(NAME serve_cli_test
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/serve_test.py
      $<TARGET_FILE:mbufo>)
  set_tests_properties(serve_cli_test PROPERTIES LABELS "cpu;server;cli" TIMEOUT 30)

  add_test(NAME kernel_resources_parser_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/kernel_resources_test.py)
  set_tests_properties(kernel_resources_parser_test PROPERTIES
    LABELS "cpu;kernels" TIMEOUT 30)

  add_test(NAME check_docs_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/check_docs_test.py)
  set_tests_properties(check_docs_test PROPERTIES LABELS "cpu;docs" TIMEOUT 30)

  add_test(NAME check_pr_title_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/check_pr_title_test.py)
  set_tests_properties(check_pr_title_test PROPERTIES LABELS "cpu;docs" TIMEOUT 30)

  add_test(NAME check_kv_codec_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/check_kv_codec_test.py)
  set_tests_properties(check_kv_codec_test PROPERTIES LABELS "cpu;kernels" TIMEOUT 30)

  add_test(NAME contract_audit_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/contract_audit_test.py)
  set_tests_properties(contract_audit_test PROPERTIES LABELS "cpu;docs" TIMEOUT 30)

  add_test(NAME verify_live_gate_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/verify_live_gate_test.py)
  set_tests_properties(verify_live_gate_test PROPERTIES LABELS "cpu;tools" TIMEOUT 30)

  add_test(NAME self_update_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/self_update_test.py)
  set_tests_properties(self_update_test PROPERTIES LABELS "cpu;tools" TIMEOUT 60)

  if(ENGINE_ENABLE_HIP)
    # A compiler update can make a kernel spill with no source change. Clang 23
    # increased the scratch of the Q8 prefill GEMM from 0 to 480 bytes. This
    # test fails if a kernel uses more scratch than the baseline allows. It
    # reads the code objects in the binary and does not use a GPU.
    get_filename_component(MBUFO_HIP_BIN_DIR ${CMAKE_HIP_COMPILER} DIRECTORY)
    add_test(NAME kernel_resources_test
      COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tools/ci/check-kernel-resources.py
        $<TARGET_FILE:mbufo>
        --baseline ${CMAKE_CURRENT_SOURCE_DIR}/tools/ci/kernel-resources.json
        --bundler ${MBUFO_HIP_BIN_DIR}/clang-offload-bundler)
    set_tests_properties(kernel_resources_test PROPERTIES
      LABELS "cpu;kernels" TIMEOUT 120)
  endif()

  add_subdirectory(tests/models/deepseek_v4_flash)
  add_subdirectory(tests/models/qwen38_flash_next)

  if(ENGINE_ENABLE_HIP)
    add_executable(chat_template_hf_token_golden_test
      tests/models/chat_template_hf_token_golden_test.cpp)
    target_link_libraries(chat_template_hf_token_golden_test PRIVATE mbufo_core)
    target_compile_definitions(chat_template_hf_token_golden_test PRIVATE
      MBUFO_CHAT_TEMPLATE_HF_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/chat_template_hf_goldens.json")
    add_test(NAME chat_template_hf_token_golden_test
      COMMAND chat_template_hf_token_golden_test)
    set_tests_properties(chat_template_hf_token_golden_test PROPERTIES
      LABELS "gpu;hip;tokenization;chat_template;qwen;external-model"
      SKIP_RETURN_CODE 77)
  endif()

  add_executable(continuation_cache_test
    tests/cli/continuation_cache_test.cpp
    src/cli/serve/continuation_cache.cpp)
  target_link_libraries(continuation_cache_test PRIVATE mbufo_core mbufo_logging)
  add_test(NAME continuation_cache_test COMMAND continuation_cache_test)
  set_tests_properties(continuation_cache_test PROPERTIES
    LABELS "cpu;server;cache;state;lifecycle")

  add_executable(component_text_cache_test
    tests/cli/component_text_cache_test.cpp
    src/cli/serve/component_text_cache.cpp
    src/cli/serve/device_identity.cpp
    src/cli/serve/continuation_cache.cpp
    src/cli/serve/continuation_disk_store.cpp
    src/cli/serve/text_model_runner.cpp)
  target_link_libraries(component_text_cache_test PRIVATE mbufo_cache_fake mbufo_core mbufo_logging)
  add_test(NAME component_text_cache_test COMMAND component_text_cache_test)
  set_tests_properties(component_text_cache_test PROPERTIES LABELS "cpu;server;cache;state;lifecycle")

  add_executable(text_model_runner_test
    tests/cli/text_model_runner_test.cpp
    src/cli/serve/continuation_cache.cpp
    src/cli/serve/continuation_disk_store.cpp
    src/cli/serve/component_text_cache.cpp
    src/cli/serve/device_identity.cpp
  src/cli/serve/text_model_runner.cpp)
  target_link_libraries(text_model_runner_test PRIVATE mbufo_logging mbufo_core mbufo_cache)
  add_test(NAME text_model_runner_test COMMAND text_model_runner_test)
  set_tests_properties(text_model_runner_test PROPERTIES
    LABELS "cpu;server;runner;cache;state;lifecycle")

  add_executable(continuation_disk_store_test
    tests/cli/continuation_disk_store_test.cpp
    src/cli/serve/continuation_disk_store.cpp
    src/cli/serve/component_text_cache.cpp
    src/cli/serve/device_identity.cpp
  src/cli/serve/text_model_runner.cpp
    src/cli/serve/continuation_cache.cpp)
  target_link_libraries(continuation_disk_store_test PRIVATE mbufo_logging mbufo_core mbufo_cache)
  add_test(NAME continuation_disk_store_test
    COMMAND continuation_disk_store_test)
  set_tests_properties(continuation_disk_store_test PROPERTIES
    LABELS "cpu;server;cache;disk;state;lifecycle")

  add_executable(logit_sampler_test tests/cli/logit_sampler_test.cpp)
  target_link_libraries(logit_sampler_test PRIVATE mbufo_core)
  add_test(NAME logit_sampler_test COMMAND logit_sampler_test)
  set_tests_properties(logit_sampler_test PROPERTIES
    LABELS "cpu;server;sampling")

  add_executable(text_generation_scheduler_test
    tests/cli/text_generation_scheduler_test.cpp
    src/cli/serve/continuation_cache.cpp
    src/cli/serve/continuation_disk_store.cpp
    src/cli/serve/component_text_cache.cpp
    src/cli/serve/device_identity.cpp
  src/cli/serve/text_model_runner.cpp
    src/cli/serve/text_generation_scheduler.cpp)
  target_link_libraries(text_generation_scheduler_test PRIVATE mbufo_logging mbufo_core mbufo_cache)
  add_test(NAME text_generation_scheduler_test
    COMMAND text_generation_scheduler_test)
  set_tests_properties(text_generation_scheduler_test PROPERTIES
    LABELS "cpu;server;scheduler;queue;state;lifecycle;cancellation")

  add_executable(prompt_cli_test
    tests/cli/prompt_test.cpp
  )
  target_link_libraries(prompt_cli_test PRIVATE mbufo_llm_cli)

  add_test(NAME prompt_cli_test COMMAND prompt_cli_test)
  set_tests_properties(prompt_cli_test PROPERTIES LABELS "cpu;server;cli")

  add_executable(bench_cli_test
    tests/cli/bench_test.cpp
  )
  target_link_libraries(bench_cli_test PRIVATE mbufo_llm_cli)

  add_test(NAME bench_cli_test COMMAND bench_cli_test)
  set_tests_properties(bench_cli_test PROPERTIES LABELS "cpu;server;cli")

  add_executable(video_cli_test
    tests/cli/video_test.cpp
    src/cli/video/video.cpp
  )
  target_link_libraries(video_cli_test PRIVATE mbufo_core)
  add_test(NAME video_cli_test COMMAND video_cli_test)
  set_tests_properties(video_cli_test PROPERTIES
    LABELS "cpu;server;cli;minimax-h3;quality")

  add_executable(video_jobs_test
    tests/cli/video_jobs_test.cpp
    src/cli/serve/video_jobs.cpp
  )
  target_link_libraries(video_jobs_test PRIVATE mbufo_logging mbufo_core mbufo_cache)
  add_test(NAME video_jobs_test COMMAND video_jobs_test)
  set_tests_properties(video_jobs_test PROPERTIES
    LABELS "cpu;server;video;minimax-h3;queue;cancellation;quality")

  add_executable(video_api_test
    tests/cli/video_api_test.cpp
    src/cli/serve/video_api.cpp
    src/cli/serve/video_jobs.cpp
  )
  target_link_libraries(video_api_test PRIVATE mbufo_logging mbufo_core mbufo_cache)
  add_test(NAME video_api_test COMMAND video_api_test)
  set_tests_properties(video_api_test PROPERTIES
    LABELS "cpu;server;api;video;minimax-h3;quality")

  add_test(NAME h3_profile_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_profile_test.py)
  set_tests_properties(h3_profile_test PROPERTIES
    LABELS "cpu;profiling;video;minimax-h3;quality")

  add_test(NAME h3_preset_quality_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_preset_quality_test.py)
  set_tests_properties(h3_preset_quality_test PROPERTIES
    LABELS "cpu;tools;models;minimax-h3;quality;video;audio")

  add_test(NAME h3_rng_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_rng_test.py)
  set_tests_properties(h3_rng_test PROPERTIES
    LABELS "cpu;tools;models;minimax-h3;quality")

  add_test(NAME h3_latent_quality_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_latent_quality_test.py)
  set_tests_properties(h3_latent_quality_test PROPERTIES
    LABELS "cpu;tools;models;minimax-h3;quality")

  add_test(NAME h3_cache_control_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_cache_control_test.py)
  set_tests_properties(h3_cache_control_test PROPERTIES
    LABELS "cpu;tools;models;minimax-h3;profiling")

  add_test(NAME h3_profile_report_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_profile_report_test.py)
  set_tests_properties(h3_profile_report_test PROPERTIES
    LABELS "cpu;tools;models;minimax-h3;profiling")

  add_test(NAME serving_bench_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/serving_bench_test.py)
  set_tests_properties(serving_bench_test PROPERTIES
    LABELS "cpu;tools;server;benchmarks;statistics;json")

  add_test(NAME functional_runner_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/functional/test_runner.py)
  set_tests_properties(functional_runner_test PROPERTIES LABELS "cpu;server;functional")
  add_test(NAME cache_workloads_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/functional/test_cache_workloads.py)
  set_tests_properties(cache_workloads_test PROPERTIES LABELS "cpu;server;functional")
  add_test(NAME cache_disk_faults_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/functional/cache_disk_faults_test.py
      $<TARGET_FILE:cache_disk_faults>)
  set_tests_properties(cache_disk_faults_test PROPERTIES LABELS "cpu;server;functional")

  add_test(NAME speculative_corpus_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/speculative_corpus_test.py)
  set_tests_properties(speculative_corpus_test PROPERTIES
    LABELS "cpu;tools;benchmarks;speculative;ds4;qwen")

  add_test(NAME prof_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/prof_test.py)
  set_tests_properties(prof_test PROPERTIES
    LABELS "cpu;tools;profiling")

  add_executable(gpu_queues_test tests/diagnostics/gpu_queues_test.cpp)
  target_link_libraries(gpu_queues_test PRIVATE mbufo_diagnostics)
  add_test(NAME gpu_queues_test COMMAND gpu_queues_test)
  set_tests_properties(gpu_queues_test PROPERTIES LABELS "cpu;diagnostics;serving")

  add_executable(bandwidth_test tests/diagnostics/bandwidth_test.cpp)
  target_compile_definitions(bandwidth_test PRIVATE TEST_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/diagnostics")
  target_link_libraries(bandwidth_test PRIVATE mbufo_diagnostics)

  add_test(NAME bandwidth_test COMMAND bandwidth_test)
  set_tests_properties(bandwidth_test PROPERTIES LABELS "cpu;diagnostics;bandwidth;bandwidth_schema;bandwidth_correctness")

  add_executable(allocation_benchmark_test
    tests/diagnostics/allocation_benchmark_test.cpp)
  target_compile_definitions(allocation_benchmark_test PRIVATE
    TEST_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/diagnostics")
  target_link_libraries(allocation_benchmark_test PRIVATE mbufo_diagnostics)
  add_test(NAME allocation_benchmark_test COMMAND allocation_benchmark_test)
  set_tests_properties(allocation_benchmark_test PROPERTIES
    LABELS "gpu;hip;gfx1151;diagnostics;allocation;opt-c091")

  add_executable(gguf_reader_test tests/core/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE mbufo_core)

  add_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  set_tests_properties(gguf_reader_test PROPERTIES LABELS "cpu;core;gguf;model_config")

  add_executable(gguf_identity_test tests/core/gguf_identity_test.cpp)
  target_link_libraries(gguf_identity_test PRIVATE mbufo_core)

  add_test(NAME gguf_identity_test COMMAND gguf_identity_test)
  set_tests_properties(gguf_identity_test PROPERTIES LABELS "cpu;core;gguf")

  add_executable(minimax_h3_runtime_test
    tests/models/minimax_h3_runtime_test.cpp)
  target_link_libraries(minimax_h3_runtime_test PRIVATE mbufo_core)
  add_test(NAME minimax_h3_runtime_test COMMAND minimax_h3_runtime_test)
  set_tests_properties(minimax_h3_runtime_test PROPERTIES
    LABELS "cpu;models;minimax-h3;safetensors;residency;failure-injection")

  add_executable(qwen3_tts_loader_test
    tests/models/qwen3_tts/loader_test.cpp)
  target_link_libraries(qwen3_tts_loader_test PRIVATE mbufo_qwen3_tts)
  add_test(NAME qwen3_tts_loader_test COMMAND qwen3_tts_loader_test)
  set_tests_properties(qwen3_tts_loader_test PROPERTIES
    LABELS "cpu;models;qwen3-tts;loader;safetensors"
    SKIP_RETURN_CODE 77)

  add_executable(qwen3_tts_audio_api_test
    tests/models/qwen3_tts/audio_api_test.cpp
    src/cli/serve/audio_tts_api.cpp
    src/cli/serve/tts_service.cpp)
  target_link_libraries(qwen3_tts_audio_api_test PRIVATE mbufo_qwen3_tts)
  add_test(NAME qwen3_tts_audio_api_test COMMAND qwen3_tts_audio_api_test)
  set_tests_properties(qwen3_tts_audio_api_test PROPERTIES
    LABELS "cpu;models;qwen3-tts;server;api;audio;quality")

  add_executable(qwen3_tts_audio_test
    tests/models/qwen3_tts/audio_test.cpp)
  target_link_libraries(qwen3_tts_audio_test PRIVATE mbufo_qwen3_tts)
  add_test(NAME qwen3_tts_audio_test COMMAND qwen3_tts_audio_test)
  set_tests_properties(qwen3_tts_audio_test PROPERTIES
    LABELS "cpu;models;qwen3-tts;audio;quality;resampling")

  add_executable(qwen3_tts_config_test
    tests/models/qwen3_tts/config_test.cpp)
  target_link_libraries(qwen3_tts_config_test PRIVATE mbufo_qwen3_tts)
  add_test(NAME qwen3_tts_config_test COMMAND qwen3_tts_config_test)

  add_executable(qwen3_tts_tokenizer_test
    tests/models/qwen3_tts/tokenizer_test.cpp)
  target_link_libraries(qwen3_tts_tokenizer_test PRIVATE mbufo_qwen3_tts)
  add_test(NAME qwen3_tts_tokenizer_test COMMAND qwen3_tts_tokenizer_test)
  set_tests_properties(qwen3_tts_tokenizer_test PROPERTIES
    SKIP_RETURN_CODE 77)
  set_tests_properties(qwen3_tts_config_test PROPERTIES
    LABELS "cpu;models;qwen3-tts;config;quality")

  add_executable(qwen3_tts_prompt_test
    tests/models/qwen3_tts/prompt_test.cpp)
  target_link_libraries(qwen3_tts_prompt_test PRIVATE mbufo_qwen3_tts)
  add_test(NAME qwen3_tts_prompt_test COMMAND qwen3_tts_prompt_test)
  set_tests_properties(qwen3_tts_prompt_test PROPERTIES
    LABELS "cpu;models;qwen3-tts;prompt;quality;exact")

  add_test(NAME qwen3_tts_reference_artifacts_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/qwen3_tts/reference/verify_artifacts.py
      --contract
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/qwen3_tts/reference_contract.json
      --artifacts
      ${CMAKE_CURRENT_SOURCE_DIR}/artifacts/qwen3_tts)
  set_tests_properties(qwen3_tts_reference_artifacts_test PROPERTIES
    LABELS "cpu;models;qwen3-tts;reference;quality;exact"
    SKIP_RETURN_CODE 77)

  add_executable(minimax_h3_tokenizer_test
    tests/models/minimax_h3_tokenizer_test.cpp)
  target_link_libraries(minimax_h3_tokenizer_test PRIVATE mbufo_core)
  add_test(NAME minimax_h3_tokenizer_test COMMAND minimax_h3_tokenizer_test)
  set_tests_properties(minimax_h3_tokenizer_test PROPERTIES
    LABELS "cpu;models;minimax-h3;tokenizer;quality")

  add_executable(minimax_h3_sampling_test
    tests/models/minimax_h3_sampling_test.cpp)
  target_link_libraries(minimax_h3_sampling_test PRIVATE mbufo_core)
  add_test(NAME minimax_h3_sampling_test COMMAND minimax_h3_sampling_test)
  set_tests_properties(minimax_h3_sampling_test PROPERTIES
    LABELS "cpu;models;minimax-h3;layout;schedule;rng;quality")

  add_executable(minimax_h3_generation_test
    tests/models/minimax_h3_generation_test.cpp)
  target_link_libraries(minimax_h3_generation_test PRIVATE mbufo_core)
  add_test(NAME minimax_h3_generation_test
    COMMAND minimax_h3_generation_test)
  set_tests_properties(minimax_h3_generation_test PROPERTIES
    LABELS "cpu;models;minimax-h3;generation;cli;quality;cancellation")

  add_executable(minimax_h3_video_vae_test
    tests/models/minimax_h3_video_vae_test.cpp)
  target_link_libraries(minimax_h3_video_vae_test PRIVATE mbufo_core)
  add_test(NAME minimax_h3_video_vae_plan
    COMMAND minimax_h3_video_vae_test)
  set_tests_properties(minimax_h3_video_vae_plan PROPERTIES
    LABELS "cpu;models;minimax-h3;video;vae;tiling;chunking")

  add_executable(minimax_h3_media_test
    tests/models/minimax_h3_media_test.cpp)
  target_link_libraries(minimax_h3_media_test PRIVATE mbufo_core)
  add_test(NAME minimax_h3_media_test COMMAND minimax_h3_media_test)
  set_tests_properties(minimax_h3_media_test PROPERTIES
    LABELS "cpu;models;minimax-h3;video;audio;ffmpeg;mux;quality"
    SKIP_RETURN_CODE 77)

  add_executable(ggml_dequant_test tests/core/ggml_dequant_test.cpp)
  target_link_libraries(ggml_dequant_test PRIVATE mbufo_core)

  add_test(NAME ggml_dequant_test COMMAND ggml_dequant_test)
  set_tests_properties(ggml_dequant_test PROPERTIES LABELS "cpu;core;quant")

  add_executable(oop_contract_test tests/core/oop_contract_test.cpp
    src/cli/serve/chat_dialect.cpp)
  target_link_libraries(oop_contract_test PRIVATE mbufo_core)

  add_test(NAME oop_contract_test COMMAND oop_contract_test)
  set_tests_properties(oop_contract_test PROPERTIES LABELS "cpu;core;oop")

  add_executable(ggml_gemm_parity_test tests/core/ggml_gemm_parity_test.cpp)
  target_link_libraries(ggml_gemm_parity_test PRIVATE mbufo_core)

  add_test(NAME ggml_gemm_parity_test COMMAND ggml_gemm_parity_test)
  set_tests_properties(ggml_gemm_parity_test PROPERTIES LABELS "cpu;core;quant")

  add_executable(exact_token_test tests/quality/exact_token_test.cpp)
  target_link_libraries(exact_token_test PRIVATE mbufo_core)
  add_test(NAME exact_token_test COMMAND exact_token_test)
  set_tests_properties(exact_token_test PROPERTIES LABELS "cpu;quality;tokens")

  add_executable(eval_regrade_test tests/quality/eval_regrade_test.cpp)
  target_link_libraries(eval_regrade_test PRIVATE mbufo_core)
  add_test(NAME eval_regrade_test COMMAND eval_regrade_test)
  set_tests_properties(eval_regrade_test PROPERTIES LABELS "cpu;quality;eval")

  add_test(NAME eval_http_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_eval_http.py
      --mbufo $<TARGET_FILE:mbufo>
      --data ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/deepseek_v4_flash/fixtures/antirez-ds4.json)
  set_tests_properties(eval_http_test PROPERTIES
    LABELS "cpu;quality;eval;http;cli;server")

  add_executable(eval_http_client_test
    tests/quality/eval_http_client_test.cpp src/eval/http_client.cpp)
  target_include_directories(eval_http_client_test PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(eval_http_client_test PRIVATE CURL::libcurl Threads::Threads)
  add_test(NAME eval_http_client_test COMMAND eval_http_client_test)
  set_tests_properties(eval_http_client_test PROPERTIES LABELS "cpu;quality;eval;http")

  add_executable(kernel_bench_test tests/benchmarks/kernel_bench_test.cpp)
  target_link_libraries(kernel_bench_test PRIVATE mbufo_kernel_bench_support)
  add_test(NAME kernel_bench_test COMMAND kernel_bench_test)
  set_tests_properties(kernel_bench_test PROPERTIES
    LABELS "cpu;benchmarks;statistics;json")

  add_executable(platform_publish_test
    tests/core/platform_publish_test.cpp src/core/platform/publish.cpp)
  target_link_libraries(platform_publish_test PRIVATE Threads::Threads)
  if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(platform_publish_test PRIVATE "-Wl,--wrap=fsync")
  endif()
  add_test(NAME platform_publish_test COMMAND platform_publish_test)
  set_tests_properties(platform_publish_test PROPERTIES LABELS "cpu;platform")

  add_executable(platform_prefault_test tests/core/platform_prefault_test.cpp)
  target_link_libraries(platform_prefault_test PRIVATE Threads::Threads)
  add_test(NAME platform_prefault_test COMMAND platform_prefault_test)
  set_tests_properties(platform_prefault_test PROPERTIES LABELS "cpu;platform")

  add_executable(hipblaslt_plan_cache_test
    tests/core/hipblaslt_plan_cache_test.cpp)
  target_link_libraries(hipblaslt_plan_cache_test PRIVATE mbufo_core)
  add_test(NAME hipblaslt_plan_cache_test COMMAND hipblaslt_plan_cache_test)
  set_tests_properties(hipblaslt_plan_cache_test PROPERTIES
    LABELS "cpu;hipblaslt;cache")

  if (ENGINE_ENABLE_HIP)
    add_executable(qwen3_tts_synthesis_hip_test
      tests/models/qwen3_tts/synthesis_hip_test.cpp)
    target_link_libraries(qwen3_tts_synthesis_hip_test PRIVATE mbufo_qwen3_tts)
    add_test(NAME qwen3_tts_synthesis_hip_test COMMAND qwen3_tts_synthesis_hip_test)
    set_tests_properties(qwen3_tts_synthesis_hip_test PROPERTIES
      LABELS "hip;gpu;models;qwen3-tts;quality;external-model;slow" SKIP_RETURN_CODE 77)
    add_executable(qwen3_tts_speech_decoder_hip_test
      tests/models/qwen3_tts/speech_decoder_hip_test.cpp)
    target_link_libraries(qwen3_tts_speech_decoder_hip_test PRIVATE
      mbufo_qwen3_tts hip::host)
    add_test(NAME qwen3_tts_speech_decoder_hip_test
      COMMAND qwen3_tts_speech_decoder_hip_test)
    set_tests_properties(qwen3_tts_speech_decoder_hip_test PROPERTIES
      LABELS "hip;gpu;gfx1151;models;qwen3-tts;speech-decoder;audio;quality;external-model;slow;opt-qwen3-tts-device-copy"
      SKIP_RETURN_CODE 77)
    add_executable(qwen3_tts_talker_hip_prefill_test
      tests/models/qwen3_tts/talker_hip_prefill_test.cpp)
    target_link_libraries(qwen3_tts_talker_hip_prefill_test PRIVATE
      mbufo_qwen3_tts hip::host)
    add_test(NAME qwen3_tts_talker_hip_prefill_test
      COMMAND qwen3_tts_talker_hip_prefill_test)
    set_tests_properties(qwen3_tts_talker_hip_prefill_test PROPERTIES
      LABELS "hip;gpu;gfx1151;models;qwen3-tts;talker;prefill;quality;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(qwen3_tts_variant_talker_hip_test
      tests/models/qwen3_tts/variant_talker_hip_test.cpp)
    target_link_libraries(qwen3_tts_variant_talker_hip_test PRIVATE
      mbufo_qwen3_tts hip::host)
    add_test(NAME qwen3_tts_variant_talker_hip_test
      COMMAND qwen3_tts_variant_talker_hip_test)
    set_tests_properties(qwen3_tts_variant_talker_hip_test PROPERTIES
      LABELS "hip;gpu;gfx1151;models;qwen3-tts;talker;voice-design;base;quality;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(qwen3_tts_base_encoders_hip_test
      tests/models/qwen3_tts/base_encoders_hip_test.cpp)
    target_link_libraries(qwen3_tts_base_encoders_hip_test PRIVATE
      mbufo_qwen3_tts hip::host)
    add_test(NAME qwen3_tts_base_encoders_hip_test
      COMMAND qwen3_tts_base_encoders_hip_test)
    set_tests_properties(qwen3_tts_base_encoders_hip_test PROPERTIES
      LABELS "hip;gpu;gfx1151;models;qwen3-tts;base;speech-encoder;speaker-encoder;quality;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_runtime_hip_test
      tests/models/minimax_h3_runtime_hip_test.cpp)
    target_link_libraries(minimax_h3_runtime_hip_test PRIVATE
      mbufo_core hip::host)
    add_test(NAME minimax_h3_runtime_hip_test
      COMMAND minimax_h3_runtime_hip_test)
    set_tests_properties(minimax_h3_runtime_hip_test PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_prompt_encoder_hip_test
      tests/models/minimax_h3_prompt_encoder_hip_test.hip)
    target_compile_definitions(minimax_h3_prompt_encoder_hip_test PRIVATE
      MBUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json")
    target_link_libraries(minimax_h3_prompt_encoder_hip_test PRIVATE
      mbufo_core hip::host)
    add_test(NAME minimax_h3_prompt_encoder_analytic
      COMMAND minimax_h3_prompt_encoder_hip_test --analytic)
    set_tests_properties(minimax_h3_prompt_encoder_analytic PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;prompt-encoder;analytic")
    add_test(NAME minimax_h3_prompt_encoder_real
      COMMAND minimax_h3_prompt_encoder_hip_test --real)
    set_tests_properties(minimax_h3_prompt_encoder_real PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;prompt-encoder;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_sampling_hip_test
      tests/models/minimax_h3_sampling_hip_test.hip)
    target_link_libraries(minimax_h3_sampling_hip_test PRIVATE
      mbufo_core hip::host)
    add_test(NAME minimax_h3_sampling_hip_test
      COMMAND minimax_h3_sampling_hip_test)
    set_tests_properties(minimax_h3_sampling_hip_test PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;sampling;euler;analytic"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_dit_hip_test
      tests/models/minimax_h3_dit_hip_test.hip)
    target_compile_definitions(minimax_h3_dit_hip_test PRIVATE
      MBUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json")
    target_link_libraries(minimax_h3_dit_hip_test PRIVATE
      mbufo_core hip::host)
    add_test(NAME minimax_h3_dit_analytic
      COMMAND minimax_h3_dit_hip_test --analytic)
    set_tests_properties(minimax_h3_dit_analytic PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;dit;analytic")
    add_test(NAME minimax_h3_dit_block0_real
      COMMAND minimax_h3_dit_hip_test --real)
    set_tests_properties(minimax_h3_dit_block0_real PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;dit;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_denoiser_hip_test
      tests/models/minimax_h3_denoiser_hip_test.hip)
    target_compile_definitions(minimax_h3_denoiser_hip_test PRIVATE
      MBUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json")
    target_link_libraries(minimax_h3_denoiser_hip_test PRIVATE
      mbufo_core hip::host)
    add_test(NAME minimax_h3_denoiser_smoke
      COMMAND minimax_h3_denoiser_hip_test --smoke)
    set_tests_properties(minimax_h3_denoiser_smoke PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;dit;denoiser;external-model;slow"
      SKIP_RETURN_CODE 77)
    add_test(NAME minimax_h3_denoiser_oracle
      COMMAND minimax_h3_denoiser_hip_test --oracle-forward)
    set_tests_properties(minimax_h3_denoiser_oracle PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;dit;denoiser;quality;external-model;slow"
      SKIP_RETURN_CODE 77)
    add_test(NAME minimax_h3_denoiser_production_shape_oracle
      COMMAND minimax_h3_denoiser_hip_test --oracle-512-forward)
    set_tests_properties(minimax_h3_denoiser_production_shape_oracle PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;dit;denoiser;quality;external-model;slow"
      SKIP_RETURN_CODE 77)
    add_test(NAME minimax_h3_denoiser_reuse_smoke
      COMMAND minimax_h3_denoiser_hip_test --reuse-smoke)
    set_tests_properties(minimax_h3_denoiser_reuse_smoke PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;dit;denoiser;reuse;quality;external-model;slow"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_video_vae_hip_test
      tests/models/minimax_h3_video_vae_hip_test.hip)
    target_compile_definitions(minimax_h3_video_vae_hip_test PRIVATE
      MBUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json"
      MBUFO_H3_VIDEO_VAE_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/minimax_h3/video-vae-oracle-v1.json")
    target_link_libraries(minimax_h3_video_vae_hip_test PRIVATE
      mbufo_core hip::host)
    add_test(NAME minimax_h3_video_vae_real
      COMMAND minimax_h3_video_vae_hip_test)
    set_tests_properties(minimax_h3_video_vae_real PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;video;vae;quality;external-model;very-slow"
      SKIP_RETURN_CODE 77)

    add_executable(minimax_h3_audio_vae_hip_test
      tests/models/minimax_h3_audio_vae_hip_test.hip)
    target_compile_definitions(minimax_h3_audio_vae_hip_test PRIVATE
      MBUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json"
      MBUFO_H3_AUDIO_VAE_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/minimax_h3/audio-vae-oracle-v1.json")
    target_link_libraries(minimax_h3_audio_vae_hip_test PRIVATE
      mbufo_core hip::host)
    add_test(NAME minimax_h3_audio_vae_primitives
      COMMAND minimax_h3_audio_vae_hip_test --primitives)
    set_tests_properties(minimax_h3_audio_vae_primitives PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;audio;vae;analytic")
    add_test(NAME minimax_h3_audio_vae_real
      COMMAND minimax_h3_audio_vae_hip_test --real)
    set_tests_properties(minimax_h3_audio_vae_real PROPERTIES
      LABELS "gpu;hip;gfx1151;minimax-h3;audio;vae;quality;external-model;very-slow"
      SKIP_RETURN_CODE 77)

    add_executable(hip_memory_visibility_test
      tests/core/hip_memory_visibility_test.hip)
    target_link_libraries(hip_memory_visibility_test PRIVATE mbufo_core hip::host)
    add_test(NAME hip_memory_visibility_test COMMAND hip_memory_visibility_test)
    add_test(NAME hip_memory_visibility_restricted_test
      COMMAND hip_memory_visibility_test --deny-long-term-pins)
    add_test(NAME hip_memory_visibility_driver_test COMMAND hip_memory_visibility_test)
    set_tests_properties(hip_memory_visibility_test hip_memory_visibility_restricted_test PROPERTIES
      LABELS "gpu;hip;gfx1151"
      ENVIRONMENT "HSA_USERPTR_FOR_PAGED_MEM=1")
    set_tests_properties(hip_memory_visibility_driver_test PROPERTIES
      LABELS "gpu;hip;gfx1151"
      ENVIRONMENT "HSA_USERPTR_FOR_PAGED_MEM=0")

    add_executable(hip_weight_upload_test tests/core/hip_weight_upload_test.cpp)
    target_link_libraries(hip_weight_upload_test PRIVATE mbufo_core)
    add_test(NAME hip_weight_upload_test COMMAND hip_weight_upload_test)
    set_tests_properties(hip_weight_upload_test PROPERTIES LABELS "hip;gpu;gfx1151")

    add_executable(hipblaslt_runtime_cache_test
      tests/kernels/hipblaslt_runtime_cache_test.cpp)
    target_link_libraries(hipblaslt_runtime_cache_test PRIVATE
      mbufo_core hip::host)
    add_test(NAME hipblaslt_runtime_cache_test
      COMMAND hipblaslt_runtime_cache_test)
    set_tests_properties(hipblaslt_runtime_cache_test PROPERTIES
      LABELS "hip;gpu;hipblaslt;cache")

    add_executable(persistent_deltanet_test
      tests/kernels/persistent_deltanet_test.cpp)
    target_link_libraries(persistent_deltanet_test PRIVATE mbufo_core hip::host)
    add_test(NAME persistent_deltanet_test COMMAND persistent_deltanet_test)
    set_tests_properties(persistent_deltanet_test PROPERTIES
      LABELS "hip;gpu;kernels;deltanet;speculative")

    add_executable(gfx1151_acceptance_test tests/benchmarks/gfx1151_acceptance_test.cpp)
    target_link_libraries(gfx1151_acceptance_test PRIVATE mbufo_core hip::host roc::hipblas roc::rocblas)
    add_test(NAME gfx1151_acceptance_test COMMAND gfx1151_acceptance_test)
    set_tests_properties(gfx1151_acceptance_test PROPERTIES LABELS "hip;gpu;benchmarks")

    add_executable(speculative_verification_test tests/core/test_speculative_verification.cpp)
    target_link_libraries(speculative_verification_test PRIVATE mbufo_core hip::host roc::hipblas roc::rocblas)
    add_test(NAME speculative_verification_test COMMAND speculative_verification_test)
    set_tests_properties(speculative_verification_test PROPERTIES LABELS "hip;gpu;speculative")
  endif()

  if (ENGINE_ENABLE_HIP)
    add_test(NAME mbufo_gpu_probe COMMAND mbufo)
    set_tests_properties(mbufo_gpu_probe PROPERTIES
      LABELS "platform;probe;hip;gpu")
  else()
    add_test(NAME mbufo_cpu_probe COMMAND mbufo)
    set_tests_properties(mbufo_cpu_probe PROPERTIES
      LABELS "platform;probe;cpu")
  endif()
endif()

if (BUILD_TESTING)
  include(cmake/Checks.cmake)
endif()
