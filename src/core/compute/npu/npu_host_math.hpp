#pragma once
// Host math helpers shared by the NPU code: an optional OpenBLAS sgemm (loaded
// at run time; absent -> callers keep their scalar code) and an AVX-512 exp.

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <string>

#include "src/core/compute/npu/npu_host_threads.hpp"

namespace mbufo::core::npu {

using SgemmFn = void (*)(int, int, int, int, int, int, float, const float*, int,
                         const float*, int, float, float*, int);

/// Runtime library loading (dlopen on POSIX, LoadLibrary on Windows). The
/// handle is intentionally leaked, mirroring the previous dlopen use: the
/// resolved function pointer must outlive every caller.
inline void* DlOpenLib(const char* name) {
#if defined(_WIN32)
  return static_cast<void*>(LoadLibraryA(name));
#else
  return dlopen(name, RTLD_NOW);
#endif
}
inline void* DlSymLib(void* handle, const char* symbol) {
#if defined(_WIN32)
  return reinterpret_cast<void*>(
      GetProcAddress(static_cast<HMODULE>(handle), symbol));
#else
  return dlsym(handle, symbol);
#endif
}

/// cblas_sgemm from the OpenMP OpenBLAS build, or nullptr.
inline SgemmFn HostSgemmFn() {
  static const SgemmFn fn = [] {
#if defined(_WIN32)
    void* h = DlOpenLib("libopenblas.dll");
#else
    void* h = DlOpenLib("libopenblaso.so.0");
#endif
    if (h == nullptr)
      return SgemmFn{nullptr};
    using SetT = void (*)(int);
    if (auto st = reinterpret_cast<SetT>(DlSymLib(h, "openblas_set_num_threads")))
      st(HostThreads());  // SMT siblings only add contention to a GEMM
    return reinterpret_cast<SgemmFn>(DlSymLib(h, "cblas_sgemm"));
  }();
  return fn;
}

__attribute__((target("avx512f"))) inline __m512 Exp512(__m512 x) {
    x = _mm512_max_ps(x, _mm512_set1_ps(-87.0F));
    const __m512 nn = _mm512_roundscale_ps(
        _mm512_mul_ps(x, _mm512_set1_ps(1.44269504F)), 0);
    __m512 f = _mm512_fnmadd_ps(nn, _mm512_set1_ps(0.693145752F), x);
    f = _mm512_fnmadd_ps(nn, _mm512_set1_ps(1.42860677e-6F), f);
    __m512 r = _mm512_set1_ps(1.0F / 720.0F);
    r = _mm512_fmadd_ps(r, f, _mm512_set1_ps(1.0F / 120.0F));
    r = _mm512_fmadd_ps(r, f, _mm512_set1_ps(1.0F / 24.0F));
    r = _mm512_fmadd_ps(r, f, _mm512_set1_ps(1.0F / 6.0F));
    r = _mm512_fmadd_ps(r, f, _mm512_set1_ps(0.5F));
    r = _mm512_fmadd_ps(r, f, _mm512_set1_ps(1.0F));
    r = _mm512_fmadd_ps(r, f, _mm512_set1_ps(1.0F));
    return _mm512_scalef_ps(r, nn);
}

/// In-place softmax numerator: row[j] = exp(row[j] - max); returns the sum.
__attribute__((target("avx512f"))) inline float SoftmaxExpRow(float* row,
                                                              std::size_t n) {
  __m512 vm = _mm512_set1_ps(-1e30F);
  std::size_t j = 0;
  for (; j + 16 <= n; j += 16)
    vm = _mm512_max_ps(vm, _mm512_loadu_ps(row + j));
  float mx = _mm512_reduce_max_ps(vm);
  for (std::size_t t = j; t < n; ++t)
    mx = std::max(mx, row[t]);
  const __m512 vmx = _mm512_set1_ps(mx);
  __m512 vs = _mm512_setzero_ps();
  for (j = 0; j + 16 <= n; j += 16) {
    const __m512 e = Exp512(_mm512_sub_ps(_mm512_loadu_ps(row + j), vmx));
    _mm512_storeu_ps(row + j, e);
    vs = _mm512_add_ps(vs, e);
  }
  float sum = _mm512_reduce_add_ps(vs);
  for (std::size_t t = j; t < n; ++t) {
    row[t] = std::exp(row[t] - mx);
    sum += row[t];
  }
  return sum;
}


/// Exact-erf GELU on n floats (erf by Abramowitz-Stegun 7.1.26, |err| < 1.5e-7).
__attribute__((target("avx512f"))) inline void GeluErf(const float* in, float* out,
                                                       std::size_t n) {
  std::size_t i = 0;
  const __m512 inv_sqrt2 = _mm512_set1_ps(0.70710678118F);
  for (; i + 16 <= n; i += 16) {
    const __m512 x = _mm512_loadu_ps(in + i);
    const __m512 z = _mm512_mul_ps(x, inv_sqrt2);
    const __m512 az = _mm512_abs_ps(z);
    const __m512 t = _mm512_div_ps(
        _mm512_set1_ps(1.0F),
        _mm512_fmadd_ps(_mm512_set1_ps(0.3275911F), az, _mm512_set1_ps(1.0F)));
    __m512 poly = _mm512_set1_ps(1.061405429F);
    poly = _mm512_fmadd_ps(poly, t, _mm512_set1_ps(-1.453152027F));
    poly = _mm512_fmadd_ps(poly, t, _mm512_set1_ps(1.421413741F));
    poly = _mm512_fmadd_ps(poly, t, _mm512_set1_ps(-0.284496736F));
    poly = _mm512_fmadd_ps(poly, t, _mm512_set1_ps(0.254829592F));
    poly = _mm512_mul_ps(poly, t);
    const __m512 e = Exp512(_mm512_sub_ps(_mm512_setzero_ps(), _mm512_mul_ps(az, az)));
    __m512 erf_abs = _mm512_fnmadd_ps(poly, e, _mm512_set1_ps(1.0F));
    const __mmask16 neg = _mm512_cmp_ps_mask(z, _mm512_setzero_ps(), _CMP_LT_OQ);
    const __m512 erf = _mm512_mask_sub_ps(erf_abs, neg, _mm512_setzero_ps(), erf_abs);
    _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5F), x),
                                            _mm512_add_ps(_mm512_set1_ps(1.0F), erf)));
  }
  for (; i < n; ++i)
    out[i] = 0.5F * in[i] * (1.0F + std::erf(in[i] * 0.70710678118F));
}

}  // namespace mbufo::core::npu