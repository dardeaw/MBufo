#pragma once
// Host math helpers shared by the NPU code: an optional OpenBLAS sgemm (loaded
// at run time; absent -> callers keep their scalar code) and an AVX-512 exp.

#include <dlfcn.h>
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>

namespace mbufo::core::npu {

using SgemmFn = void (*)(int, int, int, int, int, int, float, const float*, int,
                         const float*, int, float, float*, int);

/// cblas_sgemm from the OpenMP OpenBLAS build, or nullptr.
inline SgemmFn HostSgemmFn() {
  static const SgemmFn fn = [] {
    void* h = dlopen("libopenblaso.so.0", RTLD_NOW);
    if (h == nullptr)
      return SgemmFn{nullptr};
    using SetT = void (*)(int);
    if (auto st = reinterpret_cast<SetT>(dlsym(h, "openblas_set_num_threads")))
      st(16);
    return reinterpret_cast<SgemmFn>(dlsym(h, "cblas_sgemm"));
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

}  // namespace mbufo::core::npu