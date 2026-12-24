#include "src/core/compute/npu/npu_host_attention.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "src/core/compute/npu/npu_host_math.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"

namespace mbufo::core::npu {

namespace {
// Queries handled together: each K / V row is loaded once and reused for all
// of them, so the loop is bound by arithmetic instead of by streaming K and V
// from cache once per query.
constexpr std::size_t kQueryBlock = 32;

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#define MBUFO_HOST_ATTN_AVX512 1

// One head, nq queries against rows [tile_lo, tile_lim); query b only attends
// to [lo[b], lim[b]). hd is a multiple of 16. sc is nq x n scratch, acc
// receives nq x hd.
__attribute__((target("avx512f"))) void AttendTileAvx512(
    const float* q, std::size_t q_stride, std::size_t nq, const float* k,
    const float* v, std::size_t kv_stride, std::size_t tile_lo,
    std::size_t tile_lim, const std::size_t* lo, const std::size_t* lim,
    std::size_t n, std::size_t hd, float scale, float* sc, float* acc) {
  const __m512 vscale = _mm512_set1_ps(scale);
  for (std::size_t j = tile_lo; j < tile_lim; ++j) {
    const float* kj = k + j * kv_stride;
    std::size_t b = 0;
    for (; b + 4 <= nq; b += 4) {
      const float* q0 = q + b * q_stride;
      const float* q1 = q0 + q_stride;
      const float* q2 = q1 + q_stride;
      const float* q3 = q2 + q_stride;
      __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
      for (std::size_t d = 0; d < hd; d += 16) {
        const __m512 kd = _mm512_loadu_ps(kj + d);
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + d), kd, s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + d), kd, s1);
        s2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + d), kd, s2);
        s3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + d), kd, s3);
      }
      sc[b * n + j] = _mm512_reduce_add_ps(_mm512_mul_ps(s0, vscale));
      sc[(b + 1) * n + j] = _mm512_reduce_add_ps(_mm512_mul_ps(s1, vscale));
      sc[(b + 2) * n + j] = _mm512_reduce_add_ps(_mm512_mul_ps(s2, vscale));
      sc[(b + 3) * n + j] = _mm512_reduce_add_ps(_mm512_mul_ps(s3, vscale));
    }
    for (; b < nq; ++b) {
      const float* qb = q + b * q_stride;
      __m512 s = _mm512_setzero_ps();
      for (std::size_t d = 0; d < hd; d += 16)
        s = _mm512_fmadd_ps(_mm512_loadu_ps(qb + d), _mm512_loadu_ps(kj + d),
                            s);
      sc[b * n + j] = _mm512_reduce_add_ps(_mm512_mul_ps(s, vscale));
    }
  }
  for (std::size_t b = 0; b < nq; ++b) {
    float* s = sc + b * n;
    const float inv = 1.0F / SoftmaxExpRow(s + lo[b], lim[b] - lo[b]);
    std::fill(s + tile_lo, s + lo[b], 0.0F);
    std::fill(s + lim[b], s + tile_lim, 0.0F);
    for (std::size_t j = lo[b]; j < lim[b]; ++j)
      s[j] *= inv;
  }
  std::fill(acc, acc + nq * hd, 0.0F);
  std::size_t j = tile_lo;
  for (; j + 4 <= tile_lim; j += 4) {
    const float* v0 = v + j * kv_stride;
    const float* v1 = v0 + kv_stride;
    const float* v2 = v1 + kv_stride;
    const float* v3 = v2 + kv_stride;
    for (std::size_t b = 0; b < nq; ++b) {
      const float* s = sc + b * n + j;
      const __m512 w0 = _mm512_set1_ps(s[0]), w1 = _mm512_set1_ps(s[1]);
      const __m512 w2 = _mm512_set1_ps(s[2]), w3 = _mm512_set1_ps(s[3]);
      float* a = acc + b * hd;
      for (std::size_t d = 0; d < hd; d += 16) {
        __m512 x = _mm512_loadu_ps(a + d);
        x = _mm512_fmadd_ps(w0, _mm512_loadu_ps(v0 + d), x);
        x = _mm512_fmadd_ps(w1, _mm512_loadu_ps(v1 + d), x);
        x = _mm512_fmadd_ps(w2, _mm512_loadu_ps(v2 + d), x);
        x = _mm512_fmadd_ps(w3, _mm512_loadu_ps(v3 + d), x);
        _mm512_storeu_ps(a + d, x);
      }
    }
  }
  for (; j < tile_lim; ++j) {
    const float* vj = v + j * kv_stride;
    for (std::size_t b = 0; b < nq; ++b) {
      const __m512 w = _mm512_set1_ps(sc[b * n + j]);
      float* a = acc + b * hd;
      for (std::size_t d = 0; d < hd; d += 16)
        _mm512_storeu_ps(a + d, _mm512_fmadd_ps(w, _mm512_loadu_ps(vj + d),
                                                _mm512_loadu_ps(a + d)));
    }
  }
}
#endif
}  // namespace

void HostAttention(const float* q, const float* k, const float* v,
                   const HostAttentionParams& p, float* ctx) {
  const std::size_t n = p.n, H = p.heads, KVH = p.kv_heads, hd = p.head_dim;
  const std::size_t group = H / KVH;
  const std::size_t n_qb = (n + kQueryBlock - 1) / kQueryBlock;
  const std::size_t q_stride = H * hd, kv_stride = KVH * hd;

  PoolFor(H * n_qb, [&](std::size_t w0, std::size_t w1) {
    std::vector<float> sc(kQueryBlock * n);
    std::vector<float> acc(kQueryBlock * hd);
    for (std::size_t w = w0; w < w1; ++w) {
      const std::size_t h = w / n_qb;
      const std::size_t qb = w % n_qb;
      const std::size_t i0 = qb * kQueryBlock;
      const std::size_t nq = std::min(kQueryBlock, n - i0);
      const std::size_t kvh = h / group;

      std::size_t lo[kQueryBlock], lim[kQueryBlock];
      std::size_t tile_lo = n, tile_lim = 0;
      for (std::size_t b = 0; b < nq; ++b) {
        const std::size_t i = i0 + b;
        lo[b] = 0;
        lim[b] = p.causal ? i + 1 : n;
        if (p.window > 0) {
          lo[b] = i > p.window ? i - p.window : 0;
          lim[b] = std::min<std::size_t>(lim[b], i + p.window + 1);
        }
        tile_lo = std::min(tile_lo, lo[b]);
        tile_lim = std::max(tile_lim, lim[b]);
      }

#ifdef MBUFO_HOST_ATTN_AVX512
      static const bool avx512 = __builtin_cpu_supports("avx512f");
      if (avx512 && hd % 16 == 0) {
        AttendTileAvx512(q + i0 * q_stride + h * hd, q_stride, nq, k + kvh * hd,
                         v + kvh * hd, kv_stride, tile_lo, tile_lim, lo, lim, n,
                         hd, p.scale, sc.data(), acc.data());
        for (std::size_t b = 0; b < nq; ++b)
          std::copy(acc.begin() + b * hd, acc.begin() + (b + 1) * hd,
                    ctx + (i0 + b) * q_stride + h * hd);
        continue;
      }
#endif

      const bool uniform_range = (!p.causal && p.window == 0);
      for (std::size_t j = tile_lo; j < tile_lim; ++j) {
        const float* kj = k + j * kv_stride + kvh * hd;
        for (std::size_t b = 0; b < nq; ++b) {
          if (!uniform_range && (j < lo[b] || j >= lim[b])) continue;
          const float* qi = q + (i0 + b) * q_stride + h * hd;
          float dot = 0.0F;
          for (std::size_t d = 0; d < hd; ++d) dot += qi[d] * kj[d];
          sc[b * n + j] = dot * p.scale;
        }
      }

      float inv[kQueryBlock];
      for (std::size_t b = 0; b < nq; ++b) {
        float* s = sc.data() + b * n;
        float mx = -INFINITY;
        for (std::size_t j = lo[b]; j < lim[b]; ++j)
          mx = std::max(mx, s[j]);
        double sum = 0.0;
        for (std::size_t j = lo[b]; j < lim[b]; ++j) {
          const float e = std::exp(s[j] - mx);
          s[j] = e;
          sum += e;
        }
        inv[b] = static_cast<float>(1.0 / sum);
      }

      std::fill(acc.begin(), acc.begin() + nq * hd, 0.0F);
      for (std::size_t j = tile_lo; j < tile_lim; ++j) {
        const float* vj = v + j * kv_stride + kvh * hd;
        for (std::size_t b = 0; b < nq; ++b) {
          if (!uniform_range && (j < lo[b] || j >= lim[b])) continue;
          const float wgt = sc[b * n + j] * inv[b];
          float* a = acc.data() + b * hd;
          for (std::size_t d = 0; d < hd; ++d) a[d] += wgt * vj[d];
        }
      }
      for (std::size_t b = 0; b < nq; ++b) {
        std::copy(acc.begin() + b * hd, acc.begin() + (b + 1) * hd,
                  ctx + (i0 + b) * q_stride + h * hd);
      }
    }
  }, 1);
}

}  // namespace mbufo::core::npu