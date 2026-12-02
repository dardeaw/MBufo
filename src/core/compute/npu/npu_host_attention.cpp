#include "src/core/compute/npu/npu_host_attention.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "src/core/compute/npu/npu_host_threads.hpp"

namespace mbufo::core::npu {

namespace {
// Queries handled together: each K / V row is loaded once and reused for all
// of them, so the loop is bound by arithmetic instead of by streaming K and V
// from cache once per query.
constexpr std::size_t kQueryBlock = 32;
}  // namespace

void HostAttention(const float* q, const float* k, const float* v,
                   const HostAttentionParams& p, float* ctx) {
  const std::size_t n = p.n, H = p.heads, KVH = p.kv_heads, hd = p.head_dim;
  const std::size_t group = H / KVH;
  const std::size_t n_qb = (n + kQueryBlock - 1) / kQueryBlock;
  const std::size_t q_stride = H * hd, kv_stride = KVH * hd;

#pragma omp parallel num_threads(HostThreads())
  {
    std::vector<float> sc(kQueryBlock * n);
    std::vector<float> acc(kQueryBlock * hd);
#pragma omp for collapse(2) schedule(dynamic, 1)
    for (std::size_t h = 0; h < H; ++h) {
      for (std::size_t qb = 0; qb < n_qb; ++qb) {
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

        // Scores for the whole tile range (entries outside a query's own
        // [lo, lim) are computed but never read).
        for (std::size_t j = tile_lo; j < tile_lim; ++j) {
          const float* kj = k + j * kv_stride + kvh * hd;
          for (std::size_t b = 0; b < nq; ++b) {
            const float* qi = q + (i0 + b) * q_stride + h * hd;
            float dot = 0.0F;
#pragma omp simd reduction(+ : dot)
            for (std::size_t d = 0; d < hd; ++d)
              dot += qi[d] * kj[d];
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
            s[j] = std::exp(s[j] - mx);
            sum += s[j];
          }
          inv[b] = static_cast<float>(1.0 / sum);
        }

        std::fill(acc.begin(), acc.begin() + nq * hd, 0.0F);
        for (std::size_t j = tile_lo; j < tile_lim; ++j) {
          const float* vj = v + j * kv_stride + kvh * hd;
          for (std::size_t b = 0; b < nq; ++b) {
            if (j < lo[b] || j >= lim[b])
              continue;
            const float w = sc[b * n + j] * inv[b];
            float* a = acc.data() + b * hd;
#pragma omp simd
            for (std::size_t d = 0; d < hd; ++d)
              a[d] += w * vj[d];
          }
        }
        for (std::size_t b = 0; b < nq; ++b) {
          std::copy(acc.begin() + b * hd, acc.begin() + (b + 1) * hd,
                    ctx + (i0 + b) * q_stride + h * hd);
        }
      }
    }
  }
}

}  // namespace mbufo::core::npu