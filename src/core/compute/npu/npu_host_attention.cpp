#include "src/core/compute/npu/npu_host_attention.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

#include "src/core/compute/npu/npu_host_math.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"

namespace mbufo::core::npu {

namespace {
// Queries handled together: each packed K / V panel is loaded once and reused
// for all of them.
constexpr std::size_t kQueryBlock = 48;

/// Key j of a text: from the shared prefix or from its own rows.
struct KeyRows {
  const float* prefix;
  const float* own;
  std::size_t n_prefix;
  std::size_t stride;
  const float* Row(std::size_t j) const {
    return j < n_prefix ? prefix + j * stride : own + (j - n_prefix) * stride;
  }
};

/// Keys [lo, lim) that query i (counted from the start of the prefix) sees.
std::pair<std::size_t, std::size_t> Visible(const HostAttentionParams& p,
                                            std::size_t i, std::size_t m) {
  std::size_t lo = 0, lim = p.causal ? i + 1 : m;
  if (p.window > 0) {
    lo = i > p.window ? i - p.window : 0;
    lim = std::min(lim, i + p.window + 1);
  }
  return {lo, lim};
}

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#define MBUFO_HOST_ATTN_AVX512 1

constexpr std::size_t kPanel = 32;  // keys per K panel, columns per V strip
constexpr std::size_t kRows = 12;   // queries per register block

/// s[b][0..32) = sum_d q[b][d] * panel[d][0..32) for R queries.
template<std::size_t R>
__attribute__((target("avx512f"))) void ScorePanel(const float* q,
                                                   const float* panel,
                                                   std::size_t hd, float* s,
                                                   std::size_t s_stride) {
  __m512 a[R], c[R];
  for (std::size_t b = 0; b < R; ++b)
    a[b] = c[b] = _mm512_setzero_ps();
  for (std::size_t d = 0; d < hd; ++d) {
    const __m512 k0 = _mm512_loadu_ps(panel + d * kPanel);
    const __m512 k1 = _mm512_loadu_ps(panel + d * kPanel + 16);
    for (std::size_t b = 0; b < R; ++b) {
      const __m512 v = _mm512_set1_ps(q[b * hd + d]);
      a[b] = _mm512_fmadd_ps(v, k0, a[b]);
      c[b] = _mm512_fmadd_ps(v, k1, c[b]);
    }
  }
  for (std::size_t b = 0; b < R; ++b) {
    _mm512_storeu_ps(s + b * s_stride, a[b]);
    _mm512_storeu_ps(s + b * s_stride + 16, c[b]);
  }
}

/// out[b][0..32) = sum_j s[b][j] * strip[j][0..32) for R queries.
template<std::size_t R>
__attribute__((target("avx512f"))) void ValueStrip(
    const float* s, std::size_t s_stride, const float* strip, std::size_t j0,
    std::size_t j1, float* out, std::size_t out_stride) {
  __m512 a[R], c[R];
  for (std::size_t b = 0; b < R; ++b)
    a[b] = c[b] = _mm512_setzero_ps();
  for (std::size_t j = j0; j < j1; ++j) {
    const __m512 v0 = _mm512_loadu_ps(strip + j * kPanel);
    const __m512 v1 = _mm512_loadu_ps(strip + j * kPanel + 16);
    for (std::size_t b = 0; b < R; ++b) {
      const __m512 w = _mm512_set1_ps(s[b * s_stride + j]);
      a[b] = _mm512_fmadd_ps(w, v0, a[b]);
      c[b] = _mm512_fmadd_ps(w, v1, c[b]);
    }
  }
  for (std::size_t b = 0; b < R; ++b) {
    _mm512_storeu_ps(out + b * out_stride, a[b]);
    _mm512_storeu_ps(out + b * out_stride + 16, c[b]);
  }
}

using ScoreFn = void (*)(const float*, const float*, std::size_t, float*,
                         std::size_t);
using ValueFn = void (*)(const float*, std::size_t, const float*, std::size_t,
                         std::size_t, float*, std::size_t);
template<std::size_t... I>
constexpr std::array<ScoreFn, kRows> ScoreFns(std::index_sequence<I...>) {
  return {&ScorePanel<I + 1>...};
}
template<std::size_t... I>
constexpr std::array<ValueFn, kRows> ValueFns(std::index_sequence<I...>) {
  return {&ValueStrip<I + 1>...};
}
constexpr auto kScore = ScoreFns(std::make_index_sequence<kRows>{});
constexpr auto kValue = ValueFns(std::make_index_sequence<kRows>{});

__attribute__((target("avx512f"))) void ScaleRow(float* s, std::size_t n,
                                                 float f) {
  const __m512 v = _mm512_set1_ps(f);
  std::size_t j = 0;
  for (; j + 16 <= n; j += 16)
    _mm512_storeu_ps(s + j, _mm512_mul_ps(_mm512_loadu_ps(s + j), v));
  for (; j < n; ++j)
    s[j] *= f;
}

__attribute__((target("avx512f"))) void AddGridBias(
    float* s, const HostAttentionGridBias& g, std::size_t at) {
  const float* row = g.row + at * g.rows;
  const float* col = g.col + at * g.cols;
  for (std::size_t r = 0; r < g.rows; ++r, s += g.cols) {
    const __m512 base = _mm512_set1_ps(row[r]);
    for (std::size_t c = 0; c < g.cols; c += 16) {
      const std::size_t left = g.cols - c;
      const __mmask16 m =
          left >= 16 ? __mmask16(0xFFFF) : __mmask16((1U << left) - 1U);
      const __m512 v = _mm512_maskz_loadu_ps(m, s + c);
      const __m512 b = _mm512_maskz_loadu_ps(m, col + c);
      _mm512_mask_storeu_ps(s + c, m, _mm512_add_ps(v, _mm512_add_ps(base, b)));
    }
  }
}

/// Transposes 16 rows of 16 floats: out[d][j] = rows[j][d], out rows are
/// kPanel floats apart.
__attribute__((target("avx512f"))) void Transpose16(const float* const* rows,
                                                    std::size_t d0,
                                                    float* out) {
  __m512 r[16], t[16];
  for (int i = 0; i < 16; ++i)
    r[i] = _mm512_loadu_ps(rows[i] + d0);
  for (int i = 0; i < 16; i += 2) {
    t[i] = _mm512_unpacklo_ps(r[i], r[i + 1]);
    t[i + 1] = _mm512_unpackhi_ps(r[i], r[i + 1]);
  }
  for (int i = 0; i < 16; i += 4) {
    r[i] = _mm512_shuffle_ps(t[i], t[i + 2], 0x44);
    r[i + 1] = _mm512_shuffle_ps(t[i], t[i + 2], 0xEE);
    r[i + 2] = _mm512_shuffle_ps(t[i + 1], t[i + 3], 0x44);
    r[i + 3] = _mm512_shuffle_ps(t[i + 1], t[i + 3], 0xEE);
  }
  for (int i = 0; i < 4; ++i) {
    t[i] = _mm512_shuffle_f32x4(r[i], r[i + 4], 0x88);
    t[i + 4] = _mm512_shuffle_f32x4(r[i], r[i + 4], 0xDD);
    t[i + 8] = _mm512_shuffle_f32x4(r[i + 8], r[i + 12], 0x88);
    t[i + 12] = _mm512_shuffle_f32x4(r[i + 8], r[i + 12], 0xDD);
  }
  for (int i = 0; i < 4; ++i) {
    r[i] = _mm512_shuffle_f32x4(t[i], t[i + 8], 0x88);
    r[i + 8] = _mm512_shuffle_f32x4(t[i], t[i + 8], 0xDD);
    r[i + 4] = _mm512_shuffle_f32x4(t[i + 4], t[i + 12], 0x88);
    r[i + 12] = _mm512_shuffle_f32x4(t[i + 4], t[i + 12], 0xDD);
  }
  for (int i = 0; i < 16; ++i)
    _mm512_storeu_ps(out + static_cast<std::size_t>(i) * kPanel, r[i]);
}

/// One text and kv head, packed: K as panels of 32 keys ([hd][32] each), V as
/// strips of 32 columns ([m][32] each).
struct Packed {
  std::size_t k_at, v_at;
};

void PackKeys(const KeyRows& k, std::size_t p0, std::size_t p1, std::size_t m,
              std::size_t hd, float* out) {
  static constexpr float kZero[1024] = {};
  const std::vector<float> wide(hd > 1024 ? hd : 0, 0.0F);
  const float* zero = hd > 1024 ? wide.data() : kZero;
  for (std::size_t p = p0; p < p1; ++p)
    for (std::size_t half = 0; half < 2; ++half) {
      const float* rows[16];
      for (std::size_t i = 0; i < 16; ++i) {
        const std::size_t j = p * kPanel + half * 16 + i;
        rows[i] = j < m ? k.Row(j) : zero;
      }
      std::size_t d = 0;
      for (; d + 16 <= hd; d += 16)
        Transpose16(rows, d, out + (p * hd + d) * kPanel + half * 16);
      if (d < hd) {
        float in[16][16] = {}, turned[16 * kPanel];
        const float* at[16];
        for (std::size_t i = 0; i < 16; ++i)
          at[i] = std::copy(rows[i] + d, rows[i] + hd, in[i]) - (hd - d);
        Transpose16(at, 0, turned);
        for (std::size_t i = 0; d + i < hd; ++i)
          std::copy_n(turned + i * kPanel, 16,
                      out + (p * hd + d + i) * kPanel + half * 16);
      }
    }
}

void PackValues(const KeyRows& v, std::size_t j0, std::size_t j1, std::size_t m,
                std::size_t hd, float* out) {
  for (std::size_t j = j0; j < j1; ++j) {
    const float* row = v.Row(j);
    for (std::size_t c = 0; c < hd; c += kPanel) {
      float* d = out + c * m + j * kPanel;
      const std::size_t w = std::min(kPanel, hd - c);
      std::copy(row + c, row + c + w, d);
      std::fill(d + w, d + kPanel, 0.0F);
    }
  }
}

void AttendAvx512(const float* q, const float* k, const float* v,
                  const HostAttentionParams& p,
                  std::span<const HostAttentionSegment> segs, float* ctx) {
  const std::size_t H = p.heads, KVH = p.kv_heads, hd = p.head_dim;
  const std::size_t group = H / KVH, q_stride = H * hd, kv_stride = KVH * hd;
  const std::size_t strips = (hd + kPanel - 1) / kPanel;
  struct Job {
    std::uint32_t seg, head, row;
  };
  struct Pack {
    std::uint32_t seg, kvh, panel;
  };
  std::vector<Packed> packed(segs.size() * KVH);
  std::vector<Job> jobs;
  std::vector<Pack> packs;
  std::size_t total = 0;
  for (std::size_t s = 0; s < segs.size(); ++s) {
    const std::size_t len = segs[s].end - segs[s].begin;
    const std::size_t m = segs[s].prefix + len;
    const std::size_t panels = (m + kPanel - 1) / kPanel;
    for (std::size_t h = 0; h < KVH; ++h) {
      packed[s * KVH + h] = {total, total + panels * kPanel * hd};
      total += (panels * hd + strips * m) * kPanel;
      for (std::size_t c = 0; c < panels; c += 4)
        packs.push_back({std::uint32_t(s), std::uint32_t(h), std::uint32_t(c)});
    }
  }
  // All blocks of a kv head's queries run close together, while its panels
  // are still in the shared cache.
  for (std::size_t s = 0; s < segs.size(); ++s)
    for (std::size_t h = 0; h < H; ++h)
      for (std::size_t r = segs[s].begin; r < segs[s].end; r += kQueryBlock)
        jobs.push_back({std::uint32_t(s), std::uint32_t(h), std::uint32_t(r)});
  // Kept between calls: a fresh buffer of this size costs more in page faults
  // than the packing itself.
  thread_local std::vector<float> storage;
  if (storage.size() < total)
    storage.resize(total);
  float* const buf = storage.data();

  const auto rows_of = [&](const float* pre, const float* own, std::size_t s,
                           std::size_t h) {
    return KeyRows{pre == nullptr ? nullptr : pre + h * hd,
                   own + segs[s].begin * kv_stride + h * hd, segs[s].prefix,
                   kv_stride};
  };
  PoolFor(
      packs.size(),
      [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) {
          const auto [s, h, c] = packs[i];
          const std::size_t m = segs[s].prefix + segs[s].end - segs[s].begin;
          const Packed& at = packed[s * KVH + h];
          const std::size_t c1 =
              std::min<std::size_t>(c + 4, (m + kPanel - 1) / kPanel);
          PackKeys(rows_of(p.prefix_k, k, s, h), c, c1, m, hd, buf + at.k_at);
          PackValues(rows_of(p.prefix_v, v, s, h), c * kPanel,
                     std::min(m, c1 * kPanel), m, hd, buf + at.v_at);
        }
      },
      1);

  PoolFor(
      jobs.size(),
      [&](std::size_t b0, std::size_t b1) {
        thread_local std::vector<float> scratch;
        for (std::size_t w = b0; w < b1; ++w) {
          const auto [si, h, r0] = jobs[w];
          const HostAttentionSegment& seg = segs[si];
          const std::size_t m = seg.prefix + seg.end - seg.begin;
          const std::size_t nq =
              std::min<std::size_t>(kQueryBlock, seg.end - r0);
          const std::size_t i0 = seg.prefix + r0 - seg.begin;
          const Packed& at = packed[si * KVH + h / group];
          // One extra line keeps the score rows out of the same cache sets.
          const std::size_t stride = (m + kPanel - 1) / kPanel * kPanel + 16;
          const std::size_t out_w = strips * kPanel;
          const std::size_t need =
              kQueryBlock * hd + kRows * stride + kRows * out_w;
          if (scratch.size() < need)
            scratch.resize(need);
          float* const qp = scratch.data();
          float* const sc = qp + kQueryBlock * hd;
          float* const acc = sc + kRows * stride;
          for (std::size_t b = 0; b < nq; ++b) {
            const float* src = q + (r0 + b) * q_stride + h * hd;
            for (std::size_t d = 0; d < hd; ++d)
              qp[b * hd + d] = src[d] * p.scale;
          }
          for (std::size_t g = 0; g < nq; g += kRows) {
            const std::size_t R = std::min(kRows, nq - g);
            const std::size_t lo = Visible(p, i0 + g, m).first;
            const std::size_t lim = Visible(p, i0 + g + R - 1, m).second;
            const std::size_t c0 = lo / kPanel,
                              c1 = (lim + kPanel - 1) / kPanel;
            for (std::size_t c = c0; c < c1; ++c)
              kScore[R - 1](qp + g * hd, buf + at.k_at + c * kPanel * hd, hd,
                            sc + c * kPanel, stride);
            for (std::size_t b = 0; b < R; ++b) {
              const auto [l, u] = Visible(p, i0 + g + b, m);
              float* s = sc + b * stride;
              if (p.grid != nullptr)
                AddGridBias(s, *p.grid, (r0 + g + b) * H + h);
              ScaleRow(s + l, u - l, 1.0F / SoftmaxExpRow(s + l, u - l));
              std::fill(s + lo, s + l, 0.0F);
              std::fill(s + u, s + lim, 0.0F);
            }
            for (std::size_t t = 0; t < strips; ++t)
              kValue[R - 1](sc, stride, buf + at.v_at + t * kPanel * m, lo, lim,
                            acc + t * kPanel, out_w);
            for (std::size_t b = 0; b < R; ++b)
              std::copy(acc + b * out_w, acc + b * out_w + hd,
                        ctx + (r0 + g + b) * q_stride + h * hd);
          }
        }
      },
      1);
}
#endif

void AttendScalar(const float* q, const float* k, const float* v,
                  const HostAttentionParams& p,
                  std::span<const HostAttentionSegment> segs, float* ctx) {
  const std::size_t H = p.heads, KVH = p.kv_heads, hd = p.head_dim;
  const std::size_t group = H / KVH, kv_stride = KVH * hd;
  for (const HostAttentionSegment& seg : segs) {
    const std::size_t m = seg.prefix + seg.end - seg.begin;
    PoolFor((seg.end - seg.begin) * H,
            [&](std::size_t b, std::size_t e) {
              std::vector<float> s(m);
              for (std::size_t w = b; w < e; ++w) {
                const std::size_t r = w / H, h = w % H, at = h / group * hd;
                const auto rows = [&](const float* pre, const float* own) {
                  return KeyRows{pre == nullptr ? nullptr : pre + at,
                                 own + seg.begin * kv_stride + at, seg.prefix,
                                 kv_stride};
                };
                const KeyRows kr = rows(p.prefix_k, k),
                              vr = rows(p.prefix_v, v);
                const float* qi = q + ((seg.begin + r) * H + h) * hd;
                float* out = ctx + ((seg.begin + r) * H + h) * hd;
                const auto [lo, lim] = Visible(p, seg.prefix + r, m);
                float mx = -INFINITY;
                for (std::size_t j = lo; j < lim; ++j) {
                  const float* kj = kr.Row(j);
                  float dot = 0.0F;
                  for (std::size_t d = 0; d < hd; ++d)
                    dot += qi[d] * kj[d];
                  s[j] = dot * p.scale;
                  if (p.grid != nullptr) {
                    const HostAttentionGridBias& g = *p.grid;
                    const std::size_t at = (seg.begin + r) * H + h;
                    s[j] += g.row[at * g.rows + j / g.cols] +
                            g.col[at * g.cols + j % g.cols];
                  }
                  mx = std::max(mx, s[j]);
                }
                double sum = 0.0;
                for (std::size_t j = lo; j < lim; ++j)
                  sum += s[j] = std::exp(s[j] - mx);
                const float inv = static_cast<float>(1.0 / sum);
                std::fill(out, out + hd, 0.0F);
                for (std::size_t j = lo; j < lim; ++j) {
                  const float* vj = vr.Row(j);
                  const float wgt = s[j] * inv;
                  for (std::size_t d = 0; d < hd; ++d)
                    out[d] += wgt * vj[d];
                }
              }
            },
            8);
  }
}
}  // namespace

void HostAttention(const float* q, const float* k, const float* v,
                   const HostAttentionParams& p, float* ctx) {
  const HostAttentionSegment all{0, p.n, 0};
  const std::span<const HostAttentionSegment> segs =
      p.segments.empty() ? std::span(&all, 1) : p.segments;
#ifdef MBUFO_HOST_ATTN_AVX512
  static const bool avx512 = __builtin_cpu_supports("avx512f");
  if (avx512) {
    AttendAvx512(q, k, v, p, segs, ctx);
    return;
  }
#endif
  AttendScalar(q, k, v, p, segs, ctx);
}

}  // namespace mbufo::core::npu
