#include "src/models/gemma4/mtp.hpp"

#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "src/models/gemma4/kernels/kernels.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/core/hip/pinned_copy.hpp"
#endif

namespace mbufo::models::gemma4 {
namespace {

#if defined(ENGINE_ENABLE_HIP)

constexpr std::uint32_t kHidden = 1024;
constexpr std::uint32_t kFf = 8192;
constexpr std::uint32_t kLayers = 4;
constexpr std::uint32_t kHeads = 16;
constexpr std::uint32_t kHeadDimSwa = 256;
constexpr std::uint32_t kHeadDimFull = 512;

__global__ void ConcatTwoKernel(const float* __restrict__ a,
                                const float* __restrict__ b,
                                float* __restrict__ out, std::uint32_t dim) {
  const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < dim) {
    out[idx] = a[idx];
  } else if (idx < 2u * dim) {
    out[idx] = b[idx - dim];
  }
}

/// The best logit of one part of a row, and the part's sum of
/// exp(logit - best).
struct DraftTop {
  float value;
  std::int32_t index;
  float sum;
};
constexpr std::uint32_t kTopParts = 64;
constexpr std::uint32_t kTopThreads = 256;

__global__ void DraftTopKernel(const float* __restrict__ logits,
                               DraftTop* __restrict__ out,
                               std::uint32_t vocab) {
  __shared__ float value[kTopThreads];
  __shared__ std::int32_t index[kTopThreads];
  const std::uint32_t t = threadIdx.x;
  const float* row = logits + static_cast<std::size_t>(blockIdx.y) * vocab;
  const std::uint32_t first = blockIdx.x * kTopThreads + t;
  float best = -INFINITY;
  std::int32_t at = INT32_MAX;
  for (std::uint32_t i = first; i < vocab; i += kTopParts * kTopThreads)
    if (row[i] > best) {
      best = row[i];
      at = static_cast<std::int32_t>(i);
    }
  value[t] = best;
  index[t] = at;
  for (std::uint32_t half = kTopThreads / 2; half > 0; half /= 2) {
    __syncthreads();
    if (t < half &&
        (value[t + half] > value[t] ||
         (value[t + half] == value[t] && index[t + half] < index[t]))) {
      value[t] = value[t + half];
      index[t] = index[t + half];
    }
  }
  __syncthreads();
  best = value[0];
  at = index[0];
  float sum = 0.0F;
  for (std::uint32_t i = first; i < vocab; i += kTopParts * kTopThreads)
    sum += expf(row[i] - best);
  __syncthreads();
  value[t] = sum;
  for (std::uint32_t half = kTopThreads / 2; half > 0; half /= 2) {
    __syncthreads();
    if (t < half)
      value[t] += value[t + half];
  }
  if (t == 0)
    out[blockIdx.y * kTopParts + blockIdx.x] = {best, at, value[0]};
}

struct MatRef {
  const void* dev{nullptr};
  int type{0};
  std::uint64_t row_bytes{0};
};

#endif  // ENGINE_ENABLE_HIP

}  // namespace

struct MtpDrafter::Impl {
#if defined(ENGINE_ENABLE_HIP)
  std::uint32_t vocab{0};
  std::uint32_t backbone{0};
  float rms_eps{1e-6F};
  int swa_layer{-1};
  int full_layer{-1};

  struct L {
    const float* attn_norm{nullptr};
    const float* post_attn_norm{nullptr};
    const float* post_ffw_norm{nullptr};
    MatRef wq;
    const float* wq_norm{nullptr};
    MatRef wo;
    const float* ffn_norm{nullptr};
    MatRef w_gate;
    MatRef w_up;
    MatRef w_down;
    float lscale_val{1.0F};
    std::uint32_t hd{0};
  } layer[kLayers];
  MatRef pre;
  MatRef post;
  const float* out_norm{nullptr};
  MatRef tok_embd;

  std::vector<void*> allocs;

  // scratch (device), one row per lane
  float* d_pre_in{nullptr};   // [2*backbone] F32
  float* d_h{nullptr};        // [hidden]
  float* d_norm{nullptr};     // [hidden]
  float* d_q{nullptr};        // [heads*512]
  float* d_attn{nullptr};     // [heads*512]
  float* d_proj{nullptr};     // [hidden]
  float* d_ffn{nullptr};      // [2*ff]
  float* d_logits{nullptr};   // [vocab] F32
  float* d_emb{nullptr};      // [backbone] target embeddings
  float* d_feedback{nullptr};  // [backbone] hidden for the next step
  DraftTop* d_top{nullptr};    // [kTopParts]

  void Alloc(std::uint32_t backbone_hidden) {
    const auto up = [&](auto*& p, std::size_t bytes) {
      void* raw = nullptr;
      if (hipMalloc(&raw, kMaxLanes * bytes) != hipSuccess) {
        throw std::runtime_error("MTP allocation failed");
      }
      allocs.push_back(raw);
      p = static_cast<std::decay_t<decltype(p)>>(raw);
    };
    up(d_pre_in, 2ull * backbone_hidden * sizeof(float));
    up(d_h, kHidden * sizeof(float));
    up(d_norm, kHidden * sizeof(float));
    up(d_q, kHeads * 512ull * sizeof(float));
    up(d_attn, kHeads * 512ull * sizeof(float));
    up(d_proj, kHidden * sizeof(float));
    up(d_ffn, 2ull * kFf * sizeof(float));
    up(d_logits, static_cast<std::size_t>(vocab) * sizeof(float));
    up(d_emb, backbone_hidden * sizeof(float));
    up(d_feedback, backbone_hidden * sizeof(float));
    up(d_top, kTopParts * sizeof(DraftTop));
  }
#endif
};

MtpDrafter::MtpDrafter() : impl_(std::make_unique<Impl>()) {}

MtpDrafter::~MtpDrafter() {
#if defined(ENGINE_ENABLE_HIP)
  if (impl_) {
    (void)hipStreamSynchronize(0);
    for (void* p : impl_->allocs) {
      (void)hipFree(p);
    }
  }
#endif
}

std::unique_ptr<MtpDrafter> MtpDrafter::Load(const std::string& path,
                                             std::uint32_t backbone_hidden,
                                             std::string* error_msg) {
#if defined(ENGINE_ENABLE_HIP)
  try {
    std::string err;
    auto reader = core::GgufReader::OpenFile(path, &err);
    if (reader == nullptr) {
      if (error_msg != nullptr) *error_msg = "MTP open failed: " + err;
      return nullptr;
    }
    auto drafter = std::unique_ptr<MtpDrafter>(new MtpDrafter());
    auto& im = *drafter->impl_;
    im.backbone = backbone_hidden;
    if (auto eps = reader->GetMetadataFloat32(
            "gemma4-assistant.attention.layer_norm_rms_epsilon")) {
      im.rms_eps = *eps;
    } else if (auto eps2 = reader->GetMetadataFloat32(
                   "gemma4.attention.layer_norm_rms_epsilon")) {
      im.rms_eps = *eps2;
    }

    const auto read_host_f32 = [&](const core::GgufTensorInfo* t,
                                   std::uint64_t n) -> std::vector<float> {
      std::vector<float> f(n, 0.0F);
      if (t->type == core::GgmlType::kF32) {
        std::memcpy(f.data(), t->data, n * sizeof(float));
      } else if (t->type == core::GgmlType::kF16) {
        const auto* src = static_cast<const __half*>(t->data);
        for (std::uint64_t i = 0; i < n; ++i) f[i] = __half2float(src[i]);
      } else if (t->type == core::GgmlType::kBF16) {
        const auto* src = static_cast<const std::uint16_t*>(t->data);
        for (std::uint64_t i = 0; i < n; ++i) {
          f[i] = std::bit_cast<float>(static_cast<std::uint32_t>(src[i]) << 16);
        }
      } else {
        throw std::runtime_error("MTP vector tensor must be F32/F16/BF16");
      }
      return f;
    };

    const auto load_vec = [&](const std::string& name,
                              std::uint64_t n) -> const float* {
      const auto* t = reader->FindTensor(name);
      if (t == nullptr) throw std::runtime_error("MTP tensor missing: " + name);
      auto f = read_host_f32(t, n);
      void* dev = nullptr;
      if (hipMalloc(&dev, n * sizeof(float)) != hipSuccess ||
          hipMemcpy(dev, f.data(), n * sizeof(float), hipMemcpyHostToDevice) !=
              hipSuccess) {
        if (dev != nullptr) (void)hipFree(dev);
        throw std::runtime_error("MTP vec alloc/upload failed: " + name);
      }
      im.allocs.push_back(dev);
      return static_cast<const float*>(dev);
    };

    const auto load_mat = [&](const std::string& name, std::uint64_t cols,
                              std::uint64_t rows) -> MatRef {
      const auto* t = reader->FindTensor(name);
      if (t == nullptr) throw std::runtime_error("MTP tensor missing: " + name);
      if (t->dimensions.size() < 2 || t->dimensions[0] != cols ||
          t->dimensions[1] != rows) {
        throw std::runtime_error("MTP tensor " + name + " dims mismatch");
      }
      TensorRef tr;
      tr.data = t->data;
      tr.type = t->type;
      tr.cols = cols;
      tr.rows = rows;
      const int tp = static_cast<int>(t->type);
      if (tp != 0 && tp != 1 && tp != 2 && tp != 8 && tp != 30) {
        throw std::runtime_error("MTP unsupported quant type on " + name);
      }
      const std::uint64_t rb = tr.RowBytes();
      const std::size_t bytes = static_cast<std::size_t>(rb) * rows;
      void* dev = nullptr;
      if (hipMalloc(&dev, bytes) != hipSuccess) {
        throw std::runtime_error("MTP mat alloc failed: " + name);
      }
      if (std::getenv("GEMMA4_MTP_NODEQUANT") != nullptr) {
        (void)hipMemset(dev, 0, bytes);
      } else if (hip::UploadHostBytes(dev, t->data, bytes) != hipSuccess) {
        (void)hipFree(dev);
        throw std::runtime_error("MTP mat upload failed: " + name);
      }
      im.allocs.push_back(dev);
      return MatRef{dev, tp, rb};
    };

    const auto* emb = reader->FindTensor("token_embd.weight");
    if (emb == nullptr || emb->dimensions.size() < 2 ||
        emb->dimensions[0] != kHidden) {
      throw std::runtime_error("MTP token_embd has unexpected shape");
    }
    im.vocab = static_cast<std::uint32_t>(emb->dimensions[1]);
    im.tok_embd = load_mat("token_embd.weight", kHidden, im.vocab);
    im.pre = load_mat("nextn.pre_projection.weight", 2ull * backbone_hidden,
                      kHidden);
    im.post =
        load_mat("nextn.post_projection.weight", kHidden, backbone_hidden);
    im.out_norm = load_vec("output_norm.weight", kHidden);

    for (std::uint32_t il = 0; il < kLayers; ++il) {
      const auto p = "blk." + std::to_string(il) + ".";
      auto& L = im.layer[il];
      const auto* q = reader->FindTensor(p + "attn_q.weight");
      if (q == nullptr || q->dimensions.size() < 2 ||
          q->dimensions[0] != kHidden) {
        throw std::runtime_error("MTP attn_q shape unexpected at layer " +
                                 std::to_string(il));
      }
      L.hd = static_cast<std::uint32_t>(q->dimensions[1] / kHeads);
      if (L.hd != kHeadDimSwa && L.hd != kHeadDimFull) {
        throw std::runtime_error("MTP attn_q head dim unexpected");
      }
      L.attn_norm = load_vec(p + "attn_norm.weight", kHidden);
      L.post_attn_norm = load_vec(p + "post_attention_norm.weight", kHidden);
      L.post_ffw_norm = load_vec(p + "post_ffw_norm.weight", kHidden);
      L.wq = load_mat(p + "attn_q.weight", kHidden, kHeads * L.hd);
      L.wq_norm = load_vec(p + "attn_q_norm.weight", L.hd);
      L.wo = load_mat(p + "attn_output.weight", kHeads * L.hd, kHidden);
      L.ffn_norm = load_vec(p + "ffn_norm.weight", kHidden);
      L.w_gate = load_mat(p + "ffn_gate.weight", kHidden, kFf);
      L.w_up = load_mat(p + "ffn_up.weight", kHidden, kFf);
      L.w_down = load_mat(p + "ffn_down.weight", kFf, kHidden);
      const auto* ls_t = reader->FindTensor(p + "layer_output_scale.weight");
      if (ls_t == nullptr) {
        throw std::runtime_error("MTP missing layer_output_scale at layer " +
                                 std::to_string(il));
      }
      L.lscale_val = read_host_f32(ls_t, 1)[0];
    }
    im.Alloc(backbone_hidden);
    return drafter;
  } catch (const std::exception& e) {
    if (error_msg != nullptr) *error_msg = e.what();
    return nullptr;
  }
#else
  (void)path;
  (void)backbone_hidden;
  if (error_msg != nullptr) *error_msg = "MTP requires the HIP build";
  return nullptr;
#endif
}

std::uint32_t MtpDrafter::VocabSize() const noexcept { return impl_->vocab; }
std::uint32_t MtpDrafter::HiddenSize() const noexcept { return kHidden; }
std::uint32_t MtpDrafter::BackboneHidden() const noexcept {
  return impl_->backbone;
}
int MtpDrafter::SwaLayer() const noexcept { return impl_->swa_layer; }
int MtpDrafter::FullLayer() const noexcept { return impl_->full_layer; }

bool MtpDrafter::StepBatch(const Target& target, std::span<Lane* const> lanes,
                           std::string* error_msg) {
#if defined(ENGINE_ENABLE_HIP)
  const auto fail = [&](const char* why) {
    if (error_msg != nullptr)
      *error_msg = why;
    return false;
  };
  auto& im = *impl_;
  hipStream_t s = 0;
  const std::uint32_t bb = im.backbone;
  const float eps = im.rms_eps;
  const auto n = static_cast<std::uint32_t>(lanes.size());
  if (n == 0 || n > kMaxLanes)
    return fail("MTP draft batch width");
  std::int32_t tokens[kMaxLanes];
  for (std::uint32_t i = 0; i < n; ++i) {
    const Lane& lane = *lanes[i];
    if (lane.hidden == nullptr || lane.swa_k == nullptr ||
        lane.swa_v == nullptr || lane.full_k == nullptr ||
        lane.full_v == nullptr)
      return fail("MTP cross-attention KV missing");
    tokens[i] = lane.token;
  }

  // pre_projection(concat(target embedding, hidden)) -> d_h
  kernels::EmbedScale(target.embed, target.embed_type, tokens, im.d_emb, n, bb,
                      target.embed_scale, s);
  for (std::uint32_t i = 0; i < n; ++i)
    hipLaunchKernelGGL(
        ConcatTwoKernel, dim3((2u * bb + 255u) / 256u), dim3(256), 0, s,
        im.d_emb + static_cast<std::size_t>(i) * bb, lanes[i]->hidden,
        im.d_pre_in + static_cast<std::size_t>(i) * 2u * bb, bb);
  kernels::GemvBatched(im.pre.dev, im.pre.type, im.pre.row_bytes, 2ull * bb,
                       im.d_pre_in, im.d_h, n, kHidden, 0.0F, s);

  for (std::uint32_t il = 0; il < kLayers; ++il) {
    const auto& L = im.layer[il];
    const bool swa = L.hd == kHeadDimSwa;
    const std::uint32_t width = kHeads * L.hd;
    kernels::RmsNorm(im.d_h, L.attn_norm, im.d_norm, n, kHidden, eps, s);
    kernels::GemvBatched(L.wq.dev, L.wq.type, L.wq.row_bytes, kHidden,
                         im.d_norm, im.d_q, n, width, 0.0F, s);
    for (std::uint32_t i = 0; i < n; ++i) {
      const Lane& lane = *lanes[i];
      float* q = im.d_q + static_cast<std::size_t>(i) * width;
      kernels::PrepAttnQkv(q, nullptr, nullptr, L.wq_norm, nullptr, nullptr,
                           nullptr, nullptr, 1u, kHeads, 0u, false, false, L.hd,
                           L.hd, lane.position,
                           swa ? target.rope_theta_swa : target.rope_theta_full,
                           swa ? nullptr : target.rope_freqs_full, eps, s);
      kernels::AttentionCross(
          q, static_cast<const __half*>(swa ? lane.swa_k : lane.full_k),
          static_cast<const __half*>(swa ? lane.swa_v : lane.full_v),
          im.d_attn + static_cast<std::size_t>(i) * width, 1u, lane.position,
          lane.position, kHeads,
          swa ? target.swa_kv_heads : target.full_kv_heads, L.hd,
          swa ? target.swa_stride : target.full_stride,
          swa ? target.sliding_window : 0u, s);
    }
    kernels::GemvBatched(L.wo.dev, L.wo.type, L.wo.row_bytes, width, im.d_attn,
                         im.d_proj, n, kHidden, 0.0F, s);
    kernels::RmsNormAdd(im.d_proj, L.post_attn_norm, im.d_h, n, kHidden, eps,
                        1.0F, s);
    kernels::RmsNorm(im.d_h, L.ffn_norm, im.d_norm, n, kHidden, eps, s);
    if (L.w_gate.type == L.w_up.type) {
      kernels::GemvGateUpSwiglu(L.w_gate.dev, L.w_up.dev, L.w_gate.type,
                                L.w_gate.row_bytes, kHidden, im.d_norm,
                                im.d_ffn, n, kFf, s);
    } else {
      float* up = im.d_ffn + static_cast<std::size_t>(n) * kFf;
      kernels::GemvBatched(L.w_gate.dev, L.w_gate.type, L.w_gate.row_bytes,
                           kHidden, im.d_norm, im.d_ffn, n, kFf, 0.0F, s);
      kernels::GemvBatched(L.w_up.dev, L.w_up.type, L.w_up.row_bytes, kHidden,
                           im.d_norm, up, n, kFf, 0.0F, s);
      kernels::GeluTanhSwiglu(im.d_ffn, up, static_cast<std::size_t>(n) * kFf,
                              s);
    }
    kernels::GemvBatched(L.w_down.dev, L.w_down.type, L.w_down.row_bytes, kFf,
                         im.d_ffn, im.d_proj, n, kHidden, 0.0F, s);
    kernels::RmsNormAdd(im.d_proj, L.post_ffw_norm, im.d_h, n, kHidden, eps,
                        L.lscale_val, s);
  }

  // output_norm feeds both the tied LM head and the feedback projection.
  kernels::RmsNorm(im.d_h, im.out_norm, im.d_norm, n, kHidden, eps, s);
  kernels::GemvQkv(im.post.dev, im.post.type, im.post.row_bytes, bb,
                   im.tok_embd.dev, im.tok_embd.type, im.tok_embd.row_bytes,
                   nullptr, 0, 0, im.vocab, kHidden, im.d_norm, im.d_feedback,
                   im.d_logits, nullptr, n, s);
  hipLaunchKernelGGL(DraftTopKernel, dim3(kTopParts, n), dim3(kTopThreads), 0,
                     s, im.d_logits, im.d_top, im.vocab);
  DraftTop top[kMaxLanes * kTopParts];
  if (hipMemcpy(top, im.d_top, n * kTopParts * sizeof(DraftTop),
                hipMemcpyDeviceToHost) != hipSuccess)
    return fail("MTP draft download failed");
  for (std::uint32_t i = 0; i < n; ++i) {
    const DraftTop* parts = top + static_cast<std::size_t>(i) * kTopParts;
    DraftTop best = parts[0];
    for (std::uint32_t k = 1; k < kTopParts; ++k)
      if (parts[k].value > best.value)
        best = parts[k];
    float sum = 0.0F;
    for (std::uint32_t k = 0; k < kTopParts; ++k)
      sum += parts[k].sum * std::exp(parts[k].value - best.value);
    if (best.index < 0 || static_cast<std::uint32_t>(best.index) >= im.vocab ||
        !(sum > 0.0F))
      return fail("MTP draft logits are not finite");
    lanes[i]->token = best.index;
    lanes[i]->probability = 1.0F / sum;
    lanes[i]->hidden = im.d_feedback + static_cast<std::size_t>(i) * bb;
  }
  return true;
#else
  (void)target;
  (void)lanes;
  if (error_msg != nullptr)
    *error_msg = "MTP requires the HIP build";
  return false;
#endif
}

}  // namespace mbufo::models::gemma4
