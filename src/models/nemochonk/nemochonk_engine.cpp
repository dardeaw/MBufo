#include "src/models/nemochonk/nemochonk_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "src/core/compute/attention/blocked_kv.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/hip/device_error.hpp"
#include "src/core/hip/managed_alloc.hpp"
#include "src/core/hip/pinned_copy.hpp"
#include "src/core/hip/scratch_arena.hpp"
#include "src/core/hip/session_state.hpp"
#include "src/core/hip/state_memory.hpp"
#include "src/core/hip/state_region.hpp"
#include "src/core/hip/state_shared_page.hpp"
#include "src/core/hip/weight_upload.hpp"
#include "src/core/platform/prefault.hpp"
#include "src/mem/account.hpp"
#include "src/mem/ledger.hpp"
#include "src/mem/remap_barrier.hpp"
#include "src/mem/shared_rows.hpp"
#include "src/models/nemochonk/hip/nemochonk_prefill.hpp"
#include "src/models/nemochonk/nemochonk_weights.hpp"

namespace mbufo::models::nemochonk {

namespace {

/// HIP failures are DeviceErrors: the host tells a lost device from a
/// failed request.
void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw hip::DeviceError(
        std::string("nemochonk: ") + what + ": " + hipGetErrorString(e),
        hip::IsDeviceLoss(e));
}

constexpr std::size_t kAlign = 256;
std::size_t Up(std::size_t n) {
  return (n + kAlign - 1) / kAlign * kAlign;
}

/// Row strides of the matrix inputs (xa, xs, xf; hid; the normed latent):
/// padded off multiples of 256 floats, so the rows of a GEMM tile do not
/// share cache sets and DRAM channels.
constexpr int kLdE = hipk::ActStride(Config::kEmbd);
constexpr int kLdU = kLdE;  // mixer/FFN updates and the MTP residual
constexpr int kLdHid = hipk::ActStride(Config::kDenseFf);
constexpr int kLdLat = hipk::ActStride(Config::kLatent);
constexpr int kLdQ = hipk::ActStride(Config::kQ);           // attention o
constexpr int kLdGdp = hipk::ActStride(Config::kGdpInner);  // GDP o

/// Activations of the prompt passes' matrix-core kernels.
constexpr hipk::ActPrecision kPrefillPrecision = hipk::ActPrecision::kF16;
/// Q and P of the prompt passes' attention.
constexpr hipk::ActPrecision kAttentionPrecision = hipk::ActPrecision::kF16;

/// One GDP block's recurrent state followed by its conv history.
constexpr std::size_t kGdpStateFloats =
    static_cast<std::size_t>(Config::kGdpHeads) * Config::kGdpValue *
    Config::kGdpKey;
constexpr std::size_t kGdpConvFloats =
    static_cast<std::size_t>(Config::kGdpConv - 1) * Config::kGdpChannels;
constexpr std::size_t kGdpSnapFloats = kGdpStateFloats + kGdpConvFloats;

/// A prompt pass's relu2 FFN pair on F16 x: up writes hid as F16, which the
/// down GEMM rounds its input to anyway (the same values, half the hid
/// traffic, and the down's 192-token F16-x tile).
void UpDownF16(hipStream_t st, const hipk::Q8Matrix& up,
               const hipk::Q8Matrix& down, const float* x, float* hid, float* y,
               int rows) {
  _Float16* h16 = reinterpret_cast<_Float16*>(hid);
  hipk::GemmQ8(st, up, reinterpret_cast<const _Float16*>(x), kLdE, h16, kLdHid,
               rows, hipk::Epilogue::kRelu2);
  hipk::GemmQ8(st, down, h16, kLdHid, y, kLdU, rows, hipk::Epilogue::kStore);
}

std::size_t Q8Bytes(std::size_t n, std::size_t k) {
  const std::size_t ldq =
      static_cast<std::size_t>(hipk::Q8RowStride(static_cast<int>(k)));
  return Up(n * ldq) + Up(n * k / 32 * sizeof(__half));
}

/// The device layout of the weights: sizes first (to place them once with
/// hip::WeightAllocator), then the upload that fills them.
/// Blocks a repacked MXFP4 tensor (k, n, experts) occupies (Mxfp4Blocks).
/// Blocks a repack of `t` stores (paired: exactly its blocks).
std::size_t Mxfp4Stored(Tensor t, bool pairs) {
  if (pairs)
    return t->size_bytes / 17;
  const std::size_t kb = t->dimensions[0] / 32, n = t->dimensions[1];
  return hipk::Mxfp4Blocks(t->size_bytes / 17 / (n * kb), n, kb);
}

class WeightLoader {
public:
  WeightLoader(const core::GgufReader& reader, hipStream_t s)
      : reader_(reader), s_(s), converted_(s) {}

  // ---- planning ----
  void PlanQ8(std::size_t n, std::size_t k) { total_ += Q8Bytes(n, k); }
  void PlanBytes(std::size_t bytes) { total_ += Up(bytes); }
  [[nodiscard]] std::size_t total() const { return total_; }

  void Begin(void* arena) {
    base_ = static_cast<std::uint8_t*>(arena);
    used_ = 0;
    std::string error;
    upload_ = hip::WeightUpload::Create(reader_.GetMappedRegions(), &error);
    if (!upload_)
      throw std::runtime_error("nemochonk: weight upload: " + error);
    Check(hip::AllocateDevice(&staging_, kStaging), "staging buffer");
    Check(hipMalloc(&flag_, sizeof(int)), "flag");
  }

  void* Take(std::size_t bytes) {
    void* p = base_ + used_;
    used_ += Up(bytes);
    if (used_ > total_)
      throw std::logic_error("nemochonk: weight arena overflow");
    return p;
  }

  /// A Q8 matrix of `n` rows of `k` whose parts are filled by AddQ8Rows.
  hipk::Q8Matrix NewQ8(int n, int k) {
    hipk::Q8Matrix m;
    m.n = n;
    m.k = k;
    m.ldq = hipk::Q8RowStride(k);
    m.qs = static_cast<std::int8_t*>(Take(static_cast<std::size_t>(n) * m.ldq));
    m.d = static_cast<__half*>(
        Take(static_cast<std::size_t>(n) * k / 32 * sizeof(__half)));
    return m;
  }
  /// Rows [row0, row0 + rows of t) of `m` from Q8_0 tensor `t`.
  void AddQ8Rows(const hipk::Q8Matrix& m, int row0, Tensor t) {
    const std::size_t blocks = t->size_bytes / 34;
    auto* qs =
        const_cast<std::int8_t*>(m.qs) + static_cast<std::size_t>(row0) * m.ldq;
    auto* d =
        const_cast<__half*>(m.d) + static_cast<std::size_t>(row0) * m.k / 32;
    const int k = m.k, ldq = m.ldq;
    Stage(t, [=, this](const void* raw) {
      hipk::RepackQ8(s_, raw, qs, d, blocks, k, ldq);
    });
  }
  hipk::Q8Matrix Q8(Tensor t) {
    const int k = static_cast<int>(t->dimensions[0]);
    const int n = static_cast<int>(t->ElementCount() / t->dimensions[0]);
    auto m = NewQ8(n, k);
    AddQ8Rows(m, 0, t);
    return m;
  }
  hipk::Mxfp4Experts Mxfp4(Tensor t, bool pairs) {
    hipk::Mxfp4Experts m;
    m.k = static_cast<int>(t->dimensions[0]);
    m.n = static_cast<int>(t->dimensions[1]);
    m.pairs = pairs;
    const std::size_t blocks = t->size_bytes / 17;
    const std::size_t stored = Mxfp4Stored(t, pairs);
    auto* qs = static_cast<std::uint8_t*>(Take(stored * 16));
    auto* e = static_cast<std::uint8_t*>(Take(stored));
    m.qs = qs;
    m.e = e;
    Stage(t, [=, this](const void* raw) {
      if (pairs)
        hipk::RepackMxfp4Pairs(s_, raw, qs, e, blocks, m.n, m.k);
      else
        hipk::RepackMxfp4(s_, raw, qs, e, blocks, m.n, m.k);
    });
    return m;
  }
  /// The tensor's values as host floats: F32 as is, F16 and Q8_0 widened (the
  /// MXFP4_MOE file stores the hyper-connection mixes in F16 and the indexer
  /// projection in Q8_0).
  const float* HostFloats(Tensor t) {
    if (t->type == core::GgmlType::kF32)
      return static_cast<const float*>(t->data);
    conv_.emplace_back(t->ElementCount());
    auto& v = conv_.back();
    const auto half = [](std::uint16_t h) {
      const std::uint32_t sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
      float f;
      if (exp == 0)
        f = std::ldexp(static_cast<float>(man), -24);
      else if (exp == 31)
        f = man ? std::nanf("") : HUGE_VALF;
      else
        f = std::ldexp(static_cast<float>(man | 0x400u), static_cast<int>(exp) - 25);
      return sign ? -f : f;
    };
    if (t->type == core::GgmlType::kF16) {
      const auto* s = static_cast<const std::uint16_t*>(t->data);
      for (std::size_t i = 0; i < v.size(); ++i)
        v[i] = half(s[i]);
    } else if (t->type == core::GgmlType::kQ8_0) {
      const auto* s = static_cast<const std::uint8_t*>(t->data);
      for (std::size_t b = 0; b < v.size() / 32; ++b) {
        std::uint16_t d;
        std::memcpy(&d, s + b * 34, 2);
        const float scale = half(d);
        for (int j = 0; j < 32; ++j)
          v[b * 32 + j] = scale * static_cast<std::int8_t>(s[b * 34 + 2 + j]);
      }
    } else {
      throw std::runtime_error("nemochonk: unsupported F32 stand-in tensor type");
    }
    return v.data();
  }
  const float* F32(Tensor t) {
    if (t == nullptr)
      return nullptr;
    const std::size_t bytes = t->ElementCount() * sizeof(float);
    void* dev = Take(bytes);
    Queue(HostFloats(t), bytes, dev);
    return static_cast<const float*>(dev);
  }
  std::deque<std::vector<float>> conv_;
  /// An F32 matrix held as BF16 when every value is a BF16 value (the
  /// released routers are BF16 widened to F32), otherwise as F32.
  hipk::DenseMatrix Dense(Tensor t) {
    hipk::DenseMatrix m;
    m.k = static_cast<int>(t->dimensions[0]);
    m.n = static_cast<int>(t->ElementCount() / t->dimensions[0]);
    const std::size_t fbytes = t->ElementCount() * sizeof(float);
    void* dev = Take(fbytes);
    m.data = dev;
    const std::size_t n = t->ElementCount();
    Flush();
    void* raw = staging_;
    Queue(HostFloats(t), fbytes, raw, /*staged=*/true);
    Flush();
    Check(hipMemsetAsync(flag_, 0, sizeof(int), s_), "flag");
    hipk::ToBf16(s_, static_cast<const float*>(raw),
                 static_cast<std::uint16_t*>(dev), n, flag_);
    int inexact = 0;
    Check(
        hipMemcpyAsync(&inexact, flag_, sizeof(int), hipMemcpyDeviceToHost, s_),
        "flag");
    Check(hipStreamSynchronize(s_), "router conversion");
    if (inexact != 0) {
      Check(
          hipMemcpyAsync(dev, raw, fbytes, hipMemcpyDeviceToDevice, s_),
          "router copy");
      m.bf16 = false;
    } else {
      m.bf16 = true;
    }
    Check(hipStreamSynchronize(s_), "router copy");
    return m;
  }

  void Finish() {
    Flush();
    std::string error;
    if (upload_ && !upload_->Finish(&error))
      throw std::runtime_error("nemochonk: weight upload: " + error);
    upload_.reset();
    Check(hipStreamSynchronize(s_), "repack");
    (void)hipFree(staging_);
    (void)hipFree(flag_);
    staging_ = nullptr;
    flag_ = nullptr;
  }

  ~WeightLoader() {
    if (upload_) {
      std::string error;
      (void)upload_->Finish(&error);
    }
    if (staging_ != nullptr) {
      (void)hipStreamSynchronize(s_);
      (void)hipFree(staging_);
    }
    if (flag_ != nullptr)
      (void)hipFree(flag_);
  }

private:
  static constexpr std::size_t kStaging = std::size_t{1} << 30;

  void Queue(const void* src, std::size_t bytes, void* dev,
             bool staged = false) {
    (void)staged;
    for (const auto& v : conv_) {  // widened host copies are not in the GGUF mapping
      const auto* p = reinterpret_cast<const char*>(v.data());
      if (reinterpret_cast<const char*>(src) >= p &&
          reinterpret_cast<const char*>(src) < p + v.size() * sizeof(float)) {
        Check(converted_.ToDevice(dev, src, bytes), "converted upload");
        return;
      }
    }
    std::string error;
    if (!upload_->CopyMapped(src, bytes, dev, &error))
      throw std::runtime_error("nemochonk: weight upload: " + error);
  }
  /// Copies a quantized tensor into the staging buffer and runs `repack` on
  /// it once the batch it belongs to has arrived.
  template<class F>
  void Stage(Tensor t, F repack) {
    if (t->size_bytes > kStaging)
      throw std::runtime_error("nemochonk: tensor larger than staging");
    if (staged_ + Up(t->size_bytes) > kStaging)
      Flush();
    void* raw = static_cast<std::uint8_t*>(staging_) + staged_;
    staged_ += Up(t->size_bytes);
    Queue(t->data, t->size_bytes, raw);
    pending_.push_back([repack, raw] { repack(raw); });
  }
  void Flush() {
    if (!upload_)
      return;
    std::string error;
    if (!upload_->Finish(&error))
      throw std::runtime_error("nemochonk: weight upload: " + error);
    for (auto& f : pending_)
      f();
    pending_.clear();
    Check(hipStreamSynchronize(s_), "repack");
    staged_ = 0;
  }

  const core::GgufReader& reader_;
  hipStream_t s_;
  hip::PinnedCopier converted_;
  std::size_t total_{0};
  std::uint8_t* base_{nullptr};
  std::size_t used_{0};
  std::unique_ptr<hip::WeightUpload> upload_;
  void* staging_{nullptr};
  std::size_t staged_{0};
  int* flag_{nullptr};
  std::vector<std::function<void()>> pending_;
};

std::size_t Bytes(Tensor t) {
  return t == nullptr ? 0 : t->ElementCount() * sizeof(float);
}

/// Plans (`plan` true) or uploads one block.
void LoadBlock(WeightLoader& L, const BlockWeights& w, bool plan,
               DeviceBlock* out) {
  using C = Config;
  auto f32 = [&](Tensor t) -> const float* {
    if (t == nullptr)
      return nullptr;  // the MTP block has no hyper-connections
    if (plan) {
      L.PlanBytes(Bytes(t));
      return nullptr;
    }
    return L.F32(t);
  };
  auto q8 = [&](Tensor t) -> hipk::Q8Matrix {
    if (plan) {
      L.PlanQ8(t->ElementCount() / t->dimensions[0], t->dimensions[0]);
      return {};
    }
    return L.Q8(t);
  };
  auto fused = [&](std::initializer_list<Tensor> parts,
                   int k) -> hipk::Q8Matrix {
    int n = 0;
    for (auto t : parts)
      n += static_cast<int>(t->ElementCount() / t->dimensions[0]);
    if (plan) {
      L.PlanQ8(n, k);
      return {};
    }
    auto m = L.NewQ8(n, k);
    int row = 0;
    for (auto t : parts) {
      L.AddQ8Rows(m, row, t);
      row += static_cast<int>(t->ElementCount() / t->dimensions[0]);
    }
    return m;
  };
  // Down experts paired: decode reads only the pairs of nonzero inputs.
  auto mx = [&](Tensor t, bool pairs) -> hipk::Mxfp4Experts {
    if (plan) {
      const std::size_t stored = Mxfp4Stored(t, pairs);
      L.PlanBytes(stored * 16);
      L.PlanBytes(stored);
      return {};
    }
    return L.Mxfp4(t, pairs);
  };
  auto dense = [&](Tensor t) -> hipk::DenseMatrix {
    if (plan) {
      L.PlanBytes(Bytes(t));
      return {};
    }
    return L.Dense(t);
  };
  DeviceBlock& d = *out;
  d.kind = w.kind;
  d.attn_norm = f32(w.attn_norm);
  d.hc_attn_read = f32(w.hc_attn.read);
  d.hc_attn_write = f32(w.hc_attn.write);
  d.hc_attn_mix = f32(w.hc_attn.mix);
  if (w.kind.mixer == Mixer::kGdp) {
    const auto& g = w.gdp;
    d.gdp_proj = fused({g.q, g.k, g.v, g.gate, g.alpha, g.beta}, C::kEmbd);
    d.gdp_out = q8(g.out);
    d.gdp_conv = f32(g.conv);
    d.gdp_a = f32(g.a);
    d.gdp_dt_bias = f32(g.dt_bias);
    d.gdp_norm = f32(g.norm);
  } else {
    const auto& m = w.mqa;
    d.mqa_proj = fused({m.q, m.k, m.v, m.idx_k}, C::kEmbd);
    d.mqa_out = q8(m.out);
    d.idx_q_b = q8(m.idx_q_b);
    d.idx_k_norm = f32(m.idx_k_norm);
    d.idx_k_norm_b = f32(m.idx_k_norm_b);
    d.idx_q_norm = f32(m.idx_q_norm);
    d.idx_q_norm_b = f32(m.idx_q_norm_b);
    d.idx_proj = dense(m.idx_proj);
  }
  if (w.kind.ffn == Ffn::kNone)
    return;
  d.ffn_norm = f32(w.ffn_norm);
  d.hc_ffn_read = f32(w.hc_ffn.read);
  d.hc_ffn_write = f32(w.hc_ffn.write);
  d.hc_ffn_mix = f32(w.hc_ffn.mix);
  if (w.kind.ffn == Ffn::kDense) {
    d.dense_up = q8(w.dense.up);
    d.dense_down = q8(w.dense.down);
    return;
  }
  const auto& m = w.moe;
  d.hc_moe_read = f32(w.hc_moe_read);
  d.pre_exp_norm = f32(m.pre_exp_norm);
  d.router = dense(m.router);
  d.router_bias = f32(m.router_bias);
  d.latent_down = q8(m.latent_down);
  d.latent_up = q8(m.latent_up);
  d.routed_norm = f32(m.routed_norm);
  d.up_exps = mx(m.up_exps, false);
  d.down_exps = mx(m.down_exps, true);
  d.up_shexp = q8(m.up_shexp);
  d.down_shexp = q8(m.down_shexp);
}

template<class T>
T* Alloc(std::size_t count, const char* what) {
  void* p = nullptr;
  Check(hip::AllocateDevice(&p, std::max<std::size_t>(count * sizeof(T), 256)),
        what);
  return static_cast<T*>(p);
}

}  // namespace

/// Activations of one pass of up to `rows` rows.
struct Engine::Scratch {
  int rows{0};
  std::size_t score_floats{0};  // indexer score buffer size
  std::int32_t* tokens{};
  float* streams{};       // [rows][3][3072]
  float* xa{};            // attention read
  float* xs{};            // MoE routed read (shortcut)
  float* xf{};            // FFN read
  float* proj{};          // [rows][max(18528, 4736)]
  float* conv{};          // [rows][16896]
  float* beta{};          // [rows][72]
  float* g{};             // [rows][24]
  float* o{};             // [rows][4096] (GDP inner 1536 / attention 4096)
  float* upd{};           // [rows][kLdU]
  float* upd2{};          // [rows][kLdU]: the mixer's update while the FFN runs
  float* idxk{};          // [rows][128]
  float* xq{};            // [rows][3072]
  float* iq{};            // [rows][512]
  float* iw{};            // [rows][4]
  float* score{};         // [rows][keys] for the rows scored at once
  std::int32_t* sel{};    // [rows][2048]
  std::int32_t* count{};  // [rows]
  float* rlogits{};       // [rows][512]
  std::int32_t* ids{};    // [rows][10]
  float* wts{};           // [rows][10]
  float* lat{};           // [rows][768]
  float* latn{};          // normed latent [rows][kLdLat]
  float* h{};             // [rows][10][4096]
  float* yslot{};         // [rows][10][768]
  float* hid{};           // [rows][12288]
  float* xh_all{};        // [rows + 1][3072]: h_last, then the head read
  float* xh{};            // head read [rows][3072] (xh_all + 3072)
  unsigned char* phase{};       // the mixer's buffers, or else the FFN's
  float* mx{};                  // MTP eh_proj output [rows][kLdU]
  float* mres{};                // MTP residual [rows][kLdU]
  bool snap{false};             // record GDP states (Verify)
  std::optional<float> screen;  // screened head margin (Verify)
  // DecodeBatch / VerifyBatch: the pass's rows, lane by lane (null: one
  // session).
  const Lane* lanes{nullptr};
  int nlanes{0};
  // In-pass checkpoints (PrefillThrough): the pass-relative last row of each
  // boundary, ascending.
  int captures{0};
  int capture_rows[kMaxPassCheckpoints]{};
  bool hc_read_ready{false};  // the previous block made this block's reads
  // Prompt passes run the matrix-core kernels (nemochonk_prefill.hip) for
  // every row count, decode and verification the GEMVs.
  bool prefill{false};
  void* moe_scratch{};
  bool carved{false};  // row buffers from a ScratchArena
  bool shared{false};  // score and moe_scratch belong to another scratch
  // Pinned staging of the host tokens: reused once the last copy is done.
  std::int32_t* host_tokens{};
  hipEvent_t copied{};

  /// Queues the copy of `n` host tokens into tokens[0, n).
  /// Throws for an id outside the vocabulary (EmbedQ8 reads its row).
  void CopyTokens(hipStream_t s, const std::int32_t* src, int n) {
    for (int i = 0; i < n; ++i)
      if (src[i] < 0 || static_cast<std::uint32_t>(src[i]) >= Config::kVocab)
        throw std::invalid_argument(
            "nemochonk: token id outside the vocabulary");
    Check(hipEventSynchronize(copied), "token staging");
    std::memcpy(host_tokens, src, static_cast<std::size_t>(n) * sizeof(*src));
    Check(hipMemcpyAsync(tokens, host_tokens, n * sizeof(std::int32_t),
                         hipMemcpyHostToDevice, s),
          "tokens");
    Check(hipEventRecord(copied, s), "token staging");
  }

  /// With `take`, the row buffers come from it (a ScratchArena set the
  /// scratch does not free); with `share`, the score buffer and MoE scratch
  /// are that scratch's (never used by two passes at once).
  using Carve = std::function<void*(std::size_t bytes)>;
  Scratch(int r, std::size_t max_context, bool prefill_pass,
          const Carve& take = {}, const Scratch* share = nullptr)
      : rows(r),
        prefill(prefill_pass),
        carved(static_cast<bool>(take)),
        shared(share != nullptr) {
    using C = Config;
    const std::size_t R = static_cast<std::size_t>(r);
    const auto Alloc = [&]<class T>(std::size_t count, const char* what) {
      if (!take)
        return ::mbufo::models::nemochonk::Alloc<T>(count, what);
      return static_cast<T*>(
          take(std::max<std::size_t>(count * sizeof(T), 256)));
    };
    tokens = Alloc.template operator()<std::int32_t>(R, "scratch");
    Check(hipHostMalloc(reinterpret_cast<void**>(&host_tokens),
                        R * sizeof(std::int32_t), hipHostMallocDefault),
          "token staging");
    Check(hipEventCreateWithFlags(&copied, hipEventDisableTiming),
          "token staging");
    streams =
        Alloc.template operator()<float>(R * C::kStreams * C::kEmbd, "scratch");
    xa = Alloc.template operator()<float>(R * kLdE, "scratch");
    xs = Alloc.template operator()<float>(R * kLdE, "scratch");
    xf = Alloc.template operator()<float>(R * kLdE, "scratch");
    // The mixer's buffers and the FFN's are never live together (a block's
    // mixer output is in upd before its FFN starts; MTP follows the same
    // order), so the two sets share one allocation.
    const auto carve = [&](std::size_t& at, std::size_t bytes) {
      const std::size_t start = at;
      at += (bytes + 255) / 256 * 256;
      return start;
    };
    std::size_t m = 0, f = 0;
    const std::size_t o_proj = carve(m, R * Fused::kGdpRows * 4);
    const std::size_t o_conv = carve(m, R * C::kGdpChannels * 4);
    const std::size_t o_beta = carve(m, R * C::kGdpBeta * 4);
    const std::size_t o_g = carve(m, R * C::kGdpHeads * 4);
    const std::size_t o_o = carve(m, R * kLdQ * 4);
    const std::size_t o_idxk = carve(m, R * C::kIdxDim * 4);
    const std::size_t o_xq = carve(m, R * C::kEmbd * 4);
    const std::size_t o_iq = carve(m, R * C::kIdxDim * C::kIdxHeads * 4);
    const std::size_t o_iw = carve(m, R * C::kIdxHeads * 4);
    const std::size_t o_sel = carve(m, R * C::kIdxTopK * 4);
    const std::size_t o_count = carve(m, R * 4);
    // Prefill MoE at kF16 keeps h as F16: half the F32 size.
    const std::size_t h_floats = R * C::kExpertsUsed * C::kExpertFf;
    const bool h16 = prefill && kPrefillPrecision != hipk::ActPrecision::kF16x2;
    const std::size_t o_rlogits = carve(f, R * C::kExperts * 4);
    const std::size_t o_ids = carve(f, R * C::kExpertsUsed * 4);
    const std::size_t o_wts = carve(f, R * C::kExpertsUsed * 4);
    const std::size_t o_lat = carve(f, R * C::kLatent * 4);
    const std::size_t o_h = carve(f, (h16 ? h_floats / 2 : h_floats) * 4);
    const std::size_t o_yslot = carve(f, R * C::kExpertsUsed * C::kLatent * 4);
    const std::size_t o_hid = carve(f, R * kLdHid * 4);
    const std::size_t o_latn = carve(f, R * kLdLat * 4);
    phase = Alloc.template operator()<unsigned char>(std::max(m, f), "scratch");
    const auto at = [&]<class T>(T*& ptr, std::size_t off) {
      ptr = reinterpret_cast<T*>(phase + off);
    };
    at(proj, o_proj);
    at(conv, o_conv);
    at(beta, o_beta);
    at(g, o_g);
    at(o, o_o);
    at(idxk, o_idxk);
    at(xq, o_xq);
    at(iq, o_iq);
    at(iw, o_iw);
    at(sel, o_sel);
    at(count, o_count);
    at(rlogits, o_rlogits);
    at(ids, o_ids);
    at(wts, o_wts);
    at(lat, o_lat);
    at(h, o_h);
    at(yslot, o_yslot);
    at(hid, o_hid);
    at(latn, o_latn);
    upd = Alloc.template operator()<float>(R * kLdU, "scratch");
    upd2 = Alloc.template operator()<float>(R * kLdU, "scratch");
    // At most 256 MiB of scores at once, and at least one context row.
    if (share != nullptr) {
      score_floats = share->score_floats;
      score = share->score;
      moe_scratch = share->moe_scratch;
    } else {
      score_floats = std::max<std::size_t>(
          (std::size_t{256} << 20) / sizeof(float), max_context);
      score = ::mbufo::models::nemochonk::Alloc<float>(score_floats, "scratch");
    }
    xh_all = Alloc.template operator()<float>((R + 1) * C::kEmbd, "scratch");
    xh = xh_all + C::kEmbd;
    mx = Alloc.template operator()<float>(R * kLdU, "scratch");
    mres = Alloc.template operator()<float>(R * kLdU, "scratch");
  }
  ~Scratch() {
    (void)hipEventSynchronize(copied);
    (void)hipEventDestroy(copied);
    (void)hipHostFree(host_tokens);
    if (!shared) {
      if (moe_scratch != nullptr)
        (void)hipFree(moe_scratch);
      (void)hipFree(score);
    }
    if (carved)
      return;
    for (void* p : {static_cast<void*>(tokens), static_cast<void*>(streams),
                    static_cast<void*>(xa), static_cast<void*>(xs),
                    static_cast<void*>(xf), static_cast<void*>(phase),
                    static_cast<void*>(upd), static_cast<void*>(upd2),
                    static_cast<void*>(xh_all), static_cast<void*>(mx),
                    static_cast<void*>(mres)})
      (void)hipFree(p);
  }
};

std::shared_ptr<mem::StateAccount> Session::account() const {
  return state_ ? state_->account() : nullptr;
}

void Session::Record(std::size_t pos0, const std::int32_t* tokens, int rows) {
  if (history_.size() < pos0)
    return;
  history_.resize(pos0);
  history_.insert(history_.end(), tokens, tokens + rows);
}

void Session::BackRows(std::size_t first, std::size_t end) {
  std::string error;
  for (const auto& region : regions_)
    if (!region->Ensure(end, &error))
      throw std::runtime_error("nemochonk: cannot back K/V rows: " + error);
  if (regions_.empty())
    return;
  for (const auto& region : regions_)
    if (!region->PrepareWrite(first, end, first, &error))
      throw std::runtime_error("nemochonk: cannot prepare K/V rows: " + error);
  if (!regions_.front()->SettleRemaps(&error))
    throw std::runtime_error("nemochonk: cannot settle K/V pages: " + error);
}

void Session::BackMtpRows(std::size_t first, std::size_t end) {
  std::string error;
  for (const auto& region : mtp_regions_)
    if (!region->Ensure(end, &error))
      throw std::runtime_error("nemochonk: cannot back MTP rows: " + error);
  if (mtp_regions_.empty())
    return;
  for (const auto& region : mtp_regions_)
    if (!region->PrepareWrite(first, end, first, &error))
      throw std::runtime_error("nemochonk: cannot prepare MTP rows: " + error);
  if (!mtp_regions_.front()->SettleRemaps(&error))
    throw std::runtime_error("nemochonk: cannot settle MTP pages: " + error);
}

namespace {
struct SnapshotLayout {
  std::size_t k_row_bytes = Config::kHeadDim * 2;
  std::size_t v_row_bytes = Config::kHeadDim * 2;
  std::size_t mqa_row_bytes = Config::kHeadDim * 2 * 2 + Config::kIdxDim * 2;
  std::size_t gdp_state_bytes =
      static_cast<std::size_t>(Config::kGdpHeads) * Config::kGdpValue *
      Config::kGdpKey * 4;
  std::size_t gdp_conv_bytes =
      static_cast<std::size_t>(Config::kGdpConv - 1) * Config::kGdpChannels * 4;
  std::size_t logits_bytes = static_cast<std::size_t>(Config::kVocab) * 4;
  std::size_t h_last_bytes = static_cast<std::size_t>(Config::kEmbd) * 4;
  explicit SnapshotLayout(std::size_t kr, std::size_t vr)
      : k_row_bytes(kr),
        v_row_bytes(vr),
        mqa_row_bytes(kr + vr + Config::kIdxDim * 2) {}
};
void CheckCopy(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    (void)hipGetLastError();
    throw std::runtime_error(std::string("nemochonk snapshot ") + what + ": " +
                             hipGetErrorString(e));
  }
}
}  // namespace

std::size_t Session::SnapshotBytes() const {
  return RowBytes(pos_, mtp_rows_) + StateBytes();
}

std::size_t Session::SnapshotBytesAt(std::size_t position) const {
  return RowBytes(position, position > 0 ? position - 1 : 0) + StateBytes();
}

std::size_t Session::RowBytes(std::size_t rows, std::size_t mtp_rows) const {
  const SnapshotLayout L(k_row_bytes_, v_row_bytes_);
  std::size_t total = h_last_ != nullptr ? mtp_rows : 0;
  for (const Mqa& m : mqa)
    if (m.k != nullptr)
      total += rows;
  return total * L.mqa_row_bytes;
}

std::size_t Session::StateBytes() const {
  const SnapshotLayout L(k_row_bytes_, v_row_bytes_);
  std::size_t bytes = L.logits_bytes;
  for (const Gdp& g : gdp)
    if (g.state != nullptr)
      bytes += L.gdp_state_bytes + L.gdp_conv_bytes;
  return bytes + (h_last_ != nullptr ? L.h_last_bytes : 0);
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshot(
    hip::PinnedCopier& copier) const {
  const SnapshotLayout L(k_row_bytes_, v_row_bytes_);
  auto state = std::make_shared_for_overwrite<unsigned char[]>(StateBytes());
  unsigned char* out = state.get();
  const auto put = [&](const float* src, std::size_t bytes, const char* what) {
    CheckCopy(copier.ToHost(out, src, bytes), what);
    out += bytes;
  };
  for (const Gdp& g : gdp) {
    if (g.state != nullptr) {
      put(g.state, L.gdp_state_bytes, "gdp state");
      put(g.conv, L.gdp_conv_bytes, "gdp conv");
    }
  }
  put(logits_, L.logits_bytes, "logits");
  if (h_last_ != nullptr)
    put(h_last_, L.h_last_bytes, "h_last");
  auto snap = SaveRows(pos_, mtp_rows_, std::move(state), copier);
  snap->history_ = history_;
  return snap;
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshotAt(
    const PassFrontier& frontier, hip::PinnedCopier& copier) const {
  const std::size_t position = frontier.position;
  if (position == 0 || position > pos_ || history_.size() < position ||
      (h_last_ != nullptr && mtp_rows_ + 1 < position) || !frontier.data)
    throw std::logic_error("nemochonk: no state for a snapshot inside a pass");
  auto snap = SaveRows(position, position - 1, frontier.data, copier);
  snap->history_.assign(history_.begin(), history_.begin() + position);
  return snap;
}

std::unique_ptr<SessionSnapshot> Session::SaveRows(
    std::size_t position, std::size_t mtp_rows,
    std::shared_ptr<const unsigned char[]> state,
    hip::PinnedCopier& copier) const {
  const SnapshotLayout L(k_row_bytes_, v_row_bytes_);
  auto snap = std::make_unique<SessionSnapshot>();
  snap->position_ = position;
  snap->mtp_rows_ = h_last_ != nullptr ? mtp_rows : 0;
  snap->state_ = std::move(state);
  snap->state_bytes_ = StateBytes();
  snap->rows_.resize(RowBytes(position, mtp_rows));
  unsigned char* out = snap->rows_.data();
  const auto rows_out = [&](const Mqa& m, std::size_t rows) {
    const std::size_t kb = rows * L.k_row_bytes;
    const std::size_t vb = rows * L.v_row_bytes;
    const std::size_t ib = rows * Config::kIdxDim * 2;
    CheckCopy(copier.ToHost(out, m.k, kb), "K");
    out += kb;
    CheckCopy(copier.ToHost(out, m.v, vb), "V");
    out += vb;
    CheckCopy(copier.ToHost(out, m.idx, ib), "idx");
    out += ib;
  };
  for (const Mqa& m : mqa)
    if (m.k != nullptr)
      rows_out(m, position);
  if (h_last_ != nullptr)
    rows_out(mtp, mtp_rows);
  return snap;
}

void Session::RestoreSnapshot(const SessionSnapshot& snap,
                              hip::PinnedCopier& copier) {
  const SnapshotLayout L(k_row_bytes_, v_row_bytes_);
  const std::size_t pos = snap.position_;
  const std::size_t mtp_rows = snap.mtp_rows_;
  pos_ = 0;
  mtp_rows_ = 0;
  history_.clear();
  if (pos > 0)
    BackRows(0, pos);
  if (h_last_ != nullptr && mtp_rows > 0)
    BackMtpRows(0, mtp_rows);
  const unsigned char* in = snap.rows_.data();
  const auto rows_in = [&](const Mqa& m, std::size_t rows) {
    const std::size_t kb = rows * L.k_row_bytes;
    const std::size_t vb = rows * L.v_row_bytes;
    const std::size_t ib = rows * Config::kIdxDim * 2;
    CheckCopy(copier.ToDevice(m.k, in, kb), "K");
    in += kb;
    CheckCopy(copier.ToDevice(m.v, in, vb), "V");
    in += vb;
    CheckCopy(copier.ToDevice(m.idx, in, ib), "idx");
    in += ib;
  };
  for (const Mqa& m : mqa)
    if (m.k != nullptr)
      rows_in(m, pos);
  if (h_last_ != nullptr)
    rows_in(mtp, mtp_rows);
  in = snap.state_.get();
  const auto state_in = [&](float* dst, std::size_t bytes, const char* what) {
    CheckCopy(copier.ToDevice(dst, in, bytes), what);
    in += bytes;
  };
  for (const Gdp& g : gdp) {
    if (g.state != nullptr) {
      state_in(g.state, L.gdp_state_bytes, "gdp state");
      state_in(g.conv, L.gdp_conv_bytes, "gdp conv");
    }
  }
  state_in(logits_, L.logits_bytes, "logits");
  if (h_last_ != nullptr)
    state_in(h_last_, L.h_last_bytes, "h_last");
  pos_ = pos;
  mtp_rows_ = mtp_rows;
  history_ = snap.history_;
  logits_screened_ = false;
}

Engine::~Engine() {
  for (auto ev : cancel_ev_)
    if (ev != nullptr)
      (void)hipEventDestroy(ev);
  ReleasePrefillScratch();
  wide_scratch_.reset();
  prefill_arena_.reset();
  prefill_scratch_.reset();
  decode_scratch_.reset();
  for (void* p : {static_cast<void*>(pick_ids_),
                  static_cast<void*>(pick_prob_),
                  static_cast<void*>(top_ids_),
                  static_cast<void*>(top_vals_),
                  static_cast<void*>(mtp_hidden_),
                  static_cast<void*>(joint_in_),
                  static_cast<void*>(joint_out_),
                  static_cast<void*>(sign_bits_),
                  static_cast<void*>(sign_scale_),
                  static_cast<void*>(sl_scores_),
                  static_cast<void*>(sl_ids_),
                  static_cast<void*>(sl_logits_),
                  static_cast<void*>(snap_),
                  static_cast<void*>(cp_state_),
                  static_cast<void*>(cp_conv_),
                  static_cast<void*>(cp_logits_),
                  static_cast<void*>(cp_h_last_),
                  static_cast<void*>(batch_logits_),
                  static_cast<void*>(batch_snap_),
                  static_cast<void*>(lane_h_),
                  static_cast<void*>(stage_k_),
                  static_cast<void*>(stage_v_),
                  static_cast<void*>(d_pos_),
                  mtp_arena_})
    if (p != nullptr)
      (void)hipFree(p);
  for (void* p : owned_)
    (void)hipFree(p);
  if (arena_ != nullptr)
    (void)hipFree(arena_);
  if (stream_ != nullptr)
    (void)hipStreamDestroy(stream_);
}

std::unique_ptr<Engine> Engine::Load(
    const std::string& model, std::size_t max_context, std::string* error,
    const std::string& mtp_model,
    std::shared_ptr<const core::GgufReader> reader,
    const KvOptions& kv_options) {
  try {
    std::unique_ptr<Engine> e(new Engine());
    e->kv_options_ = kv_options;
    e->kv_blocked_ = (kv_options.mode == "q8");
    if (e->kv_blocked_) {
      e->k_bb_ = kv_options.key_4bit ? 18U : 34U;
      e->v_bb_ = kv_options.value_4bit ? 18U : 34U;
      e->k_row_bytes_ = core::compute::blocked_kv::KvBlockedRowBytes(
          Config::kHeadDim, e->k_bb_);
      e->v_row_bytes_ = core::compute::blocked_kv::KvBlockedRowBytes(
          Config::kHeadDim, e->v_bb_);
    } else {
      e->k_row_bytes_ = Config::kHeadDim * 2;
      e->v_row_bytes_ = Config::kHeadDim * 2;
    }
    std::string why;
    e->reader_ = reader ? std::move(reader)
                        : std::shared_ptr<const core::GgufReader>(
                              core::GgufReader::OpenFile(model, &why));
    if (!e->reader_)
      throw std::runtime_error(why + ": " + model);
    auto bound = TrunkWeights::Bind(*e->reader_, &why);
    if (!bound)
      throw std::runtime_error(why);
    const TrunkWeights& w = *bound;
    e->config_ = w.config;
    e->max_context_ = std::min<std::size_t>(
        max_context == 0 ? w.config.context_length : max_context,
        w.config.context_length);
    hipDeviceProp_t prop{};
    int dev = 0;
    Check(hipGetDevice(&dev), "device");
    Check(hipGetDeviceProperties(&prop, dev), "device properties");
    if (prop.warpSize != 32)
      throw std::runtime_error("nemochonk: wave32 device required");
    Check(hipStreamCreateWithFlags(&e->stream_, hipStreamNonBlocking),
          "stream");
    if (e->kv_blocked_) {
      const std::size_t stage_bytes =
          e->max_context_ * Config::kHeadDim * sizeof(__half);
      Check(hipMalloc(reinterpret_cast<void**>(&e->stage_k_), stage_bytes),
            "kv stage_k");
      Check(hipMalloc(reinterpret_cast<void**>(&e->stage_v_), stage_bytes),
            "kv stage_v");
      Check(hipMalloc(reinterpret_cast<void**>(&e->d_pos_),
                      sizeof(std::uint32_t)),
            "kv d_pos");
    }

    WeightLoader L(*e->reader_, e->stream_);
    // Plan.
    {
      DeviceBlock scratch;
      for (const auto& b : w.blocks)
        LoadBlock(L, b, true, &scratch);
      L.PlanQ8(Config::kVocab, Config::kEmbd);  // token_embd
      L.PlanQ8(Config::kVocab, Config::kEmbd);  // output
      L.PlanBytes(Bytes(w.output_norm));
      L.PlanBytes(Bytes(w.hc_head_read));
    }
    const hip::WeightAllocator alloc(L.total());
    Check(alloc.Allocate(&e->arena_, L.total()), "weights");
    e->weight_bytes_ = L.total();
    L.Begin(e->arena_);
    e->blocks_.resize(w.blocks.size());
    for (std::size_t i = 0; i < w.blocks.size(); ++i)
      LoadBlock(L, w.blocks[i], false, &e->blocks_[i]);
    e->token_embd_ = L.Q8(w.token_embd);
    e->output_ = L.Q8(w.output);
    e->output_norm_ = L.F32(w.output_norm);
    e->hc_head_read_ = L.F32(w.hc_head_read);
    L.Finish();
    for (DeviceBlock& b : e->blocks_)
      e->CheckMoeFold(b);
    // Nothing reads the mapping again: drop its pages from the process.
    for (const auto& region : e->reader_->GetMappedRegions())
      platform::ReleaseMappedPages(region.data, region.size);

    int gdp_blocks = 0;
    for (const auto& b : e->config_.blocks)
      e->gdp_ordinal_.push_back(b.mixer == Mixer::kGdp ? gdp_blocks++ : -1);

    if (!mtp_model.empty()) {
      e->mtp_reader_ = core::GgufReader::OpenFile(mtp_model, &why);
      if (!e->mtp_reader_)
        throw std::runtime_error(why + ": " + mtp_model);
      auto mtp = MtpWeights::Bind(*e->mtp_reader_, e->config_, &why);
      if (!mtp)
        throw std::runtime_error("MTP model: " + why);
      WeightLoader M(*e->mtp_reader_, e->stream_);
      const Tensor eh = mtp->eh_proj;
      {
        DeviceBlock scratch;
        LoadBlock(M, mtp->block, true, &scratch);
        M.PlanQ8(eh->ElementCount() / eh->dimensions[0], eh->dimensions[0]);
        M.PlanBytes(Bytes(mtp->enorm));
        M.PlanBytes(Bytes(mtp->hnorm));
        M.PlanBytes(Bytes(mtp->shared_head_norm));
      }
      const hip::WeightAllocator mtp_alloc(M.total());
      Check(mtp_alloc.Allocate(&e->mtp_arena_, M.total()), "MTP weights");
      e->mtp_bytes_ = M.total();
      M.Begin(e->mtp_arena_);
      LoadBlock(M, mtp->block, false, &e->mtp_block_);
      e->mtp_eh_proj_ = M.Q8(eh);
      e->mtp_enorm_ = M.F32(mtp->enorm);
      e->mtp_hnorm_ = M.F32(mtp->hnorm);
      e->mtp_head_norm_ = M.F32(mtp->shared_head_norm);
      M.Finish();
      e->CheckMoeFold(e->mtp_block_);
      for (const auto& region : e->mtp_reader_->GetMappedRegions())
        platform::ReleaseMappedPages(region.data, region.size);
      using C = Config;
      e->mtp_hidden_ = Alloc<float>(
          static_cast<std::size_t>(kMaxVerifyRows) * C::kEmbd, "MTP hidden");
      e->joint_in_ = Alloc<float>(
          static_cast<std::size_t>(kMaxVerifyBatch) * C::kEmbd, "MTP hidden");
      e->joint_out_ = Alloc<float>(
          static_cast<std::size_t>(kMaxVerifyBatch) * C::kEmbd, "MTP hidden");
      // Drafts rank the vocabulary with the signs of the output head
      // (1 bit a weight) and rescore the best kShortlist rows in Q8; every
      // draft is still verified against the whole Q8 head.
      const auto sign_words =
          static_cast<std::size_t>(C::kVocab) * (C::kEmbd / 32);
      e->sign_bits_ = Alloc<std::uint32_t>(sign_words, "sign head");
      e->sign_scale_ = Alloc<float>(C::kVocab, "sign head");
      hipk::BuildSignMatrix(e->stream_, e->output_, e->sign_bits_,
                            e->sign_scale_);
      e->sign_head_ = {e->sign_bits_, e->sign_scale_,
                       static_cast<int>(C::kVocab), static_cast<int>(C::kEmbd)};
      e->sl_scores_ = Alloc<float>(C::kVocab, "shortlist");
      e->sl_ids_ =
          Alloc<std::int32_t>(kMaxVerifyBatch * kShortlist, "shortlist");
      e->sl_logits_ = Alloc<float>(kMaxVerifyBatch * kShortlist, "shortlist");
      Check(hipStreamSynchronize(e->stream_), "sign head");
      e->mtp_bytes_ +=
          sign_words * 4 + C::kVocab * 8 + kMaxVerifyBatch * kShortlist * 8;
      // Greedy verification screens the head with its Q4 copy.
      {
        const int n = static_cast<int>(C::kVocab),
                  k = static_cast<int>(C::kEmbd);
        const std::size_t q4 = static_cast<std::size_t>(n) * (k / 2);
        const std::size_t d4 = static_cast<std::size_t>(n) * (k / 32);
        auto* qs = Alloc<std::uint8_t>(q4, "screen head");
        auto* d = Alloc<__half>(d4, "screen head");
        auto* c = Alloc<float>(C::kVocab, "screen head");
        hipk::BuildScreen(e->stream_, e->output_, qs, d, c);
        e->screen_head_ = {qs, d, c, n, k};
        const std::size_t scratch = hipk::ScreenScratchBytes(n, kMaxVerifyRows);
        e->screen_scratch_ = Alloc<std::byte>(scratch, "screen scratch");
        e->owned_.insert(e->owned_.end(), {qs, d, c, e->screen_scratch_});
        Check(hipStreamSynchronize(e->stream_), "screen head");
        e->mtp_bytes_ += hipk::ScreenBytes(n, k) + scratch;
      }
      e->mtp_loaded_ = true;
    }
    e->pick_ids_ = Alloc<std::int32_t>(kMaxBatchRows, "argmax");
    e->pick_prob_ = Alloc<float>(kMaxVerifyRows, "argmax");
    e->top_ids_ =
        Alloc<std::int32_t>(kMaxVerifyBatch * kMaxDraftTop, "draft top");
    e->top_vals_ = Alloc<float>(kMaxVerifyBatch * kMaxDraftTop, "draft top");
    e->batch_logits_ =
        Alloc<float>(static_cast<std::size_t>(kMaxBatchRows) * Config::kVocab,
                     "batch logits");
    e->lane_h_ = Alloc<float>(
        static_cast<std::size_t>(kMaxVerifyRows) * Config::kEmbd, "lane h");
    // Verification snapshots (MTP or any other drafts).
    e->snap_ = Alloc<float>(static_cast<std::size_t>(kMaxVerifyRows - 1) *
                                gdp_blocks * kGdpSnapFloats,
                            "verify snapshots");
    e->gdp_blocks_ = gdp_blocks;
    {
      constexpr auto cps = static_cast<std::size_t>(kMaxPassCheckpoints);
      const auto gdp = static_cast<std::size_t>(gdp_blocks);
      e->cp_state_ =
          Alloc<float>(cps * gdp * kGdpStateFloats, "checkpoint states");
      e->cp_conv_ =
          Alloc<float>(cps * gdp * kGdpConvFloats, "checkpoint convs");
      e->cp_logits_ = Alloc<float>(cps * Config::kVocab, "checkpoint logits");
      e->cp_h_last_ = Alloc<float>(cps * Config::kEmbd, "checkpoint h_last");
    }

    // Prompt passes up to kNarrowPassRows rows use a resident scratch. Wider
    // ones (up to kPassRows) use a ScratchArena set mapped only while they
    // run (PrefillPassRows); without demand mapping it is allocated whole.
    e->prefill_scratch_ = std::make_unique<Scratch>(
        std::min(kNarrowPassRows, kPassRows), e->max_context_, true);
    Check(hipMalloc(&e->prefill_scratch_->moe_scratch,
                    hipk::MoeGemmScratchBytes()),
          "MoE scratch");
    if (kNarrowPassRows < kPassRows) {
      std::string why;
      e->prefill_arena_ = mem::ScratchArena::Reserve(kWideArenaBytes, &why);
      Scratch::Carve carve;
      if (e->prefill_arena_) {
        e->wide_set_ = e->prefill_arena_->StartSet();
        carve = [&e](std::size_t bytes) {
          std::string err;
          void* p = e->prefill_arena_->Take(bytes, 0, &err);
          if (p == nullptr)
            throw std::runtime_error("nemochonk: wide prefill scratch: " + err);
          return p;
        };
      }
      e->wide_scratch_ = std::make_unique<Scratch>(
          kPassRows, e->max_context_, true, carve, e->prefill_scratch_.get());
    }
    e->decode_scratch_ =
        std::make_unique<Scratch>(kMaxBatchRows, e->max_context_, false);
    // Column copies of the relu2 down matrices for decode.
    for (auto& b : e->blocks_) {
      const hipk::Q8Matrix* down = b.kind.ffn == Ffn::kMoe     ? &b.down_shexp
                                   : b.kind.ffn == Ffn::kDense ? &b.dense_down
                                                               : nullptr;
      if (down == nullptr || down->qs == nullptr)
        continue;
      auto* qs = Alloc<std::int8_t>(static_cast<std::size_t>(down->n) * down->k,
                                    "column down");
      auto* d = Alloc<__half>(
          static_cast<std::size_t>(down->n) * (down->k / 32), "column down");
      e->owned_.insert(e->owned_.end(), {qs, d});
      hipk::BuildColQ8(e->stream_, *down, qs, d);
      b.down_col = {qs, d, down->n, down->k};
      e->weight_bytes_ += hipk::ColQ8Bytes(down->n, down->k);
      if (e->col_scratch_ == nullptr) {
        const std::size_t bytes =
            hipk::ColGemvScratchBytes(static_cast<int>(Config::kEmbd));
        e->col_scratch_ = Alloc<float>(bytes / 4, "column scratch");
        e->owned_.push_back(e->col_scratch_);
        e->weight_bytes_ += bytes;
      }
    }
    Check(hipStreamSynchronize(e->stream_), "column down");
    for (auto& ev : e->cancel_ev_)
      Check(hipEventCreateWithFlags(&ev, hipEventDisableTiming),
            "cancel events");
    return e;
  } catch (const std::exception& ex) {
    if (error != nullptr)
      *error = ex.what();
    return nullptr;
  }
}

Engine::StateLayout Engine::DeclareState() const {
  StateLayout L;
  using C = Config;
  const std::size_t ctx = max_context_;
  for (const auto& b : config_.blocks) {
    if (b.mixer == Mixer::kMqa) {
      L.k.push_back(
          L.state.Context({.row_bytes = k_row_bytes_, .rows = ctx}));
      L.v.push_back(
          L.state.Context({.row_bytes = v_row_bytes_, .rows = ctx}));
      L.idx.push_back(
          L.state.Context({.row_bytes = C::kIdxDim * 2, .rows = ctx}));
      L.gdp.push_back(0);
      L.conv.push_back(0);
    } else {
      L.k.push_back(0);
      L.v.push_back(0);
      L.idx.push_back(0);
      L.gdp.push_back(L.state.Fixed(static_cast<std::size_t>(C::kGdpHeads) *
                                    C::kGdpValue * C::kGdpKey * 4));
      L.conv.push_back(L.state.Fixed(static_cast<std::size_t>(C::kGdpConv - 1) *
                                     C::kGdpChannels * 4));
    }
  }
  L.logits = L.state.Fixed(static_cast<std::size_t>(C::kVocab) * 4);
  if (mtp_loaded_) {
    L.mtp_k = L.state.Context({.row_bytes = k_row_bytes_, .rows = ctx});
    L.mtp_v = L.state.Context({.row_bytes = v_row_bytes_, .rows = ctx});
    L.mtp_idx = L.state.Context({.row_bytes = C::kIdxDim * 2, .rows = ctx});
    L.h_last = L.state.Fixed(static_cast<std::size_t>(C::kEmbd) * 4);
  }
  return L;
}

std::size_t Engine::session_bytes() const {
  const auto count =
      mem::DemandMapped() ? mem::StateBytes::kPages : mem::StateBytes::kSize;
  return DeclareState().state.Bytes(count);
}

std::size_t Engine::demand_mapped_bytes() const {
  if (!mem::DemandMapped())
    return 0;
  return DeclareState().state.ContextBytes(mem::StateBytes::kPages);
}

std::unique_ptr<Session> Engine::NewSession() {
  std::unique_ptr<Session> s(new Session());
  s->k_row_bytes_ = k_row_bytes_;
  s->v_row_bytes_ = v_row_bytes_;
  const StateLayout layout = DeclareState();
  std::string error;
  s->state_ = mem::SessionState::Create(layout.state, &error);
  if (!s->state_)
    throw std::runtime_error("nemochonk: session state: " + error);
  const auto& st = *s->state_;
  s->bytes_ = st.allocated_bytes();
  s->mqa.resize(config_.blocks.size());
  s->gdp.resize(config_.blocks.size());
  for (std::size_t i = 0; i < config_.blocks.size(); ++i) {
    if (config_.blocks[i].mixer == Mixer::kMqa) {
      s->mqa[i] = {st.data<__half>(layout.k[i]), st.data<__half>(layout.v[i]),
                   st.data<__half>(layout.idx[i])};
      s->regions_.push_back(st.region(layout.k[i]));
      s->regions_.push_back(st.region(layout.v[i]));
      s->regions_.push_back(st.region(layout.idx[i]));
    } else {
      s->gdp[i] = {st.data<float>(layout.gdp[i]),
                   st.data<float>(layout.conv[i])};
    }
  }
  s->logits_ = st.data<float>(layout.logits);
  if (mtp_loaded_) {
    s->mtp = {st.data<__half>(layout.mtp_k), st.data<__half>(layout.mtp_v),
              st.data<__half>(layout.mtp_idx)};
    s->mtp_regions_ = {st.region(layout.mtp_k), st.region(layout.mtp_v),
                       st.region(layout.mtp_idx)};
    s->h_last_ = st.data<float>(layout.h_last);
  }
  return s;
}

void Engine::CheckMoeFold(DeviceBlock& b) const {
  b.fold_up = b.fold_down = false;
  if (b.kind.ffn != Ffn::kMoe)
    return;
  const int experts = static_cast<int>(Config::kExperts);
  b.fold_up = hipk::Mxfp4ScaleRange(stream_, b.up_exps, experts).FoldExact();
  b.fold_down =
      hipk::Mxfp4ScaleRange(stream_, b.down_exps, experts).FoldExact();
}

void Engine::Mm(Scratch& sc, const hipk::Q8Matrix& w, const float* x, int ldx,
                float* y, int ldy, int rows, hipk::Epilogue ep) {
  if (sc.prefill)
    hipk::GemmQ8(stream_, w, x, ldx, y, ldy, rows, ep, kPrefillPrecision);
  else
    hipk::GemvQ8(stream_, w, x, ldx, y, ldy, rows, ep);
}

void Engine::Down(Scratch& sc, const DeviceBlock& b, const hipk::Q8Matrix& w,
                  int rows) {
  if (!sc.prefill && b.down_col.qs != nullptr && rows <= hipk::kColGemvTokens &&
      b.down_col.n == w.n) {
    hipk::ColGemvQ8(stream_, b.down_col, sc.hid, kLdHid, sc.upd, kLdU, rows,
                    col_scratch_);
    return;
  }
  Mm(sc, w, sc.hid, kLdHid, sc.upd, kLdU, rows, hipk::Epilogue::kStore);
}

void Engine::Head(Scratch& sc, const float* x, float* logits, int rows,
                  std::optional<float> screen) {
  if (screen && screen_head_.qs != nullptr && rows <= kMaxBatchRows) {
    for (int r = 0; r < rows; r += kMaxVerifyRows)
      hipk::ScreenHead(
          stream_, output_, screen_head_,
          x + static_cast<std::size_t>(r) * Config::kEmbd, Config::kEmbd,
          logits + static_cast<std::size_t>(r) * Config::kVocab, Config::kVocab,
          std::min(rows - r, kMaxVerifyRows), screen_scratch_, *screen);
    return;
  }
  // A request's logits (its last row, in-pass checkpoint rows) read the
  // head once per few rows: the GEMV, as in decode. Only whole-prompt logit
  // dumps (tests) take the GEMM.
  if (rows <= kMaxBatchRows)
    hipk::GemvQ8(stream_, output_, x, Config::kEmbd, logits, Config::kVocab,
                 rows, hipk::Epilogue::kStore);
  else
    Mm(sc, output_, x, Config::kEmbd, logits, Config::kVocab, rows,
       hipk::Epilogue::kStore);
}

void Engine::MmRead(Scratch& sc, const hipk::Q8Matrix& w, const float* x,
                    bool x_f16, int ldx, float* y, int ldy, int rows,
                    hipk::Epilogue ep) {
  if (x_f16)
    hipk::GemmQ8(stream_, w, reinterpret_cast<const _Float16*>(x), ldx, y, ldy,
                 rows, ep);
  else
    Mm(sc, w, x, ldx, y, ldy, rows, ep);
}

void Engine::StoreMqaKvPair(const float* k_src, const float* v_src,
                            std::uint32_t src_tok_stride, Session::Mqa& m,
                            int p0, int rows) {
  using C = Config;
  const hipStream_t st = stream_;
  if (!kv_blocked_) {
    hipk::StoreF16Rows(st, k_src, static_cast<int>(src_tok_stride), m.k,
                       C::kHeadDim, p0, rows);
    hipk::StoreF16Rows(st, v_src, static_cast<int>(src_tok_stride), m.v,
                       C::kHeadDim, p0, rows);
    return;
  }
  namespace blocked = core::compute::blocked_kv;
  const std::uint32_t pos = static_cast<std::uint32_t>(p0);
  Check(hipMemcpyAsync(d_pos_, &pos, sizeof(pos), hipMemcpyHostToDevice, st),
        "kv d_pos");
  const float k_range = kv_options_.key_4bit ? 7.0F : 127.0F;
  const float v_range = kv_options_.value_4bit ? 7.0F : 127.0F;
  blocked::QuantizeKvRows(k_src, src_tok_stride, C::kHeadDim,
                          reinterpret_cast<std::uint8_t*>(m.k), C::kHeadDim, 1,
                          C::kHeadDim, static_cast<std::uint32_t>(rows),
                          blocked::KvCodec::kQ8, k_range, k_bb_, d_pos_, st);
  blocked::QuantizeKvRows(v_src, src_tok_stride, C::kHeadDim,
                          reinterpret_cast<std::uint8_t*>(m.v), C::kHeadDim, 1,
                          C::kHeadDim, static_cast<std::uint32_t>(rows),
                          blocked::KvCodec::kQ8, v_range, v_bb_, d_pos_, st);
}

std::pair<const __half*, const __half*> Engine::StageMqaKv(
    const Session::Mqa& m, std::uint32_t kv_len) {
  if (!kv_blocked_) {
    return {m.k, m.v};
  }
  namespace blocked = core::compute::blocked_kv;
  (void)blocked::DequantizeKvRows(
      reinterpret_cast<const std::uint8_t*>(m.k), stage_k_,
      reinterpret_cast<const std::uint8_t*>(m.v), stage_v_, kv_len,
      Config::kHeadDim, k_bb_, v_bb_, blocked::KvCodec::kQ8, stream_);
  return {stage_k_, stage_v_};
}

void Engine::MqaStoreKv(const DeviceBlock& b, Session::Mqa& m, Scratch& sc,
                        int rows, std::size_t pos0, const float* xa,
                        bool with_q) {
  using C = Config;
  const hipStream_t st = stream_;
  if (with_q) {
    Mm(sc, b.mqa_proj, xa, kLdE, sc.proj, Fused::kMqaRows, rows,
       hipk::Epilogue::kStore);
  } else {
    // Rows [kMqaK, kMqaRows) of the fused matrix: each output row's
    // arithmetic does not depend on which rows a call computes.
    hipk::Q8Matrix kv = b.mqa_proj;
    kv.qs += static_cast<std::size_t>(Fused::kMqaK) * kv.ldq;
    kv.d += static_cast<std::size_t>(Fused::kMqaK) * (kv.k / 32);
    kv.n = Fused::kMqaRows - Fused::kMqaK;
    Mm(sc, kv, xa, kLdE, sc.proj + Fused::kMqaK, Fused::kMqaRows, rows,
       hipk::Epilogue::kStore);
  }
  const int p0 = static_cast<int>(pos0);
  StoreMqaKvPair(sc.proj + Fused::kMqaK, sc.proj + Fused::kMqaV,
                 Fused::kMqaRows, m, p0, rows);
  hipk::LayerNorm(st, sc.proj + Fused::kMqaIdxK, Fused::kMqaRows, b.idx_k_norm,
                  b.idx_k_norm_b, sc.idxk, C::kIdxDim, C::kIdxDim, rows,
                  config_.ln_eps);
  hipk::StoreF16Rows(st, sc.idxk, C::kIdxDim, m.idx, C::kIdxDim, p0, rows);
}

namespace {
struct NemoDecodeAux {
  int ldq;
  const std::int32_t* sel;
  const std::int32_t* count;
  int sel_ld;
  int ldo;
};
class NemoFlashDecodeKernel final
    : public core::compute::flash_sink::IFlashDecodeKernel {
 public:
  [[nodiscard]] bool Decode(
      const core::compute::flash_sink::FlashDecodeArgs& a) const override {
    const auto* aux = static_cast<const NemoDecodeAux*>(a.aux);
    hipk::Attention(static_cast<hipStream_t>(a.stream), a.q, aux->ldq,
                    a.k_cache, a.v_cache, static_cast<int>(a.start_pos),
                    static_cast<int>(a.n_tokens), aux->sel, aux->count,
                    aux->sel_ld, a.out, aux->ldo, a.partials,
                    static_cast<int>(a.key_block_bytes),
                    static_cast<int>(a.value_block_bytes));
    return true;
  }
  [[nodiscard]] std::string_view Name() const override { return "nemo_mqa"; }
};
}  // namespace

const core::compute::flash_sink::IFlashDecodeKernel& DecodeKernel() {
  static const NemoFlashDecodeKernel kInstance;
  return kInstance;
}

void Engine::DecodeAttention(const Session::Mqa& m, Scratch& sc, const float* q,
                             float* out, const std::int32_t* sel,
                             const std::int32_t* count, int p0, int rows) {
  const NemoDecodeAux aux{Fused::kMqaRows, sel, count, Config::kIdxTopK, kLdQ};
  core::compute::flash_sink::FlashDecodeArgs a{
      q,
      m.k,
      m.v,
      nullptr,
      out,
      static_cast<std::uint32_t>(rows),
      static_cast<std::uint32_t>(p0),
      static_cast<std::uint32_t>(p0 + rows),
      16,
      1,
      256,
      0,
      1.0F,
      stream_,
      sc.score,
      0,
      &aux};
  // Only the attended keys are decoded. Expanding the whole history first
  // would cost every step time in proportion to the context.
  if (kv_blocked_ && hipk::AttentionSplits(p0, rows, sc.score)) {
    a.key_block_bytes = k_bb_;
    a.value_block_bytes = v_bb_;
  } else {
    std::tie(a.k_cache, a.v_cache) =
        StageMqaKv(m, static_cast<std::uint32_t>(p0 + rows));
  }
  (void)DecodeKernel().Decode(a);
}

void Engine::MqaMixer(const DeviceBlock& b, Session::Mqa& m, Scratch& sc,
                      int rows, std::size_t pos0, const float* xa) {
  using C = Config;
  const hipStream_t st = stream_;
  MqaStoreKv(b, m, sc, rows, pos0, xa, true);
  const int p0 = static_cast<int>(pos0);
  const std::size_t n_kv = pos0 + static_cast<std::size_t>(rows);
  const bool sparse = n_kv > C::kIdxTopK;
  if (sparse) {
    hipk::LayerNorm(st, xa, kLdE, b.idx_q_norm, b.idx_q_norm_b, sc.xq, C::kEmbd,
                    C::kEmbd, rows, config_.ln_eps);
    Mm(sc, b.idx_q_b, sc.xq, C::kEmbd, sc.iq, C::kIdxDim * C::kIdxHeads, rows,
       hipk::Epilogue::kStore);
    hipk::GemvDense(st, b.idx_proj, xa, kLdE, sc.iw, C::kIdxHeads, rows);
    const float w_scale =
        1.0f / std::sqrt(static_cast<float>(C::kIdxDim * C::kIdxHeads));
    const auto run_dense = [&](int r_begin, int r_end) {
      const std::size_t ld = (n_kv + 3u) & ~std::size_t{3};
      const int chunk = static_cast<int>(std::clamp<std::size_t>(
          sc.score_floats / ld, 1, static_cast<std::size_t>(r_end - r_begin)));
      for (int r0 = r_begin; r0 < r_end; r0 += chunk) {
        const int nr = std::min(chunk, r_end - r0);
        const int kv = p0 + r0 + nr;
        const float* iq =
            sc.iq + static_cast<std::size_t>(r0) * C::kIdxDim * C::kIdxHeads;
        if (sc.prefill)
          hipk::IndexerScoresMma(st, iq, sc.iw + r0 * C::kIdxHeads, w_scale,
                                 m.idx, kv, p0 + r0, nr, sc.score,
                                 static_cast<int>(ld));
        else
          hipk::IndexerScores(st, iq, sc.iw + r0 * C::kIdxHeads, w_scale, m.idx,
                              kv, p0 + r0, nr, sc.score, static_cast<int>(ld));
        const std::size_t used =
            (static_cast<std::size_t>(nr) * ld + 3u) & ~std::size_t{3};
        const std::size_t need =
            (hipk::TopKScratchBytes(nr, kv) + sizeof(float) - 1) /
            sizeof(float);
        void* topk_scratch = (nr <= 8 && used + need <= sc.score_floats)
                                 ? static_cast<void*>(sc.score + used)
                                 : nullptr;
        hipk::TopK(st, sc.score, static_cast<int>(ld), p0 + r0, nr, C::kIdxTopK,
                   sc.sel + static_cast<std::size_t>(r0) * C::kIdxTopK,
                   sc.count + r0, topk_scratch);
      }
    };
    if (sc.prefill && p0 >= 65536) {
      const int fchunk = p0 >= 393216 ? 256 : 512;
      for (int r0 = 0; r0 < rows; r0 += fchunk) {
        const int nr = std::min(fchunk, rows - r0);
        const int kv = p0 + r0 + nr;
        const float* iq =
            sc.iq + static_cast<std::size_t>(r0) * C::kIdxDim * C::kIdxHeads;
        if (!hipk::IndexerTopKFiltered(
                st, iq, sc.iw + r0 * C::kIdxHeads, w_scale, m.idx, kv, p0 + r0,
                nr, C::kIdxTopK, sc.score, sc.score_floats,
                sc.sel + static_cast<std::size_t>(r0) * C::kIdxTopK,
                sc.count + r0))
          run_dense(r0, r0 + nr);
      }
    } else {
      run_dense(0, rows);
    }
  }
  if (sc.prefill) {
    const auto [k_plane, v_plane] =
        StageMqaKv(m, static_cast<std::uint32_t>(n_kv));
    hipk::AttentionPrefill(st, sc.proj, Fused::kMqaRows, k_plane, v_plane, p0,
                           rows, sparse ? sc.sel : nullptr,
                           sparse ? sc.count : nullptr, C::kIdxTopK, sc.o,
                           kAttentionPrecision, kLdQ);
  } else {
    DecodeAttention(m, sc, sc.proj, sc.o, sparse ? sc.sel : nullptr,
                    sparse ? sc.count : nullptr, p0, rows);
  }
  Mm(sc, b.mqa_out, sc.o, kLdQ, sc.upd, kLdU, rows, hipk::Epilogue::kStore);
}

void Engine::BatchMixer(const DeviceBlock& b, int il, Scratch& sc, int rows) {
  using C = Config;
  const hipStream_t st = stream_;
  // Lane l's rows stand at its session's position; every per-lane call is
  // the one MqaMixer makes for that session's rows, so its bytes are equal.
  const auto row = [](auto* base, int r, std::size_t ld) {
    return base + static_cast<std::size_t>(r) * ld;
  };
  Mm(sc, b.mqa_proj, sc.xa, kLdE, sc.proj, Fused::kMqaRows, rows,
     hipk::Epilogue::kStore);
  hipk::LayerNorm(st, sc.proj + Fused::kMqaIdxK, Fused::kMqaRows, b.idx_k_norm,
                  b.idx_k_norm_b, sc.idxk, C::kIdxDim, C::kIdxDim, rows,
                  config_.ln_eps);
  bool any_sparse = false;
  for (int l = 0; l < sc.nlanes; ++l) {
    const Lane& L = sc.lanes[l];
    Session::Mqa& m = il < 0 ? L.s->mtp : L.s->mqa[il];
    const int p = static_cast<int>(L.pos0);
    const float* pr = row(sc.proj, L.row0, Fused::kMqaRows);
    StoreMqaKvPair(pr + Fused::kMqaK, pr + Fused::kMqaV, Fused::kMqaRows, m, p,
                   L.rows);
    hipk::StoreF16Rows(st, row(sc.idxk, L.row0, C::kIdxDim), C::kIdxDim, m.idx,
                       C::kIdxDim, p, L.rows);
    any_sparse =
        any_sparse || L.pos0 + static_cast<std::size_t>(L.rows) > C::kIdxTopK;
  }
  if (any_sparse) {
    hipk::LayerNorm(st, sc.xa, kLdE, b.idx_q_norm, b.idx_q_norm_b, sc.xq,
                    C::kEmbd, C::kEmbd, rows, config_.ln_eps);
    Mm(sc, b.idx_q_b, sc.xq, C::kEmbd, sc.iq, C::kIdxDim * C::kIdxHeads, rows,
       hipk::Epilogue::kStore);
    hipk::GemvDense(st, b.idx_proj, sc.xa, kLdE, sc.iw, C::kIdxHeads, rows);
  }
  const float w_scale =
      1.0f / std::sqrt(static_cast<float>(C::kIdxDim * C::kIdxHeads));
  for (int l = 0; l < sc.nlanes; ++l) {
    const Lane& L = sc.lanes[l];
    Session::Mqa& m = il < 0 ? L.s->mtp : L.s->mqa[il];
    const int p0 = static_cast<int>(L.pos0);
    const std::size_t n_kv = L.pos0 + static_cast<std::size_t>(L.rows);
    const bool sparse = n_kv > C::kIdxTopK;
    if (sparse) {
      const std::size_t ld = (n_kv + 3u) & ~std::size_t{3};
      const int chunk = static_cast<int>(std::clamp<std::size_t>(
          sc.score_floats / ld, 1, static_cast<std::size_t>(L.rows)));
      for (int r0 = 0; r0 < L.rows; r0 += chunk) {
        const int nr = std::min(chunk, L.rows - r0);
        const int r = L.row0 + r0;
        hipk::IndexerScores(st, row(sc.iq, r, C::kIdxDim * C::kIdxHeads),
                            row(sc.iw, r, C::kIdxHeads), w_scale, m.idx,
                            p0 + r0 + nr, p0 + r0, nr, sc.score,
                            static_cast<int>(ld));
        const std::size_t used =
            (static_cast<std::size_t>(nr) * ld + 3u) & ~std::size_t{3};
        const std::size_t need =
            (hipk::TopKScratchBytes(nr, p0 + r0 + nr) + sizeof(float) - 1) /
            sizeof(float);
        void* topk_scratch = (nr <= 8 && used + need <= sc.score_floats)
                                 ? static_cast<void*>(sc.score + used)
                                 : nullptr;
        hipk::TopK(st, sc.score, static_cast<int>(ld), p0 + r0, nr, C::kIdxTopK,
                   row(sc.sel, r, C::kIdxTopK), sc.count + r, topk_scratch);
      }
    }
    DecodeAttention(m, sc, row(sc.proj, L.row0, Fused::kMqaRows),
                    row(sc.o, L.row0, kLdQ),
                    sparse ? row(sc.sel, L.row0, C::kIdxTopK) : nullptr,
                    sparse ? sc.count + L.row0 : nullptr, p0, L.rows);
  }
  Mm(sc, b.mqa_out, sc.o, kLdQ, sc.upd, kLdU, rows, hipk::Epilogue::kStore);
}

float* Engine::LaneSnap(const Lane& lane, int il) const {
  if (lane.snap == nullptr || lane.rows < 2)
    return nullptr;
  return lane.snap + static_cast<std::size_t>(gdp_ordinal_[il]) *
                         (kMaxVerifyRows - 1) * kGdpSnapFloats;
}

void Engine::MoeFfn(const DeviceBlock& b, Scratch& sc, int rows,
                    const float* xf, bool xf_f16, const float* xs) {
  using C = Config;
  const hipStream_t st = stream_;
  const float eps = config_.rms_eps;
  if (sc.prefill)
    hipk::GemmBf16Split(st, b.router, xs, kLdE, sc.rlogits, C::kExperts, rows);
  else
    hipk::GemvDense(st, b.router, xs, kLdE, sc.rlogits, C::kExperts, rows);
  hipk::RouterSelect(st, sc.rlogits, b.router_bias,
                     config_.expert_weights_scale, sc.ids, sc.wts, rows);
  if (sc.prefill) {
    const auto fold = [](bool exact) {
      return exact ? hipk::ActPrecision::kF16Fold : kPrefillPrecision;
    };
    // The latent's only consumer (up) rounds it to F16: store it as F16 in
    // hid (free until up_shexp; down then writes the combine into lat).
    static_assert(kPrefillPrecision != hipk::ActPrecision::kF16x2,
                  "F16 latent: up at kF16 / kF16Fold");
    _Float16* lat16 = reinterpret_cast<_Float16*>(sc.hid);
    hipk::GemmQ8(st, b.latent_down, xs, kLdE, lat16, C::kLatent, rows);
    hipk::MoeUpGemm(st, b.up_exps, lat16, sc.ids, sc.h, rows, sc.moe_scratch,
                    fold(b.fold_up));
    hipk::MoeDownGemm(st, b.down_exps, sc.h, sc.ids, sc.wts, sc.yslot, sc.lat,
                      rows, sc.moe_scratch, fold(b.fold_down));
  } else {
    Mm(sc, b.latent_down, xs, kLdE, sc.lat, C::kLatent, rows,
       hipk::Epilogue::kStore);
    hipk::MoeUp(st, b.up_exps, sc.lat, sc.ids, sc.h, rows);
    hipk::MoeDown(st, b.down_exps, sc.h, sc.ids, sc.wts, sc.yslot,
                  b.routed_norm, sc.latn, kLdLat, eps, rows);
  }
  // The normed latent only feeds latent_up: F16 in prompt passes.
  const bool latn_f16 =
      sc.prefill && kPrefillPrecision == hipk::ActPrecision::kF16;
  if (sc.prefill)
    hipk::RmsNorm(st, sc.lat, C::kLatent, b.routed_norm, sc.latn, kLdLat,
                  C::kLatent, rows, eps, latn_f16);
  if (xf_f16) {
    UpDownF16(st, b.up_shexp, b.down_shexp, xf, sc.hid, sc.upd, rows);
  } else {
    MmRead(sc, b.up_shexp, xf, xf_f16, kLdE, sc.hid, kLdHid, rows,
           hipk::Epilogue::kRelu2);
    Down(sc, b, b.down_shexp, rows);
  }
  MmRead(sc, b.latent_up, sc.latn, latn_f16, kLdLat, sc.upd, kLdU, rows,
         hipk::Epilogue::kAdd);
}

void Engine::Block(Session& s, Scratch& sc, int il, int rows,
                   std::size_t pos0) {
  using C = Config;
  const DeviceBlock& b = blocks_[il];
  const hipStream_t st = stream_;
  const float eps = config_.rms_eps;
  const bool moe = b.kind.ffn == Ffn::kMoe;
  // HC reads that only prompt-pass GEMMs consume are stored as F16, which
  // those GEMMs round their inputs to anyway: the projection of a GDP block
  // (xa) and the FFN's first matrix (xf).
  const bool f16_reads =
      sc.prefill && !sc.snap && kPrefillPrecision == hipk::ActPrecision::kF16;
  const auto xa_f16 = [&](const DeviceBlock& d) {
    return f16_reads && d.kind.mixer == Mixer::kGdp;
  };
  if (!sc.hc_read_ready)
    hipk::HcRead(st, sc.streams, rows, b.hc_attn_read, b.attn_norm, sc.xa,
                 moe ? b.hc_moe_read : nullptr, b.pre_exp_norm, sc.xs, eps,
                 kLdE, xa_f16(b));
  sc.hc_read_ready = false;
  // The block's last write also makes the next block's reads.
  auto write_out = [&](const float* mix, const float* w) {
    if (il + 1 == static_cast<int>(blocks_.size())) {
      hipk::HcWrite(st, sc.streams, rows, mix, w, sc.upd, kLdU);
      return;
    }
    const DeviceBlock& nb = blocks_[il + 1];
    const bool nmoe = nb.kind.ffn == Ffn::kMoe;
    hipk::HcWriteRead(st, sc.streams, rows, mix, w, sc.upd, nb.hc_attn_read,
                      nb.attn_norm, sc.xa, nmoe ? nb.hc_moe_read : nullptr,
                      nb.pre_exp_norm, sc.xs, eps, kLdE, kLdU, xa_f16(nb));
    sc.hc_read_ready = true;
  };
  if (b.kind.mixer == Mixer::kGdp) {
    auto& g = s.gdp[il];
    float* snap = nullptr;
    if (sc.snap && rows > 1)
      snap = snap_ + static_cast<std::size_t>(gdp_ordinal_[il]) *
                         (kMaxVerifyRows - 1) * kGdpSnapFloats;
    // In-pass checkpoints: the conv history at each boundary (before the
    // conv moves it on), then the state after each boundary's last row.
    hipk::RowCaptures cap;
    const auto ord = static_cast<std::size_t>(gdp_ordinal_[il]);
    const auto gdp = static_cast<std::size_t>(gdp_blocks_);
    cap.n = sc.captures;
    for (int k = 0; k < sc.captures; ++k) {
      cap.rows[k] = sc.capture_rows[k];
      cap.dst[k] = cp_conv_ + (k * gdp + ord) * kGdpConvFloats;
    }
    if (xa_f16(b)) {
      // The projection with the conv in its epilogue.
      hipk::GemmQ8GdpConv(st, b.gdp_proj,
                          reinterpret_cast<const _Float16*>(sc.xa), kLdE,
                          sc.proj, Fused::kGdpRows, b.gdp_conv, g.conv, sc.conv,
                          C::kGdpChannels, C::kGdpQ + C::kGdpK, rows,
                          sc.captures > 0 ? &cap : nullptr);
    } else if (sc.prefill && snap == nullptr) {
      hipk::GemmQ8GdpConv(st, b.gdp_proj, sc.xa, kLdE, sc.proj, Fused::kGdpRows,
                          b.gdp_conv, g.conv, sc.conv, C::kGdpChannels,
                          C::kGdpQ + C::kGdpK, rows,
                          sc.captures > 0 ? &cap : nullptr);
    } else if (sc.lanes != nullptr) {
      // Each lane's conv on its own session's history, as that session's
      // Decode or Verify of the lane's rows.
      Mm(sc, b.gdp_proj, sc.xa, kLdE, sc.proj, Fused::kGdpRows, rows,
         hipk::Epilogue::kStore);
      for (int l = 0; l < sc.nlanes; ++l) {
        const Lane& L = sc.lanes[l];
        const auto t = static_cast<std::size_t>(L.row0);
        float* lsnap = LaneSnap(L, il);
        hipk::GdpConv(st, sc.proj + t * Fused::kGdpRows, Fused::kGdpRows,
                      L.s->gdp[il].conv, b.gdp_conv,
                      sc.conv + t * C::kGdpChannels, C::kGdpChannels, L.rows,
                      lsnap != nullptr
                          ? lsnap + (kMaxVerifyRows - 1) * kGdpStateFloats
                          : nullptr);
      }
    } else {
      Mm(sc, b.gdp_proj, sc.xa, kLdE, sc.proj, Fused::kGdpRows, rows,
         hipk::Epilogue::kStore);
      if (sc.captures > 0)
        hipk::GdpConvCapture(st, sc.proj, Fused::kGdpRows, g.conv,
                             C::kGdpChannels, cap);
      // Snapshots: states [kMaxVerifyRows - 1][state], then convs [.][conv].
      hipk::GdpConv(st, sc.proj, Fused::kGdpRows, g.conv, b.gdp_conv, sc.conv,
                    C::kGdpChannels, rows,
                    snap != nullptr
                        ? snap + (kMaxVerifyRows - 1) * kGdpStateFloats
                        : nullptr);
    }
    for (int k = 0; k < sc.captures; ++k)
      cap.dst[k] = cp_state_ + (k * gdp + ord) * kGdpStateFloats;
    hipk::GdpPrep(st, sc.proj, Fused::kGdpRows, Fused::kGdpAlpha,
                  Fused::kGdpBeta, b.gdp_a, b.gdp_dt_bias, sc.beta, sc.g, rows);
    if (sc.lanes != nullptr) {
      for (int l = 0; l < sc.nlanes; ++l) {
        const Lane& L = sc.lanes[l];
        const auto t = static_cast<std::size_t>(L.row0);
        hipk::GdpRecur(st, L.s->gdp[il].state, sc.conv + t * C::kGdpChannels,
                       sc.beta + t * C::kGdpBeta, sc.g + t * C::kGdpHeads,
                       sc.o + t * kLdGdp, L.rows, LaneSnap(L, il), kLdGdp,
                       nullptr);
      }
    } else {
      hipk::GdpRecur(st, g.state, sc.conv, sc.beta, sc.g, sc.o, rows, snap,
                     kLdGdp, sc.captures > 0 ? &cap : nullptr);
    }
    // In prompt passes the gated norm goes to xf as F16 (xf is free until
    // the FFN read): only gdp_out reads it, which rounds it to F16 anyway.
    float* o16 = f16_reads ? sc.xf : nullptr;
    hipk::GdpGateNorm(st, sc.o, sc.proj + Fused::kGdpGate, Fused::kGdpRows,
                      b.gdp_norm, rows, eps, kLdGdp,
                      reinterpret_cast<_Float16*>(o16));
    MmRead(sc, b.gdp_out, o16 != nullptr ? o16 : sc.o, o16 != nullptr, kLdGdp,
           sc.upd, kLdU, rows, hipk::Epilogue::kStore);
  } else if (sc.lanes != nullptr) {
    BatchMixer(b, il, sc, rows);
  } else {
    MqaMixer(b, s.mqa[il], sc, rows, pos0, sc.xa);
  }
  if (b.kind.ffn == Ffn::kNone) {
    write_out(b.hc_attn_mix, b.hc_attn_write);
    return;
  }
  // Unless this is the last block, the mixer's write is not stored: the
  // block's last write applies it again, so the streams are read and written
  // once for both writes.
  const bool defer = il + 1 < static_cast<int>(blocks_.size());
  if (defer) {
    hipk::HcWriteReadDeferred(st, sc.streams, rows, b.hc_attn_mix,
                              b.hc_attn_write, sc.upd, b.hc_ffn_read,
                              b.ffn_norm, sc.xf, eps, kLdE, kLdU, f16_reads);
    std::swap(sc.upd, sc.upd2);
  } else {
    hipk::HcWriteRead(st, sc.streams, rows, b.hc_attn_mix, b.hc_attn_write,
                      sc.upd, b.hc_ffn_read, b.ffn_norm, sc.xf, nullptr,
                      nullptr, nullptr, eps, kLdE, kLdU, f16_reads);
  }
  if (b.kind.ffn == Ffn::kDense) {
    if (f16_reads) {
      UpDownF16(st, b.dense_up, b.dense_down, sc.xf, sc.hid, sc.upd, rows);
    } else {
      MmRead(sc, b.dense_up, sc.xf, f16_reads, kLdE, sc.hid, kLdHid, rows,
             hipk::Epilogue::kRelu2);
      Down(sc, b, b.dense_down, rows);
    }
  } else {
    MoeFfn(b, sc, rows, sc.xf, f16_reads, sc.xs);
  }
  if (!defer) {
    write_out(b.hc_ffn_mix, b.hc_ffn_write);
    return;
  }
  const DeviceBlock& nb = blocks_[il + 1];
  const bool nmoe = nb.kind.ffn == Ffn::kMoe;
  hipk::HcWrite2Read(st, sc.streams, rows, b.hc_attn_mix, b.hc_attn_write,
                     sc.upd2, b.hc_ffn_mix, b.hc_ffn_write, sc.upd,
                     nb.hc_attn_read, nb.attn_norm, sc.xa,
                     nmoe ? nb.hc_moe_read : nullptr, nb.pre_exp_norm, sc.xs,
                     eps, kLdE, kLdU, xa_f16(nb));
  std::swap(sc.upd, sc.upd2);
  sc.hc_read_ready = true;
}

void Engine::MtpRows(Session& s, Scratch& sc, const std::int32_t* tokens,
                     const float* h, int rows, std::size_t mpos0,
                     float* hidden_out, bool kv_only) {
  using C = Config;
  if (rows <= 0)
    return;
  const hipStream_t st = stream_;
  const float eps = config_.rms_eps;
  const DeviceBlock& b = mtp_block_;
  if (sc.lanes == nullptr)
    s.BackMtpRows(mpos0, mpos0 + static_cast<std::size_t>(rows));
  for (int l = 0; l < sc.nlanes; ++l)
    sc.lanes[l].s->BackMtpRows(sc.lanes[l].pos0, sc.lanes[l].pos0 + 1);
  // x = eh_proj [enorm(embed) | hnorm(h)]; MTP row p embeds token p + 1.
  hipk::EmbedQ8(st, token_embd_, tokens, rows, sc.xf, 1);
  if (sc.lanes == nullptr)
    ApplyInputRows(s, sc.xf, 1, mpos0 + 1, rows);
  for (int l = 0; l < sc.nlanes; ++l)
    ApplyInputRows(*sc.lanes[l].s,
                   sc.xf + static_cast<std::size_t>(l) * C::kEmbd, 1,
                   sc.lanes[l].pos0 + 1, 1);
  hipk::RmsNorm(st, sc.xf, C::kEmbd, mtp_enorm_, sc.hid, kLdHid, C::kEmbd, rows,
                eps);
  hipk::RmsNorm(st, h, C::kEmbd, mtp_hnorm_, sc.hid + C::kEmbd, kLdHid,
                C::kEmbd, rows, eps);
  Mm(sc, mtp_eh_proj_, sc.hid, kLdHid, sc.mx, kLdU, rows,
     hipk::Epilogue::kStore);
  // Whole padded rows: the pad columns are added too and never read.
  const std::size_t n = static_cast<std::size_t>(rows) * kLdU;
  hipk::RmsNorm(st, sc.mx, kLdU, b.attn_norm, sc.xa, kLdE, C::kEmbd, rows, eps);
  if (kv_only) {
    // Rows nobody reads the output of: only their context rows matter.
    MqaStoreKv(b, s.mtp, sc, rows, mpos0, sc.xa, false);
    return;
  }
  if (sc.lanes != nullptr)
    BatchMixer(b, -1, sc, rows);
  else
    MqaMixer(b, s.mtp, sc, rows, mpos0, sc.xa);
  hipk::Add(st, sc.mx, sc.upd, sc.mres, n);
  hipk::RmsNorm(st, sc.mres, kLdU, b.ffn_norm, sc.xf, kLdE, C::kEmbd, rows,
                eps);
  hipk::RmsNorm(st, sc.mx, kLdU, b.pre_exp_norm, sc.xs, kLdE, C::kEmbd, rows,
                eps);
  MoeFfn(b, sc, rows, sc.xf, false, sc.xs);
  hipk::Add(st, sc.mres, sc.upd, sc.mres, n);
  if (hidden_out == nullptr)
    return;
  if (sc.lanes != nullptr) {
    hipk::RmsNorm(st, sc.mres, kLdU, mtp_head_norm_, hidden_out, C::kEmbd,
                  C::kEmbd, rows, eps);
    return;
  }
  const float* last = sc.mres + static_cast<std::size_t>(rows - 1) * kLdU;
  hipk::RmsNorm(st, last, C::kEmbd, mtp_head_norm_, hidden_out, C::kEmbd,
                C::kEmbd, 1, eps);
}

void Engine::ApplyInputRows(const Session& s, float* dst, int copies,
                            std::size_t pos0, int rows) {
  using C = Config;
  const std::size_t end = pos0 + static_cast<std::size_t>(rows);
  constexpr std::size_t kRow = C::kEmbd * sizeof(float);
  for (const Session::InputRows& in : s.input_rows_) {
    const std::size_t a = std::max(in.first, pos0);
    const std::size_t b = std::min(in.first + in.count, end);
    if (a >= b)
      continue;
    const float* src = in.rows + (a - in.first) * C::kEmbd;
    float* row = dst + (a - pos0) * static_cast<std::size_t>(copies) * C::kEmbd;
    for (int c = 0; c < copies; ++c)
      Check(hipMemcpy2DAsync(row + static_cast<std::size_t>(c) * C::kEmbd,
                             kRow * static_cast<std::size_t>(copies), src, kRow,
                             kRow, b - a, hipMemcpyDeviceToDevice, stream_),
            "input rows");
  }
}

void Engine::MtpFollow(Session& s, Scratch& sc, std::size_t pos0, int keep) {
  using C = Config;
  // Row j of sc.xh_all / sc.tokens is position pos0 - 1 + j: the MTP row of
  // that position reads hidden j and token j.
  const std::size_t end = pos0 + static_cast<std::size_t>(keep) - 1;
  const std::size_t first = std::max(s.mtp_rows_, pos0 == 0 ? 0 : pos0 - 1);
  if (first < end) {
    const int j0 = static_cast<int>(first + 1 - pos0);
    MtpRows(s, sc, sc.tokens + j0,
            sc.xh_all + static_cast<std::size_t>(j0) * C::kEmbd, keep - j0,
            first, nullptr, true);
  }
  s.mtp_rows_ = std::max(s.mtp_rows_, end);
  Check(hipMemcpyAsync(
            s.h_last_, sc.xh_all + static_cast<std::size_t>(keep) * C::kEmbd,
            C::kEmbd * sizeof(float), hipMemcpyDeviceToDevice, stream_),
        "h_last");
}

void Engine::Pass(Session& s, Scratch& sc, const std::int32_t* tokens_host,
                  int rows, int logit_rows, float* logits_out,
                  const PrefillYield* yield, bool follow) {
  using C = Config;
  const std::size_t pos0 = s.pos_;
  if (pos0 + static_cast<std::size_t>(rows) > max_context_)
    throw std::runtime_error("nemochonk: context full");
  s.BackRows(pos0, pos0 + static_cast<std::size_t>(rows));
  s.Record(pos0, tokens_host, rows);
  sc.CopyTokens(stream_, tokens_host, rows);
  hipk::EmbedQ8(stream_, token_embd_, sc.tokens, rows, sc.streams);
  ApplyInputRows(s, sc.streams, 3, pos0, rows);
  sc.hc_read_ready = false;
  const int n = static_cast<int>(blocks_.size());
  const int groups = yield != nullptr ? std::clamp(yield->groups, 1, n) : 1;
  int next_group = 1;
  const bool cancellable = yield != nullptr && yield->cancelled;
  for (int il = 0; il < n; ++il) {
    Block(s, sc, il, rows, pos0);
    if (cancellable) {
      // Launches stay one block ahead of the device, so a cancellation
      // stops the pass within about two blocks; the arithmetic is unchanged.
      Check(hipEventRecord(cancel_ev_[il & 1], stream_), "cancel point");
      if (il > 0)
        Check(hipEventSynchronize(cancel_ev_[(il - 1) & 1]), "cancel point");
      bool stop = false;
      try {
        stop = yield->cancelled();
      } catch (...) {
        stop = true;
      }
      if (stop) {
        // Nothing queued may outlive the pass: the next one reuses the
        // scratch.
        Check(hipStreamSynchronize(stream_), "cancel");
        throw PrefillCancelled();
      }
    }
    if (groups > 1 && next_group < groups &&
        il + 1 == next_group * n / groups) {
      ++next_group;
      Check(hipStreamSynchronize(stream_), "prefill group");
      yield->yield();
    }
  }
  // The head read of every row the MTP head follows, else of the logit rows.
  const int head_rows = mtp_loaded_ ? rows : logit_rows;
  if (head_rows > 0) {
    const int r0 = rows - head_rows;
    const float* st =
        sc.streams + static_cast<std::size_t>(r0) * C::kStreams * C::kEmbd;
    hipk::HcRead(stream_, st, head_rows, hc_head_read_, output_norm_,
                 sc.xh + static_cast<std::size_t>(r0) * C::kEmbd, nullptr,
                 nullptr, nullptr, config_.rms_eps);
  }
  if (logit_rows > 0) {
    const int r0 = rows - logit_rows;
    Head(sc, sc.xh + static_cast<std::size_t>(r0) * C::kEmbd, logits_out,
         logit_rows, sc.screen);
    if (logits_out == s.logits_)
      s.logits_screened_ = false;
  }
  // In-pass checkpoints: the logits (and h_last) of each boundary's last row,
  // as a pass ending there makes them. The head's rows do not depend on how
  // many it computes, so one call reads its weights once for all of them.
  for (int k = 0; k < sc.captures; ++k) {
    const int r = sc.capture_rows[k];
    float* xr = sc.xh + static_cast<std::size_t>(r) * C::kEmbd;
    if (r < rows - head_rows)  // not read above
      hipk::HcRead(
          stream_,
          sc.streams + static_cast<std::size_t>(r) * C::kStreams * C::kEmbd, 1,
          hc_head_read_, output_norm_, xr, nullptr, nullptr, nullptr,
          config_.rms_eps);
    Check(hipMemcpyAsync(cp_h_last_ + static_cast<std::size_t>(k) * C::kEmbd,
                         xr, C::kEmbd * sizeof(float), hipMemcpyDeviceToDevice,
                         stream_),
          "checkpoint h_last");
  }
  if (sc.captures > 0)
    Head(sc, cp_h_last_, cp_logits_, sc.captures);
  if (mtp_loaded_ && pos0 > 0)
    Check(hipMemcpyAsync(sc.xh_all, s.h_last_, C::kEmbd * sizeof(float),
                         hipMemcpyDeviceToDevice, stream_),
          "h_last");
  // The tokens move one row on for MtpFollow: token j is position pos0 + j,
  // the token MTP row pos0 - 1 + j reads, which is the pass's row j.
  s.pos_ = pos0 + static_cast<std::size_t>(rows);
  if (mtp_loaded_ && follow)
    MtpFollow(s, sc, pos0, rows);
}

void Engine::Prefill(Session& s, std::span<const std::int32_t> tokens,
                     bool logits, const PrefillYield* yield) {
  std::size_t done = 0;
  try {
    while (done < tokens.size()) {
      const int rows = static_cast<int>(PrefillPassRows(tokens.size() - done));
      const bool last = done + rows == tokens.size();
      Pass(s, PrefillScratch(rows), tokens.data() + done, rows,
           last && logits ? 1 : 0, s.logits_, yield, true);
      done += rows;
    }
    Check(hipStreamSynchronize(stream_), "prefill");
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    ReleasePrefillScratch();
    throw;
  }
}

bool Engine::WideFits() const {
  if (!prefill_arena_ || prefill_arena_->transient_mapped())
    return true;
  // The set plus room for what the pass maps itself (its K/V rows) must fit
  // the device heap after the state promised to sessions, and leave the
  // host its free floor.
  const std::size_t bytes =
      prefill_arena_->transient_bytes(wide_set_) + kWideSpare;
  std::size_t free_bytes = 0, total_bytes = 0;
  if (mem::MemGetInfo(&free_bytes, &total_bytes) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  return free_bytes >= bytes &&
         mem::HostAvailableBytes() >= mem::HostFreeFloorBytes() + bytes;
}

std::size_t Engine::PrefillPassRows(std::size_t wanted) {
  const auto narrow = static_cast<std::size_t>(prefill_scratch_->rows);
  wanted = std::min<std::size_t>(wanted, kPassRows);
  if (wanted <= narrow || !prefill_arena_)
    return wanted;
  if (prefill_arena_->transient_mapped())
    return wanted;
  prefill_arena_->FinishRelease();
  if (WideFits() && prefill_arena_->MapTransient(nullptr, wide_set_))
    return wanted;
  return narrow;
}

bool Engine::CanPrefillPassRows(std::size_t rows) const {
  return rows <= static_cast<std::size_t>(prefill_scratch_->rows) ||
         (rows <= static_cast<std::size_t>(kPassRows) && WideFits());
}

void Engine::ReleasePrefillScratch() noexcept {
  if (prefill_arena_ && prefill_arena_->transient_mapped())
    prefill_arena_->ReleaseTransient();
}

Engine::Scratch& Engine::PrefillScratch(int rows) {
  if (rows <= prefill_scratch_->rows)
    return *prefill_scratch_;
  if (wide_scratch_ == nullptr || rows > wide_scratch_->rows ||
      (prefill_arena_ && !prefill_arena_->transient_mapped()))
    throw std::logic_error("nemochonk: wide prefill scratch not mapped");
  return *wide_scratch_;
}

bool Engine::CanCaptureInPass(std::size_t offset, std::size_t consumed,
                              std::size_t boundary) const {
  return consumed > 0 && consumed <= static_cast<std::size_t>(kPassRows) &&
         offset < boundary && boundary < offset + consumed &&
         offset + consumed <= max_context_;
}

std::size_t Engine::PrefillCheckpointScratchBytes() const {
  const auto gdp = static_cast<std::size_t>(gdp_blocks_);
  return (gdp * (kGdpStateFloats + kGdpConvFloats) + Config::kVocab +
          (mtp_loaded_ ? Config::kEmbd : 0)) *
         sizeof(float);
}

void Engine::PrefillThrough(Session& s, std::span<const std::int32_t> tokens,
                            bool logits,
                            std::span<const std::size_t> boundaries,
                            const PrefillCheckpointConsumer& consume,
                            const PrefillYield* yield) {
  const std::size_t pos0 = s.pos_;
  if (boundaries.empty() ||
      boundaries.size() > static_cast<std::size_t>(kMaxPassCheckpoints) ||
      !consume)
    throw std::logic_error("nemochonk: invalid in-pass checkpoint request");
  for (std::size_t i = 0; i < boundaries.size(); ++i)
    if ((i > 0 && boundaries[i] <= boundaries[i - 1]) ||
        !CanCaptureInPass(pos0, tokens.size(), boundaries[i]))
      throw std::logic_error("nemochonk: invalid in-pass checkpoint boundary");
  if (PrefillPassRows(tokens.size()) < tokens.size())
    throw std::runtime_error(
        "nemochonk: no memory for the wide prefill scratch");
  Scratch& sc = PrefillScratch(static_cast<int>(tokens.size()));
  sc.captures = static_cast<int>(boundaries.size());
  for (std::size_t i = 0; i < boundaries.size(); ++i)
    sc.capture_rows[i] = static_cast<int>(boundaries[i] - pos0 - 1);
  try {
    Pass(s, sc, tokens.data(), static_cast<int>(tokens.size()), logits ? 1 : 0,
         s.logits_, yield, true);
  } catch (...) {
    sc.captures = 0;
    (void)hipStreamSynchronize(stream_);
    ReleasePrefillScratch();
    throw;
  }
  sc.captures = 0;
  Check(hipStreamSynchronize(stream_), "prefill");
  const auto gdp = static_cast<std::size_t>(gdp_blocks_);
  for (std::size_t i = 0; i < boundaries.size(); ++i) {
    PrefillCheckpoint cp;
    cp.position = boundaries[i];
    cp.logits = cp_logits_ + i * Config::kVocab;
    cp.h_last = mtp_loaded_ ? cp_h_last_ + i * Config::kEmbd : nullptr;
    cp.gdp_state = cp_state_ + i * gdp * kGdpStateFloats;
    cp.gdp_conv = cp_conv_ + i * gdp * kGdpConvFloats;
    consume(i, cp);
  }
}

std::vector<PassFrontier> Engine::PrefillCapture(
    Session& s, std::span<const std::int32_t> tokens, bool logits,
    std::span<const std::size_t> boundaries, hip::PinnedCopier& copier,
    const PrefillYield* yield) {
  std::vector<PassFrontier> frontiers(boundaries.size());
  const auto consume = [&](std::size_t i, const PrefillCheckpoint& cp) {
    PassFrontier& f = frontiers[i];
    f.position = cp.position;
    auto data = std::make_shared_for_overwrite<unsigned char[]>(
        PrefillCheckpointScratchBytes());
    unsigned char* out = data.get();
    f.data = data;
    const auto put = [&](const float* src, std::size_t floats) {
      const std::size_t bytes = floats * sizeof(float);
      CheckCopy(copier.ToHost(out, src, bytes), "checkpoint");
      out += bytes;
    };
    for (std::size_t g = 0; g < static_cast<std::size_t>(gdp_blocks_); ++g) {
      put(cp.gdp_state + g * kGdpStateFloats, kGdpStateFloats);
      put(cp.gdp_conv + g * kGdpConvFloats, kGdpConvFloats);
    }
    put(cp.logits, Config::kVocab);
    if (cp.h_last != nullptr)
      put(cp.h_last, Config::kEmbd);
  };
  PrefillThrough(s, tokens, logits, boundaries, consume, yield);
  return frontiers;
}

void Engine::Decode(Session& s, std::span<const std::int32_t> tokens,
                    float* logits_out) {
  const int rows = static_cast<int>(tokens.size());
  if (rows > decode_scratch_->rows)
    throw std::runtime_error("nemochonk: decode batch too wide");
  // Without `logits_out`, only the last row's logits (the session's one
  // row).
  Pass(s, *decode_scratch_, tokens.data(), rows,
       logits_out != nullptr ? rows : 1,
       logits_out != nullptr ? logits_out : s.logits_, nullptr, true);
}

void Engine::LanesPass(std::span<const Lane> lanes,
                       std::span<const std::int32_t> tokens, float* logits) {
  using C = Config;
  Scratch& sc = *decode_scratch_;
  const int rows = static_cast<int>(tokens.size());
  if (lanes.empty() || rows > sc.rows || rows > kMaxBatchRows)
    throw std::logic_error("nemochonk: batch rows");
  int next = 0;
  for (std::size_t l = 0; l < lanes.size(); ++l) {
    const Lane& L = lanes[l];
    if (L.row0 != next || L.rows < 1)
      throw std::logic_error("nemochonk: batch lanes");
    next += L.rows;
    for (std::size_t q = 0; q < l; ++q)
      if (lanes[q].s == L.s)
        throw std::logic_error("nemochonk: a session twice in one batch");
    if (L.pos0 != L.s->pos_)
      throw std::logic_error("nemochonk: batch lane position");
    if (L.pos0 + static_cast<std::size_t>(L.rows) > max_context_)
      throw std::runtime_error("nemochonk: context full");
  }
  if (next != rows)
    throw std::logic_error("nemochonk: batch lanes");
  for (const Lane& L : lanes) {
    L.s->BackRows(L.pos0, L.pos0 + static_cast<std::size_t>(L.rows));
    L.s->Record(L.pos0, tokens.data() + L.row0, L.rows);
  }
  sc.lanes = lanes.data();
  sc.nlanes = static_cast<int>(lanes.size());
  try {
    sc.CopyTokens(stream_, tokens.data(), rows);
    hipk::EmbedQ8(stream_, token_embd_, sc.tokens, rows, sc.streams);
    sc.hc_read_ready = false;
    for (int il = 0; il < static_cast<int>(blocks_.size()); ++il)
      Block(*lanes[0].s, sc, il, rows, 0);
    hipk::HcRead(stream_, sc.streams, rows, hc_head_read_, output_norm_, sc.xh,
                 nullptr, nullptr, nullptr, config_.rms_eps);
    Head(sc, sc.xh, logits, rows, sc.screen);
  } catch (...) {
    sc.lanes = nullptr;
    sc.nlanes = 0;
    throw;
  }
  sc.lanes = nullptr;
  sc.nlanes = 0;
}

void Engine::LaneFollow(const Lane& L, int keep) {
  using C = Config;
  // MtpFollow of the lane's rows: row j of the lane's xh_all is h_last for
  // j = 0, else the head read of lane row j - 1.
  Session& s = *L.s;
  Scratch& sc = *decode_scratch_;
  const std::size_t pos0 = L.pos0;
  const std::size_t end = pos0 + static_cast<std::size_t>(keep) - 1;
  const std::size_t first = std::max(s.mtp_rows_, pos0 == 0 ? 0 : pos0 - 1);
  const float* xh = sc.xh + static_cast<std::size_t>(L.row0) * C::kEmbd;
  if (first < end) {
    const int j0 = static_cast<int>(first + 1 - pos0);
    const float* h =
        j0 > 0 ? xh + static_cast<std::size_t>(j0 - 1) * C::kEmbd : lane_h_;
    if (j0 == 0) {
      Check(hipMemcpyAsync(lane_h_, s.h_last_, C::kEmbd * sizeof(float),
                           hipMemcpyDeviceToDevice, stream_),
            "lane h_last");
      if (keep > 1)
        Check(hipMemcpyAsync(
                  lane_h_ + C::kEmbd, xh,
                  static_cast<std::size_t>(keep - 1) * C::kEmbd * sizeof(float),
                  hipMemcpyDeviceToDevice, stream_),
              "lane hidden");
    }
    MtpRows(s, sc, sc.tokens + L.row0 + j0, h, keep - j0, first, nullptr, true);
  }
  s.mtp_rows_ = std::max(s.mtp_rows_, end);
  Check(hipMemcpyAsync(
            s.h_last_, xh + static_cast<std::size_t>(keep - 1) * C::kEmbd,
            C::kEmbd * sizeof(float), hipMemcpyDeviceToDevice, stream_),
        "h_last");
}

void Engine::DecodeBatch(std::span<Session* const> sessions,
                         std::span<const std::int32_t> tokens) {
  using C = Config;
  const int rows = static_cast<int>(sessions.size());
  if (rows < 1 || rows > kMaxDecodeBatch || tokens.size() != sessions.size())
    throw std::logic_error("nemochonk: decode batch size");
  std::vector<Lane> lanes;
  for (int r = 0; r < rows; ++r)
    lanes.push_back({sessions[r], r, 1, sessions[r]->pos_, nullptr});
  LanesPass(lanes, tokens, batch_logits_);
  for (const Lane& L : lanes) {
    Check(hipMemcpyAsync(
              L.s->logits_,
              batch_logits_ + static_cast<std::size_t>(L.row0) * C::kVocab,
              C::kVocab * sizeof(float), hipMemcpyDeviceToDevice, stream_),
          "batch logits");
    L.s->logits_screened_ = false;
    // As after a one-row Decode (MtpFollow with keep 1).
    if (mtp_loaded_)
      LaneFollow(L, 1);
    L.s->pos_ = L.pos0 + 1;
  }
}

void Engine::VerifyBatch(std::span<Session* const> sessions,
                         std::span<const std::span<const std::int32_t>> tokens,
                         float* logits_out, std::optional<float> screen) {
  const int n = static_cast<int>(sessions.size());
  if (n < 1 || n > kMaxVerifyBatch || tokens.size() != sessions.size())
    throw std::logic_error("nemochonk: verify batch size");
  if (!verify_lanes_.empty() || verify_session_ != nullptr)
    throw std::logic_error("nemochonk: VerifyBatch before the last Accept");
  if (batch_snap_ == nullptr)
    batch_snap_ = Alloc<float>(
        static_cast<std::size_t>(kMaxVerifyBatch - 1) * LaneSnapFloats(),
        "batch verify snapshots");
  std::vector<Lane> lanes;
  std::vector<std::int32_t> all;
  int row0 = 0;
  for (int l = 0; l < n; ++l) {
    const int rows = static_cast<int>(tokens[l].size());
    if (rows < 1 || rows > kMaxVerifyRows)
      throw std::logic_error("nemochonk: verify rows out of range");
    float* snap = l == 0 ? snap_
                         : batch_snap_ + static_cast<std::size_t>(l - 1) *
                                             LaneSnapFloats();
    lanes.push_back({sessions[l], row0, rows, sessions[l]->pos_, snap});
    all.insert(all.end(), tokens[l].begin(), tokens[l].end());
    row0 += rows;
  }
  Scratch& sc = *decode_scratch_;
  sc.screen = screen;
  const auto vb_t0 = std::chrono::steady_clock::now();
  try {
    LanesPass(lanes, all, logits_out);
  } catch (...) {
    sc.screen.reset();
    throw;
  }
  sc.screen.reset();
  const double vb_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - vb_t0)
          .count();
  verify_costs_.ObserveVerifyMs(all.size(), vb_ms, JointVerifyMs(all.size()));
  verify_lanes_ = std::move(lanes);
}

void Engine::AbandonVerify() noexcept {
  verify_lanes_.clear();
  verify_session_ = nullptr;
}

void Engine::Verify(Session& s, std::span<const std::int32_t> tokens,
                    float* logits_out, std::optional<float> screen) {
  const int rows = static_cast<int>(tokens.size());
  if (rows < 1 || rows > kMaxVerifyRows)
    throw std::logic_error("nemochonk: verify rows out of range");
  if (!verify_lanes_.empty() || verify_session_ != nullptr)
    throw std::logic_error("nemochonk: Verify before the last Accept");
  Scratch& sc = *decode_scratch_;
  verify_pos0_ = s.pos_;
  verify_rows_ = rows;
  verify_session_ = &s;
  sc.snap = snap_ != nullptr;
  sc.screen = screen;
  try {
    Pass(s, sc, tokens.data(), rows, rows, logits_out, nullptr, false);
  } catch (...) {
    sc.snap = false;
    sc.screen.reset();
    verify_session_ = nullptr;
    throw;
  }
  sc.snap = false;
  sc.screen.reset();
}

void Engine::SetFrontierLogits(Session& s, const float* row, bool screened) {
  Check(hipMemcpyAsync(s.logits_, row, Config::kVocab * sizeof(float),
                       hipMemcpyDeviceToDevice, stream_),
        "frontier logits");
  s.logits_screened_ = screened && screen_head_.qs != nullptr;
}

void Engine::FullLogits(Session& s) {
  if (!s.logits_screened_)
    return;
  // A screened row's head input is the frontier's trunk hidden (h_last).
  hipk::GemvQ8(stream_, output_, s.h_last_, Config::kEmbd, s.logits_,
               Config::kVocab, 1, hipk::Epilogue::kStore);
  s.logits_screened_ = false;
}

void Engine::Accept(Session& s, int keep) {
  const auto lane = std::find_if(verify_lanes_.begin(), verify_lanes_.end(),
                                 [&](const Lane& L) { return L.s == &s; });
  if (lane != verify_lanes_.end()) {
    const Lane L = *lane;
    verify_lanes_.erase(lane);
    if (keep < 1 || keep > L.rows)
      throw std::logic_error("nemochonk: Accept keep out of range");
    if (keep < L.rows)
      Rollback(s, L.snap, keep);
    s.pos_ = L.pos0 + static_cast<std::size_t>(keep);
    if (s.history_.size() > s.pos_)
      s.history_.resize(s.pos_);
    if (mtp_loaded_)
      LaneFollow(L, keep);
    return;
  }
  if (verify_session_ != &s || keep < 1 || keep > verify_rows_)
    throw std::logic_error("nemochonk: Accept without its Verify");
  verify_session_ = nullptr;
  if (keep < verify_rows_)
    Rollback(s, snap_, keep);
  s.pos_ = verify_pos0_ + static_cast<std::size_t>(keep);
  if (s.history_.size() > s.pos_)
    s.history_.resize(s.pos_);
  if (mtp_loaded_)
    MtpFollow(s, *decode_scratch_, verify_pos0_, keep);
}

void Engine::Rollback(Session& s, const float* snap, int keep) {
  // Every GDP block's state and conv history back to row keep - 1, in one
  // launch.
  static_assert(kGdpStateFloats % 4 == 0 && kGdpConvFloats % 4 == 0);
  const std::size_t k = static_cast<std::size_t>(keep - 1);
  hipk::CopyList list;
  for (std::size_t il = 0; il < blocks_.size(); ++il) {
    if (gdp_ordinal_[il] < 0)
      continue;
    if (list.n + 2 > hipk::CopyList::kMax)
      throw std::logic_error("nemochonk: rollback copy list full");
    const float* base = snap + static_cast<std::size_t>(gdp_ordinal_[il]) *
                                   (kMaxVerifyRows - 1) * kGdpSnapFloats;
    list.src[list.n] = base + k * kGdpStateFloats;
    list.dst[list.n] = s.gdp[il].state;
    list.floats[list.n++] = kGdpStateFloats;
    list.src[list.n] =
        base + (kMaxVerifyRows - 1) * kGdpStateFloats + k * kGdpConvFloats;
    list.dst[list.n] = s.gdp[il].conv;
    list.floats[list.n++] = kGdpConvFloats;
  }
  hipk::CopyRegions(stream_, list);
}

std::size_t Engine::LaneSnapFloats() const {
  return static_cast<std::size_t>(kMaxVerifyRows - 1) *
         static_cast<std::size_t>(gdp_blocks_) * kGdpSnapFloats;
}

void Engine::PrefillRows(Session& s, std::span<const std::int32_t> tokens,
                         float* logits_dev) {
  const int rows = static_cast<int>(tokens.size());
  if (rows > kPassRows || PrefillPassRows(static_cast<std::size_t>(rows)) <
                              static_cast<std::size_t>(rows))
    throw std::runtime_error("nemochonk: pass too wide");
  Pass(s, PrefillScratch(rows), tokens.data(), rows, rows, logits_dev, nullptr,
       true);
  Check(hipStreamSynchronize(stream_), "prefill");
}

void Engine::MtpDraft(Session& s, std::int32_t token, int step) {
  using C = Config;
  if (!mtp_loaded_)
    throw std::logic_error("nemochonk: no MTP head loaded");
  if (step < 0 || step >= kMaxVerifyRows || s.pos_ == 0)
    throw std::logic_error("nemochonk: MTP draft step out of range");
  Scratch& sc = *decode_scratch_;
  const std::size_t mpos = s.pos_ - 1 + static_cast<std::size_t>(step);
  if (mpos >= max_context_)
    throw std::runtime_error("nemochonk: context full");
  if (step == 0 && s.mtp_rows_ != s.pos_ - 1)
    throw std::logic_error("nemochonk: MTP rows behind the session");
  sc.CopyTokens(stream_, &token, 1);
  const float* h =
      step == 0 ? s.h_last_
                : mtp_hidden_ + static_cast<std::size_t>(step - 1) * C::kEmbd;
  float* hid = mtp_hidden_ + static_cast<std::size_t>(step) * C::kEmbd;
  MtpRows(s, sc, sc.tokens, h, 1, mpos, hid);
  if (step == 0)
    s.mtp_rows_ = s.pos_;
  hipk::SignScoresChunkTop(stream_, sign_head_, hid, C::kEmbd, 1,
                           kShortlist / hipk::ChunkCount(C::kVocab), sl_ids_);
  hipk::GatherGemvQ8(stream_, output_, sl_ids_, kShortlist, hid, C::kEmbd, 1,
                     sl_logits_);
}

Engine::DraftPick Engine::MtpDraftGreedy(Session& s, std::int32_t token,
                                         int step) {
  MtpDraft(s, token, step);
  hipk::ShortlistPick(stream_, sl_logits_, sl_ids_, kShortlist, 1, pick_ids_,
                      pick_prob_);
  DraftPick p{};
  Check(hipMemcpyAsync(&p.token, pick_ids_, sizeof(p.token),
                       hipMemcpyDeviceToHost, stream_),
        "draft pick");
  Check(hipMemcpyAsync(&p.prob, pick_prob_, sizeof(p.prob),
                       hipMemcpyDeviceToHost, stream_),
        "draft pick");
  Check(hipStreamSynchronize(stream_), "draft pick");
  return p;
}

void Engine::MtpDraftTop(Session& s, std::int32_t token, int step, int k,
                         std::int32_t* ids, float* logits) {
  if (k < 1 || k > kMaxDraftTop)
    throw std::logic_error("nemochonk: draft top count out of range");
  MtpDraft(s, token, step);
  // Positions in the shortlist (ascending ids within each chunk; ties: the
  // lower position), then their ids.
  hipk::TopRow(stream_, sl_logits_, kShortlist, k, top_ids_, top_vals_);
  hipk::MapIds(stream_, sl_ids_, top_ids_, k);
  Check(hipMemcpyAsync(ids, top_ids_, k * sizeof(std::int32_t),
                       hipMemcpyDeviceToHost, stream_),
        "draft top");
  Check(hipMemcpyAsync(logits, top_vals_, k * sizeof(float),
                       hipMemcpyDeviceToHost, stream_),
        "draft top");
  Check(hipStreamSynchronize(stream_), "draft top");
}

void Engine::MtpDraftLanes(std::span<DraftLane* const> lanes, int step, int k) {
  using C = Config;
  const int n = static_cast<int>(lanes.size());
  if (!mtp_loaded_)
    throw std::logic_error("nemochonk: no MTP head loaded");
  if (n < 1 || n > kMaxVerifyBatch || step < 0 || step >= kMaxVerifyRows ||
      k < 1 || k > kMaxDraftTop)
    throw std::logic_error("nemochonk: joint draft out of range");
  Scratch& sc = *decode_scratch_;
  std::array<std::int32_t, kMaxVerifyBatch> tokens{};
  std::array<Lane, kMaxVerifyBatch> rows{};
  for (int r = 0; r < n; ++r) {
    const DraftLane& L = *lanes[r];
    Session& s = *L.s;
    if (s.pos_ == 0 || (step == 0 && s.mtp_rows_ != s.pos_ - 1))
      throw std::logic_error("nemochonk: MTP rows behind the session");
    const std::size_t mpos = s.pos_ - 1 + static_cast<std::size_t>(step);
    if (mpos >= max_context_)
      throw std::runtime_error("nemochonk: context full");
    for (int q = 0; q < r; ++q)
      if (rows[q].s == &s)
        throw std::logic_error("nemochonk: a session twice in one batch");
    tokens[r] = L.token;
    rows[r] = {&s, r, 1, mpos, nullptr};
  }
  sc.CopyTokens(stream_, tokens.data(), n);
  hipk::CopyList hidden;
  for (int r = 0; r < n; ++r) {
    hidden.src[r] =
        step == 0
            ? lanes[r]->s->h_last_
            : joint_out_ + static_cast<std::size_t>(lanes[r]->row) * C::kEmbd;
    hidden.dst[r] = joint_in_ + static_cast<std::size_t>(r) * C::kEmbd;
    hidden.floats[r] = C::kEmbd;
  }
  hidden.n = n;
  hipk::CopyRegions(stream_, hidden);
  sc.lanes = rows.data();
  sc.nlanes = n;
  try {
    MtpRows(*rows[0].s, sc, sc.tokens, joint_in_, n, rows[0].pos0, joint_out_);
  } catch (...) {
    sc.lanes = nullptr;
    sc.nlanes = 0;
    throw;
  }
  sc.lanes = nullptr;
  sc.nlanes = 0;
  hipk::SignScoresChunkTop(stream_, sign_head_, joint_out_, C::kEmbd, n,
                           kShortlist / hipk::ChunkCount(C::kVocab), sl_ids_);
  hipk::GatherGemvQ8(stream_, output_, sl_ids_, kShortlist, joint_out_,
                     C::kEmbd, n, sl_logits_);
  hipk::ShortlistPick(stream_, sl_logits_, sl_ids_, kShortlist, n, pick_ids_,
                      pick_prob_);
  bool any_top = false;
  for (int r = 0; r < n; ++r) {
    DraftLane& L = *lanes[r];
    if (step == 0)
      L.s->mtp_rows_ = L.s->pos_;
    L.row = r;
    if (!L.top)
      continue;
    const auto at = static_cast<std::size_t>(r);
    std::int32_t* top = top_ids_ + at * kMaxDraftTop;
    hipk::TopRow(stream_, sl_logits_ + at * kShortlist, kShortlist, k, top,
                 top_vals_ + at * kMaxDraftTop);
    hipk::MapIds(stream_, sl_ids_ + at * kShortlist, top, k);
    any_top = true;
  }
  std::array<std::int32_t, kMaxVerifyBatch> picks{};
  std::array<float, kMaxVerifyBatch> probs{};
  std::array<std::int32_t, kMaxVerifyBatch * kMaxDraftTop> top{};
  std::array<float, kMaxVerifyBatch * kMaxDraftTop> vals{};
  const auto fetch = [&](void* dst, const void* src, std::size_t bytes) {
    Check(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream_),
          "joint draft");
  };
  const auto count = static_cast<std::size_t>(n);
  fetch(picks.data(), pick_ids_, count * sizeof(std::int32_t));
  fetch(probs.data(), pick_prob_, count * sizeof(float));
  if (any_top) {
    fetch(top.data(), top_ids_, count * kMaxDraftTop * sizeof(std::int32_t));
    fetch(vals.data(), top_vals_, count * kMaxDraftTop * sizeof(float));
  }
  Check(hipStreamSynchronize(stream_), "joint draft");
  for (int r = 0; r < n; ++r) {
    DraftLane& L = *lanes[r];
    if (!L.top) {
      L.pick = {picks[r], probs[r]};
      continue;
    }
    const auto at = static_cast<std::ptrdiff_t>(r) * kMaxDraftTop;
    std::copy_n(top.begin() + at, k, L.ids.begin());
    std::copy_n(vals.begin() + at, k, L.logits.begin());
  }
}

void Engine::ArgmaxHost(const float* logits, int rows, std::int32_t* ids) {
  if (rows < 1 || rows > kMaxBatchRows)
    throw std::logic_error("nemochonk: argmax rows out of range");
  hipk::ArgmaxRows(stream_, logits, Config::kVocab, Config::kVocab, rows,
                   pick_ids_);
  Check(hipMemcpyAsync(ids, pick_ids_, rows * sizeof(std::int32_t),
                       hipMemcpyDeviceToHost, stream_),
        "argmax");
  Check(hipStreamSynchronize(stream_), "argmax");
}

void Engine::Argmax(const float* logits, int rows, std::int32_t* ids_dev) {
  hipk::ArgmaxRows(stream_, logits, Config::kVocab, Config::kVocab, rows,
                   ids_dev);
}

}  // namespace mbufo::models::nemochonk
