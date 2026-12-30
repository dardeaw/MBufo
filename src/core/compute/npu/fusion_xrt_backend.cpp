#if defined(MBUFO_ENABLE_NPU) && defined(MBUFO_NPU_MIKE_XRT)

#include "src/core/compute/npu/fusion_xrt_backend.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "src/core/compute/gemm/gemm.hpp"
#include "src/core/compute/idle_wait.hpp"
#include "src/core/compute/npu/fusion_expert_offload.hpp"
#include "src/core/compute/npu/mike/xrt_backend.hpp"

namespace mbufo::core::npu {
namespace fusion_kernels {
void LaunchScatterBf16ToF32(const std::uint16_t* src, std::uint32_t rows,
                            std::uint32_t total_n, float* const* dsts,
                            const std::uint32_t* col_offs,
                            const std::uint32_t* col_lens, std::uint32_t count,
                            hipStream_t stream, const float* row_scales,
                            const float* col_scales);
void LaunchQuantizeF16ToI8PerRow(const void* src_f16, std::int8_t* dst,
                                 float* row_scales, std::uint32_t rows,
                                 std::uint32_t cols, hipStream_t stream);
}  // namespace fusion_kernels

namespace {

constexpr std::uint32_t kTileK = 256;
constexpr std::uint32_t kTileN = 64;
constexpr std::uint32_t kCtK = 128;
constexpr int kPoolSlots = 2;
constexpr int kMaxMembers = 4;

// ---- Host packing helpers (matches iron/operators/flm/packing.py) ----

std::vector<char> ReadBinaryFile(const std::filesystem::path& p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f)
    return {};
  const auto sz = static_cast<std::size_t>(f.tellg());
  f.seekg(0);
  std::vector<char> buf(sz);
  f.read(buf.data(), static_cast<std::streamsize>(sz));
  return buf;
}

inline float ReadBf16Host(std::uint16_t b) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

bool DequantMatrixToF32(const void* src, GgmlType type, std::uint32_t rows_n,
                        std::uint32_t cols_k, std::vector<float>* dst,
                        std::string* error_msg) {
  const std::size_t total = static_cast<std::size_t>(rows_n) * cols_k;
  dst->resize(total);
  switch (type) {
    case GgmlType::kF32:
      std::memcpy(dst->data(), src, total * sizeof(float));
      return true;
    case GgmlType::kF16: {
      const auto* p = static_cast<const __half*>(src);
      for (std::size_t i = 0; i < total; ++i) {
        (*dst)[i] = __half2float(p[i]);
      }
      return true;
    }
    case GgmlType::kBF16: {
      const auto* p = static_cast<const std::uint16_t*>(src);
      for (std::size_t i = 0; i < total; ++i) {
        (*dst)[i] = ReadBf16Host(p[i]);
      }
      return true;
    }
    case GgmlType::kQ8_0: {
      if ((cols_k % 32u) != 0u) {
        if (error_msg)
          *error_msg = "fusion-xrt: Q8_0 K must be multiple of 32";
        return false;
      }
      const std::size_t blocks_per_row = cols_k / 32u;
      const auto* base = static_cast<const std::uint8_t*>(src);
      for (std::size_t r = 0; r < rows_n; ++r) {
        float* out_row = dst->data() + r * cols_k;
        const std::uint8_t* row_src = base + r * blocks_per_row * 34u;
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
          const std::uint8_t* blk = row_src + b * 34u;
          __half sh;
          std::memcpy(&sh, blk, sizeof(sh));
          const float scale = __half2float(sh);
          const auto* q = reinterpret_cast<const std::int8_t*>(blk + 2);
          for (int i = 0; i < 32; ++i) {
            out_row[b * 32u + i] = scale * static_cast<float>(q[i]);
          }
        }
      }
      return true;
    }
    default:
      if (error_msg) {
        *error_msg = "fusion-xrt: unsupported weight type for packing: " +
                     std::to_string(static_cast<int>(type));
      }
      return false;
  }
}

// Packs row-major W[N, K] into flm_i8 consumption order:
// axes (cb, kb, kslice, tb, i, s_in, t_in) with per-output-row absmax/127
// scale.
void PackMemberWnkToI8(const float* w_nk, std::uint32_t n_cols,
                       std::uint32_t k_dim, std::int8_t* out,
                       float* out_scales) noexcept {
  std::vector<std::int8_t> q_nk(static_cast<std::size_t>(n_cols) * k_dim);
  for (std::uint32_t n = 0; n < n_cols; ++n) {
    const float* row = w_nk + static_cast<std::size_t>(n) * k_dim;
    float absmax = 0.0f;
    for (std::uint32_t k = 0; k < k_dim; ++k) {
      const float a = std::fabs(row[k]);
      if (a > absmax)
        absmax = a;
    }
    const float scale = absmax > 0.0f ? (absmax / 127.0f) : 1.0f;
    const float inv = absmax > 0.0f ? (127.0f / absmax) : 0.0f;
    out_scales[n] = scale;
    std::int8_t* qrow = q_nk.data() + static_cast<std::size_t>(n) * k_dim;
    for (std::uint32_t k = 0; k < k_dim; ++k) {
      const int q =
          std::clamp<int>(static_cast<int>(std::rint(row[k] * inv)), -127, 127);
      qrow[k] = static_cast<std::int8_t>(q);
    }
  }
  const std::uint32_t n_blocks = n_cols / kTileN;
  const std::uint32_t k_blocks = k_dim / kTileK;
  std::size_t off = 0;
  for (std::uint32_t cb = 0; cb < n_blocks; ++cb) {
    for (std::uint32_t kb = 0; kb < k_blocks; ++kb) {
      for (std::uint32_t kslice = 0; kslice < 2u; ++kslice) {
        const std::uint32_t k_sbase = kb * kTileK + kslice * kCtK;
        for (std::uint32_t tb = 0; tb < 8u; ++tb) {
          const std::uint32_t n_base = cb * kTileN + tb * 8u;
          for (std::uint32_t i = 0; i < 16u; ++i) {
            const std::uint32_t k_base = k_sbase + i * 8u;
            for (std::uint32_t s = 0; s < 8u; ++s) {
              for (std::uint32_t t = 0; t < 8u; ++t) {
                out[off++] = q_nk[static_cast<std::size_t>(n_base + t) * k_dim +
                                  (k_base + s)];
              }
            }
          }
        }
      }
    }
  }
}

struct PinnedBo {
  void* host{nullptr};
  void* dev{nullptr};
  void* xrt_bo{nullptr};
  std::size_t bytes{0};
  bool imported{false};
};

struct GroupRuntime {
  FusionGroupDesc desc;
  void* inst_bo{nullptr};
  std::uint32_t inst_words{0};
  std::size_t a_bytes{0};
  std::size_t b_bytes{0};
  std::size_t c_bytes{0};
  std::vector<void*> weight_bos;     // indexed by physical layer
  std::vector<float*> w_scales_dev;  // per-col scales on device
  PinnedBo a_pool[kPoolSlots];
  PinnedBo c_pool[kPoolSlots];
  float* x_scales_dev[kPoolSlots]{nullptr, nullptr};  // per-row scales
  bool slot_busy[kPoolSlots]{false, false};  // submitted, not yet drained
  std::uint64_t slot_used[kPoolSlots]{0, 0};
};

struct Job {
  std::uint64_t id{0};
  std::uint32_t group_id{0};
  std::uint32_t layer{0};
  std::uint32_t batch{0};
  int slot{0};
  hipEvent_t input_ready{nullptr};
  hipStream_t caller_stream{nullptr};
  std::vector<float*> outs;
  bool done{false};
  bool ok{false};
  std::function<bool(std::string*)> task;  // expert offload phase
  std::string error;
};

class Xrt3BoFusionBackend final : public core::engine::IFusionPrefillBackend {
public:
  Xrt3BoFusionBackend() = default;
  ~Xrt3BoFusionBackend() override { Shutdown(); }

  Xrt3BoFusionBackend(const Xrt3BoFusionBackend&) = delete;
  Xrt3BoFusionBackend& operator=(const Xrt3BoFusionBackend&) = delete;

  bool Init(const std::string& kernel_family,
            std::span<const FusionGroupDesc> groups, std::string* error_msg) {
    (void)kernel_family;
    if (groups.empty()) {
      if (error_msg)
        *error_msg = "fusion-xrt: no groups provided";
      return false;
    }
    const std::filesystem::path dir(DefaultFusionKernelsDir());
    const std::string stem = "flm_i8_bf16";
    kernel_dir_ = dir.string();
    const std::filesystem::path xclbin_path = dir / (stem + ".xclbin");
    if (!std::filesystem::exists(xclbin_path)) {
      if (error_msg) {
        *error_msg = "fusion-xrt: missing xclbin: " + xclbin_path.string();
      }
      return false;
    }

    // Validate all group instruction binaries before opening device.
    std::vector<std::vector<char>> inst_bins(groups.size());
    for (std::size_t gi = 0; gi < groups.size(); ++gi) {
      const auto& g = groups[gi];
      if (!g.shape.packed_3bo) {
        if (error_msg) {
          *error_msg = "fusion-xrt: group '" + g.shape.name +
                       "' requires packed_3bo=true";
        }
        return false;
      }
      if (g.shape.k % kTileK != 0 || g.shape.total_n % kTileN != 0) {
        if (error_msg) {
          *error_msg = "fusion-xrt: group '" + g.shape.name +
                       "' dims must align to K=256, N=64";
        }
        return false;
      }
      if (g.members.empty() || g.members.size() > kMaxMembers) {
        if (error_msg) {
          *error_msg = "fusion-xrt: group '" + g.shape.name +
                       "' member count must be in [1, 4]";
        }
        return false;
      }
      std::uint32_t sum_n = 0;
      for (const auto& m : g.members) {
        if (m.out_cols == 0 || (m.out_cols % kTileN) != 0) {
          if (error_msg) {
            *error_msg = "fusion-xrt: group '" + g.shape.name +
                         "' member out_cols must be positive multiple of 64";
          }
          return false;
        }
        sum_n += m.out_cols;
      }
      if (sum_n != g.shape.total_n) {
        if (error_msg) {
          *error_msg = "fusion-xrt: group '" + g.shape.name +
                       "' member out_cols sum mismatch";
        }
        return false;
      }
      const std::string bin_name = stem + "_M" +
                                   std::to_string(g.shape.tokens) + "_K" +
                                   std::to_string(g.shape.k) + "_N" +
                                   std::to_string(g.shape.total_n) + ".bin";
      const std::filesystem::path bin_path = dir / bin_name;
      inst_bins[gi] = ReadBinaryFile(bin_path);
      if (inst_bins[gi].empty() || (inst_bins[gi].size() % 4u) != 0u) {
        if (error_msg) {
          *error_msg =
              "fusion-xrt: missing or invalid inst bin: " + bin_path.string();
        }
        return false;
      }
    }

    api_ = gufo_npu_xrt();
    if (api_ == nullptr || api_->version != GUFO_NPU_XRT_VERSION) {
      if (error_msg)
        *error_msg = "fusion-xrt: incompatible gufo_npu_xrt ABI";
      return false;
    }
    if (const char* e = api_->device_open(0, &device_)) {
      if (error_msg)
        *error_msg = std::string("fusion-xrt: device_open: ") + e;
      return false;
    }
    const char* kname = nullptr;
    if (const char* e = api_->program_load(
            device_, xclbin_path.string().c_str(), "", &program_, &kname)) {
      if (error_msg)
        *error_msg = std::string("fusion-xrt: program_load: ") + e;
      return false;
    }

    groups_.resize(groups.size());
    for (std::size_t gi = 0; gi < groups.size(); ++gi) {
      auto& gr = groups_[gi];
      gr.desc = groups[gi];
      gr.a_bytes =
          static_cast<std::size_t>(gr.desc.shape.tokens) * gr.desc.shape.k;
      gr.b_bytes =
          static_cast<std::size_t>(gr.desc.shape.k) * gr.desc.shape.total_n;
      gr.c_bytes = static_cast<std::size_t>(gr.desc.shape.tokens) *
                   gr.desc.shape.total_n * sizeof(std::uint16_t);
      gr.w_scales_dev.assign(gr.desc.shape.layers, nullptr);
      gr.weight_bos.assign(gr.desc.shape.layers, nullptr);

      std::byte* inst_map = nullptr;
      if (const char* e = api_->buffer_allocate(program_, inst_bins[gi].size(),
                                                1, 1, &gr.inst_bo, &inst_map)) {
        if (error_msg)
          *error_msg = std::string("fusion-xrt: inst alloc: ") + e;
        return false;
      }
      std::memcpy(inst_map, inst_bins[gi].data(), inst_bins[gi].size());
      if (const char* e =
              api_->buffer_sync(gr.inst_bo, 1, inst_bins[gi].size(), 0)) {
        if (error_msg)
          *error_msg = std::string("fusion-xrt: inst sync: ") + e;
        return false;
      }
      gr.inst_words = static_cast<std::uint32_t>(inst_bins[gi].size() / 4u);
      resident_bytes_ += inst_bins[gi].size();

      for (int s = 0; s < kPoolSlots; ++s) {
        if (!AllocPinnedBo(&gr.a_pool[s], gr.a_bytes, 3, error_msg) ||
            !AllocPinnedBo(&gr.c_pool[s], gr.c_bytes, 3, error_msg)) {
          return false;
        }
        if (hipMalloc(&gr.x_scales_dev[s],
                      gr.desc.shape.tokens * sizeof(float)) != hipSuccess) {
          if (error_msg)
            *error_msg = "fusion-xrt: hipMalloc x_scales failed";
          return false;
        }
        resident_bytes_ += gr.desc.shape.tokens * sizeof(float);
        resident_bytes_ += gr.a_bytes + gr.c_bytes;
      }
    }

    for (auto& worker : workers_)
      worker = std::thread([this] { WorkerLoop(); });
    if (const char* p = std::getenv("MBUFO_FUSION_PROFILE");
        p != nullptr && p[0] == '1') {
      profile_ = true;
    }
    std::fprintf(stderr,
                 "[fusion-xrt] initialized %zu group(s), kernel=%s, "
                 "staging=%.1f MiB, profile=%d, dir=%s\n",
                 groups_.size(), kname ? kname : "?",
                 static_cast<double>(resident_bytes_) / (1024.0 * 1024.0),
                 profile_ ? 1 : 0, dir.string().c_str());
    return true;
  }

  std::string_view Name() const noexcept override { return "xrt-3bo"; }

  std::uint64_t ResidentBytes() const noexcept override {
    return resident_bytes_ +
           (experts_ != nullptr ? experts_->ResidentBytes() : 0U);
  }

  core::engine::IFusionExpertOffload* ExpertOffload() noexcept override {
    return experts_.get();
  }

  bool EnableExperts(ExpertOffloadDesc desc, std::string* error) {
    experts_ = CreateXrtExpertOffload(
        api_, program_, kernel_dir_, std::move(desc),
        [this](std::function<bool(std::string*)> task, hipStream_t stream,
               core::engine::FusionTicket* ticket, std::string* err) {
          return SubmitTask(std::move(task), stream, ticket, err);
        },
        error);
    return experts_ != nullptr;
  }

  bool PackGroup(std::uint32_t group_id, std::uint32_t layer,
                 std::span<const void* const> weights,
                 std::string* error) override {
    if (group_id >= groups_.size()) {
      if (error)
        *error = "fusion-xrt: PackGroup invalid group_id";
      return false;
    }
    auto& gr = groups_[group_id];
    if (layer >= gr.weight_bos.size()) {
      if (error)
        *error = "fusion-xrt: PackGroup invalid layer";
      return false;
    }
    if (weights.size() != gr.desc.members.size()) {
      if (error)
        *error = "fusion-xrt: PackGroup member count mismatch";
      return false;
    }
    if (gr.weight_bos[layer] != nullptr)
      return true;

    void* w_bo = nullptr;
    std::byte* w_map = nullptr;
    if (const char* e =
            api_->buffer_allocate(program_, gr.b_bytes, 3, 0, &w_bo, &w_map)) {
      if (error)
        *error = std::string("fusion-xrt: weight alloc: ") + e;
      return false;
    }
    const auto cleanup_w = [&] { api_->buffer_close(w_bo); };
    std::size_t byte_off = 0;
    std::size_t col_off = 0;
    std::vector<float> tmp;
    std::vector<float> all_scales(gr.desc.shape.total_n);
    for (std::size_t mi = 0; mi < gr.desc.members.size(); ++mi) {
      const auto& md = gr.desc.members[mi];
      if (weights[mi] == nullptr) {
        cleanup_w();
        if (error)
          *error = "fusion-xrt: PackGroup null weight pointer";
        return false;
      }
      if (!DequantMatrixToF32(weights[mi], md.type, md.out_cols,
                              gr.desc.shape.k, &tmp, error)) {
        cleanup_w();
        return false;
      }
      PackMemberWnkToI8(tmp.data(), md.out_cols, gr.desc.shape.k,
                        reinterpret_cast<std::int8_t*>(w_map) + byte_off,
                        all_scales.data() + col_off);
      byte_off += static_cast<std::size_t>(md.out_cols) * gr.desc.shape.k;
      col_off += md.out_cols;
    }
    float* d_sc = nullptr;
    const std::size_t sb = all_scales.size() * sizeof(float);
    if (hipMalloc(&d_sc, sb) != hipSuccess ||
        hipMemcpy(d_sc, all_scales.data(), sb, hipMemcpyHostToDevice) !=
            hipSuccess) {
      if (d_sc)
        (void)hipFree(d_sc);
      cleanup_w();
      if (error)
        *error = "fusion-xrt: w_scales upload failed";
      return false;
    }
    gr.w_scales_dev[layer] = d_sc;
    if (const char* e = api_->buffer_sync(w_bo, 1, gr.b_bytes, 0)) {
      cleanup_w();
      if (error)
        *error = std::string("fusion-xrt: weight sync: ") + e;
      return false;
    }
    gr.weight_bos[layer] = w_bo;
    resident_bytes_ += sb + gr.b_bytes;
    return true;
  }

  bool ShareGroup(std::uint32_t group_id, std::uint32_t layer,
                  std::uint32_t from_group, std::uint32_t first_member,
                  std::string* error) override {
    const auto fail = [&](const char* what) {
      if (error)
        *error = std::string("fusion-xrt: ShareGroup ") + what;
      return false;
    };
    // Groups close from the last to the first, so a view goes before its owner.
    if (group_id >= groups_.size() || from_group >= group_id)
      return fail("invalid group");
    auto& to = groups_[group_id];
    const auto& from = groups_[from_group];
    if (layer >= to.weight_bos.size() || layer >= from.weight_bos.size() ||
        from.weight_bos[layer] == nullptr || to.weight_bos[layer] != nullptr)
      return fail("invalid layer");
    const auto& own = to.desc.members;
    const auto& packed = from.desc.members;
    if (first_member + own.size() > packed.size() ||
        to.desc.shape.k != from.desc.shape.k)
      return fail("member mismatch");
    std::size_t col = 0;
    for (std::uint32_t m = 0; m < first_member; ++m)
      col += packed[m].out_cols;
    for (std::size_t m = 0; m < own.size(); ++m) {
      if (own[m].out_cols != packed[first_member + m].out_cols)
        return fail("member mismatch");
    }
    float* scales = nullptr;
    const std::size_t bytes = to.desc.shape.total_n * sizeof(float);
    if (hipMalloc(&scales, bytes) != hipSuccess)
      return fail("scales");
    to.w_scales_dev[layer] = scales;
    if (hipMemcpy(scales, from.w_scales_dev[layer] + col, bytes,
                  hipMemcpyDeviceToDevice) != hipSuccess)
      return fail("scales");
    void* view = nullptr;
    if (const char* e = api_->buffer_sub(from.weight_bos[layer], to.b_bytes,
                                         col * to.desc.shape.k, &view))
      return fail(e);
    to.weight_bos[layer] = view;
    resident_bytes_ += bytes;
    return true;
  }

  bool SubmitGroupAsync(std::uint32_t group_id, std::uint32_t layer,
                        const void* x, std::span<float* const> outs,
                        std::uint32_t batch, hipStream_t stream,
                        core::engine::FusionTicket* out_ticket,
                        std::string* error) override {
    if (out_ticket == nullptr) {
      if (error)
        *error = "fusion-xrt: null out_ticket";
      return false;
    }
    *out_ticket = {};
    if (group_id >= groups_.size()) {
      if (error)
        *error = "fusion-xrt: SubmitGroupAsync invalid group_id";
      return false;
    }
    auto& gr = groups_[group_id];
    if (layer >= gr.weight_bos.size() || gr.weight_bos[layer] == nullptr) {
      if (error)
        *error = "fusion-xrt: group weight not packed for layer";
      return false;
    }
    if (batch == 0 || batch > gr.desc.shape.tokens) {
      if (error)
        *error = "fusion-xrt: batch out of range";
      return false;
    }
    if (outs.size() != gr.desc.members.size()) {
      if (error)
        *error = "fusion-xrt: outs count mismatch";
      return false;
    }

    const int slot = StagingSlot(gr);
    const std::size_t valid_elems =
        static_cast<std::size_t>(batch) * gr.desc.shape.k;
    const std::size_t total_elems =
        static_cast<std::size_t>(gr.desc.shape.tokens) * gr.desc.shape.k;
    auto* a_dst = static_cast<std::int8_t*>(gr.a_pool[slot].dev);
    fusion_kernels::LaunchQuantizeF16ToI8PerRow(x, a_dst, gr.x_scales_dev[slot],
                                                batch, gr.desc.shape.k, stream);
    if (valid_elems < total_elems) {
      (void)hipMemsetAsync(a_dst + valid_elems, 0, total_elems - valid_elems,
                           stream);
    }

    hipEvent_t ev = nullptr;
    if (hipEventCreateWithFlags(
            &ev, hipEventDisableTiming | hipEventBlockingSync) != hipSuccess ||
        hipEventRecord(ev, stream) != hipSuccess) {
      if (ev)
        (void)hipEventDestroy(ev);
      if (error)
        *error = "fusion-xrt: hipEventRecord failed";
      return false;
    }

    auto job = std::make_shared<Job>();
    {
      std::lock_guard<std::mutex> lk(mu_);
      job->id = ++next_ticket_id_;
      job->group_id = group_id;
      job->layer = layer;
      job->batch = batch;
      job->slot = slot;
      job->input_ready = ev;
      job->caller_stream = stream;
      job->outs.assign(outs.begin(), outs.end());
      jobs_[job->id] = job;
      queue_.push_back(job);
    }
    cv_work_.notify_one();

    out_ticket->id = job->id;
    out_ticket->group_id = group_id;
    out_ticket->layer = layer;
    return true;
  }

  bool DrainGroup(const core::engine::FusionTicket& ticket,
                  std::string* error) override {
    if (!ticket.valid())
      return true;
    std::shared_ptr<Job> job;
    {
      std::unique_lock<std::mutex> lk(mu_);
      auto it = jobs_.find(ticket.id);
      if (it == jobs_.end()) {
        if (error)
          *error = "fusion-xrt: unknown ticket id";
        return false;
      }
      job = it->second;
      cv_done_.wait(lk, [&] { return job->done; });
      jobs_.erase(it);
    }
    if (!job->ok) {
      if (error)
        *error = job->error;
      return false;
    }

    if (job->task)
      return true;  // the engine consumes expert outputs itself
    ScatterOutputs(*job);
    const std::lock_guard<std::mutex> lk(mu_);
    groups_[job->group_id].slot_busy[job->slot] = false;
    return true;
  }

private:
  // Queues the launches that turn a job's NPU output into the callers' rows.
  void ScatterOutputs(const Job& done) {
    const Job* const job = &done;
    const auto& gr = groups_[job->group_id];
    const auto* c_dev =
        static_cast<const std::uint16_t*>(gr.c_pool[job->slot].dev);
    float* dsts[kMaxMembers]{};
    std::uint32_t col_offs[kMaxMembers]{};
    std::uint32_t col_lens[kMaxMembers]{};
    const std::uint32_t count =
        static_cast<std::uint32_t>(gr.desc.members.size());
    std::uint32_t off = 0;
    for (std::uint32_t i = 0; i < count; ++i) {
      dsts[i] = job->outs[i];
      col_offs[i] = off;
      col_lens[i] = gr.desc.members[i].out_cols;
      off += gr.desc.members[i].out_cols;
    }
    fusion_kernels::LaunchScatterBf16ToF32(
        c_dev, job->batch, gr.desc.shape.total_n, dsts, col_offs, col_lens,
        count, job->caller_stream, gr.x_scales_dev[job->slot],
        gr.w_scales_dev[job->layer]);
  }

  // A drained slot is free again: DrainGroup queued the launches that read it
  // on the stream that will also write it next. Never waits, so a ticket that
  // an error left undrained cannot block later work.
  int StagingSlot(GroupRuntime& gr) {
    const std::lock_guard<std::mutex> lk(mu_);
    int slot = 0;
    for (int s = 1; s < kPoolSlots; ++s) {
      if (gr.slot_busy[s] != gr.slot_busy[slot]
              ? !gr.slot_busy[s]
              : gr.slot_used[s] < gr.slot_used[slot])
        slot = s;
    }
    gr.slot_busy[slot] = true;
    gr.slot_used[slot] = ++slot_clock_;
    return slot;
  }

  // Queues `task` on the NPU worker behind everything `stream` holds so far.
  bool SubmitTask(std::function<bool(std::string*)> task, hipStream_t stream,
                  core::engine::FusionTicket* ticket, std::string* error) {
    hipEvent_t ev = nullptr;
    if (hipEventCreateWithFlags(
            &ev, hipEventDisableTiming | hipEventBlockingSync) != hipSuccess ||
        hipEventRecord(ev, stream) != hipSuccess) {
      if (ev)
        (void)hipEventDestroy(ev);
      if (error)
        *error = "fusion-xrt: hipEventRecord failed";
      return false;
    }
    auto job = std::make_shared<Job>();
    job->task = std::move(task);
    job->input_ready = ev;
    job->caller_stream = stream;
    {
      std::lock_guard<std::mutex> lk(mu_);
      job->id = ++next_ticket_id_;
      jobs_[job->id] = job;
      queue_.push_back(job);
    }
    cv_work_.notify_one();
    ticket->id = job->id;
    return true;
  }

  bool AllocPinnedBo(PinnedBo* out, std::size_t bytes, unsigned arg,
                     std::string* error_msg) {
    out->bytes = bytes;
    if (hipHostMalloc(&out->host, bytes, hipHostMallocMapped) != hipSuccess) {
      if (error_msg)
        *error_msg = "fusion-xrt: hipHostMallocMapped failed";
      return false;
    }
    if (hipHostGetDevicePointer(&out->dev, out->host, 0) != hipSuccess) {
      if (error_msg)
        *error_msg = "fusion-xrt: hipHostGetDevicePointer failed";
      return false;
    }
    std::memset(out->host, 0, bytes);
    const char* err = api_->buffer_import(
        program_, static_cast<std::byte*>(out->host), bytes, arg, &out->xrt_bo);
    if (err != nullptr) {
      if (error_msg) {
        *error_msg = std::string("fusion-xrt: buffer_import failed: ") + err;
      }
      return false;
    }
    out->imported = true;
    return true;
  }

  void FreePinnedBo(PinnedBo* b) {
    if (b->xrt_bo != nullptr && api_ != nullptr) {
      api_->buffer_close(b->xrt_bo);
      b->xrt_bo = nullptr;
    }
    if (b->host != nullptr) {
      (void)hipHostFree(b->host);
      b->host = nullptr;
      b->dev = nullptr;
    }
    b->bytes = 0;
    b->imported = false;
  }

  void WorkerLoop() {
    for (;;) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_work_.wait(lk, [&] { return stop_ || !queue_.empty(); });
        if (stop_ && queue_.empty())
          break;
        job = queue_.front();
        queue_.pop_front();
      }
      bool ok = true;
      std::string err;
      using Clock = std::chrono::steady_clock;
      auto ms_since = [](Clock::time_point t) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t)
            .count();
      };
      double t_ev = 0.0, t_sa = 0.0, t_npu = 0.0, t_sc = 0.0;
      if (job->input_ready != nullptr) {
        const auto t0 = Clock::now();
        const hipError_t he = core::compute::IdleWait(job->input_ready);
        if (profile_)
          t_ev = ms_since(t0);
        (void)hipEventDestroy(job->input_ready);
        job->input_ready = nullptr;
        if (he != hipSuccess) {
          ok = false;
          err = std::string("fusion-xrt: hipEventSynchronize: ") +
                hipGetErrorString(he);
        }
      }
      // One job owns the NPU at a time; the other worker meanwhile waits for
      // its job's input, so a late stream never holds up a ready one.
      const std::lock_guard<std::mutex> npu(npu_mu_);
      if (ok && job->task) {
        ok = job->task(&err);
      } else if (ok) {
        auto& gr = groups_[job->group_id];
        const std::size_t a_sync_bytes =
            static_cast<std::size_t>(job->batch) * gr.desc.shape.k;
        const std::size_t c_sync_bytes = static_cast<std::size_t>(job->batch) *
                                         gr.desc.shape.total_n *
                                         sizeof(std::uint16_t);
        const auto t1 = Clock::now();
        if (const char* e = api_->buffer_sync(gr.a_pool[job->slot].xrt_bo, 1,
                                              a_sync_bytes, 0)) {
          ok = false;
          err = std::string("fusion-xrt: A sync to_device: ") + e;
        }
        if (profile_)
          t_sa = ms_since(t1);
        if (ok) {
          const auto t2 = Clock::now();
          void* bufs[3] = {gr.a_pool[job->slot].xrt_bo,
                           gr.weight_bos[job->layer],
                           gr.c_pool[job->slot].xrt_bo};
          void* run = nullptr;
          if (const char* e =
                  api_->run_start(program_, 3, 1, gr.inst_bo, gr.inst_words, 3,
                                  bufs, 3, &run)) {
            ok = false;
            err = std::string("fusion-xrt: run_start: ") + e;
          } else {
            int state = -1;
            const char* ew = api_->run_wait(run, &state);
            api_->run_close(run, state != -1 ? 1 : 0);
            if (ew != nullptr || state != api_->completed_state) {
              ok = false;
              err = std::string("fusion-xrt: run_wait failed: ") +
                    (ew ? ew : ("state=" + std::to_string(state)));
            }
          }
          if (profile_)
            t_npu = ms_since(t2);
        }
        if (ok) {
          const auto t3 = Clock::now();
          if (const char* e = api_->buffer_sync(gr.c_pool[job->slot].xrt_bo, 0,
                                                c_sync_bytes, 0)) {
            ok = false;
            err = std::string("fusion-xrt: C sync from_device: ") + e;
          }
          if (profile_)
            t_sc = ms_since(t3);
        }
        if (profile_ && ok && job->group_id < 4) {
          auto& ps = prof_[job->group_id];
          ps.calls++;
          ps.ev_ms += t_ev;
          ps.sync_a_ms += t_sa;
          ps.npu_ms += t_npu;
          ps.sync_c_ms += t_sc;
          if (ps.calls % 48 == 0) {
            std::fprintf(
                stderr,
                "[fusion-prof] g=%u(%s) calls=%d | ev=%.2fms sync_a=%.2fms "
                "npu=%.2fms sync_c=%.2fms | total=%.2fms/call (sum=%.1fms)\n",
                job->group_id, gr.desc.shape.name.c_str(), ps.calls,
                ps.ev_ms / ps.calls, ps.sync_a_ms / ps.calls,
                ps.npu_ms / ps.calls, ps.sync_c_ms / ps.calls,
                (ps.ev_ms + ps.sync_a_ms + ps.npu_ms + ps.sync_c_ms) / ps.calls,
                ps.ev_ms + ps.sync_a_ms + ps.npu_ms + ps.sync_c_ms);
          }
        }
      }
      {
        std::lock_guard<std::mutex> lk(mu_);
        job->ok = ok;
        job->error = std::move(err);
        job->done = true;
      }
      cv_done_.notify_all();
    }
  }

  void Shutdown() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& worker : workers_) {
      if (worker.joinable())
        worker.join();
    }
    experts_.reset();
    // Shared weights are views into an earlier group.
    for (std::size_t gi = groups_.size(); gi-- > 0;) {
      auto& gr = groups_[gi];
      for (int s = 0; s < kPoolSlots; ++s) {
        FreePinnedBo(&gr.a_pool[s]);
        FreePinnedBo(&gr.c_pool[s]);
        if (gr.x_scales_dev[s] != nullptr) {
          (void)hipFree(gr.x_scales_dev[s]);
          gr.x_scales_dev[s] = nullptr;
        }
      }
      for (float* p : gr.w_scales_dev) {
        if (p != nullptr)
          (void)hipFree(p);
      }
      gr.w_scales_dev.clear();
      if (api_ != nullptr) {
        for (void* bo : gr.weight_bos) {
          if (bo != nullptr)
            api_->buffer_close(bo);
        }
        gr.weight_bos.clear();
        if (gr.inst_bo != nullptr) {
          api_->buffer_close(gr.inst_bo);
          gr.inst_bo = nullptr;
        }
      }
    }
    groups_.clear();
    if (api_ != nullptr) {
      if (program_ != nullptr) {
        api_->program_close(program_);
        program_ = nullptr;
      }
      if (device_ != nullptr) {
        api_->device_close(device_);
        device_ = nullptr;
      }
    }
  }

  std::unique_ptr<core::engine::IFusionExpertOffload> experts_;
  std::string kernel_dir_;
  const GufoNpuXrt* api_{nullptr};
  void* device_{nullptr};
  void* program_{nullptr};
  std::vector<GroupRuntime> groups_;
  std::uint64_t resident_bytes_{0};

  std::mutex mu_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  std::deque<std::shared_ptr<Job>> queue_;
  std::unordered_map<std::uint64_t, std::shared_ptr<Job>> jobs_;
  std::uint64_t next_ticket_id_{0};
  std::uint64_t slot_clock_{0};
  std::mutex npu_mu_;  // held while a job runs on the NPU
  bool stop_{false};
  bool profile_{false};
  struct ProfAcc {
    int calls{0};
    double ev_ms{0.0};
    double sync_a_ms{0.0};
    double npu_ms{0.0};
    double sync_c_ms{0.0};
  } prof_[4];
  std::array<std::thread, kPoolSlots> workers_;
};

}  // namespace

std::string DefaultFusionKernelsDir() {
  constexpr const char* kFamily = "fusion_i8_bf16";
  if (const char* root = std::getenv("MBUFO_NPU_KERNELS_DIR");
      root != nullptr && root[0] != '\0') {
    const auto dir = std::filesystem::path(root) / kFamily;
    if (std::filesystem::exists(dir))
      return dir.string();
  }
  return std::string("C:/mnt/nvme-data/mbufo-models/npu-kernels/") + kFamily;
}

std::unique_ptr<core::engine::IFusionPrefillBackend> CreateXrt3BoFusionBackend(
    const std::string& kernel_family, std::span<const FusionGroupDesc> groups,
    std::string* error_msg) {
  auto b = std::make_unique<Xrt3BoFusionBackend>();
  if (!b->Init(kernel_family, groups, error_msg)) {
    return nullptr;
  }
  return b;
}

bool EnableExpertOffload(core::engine::IFusionPrefillBackend* backend,
                         ExpertOffloadDesc desc, std::string* error) {
  auto* b = dynamic_cast<Xrt3BoFusionBackend*>(backend);
  if (b == nullptr) {
    if (error)
      *error = "fusion-experts: backend has no expert offload";
    return false;
  }
  return b->EnableExperts(std::move(desc), error);
}

}  // namespace mbufo::core::npu

#endif  // defined(MBUFO_ENABLE_NPU) && defined(MBUFO_NPU_MIKE_XRT)
