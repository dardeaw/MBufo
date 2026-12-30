#if defined(MBUFO_ENABLE_NPU) && defined(MBUFO_NPU_MIKE_XRT)

#include "src/core/compute/npu/fusion_expert_offload.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <numeric>
#include <utility>

#include "src/core/compute/gemm/gemm.hpp"
#include "src/core/compute/idle_wait.hpp"
#include "src/core/compute/npu/mike/xrt_backend.hpp"

namespace mbufo::core::npu {
namespace {

constexpr std::uint32_t kStep = 256;    // smallest NPU batch, staging unit
constexpr std::uint32_t kGpuTile = 64;  // rows per routed GPU tile
// Experts one visit may move, each with its own weight buffer. A constant, not
// a share of the memory that happens to be free: the two devices round
// differently, so the split must depend on the routing alone for a request to
// repeat exactly.
constexpr std::uint32_t kWorkSlots = 24;
constexpr std::array<std::uint32_t, 4> kBatches{2048, 1024, 512, 256};

// Cost of one visit's gate/up + down work in milliseconds. A routed GPU tile
// decodes the expert's weights once and then multiplies them in steps of 16
// rows; an expert on the NPU costs the GPU its unpacking instead. NPU batches
// are queued back to back.
constexpr double kGpuDecodeCost = 0.060;
constexpr double kGpuRowsCost = 0.033;
constexpr double kUnpackCost = 0.170;
constexpr std::array<double, 4> kNpuCost{1.885, 1.004, 0.553, 0.328};

double NpuCost(std::uint32_t rows) {
  std::uint32_t left = (rows + kStep - 1U) / kStep * kStep;
  double cost = 0.0;
  for (std::size_t i = 0; i < kBatches.size(); ++i) {
    cost += kNpuCost[i] * (left / kBatches[i]);
    left %= kBatches[i];
  }
  return cost;
}

double GpuCost(std::uint32_t rows) {
  return kGpuDecodeCost * ((rows + kGpuTile - 1U) / kGpuTile) +
         kGpuRowsCost * ((rows + 15U) / 16U);
}

std::vector<char> ReadBinary(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in)
    return {};
  std::vector<char> bytes(static_cast<std::size_t>(in.tellg()));
  in.seekg(0);
  in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  return in ? bytes : std::vector<char>{};
}

bool Fail(std::string* error, const std::string& what) {
  if (error != nullptr)
    *error = "fusion-experts: " + what;
  return false;
}

/// Page-locked memory mapped for the GPU, optionally imported as an NPU buffer
/// with one view per `stride` bytes (views run to the end of the buffer).
struct Shared {
  const GufoNpuXrt* api{nullptr};
  void* host{nullptr};
  void* device{nullptr};
  void* buffer{nullptr};
  std::vector<void*> views;

  Shared() = default;
  Shared(const Shared&) = delete;
  Shared& operator=(const Shared&) = delete;
  Shared(Shared&& o) noexcept { *this = std::move(o); }
  Shared& operator=(Shared&& o) noexcept {
    std::swap(api, o.api);
    std::swap(host, o.host);
    std::swap(device, o.device);
    std::swap(buffer, o.buffer);
    std::swap(views, o.views);
    return *this;
  }
  ~Shared() {
    for (void* v : views)
      api->buffer_close(v);
    if (buffer != nullptr)
      api->buffer_close(buffer);
    if (host != nullptr)
      (void)hipHostFree(host);
  }

  bool Map(std::size_t bytes, std::string* error) {
    if (hipHostMalloc(&host, bytes, hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer(&device, host, 0) != hipSuccess) {
      return Fail(error, "mapped allocation failed");
    }
    std::memset(host, 0, bytes);
    return true;
  }
  bool Import(const GufoNpuXrt* xrt, void* program, std::size_t bytes,
              std::string* error) {
    api = xrt;
    if (!Map(bytes, error))
      return false;
    if (const char* e = api->buffer_import(
            program, static_cast<std::byte*>(host), bytes, 3, &buffer)) {
      return Fail(error, e);
    }
    // The GPU writes and reads this memory from here on; flush the CPU's
    // zero-fill once so no dirty line lands on top of device data.
    if (const char* e = api->buffer_sync(buffer, 1, bytes, 0))
      return Fail(error, e);
    return true;
  }
  bool View(std::size_t offset, std::size_t bytes, std::string* error) {
    void* view = nullptr;
    if (const char* e = api->buffer_sub(buffer, bytes, offset, &view))
      return Fail(error, e);
    views.push_back(view);
    return true;
  }
};

class XrtExpertOffload final : public engine::IFusionExpertOffload {
public:
  XrtExpertOffload(const GufoNpuXrt* api, void* program, ExpertOffloadDesc desc,
                   ExpertJobSubmit submit)
      : api_(api),
        program_(program),
        desc_(std::move(desc)),
        submit_(std::move(submit)) {}

  ~XrtExpertOffload() override {
    for (auto& phase : instructions_) {
      for (auto& i : phase) {
        if (i.buffer != nullptr)
          api_->buffer_close(i.buffer);
      }
    }
    for (Visit& visit : visits_) {
      if (visit.slot_row != nullptr)
        (void)hipFree(visit.slot_row);
      if (visit.gu_scale != nullptr)
        (void)hipFree(visit.gu_scale);
      if (visit.dn_scale != nullptr)
        (void)hipFree(visit.dn_scale);
    }
  }

  bool Init(const std::string& kernel_dir, std::string* error) {
    const std::uint32_t h = desc_.hidden;
    const std::uint32_t ff = desc_.ff;
    dn_stride_ = (ff + 255U) / 256U * 256U;
    if (h == 0 || ff == 0 || h % 256U != 0 || h % 64U != 0 ||
        (2U * ff) % 64U != 0 || desc_.experts == 0 || desc_.layers.empty()) {
      return Fail(error, "unsupported expert geometry");
    }
    for (std::size_t b = 0; b < kBatches.size(); ++b) {
      if (!LoadInstructions(kernel_dir, kBatches[b], h, 2U * ff,
                            &instructions_[0][b], error) ||
          !LoadInstructions(kernel_dir, kBatches[b], dn_stride_, h,
                            &instructions_[1][b], error)) {
        return false;
      }
    }
    // Every row runs on one device, so the outputs of both share one buffer:
    // NPU rows, each expert padded to a batch, then the GPU's.
    max_rows_ = desc_.max_tokens * desc_.top_k + kWorkSlots * kStep;
    gu_bytes_ = static_cast<std::size_t>(h) * 2U * ff;
    dn_bytes_ = static_cast<std::size_t>(h) * dn_stride_;
    visits_ = std::vector<Visit>(std::max(desc_.lanes, 1U));
    return std::ranges::all_of(
        visits_, [&](Visit& visit) { return InitVisit(&visit, error); });
  }

  std::uint64_t ResidentBytes() const noexcept override { return resident_; }

  bool Plan(std::uint32_t lane, double gpu_ms, std::uint32_t layer,
            const std::uint32_t* counts, const std::int32_t* bounds,
            std::uint32_t n_tokens, hipStream_t stream,
            quant::trellis::TrellisHotRows* out, std::string* error) override {
    *out = {};
    if (lane >= visits_.size() || layer >= desc_.layers.size() ||
        n_tokens > desc_.max_tokens)
      return Fail(error, "lane, layer or batch out of range");
    Visit& visit = visits_[lane];
    visit.runs.clear();
    const std::size_t e_count = desc_.experts;
    auto* host = static_cast<std::int32_t*>(visit.meta.host);
    auto* device = static_cast<std::int32_t*>(visit.meta.device);
    const std::size_t at_counts = 0;
    const std::size_t at_bounds = e_count;
    const std::size_t at_gpu = at_bounds + e_count + 1U;
    const std::size_t at_pos = at_gpu + e_count;
    const std::size_t at_expert = at_pos + max_rows_;
    const std::size_t at_cold = at_expert + max_rows_;
    const std::size_t at_cold_row =
        at_cold + static_cast<std::size_t>(desc_.max_tokens) * desc_.top_k;
    if (hipMemcpyAsync(host + at_counts, counts, e_count * 4U,
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(host + at_bounds, bounds, (e_count + 1U) * 4U,
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        compute::IdleWait(stream) != hipSuccess) {
      return Fail(error, "routing readback failed");
    }
    const auto* n = reinterpret_cast<const std::uint32_t*>(host + at_counts);
    const std::int32_t* first = host + at_bounds;
    const ExpertSplit split =
        SplitExperts(n, desc_.experts, max_rows_, kWorkSlots, gpu_ms);
    std::memcpy(host + at_gpu, split.gpu_counts.data(), e_count * 4U);
    std::fill_n(host + at_pos, split.staging_rows, -1);
    for (const auto& run : split.runs) {
      const auto work = static_cast<std::size_t>(&run - split.runs.data());
      if (!Unpack(layer, run.expert, visit, work, stream, error))
        return false;
      for (std::uint32_t r = 0; r < run.rows; ++r) {
        host[at_pos + run.staging + r] =
            first[run.expert] + static_cast<std::int32_t>(r);
        host[at_expert + run.staging + r] =
            static_cast<std::int32_t>(run.expert);
      }
      std::uint32_t left = (run.rows + kStep - 1U) / kStep * kStep;
      std::uint32_t row = run.staging;
      for (std::size_t b = 0; b < kBatches.size(); ++b) {
        for (; left >= kBatches[b]; left -= kBatches[b]) {
          visit.runs.push_back({b, row / kStep, work});
          row += kBatches[b];
        }
      }
    }
    std::uint32_t cold = 0;
    for (std::size_t e = 0; e < e_count; ++e) {
      for (std::uint32_t r = 0; r < split.gpu_counts[e]; ++r) {
        const std::int32_t pos = first[e] + static_cast<std::int32_t>(r);
        host[at_cold_row + static_cast<std::size_t>(pos)] =
            static_cast<std::int32_t>(split.staging_rows + cold);
        host[at_cold + cold++] = pos;
      }
      // Buckets are padded; the matmuls skip rows below zero.
      for (std::int32_t pos =
               first[e] + static_cast<std::int32_t>(split.gpu_counts[e]);
           split.gpu_counts[e] != 0 && pos < first[e + 1U]; ++pos) {
        host[at_cold_row + static_cast<std::size_t>(pos)] = -1;
      }
    }
    out->rows = split.staging_rows;
    out->cold_rows = cold;
    out->dn_stride = dn_stride_;
    out->positions = device + at_pos;
    out->experts = device + at_expert;
    out->cold_positions = device + at_cold;
    out->cold_row = device + at_cold_row;
    out->cold_out = static_cast<std::uint16_t*>(visit.staging[1].device);
    out->gpu_counts = reinterpret_cast<const std::uint32_t*>(device + at_gpu);
    out->slot_row = visit.slot_row;
    out->gu_in = static_cast<std::int8_t*>(visit.staging[0].device);
    out->gu_scale = visit.gu_scale;
    out->gu_out = static_cast<const std::uint16_t*>(visit.staging[1].device);
    out->dn_in = static_cast<std::int8_t*>(visit.staging[0].device);
    out->dn_scale = visit.dn_scale;
    out->dn_out = static_cast<const std::uint16_t*>(visit.staging[1].device);
    return true;
  }

  bool SubmitAsync(std::uint32_t lane, engine::FusionExpertPhase phase,
                   hipStream_t stream, engine::FusionTicket* ticket,
                   std::string* error) override {
    *ticket = {};
    const std::size_t p = phase == engine::FusionExpertPhase::kGateUp ? 0 : 1;
    const Visit& visit = visits_[lane];
    if (visit.runs.empty())
      return true;
    return submit_(
        [this, p, &visit](std::string* e) { return Execute(p, visit, e); },
        stream, ticket, error);
  }

private:
  struct Instructions {
    void* buffer{nullptr};
    std::uint32_t words{0};
  };
  struct Run {
    std::size_t batch;   // index into kBatches
    std::uint32_t view;  // staging view
    std::size_t work;    // weight buffer
  };
  // What a MoE visit uses from Plan to the end of its down phase.
  struct Visit {
    std::array<Shared, 2> staging;  // matmul input, output
    Shared weights;                 // gate/up + down of each moved expert
    Shared meta;
    std::int32_t* slot_row{nullptr};
    float* gu_scale{nullptr};
    float* dn_scale{nullptr};
    std::vector<Run> runs;
  };

  bool InitVisit(Visit* visit, std::string* error) {
    const std::size_t h = desc_.hidden;
    const std::size_t ff = desc_.ff;
    const std::size_t slots =
        static_cast<std::size_t>(desc_.max_tokens) * desc_.top_k;
    const std::size_t rows = max_rows_;
    // The down phase starts after the gate/up rows were consumed, so both
    // phases share one input and one output buffer. Views: gate/up, then down.
    const std::array<std::array<std::size_t, 2>, 2> strides{
        {{h, dn_stride_}, {2U * ff * 2U, h * 2U}}};
    for (std::size_t i = 0; i < strides.size(); ++i) {
      Shared& staging = visit->staging[i];
      const std::size_t bytes = rows * std::max(strides[i][0], strides[i][1]);
      if (!staging.Import(api_, program_, bytes, error))
        return false;
      for (const std::size_t stride : strides[i]) {
        for (std::size_t row = 0; row < rows; row += kStep) {
          if (!staging.View(row * stride, (rows - row) * stride, error))
            return false;
        }
      }
      resident_ += bytes;
    }
    const std::size_t slot_bytes = gu_bytes_ + dn_bytes_;
    if (!visit->weights.Import(api_, program_, slot_bytes * kWorkSlots, error))
      return false;
    for (std::uint32_t i = 0; i < kWorkSlots; ++i) {
      if (!visit->weights.View(i * slot_bytes, gu_bytes_, error) ||
          !visit->weights.View(i * slot_bytes + gu_bytes_, dn_bytes_, error)) {
        return false;
      }
    }
    resident_ += slot_bytes * kWorkSlots;
    const std::size_t meta =
        (2U * rows + slots +
         compute::gemm::RoutedCompactRows(slots, desc_.experts) +
         3U * desc_.experts + 1U) *
        sizeof(std::int32_t);
    if (!visit->meta.Map(meta, error))
      return false;
    if (hipMalloc(&visit->slot_row, slots * sizeof(std::int32_t)) !=
            hipSuccess ||
        hipMalloc(&visit->gu_scale, rows * sizeof(float)) != hipSuccess ||
        hipMalloc(&visit->dn_scale, rows * sizeof(float)) != hipSuccess) {
      return Fail(error, "device allocation failed");
    }
    resident_ +=
        meta + slots * sizeof(std::int32_t) + 2U * rows * sizeof(float);
    return true;
  }

  bool LoadInstructions(const std::string& dir, std::uint32_t m,
                        std::uint32_t k, std::uint32_t n, Instructions* out,
                        std::string* error) {
    const std::string name = "flm_i8_bf16_M" + std::to_string(m) + "_K" +
                             std::to_string(k) + "_N" + std::to_string(n) +
                             ".bin";
    const auto bytes = ReadBinary(std::filesystem::path(dir) / name);
    if (bytes.empty() || bytes.size() % 4U != 0)
      return Fail(error, "missing or invalid kernel asset " + name);
    std::byte* map = nullptr;
    if (const char* e = api_->buffer_allocate(program_, bytes.size(), 1, 1,
                                              &out->buffer, &map)) {
      return Fail(error, e);
    }
    std::memcpy(map, bytes.data(), bytes.size());
    if (const char* e = api_->buffer_sync(out->buffer, 1, bytes.size(), 0))
      return Fail(error, e);
    out->words = static_cast<std::uint32_t>(bytes.size() / 4U);
    resident_ += bytes.size();
    return true;
  }

  // Unpacks one expert straight into the visit's NPU weight buffer `work`.
  // Decoding an expert costs about as much as one routed tile, so nothing is
  // kept from one visit to the next.
  bool Unpack(std::uint32_t layer, std::uint32_t expert, const Visit& visit,
              std::size_t work, hipStream_t stream, std::string* error) {
    const auto& l = desc_.layers[layer];
    auto* out = static_cast<std::byte*>(visit.weights.device) +
                work * (gu_bytes_ + dn_bytes_);
    const auto unpack = [&](const quant::trellis::TrellisExpertView& view,
                            const std::vector<std::int32_t>& idx,
                            std::uint32_t stride, void* dst) {
      return compute::gemm::LaunchTrellisUnpackNpu(
          view, static_cast<std::uint32_t>(idx[2U * expert]),
          static_cast<std::uint32_t>(idx[2U * expert + 1U]), stride, dst,
          stream);
    };
    return (unpack(l.gate_up, l.gate_up_index, desc_.hidden, out) &&
            unpack(l.down, l.down_index, dn_stride_, out + gu_bytes_)) ||
           Fail(error, "unsupported trellis expert");
  }

  // Queues the batches without waiting, so the NPU runs them back to back.
  bool Execute(std::size_t phase, const Visit& visit, std::string* error) {
    std::vector<void*> started;
    started.reserve(visit.runs.size());
    bool ok = true;
    for (const Run& run : visit.runs) {
      const Instructions& code = instructions_[phase][run.batch];
      const std::size_t view = phase * (max_rows_ / kStep) + run.view;
      void* const buffers[3] = {visit.staging[0].views[view],
                                visit.weights.views[2U * run.work + phase],
                                visit.staging[1].views[view]};
      void* handle = nullptr;
      if (const char* e = api_->run_start(program_, 3, 1, code.buffer,
                                          code.words, 3, buffers, 3, &handle)) {
        ok = Fail(error, e);
        break;
      }
      started.push_back(handle);
    }
    for (void* handle : started) {
      int state = -1;
      const char* e = api_->run_wait(handle, &state);
      if (ok && (e != nullptr || state != api_->completed_state))
        ok = Fail(error, e != nullptr ? e : "NPU run did not complete");
      api_->run_close(handle, 1);
    }
    return ok;
  }

  const GufoNpuXrt* api_;
  void* program_;
  ExpertOffloadDesc desc_;
  ExpertJobSubmit submit_;
  std::uint32_t dn_stride_{0};
  std::uint32_t max_rows_{0};  // staging rows
  std::size_t gu_bytes_{0};
  std::size_t dn_bytes_{0};
  std::vector<Visit> visits_;  // one per lane
  std::uint64_t resident_{0};
  std::array<std::array<Instructions, kBatches.size()>, 2> instructions_{};
};

}  // namespace

ExpertSplit SplitExperts(const std::uint32_t* counts, std::uint32_t experts,
                         std::uint32_t max_staging_rows,
                         std::uint32_t max_experts, double gpu_ms) {
  ExpertSplit split;
  split.gpu_counts.assign(counts, counts + experts);
  std::vector<std::uint32_t> order(experts);
  std::iota(order.begin(), order.end(), 0U);
  std::stable_sort(order.begin(), order.end(),
                   [&](auto a, auto b) { return counts[a] > counts[b]; });
  double gpu = gpu_ms;
  for (std::uint32_t e = 0; e < experts; ++e)
    gpu += GpuCost(counts[e]);
  double npu = 0.0;
  // Hottest first; stop when moving the next expert relieves the GPU by no
  // more than its unpacking costs, or makes the NPU the slower side.
  for (const std::uint32_t e : order) {
    if (counts[e] == 0 || split.runs.size() == max_experts)
      break;
    // An expert goes to one device as a whole. The order inside its bucket
    // differs from run to run, so a split bucket would send other tokens to
    // the NPU each time and a request would not repeat exactly.
    const std::uint32_t rows = counts[e];
    const std::uint32_t padded = (rows + kStep - 1U) / kStep * kStep;
    if (split.staging_rows + padded > max_staging_rows)
      break;
    const double npu_next = npu + NpuCost(rows);
    const double gpu_next = gpu + kUnpackCost - GpuCost(rows);
    if (gpu_next >= gpu || npu_next >= std::max(npu, gpu))
      break;
    npu = npu_next;
    gpu = gpu_next;
    split.runs.push_back({e, rows, split.staging_rows});
    split.gpu_counts[e] = 0;
    split.staging_rows += padded;
  }
  return split;
}

std::unique_ptr<engine::IFusionExpertOffload> CreateXrtExpertOffload(
    const GufoNpuXrt* api, void* program, const std::string& kernel_dir,
    ExpertOffloadDesc desc, ExpertJobSubmit submit, std::string* error) {
  auto out = std::make_unique<XrtExpertOffload>(api, program, std::move(desc),
                                                std::move(submit));
  if (!out->Init(kernel_dir, error))
    return nullptr;
  return out;
}

}  // namespace mbufo::core::npu

#endif  // MBUFO_ENABLE_NPU && MBUFO_NPU_MIKE_XRT
