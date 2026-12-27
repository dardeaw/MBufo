#include "src/models/flint/continuation_adapter.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include <gufo/ext/snapshot_copy.hpp>

namespace mbufo::models::flint {
namespace {

using cache::Rows;
using cache::TransferResult;

constexpr Rows kSmallChunkRows = 2048;
constexpr Rows kKvChunkRows = 512;

struct Metadata {
  std::uint32_t version{1};
  std::uint32_t position{0};
  std::uint32_t kv_mode{0};
  std::uint32_t reserved{0};
};
static_assert(std::is_trivially_copyable_v<Metadata>);

void Check(hipError_t result) {
  if (result != hipSuccess) throw std::runtime_error(hipGetErrorString(result));
}

bool HasRows(cache::ComponentKind kind) noexcept {
  return kind == cache::ComponentKind::kAppendRows;
}

using Coverage = std::vector<std::pair<std::size_t, std::size_t>>;
bool Covered(Coverage ranges, std::size_t end) {
  std::ranges::sort(ranges);
  std::size_t frontier = 0;
  for (const auto& [first, last] : ranges) {
    if (first > frontier) return false;
    frontier = std::max(frontier, last);
  }
  return frontier == end;
}

}  // namespace

class ContinuationAdapter::State final : public cache::Slot {
 public:
  State(ContinuationAdapter& adapter, cache::MutationGuard& guard,
        std::unique_ptr<Session> session)
      : adapter(adapter), guard(guard), session(std::move(session)) {
    this->session->SetWriteHook(&State::OnWrite, this);
  }
  ~State() override {
    for (const auto& job : jobs) (void)job->Wait();
    BeforeRelease();
    session->SetWriteHook(nullptr, nullptr);
  }
  [[nodiscard]] bool IsValid() const noexcept override {
    return !restoring && !failed;
  }
  void RequireIdle() const {
    if (!IsValid() || pending) {
      throw std::logic_error("Flint slot is not ready for execution");
    }
  }
  static void OnWrite(void* data, std::uint32_t first, std::uint32_t end) {
    static_cast<State*>(data)->BeforeWrite(first, end);
  }
  void BeforeWrite(Rows first, Rows end) {
    if (restoring || failed || pending) {
      throw std::logic_error("Flint slot is not ready for mutation");
    }
    if (first >= end) return;
    for (const auto& c : adapter.components_) {
      if (HasRows(c.descriptor.kind)) {
        guard.BeforeOverwrite(c.descriptor.id, first, end);
      }
    }
  }
  void GuardAll() {
    for (const auto& c : adapter.components_) {
      if (HasRows(c.descriptor.kind)) {
        guard.BeforeOverwrite(c.descriptor.id, 0, adapter.context_ + 1);
      }
    }
  }
  void BeforeRelease() noexcept {
    for (const auto& c : adapter.components_) {
      if (HasRows(c.descriptor.kind)) {
        guard.BeforeRelease(c.descriptor.id, 0, adapter.context_ + 1);
      }
    }
  }

  struct Job {
    State* owner;
    bool load;
    std::optional<cache::Completion> completion;
    std::optional<TransferResult> result;
    mutable std::mutex mutex;
    bool Settled() const noexcept {
      const std::lock_guard lock(mutex);
      return result.has_value();
    }
    bool Ready() const noexcept {
      const std::lock_guard lock(mutex);
      return result || completion->Ready();
    }
    TransferResult Wait() noexcept {
      const std::lock_guard lock(mutex);
      if (!result) {
        result = completion->Wait();
        completion.reset();
        if (load && *result == TransferResult::kFailed) owner->failed = true;
        --owner->pending;
      }
      return *result;
    }
  };
  class Signal final : public cache::CompletionSignal {
   public:
    explicit Signal(std::shared_ptr<Job> job) : job_(std::move(job)) {}
    bool Ready() const noexcept override { return job_->Ready(); }
    TransferResult Wait() noexcept override { return job_->Wait(); }
   private:
    std::shared_ptr<Job> job_;
  };

  ContinuationAdapter& adapter;
  cache::MutationGuard& guard;
  std::unique_ptr<Session> session;
  bool restoring{false};
  std::atomic<bool> failed{false};
  std::atomic<std::size_t> pending{0};
  std::mutex jobs_mutex;
  std::vector<std::shared_ptr<Job>> jobs;
  std::int32_t* restore_tokens{};
  std::vector<cache::ComponentPosition> expected;
  std::vector<Coverage> coverage;
  Metadata metadata{};
};

ContinuationAdapter::ContinuationAdapter(std::shared_ptr<Model> model,
                                         std::uint32_t context,
                                         cache::Identity identity)
    : model_(std::move(model)),
      context_(context),
      identity_(std::move(identity)) {
  if (!model_ || identity_.empty() || context < 2) {
    throw std::invalid_argument("invalid Flint adapter configuration");
  }
  const auto& cfg = model_->weights().config;
  const auto add = [&](ContinuationPart part, std::uint32_t layer,
                       cache::ComponentDescriptor d) {
    d.id = {static_cast<std::uint32_t>(components_.size() + 1)};
    d.layout_version = 1;
    components_.push_back({d, part, layer});
  };
  add(ContinuationPart::kTokens, 0,
      {.id = {},
       .kind = cache::ComponentKind::kAppendRows,
       .row_bytes = sizeof(std::int32_t),
       .rows_per_chunk = kSmallChunkRows});
  const std::size_t k_rb = model_->KRowBytes();
  const std::size_t v_rb = model_->VRowBytes();
  for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
    add(ContinuationPart::kKRows, l,
        {.id = {},
         .kind = cache::ComponentKind::kAppendRows,
         .row_bytes = k_rb,
         .rows_per_chunk = kKvChunkRows});
    add(ContinuationPart::kVRows, l,
        {.id = {},
         .kind = cache::ComponentKind::kAppendRows,
         .row_bytes = v_rb,
         .rows_per_chunk = kKvChunkRows});
  }
  add(ContinuationPart::kLogits, 0,
      {.id = {},
       .kind = cache::ComponentKind::kPrivateState,
       .state_bytes = std::size_t{cfg.vocab_size} * sizeof(float)});
  add(ContinuationPart::kMetadata, 0,
      {.id = {},
       .kind = cache::ComponentKind::kPrivateState,
       .state_bytes = sizeof(Metadata)});
  for (const auto& c : components_) descriptors_.push_back(c.descriptor);
  const auto put = [&](std::uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) {
      identity_.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
    }
  };
  put(1);
  put(context_);
  put(model_->KvModeTag());
}

ContinuationAdapter::~ContinuationAdapter() = default;

ContinuationAdapter::State& ContinuationAdapter::As(cache::Slot& slot) const {
  auto& state = dynamic_cast<State&>(slot);
  if (&state.adapter != this) {
    throw std::invalid_argument("slot belongs to another Flint adapter");
  }
  return state;
}

const ContinuationAdapter::State& ContinuationAdapter::As(
    const cache::Slot& slot) const {
  return As(const_cast<cache::Slot&>(slot));
}

const ContinuationComponent& ContinuationAdapter::Component(
    cache::ComponentId id) const {
  if (!id.value || id.value > components_.size()) {
    throw std::invalid_argument("invalid Flint component ID");
  }
  return components_[id.value - 1];
}

Session& ContinuationAdapter::GetSession(cache::Slot& slot) {
  auto& state = As(slot);
  state.RequireIdle();
  return *state.session;
}

std::vector<ContinuationBackingClass> ContinuationAdapter::BackingPlan(
    std::size_t ram) const {
  constexpr std::size_t page = 65536, per_block = 1024, header = 4096;
  const auto budget = ram > (4ULL << 20) ? (ram - (4ULL << 20)) / 10 * 9 : 0;
  if (budget <= header) return {};
  const auto blocks = (budget - header) / (page + per_block);
  if (!blocks) return {};
  return {{page, blocks, header + blocks * per_block}};
}

std::vector<cache::ComponentPosition> ContinuationAdapter::PositionsAt(
    Rows tokens) const {
  std::vector<cache::ComponentPosition> pos;
  pos.reserve(components_.size());
  for (const auto& c : components_) pos.push_back({c.descriptor.id, tokens});
  return pos;
}

cache::Capabilities ContinuationAdapter::GetCapabilities() const {
  return {.continuation = true, .persistent_encoding = true};
}

std::span<const cache::ComponentDescriptor> ContinuationAdapter::Components()
    const {
  return descriptors_;
}

cache::Identity ContinuationAdapter::CompatibilityIdentity() const {
  return identity_;
}

std::unique_ptr<cache::Slot> ContinuationAdapter::CreateSlot(
    cache::MutationGuard& guard) {
  std::string error;
  auto session = model_->CreateSession(&error);
  if (!session) throw std::runtime_error(error);
  return std::make_unique<State>(*this, guard, std::move(session));
}

std::vector<cache::ComponentPosition> ContinuationAdapter::Positions(
    const cache::Slot& slot) const {
  const auto& state = As(slot);
  if (!state.IsValid()) {
    throw std::logic_error("cannot query an invalid Flint slot");
  }
  return PositionsAt(state.session->Length());
}

std::vector<cache::ComponentPosition>
ContinuationAdapter::PrefillCheckpointPositions(const cache::Slot&,
                                                Rows boundary) const {
  return PositionsAt(boundary);
}

std::vector<Rows> ContinuationAdapter::PlanPrefill(const cache::Slot& slot,
                                                   Rows first, Rows end) const {
  const auto& state = As(slot);
  if (!state.IsValid() || first > end || end > context_) {
    throw std::invalid_argument("invalid Flint prefill plan");
  }
  std::vector<Rows> result;
  while (first < end) {
    first += std::min<Rows>(end - first, Session::MaxChunkTokens());
    result.push_back(first);
  }
  return result;
}

void* ContinuationAdapter::RowData(const State& state,
                                   const ContinuationComponent& c) const {
  switch (c.part) {
    case ContinuationPart::kKRows:
      return state.session->KPlane(c.layer);
    case ContinuationPart::kVRows:
      return state.session->VPlane(c.layer);
    default:
      throw std::invalid_argument("Flint component has no device rows");
  }
}

cache::Completion ContinuationAdapter::Transfer(
    State& state, bool load, cache::Stream& stream,
    const std::function<void(mbufo::hip::TransferStream&)>& submit) {
  auto& hip_stream = dynamic_cast<mbufo::hip::TransferStream&>(stream);
  if (!load) Check(hipStreamSynchronize(state.session->Stream()));
  auto job = std::make_shared<State::Job>();
  job->owner = &state;
  job->load = load;
  auto signal = std::make_unique<State::Signal>(job);
  {
    const std::lock_guard lock(state.jobs_mutex);
    std::erase_if(state.jobs, [](const auto& prev) { return prev->Settled(); });
    state.jobs.push_back(job);
  }
  ++state.pending;
  try {
    submit(hip_stream);
    job->completion.emplace(hip_stream.Complete());
  } catch (...) {
    (void)hip_stream.Synchronize();
    job->result = TransferResult::kFailed;
    --state.pending;
    if (load) state.failed = true;
    throw;
  }
  return cache::Completion(std::move(signal));
}

void ContinuationAdapter::BeginRestore(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& state = As(slot);
  if (state.restoring || state.failed || state.pending) {
    throw std::logic_error(
        "reset failed restores and settle transfers before BeginRestore");
  }
  if (positions.size() != descriptors_.size()) {
    throw std::invalid_argument("incomplete Flint restore positions");
  }
  std::vector<cache::ComponentPosition> ordered;
  ordered.reserve(descriptors_.size());
  for (const auto& d : descriptors_) {
    if (std::ranges::count(positions, d.id, &cache::ComponentPosition::id) != 1) {
      throw std::invalid_argument("missing or duplicate Flint frontier");
    }
    ordered.push_back(
        *std::ranges::find(positions, d.id, &cache::ComponentPosition::id));
  }
  const auto n = ordered.front().valid_rows;
  if (!n || n >= context_ || ordered != PositionsAt(n)) {
    throw std::invalid_argument("inconsistent Flint component frontiers");
  }
  Check(hipStreamSynchronize(state.session->Stream()));
  state.GuardAll();
  state.restore_tokens = state.session->BeginRestore(static_cast<std::uint32_t>(n));
  if (!state.restore_tokens) {
    throw std::runtime_error("Flint restore: failed to prepare session");
  }
  state.expected = std::move(ordered);
  state.coverage.assign(descriptors_.size(), {});
  state.metadata = {};
  state.restoring = true;
}

cache::Completion ContinuationAdapter::CopyRowsOut(const cache::Slot& slot,
                                                   cache::ComponentId id,
                                                   Rows first, Rows end,
                                                   std::span<std::byte> bytes,
                                                   cache::Stream& stream) {
  auto& state = As(const_cast<cache::Slot&>(slot));
  const auto& c = Component(id);
  if (!state.IsValid()) {
    throw std::logic_error("cannot read an invalid Flint slot");
  }
  const auto row = c.descriptor.row_bytes;
  if (!HasRows(c.descriptor.kind) || first > end ||
      end > state.session->Length() || bytes.size() != (end - first) * row) {
    throw std::invalid_argument("invalid Flint row capture");
  }
  const std::byte* source = nullptr;
  if (!bytes.empty()) {
    source = (c.part == ContinuationPart::kTokens
                  ? reinterpret_cast<const std::byte*>(
                        state.session->History().data())
                  : static_cast<const std::byte*>(RowData(state, c))) +
             first * row;
  }
  return Transfer(state, false, stream, [&](mbufo::hip::TransferStream& tr) {
    if (bytes.empty()) return;
    if (c.part == ContinuationPart::kTokens) {
      std::memcpy(bytes.data(), source, bytes.size());
    } else {
      Check(hip::CopySnapshotToHost(bytes.data(), source, bytes.size(),
                                    tr.Native()));
    }
  });
}

std::span<const std::byte> ContinuationAdapter::BorrowRowsView(
    const cache::Slot& slot, cache::ComponentId id, Rows first,
    Rows end) const {
  const auto& state = As(slot);
  const auto& c = Component(id);
  if (c.part != ContinuationPart::kKRows && c.part != ContinuationPart::kVRows) {
    return {};
  }
  if (!state.IsValid() || first >= end || end > state.session->Length()) {
    throw std::invalid_argument("invalid Flint borrowed range");
  }
  const auto row = c.descriptor.row_bytes;
  return {static_cast<const std::byte*>(RowData(state, c)) + first * row,
          (end - first) * row};
}

cache::Completion ContinuationAdapter::CopyRowsIn(cache::Slot& slot,
                                                  cache::ComponentId id,
                                                  Rows first, Rows end,
                                                  std::span<const std::byte> bytes,
                                                  cache::Stream& stream) {
  auto& state = As(slot);
  if (!state.restoring || state.failed) {
    throw std::logic_error("Flint load requires an unfailed restore");
  }
  try {
    const auto& c = Component(id);
    const auto row = c.descriptor.row_bytes;
    if (!HasRows(c.descriptor.kind) || first > end ||
        end > state.expected[id.value - 1].valid_rows ||
        bytes.size() != (end - first) * row) {
      throw std::invalid_argument("invalid Flint row restore");
    }
    std::byte* dst = nullptr;
    if (!bytes.empty()) {
      dst = (c.part == ContinuationPart::kTokens
                 ? reinterpret_cast<std::byte*>(state.restore_tokens)
                 : static_cast<std::byte*>(RowData(state, c))) +
            first * row;
    }
    {
      const std::lock_guard lock(state.jobs_mutex);
      state.coverage[id.value - 1].emplace_back(first * row, end * row);
    }
    return Transfer(state, true, stream, [&](mbufo::hip::TransferStream& tr) {
      if (bytes.empty()) return;
      if (c.part == ContinuationPart::kTokens) {
        std::memcpy(dst, bytes.data(), bytes.size());
      } else {
        Check(hip::CopySnapshotToDevice(dst, bytes.data(), bytes.size(),
                                        tr.Native()));
      }
    });
  } catch (...) {
    state.failed = true;
    throw;
  }
}

cache::Completion ContinuationAdapter::CapturePrivate(const cache::Slot& slot,
                                                      cache::ComponentId id,
                                                      std::span<std::byte> bytes,
                                                      cache::Stream& stream) {
  if (bytes.size() != Component(id).descriptor.state_bytes) {
    throw std::invalid_argument("incorrect Flint private buffer size");
  }
  return CapturePrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion ContinuationAdapter::CapturePrivatePiece(
    const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<std::byte> bytes, cache::Stream& stream) {
  auto& state = As(const_cast<cache::Slot&>(slot));
  if (!state.IsValid() || state.session->Length() == 0) {
    throw std::logic_error("cannot capture an empty or invalid Flint slot");
  }
  const auto& c = Component(id);
  const auto total = c.descriptor.state_bytes;
  if (c.descriptor.kind != cache::ComponentKind::kPrivateState ||
      offset > total || bytes.size() > total - offset) {
    throw std::invalid_argument("invalid Flint private piece");
  }
  Metadata metadata{
      .version = 1,
      .position = state.session->Length(),
      .kv_mode = model_->KvModeTag(),
      .reserved = 0,
  };
  const void* src = c.part == ContinuationPart::kMetadata
                        ? static_cast<const void*>(&metadata)
                        : static_cast<const void*>(
                              state.session->HostLogits().data());
  return Transfer(state, false, stream, [&](mbufo::hip::TransferStream&) {
    if (!bytes.empty()) {
      std::memcpy(bytes.data(), static_cast<const std::byte*>(src) + offset,
                  bytes.size());
    }
  });
}

cache::Completion ContinuationAdapter::LoadPrivate(
    cache::Slot& slot, cache::ComponentId id, std::span<const std::byte> bytes,
    cache::Stream& stream) {
  if (bytes.size() != Component(id).descriptor.state_bytes) {
    As(slot).failed = true;
    throw std::invalid_argument("incorrect Flint private buffer size");
  }
  return LoadPrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion ContinuationAdapter::LoadPrivatePiece(
    cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<const std::byte> bytes, cache::Stream& stream) {
  auto& state = As(slot);
  if (!state.restoring || state.failed) {
    throw std::logic_error("Flint load requires an unfailed restore");
  }
  try {
    const auto& c = Component(id);
    const auto total = c.descriptor.state_bytes;
    if (c.descriptor.kind != cache::ComponentKind::kPrivateState ||
        offset > total || bytes.size() > total - offset) {
      throw std::invalid_argument("invalid Flint private piece");
    }
    void* dst = c.part == ContinuationPart::kMetadata
                    ? static_cast<void*>(&state.metadata)
                    : static_cast<void*>(state.session->HostLogits().data());
    {
      const std::lock_guard lock(state.jobs_mutex);
      state.coverage[id.value - 1].emplace_back(offset, offset + bytes.size());
    }
    return Transfer(state, true, stream, [&](mbufo::hip::TransferStream&) {
      if (!bytes.empty()) {
        std::memcpy(static_cast<std::byte*>(dst) + offset, bytes.data(),
                    bytes.size());
      }
    });
  } catch (...) {
    state.failed = true;
    throw;
  }
}

bool ContinuationAdapter::Validate(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& state = As(slot);
  if (!state.restoring) {
    throw std::logic_error("Flint validation requires an active restore");
  }
  const auto refuse = [&] {
    state.failed = true;
    return false;
  };
  if (state.failed || state.pending ||
      positions.size() != state.expected.size()) {
    return refuse();
  }
  for (std::size_t i = 0; i < state.expected.size(); ++i) {
    const auto& expected = state.expected[i];
    if (std::ranges::count(positions, expected) != 1) return refuse();
    const auto& d = descriptors_[i];
    const auto total =
        d.row_bytes ? expected.valid_rows * d.row_bytes : d.state_bytes;
    if (!Covered(state.coverage[i], total)) return refuse();
  }
  const auto n = state.expected.front().valid_rows;
  if (state.metadata.version != 1 || state.metadata.position != n ||
      state.metadata.kv_mode != model_->KvModeTag()) {
    return refuse();
  }
  state.restoring = false;
  state.coverage.clear();
  state.expected.clear();
  return true;
}

bool ContinuationAdapter::Invalidate(cache::Slot& slot) noexcept {
  State* resetting = nullptr;
  try {
    auto& state = As(slot);
    if (state.pending) return false;
    resetting = &state;
    state.BeforeRelease();
    state.session->Reset();
    state.failed = false;
    state.restoring = false;
    state.restore_tokens = nullptr;
    state.expected.clear();
    state.coverage.clear();
    state.guard.AfterReset();
    return true;
  } catch (...) {
    if (resetting) resetting->failed = true;
    return false;
  }
}

}  // namespace mbufo::models::flint
