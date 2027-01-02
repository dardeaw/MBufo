#include "src/core/compute/npu/npu_wide_gemm.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <vector>

#include "src/core/compute/npu/npu_host_bf16.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"

namespace mbufo::core::npu {
namespace {

constexpr std::size_t kCoreRows = 4, kColumns = 8, kTileM = 16, kTileK = 64,
                      kTileN = 96, kTileBytes = kTileN * kTileK / 8 * 9,
                      kATileBytes = kTileM * kTileK / 8 * 9;
static_assert(kColumns * kTileN == NpuWideGemm::kUnitN);

using Clock = std::chrono::steady_clock;

/// Row `row` of a chunk of `rows` rows into the kernel's order [core row]
/// [k tile][64-row block][8 K blocks][2][8 rows][9 bytes].
void PackRow(const float* a, std::size_t K, std::size_t row, std::size_t rows,
             std::uint8_t* out) {
  constexpr std::size_t kStep = NpuWideGemm::kRowStep;
  const std::size_t blocks = rows / kStep, block = row / kStep;
  const std::size_t core = row % kStep / kTileM, line = row % kTileM;
  std::uint8_t* to = out + core * blocks * (K / kTileK) * kATileBytes +
                     block * kATileBytes + line / 8 * kBfp16Block +
                     line % 8 * 9;
  for (std::size_t k = 0; k < K; k += kTileK, to += blocks * kATileBytes) {
    if (a != nullptr)
      PackBfp16Row(a + k, to, 2 * kBfp16Block, kTileK);
    else
      for (std::size_t i = 0; i < kTileK / 8; ++i)
        std::memset(to + i * 2 * kBfp16Block, 0, 9);
  }
}

/// Rows [0, 96) and columns [0, 64) of a strip of W in the kernel's order
/// [6][8 K blocks][2][8 rows][9 bytes].
void PackWeightTile(const float* w, std::size_t ld, std::uint8_t* out) {
  for (std::size_t n = 0; n < kTileN; ++n)
    PackBfp16Row(w + n * ld,
                 out + n / 16 * (kTileK / 8 * 2 * kBfp16Block) +
                     n % 16 / 8 * kBfp16Block + n % 8 * 9,
                 2 * kBfp16Block, kTileK);
}

}  // namespace

std::unique_ptr<NpuWideGemm> NpuWideGemm::Open(HrxSession* session,
                                               const std::string& dir) {
  std::error_code ec;
  if (session == nullptr ||
      !std::filesystem::exists(dir + "/q8_wide768.xclbin", ec))
    return nullptr;
  return std::unique_ptr<NpuWideGemm>(new NpuWideGemm(session, dir));
}

std::string NpuWideGemm::Path(std::size_t K, std::size_t N,
                              std::size_t rows) const {
  return dir_ + "/q8_wide768_k" + std::to_string(K) + "_n" + std::to_string(N) +
         "_m" + std::to_string(rows) + ".insts.bin";
}

bool NpuWideGemm::Supports(std::size_t K, std::size_t N) const {
  const std::size_t padded = (N + kUnitN - 1) / kUnitN * kUnitN;
  std::error_code ec;
  for (std::size_t rows = kRowStep; rows <= kMaxRows; rows += kRowStep)
    if (!std::filesystem::exists(Path(K, padded, rows), ec))
      return false;
  return K % kTileK == 0;
}

std::string NpuWideGemm::Kernel(std::size_t K, std::size_t N, std::size_t rows,
                                std::mutex& device, std::string* error) {
  {
    const std::lock_guard<std::mutex> lock(mu_);
    const auto it = loaded_.find({K, N, rows});
    if (it != loaded_.end())
      return it->second;
  }
  const std::scoped_lock lock(device, mu_);
  const std::string path = Path(K, N, rows);
  const std::string id = std::filesystem::path(path).stem().stem().string();
  if (!session_->HasIronKernel(id) &&
      !session_->LoadIronKernel(id, dir_ + "/q8_wide768.xclbin", path, error))
    return {};
  loaded_[{K, N, rows}] = id;
  return id;
}

bool NpuWideGemm::Reserve(Io* io, std::size_t a_bytes, std::size_t c_bytes,
                          std::mutex& device, std::string* error) const {
  if (io->a_bytes >= a_bytes && io->c_bytes >= c_bytes)
    return true;
  const std::lock_guard<std::mutex> lock(device);
  if (io->a_bytes < a_bytes) {
    io->a = session_->AllocBo(a_bytes, error);
    io->a_bytes = io->a ? a_bytes : 0;
  }
  if (io->c_bytes < c_bytes) {
    io->c = session_->AllocBo(c_bytes, error);
    io->c_bytes = io->c ? c_bytes : 0;
  }
  return io->a && io->c;
}

std::shared_ptr<const NpuWideGemm::Matrix> NpuWideGemm::Pack(
    const float* w, std::size_t N, std::size_t K, std::string* error) const {
  auto m = std::make_shared<Matrix>();
  m->K = K;
  m->N = N;
  m->padded_n = (N + kUnitN - 1) / kUnitN * kUnitN;
  const std::size_t passes = m->padded_n / kUnitN, k_tiles = K / kTileK;
  m->bo =
      session_->AllocBo(kColumns * passes * k_tiles * kTileBytes, error, false);
  if (!m->bo)
    return nullptr;
  auto* out = m->bo->map<std::uint8_t*>();
  PoolFor(
      kColumns * passes,
      [&](std::size_t b, std::size_t e) {
        std::vector<float> strip(kTileN * K);
        for (std::size_t i = b; i < e; ++i) {
          const std::size_t column = i / passes, pass = i % passes;
          const std::size_t n0 = pass * kUnitN + column * kTileN;
          const std::size_t have = n0 < N ? std::min(kTileN, N - n0) : 0;
          std::fill(strip.begin(), strip.end(), 0.0F);
          if (have > 0)
            std::copy_n(w + n0 * K, have * K, strip.begin());
          for (std::size_t k = 0; k < k_tiles; ++k)
            PackWeightTile(strip.data() + k * kTileK, K,
                           out + (i * k_tiles + k) * kTileBytes);
        }
      },
      1);
  m->bo->flush();
  return m;
}

bool NpuWideGemm::Run(const float* a, std::size_t M, const Matrix& w,
                      const Sink& sink, std::mutex& device, double* npu_ms,
                      std::string* error) {
  const std::size_t K = w.K, N = w.padded_n;
  // A dispatch on its own costs about 70 us of driver round trip, so all row
  // chunks are packed in one parallel region and submitted as one chain.
  struct Borrowed {
    NpuWideGemm* from;
    std::unique_ptr<Lane> lane;
    ~Borrowed() {
      const std::lock_guard<std::mutex> lock(from->mu_);
      from->idle_.push_back(std::move(lane));
    }
  } borrowed{this, nullptr};
  {
    const std::lock_guard<std::mutex> lock(mu_);
    if (!idle_.empty()) {
      borrowed.lane = std::move(idle_.back());
      idle_.pop_back();
    }
  }
  if (borrowed.lane == nullptr)
    borrowed.lane = std::make_unique<Lane>();
  Lane& lane = *borrowed.lane;
  const auto submit = [&](const auto& steps) {
    const std::lock_guard<std::mutex> lock(device);
    const auto start = Clock::now();
    const bool before = session_->deferred();
    if (!session_->FlushPending(error))
      return false;
    session_->SetDeferred(true);
    bool ok = session_->RunKernelChain(steps, error);
    ok = session_->FlushPending(ok ? error : nullptr) && ok;
    session_->SetDeferred(before);
    *npu_ms +=
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return ok;
  };
  for (std::size_t first = 0; first < M; first += kQueue * kMaxRows) {
    const std::size_t rows = std::min(kQueue * kMaxRows, M - first);
    const auto used = [&](std::size_t chunk) {
      const std::size_t valid = std::min(kMaxRows, rows - chunk * kMaxRows);
      return (valid + kRowStep - 1) / kRowStep * kRowStep;
    };
    const std::size_t chunks = (rows + kMaxRows - 1) / kMaxRows;
    std::vector<std::pair<std::string, std::vector<const hrx::bo*>>> steps;
    for (std::size_t i = 0; i < chunks; ++i) {
      Io& io = lane[i];
      steps.push_back({Kernel(K, N, used(i), device, error), {}});
      if (steps.back().first.empty() ||
          !Reserve(&io, kMaxRows * K / 8 * 9, kMaxRows * N * 2, device, error))
        return false;
      // Views of the used bytes: cache maintenance covers a whole buffer.
      io.a_view = std::make_unique<hrx::bo>(*io.a, used(i) * K / 8 * 9, 0);
      io.c_view = std::make_unique<hrx::bo>(*io.c, used(i) * N * 2, 0);
      steps.back().second = {io.a_view.get(), w.bo.get(), io.c_view.get()};
    }
    PoolFor((chunks - 1) * kMaxRows + used(chunks - 1),
            [&](std::size_t r0, std::size_t r1) {
              for (std::size_t r = r0; r < r1; ++r)
                PackRow(r < rows ? a + (first + r) * K : nullptr, K,
                        r % kMaxRows, used(r / kMaxRows),
                        lane[r / kMaxRows].a->map<std::uint8_t*>());
            },
            16);
    for (std::size_t i = 0; i < chunks; ++i)
      lane[i].a_view->flush();
    if (!submit(steps))
      return false;
    for (std::size_t at = 0; at < rows; at += kMaxRows)
      lane[at / kMaxRows].c_view->invalidate();
    PoolFor(
        rows,
        [&](std::size_t r0, std::size_t r1) {
          for (std::size_t r = r0; r < r1; ++r)
            sink(first + r, lane[r / kMaxRows].c->map<const std::uint16_t*>() +
                                r % kMaxRows * N);
        },
        16);
  }
  return true;
}

}  // namespace mbufo::core::npu