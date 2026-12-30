// Minimal synchronous MikeGemm over the XRT backend C ABI table.
// Buffers are hipHostMallocMapped pinned memory imported into the NPU
// (userptr): the GPU encodes operands into them in place and decodes
// results out of them, so staging needs no copies.

#include "src/core/compute/npu/mike/mike_npu_gemm.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include "src/core/compute/npu/mike/xrt_backend.hpp"

namespace mbufo::core::npu::mike {
namespace {

constexpr unsigned kOpcode = 3;
constexpr std::size_t kBytesPer8 = 9;

bool ReadFileWords(const std::string& path, std::vector<char>* out,
                   std::string* error) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    if (error != nullptr)
      *error = "instruction file not readable: " + path;
    return false;
  }
  const auto size = static_cast<std::size_t>(file.tellg());
  file.seekg(0);
  out->resize(size);
  if (size > 0 && !file.read(out->data(), static_cast<std::streamsize>(size))) {
    if (error != nullptr)
      *error = "short read: " + path;
    return false;
  }
  return true;
}

}  // namespace

struct MikeGemm::Impl {
  const GufoNpuXrt* api{nullptr};
  void* device{nullptr};
  void* program{nullptr};
  struct Buffer {
    void* host{nullptr};  // pinned, GPU-visible
    void* bo{nullptr};    // imported XRT buffer
    std::size_t bytes{0};
  };
  std::vector<Buffer> buffers;
  struct Program {
    void* bo{nullptr};  // instruction buffer
    std::uint32_t words{0};
  };
  std::vector<Program> programs;  // [0] is the Create() insts

  ~Impl() {
    for (auto& b : buffers) {
      if (b.bo != nullptr && api != nullptr)
        api->buffer_close(b.bo);
      if (b.host != nullptr)
        (void)hipHostFree(b.host);
    }
    for (auto& pr : programs) {
      if (pr.bo != nullptr && api != nullptr)
        api->buffer_close(pr.bo);
    }
    if (program != nullptr && api != nullptr)
      api->program_close(program);
    if (device != nullptr && api != nullptr)
      api->device_close(device);
  }
};

namespace {

bool LoadProgram(MikeGemm::Impl& impl, const std::string& insts,
                 std::string* error) {
  std::vector<char> words;
  if (!ReadFileWords(insts, &words, error))
    return false;
  void* bo = nullptr;
  std::byte* map = nullptr;
  if (const char* e = impl.api->buffer_allocate(impl.program, words.size(), 1,
                                                1, &bo, &map)) {
    if (error != nullptr)
      *error = std::string("insts alloc: ") + e;
    return false;
  }
  std::memcpy(map, words.data(), words.size());
  if (const char* e = impl.api->buffer_sync(bo, 1, words.size(), 0)) {
    if (error != nullptr)
      *error = std::string("insts sync: ") + e;
    impl.api->buffer_close(bo);
    return false;
  }
  impl.programs.push_back(MikeGemm::Impl::Program{
      bo, static_cast<std::uint32_t>(words.size() / 4)});
  return true;
}

}  // namespace

MikeGemm::~MikeGemm() = default;

std::unique_ptr<MikeGemm> MikeGemm::Create(const Config& config,
                                           std::string* error) {
  auto fail = [&](const std::string& m) -> std::unique_ptr<MikeGemm> {
    if (error != nullptr)
      *error = m;
    return nullptr;
  };
  auto gemm = std::unique_ptr<MikeGemm>(new MikeGemm());
  gemm->config_ = config;
  gemm->impl_ = std::make_unique<Impl>();
  Impl& i = *gemm->impl_;
  i.api = gufo_npu_xrt();
  if (i.api == nullptr || i.api->version != GUFO_NPU_XRT_VERSION) {
    return fail("NPU XRT backend unavailable or version mismatch");
  }
  if (const char* e = i.api->device_open(0, &i.device)) {
    return fail(std::string("cannot open the NPU: ") + e);
  }
  const char* kernel_name = nullptr;
  if (const char* e = i.api->program_load(i.device, config.xclbin.c_str(), "",
                                          &i.program, &kernel_name)) {
    return fail(std::string("cannot load NPU program: ") + e);
  }
  if (!LoadProgram(i, config.insts, error)) {
    return nullptr;
  }
  return gemm;
}

int MikeGemm::AddProgram(const std::string& insts, std::string* error) {
  if (!LoadProgram(*impl_, insts, error))
    return -1;
  return static_cast<int>(impl_->programs.size()) - 1;
}

std::size_t MikeGemm::ABytes(std::uint32_t k) const noexcept {
  return std::size_t{config_.tokens} * k / 8 * kBytesPer8;
}

std::size_t MikeGemm::BBytes(std::uint32_t k) const noexcept {
  return std::size_t{k} * config_.n / 8 * kBytesPer8;
}

std::size_t MikeGemm::CBytes() const noexcept {
  return std::size_t{config_.tokens} * config_.n / 8 * kBytesPer8;
}

int MikeGemm::NewBuffer(std::size_t bytes, std::string* error) {
  Impl& i = *impl_;
  void* host = nullptr;
  if (hipHostMalloc(&host, bytes, hipHostMallocMapped) != hipSuccess) {
    if (error != nullptr)
      *error = "hipHostMalloc failed for an NPU buffer";
    return -1;
  }
  void* bo = nullptr;
  if (const char* e = i.api->buffer_import(
          i.program, static_cast<std::byte*>(host), bytes, 3, &bo)) {
    if (error != nullptr)
      *error = std::string("NPU buffer import failed: ") + e;
    (void)hipHostFree(host);
    return -1;
  }
  i.buffers.push_back(Impl::Buffer{host, bo, bytes});
  return static_cast<int>(i.buffers.size()) - 1;
}

void* MikeGemm::Host(int id) const {
  return impl_->buffers.at(id).host;
}

void* MikeGemm::Device(int id) const {
  void* dev = nullptr;
  if (hipHostGetDevicePointer(&dev, impl_->buffers.at(id).host, 0) !=
      hipSuccess) {
    return nullptr;
  }
  return dev;
}

void MikeGemm::SyncToDevice(int id) {
  Impl::Buffer& b = impl_->buffers.at(id);
  (void)impl_->api->buffer_sync(b.bo, 1, b.bytes, 0);
}

void MikeGemm::SyncFromDevice(int id) {
  Impl::Buffer& b = impl_->buffers.at(id);
  (void)impl_->api->buffer_sync(b.bo, 0, b.bytes, 0);
}

bool MikeGemm::SubmitAsync(int a_id, const int* b_ids, const int* c_ids,
                           int count, int program,
                           std::vector<AsyncRun>* out_runs,
                           std::string* error) {
  Impl& i = *impl_;
  if (program < 0 || program >= static_cast<int>(i.programs.size()) ||
      out_runs == nullptr) {
    if (error != nullptr)
      *error = "MikeGemm: bad program id";
    return false;
  }
  const Impl::Program& pr = i.programs[program];
  out_runs->clear();
  for (int n = 0; n < count; ++n) {
    void* bufs[3] = {i.buffers[a_id].bo, i.buffers[b_ids[n]].bo,
                     i.buffers[c_ids[n]].bo};
    void* run = nullptr;
    if (const char* e = i.api->run_start(i.program, kOpcode, 1, pr.bo, pr.words,
                                         3, bufs, 3, &run)) {
      if (error != nullptr)
        *error = std::string("NPU run start failed: ") + e;
      return false;
    }
    out_runs->push_back(AsyncRun{run, Device(c_ids[n])});
  }
  return true;
}

bool MikeGemm::WaitRuns(const AsyncRun* runs, int count, std::string* error) {
  Impl& i = *impl_;
  for (int n = 0; n < count; ++n) {
    int state = -1;
    const char* e = i.api->run_wait(runs[n].handle, &state);
    i.api->run_close(runs[n].handle, state != -1 ? 1 : 0);
    if (e != nullptr || state != i.api->completed_state) {
      if (error != nullptr) {
        *error = std::string("NPU run failed: ") +
                 (e != nullptr ? e : "state=" + std::to_string(state));
      }
      return false;
    }
  }
  return true;
}

bool MikeGemm::Run(int a_id, const int* b_ids, const int* c_ids, int count,
                   int program, std::string* error) {
  std::vector<AsyncRun> runs;
  if (!SubmitAsync(a_id, b_ids, c_ids, count, program, &runs, error))
    return false;
  return WaitRuns(runs.data(), count, error);
}

}  // namespace mbufo::core::npu::mike
