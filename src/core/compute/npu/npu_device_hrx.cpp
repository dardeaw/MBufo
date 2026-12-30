// HrxSession implementation + real HrxBind/HrxDeviceName used when
// MBUFO_ENABLE_NPU. Build: only in libmbufo_npu (CMake option MBUFO_ENABLE_NPU,
// default OFF).

#include "src/core/compute/npu/npu_device_hrx.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>

namespace mbufo::core::npu {
namespace {

bool ReadBinaryBytes(const std::string& path, std::vector<std::uint8_t>* out,
                     std::string* error) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    if (error != nullptr)
      *error = "cannot open file: " + path;
    return false;
  }
  const auto sz = in.tellg();
  if (sz <= 0) {
    if (error != nullptr)
      *error = "empty file: " + path;
    return false;
  }
  out->resize(static_cast<std::size_t>(sz));
  in.seekg(0, std::ios::beg);
  if (!in.read(reinterpret_cast<char*>(out->data()), sz)) {
    if (error != nullptr)
      *error = "failed reading file: " + path;
    return false;
  }
  return true;
}

/// Rewrites the argument index of every DDR-patch op (0x81) of a txn instruction stream: idx -> map[idx]. Op sizes in
/// words: 0x00 write 6, 0x01 blockwrite (bytes at +3), 0x03 maskwrite (bytes at +6), 0x80 TCT / 0x81 patch (bytes at
/// +1); a patch keeps its argument index at +8. False when the stream has an op this does not know.
bool RemapPatchArgs(std::vector<std::uint32_t>* w, const std::vector<std::uint32_t>& map) {
  std::size_t i = 4;
  while (i < w->size()) {
    const std::uint32_t op = (*w)[i] & 0xffu;
    std::size_t n = 0;
    if (op == 0) n = 6;
    else if (op == 1 && i + 3 < w->size()) n = (*w)[i + 3] / 4;
    else if (op == 3 && i + 6 < w->size()) n = (*w)[i + 6] / 4;
    else if ((op == 0x80 || op == 0x81) && i + 1 < w->size()) n = (*w)[i + 1] / 4;
    if (n == 0 || i + n > w->size()) return false;
    if (op == 0x81) {
      if (n < 12 || (*w)[i + 8] >= map.size()) return false;
      (*w)[i + 8] = map[(*w)[i + 8]];
    }
    i += n;
  }
  return true;
}

}  // namespace

HrxSession::HrxSession(hrx::device dev, int index)
    : device_(std::move(dev)),
#if !defined(_WIN32)
      mgr_(device_npu2, &device_, false),
#endif
      index_(index) {
  const char* m = std::getenv("MBUFO_NPU_MACRO");
  const char* mf = std::getenv("MBUFO_NPU_MACRO_FFN");
  macro_on_ = (m != nullptr && m[0] == '1') || (mf != nullptr && mf[0] == '1');
  if (const char* tr = std::getenv("MBUFO_NPU_MACRO_TRACE")) macro_trace_ = tr[0] == '1';
  if (const char* sl = std::getenv("MBUFO_NPU_MACRO_SLOTS"))
    macro_slots_ = std::max<std::size_t>(4, static_cast<std::size_t>(std::atoi(sl)));
  if (const char* mx = std::getenv("MBUFO_NPU_MACRO_MAX"))
    macro_max_ = std::max<std::size_t>(2, static_cast<std::size_t>(std::atoi(mx)));
  if (const char* bc = std::getenv("MBUFO_NPU_BO_CAP"))
    bo_cap_ = std::max<std::size_t>(1, static_cast<std::size_t>(std::atoi(bc)));
#if defined(_WIN32)
  // A macro dispatch binds every distinct slot at once; never exceed the
  // Windows path-B BO table ABI cap (see bo_seen_ in the header).
  macro_slots_ = std::min(macro_slots_, bo_cap_);
#endif
}

namespace {

// The submission's BO table lists buffer objects; slices of one allocation
// (weight arenas, sliced staging buffers) share an entry.
bool SameBo(const hrx_buffer_ref_t& a, const hrx_buffer_ref_t& b) {
  return a.buffer == b.buffer;
}

bool BoSeenContains(const std::vector<hrx_buffer_ref_t>& seen,
                    const hrx_buffer_ref_t& b) {
  for (const auto& s : seen)
    if (SameBo(s, b))
      return true;
  return false;
}

}  // namespace

HrxSession::~HrxSession() {
  ClearIronKernels();
}

void ShutdownHrxDevice() {
  // Same teardown as hrx::Runtime::~Runtime, but leaving the object usable:
  // rt() re-runs ensure() because dev is null again.
  hrx::Runtime& r = hrx::Runtime::get();
  if (r.dev == nullptr || !hrx::runtime_owns_shutdown())
    return;
  if (r.stream != nullptr)
    hrx_stream_release(r.stream);
  r.stream = nullptr;
  hrx::hrx_report(hrx_gpu_shutdown(), "hrx_gpu_shutdown");
  hrx::runtime_owns_shutdown() = false;
  r.dev = nullptr;
  r.ok = false;
}

std::unique_ptr<HrxSession> HrxSession::Open(int index, std::string* error) {
  // HRX allows one process about 1 GiB of buffer objects unless told otherwise,
  // and the NPU models need far more than that once their weights are resident
  // (a 24-layer encoder with device-side biases already nears it; a 4B decoder
  // or a DiT does not fit). Raise the limit before the runtime starts, because
  // HRX reads it once. A value the operator set wins.
#if defined(_WIN32)
  if (std::getenv("HRX_MEM_POOL_BYTES") == nullptr) {
    _putenv_s("HRX_MEM_POOL_BYTES", "17179869184");
  }
#else
  ::setenv("HRX_MEM_POOL_BYTES", "17179869184", /*overwrite=*/0);
#endif
  try {
    std::unique_ptr<HrxSession> s(new HrxSession(hrx::device(index), index));
    if (!s->Sync(error))
      return nullptr;
    return s;
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error = std::string("HrxSession::Open: ") + e.what();
    return nullptr;
  }
}

bool HrxSession::RegisterXclbin(const std::string& name,
                                const std::string& path, std::string* error) {
#if defined(_WIN32)
  // Legacy xclbin-manager path (npu_utils) is Linux/amdxdna-only: its
  // header pulls in DRM ioctl UAPI. All current models use LoadIronKernel.
  (void)name;
  (void)path;
  if (error != nullptr) {
    *error = "RegisterXclbin: legacy xclbin manager unavailable on Windows";
  }
  return false;
#else
  if (name.empty() || path.empty()) {
    if (error != nullptr)
      *error = "RegisterXclbin: empty name or path";
    return false;
  }
  try {
    npu_app_manager* app = mgr_.register_xclbin(path);
    if (app == nullptr) {
      if (error != nullptr) {
        *error = "register_xclbin returned null for " + path;
      }
      return false;
    }
    apps_[name] = app;
    return true;
  } catch (const std::exception& e) {
    if (error != nullptr) {
      *error = std::string("RegisterXclbin(") + path + "): " + e.what();
    }
    return false;
  }
#endif
}

bool HrxSession::LoadIronKernel(const std::string& name,
                                const std::string& xclbin_path,
                                const std::string& insts_path,
                                std::string* error) {
  if (name.empty()) {
    if (error != nullptr)
      *error = "LoadIronKernel: empty name";
    return false;
  }
  std::vector<std::uint8_t> insts_bytes;
  if (!ReadBinaryBytes(insts_path, &insts_bytes, error))
    return false;
  if (insts_bytes.size() % sizeof(std::uint32_t) != 0) {
    if (error != nullptr) {
      *error =
          "LoadIronKernel: insts size not a multiple of 4 in " + insts_path;
    }
    return false;
  }
  std::vector<std::uint32_t> words(insts_bytes.size() / sizeof(std::uint32_t));
  std::memcpy(words.data(), insts_bytes.data(), insts_bytes.size());
  return LoadIronKernelWords(name, xclbin_path, words, error);
}

bool HrxSession::LoadIronKernelWords(const std::string& name,
                                     const std::string& xclbin_path,
                                     const std::vector<std::uint32_t>& words,
                                     std::string* error) {
  if (name.empty()) {
    if (error != nullptr)
      *error = "LoadIronKernel: empty name";
    return false;
  }
  // The overlay xclbin is shared by ~70 kernels and every macro stream: read
  // each file once. Hashing it per load dominated decode, which loads one
  // stream per position.
  struct CachedXclbin {
    std::vector<std::uint8_t> bytes;
#if defined(MBUFO_HRX_DIGEST_API)
    hrx::xclbin_digest digest;
#endif
  };
  static std::unordered_map<std::string, CachedXclbin> xclbin_cache;
  auto cached = xclbin_cache.find(xclbin_path);
  if (cached == xclbin_cache.end()) {
    std::vector<std::uint8_t> bytes;
    if (!ReadBinaryBytes(xclbin_path, &bytes, error))
      return false;
    CachedXclbin entry;
    entry.bytes = std::move(bytes);
#if defined(MBUFO_HRX_DIGEST_API)
    entry.digest = hrx::compute_xclbin_digest(entry.bytes);
#endif
    cached = xclbin_cache.emplace(xclbin_path, std::move(entry)).first;
  }
  const std::vector<std::uint8_t>& xclbin_bytes = cached->second.bytes;

  try {
    std::uint32_t ord = 0;
#if defined(MBUFO_HRX_DIGEST_API)
    // Windows SDK hrx_cpp (5-arg, digest) — see docs/WINDOWS_NPU_PORT.md.
    hrx_executable_t exe = hrx::build_executable(
        xclbin_bytes, cached->second.digest, words.data(), words.size(), &ord);
#else
    hrx_executable_t exe =
        hrx::build_executable(xclbin_bytes, words.data(), words.size(), &ord);
#endif
    if (exe == nullptr) {
      if (error != nullptr) {
        *error = "LoadIronKernel: hrx::build_executable failed for " + name +
                 " (" + xclbin_path + ")";
      }
      return false;
    }
    iron_kernels_[name] = HrxExecutable(exe, ord);
    iron_src_[name] = IronSrc{xclbin_path, words, name.rfind("macro#", 0) == 0};
    return true;
  } catch (const std::exception& e) {
    if (error != nullptr) {
      *error = std::string("LoadIronKernel(") + name + "): " + e.what();
    }
    return false;
  }
}

void HrxSession::UnloadIronKernel(const std::string& name) {
  (void)FlushPending(nullptr);
  iron_kernels_.erase(name);
  iron_src_.erase(name);
  macro_cache_.clear();
}

void HrxSession::ClearIronKernels() {
  (void)FlushPending(nullptr);
  iron_kernels_.clear();
  iron_src_.clear();
  macro_cache_.clear();
}

bool HrxSession::HasIronKernel(const std::string& name) const {
  return iron_kernels_.count(name) != 0u;
}

std::unique_ptr<hrx::ext::bo> HrxSession::AllocBo(std::size_t bytes,
                                                  std::string* error,
                                                  bool zero) {
  if (bytes == 0) {
    if (error != nullptr)
      *error = "AllocBo: zero byte allocation requested";
    return nullptr;
  }
  try {
    auto bo = std::make_unique<hrx::ext::bo>(device_, bytes);
    allocated_bytes_ += bytes;
    if (zero) {
      std::memset(bo->map<void*>(), 0, bytes);
      bo->flush();
    }
    return bo;
  } catch (const std::exception& e) {
    if (error != nullptr) {
      *error = std::string("AllocBo: ") + e.what() + " (" +
               std::to_string(bytes) + " bytes, " +
               std::to_string(allocated_bytes_ >> 20) +
               " MiB allocated through this session so far)";
    }
    return nullptr;
  }
}

std::unique_ptr<hrx::bo> HrxSession::ImportBo(void* host_ptr, std::size_t bytes,
                                              std::string* error) {
  if (host_ptr == nullptr || bytes == 0) {
    if (error != nullptr)
      *error = "ImportBo: null pointer or zero bytes";
    return nullptr;
  }
  hrx_allocator_t alloc = hrx_device_allocator(hrx::rt().dev);
  if (alloc == nullptr) {
    if (error != nullptr)
      *error = "ImportBo: no device allocator";
    return nullptr;
  }
  hrx_buffer_params_t params{};
  params.type = HRX_MEMORY_TYPE_HOST_VISIBLE | HRX_MEMORY_TYPE_HOST_CACHED |
                HRX_MEMORY_TYPE_DEVICE_VISIBLE;
  params.access = HRX_MEMORY_ACCESS_READ | HRX_MEMORY_ACCESS_WRITE;
  params.usage = HRX_BUFFER_USAGE_DEFAULT;
  params.queue_affinity = ~std::uint64_t{0};
  hrx_buffer_t hbuf = nullptr;
  const hrx_status_t st =
      hrx_allocator_import_buffer(alloc, params, host_ptr, bytes, &hbuf);
  if (!hrx_status_is_ok(st) || hbuf == nullptr) {
    if (error != nullptr) {
      *error = "ImportBo: hrx_allocator_import_buffer failed, status=" +
               std::to_string(static_cast<int>(hrx_status_code(st)));
    }
    return nullptr;
  }
  auto bo = std::make_unique<hrx::bo>();
  bo->hbuf_ = hbuf;
  bo->mapped_ = host_ptr;
  bo->size_ = bytes;
  bo->owns_ = true;
  bo->bind_offset_ = 0;
  return bo;
}

bool HrxSession::BoCapWouldExceed(
    const std::vector<hrx_buffer_ref_t>& binds) const {
  if (bo_cap_ == static_cast<std::size_t>(-1))
    return false;
  std::size_t distinct = bo_seen_.size();
  for (std::size_t i = 0; i < binds.size(); ++i) {
    const auto& b = binds[i];
    if (BoSeenContains(bo_seen_, b))
      continue;
    bool dup = false;
    for (std::size_t j = 0; j < i; ++j)
      if (SameBo(binds[j], b)) {
        dup = true;
        break;
      }
    if (!dup && ++distinct > bo_cap_)
      return true;
  }
  return false;
}

void HrxSession::BoNoteRecorded(const std::vector<hrx_buffer_ref_t>& binds) {
  for (const auto& b : binds)
    if (!BoSeenContains(bo_seen_, b))
      bo_seen_.push_back(b);
}

bool HrxSession::FlushForBoCap(const std::vector<hrx_buffer_ref_t>& binds,
                               std::string* error) {
  if (!BoCapWouldExceed(binds))
    return true;
  return FlushPending(error);
}

bool HrxSession::FlushPending(std::string* error) {
  if (!EmitMacroBuffer(error))
    return false;
  if (pending_.empty()) {
    bo_seen_.clear();
    return true;
  }
  const auto t0 = std::chrono::steady_clock::now();
  bool bad = hrx::hrx_report(hrx_stream_flush(hrx::rt().stream),
                             "HrxSession::FlushPending flush");
  bad = hrx::hrx_report(hrx_stream_wait(hrx::rt().stream),
                        "HrxSession::FlushPending wait") ||
        bad;
#if defined(_WIN32)
  if (bad) {
    bool replay_ok = true;
    for (const auto& orig : pending_) {
      if (orig.exe_ == nullptr) {
        replay_ok = false;
        break;
      }
      hrx_executable_retain(orig.exe_);
      hrx::run single(orig.exe_, orig.ord_);
      single.binds_ = orig.binds_;
      hrx::runlist rl;
      rl.add(std::move(single));
      rl.execute();
      if (rl.wait() != ERT_CMD_STATE_COMPLETED) {
        replay_ok = false;
        break;
      }
    }
    if (replay_ok) {
      bad = false;
      defer_ok_ = false;
    }
  }
#endif
  if (!bad) {
    for (auto& r : pending_)
      if (r.submitted_)
        hrx::hrx_mark_dispatched(r.binds_);
  }
  pending_.clear();
  pending_xclbin_.clear();
  bo_seen_.clear();
  unflushed_ = 0;
  ++chain_stats_.chains;
  chain_stats_.wall_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
  if (bad && error != nullptr)
    *error = "FlushPending: deferred dispatch failed";
  return !bad;
}

bool HrxSession::Kick(std::string* error) {
  if (!EmitMacroBuffer(error))
    return false;
  if (pending_.empty())
    return true;
  unflushed_ = 0;
  if (hrx::hrx_report(hrx_stream_flush(hrx::rt().stream), "HrxSession::Kick")) {
    if (error != nullptr)
      *error = "Kick: stream flush failed";
    return false;
  }
  bo_seen_.clear();  // flushed batch sealed its BO table
  return true;
}

bool HrxSession::RunKernelSync(const std::string& name,
                               const std::vector<const hrx::bo*>& bindings,
                               std::string* error) {
  static const bool defer_sync =
      std::getenv("MBUFO_NPU_NO_DEFER_SYNC") == nullptr;
  if (defer_ok_ && defer_sync) {
    // Never mix two different xclbins in one deferred stream batch (AMDXDNA KMQ hangs).
    const auto src_it = iron_src_.find(name);
    const std::string& xcl = (src_it != iron_src_.end()) ? src_it->second.xclbin : name;
    if (!pending_.empty() && !pending_xclbin_.empty() && pending_xclbin_ != xcl) {
      if (!FlushPending(error))
        return false;
    }
    pending_xclbin_ = xcl;
    // Deferred: record only. Caller must FlushPending before any host read
    // of a BO these dispatches touch (GDN mid-step reads enforce this).
    if (!RecordRun(name,
                   [&] {
                     std::vector<hrx_buffer_ref_t> b;
                     for (const hrx::bo* p : bindings)
                       if (p != nullptr) b.push_back({p->handle(), p->bind_offset_, p->size()});
                     return b;
                   }(),
                   error))
      return false;
    return true;
  }
  if (!FlushPending(error))
    return false;
  auto it = iron_kernels_.find(name);
  if (it == iron_kernels_.end() || it->second.exe == nullptr) {
    if (error != nullptr)
      *error = "RunKernelSync: unknown kernel " + name;
    return false;
  }
  try {
    hrx_executable_retain(it->second.exe);
    hrx::run r(it->second.exe, it->second.ordinal);
    for (const hrx::bo* b : bindings) {
      if (b == nullptr) {
        if (error != nullptr)
          *error = "RunKernelSync: null BO binding in " + name;
        return false;
      }
      r.add_binding(*b);
    }
    r.start();
    if (r.wait() != ERT_CMD_STATE_COMPLETED) {
      if (error != nullptr) {
        *error = "RunKernelSync: kernel execution failed for " + name;
      }
      return false;
    }
    return true;
  } catch (const std::exception& e) {
    if (error != nullptr) {
      *error = std::string("RunKernelSync(") + name + "): " + e.what();
    }
    return false;
  }
}

bool HrxSession::RecordRun(const std::string& name, const std::vector<hrx_buffer_ref_t>& binds,
                           std::string* error) {
  auto it = iron_kernels_.find(name);
  if (it == iron_kernels_.end() || it->second.exe == nullptr) {
    if (error != nullptr)
      *error = "RecordRun: unknown kernel " + name;
    return false;
  }
  if (!FlushForBoCap(binds, error))
    return false;
  hrx_executable_retain(it->second.exe);
  hrx::run r(it->second.exe, it->second.ordinal);
  r.binds_ = binds;
  if (!r.record()) {
    if (error != nullptr)
      *error = "RecordRun: record failed for " + name;
    return false;
  }
  BoNoteRecorded(binds);
  pending_.push_back(std::move(r));
  if (++unflushed_ >= 24) {
    unflushed_ = 0;
    if (hrx::hrx_report(hrx_stream_flush(hrx::rt().stream), "HrxSession deferred flush")) {
      if (error != nullptr)
        *error = "RecordRun: deferred flush failed";
      return false;
    }
    bo_seen_.clear();  // flushed batch sealed its BO table
  }
  return true;
}

bool HrxSession::EmitMacroBuffer(std::string* error, const std::string& why) {
  if (macro_buf_.empty())
    return true;
  std::vector<MacroStep> buf;
  buf.swap(macro_buf_);
  std::size_t i = 0;
  while (i < buf.size()) {
    // longest run starting at i from one xclbin that fits the slot budget
    const std::string& xcl = iron_src_[buf[i].name].xclbin;
    std::vector<hrx_buffer_ref_t> slots;
    std::vector<std::vector<std::uint32_t>> maps;
    std::size_t j = i;
    for (; j < buf.size(); ++j) {
      if (iron_src_[buf[j].name].xclbin != xcl)
        break;
      std::vector<std::uint32_t> m;
      std::vector<hrx_buffer_ref_t> grown = slots;
      for (const auto& b : buf[j].binds) {
        std::size_t k = 0;
        for (; k < grown.size(); ++k)
          if (grown[k].buffer == b.buffer && grown[k].offset == b.offset && grown[k].length == b.length)
            break;
        if (k == grown.size())
          grown.push_back(b);
        m.push_back(static_cast<std::uint32_t>(k));
      }
      if (grown.size() > macro_slots_ && j > i)
        break;
      slots = std::move(grown);
      maps.push_back(std::move(m));
    }
    const std::size_t n = j - i;
    if (macro_trace_) {
      std::string line = "[macro] why=" + (j < buf.size() ? std::string("slots/xclbin") : why) + " n=" + std::to_string(n) + " :";
      for (std::size_t q = 0; q < n; ++q) line += " " + buf[i + q].name;
      std::fprintf(stderr, "%s\n", line.c_str());
    }
    if (n < 2) {
      if (!RecordRun(buf[i].name, buf[i].binds, error))
        return false;
      i += 1;
      continue;
    }
    std::string key;
    for (std::size_t q = 0; q < n; ++q) {
      key += buf[i + q].name;
      for (std::uint32_t m : maps[q])
        key += "," + std::to_string(m);
      key += ';';
    }
    auto hit = macro_cache_.find(key);
    if (hit == macro_cache_.end()) {
      std::vector<std::uint32_t> merged;
      bool ok = true;
      std::uint32_t ops = 0;
      for (std::size_t q = 0; q < n && ok; ++q) {
        std::vector<std::uint32_t> w = iron_src_[buf[i + q].name].words;
        ok = w.size() > 4 && RemapPatchArgs(&w, maps[q]);
        if (!ok)
          break;
        if (merged.empty())
          merged.assign(w.begin(), w.begin() + 4);
        ops += w[2];
        merged.insert(merged.end(), w.begin() + 4, w.end());
      }
      std::string name = "macro#" + std::to_string(macro_seq_++);
      if (ok) {
        merged[2] = ops;
        merged[3] = static_cast<std::uint32_t>(merged.size() * 4);
        ok = LoadIronKernelWords(name, xcl, merged, nullptr);
      }
      if (!ok) {
        macro_cache_[key] = "";  // do not retry; run the steps one by one
      } else {
        macro_cache_[key] = name;
      }
      hit = macro_cache_.find(key);
    }
    if (hit->second.empty()) {
      for (std::size_t q = 0; q < n; ++q)
        if (!RecordRun(buf[i + q].name, buf[i + q].binds, error))
          return false;
    } else {
      ++macro_streams_;
      macro_ops_ += n;
      auto& pk = chain_stats_.per_kernel[hit->second];
      ++pk.first;
      chain_stats_.dispatches += 0;
      if (!RecordRun(hit->second, slots, error))
        return false;
    }
    i = j;
  }
  return true;
}

bool HrxSession::RunKernelChain(
    const std::vector<std::pair<std::string, std::vector<const hrx::bo*>>>&
        steps,
    std::string* error) {
  if (steps.empty())
    return true;
  if (!defer_ok_ && !FlushPending(error))
    return false;
  try {
    hrx::runlist rl;
    const auto t_chain0 = std::chrono::steady_clock::now();
    // Windows path-B BO table cap (see bo_seen_): flush the runlist before
    // a step would push its distinct BO count past the cap. Stream order
    // preserves the chain's data dependencies across submissions.
    std::vector<hrx_buffer_ref_t> rl_seen;
    std::size_t rl_steps = 0;
    const auto flush_rl = [&]() -> bool {
      if (rl_steps == 0)
        return true;
      rl.execute();
      const auto st = rl.wait();
      ++chain_stats_.chains;
      chain_stats_.wall_ms += std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_chain0)
                                  .count();
      if (st != ERT_CMD_STATE_COMPLETED) {
        if (error != nullptr)
          *error = "RunKernelChain: chain execution failed";
        return false;
      }
      rl = hrx::runlist{};
      rl_seen.clear();
      rl_steps = 0;
      return true;
    };
    for (const auto& [name, bindings] : steps) {
      if (std::getenv("MBUFO_NPU_BO_DEBUG") != nullptr)
        std::fprintf(stderr,
                     "[bo-cap] step=%s binds=%zu defer=%d macro=%d seen=%zu pending=%zu\n",
                     name.c_str(), bindings.size(), defer_ok_ ? 1 : 0,
                     macro_on_ ? 1 : 0, bo_seen_.size(), pending_.size());
      auto& pk = chain_stats_.per_kernel[name];
      ++pk.first;
      ++chain_stats_.dispatches;
      if (name != last_kernel_) {
        ++pk.second;
        ++chain_stats_.transitions;
        last_kernel_ = name;
      }
      auto it = iron_kernels_.find(name);
      if (it == iron_kernels_.end() || it->second.exe == nullptr) {
        if (error != nullptr)
          *error = "RunKernelChain: unknown kernel " + name;
        return false;
      }
      if (defer_ok_ && macro_on_) {
        const auto src = iron_src_.find(name);
        if (src != iron_src_.end() && !src->second.macro) {
          MacroStep ms;
          ms.name = name;
          for (const hrx::bo* b : bindings) {
            if (b == nullptr) {
              if (error != nullptr)
                *error = "RunKernelChain: null BO binding in " + name;
              return false;
            }
            ms.binds.push_back({b->handle(), b->bind_offset_, b->size()});
          }
          macro_buf_.push_back(std::move(ms));
          if (macro_buf_.size() >= macro_max_ && !EmitMacroBuffer(error, "cap"))
            return false;
          continue;
        }
        if (!EmitMacroBuffer(error, "break by " + name))
          return false;
      }
      std::vector<hrx_buffer_ref_t> binds;
      binds.reserve(bindings.size());
      for (const hrx::bo* b : bindings) {
        if (b == nullptr) {
          if (error != nullptr) {
            *error = "RunKernelChain: null BO binding in " + name;
          }
          return false;
        }
        binds.push_back({b->handle(), b->bind_offset_, b->size()});
      }
      hrx_executable_retain(it->second.exe);
      hrx::run r(it->second.exe, it->second.ordinal);
      for (const hrx::bo* b : bindings)
        r.add_binding(*b);
      if (defer_ok_) {
        if (!FlushForBoCap(binds, error))
          return false;
        if (!r.record()) {
          if (error != nullptr)
            *error = "RunKernelChain: deferred record failed for " + name;
          return false;
        }
        BoNoteRecorded(binds);
        pending_.push_back(std::move(r));
        if (++unflushed_ >= 24) {
          unflushed_ = 0;
          if (hrx::hrx_report(hrx_stream_flush(hrx::rt().stream),
                              "HrxSession deferred flush")) {
            if (error != nullptr)
              *error = "RunKernelChain: deferred flush failed";
            return false;
          }
          bo_seen_.clear();  // flushed batch sealed its BO table
        }
        continue;
      }
      if (bo_cap_ != static_cast<std::size_t>(-1) && binds.size() > bo_cap_) {
        // Single dispatch wider than the path-B runlist BO cap (e.g.
        // q8_gemv4_kv's 12 bindings): submit it alone via the stream,
        // whose per-dispatch BO table is not the runlist's.
        if (!flush_rl())
          return false;
        if (!r.record()) {
          if (error != nullptr)
            *error = "RunKernelChain: oversized-step record failed for " + name;
          return false;
        }
        pending_.push_back(std::move(r));
        if (!FlushPending(error))
          return false;
        continue;
      }
      if (bo_cap_ != static_cast<std::size_t>(-1) && rl_steps > 0) {
        std::size_t distinct = rl_seen.size();
        for (std::size_t i = 0; i < binds.size(); ++i) {
          const auto& b = binds[i];
          if (BoSeenContains(rl_seen, b))
            continue;
          bool dup = false;
          for (std::size_t j = 0; j < i; ++j)
            if (SameBo(binds[j], b)) {
              dup = true;
              break;
            }
          if (!dup)
            ++distinct;
        }
        if (distinct > bo_cap_ && !flush_rl())
          return false;
      }
      for (const auto& b : binds)
        if (!BoSeenContains(rl_seen, b))
          rl_seen.push_back(b);
      rl.add(std::move(r));
      ++rl_steps;
    }
    if (defer_ok_)
      return true;
    return flush_rl();
  } catch (const std::exception& e) {
    if (error != nullptr) {
      *error = std::string("RunKernelChain: ") + e.what();
    }
    return false;
  }
}

bool HrxSession::Sync(std::string* error) {
  if (!FlushPending(error))
    return false;
  if (hrx::hrx_report(hrx_device_synchronize(hrx::rt().dev),
                      "HrxSession::Sync")) {
    if (error != nullptr) {
      *error = "hrx_device_synchronize reported an error (see stderr)";
    }
    return false;
  }
  return true;
}

#if !defined(_WIN32)
npu_app_manager* HrxSession::App(const std::string& name) {
  auto it = apps_.find(name);
  return it != apps_.end() ? it->second : nullptr;
}

bool HrxSession::HasApp(const std::string& name) const {
  return apps_.count(name) != 0u;
}
#endif

std::string HrxSession::device_info() const {
  try {
    return device_.get_info<hrx::info::device::name>();
  } catch (...) {
    return std::string{};
  }
}

bool HrxBind(std::string* error) {
  auto s = HrxSession::Open(0, error);
  if (!s)
    return false;
  const std::string info = s->device_info();
  if (info.empty()) {
    if (error != nullptr) {
      *error = "HrxBind: HRX device opened/synced but device_info() is empty";
    }
    return false;
  }
  return true;
}

std::string HrxDeviceName(std::string* error) {
  auto s = HrxSession::Open(0, error);
  if (!s)
    return {};
  return s->device_info();
}

}  // namespace mbufo::core::npu
