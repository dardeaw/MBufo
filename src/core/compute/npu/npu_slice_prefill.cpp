// NPU slice assist for batched prefill GEMMs (off by default).
//
// Splits output rows of one QuantGemmPrefill call: the leading 1024-col
// slices run on the XDNA2 via NpuQuantGemmEngine (Q8-BFP16 packed weights),
// the remaining rows stay on the GPU through the unchanged GEMM path.
// Column sets are disjoint, so the split is mathematically identical to
// the unsliced call. Any failure before the NPU result is committed falls
// back to the plain GPU path with `y` untouched by this helper.
//
// Enable with ConfigureNpuSlices.
#if defined(MBUFO_ENABLE_NPU)

#include "src/core/compute/gemm/gemm.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"
#if defined(MBUFO_NPU_MIKE_XRT)
#include <map>

#include "src/core/compute/npu/mike/mike_npu_gemm.hpp"
#endif
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"

namespace mbufo::core::compute::gemm {
namespace {

NpuSliceConfig g_config;

struct SliceState {
  core::npu::NpuQuantGemmEngine* engine{nullptr};
  bool ok{false};
  bool logged_fail{false};
  bool staged_dead{false};  // import unsupported on this driver: use FillRow
  int slices{0};
  std::uint32_t mintokens{1536};
  std::mutex mu;
  std::unordered_map<const void*, std::unique_ptr<core::npu::QuantWeightMatrix>>
      packed;
#if defined(MBUFO_NPU_MIKE_XRT)
  core::npu::mike::MikeGemm* mike{nullptr};  // process-lifetime, never freed
  bool mike_tried{false};
  bool mike_ok{false};
  std::string mike_dir;
  std::mutex mike_mu;
  std::map<std::uint32_t, int>
      mike_programs;  // K -> program id (-1 = unavailable)
  std::map<std::uint32_t, std::vector<int>>
      mike_a_pools;                           // K -> rotating A buffers
  std::vector<std::vector<int>> mike_c_pool;  // rotating C buffer groups
  std::uint64_t mike_seq{0};                  // submit counter (pool rotation)
  using MikeKey = std::pair<const void*, std::pair<std::size_t, std::size_t>>;
  std::map<MikeKey, std::vector<int>>
      mike_packed;  // (w, {S,K}) -> weight buffer ids
#endif
};

const char* KernelDir() {
  if (const char* d = std::getenv("MBUFO_NPU_KERNELS_DIR"); d && d[0])
    return d;
  return "C:/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm";
}

SliceState& GetState() {
  static SliceState st;
  static std::once_flag once;
  std::call_once(once, [] {
    st.slices = g_config.slices;
    st.mintokens = g_config.min_tokens;
    if (st.slices > 0) {
      auto* eng = new core::npu::NpuQuantGemmEngine();
      std::string err;
      if (eng->Init(KernelDir(), &err)) {
        st.engine = eng;
        st.ok = true;
        std::fprintf(stderr,
                     "[npu-slice] prefill slice assist on: slices=%d "
                     "mintokens=%u kernels=%s\n",
                     st.slices, st.mintokens, KernelDir());
      } else {
        std::fprintf(stderr,
                     "[npu-slice] engine init failed: %s (slice assist off)\n",
                     err.c_str());
        delete eng;
      }
    }
  });
  return st;
}

// Q8_0 row dequantize: blocks of 32 int8 with one fp16 scale.
void DequantQ8RowInline(const std::uint8_t* src, float* dst, std::size_t k) {
  for (std::size_t b = 0; b < k / 32; ++b) {
    const std::uint8_t* blk = src + b * 34;
    std::uint16_t sb = static_cast<std::uint16_t>(blk[0] | (blk[1] << 8));
    __half sh;
    std::memcpy(&sh, &sb, sizeof(sh));
    const float scale = __half2float(sh);
    const std::int8_t* q = reinterpret_cast<const std::int8_t*>(blk + 2);
    for (int i = 0; i < 32; ++i)
      dst[b * 32 + i] = scale * static_cast<float>(q[i]);
  }
}

core::npu::QuantWeightMatrix* PackRows(const void* w, std::size_t row_bytes,
                                       std::size_t S, std::size_t k,
                                       hipStream_t stream) {
  SliceState& st = GetState();
  if (!st.ok)
    return nullptr;
  std::lock_guard<std::mutex> lk(st.mu);
  auto it = st.packed.find(w);
  if (it != st.packed.end())
    return it->second.get();
  std::vector<std::uint8_t> packed_bytes(S * row_bytes);
  if (hipMemcpyAsync(packed_bytes.data(), static_cast<const std::uint8_t*>(w),
                     packed_bytes.size(), hipMemcpyDeviceToHost,
                     stream) != hipSuccess ||
      hipStreamSynchronize(stream) != hipSuccess) {
    st.packed[w] = nullptr;
    return nullptr;
  }
  std::vector<float> host(S * k);
  for (std::size_t r = 0; r < S; ++r) {
    DequantQ8RowInline(packed_bytes.data() + r * row_bytes, host.data() + r * k,
                       k);
  }
  auto mat = std::make_unique<core::npu::QuantWeightMatrix>();
  std::string err;
  if (!st.engine->PackMatrixNK(host.data(), S, k,
                               core::npu::NpuQuantMode::kQ8Bfp16, true,
                               mat.get(), &err)) {
    std::fprintf(stderr,
                 "[npu-slice] pack failed (%s): slice off for this tensor\n",
                 err.c_str());
    st.packed[w] = nullptr;
    return nullptr;
  }
  auto* raw = mat.get();
  st.packed[w] = std::move(mat);
  std::fprintf(stderr, "[npu-slice] packed %zu cols x %zu (Q8_0)\n", S, k);
  return raw;
}

template<typename T>
bool GrowPinned(T*& ptr, std::size_t& cap, std::size_t need) {
  if (need <= cap)
    return true;
  if (ptr)
    hipFreeHost(ptr);
  ptr = nullptr;
  cap = 0;
  if (hipHostMalloc(&ptr, need * sizeof(T), hipHostMallocDefault) !=
      hipSuccess) {
    return false;
  }
  cap = need;
  return true;
}

thread_local bool in_slice = false;
thread_local SliceBankCtx* active_bank_ctx = nullptr;

}  // namespace

#if defined(MBUFO_NPU_MIKE_XRT)
namespace mike_detail {

inline bool MikeInitOnce(SliceState& st) {
  std::lock_guard<std::mutex> lk(st.mike_mu);
  if (st.mike_tried)
    return st.mike_ok;
  st.mike_tried = true;
  st.mike_dir = g_config.xrt_kernel_dir;
  namespace mike = core::npu::mike;
  mike::MikeGemm::Config cfg;
  cfg.xclbin = st.mike_dir + "/final_4096xKx1024_128x64x128.xclbin";
  cfg.insts = st.mike_dir + "/insts_2048x2304x1024_128x64x128.txt";
  cfg.tokens = 2048;
  cfg.k = 2304;
  cfg.n = 1024;
  std::string err;
  auto created = mike::MikeGemm::Create(cfg, &err);
  if (!created) {
    std::fprintf(stderr, "[npu-slice] mike device unavailable: %s (HRX path)\n",
                 err.c_str());
    return false;
  }
  st.mike = created.release();  // process-lifetime singleton
  st.mike_programs[2304] = 0;
  st.mike_ok = true;
  std::fprintf(stderr, "[npu-slice] mike device on: dir=%s\n",
               st.mike_dir.c_str());
  return true;
}

inline int MikeProgramFor(SliceState& st, std::uint32_t k) {
  std::lock_guard<std::mutex> lk(st.mike_mu);
  auto it = st.mike_programs.find(k);
  if (it != st.mike_programs.end())
    return it->second;
  const std::string insts =
      st.mike_dir + "/insts_2048x" + std::to_string(k) + "x1024_128x64x128.txt";
  std::string err;
  const int id = st.mike->AddProgram(insts, &err);
  st.mike_programs[k] = id;
  if (id < 0) {
    std::fprintf(stderr, "[npu-slice] mike program for K=%u unavailable: %s\n",
                 k, err.c_str());
  }
  return id;
}

inline std::vector<int> PackMikeWeights(SliceState& st, const void* w,
                                        std::size_t S, std::size_t k,
                                        hipStream_t stream) {
  namespace mike = core::npu::mike;
  std::lock_guard<std::mutex> lk(st.mike_mu);
  const SliceState::MikeKey key{w, {S, k}};
  auto it = st.mike_packed.find(key);
  if (it != st.mike_packed.end())
    return it->second;
  std::vector<int> ids;
  for (std::size_t r0 = 0; r0 < S; r0 += 1024) {
    std::string err;
    const int id = st.mike->NewBuffer(
        st.mike->BBytes(static_cast<std::uint32_t>(k)), &err);
    if (id < 0) {
      std::fprintf(stderr, "[npu-slice] mike weight buffer failed: %s\n",
                   err.c_str());
      return {};
    }
    mike::EncodeWeights(
        w, static_cast<std::uint32_t>(k), static_cast<std::uint32_t>(r0), 1024,
        static_cast<std::uint32_t>(k), 0, static_cast<std::uint32_t>(k),
        st.mike->Device(id), stream);
    ids.push_back(id);
  }
  if (hipStreamSynchronize(stream) != hipSuccess)
    return {};
  for (const int id : ids)
    st.mike->SyncToDevice(id);
  st.mike_packed[key] = ids;
  std::fprintf(stderr, "[npu-slice] mike packed %zu cols x %zu (Q8_0)\n", S, k);
  return ids;
}

}  // namespace mike_detail
#endif  // defined(MBUFO_NPU_MIKE_XRT)

void ConfigureNpuSlices(NpuSliceConfig config) {
  g_config = std::move(config);
}

bool NpuSlicesDeferred() {
  return g_config.deferred;
}

bool TryNpuSlicePrefill(const void* w, int type, const __half* x16, float* y,
                        std::size_t batch, std::size_t m, std::size_t k,
                        __half* wdq_scratch, std::size_t wdq_bytes,
                        hipStream_t stream) {
  SliceState& st = GetState();
  if (!st.ok || st.slices <= 0 || in_slice)
    return false;
  if (type != static_cast<int>(GgmlType::kQ8_0))
    return false;
  if (batch < st.mintokens || m < 1024 || (k % 256) != 0)
    return false;
  const std::size_t S = std::min<std::size_t>(
      static_cast<std::size_t>(st.slices) * 1024, (m / 1024) * 1024);
  if (S == 0)
    return false;
  // S == m (full offload) is allowed for the Mike device path below;
  // the HRX paths still require a GPU remainder and re-check.
  const std::size_t row_bytes = DequantRowBytes(type, k);
  if (row_bytes == 0)
    return false;
#if defined(MBUFO_NPU_MIKE_XRT)
  if (type == static_cast<int>(GgmlType::kQ8_0) && batch <= 2048 &&
      (k % 64) == 0) {
    namespace mike = core::npu::mike;
    const bool want_mike = !g_config.xrt_kernel_dir.empty();
    if (want_mike && mike_detail::MikeInitOnce(st)) {
      const int prog =
          mike_detail::MikeProgramFor(st, static_cast<std::uint32_t>(k));
      if (prog >= 0) {
        const std::vector<int> b_ids =
            mike_detail::PackMikeWeights(st, w, S, k, stream);
        const std::size_t nslices = b_ids.size();
        if (nslices > 0) {
          int a_id = -1;
          std::vector<int> c_ids;
          {
            std::lock_guard<std::mutex> lk(st.mike_mu);
            auto& apools = st.mike_a_pools[static_cast<std::uint32_t>(k)];
            while (apools.size() < 4) {
              std::string err;
              const int id = st.mike->NewBuffer(
                  st.mike->ABytes(static_cast<std::uint32_t>(k)), &err);
              if (id < 0)
                break;
              apools.push_back(id);
            }
            if (!apools.empty())
              a_id = apools[st.mike_seq % apools.size()];
            if (st.mike_c_pool.empty()) {
              for (int g = 0; g < 4; ++g) {
                std::vector<int> grp;
                for (int i2 = 0; i2 < 4; ++i2) {
                  std::string err;
                  const int id = st.mike->NewBuffer(st.mike->CBytes(), &err);
                  if (id < 0)
                    break;
                  grp.push_back(id);
                }
                if (grp.size() < 4)
                  break;
                st.mike_c_pool.push_back(std::move(grp));
              }
            }
            if (!st.mike_c_pool.empty()) {
              const auto& grp =
                  st.mike_c_pool[st.mike_seq % st.mike_c_pool.size()];
              if (grp.size() >= nslices) {
                c_ids.assign(grp.begin(), grp.begin() + nslices);
              }
            }
            ++st.mike_seq;
          }
          if (a_id >= 0 && c_ids.size() >= nslices) {
            thread_local float* mike_tmp = nullptr;
            thread_local std::size_t mike_tmp_cap = 0;
            if (batch * (m - S) > mike_tmp_cap) {
              if (mike_tmp)
                hipFree(mike_tmp);
              mike_tmp = nullptr;
              mike_tmp_cap = 0;
              if (hipMalloc(&mike_tmp, batch * (m - S) * sizeof(float)) ==
                  hipSuccess) {
                mike_tmp_cap = batch * (m - S);
              }
            }
            thread_local hipEvent_t mike_ev = nullptr;
            if (mike_tmp_cap >= batch * (m - S) &&
                (mike_ev != nullptr ||
                 hipEventCreateWithFlags(&mike_ev, hipEventDisableTiming) ==
                     hipSuccess)) {
              namespace mm = mike;
              mm::EncodeActivations(x16, k, static_cast<std::uint32_t>(batch),
                                    static_cast<std::uint32_t>(k), 0,
                                    static_cast<std::uint32_t>(k),
                                    st.mike->Device(a_id), stream);
              hipEventRecord(mike_ev, stream);
              in_slice = true;
              const quant::Status gst =
                  S < m ? QuantGemmPrefill(static_cast<const std::uint8_t*>(w) +
                                               S * row_bytes,
                                           type, x16, mike_tmp, batch, m - S, k,
                                           wdq_scratch, wdq_bytes, stream)
                        : quant::Status::kOk;  // full offload: no remainder
              bool done = false;
              if (gst == quant::Status::kOk &&
                  hipEventSynchronize(mike_ev) == hipSuccess) {
                st.mike->SyncToDevice(a_id);
                std::string err;
                if (active_bank_ctx != nullptr && nslices <= 4) {
                  // Deferred (bank) mode: submit async, record the job,
                  // launch the remainder copy now; decode happens when
                  // the engine drains the ctx at its join point.
                  std::vector<mike::MikeGemm::AsyncRun> runs;
                  if (st.mike->SubmitAsync(a_id, b_ids.data(), c_ids.data(),
                                           static_cast<int>(nslices), prog,
                                           &runs, &err)) {
                    SlicePendingJob job;
                    job.owner = st.mike;
                    job.run_count = static_cast<int>(nslices);
                    for (std::size_t si = 0; si < nslices; ++si) {
                      job.runs[si] = runs[si].handle;
                      job.c_dev[si] = runs[si].c_device;
                      job.c_buffer_id[si] = c_ids[si];
                    }
                    job.y = y;
                    job.batch = static_cast<std::uint32_t>(batch);
                    job.m = static_cast<std::uint32_t>(m);
                    job.col0 = 0;
                    job.cols = static_cast<std::uint32_t>(S);
                    job.stream = stream;
                    active_bank_ctx->jobs.push_back(job);
                    if (S >= m ||
                        hipMemcpy2DAsync(y + S, m * sizeof(float), mike_tmp,
                                         (m - S) * sizeof(float),
                                         (m - S) * sizeof(float), batch,
                                         hipMemcpyDeviceToDevice,
                                         stream) == hipSuccess) {
                      in_slice = false;
                      return true;
                    }
                    active_bank_ctx->jobs.pop_back();
                  }
                }
                if (st.mike->Run(a_id, b_ids.data(), c_ids.data(),
                                 static_cast<int>(nslices), prog, &err)) {
                  for (std::size_t si = 0; si < nslices; ++si) {
                    st.mike->SyncFromDevice(c_ids[si]);
                    mm::DecodeOutput(st.mike->Device(c_ids[si]), y,
                                     static_cast<std::uint32_t>(batch), 1024, m,
                                     static_cast<std::uint32_t>(si * 1024),
                                     stream);
                  }
                  done = S >= m ||
                         hipMemcpy2DAsync(y + S, m * sizeof(float), mike_tmp,
                                          (m - S) * sizeof(float),
                                          (m - S) * sizeof(float), batch,
                                          hipMemcpyDeviceToDevice,
                                          stream) == hipSuccess;
                } else if (!st.logged_fail) {
                  st.logged_fail = true;
                  std::fprintf(
                      stderr,
                      "[npu-slice] mike run failed: %s (GPU fallback)\n",
                      err.c_str());
                }
              }
              in_slice = false;
              if (done)
                return true;
              // fall through to the HRX/full path below if the GPU
              // fallback inside the HRX branch cannot run; y may hold
              // partial decode results only when done==false after
              // DecodeOutput launches, which the full recompute below
              // (HRX slice path writes every column) overwrites.
            }
          }
        }
      }
    }
  }
#endif
  if (S >= m || m < 2048)
    return false;  // HRX paths need a GPU remainder
  auto* mat = PackRows(w, row_bytes, S, k, stream);
  if (mat == nullptr)
    return false;

  thread_local float* host_out = nullptr;
  thread_local std::uint16_t* pinned_bf16 = nullptr;
  thread_local std::uint16_t* pinned_tiled = nullptr;
  thread_local float* gpu_tmp = nullptr;
  thread_local std::size_t cap_out = 0, cap_bf16 = 0, cap_tiled = 0,
                           cap_tmp = 0;

  // Staged (zero-copy import) when the packed weights take the long-K
  // path; otherwise the FillRow staging below.
  bool staged = !st.staged_dead && st.engine->SupportsStaged(*mat);
  std::uint32_t span_k0[4]{};
  std::uint32_t span_s[4]{};
  std::uint32_t nspans = 0;
  std::size_t tiled_elems = 0;
  if (staged) {
    std::size_t per_chunk = 0;
    for (const auto& sp : mat->k_spans) {
      if (nspans >= 4) {
        staged = false;
        break;
      }
      span_k0[nspans] = static_cast<std::uint32_t>(sp.k0);
      span_s[nspans] = static_cast<std::uint32_t>(sp.s);
      ++nspans;
      per_chunk += std::size_t{256} * sp.s * 1024;
    }
    if (staged)
      tiled_elems = ((batch + 255) / 256) * per_chunk;
  }
  if (!GrowPinned(host_out, cap_out, batch * S))
    return false;
  if (staged) {
    if (!GrowPinned(pinned_tiled, cap_tiled, tiled_elems))
      return false;
  } else if (!GrowPinned(pinned_bf16, cap_bf16, batch * k)) {
    return false;
  }
  if (batch * (m - S) > cap_tmp) {
    if (gpu_tmp)
      hipFree(gpu_tmp);
    gpu_tmp = nullptr;
    cap_tmp = 0;
    if (hipMalloc(&gpu_tmp, batch * (m - S) * sizeof(float)) != hipSuccess) {
      return false;
    }
    cap_tmp = batch * (m - S);
  }
  thread_local hipEvent_t enc_ev = nullptr;
  if (!enc_ev &&
      hipEventCreateWithFlags(&enc_ev, hipEventDisableTiming) != hipSuccess) {
    return false;
  }

  // 1) GPU encodes activations F16 -> BF16 into pinned host memory
  //    (zero host-side conversion; GPU writes pinned directly). Staged
  //    mode writes the long-K tiled layout the engine imports zero-copy.
  if (staged) {
    EncodeBf16Tiled(x16, pinned_tiled, batch, k, span_k0, span_s, nspans,
                    stream);
  } else {
    EncodeBf16Pinned(x16, pinned_bf16, batch * k, stream);
  }
  if (hipEventRecord(enc_ev, stream) != hipSuccess)
    return false;

  // 2) GPU remainder rows [S, m) launch async on the caller stream;
  //    they run concurrently with the NPU compute below.
  in_slice = true;
  const quant::Status gst = QuantGemmPrefill(
      static_cast<const std::uint8_t*>(w) + S * row_bytes, type, x16, gpu_tmp,
      batch, m - S, k, wdq_scratch, wdq_bytes, stream);
  if (gst != quant::Status::kOk) {
    in_slice = false;
    return false;
  }

  // 3) Wait only for the encode (already queued before the remainder),
  //    then run the NPU slice. The remainder keeps running meanwhile.
  if (hipEventSynchronize(enc_ev) != hipSuccess) {
    in_slice = false;
    return false;
  }
  std::string err;
  double ms = 0.0;
  bool gemm_ok = false;
  if (staged) {
    gemm_ok = st.engine->GemmStaged(pinned_tiled, batch, *mat, host_out,
                                    nullptr, &ms, &err);
  } else {
    auto* bf16_buf = pinned_bf16;
    const auto fill = [bf16_buf, k](std::size_t row, std::size_t k0,
                                    std::size_t n, std::uint16_t* dst) {
      std::memcpy(dst, bf16_buf + row * k + k0, n * sizeof(std::uint16_t));
    };
    gemm_ok = st.engine->Gemm(fill, batch, *mat, host_out, nullptr, &err);
  }
  if (!gemm_ok) {
    if (staged)
      st.staged_dead = true;  // e.g. import unimplemented: stop retrying
    if (!st.logged_fail) {
      st.logged_fail = true;
      std::fprintf(stderr,
                   "[npu-slice] gemm failed: %s (GPU fallback for this call)\n",
                   err.c_str());
    }
    const quant::Status fst = QuantGemmPrefill(w, type, x16, y, batch, m, k,
                                               wdq_scratch, wdq_bytes, stream);
    in_slice = false;
    return fst == quant::Status::kOk;
  }
  in_slice = false;
  if (hipMemcpy2DAsync(y, m * sizeof(float), host_out, S * sizeof(float),
                       S * sizeof(float), batch, hipMemcpyHostToDevice,
                       stream) != hipSuccess ||
      hipMemcpy2DAsync(y + S, m * sizeof(float), gpu_tmp,
                       (m - S) * sizeof(float), (m - S) * sizeof(float), batch,
                       hipMemcpyDeviceToDevice, stream) != hipSuccess) {
    return false;
  }
  return true;
}

void NpuSliceSetBankCtx(SliceBankCtx* ctx) {
  active_bank_ctx = ctx;
}

bool NpuSliceDrainBankCtx(SliceBankCtx* ctx) {
  if (ctx == nullptr || ctx->jobs.empty())
    return true;
  bool ok = true;
#if defined(MBUFO_NPU_MIKE_XRT)
  for (auto& job : ctx->jobs) {
    auto* eng = static_cast<core::npu::mike::MikeGemm*>(job.owner);
    core::npu::mike::MikeGemm::AsyncRun runs[4];
    for (int i = 0; i < job.run_count; ++i) {
      runs[i] = {job.runs[i], job.c_dev[i]};
    }
    std::string err;
    if (!eng->WaitRuns(runs, job.run_count, &err)) {
      std::fprintf(stderr, "[npu-slice] drain wait failed: %s\n", err.c_str());
      ok = false;
      continue;
    }
    for (int i = 0; i < job.run_count; ++i) {
      eng->SyncFromDevice(job.c_buffer_id[i]);
      core::npu::mike::DecodeOutput(
          job.c_dev[i], job.y, job.batch, 1024, job.m,
          job.col0 + static_cast<std::uint32_t>(i * 1024), job.stream);
    }
  }
#else
  ok = false;
#endif
  ctx->jobs.clear();
  return ok;
}

}  // namespace mbufo::core::compute::gemm

#endif  // defined(MBUFO_ENABLE_NPU)
