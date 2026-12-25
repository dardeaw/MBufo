#pragma once
// Thread count for the host-side loops that surround NPU work (bf16
// conversion, fp32 accumulation, attention, norms).
//
// The physical cores, not every hardware thread: with the OpenMP default (all
// SMT siblings) these loops ran about 10x slower on the shared host because
// the extra threads spin-wait against the serving process.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace mbufo::core::npu {

[[nodiscard]] inline int HostThreads() noexcept {
  static const int n = [] {
    if (const char* e = std::getenv("MBUFO_HOST_THREADS")) {
      const int v = std::atoi(e);
      if (v > 0) return std::min(32, v);
    }
#ifdef _OPENMP
    return std::max(1, std::min(16, omp_get_max_threads()));
#else
    const unsigned hw = std::thread::hardware_concurrency();
    // Prefer physical cores (avoid SMT sibling spin-wait contention).
    const unsigned phys = hw >= 4 ? hw / 2 : hw;
    return static_cast<int>(std::max<unsigned>(1, std::min<unsigned>(16, phys)));
#endif
  }();
  return n;
}

/// Persistent worker pool: D3ParFor() spawns std::threads on every call, which cost more than
/// the work in D3's ~250 small parallel regions per prompt.
class HostPool {
public:
  static bool& InJob() {
    thread_local bool b = false;
    return b;
  }
  static HostPool& Get() {
    static HostPool p;
    return p;
  }
  /// While set and true, this thread runs its parallel regions alone.
  static const std::atomic<bool>*& YieldTo() {
    thread_local const std::atomic<bool>* busy = nullptr;
    return busy;
  }
  /// True when a region started here must not use other threads.
  static bool Alone() {
    const std::atomic<bool>* busy = YieldTo();
    return InJob() ||
           (busy != nullptr && busy->load(std::memory_order_relaxed));
  }
  template<class F>
  void Run(std::size_t n, std::size_t min_chunk, F&& fn) {
    if (Alone()) {
      fn(std::size_t{0}, n);
      return;
    }
    const std::size_t nt = workers_.size() + 1;
    const std::size_t chunk =
        std::max<std::size_t>(min_chunk, (n + nt * 4 - 1) / (nt * 4));
    const std::size_t nchunks = (n + chunk - 1) / chunk;
    if (nchunks <= 1) {
      fn(std::size_t{0}, n);
      return;
    }
    std::lock_guard<std::mutex> serial(run_mu_);
    std::function<void(std::size_t, std::size_t)> f = std::ref(fn);
    {
      std::lock_guard<std::mutex> lk(m_);
      job_ = &f;
      n_ = n;
      chunk_ = chunk;
      next_.store(0);
      active_ = workers_.size();
      ++gen_;
    }
    if (sleeping_.load() != 0)
      cv_.notify_all();
    InJob() = true;
    Drain();
    InJob() = false;
    if (!Spin([&] { return active_.load() == 0; })) {
      std::unique_lock<std::mutex> lk(m_);
      done_cv_.wait(lk, [&] { return active_.load() == 0; });
    }
  }

private:
  /// Waits briefly without sleeping: decode loops start hundreds of regions
  /// per token a few microseconds apart, and waking a thread takes longer.
  template<class Done>
  static bool Spin(Done&& done) {
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
      for (int i = 0; i < 32; ++i) {
        if (done())
          return true;
        std::atomic_signal_fence(std::memory_order_seq_cst);
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
      }
      if (std::chrono::steady_clock::now() - start >
          std::chrono::microseconds(50))
        return done();
    }
  }
  HostPool() {
    const std::size_t nt = static_cast<std::size_t>(std::max(1, HostThreads()));
    for (std::size_t i = 1; i < nt; ++i)
      workers_.emplace_back([this] { Loop(); });
  }
  ~HostPool() {
    {
      std::lock_guard<std::mutex> lk(m_);
      stop_ = true;
      ++gen_;
    }
    cv_.notify_all();
    for (auto& t : workers_)
      t.join();
  }
  void Drain() {
    for (;;) {
      const std::size_t b = next_.fetch_add(chunk_);
      if (b >= n_)
        return;
      (*job_)(b, std::min(n_, b + chunk_));
    }
  }
  void Loop() {
    std::size_t seen = 0;
    for (;;) {
      if (!Spin([&] { return gen_.load() != seen; })) {
        std::unique_lock<std::mutex> lk(m_);
        ++sleeping_;
        cv_.wait(lk, [&] { return gen_.load() != seen; });
        --sleeping_;
      }
      seen = gen_.load();
      if (stop_.load())
        return;
      InJob() = true;
      Drain();
      InJob() = false;
      if (active_.fetch_sub(1) == 1) {
        std::lock_guard<std::mutex> lk(m_);
        done_cv_.notify_one();
      }
    }
  }
  std::vector<std::thread> workers_;
  std::mutex m_, run_mu_;
  std::condition_variable cv_, done_cv_;
  std::function<void(std::size_t, std::size_t)>* job_{nullptr};
  std::size_t n_{0}, chunk_{1};
  std::atomic<std::size_t> next_{0}, gen_{0}, active_{0}, sleeping_{0};
  std::atomic<bool> stop_{false};
};

/// Background work beside a time-critical thread: as long as `busy` is true the
/// calling thread leaves the pool (one lock, one job at a time) and the memory
/// bandwidth to the other one. Large matrices belong on the NPU meanwhile.
class HostYieldScope {
public:
  explicit HostYieldScope(const std::atomic<bool>* busy)
      : before_(HostPool::YieldTo()) {
    HostPool::YieldTo() = busy;
  }
  ~HostYieldScope() { HostPool::YieldTo() = before_; }
  HostYieldScope(const HostYieldScope&) = delete;
  HostYieldScope& operator=(const HostYieldScope&) = delete;

private:
  const std::atomic<bool>* before_;
};

/// Persistent-pool variant for the single-threaded orchestration loops (D3, EmbeddingGemma 2): many
/// small regions per prompt, so per-call thread creation dominates. Runs serially when nested or when
/// another caller owns the pool is NOT assumed: callers must be one thread at a time (it serializes).
template <class F>
inline void PoolFor(std::size_t n, F&& fn, std::size_t min_chunk = 64) {
  if (n == 0) return;
  HostPool::Get().Run(n, min_chunk, std::forward<F>(fn));
}

/// fn(begin, end) over [0, n) split across up to HostThreads() threads
/// (serial when small). Independent iterations only. Spawns threads per call; safe from any
/// number of concurrent callers (the NPU engine's own pipelines rely on that).
template <class F>
inline void ParFor(std::size_t n, F&& fn, std::size_t min_chunk = 64) {
  const std::size_t hw = static_cast<std::size_t>(HostThreads());
  const std::size_t nt = std::min(hw, (n + min_chunk - 1) / min_chunk);
  if (nt <= 1) {
    fn(std::size_t{0}, n);
    return;
  }
  std::vector<std::thread> th;
  th.reserve(nt - 1);
  const std::size_t per = (n + nt - 1) / nt;
  for (std::size_t t = 1; t < nt; ++t) {
    const std::size_t b = t * per, e = std::min(n, b + per);
    if (b < e)
      th.emplace_back([&fn, b, e] { fn(b, e); });
  }
  fn(std::size_t{0}, std::min(n, per));
  for (auto& t : th)
    t.join();
}

}  // namespace mbufo::core::npu