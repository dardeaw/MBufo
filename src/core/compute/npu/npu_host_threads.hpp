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
    Job* job = nullptr;
    for (Job& j : jobs_)
      if (!j.taken.exchange(true)) {
        job = &j;
        break;
      }
    if (job == nullptr) {  // more callers than slots
      fn(std::size_t{0}, n);
      return;
    }
    std::function<void(std::size_t, std::size_t)> f = std::ref(fn);
    job->fn = &f;
    job->n = n;
    job->chunk = chunk;
    job->next.store(0);
    job->open.store(true);
    {
      const std::lock_guard<std::mutex> lk(m_);
      ++gen_;
    }
    if (sleeping_.load() != 0)
      cv_.notify_all();
    InJob() = true;
    Drain(*job);
    InJob() = false;
    // Every piece is handed out; only workers still inside one matter. Those
    // that never woke up are not waited for.
    job->open.store(false);
    if (!Spin([&] { return job->users.load() == 0; }))
      for (std::size_t u = job->users.load(); u != 0; u = job->users.load())
        job->users.wait(u);
    job->taken.store(false);
  }

private:
  /// One parallel region. Several callers can have one at the same time and
  /// the workers spread over them.
  struct Job {
    std::function<void(std::size_t, std::size_t)>* fn{nullptr};
    std::size_t n{0}, chunk{1};
    std::atomic<std::size_t> next{0};
    /// Workers that may be using the fields above. A worker counts itself
    /// before it looks at `open`, the caller closes before it reads the count,
    /// so the fields never change under a worker.
    std::atomic<std::size_t> users{0};
    std::atomic<bool> taken{false}, open{false};
  };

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
      workers_.emplace_back([this, i] { Loop(i); });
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
  static void Drain(Job& job) {
    for (;;) {
      const std::size_t b = job.next.fetch_add(job.chunk);
      if (b >= job.n)
        return;
      (*job.fn)(b, std::min(job.n, b + job.chunk));
    }
  }
  void Loop(std::size_t self) {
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
      for (std::size_t i = 0; i < kJobs; ++i) {
        Job& job = jobs_[(self + i) % kJobs];
        if (!job.open.load())
          continue;
        job.users.fetch_add(1);
        if (job.open.load()) {
          InJob() = true;
          Drain(job);
          InJob() = false;
        }
        if (job.users.fetch_sub(1) == 1)
          job.users.notify_one();
      }
    }
  }
  static constexpr std::size_t kJobs = 4;
  Job jobs_[kJobs];
  std::vector<std::thread> workers_;
  std::mutex m_;
  std::condition_variable cv_;
  std::atomic<std::size_t> gen_{0}, sleeping_{0};
  std::atomic<bool> stop_{false};
};

/// Background work beside a time-critical thread: as long as `busy` is true the
/// calling thread leaves the pool and the memory bandwidth to the other one.
/// Large matrices belong on the NPU meanwhile.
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

/// fn(begin, end) over [0, n) on the persistent pool: for loops with many small
/// regions, where creating threads per call dominates. Callers on different
/// threads share the workers; nested calls run serially.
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