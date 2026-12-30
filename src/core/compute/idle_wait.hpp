#ifndef MBUFO_CORE_COMPUTE_IDLE_WAIT_HPP_
#define MBUFO_CORE_COMPUTE_IDLE_WAIT_HPP_

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <hip/hip_runtime.h>

namespace mbufo::core::compute {

/// Waits for all work queued on `stream` with the calling thread asleep.
///
/// hipStreamSynchronize and hipEventSynchronize (even on events created with
/// hipEventBlockingSync) may spin for the whole wait. On an APU the CPU and the
/// GPU share one power budget, so a spinning core slows the very work it waits
/// for. A host callback wakes the thread instead.
inline hipError_t IdleWait(hipStream_t stream) {
  struct Signal {
    std::mutex mu;
    std::condition_variable changed;
    bool done{false};
  } signal;
  const hipError_t launched = hipLaunchHostFunc(
      stream,
      [](void* arg) {
        auto* s = static_cast<Signal*>(arg);
        // Notify under the lock: the waiter destroys the signal once it runs.
        const std::lock_guard lock(s->mu);
        s->done = true;
        s->changed.notify_one();
      },
      &signal);
  if (launched != hipSuccess)
    return hipStreamSynchronize(stream);
  std::unique_lock lock(signal.mu);
  signal.changed.wait(lock, [&] { return signal.done; });
  return hipSuccess;
}

/// Waits for `event` asleep, without holding up the stream that records it: a
/// host callback would block that stream's next kernel until it returned.
/// Costs about 0.3 ms of latency.
inline hipError_t IdleWait(hipEvent_t event) {
  hipError_t state = hipEventQuery(event);
#if defined(_WIN32)
  // sleep_for rounds up to the scheduler tick here.
  thread_local const HANDLE timer = CreateWaitableTimerExW(
      nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
      TIMER_ALL_ACCESS);
  if (timer == nullptr)
    return hipEventSynchronize(event);
  while (state == hipErrorNotReady) {
    LARGE_INTEGER due;
    due.QuadPart = -1000;  // 0.1 ms, in 100 ns units
    if (!SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE))
      return hipEventSynchronize(event);
    (void)WaitForSingleObject(timer, INFINITE);
    state = hipEventQuery(event);
  }
#else
  while (state == hipErrorNotReady) {
    std::this_thread::sleep_for(std::chrono::microseconds(50));
    state = hipEventQuery(event);
  }
#endif
  return state;
}

}  // namespace mbufo::core::compute

#endif  // MBUFO_CORE_COMPUTE_IDLE_WAIT_HPP_
