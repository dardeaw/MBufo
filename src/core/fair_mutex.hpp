#pragma once
// Mutex that serves its callers in the order they arrived, for work done in
// slices: whoever releases it and asks again goes behind everybody waiting.

#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace mbufo::core {

class FairMutex {
public:
  void lock() {
    std::unique_lock held(mu_);
    const std::uint64_t ticket = next_++;
    turn_.wait(held, [&] { return serving_ == ticket; });
  }
  void unlock() {
    {
      std::lock_guard held(mu_);
      ++serving_;
    }
    turn_.notify_all();
  }
  /// For the owner: lets everybody who is waiting go first.
  void LetOthers() {
    unlock();
    lock();
  }
  /// For the owner: somebody is waiting.
  [[nodiscard]] bool Contended() {
    std::lock_guard held(mu_);
    return next_ - serving_ > 1;
  }

private:
  std::mutex mu_;
  std::condition_variable turn_;
  std::uint64_t next_{0};
  std::uint64_t serving_{0};
};

}  // namespace mbufo::core
