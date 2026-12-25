#pragma once
// NPU batching scheduler backed by shared core::AdmissionQueue and
// NpuDeviceLock (header-only).
//
// Every dispatch to the NPU has a fixed cost, so work that can share one
// should. The scheduler takes only NpuBatchJob: a model says which jobs belong
// together and how to run several of them at once. While one batch is on the
// NPU the next requests queue up, and those of the leader's group then run as
// one batch. Nothing waits for company: an idle NPU starts a lone job
// immediately.
//
// Submitters push jobs via Submit() / SubmitAsync(), wait via Wait(), and can
// Cancel(). A single owner pump thread drains cancelled/expired items, acquires
// NpuDeviceLock first, admits a group via AdmissionQueue, runs it under the
// device lock, publishes the results, and calls Finish() to reclaim.

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/core/admission_queue.hpp"
#include "src/core/compute/npu/npu_device.hpp"
#include "src/core/compute/npu/npu_lane.hpp"

namespace mbufo::core::npu {

enum class NpuWorkLane : std::uint8_t {
  kEmbedding = 0,
  kReranker,
  kDecide,
};

struct NpuWorkDesc {
  NpuWorkLane lane{NpuWorkLane::kEmbedding};
  std::size_t seq_len{0};
  std::size_t bytes_estimate{0};
  std::string client{"anonymous"};
  /// Optional per-request timeout; zero uses NpuAdmissionPolicy::request_timeout.
  std::chrono::milliseconds timeout{0};
};

struct NpuWorkResult {
  bool ok{false};
  std::string error{"npu-disabled"};
  std::uint64_t ticket_id{0};
  std::size_t coalesced_batch_size{1};
  mbufo::core::AdmissionRejectReason reject_reason{
      mbufo::core::AdmissionRejectReason::kNone};
};

/// One request's share of a batch.
class NpuBatchJob {
public:
  virtual ~NpuBatchJob() = default;
  /// Jobs of one lane with the same group may run together; normally the
  /// address of the loaded model. nullptr = always alone.
  [[nodiscard]] virtual const void* Group() const noexcept = 0;
  /// Activation rows (tokens, patches) this job adds to the batch.
  [[nodiscard]] virtual std::size_t Rows() const noexcept = 0;
  /// Runs all `jobs`, this one included, as one batch and sets the `result` of
  /// each. They share this job's group. Called on the scheduler's thread with
  /// the device held; it must not submit to the scheduler.
  virtual void RunBatch(std::span<NpuBatchJob* const> jobs) = 0;

  NpuWorkResult result{};
};

struct NpuSchedulerOptions {
  std::size_t max_batch_jobs{64};
  /// Jobs join a batch while it stays within this many rows. More rows save
  /// little and make the first job wait for the last.
  std::size_t max_batch_rows{1024};
  std::chrono::milliseconds lock_acquire_timeout{100};
  std::chrono::milliseconds idle_poll_interval{25};
};

namespace detail {

struct NpuWorkItem {
  NpuWorkDesc desc;
  std::shared_ptr<NpuBatchJob> job;
  std::mutex mu;
  std::condition_variable cv;
  bool done{false};
  NpuWorkResult result{};

  void Publish(NpuWorkResult res) noexcept {
    {
      std::lock_guard<std::mutex> lock(mu);
      if (done) return;
      result = std::move(res);
      done = true;
    }
    cv.notify_all();
  }

  [[nodiscard]] NpuWorkResult Wait() {
    std::unique_lock<std::mutex> lock(mu);
    cv.wait(lock, [&] { return done; });
    return result;
  }
};

}  // namespace detail

class NpuScheduler;

/// Handle returned by SubmitAsync() supporting Wait() and Cancel().
class NpuTicketHandle {
 public:
  NpuTicketHandle() = default;

  [[nodiscard]] std::uint64_t ticket_id() const noexcept { return ticket_id_; }
  [[nodiscard]] bool valid() const noexcept { return ticket_id_ != 0; }

  [[nodiscard]] NpuWorkResult Wait() {
    if (!item_) return immediate_;
    return item_->Wait();
  }

  bool Cancel() noexcept {
    if (ticket_id_ == 0 || queue_ == nullptr) return false;
    return queue_->Cancel(ticket_id_, false);
  }

 private:
  friend class NpuScheduler;
  NpuWorkResult immediate_{};
  std::uint64_t ticket_id_{0};
  std::shared_ptr<detail::NpuWorkItem> item_;
  mbufo::core::AdmissionQueue<std::shared_ptr<detail::NpuWorkItem>>* queue_{
      nullptr};
};

class NpuScheduler {
 public:
   explicit NpuScheduler(mbufo::npu::NpuLaneConfig config = {},
                         NpuAdmissionPolicy policy = {},
                         NpuDeviceLock* external_device_lock = nullptr,
                         NpuSchedulerOptions options = {})
       : config_(std::move(config)),
         options_(options),
         device_lock_(external_device_lock != nullptr ? external_device_lock
                                                      : &owned_device_lock_),
         queue_(policy) {}

   ~NpuScheduler() { Stop(); }

   NpuScheduler(const NpuScheduler&) = delete;
   NpuScheduler& operator=(const NpuScheduler&) = delete;

   [[nodiscard]] bool enabled() const noexcept {
     return config_.embedding || config_.reranker || config_.decide;
   }

  /// Explicit pump start (also started lazily on the first enabled Submit).
  void Start() { EnsurePumpStarted(); }

  void Stop() noexcept {
    queue_.Stop();
    {
      std::lock_guard<std::mutex> lock(pump_mu_);
      if (pump_thread_.joinable()) {
        pump_thread_.request_stop();
        queue_.Notify();
        pump_thread_.join();
      }
    }
    for (auto& [ticket, item] : queue_.CancelAll()) {
      ResolveRejectedItem(item, ticket,
                          mbufo::core::AdmissionRejectReason::kStopping,
                          "npu-stopping");
    }
  }

  /// Asynchronous enqueue; returns ticket handle for Wait() / Cancel().
  [[nodiscard]] NpuTicketHandle SubmitAsync(NpuWorkDesc desc,
                                            std::shared_ptr<NpuBatchJob> job) {
    NpuTicketHandle h;
    if (!LaneOn(desc.lane)) {
      h.immediate_ = NpuWorkResult{
          .ok = false, .error = "npu-disabled", .ticket_id = 0};
      return h;
    }
    EnsurePumpStarted();
    auto item = std::make_shared<detail::NpuWorkItem>();
    item->desc = desc;
    item->job = std::move(job);
    const std::chrono::milliseconds to = item->desc.timeout;
    const auto submit_res =
        queue_.SubmitWithTimeout(item->desc.client, item, to);
    if (submit_res.ticket == 0) {
      h.immediate_.ok = false;
      h.immediate_.ticket_id = 0;
      h.immediate_.reject_reason = submit_res.reject;
      h.immediate_.error = RejectErrorString(submit_res.reject);
      return h;
    }
    h.ticket_id_ = submit_res.ticket;
    h.item_ = std::move(item);
    h.queue_ = &queue_;
    return h;
  }

  /// Submits and waits.
  [[nodiscard]] NpuWorkResult Submit(NpuWorkDesc desc,
                                     std::shared_ptr<NpuBatchJob> job) {
    NpuTicketHandle h = SubmitAsync(std::move(desc), std::move(job));
    return h.Wait();
  }

  bool Cancel(std::uint64_t ticket_id) noexcept {
    return queue_.Cancel(ticket_id, false);
  }

  void CancelAll() noexcept {
    for (auto& [ticket, item] : queue_.CancelAll()) {
      ResolveRejectedItem(item, ticket,
                          mbufo::core::AdmissionRejectReason::kCancelled,
                          "cancelled");
    }
  }

  void SetDeviceLost() noexcept {
    device_lock_->SetDeviceLost();
    queue_.SetDeviceLost();
    for (auto& [ticket, item] : queue_.CancelAll()) {
      ResolveRejectedItem(item, ticket,
                          mbufo::core::AdmissionRejectReason::kDeviceLost,
                          "device-lost");
    }
  }

  [[nodiscard]] bool device_lost() const noexcept {
    return queue_.device_lost() || device_lock_->device_lost();
  }

  // ---- owner / diagnostic introspection ----
  [[nodiscard]] std::uint64_t AdmitNext() { return queue_.AdmitNext(); }
  void MarkRunning(std::uint64_t ticket) noexcept {
    queue_.MarkRunning(ticket);
  }
  void Finish(std::uint64_t ticket) noexcept { queue_.Finish(ticket); }
  [[nodiscard]] std::size_t queued() const noexcept { return queue_.queued(); }
  [[nodiscard]] std::size_t active() const noexcept { return queue_.active(); }
  [[nodiscard]] std::size_t pending() const noexcept {
    return queue_.pending();
  }
  [[nodiscard]] NpuDeviceLock* device_lock() noexcept { return device_lock_; }
  [[nodiscard]] const mbufo::npu::NpuLaneConfig& config() const noexcept {
    return config_;
  }

 private:
  using WorkPtr = std::shared_ptr<detail::NpuWorkItem>;

  [[nodiscard]] bool LaneOn(NpuWorkLane lane) const noexcept {
    switch (lane) {
      case NpuWorkLane::kEmbedding:
        return config_.embedding;
      case NpuWorkLane::kReranker:
        return config_.reranker;
      case NpuWorkLane::kDecide:
        return config_.decide;
    }
    return false;
  }

  [[nodiscard]] static const char* RejectErrorString(
      mbufo::core::AdmissionRejectReason r) noexcept {
    switch (r) {
      case mbufo::core::AdmissionRejectReason::kStopping:
        return "npu-stopping";
      case mbufo::core::AdmissionRejectReason::kDeviceLost:
        return "device-lost";
      case mbufo::core::AdmissionRejectReason::kQueueFull:
        return "queue-full";
      case mbufo::core::AdmissionRejectReason::kClientQueueFull:
        return "client-queue-full";
      case mbufo::core::AdmissionRejectReason::kCancelled:
        return "cancelled";
      case mbufo::core::AdmissionRejectReason::kTimeout:
        return "timeout";
      case mbufo::core::AdmissionRejectReason::kUnknownTicket:
        return "unknown-ticket";
      case mbufo::core::AdmissionRejectReason::kNone:
        return "";
    }
    return "rejected";
  }

  static void ResolveRejectedItem(const WorkPtr& item, std::uint64_t ticket,
                                  mbufo::core::AdmissionRejectReason reason,
                                  const char* msg) noexcept {
    if (!item) return;
    NpuWorkResult r;
    r.ok = false;
    r.ticket_id = ticket;
    r.reject_reason = reason;
    r.error = msg;
    item->Publish(std::move(r));
  }

  void EnsurePumpStarted() {
    std::lock_guard<std::mutex> lock(pump_mu_);
    if (!pump_thread_.joinable() && !queue_.stopping()) {
      pump_thread_ = std::jthread(
          [this](std::stop_token st) { PumpLoop(std::move(st)); });
    }
  }

  void PumpLoop(std::stop_token stop_token) {
    while (!stop_token.stop_requested() && !queue_.stopping()) {
      for (auto& dq : queue_.DrainCancelledOrExpired()) {
        ResolveRejectedItem(dq.payload, dq.ticket, dq.reason,
                            RejectErrorString(dq.reason));
      }

      if (device_lock_->device_lost()) {
        queue_.SetDeviceLost();
      }
      if (queue_.device_lost()) {
        for (auto& [ticket, item] : queue_.CancelAll()) {
          ResolveRejectedItem(item, ticket,
                              mbufo::core::AdmissionRejectReason::kDeviceLost,
                              "device-lost");
        }
        break;
      }

      if (queue_.queued() == 0) {
        queue_.WaitIdleFor(options_.idle_poll_interval, [&] {
          return stop_token.stop_requested() || queue_.stopping() ||
                 queue_.device_lost() || queue_.queued() != 0;
        });
        continue;
      }

      // Lock-first contract: hold NpuDeviceLock BEFORE admitting so tickets
      // never strand in Admitted/Running when an external holder owns NPU.
      NpuDeviceLock::Hold dev_hold(device_lock_, options_.lock_acquire_timeout);
      if (!dev_hold.holds()) {
        if (device_lock_->device_lost()) continue;
        queue_.WaitIdleFor(std::chrono::milliseconds{2}, [&] {
          return stop_token.stop_requested() || queue_.stopping() ||
                 queue_.device_lost();
        });
        continue;
      }

      std::vector<mbufo::core::AdmissionQueue<WorkPtr>::DroppedQueued> dropped;
      std::size_t rows = 0;
      auto batch = queue_.AdmitCompatibleBatch(
          std::max<std::size_t>(1u, options_.max_batch_jobs),
          [&](const WorkPtr& leader, const WorkPtr& candidate) {
            if (!leader || !candidate || !leader->job || !candidate->job ||
                leader->desc.lane != candidate->desc.lane ||
                leader->job->Group() == nullptr ||
                leader->job->Group() != candidate->job->Group()) {
              return false;
            }
            if (rows == 0)
              rows = leader->job->Rows();
            if (rows + candidate->job->Rows() > options_.max_batch_rows)
              return false;
            rows += candidate->job->Rows();
            return true;
          },
          &dropped);
      for (auto& dq : dropped) {
        ResolveRejectedItem(dq.payload, dq.ticket, dq.reason,
                            RejectErrorString(dq.reason));
      }
      if (batch.empty()) {
        continue;
      }

      for (const auto& [ticket, item] : batch) {
        (void)item;
        queue_.MarkRunning(ticket);
      }

      std::vector<NpuBatchJob*> jobs;
      for (const auto& [ticket, item] : batch) {
        (void)ticket;
        if (item->job)
          jobs.push_back(item->job.get());
      }
      const auto fail_all = [&](const std::string& message) {
        for (NpuBatchJob* job : jobs) {
          job->result.ok = false;
          job->result.error = message;
        }
      };
      if (!jobs.empty()) {
        try {
          jobs.front()->RunBatch(jobs);
        } catch (const std::exception& e) {
          fail_all(std::string("npu-exception: ") + e.what());
        } catch (...) {
          fail_all("npu-unknown-exception");
        }
      }
      for (auto& [ticket, item] : batch) {
        NpuWorkResult res{.ok = false, .error = "npu-empty-work"};
        if (item->job)
          res = item->job->result;
        res.ticket_id = ticket;
        res.coalesced_batch_size = batch.size();
        queue_.Finish(ticket);
        item->Publish(std::move(res));
      }
    }

    for (auto& dq : queue_.DrainCancelledOrExpired()) {
      ResolveRejectedItem(dq.payload, dq.ticket, dq.reason,
                          RejectErrorString(dq.reason));
    }
  }

  mbufo::npu::NpuLaneConfig config_;
  NpuSchedulerOptions options_;
  NpuDeviceLock owned_device_lock_;
  NpuDeviceLock* device_lock_;
  mbufo::core::AdmissionQueue<WorkPtr> queue_;
  std::mutex pump_mu_;
  std::jthread pump_thread_;
};

}  // namespace mbufo::core::npu
