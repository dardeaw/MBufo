#ifndef MBUFO_SERVER_IMAGE_API_HPP_
#define MBUFO_SERVER_IMAGE_API_HPP_

#include <atomic>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "src/cli/serve/image_backend.hpp"
#include "src/models/qwen_image_21/model.hpp"

namespace mbufo::server {

struct HttpRequest;
struct HttpResponse;

class ImageService {
public:
  using Request = models::qwen_image_21::Request;
  using Result = models::qwen_image_21::Result;
  using CancellationCheck = models::qwen_image_21::CancellationCheck;
  using Runner =
      std::function<Result(const Request&, const CancellationCheck&)>;

  enum class WarmupState { kRunning, kReady, kFailed };

  /// Serve through a plain function (tests); there is nothing to warm up.
  ImageService(std::string model_id, Runner runner, int steps_override = 0);
  /// Serve through a backend (gpu or npu, see image_backend.hpp). Starts
  /// ImageBackend::Warmup on a background thread; requests queue behind it.
  ImageService(std::shared_ptr<ImageBackend> backend, std::string model_id,
               int steps_override = 0);
  ~ImageService();
  const std::string& model_id() const { return model_id_; }
  int default_steps() const { return default_steps_; }
  int default_width() const { return default_width_; }
  int default_height() const { return default_height_; }
  /// Output size for requests that omit `size` or send "auto".
  void SetDefaultSize(int width, int height) {
    default_width_ = width;
    default_height_ = height;
  }
  const char* backend_name() const { return backend_ ? backend_->name() : "gpu"; }
  Result Generate(const Request& request, const CancellationCheck& cancelled);
  [[nodiscard]] WarmupState warmup_state() const { return warmup_state_; }
  /// Why the warm-up failed; read it only in state kFailed.
  [[nodiscard]] const std::string& warmup_error() const {
    return warmup_error_;
  }

private:
  std::string model_id_;
  int default_steps_{40};
  int default_width_{1024};
  int default_height_{1024};
  std::shared_ptr<ImageBackend> backend_;
  Runner runner_;
  std::timed_mutex gate_;
  std::string warmup_error_;
  std::atomic<WarmupState> warmup_state_{WarmupState::kReady};
  std::atomic<bool> stopping_{false};
  std::thread warmup_;
};

HttpResponse HandleImageApiRequest(const HttpRequest& request,
                                   ImageService& service);

}  // namespace mbufo::server
#endif
