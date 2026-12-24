// Stub NpuVisionService for builds without the XDNA2 NPU backend
// (MBUFO_ENABLE_NPU=OFF). The real implementation
// (npu_vision_service.cpp) needs the FastFlow SDK and is only linked when
// `if(TARGET mbufo_npu)` in CMakeLists.txt. Without these definitions the
// release preset (NPU off) fails to link: http_server.cpp and
// model_admin_api.cpp call GlobalNpuVisionService() unguarded, so every
// method must resolve to a safe no-op here.
//
// Keep signatures in exact sync with npu_vision_service.hpp.

#include "src/cli/serve/npu_vision_service.hpp"

namespace mbufo::server {
namespace {

constexpr const char* kDisabled =
    "NPU vision service is not built into this binary "
    "(MBUFO_ENABLE_NPU=OFF)";

bool Fail(std::string* error) {
  if (error != nullptr)
    *error = kDisabled;
  return false;
}

}  // namespace

NpuVisionService::~NpuVisionService() = default;

std::vector<NpuVisionCatalogEntry> NpuVisionService::DiscoverModels() const {
  return {};
}

bool NpuVisionService::IsKnown(const std::string&) const { return false; }

bool NpuVisionService::IsLoaded(const std::string&) const { return false; }

std::vector<NpuVisionCatalogEntry> NpuVisionService::LoadedModels() const {
  return {};
}

bool NpuVisionService::Load(const std::string&, std::string* error) {
  return Fail(error);
}

bool NpuVisionService::Unload(const std::string&, std::string* error) {
  return Fail(error);
}

bool NpuVisionService::LoadImageSpec(std::string_view,
                                     std::vector<std::uint8_t>*,
                                     std::string* error) {
  return Fail(error);
}

bool NpuVisionService::RunOcr(const std::string&,
                              std::span<const std::uint8_t>,
                              std::string_view, std::string*,
                              json::Value*, std::string* error) {
  return Fail(error);
}

ReasoningCapability NpuVisionService::reasoning_capability(
    const std::string&) const {
  return {};
}

bool NpuVisionService::RunVisionChat(const std::string&,
                                      std::span<const std::uint8_t>,
                                      std::string_view, std::size_t,
                                      std::string*, std::string*,
                                      std::size_t*, std::size_t*,
                                      std::string* error) {
  return Fail(error);
}

bool NpuVisionService::RunVisionChatWithOptions(
    const std::string&, std::span<const std::uint8_t>, std::string_view,
    const NpuVisionRequestOptions&, std::string*, std::string*, std::size_t*,
    std::size_t*, NpuVisionTelemetry*, std::string* error) {
  return Fail(error);
}

void NpuVisionService::SetPrefixCacheDiskDir(const std::string&, std::size_t) {}

mbufo::core::npu::NpuPrefixCacheStats NpuVisionService::PrefixCacheStats() const {
  return {};
}

bool NpuVisionService::RunVisionEmbed(const std::string&,
                                       std::span<const std::uint8_t>,
                                       std::string*,
                                       std::vector<float>*,
                                       std::string* error) {
  return Fail(error);
}

struct NpuVisionService::Impl {};

NpuVisionService::Impl* NpuVisionService::impl() const {
  static Impl* s = new Impl();
  return s;
}

NpuVisionService& GlobalNpuVisionService() {
  static NpuVisionService service;
  return service;
}

}  // namespace mbufo::server
