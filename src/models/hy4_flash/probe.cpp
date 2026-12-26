#include "probe.hpp"

#include <filesystem>
#include <string>
#include <system_error>

#include "exl3/pack.hpp"

namespace mbufo::models::hy4_flash {

bool ProbeHy4FlashGguf(const core::GgufReader& reader) {
  return reader.GetMetadataString("general.architecture").value_or("") ==
         "hy_v4_flash";
}

bool ProbeHy4Flash(std::string_view model_root) {
  try {
    const std::filesystem::path path(model_root);
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
      return exl3::IsHy4FlashExl3Pack(path);
    }
    if (path.extension() != ".gguf" ||
        !std::filesystem::is_regular_file(path, ec)) {
      return false;
    }
    std::string error;
    const auto reader = core::GgufReader::OpenFile(path.string(), &error, {.allow_unsized_tensors = true});
    return reader != nullptr && ProbeHy4FlashGguf(*reader);
  } catch (...) {
    return false;
  }
}

}  // namespace mbufo::models::hy4_flash
