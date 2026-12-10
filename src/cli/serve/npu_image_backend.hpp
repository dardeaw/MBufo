#pragma once
#include "src/cli/serve/image_backend.hpp"

namespace mbufo::server {
[[nodiscard]] std::unique_ptr<ImageBackend> MakeNpuImageBackend(ImageFamily family, const std::filesystem::path& dir,
                                                                std::string* error);
}