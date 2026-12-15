#ifndef MBUFO_SERVER_AUDIO_API_HPP_
#define MBUFO_SERVER_AUDIO_API_HPP_

#include <string_view>

#include "src/cli/serve/audio_jobs.hpp"
#include "src/cli/serve/http_server.hpp"

namespace mbufo::server {

inline constexpr std::string_view kAudioApiSchema = "mbufo.audio-api.v1";

[[nodiscard]] bool IsAudioApiPath(std::string_view path) noexcept;
[[nodiscard]] HttpResponse HandleAudioApiRequest(const HttpRequest& request,
                                                 AudioJobService& service);

}  // namespace mbufo::server

#endif  // MBUFO_SERVER_AUDIO_API_HPP_
