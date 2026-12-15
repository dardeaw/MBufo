#ifndef MBUFO_SERVER_IMAGE_JOBS_API_HPP_
#define MBUFO_SERVER_IMAGE_JOBS_API_HPP_

#include <string_view>

#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/image_jobs.hpp"

namespace mbufo::server {

inline constexpr std::string_view kImageJobsApiSchema =
    "mbufo.image-jobs-api.v1";

[[nodiscard]] bool IsImageJobsApiPath(std::string_view path) noexcept;
[[nodiscard]] HttpResponse HandleImageJobsApiRequest(const HttpRequest& request,
                                                     ImageJobService& service);

}  // namespace mbufo::server

#endif  // MBUFO_SERVER_IMAGE_JOBS_API_HPP_
