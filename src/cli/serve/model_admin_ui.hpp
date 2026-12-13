#pragma once

#include <string_view>

namespace mbufo::server {

// Admin console HTML/JS. The markup lives in ui/model_admin.html and is
// materialized into this view by model_admin_ui.cpp at build time, so the
// header stays tiny and the page is editable as a plain resource file.
extern const std::string_view kModelAdminUiHtml;

}  // namespace mbufo::server
