#ifndef MBUFO_SERVER_COMPANION_DEFAULTS_HPP_
#define MBUFO_SERVER_COMPANION_DEFAULTS_HPP_

// Single source of truth for the companion files a model is loaded with when
// the caller names none: the speculative draft and the vision projector.
// Users get speculative decoding and vision without any flag; an explicit
// --speculative / --dflash-model / mmproj / "speculative" / "draft_model_path"
// always wins (callers only ask when nothing was supplied). Mirrors
// kv_defaults.hpp: keyed by GGUF architecture, guarded by companion_defaults_test.

#include <algorithm>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace mbufo::server {

struct CompanionDefaults {
  std::string speculative;       // "dflash2", "mtp" or empty (off)
  std::string draft_model_path;  // companion draft, when speculative is set
  std::string vision_model_path; // mmproj projector, empty = no vision
};

namespace detail {

[[nodiscard]] inline std::string LowerAscii(std::string s) {
  for (char& c : s)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  return s;
}

/// Sorted *.gguf files directly under `dir` whose lowercase name starts with
/// `prefix`. Sorted so the choice never depends on directory order.
[[nodiscard]] inline std::vector<std::filesystem::path> GgufWithPrefix(
    const std::filesystem::path& dir, std::string_view prefix) {
  std::vector<std::filesystem::path> out;
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) return out;
  for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
    if (!e.is_regular_file(ec)) continue;
    const std::string name = LowerAscii(e.path().filename().string());
    if (name.size() > 5 && name.compare(name.size() - 5, 5, ".gguf") == 0 &&
        name.compare(0, prefix.size(), prefix) == 0)
      out.push_back(e.path());
  }
  std::sort(out.begin(), out.end());
  return out;
}

/// Prefer the file whose name contains `preferred` (lowercase), else the first.
[[nodiscard]] inline std::string Pick(
    const std::vector<std::filesystem::path>& files,
    std::string_view preferred) {
  for (const auto& f : files)
    if (LowerAscii(f.filename().string()).find(preferred) != std::string::npos)
      return f.string();
  return files.empty() ? std::string{} : files.front().string();
}

}  // namespace detail

/// Companions for `arch` found next to `model_path` (its directory, plus a
/// `draft/` subdirectory for drafts). Empty fields = nothing suitable found.
[[nodiscard]] inline CompanionDefaults CompanionDefaultsFor(
    std::string_view arch, const std::filesystem::path& model_path) {
  CompanionDefaults out;
  const auto dir = model_path.parent_path();
  if (arch == "muse-glimmer") {
    // unsloth dflash-Q4_K_M measured best (acceptance equal to Q8_0, smaller).
    auto drafts = detail::GgufWithPrefix(dir, "dflash-");
    const auto more = detail::GgufWithPrefix(dir / "draft", "dflash-");
    drafts.insert(drafts.end(), more.begin(), more.end());
    out.draft_model_path = detail::Pick(drafts, "q4_k_m");
    if (!out.draft_model_path.empty()) out.speculative = "dflash2";
    // The vision projector ships as mmproj-*.gguf beside the model.
    out.vision_model_path =
        detail::Pick(detail::GgufWithPrefix(dir, "mmproj"), "q8_0");
  } else if (arch == "nemochonk") {
    // Mistral 5 Nano: the MTP head ships as mtp-*.gguf next to the quant
    // folders (nemochonk-nano/q4kxl/ and nemochonk-nano/mxfp4/ share one).
    auto mtp = detail::GgufWithPrefix(dir, "mtp-");
    if (mtp.empty()) mtp = detail::GgufWithPrefix(dir.parent_path(), "mtp-");
    out.draft_model_path = detail::Pick(mtp, "q8_0");
    if (!out.draft_model_path.empty()) out.speculative = "mtp";
    // The Pixtral projector ships as mmproj-*.gguf at the same level.
    auto mm = detail::GgufWithPrefix(dir, "mmproj");
    if (mm.empty()) mm = detail::GgufWithPrefix(dir.parent_path(), "mmproj");
    out.vision_model_path = detail::Pick(mm, "bf16");
  }
  return out;
}

}  // namespace mbufo::server

#endif  // MBUFO_SERVER_COMPANION_DEFAULTS_HPP_