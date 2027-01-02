#ifndef MBUFO_SERVER_COMPANION_DEFAULTS_HPP_
#define MBUFO_SERVER_COMPANION_DEFAULTS_HPP_

// Single source of truth for the companion files a model is loaded with when
// the caller names none: the speculative draft and the vision projector.
// Users get speculative decoding and vision without any flag; an explicit
// --speculative / --dflash-model / mmproj / "speculative" / "draft_model_path"
// always wins (callers only ask when nothing was supplied). Mirrors
// kv_defaults.hpp: keyed by GGUF architecture, guarded by companion_defaults_test.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"

namespace mbufo::server {

struct CompanionDefaults {
  std::string speculative;       // "dflash2", "mtp", "dspark" or empty (off)
  std::string draft_model_path;  // companion draft, when speculative is set
  std::string vision_model_path; // mmproj projector, empty = no vision
  std::uint32_t default_draft_tokens{0};  // 0 = caller/global default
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

/// Sorted *.gguf files directly under `dir` whose lowercase name contains
/// `token`.
[[nodiscard]] inline std::vector<std::filesystem::path> GgufContaining(
    const std::filesystem::path& dir, std::string_view token) {
  auto out = GgufWithPrefix(dir, "");
  std::erase_if(out, [&](const std::filesystem::path& p) {
    return LowerAscii(p.filename().string()).find(token) == std::string::npos;
  });
  return out;
}

/// Minimal GGUF header scan: does the file carry a tensor named `wanted`?
/// Reads only the header region (metadata + tensor table). Returns true when
/// the file cannot be parsed (legacy/unknown layout: assume compatible)
/// so small fixtures and future formats keep working.
[[nodiscard]] inline bool GgufHasTensor(const std::filesystem::path& path,
                                        std::string_view wanted) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return true;
  std::vector<char> buf(16ull << 20);
  in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
  const std::size_t n = static_cast<std::size_t>(in.gcount());
  std::size_t off = 0;
  auto need = [&](std::size_t k) { return off + k <= n && n > 0; };
  auto u32 = [&]() -> std::uint32_t {
    std::uint32_t v = 0;
    if (need(4)) std::memcpy(&v, buf.data() + off, 4);
    off += 4;
    return v;
  };
  auto u64 = [&]() -> std::uint64_t {
    std::uint64_t v = 0;
    if (need(8)) std::memcpy(&v, buf.data() + off, 8);
    off += 8;
    return v;
  };
  auto str = [&]() -> std::string_view {
    const std::uint64_t len = u64();
    if (len > n || off + len > n) { off = n; return {}; }
    std::string_view v(buf.data() + off, static_cast<std::size_t>(len));
    off += static_cast<std::size_t>(len);
    return v;
  };
  if (n < 8 || std::memcmp(buf.data(), "GGUF", 4) != 0) return true;
  off = 4;
  (void)u32();  // version
  const std::uint64_t ntensors = u64();
  const std::uint64_t nkv = u64();
  const auto elem_size = [](std::uint32_t t) -> std::size_t {
    switch (t) {
      case 0: case 1: case 7: return 1;
      case 2: case 3: return 2;
      case 4: case 5: case 6: return 4;
      case 10: case 11: case 12: return 8;
      default: return 0;
    }
  };
  std::function<void(std::uint32_t)> skip_value =
      [&](std::uint32_t t) {
        if (t == 8) { (void)str(); return; }
        if (t == 9) {
          const std::uint32_t et = u32();
          const std::uint64_t cnt = u64();
          for (std::uint64_t i = 0; i < cnt && off < n; ++i) skip_value(et);
          return;
        }
        off += elem_size(t);
      };
  for (std::uint64_t i = 0; i < nkv && off < n; ++i) {
    (void)str();
    skip_value(u32());
  }
  for (std::uint64_t i = 0; i < ntensors && off < n; ++i) {
    const std::string_view name = str();
    if (name == wanted) return true;
    const std::uint32_t ndims = u32();
    for (std::uint32_t d = 0; d < ndims; ++d) (void)u64();
    (void)u32();
    (void)u64();
  }
  return off >= n;  // ran out of buffer mid-table: assume compatible
}

/// Flash-Next drafts with DFlash2 only over a Q8_0 token embedding and output
/// head; the engine refuses to load any other pair. Remembered per file, since
/// the admin page asks on every listing.
[[nodiscard]] inline bool TakesFlashNextDflash2(
    const std::filesystem::path& model) {
  static std::mutex mutex;
  static std::map<std::pair<std::string, std::filesystem::file_time_type>, bool>
      known;
  std::error_code ec;
  const auto key = std::make_pair(model.string(),
                                  std::filesystem::last_write_time(model, ec));
  if (ec)
    return false;
  const std::lock_guard<std::mutex> lock(mutex);
  if (const auto it = known.find(key); it != known.end())
    return it->second;
  std::string error;
  const auto reader = core::GgufReader::OpenFile(model.string(), &error);
  const auto q8 = [&](std::string_view name) {
    const auto* tensor = reader->FindTensor(name);
    return tensor != nullptr && tensor->type == core::GgmlType::kQ8_0;
  };
  return known[key] = reader && q8("token_embd.weight") && q8("output.weight");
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
  } else if (arch == "gemma4") {
    // Gemma 4 (E2B/E4B/12B/26B): the mmproj projector beside the model serves
    // vision AND audio (gemma4ua); the MTP draft ships in an MTP/ subdir
    // (or beside the model as mtp-*.gguf).
    auto mm = detail::GgufWithPrefix(dir, "mmproj");
    out.vision_model_path = detail::Pick(mm, "bf16");
    auto mtp = detail::GgufWithPrefix(dir / "MTP", "mtp-");
    if (mtp.empty()) mtp = detail::GgufWithPrefix(dir, "mtp-");
    out.draft_model_path = detail::Pick(mtp, "");
    if (!out.draft_model_path.empty()) out.speculative = "mtp";
  } else if (arch == "qwen4exp") {
    // Qwen3.8-Flash-Next, Qwen4-35B and Agnes: projector beside the model (its
    // name may carry the model's), MTP draft in MTP/ or beside the model.
    out.vision_model_path =
        detail::Pick(detail::GgufWithPrefix(dir, "mmproj"), "bf16");
    auto mtp = detail::GgufWithPrefix(dir / "MTP", "mtp-");
    if (mtp.empty())
      mtp = detail::GgufWithPrefix(dir, "mtp-");
    // Flash-Next: incoai's DFlash2 measured faster than MTP. Its weights often
    // sit in a quant folder with the drafts one level up.
    if (detail::LowerAscii(model_path.filename().string())
            .find("qwen3.8-flash-next") != std::string::npos) {
      const auto up = dir.parent_path();
      for (const auto& at : {dir / "DFlash2", dir, up / "DFlash2", up}) {
        auto drafts = detail::GgufContaining(at, "flash-next-dflash2");
        // The engine reads the Q4_K_M recipe only.
        std::erase_if(drafts, [](const std::filesystem::path& p) {
          return detail::LowerAscii(p.filename().string()).find("q4_k_m") ==
                 std::string::npos;
        });
        if (drafts.empty())
          continue;
        if (detail::TakesFlashNextDflash2(model_path)) {
          out.speculative = "dflash2";
          out.draft_model_path = drafts.front().string();
          return out;
        }
        break;
      }
      if (mtp.empty())
        mtp = detail::GgufWithPrefix(up / "MTP", "mtp-");
    }
    // Swift keeps the base model's MTP head and ships no file of its own.
    if (mtp.empty() && detail::LowerAscii(model_path.filename().string())
                               .find("swift-qwen4-35b") != std::string::npos)
      mtp = detail::GgufWithPrefix(dir.parent_path() / "qwen4-35b-a3b" / "MTP",
                                   "mtp-");
    out.draft_model_path = detail::Pick(mtp, "q8_0");
    if (!out.draft_model_path.empty())
      out.speculative = "mtp";
  } else if (arch == "qwen35" &&
             detail::LowerAscii(model_path.filename().string())
                     .find("qwen3.8-27b") != std::string::npos) {
    out.draft_model_path =
        detail::Pick(detail::GgufContaining(dir, "dflash2"), "q4_k_m");
    if (!out.draft_model_path.empty())
      out.speculative = "dflash2";
  } else if (arch == "inkling2") {
    // Prefer the Eagle3/Neutrino-2 draft (32.8K restricted vocab, faster at
    // high concurrency and lower RAM) when present beside the model, then fall
    // back to the native DFlash2 draft, and finally to DSpark.
    auto eagle = detail::GgufContaining(dir, "eagle");
    if (eagle.empty()) {
      eagle = detail::GgufContaining(dir, "neutrino");
      std::erase_if(eagle, [](const std::filesystem::path& p) {
        return detail::LowerAscii(p.filename().string()).find("draft") ==
               std::string::npos;
      });
    }
    // Prefer an explicit draft file over a same-family backbone GGUF
    // (e.g. neutrino-2-draft.gguf next to neutrino-2-packed.gguf).
    out.draft_model_path = detail::Pick(eagle, "draft");
    if (!out.draft_model_path.empty()) {
      out.default_draft_tokens = 4;
    } else {
      out.draft_model_path =
          detail::Pick(detail::GgufContaining(dir, "dflash2"), "q4_k_m");
      if (!out.draft_model_path.empty()) {
        out.default_draft_tokens = 7;
      } else {
        out.draft_model_path =
            detail::Pick(detail::GgufWithPrefix(dir, "dspark-"), "bf16");
      }
    }
    if (!out.draft_model_path.empty())
      out.speculative = "dspark";
  } else if (arch == "hy_v4_flash") {
    auto mm = detail::GgufWithPrefix(dir, "mmproj");
    out.vision_model_path = detail::Pick(mm, "bf16");
    auto dfly = detail::GgufContaining(dir, "dfly");
    if (dfly.empty()) dfly = detail::GgufContaining(dir / "draft", "dfly");
    out.draft_model_path = detail::Pick(dfly, "q8_0");
    if (!out.draft_model_path.empty())
      out.speculative = "dspark";
  } else if (arch.starts_with("deepseek4")) {
    auto drafts = detail::GgufContaining(dir / "dspark", "dspark");
    if (drafts.empty())
      drafts = detail::GgufContaining(dir, "dspark");
    out.draft_model_path = detail::Pick(drafts, "");
    if (!out.draft_model_path.empty())
      out.speculative = "dspark";
  }
  return out;
}

}  // namespace mbufo::server

#endif  // MBUFO_SERVER_COMPANION_DEFAULTS_HPP_