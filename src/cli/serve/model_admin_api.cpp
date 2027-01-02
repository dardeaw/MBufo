#include "src/cli/serve/model_admin_api.hpp"
#include "src/cli/serve/npu_vision_service.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/serve/admin_ops.hpp"
#include "src/cli/serve/companion_defaults.hpp"
#include "src/cli/serve/kv_defaults.hpp"
#ifdef MBUFO_ENABLE_NPU
#include "src/cli/serve/npu_servable_host.hpp"
#endif
#include "src/cli/serve/npu_serve_wire.hpp"
#include "src/cli/serve/npu_sidecar_proxy.hpp"

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include "mbufo_build_version.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/model_admin_ui.hpp"
#include "src/core/compute/npu/npu_servable.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/core/platform/os_info.hpp"

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#endif

namespace mbufo::server {
namespace {

std::uint64_t NowSteadyMs() {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

/// Defense in depth: drop retained cache Sessions before the backend's
/// device memory is released (registry Remove does the same; this
/// covers any path that releases memory first).
void ClearBackendRetainedCaches(const std::string& id,
                                ModelRegistry* registry) {
  if (registry == nullptr) return;
  if (auto backend = registry->Resolve(id); backend != nullptr)
    backend->ClearRetainedCaches();
}

HttpResponse AdminOk(json::Value body) {
  return {
      .status = 200,
      .reason = "OK",
      .body = body.dump(),
      .headers = {{"Cache-Control", "no-store, no-cache, must-revalidate"}}};
}

HttpResponse AdminErr(int status, const std::string& reason,
                      const std::string& message, const std::string& code) {
  json::Value obj = json::Value::object();
  obj["message"] = message;
  obj["type"] = "admin_error";
  obj["code"] = code;
  json::Value e = json::Value::object();
  e["error"] = std::move(obj);
  return {.status = status, .reason = reason, .body = e.dump()};
}

std::string ToLowerAscii(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

/// Catalog-visible GGUF facts read from the file header (the same numbers the
/// loader trusts). `native_context` is the architecture's trained context;
/// `yarn_extension_supported` is true only where the runtime can extend past
/// native at load time (inference_backend.cpp gates --enable-yarn to
/// qwen4exp); `rope_scaling` mirrors the GGUF-declared scaling, if any, for
/// display only. Unreadable files yield empty values so the UI can fall back.
struct GgufCatalogFacts {
  std::string architecture;
  std::uint64_t native_context{0};
  bool yarn_extension_supported{false};
  bool npu_capable{false};
  bool fusion_capable{false};
  std::string rope_scaling_type;
  double rope_scaling_factor{0.0};
  std::uint64_t rope_scaling_original_context{0};
  // clip (mmproj) facts: audio projector present (mm.a.*) and encoder-free
  // projector (v.patch_norm.*) that the gemma4 engine can actually load.
  bool mmproj_has_audio_encoder{false};
  bool mmproj_encoder_free{false};
};

GgufCatalogFacts ReadGgufCatalogFacts(const std::string& path) {
  GgufCatalogFacts facts;
  std::string error;
  const auto reader = core::GgufReader::OpenFile(path, &error);
  if (reader == nullptr)
    return facts;
  const auto arch = reader->GetMetadataString("general.architecture");
  if (!arch.has_value())
    return facts;
  facts.architecture = std::string(*arch);
  const std::string& a = facts.architecture;
  if (const auto ctx = reader->GetMetadataUint64(a + ".context_length");
      ctx.has_value()) {
    facts.native_context = *ctx;
  }
  if (const auto t = reader->GetMetadataString(a + ".rope.scaling.type");
      t.has_value()) {
    facts.rope_scaling_type = std::string(*t);
  }
  if (const auto f = reader->GetMetadataFloat32(a + ".rope.scaling.factor");
      f.has_value()) {
    facts.rope_scaling_factor = static_cast<double>(*f);
  }
  if (const auto o = reader->GetMetadataUint64(
          a + ".rope.scaling.original_context_length");
      o.has_value()) {
    facts.rope_scaling_original_context = *o;
  }
  // Runtime truth, mirroring InferenceBackend::load: --enable-yarn is
  // qwen4exp-only (Flash-Next extends past its 262144 native; Qwen4 shares
  // the arch but its 1048576 native already covers the ladder, so the UI
  // treats >native options as YaRN only for Flash-Next via native_context).
  facts.yarn_extension_supported = (a == "qwen4exp");
  // NPU lane truth, mirroring InferenceBackend::load: only these encoder
  // archs run on XDNA2 in-process (qwen3 chat GGUFs are GPU-only).
  bool qwen3_encoder = false;
  if (a == "qwen3") {
    if (reader->GetMetadataUint32("qwen3.pooling_type").has_value()) {
      qwen3_encoder = true;
    } else {
      std::string ident(reader->GetMetadataString("general.name").value_or(""));
      ident += ' ';
      ident += reader->GetMetadataString("general.basename").value_or("");
      ident += ' ';
      ident += path;
      for (auto& ch : ident) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      }
      qwen3_encoder = (ident.find("rerank") != std::string::npos);
    }
  }
  facts.npu_capable =
      (a == "embedding_gemma2" || a == "bert" || qwen3_encoder);
  facts.fusion_capable = (a == "inkling2");
  if (a == "clip") {
    facts.mmproj_has_audio_encoder =
        reader->FindTensor("mm.a.input_projection.weight") != nullptr;
    facts.mmproj_encoder_free =
        reader->FindTensor("v.patch_norm.1.weight") != nullptr;
  }
  return facts;
}

/// Compute devices a GGUF model can load on.
json::Value AllowedDevicesJson(const GgufCatalogFacts& facts) {
  json::Value devices = json::Value::array();
  devices.push_back("gpu");
  if (facts.npu_capable)
    devices.push_back("npu");
  if (facts.fusion_capable)
    devices.push_back("fusion");
  return devices;
}

/// KV options the requested model actually honors, in UI preference order.
/// DeepSeek V4 / V4.1 use model-fixed MLA compressed KV (only "f16" is accepted
/// on the wire); all other GPU chat engines (including inkling2/neutrino-2 and
/// hy_v4_flash) accept all five modes. Encoders/sidecars have no KV.
std::vector<std::string> CatalogKvOptions(const std::string& arch,
                                          bool is_chat_gpu) {
  if (!is_chat_gpu)
    return {};
  if (arch == "deepseek4" || arch == "deepseek4-dspark" ||
      arch == "deepseek41" || arch == "deepseek41-dspark") {
    return {"f16"};
  }
  return {"k8v4", "q8", "k4v8", "q4", "f16"};
}

// Strip multi-shard suffix "-00001-of-00004" when deriving a clean model ID.
std::string DeriveId(const std::string& path) {
  std::filesystem::path p(path);
  std::string name = p.stem().string();
  const auto pos = name.find("-00001-of-");
  if (pos != std::string::npos) {
    name = name.substr(0, pos);
  }
  if (name.empty())
    name = path;
  return name;
}

bool IsNonFirstShard(std::string_view filename) {
  const auto pos = filename.find("-of-");
  if (pos == std::string_view::npos || pos < 6)
    return false;
  const auto shard_part = filename.substr(pos - 6, 6);
  if (shard_part[0] != '-')
    return false;
  for (std::size_t i = 1; i < 6; ++i) {
    if (shard_part[i] < '0' || shard_part[i] > '9')
      return false;
  }
  return shard_part != "-00001";
}

// Collect shard paths when given "-00001-of-NNNNN.gguf", else just `{p}`.
std::vector<std::filesystem::path> CollectGgufShards(const std::string& path) {
  std::error_code ec;
  std::filesystem::path p(path);
  const std::string fname = p.filename().string();
  const auto pos = fname.find("-00001-of-");
  if (pos != std::string::npos && p.has_parent_path()) {
    const std::string prefix = fname.substr(0, pos + 1);
    const std::string suffix = fname.substr(pos + 6);
    std::vector<std::filesystem::path> shards;
    for (const auto& entry :
         std::filesystem::directory_iterator(p.parent_path(), ec)) {
      if (ec || !entry.is_regular_file(ec))
        continue;
      const std::string ename = entry.path().filename().string();
      if (ename.size() == fname.size() && ename.rfind(prefix, 0) == 0 &&
          ename.substr(pos + 6) == suffix) {
        shards.push_back(entry.path());
      }
    }
    if (!shards.empty())
      return shards;
  }
  return {p};
}

// Compute total GGUF bytes across all shards when given "-00001-of-NNNNN.gguf".
std::size_t TotalGgufBytes(const std::string& path) {
  std::error_code ec;
  std::size_t total = 0;
  for (const auto& shard : CollectGgufShards(path)) {
    const auto sz = std::filesystem::file_size(shard, ec);
    if (!ec)
      total += static_cast<std::size_t>(sz);
  }
  return total;
}

// Returns byte size of SSD-streamed PLE table (`per_layer_token_embd.weight`)
// in one GGUF shard header, or 0 if absent/unreadable.
std::size_t GgufSsdPleBytes(const std::filesystem::path& shard) {
  std::ifstream f(shard, std::ios::binary);
  if (!f)
    return 0;
  auto rd_u32 = [&](std::uint32_t& out) -> bool {
    return static_cast<bool>(f.read(reinterpret_cast<char*>(&out), 4));
  };
  auto rd_u64 = [&](std::uint64_t& out) -> bool {
    return static_cast<bool>(f.read(reinterpret_cast<char*>(&out), 8));
  };
  std::uint32_t magic = 0, version = 0;
  std::uint64_t n_tensors = 0, n_kv = 0;
  if (!rd_u32(magic) || !rd_u32(version) || !rd_u64(n_tensors) ||
      !rd_u64(n_kv) || magic != 0x46554747u || version < 2 || version > 3 ||
      n_tensors > 200000 || n_kv > 200000) {
    return 0;
  }
  auto skip_str = [&](std::string* out = nullptr) -> bool {
    std::uint64_t len = 0;
    if (!rd_u64(len) || len > (16ull << 20))
      return false;
    if (out != nullptr && len <= 256) {
      out->resize(static_cast<std::size_t>(len));
      return static_cast<bool>(
          f.read(out->data(), static_cast<std::streamsize>(len)));
    }
    f.seekg(static_cast<std::streamoff>(len), std::ios::cur);
    return static_cast<bool>(f);
  };
  auto skip_val = [&](auto& self, std::uint32_t t, int depth) -> bool {
    if (depth > 8)
      return false;
    switch (t) {
      case 0:
      case 1:
      case 7:
        f.seekg(1, std::ios::cur);
        return static_cast<bool>(f);
      case 2:
      case 3:
        f.seekg(2, std::ios::cur);
        return static_cast<bool>(f);
      case 4:
      case 5:
      case 6:
        f.seekg(4, std::ios::cur);
        return static_cast<bool>(f);
      case 10:
      case 11:
      case 12:
        f.seekg(8, std::ios::cur);
        return static_cast<bool>(f);
      case 8:
        return skip_str();
      case 9: {
        std::uint32_t et = 0;
        std::uint64_t cnt = 0;
        if (!rd_u32(et) || !rd_u64(cnt) || cnt > 2000000)
          return false;
        for (std::uint64_t i = 0; i < cnt; ++i) {
          if (!self(self, et, depth + 1))
            return false;
        }
        return true;
      }
      default:
        return false;
    }
  };
  for (std::uint64_t i = 0; i < n_kv; ++i) {
    std::uint32_t vt = 0;
    if (!skip_str() || !rd_u32(vt) || !skip_val(skip_val, vt, 0))
      return 0;
  }
  for (std::uint64_t i = 0; i < n_tensors; ++i) {
    std::string name;
    std::uint32_t nd = 0, tt = 0;
    std::uint64_t off = 0, elems = 1;
    if (!skip_str(&name) || !rd_u32(nd) || nd > 8)
      return 0;
    for (std::uint32_t d = 0; d < nd; ++d) {
      std::uint64_t dim = 0;
      if (!rd_u64(dim))
        return 0;
      elems *= dim;
    }
    if (!rd_u32(tt) || !rd_u64(off))
      return 0;
    if (name == "per_layer_token_embd.weight") {
      switch (tt) {
        case 0:
          return static_cast<std::size_t>(elems * 4);
        case 1:
        case 30:
          return static_cast<std::size_t>(elems * 2);
        case 8:
          return static_cast<std::size_t>((elems / 32) * 34);
        case 20:
          return static_cast<std::size_t>((elems / 32) * 18);
        case 43:  // F8_E4M3 (1 byte/elem)
          return static_cast<std::size_t>(elems);
        case 134:
          return static_cast<std::size_t>((elems / 32) * 14);
        default:
          return 0;
      }
    }
  }
  return 0;
}

// Resident GPU VRAM estimate: total GGUF bytes minus SSD-streamed PLE table
// (`per_layer_token_embd.weight`), plus ~6% KV/scratch overhead and 512 MiB
// floor.
std::size_t EstimateResidentBytes(const std::string& path) {
  std::error_code ec;
  std::size_t size = 0;
  std::size_t ssd_ple = 0;
  for (const auto& shard : CollectGgufShards(path)) {
    const auto sz = std::filesystem::file_size(shard, ec);
    if (!ec)
      size += static_cast<std::size_t>(sz);
    ssd_ple += GgufSsdPleBytes(shard);
  }
  if (size == 0)
    return 0;  // unknown; caller treats 0 as "cannot gate"
  const std::size_t vram_weights = size > ssd_ple ? size - ssd_ple : size;
  constexpr std::size_t kMib = 1024ull * 1024ull;
  return static_cast<std::size_t>(vram_weights + vram_weights / 16 +
                                  512 * kMib);
}

#if !defined(_WIN32)
std::size_t ReadProcMemKiB(const char* file_path, std::string_view key) {
  std::ifstream input(file_path);
  std::string line;
  while (std::getline(input, line)) {
    if (line.rfind(key, 0) != 0)
      continue;
    std::istringstream stream(line.substr(key.size()));
    std::size_t kib = 0;
    stream >> kib;
    return kib;
  }
  return 0;
}
#endif  // !defined(_WIN32) ReadProcMemKiB

/// True resident set of one pid from /proc/<pid>/status, 0 when the
/// process is gone or unreadable. Sidecar rows segment the memory
/// bar on this instead of their static peak-RSS spec estimate
/// (an image sidecar claims its peak but idles at ~1.4 GiB RSS;
/// the overstatement drove the System & KV residual negative and
/// the segment vanished).
std::size_t ProcessRssBytes(std::int32_t pid) {
  if (pid <= 0) return 0;
#if defined(_WIN32)
  // Windows: /proc doesn't exist, return 0 (will use static estimates)
  return 0;
#else
  return ReadProcMemKiB(
             ("/proc/" + std::to_string(pid) + "/status").c_str(),
             "VmRSS:") *
         1024ull;
#endif
}

struct MemorySnapshot {
  std::size_t host_total_bytes{0};
  std::size_t host_available_bytes{0};
  std::size_t process_rss_bytes{0};
  std::optional<std::size_t> device_free_bytes;

  std::optional<std::size_t> EffectiveFreeBytes() const {
    if (device_free_bytes.has_value() && host_available_bytes > 0) {
      return std::min(*device_free_bytes, host_available_bytes);
    }
    if (device_free_bytes.has_value())
      return *device_free_bytes;
    if (host_available_bytes > 0)
      return host_available_bytes;
    return std::nullopt;
  }

  json::Value ToJson() const {
    json::Value mem = json::Value::object();
    mem["host_total_mib"] = host_total_bytes >> 20;
    mem["host_available_mib"] = host_available_bytes >> 20;
    mem["process_rss_mib"] = process_rss_bytes >> 20;
    if (device_free_bytes.has_value()) {
      mem["device_free_mib"] = *device_free_bytes >> 20;
    } else {
      mem["device_free_mib"] = nullptr;
    }
    if (const auto eff = EffectiveFreeBytes(); eff.has_value()) {
      mem["effective_free_mib"] = *eff >> 20;
    } else {
      mem["effective_free_mib"] = nullptr;
    }
    return mem;
  }
};

MemorySnapshot QueryMemorySnapshot(const MemoryProbe& probe) {
  MemorySnapshot snap;
  // Total/available RAM always come from OS detection, on every
  // platform and every machine: platform::QueryHostMemory reads
  // /proc/meminfo (MemTotal/MemAvailable, sysconf fallback) on
  // Linux and GlobalMemoryStatusEx on Windows. Never hardcode a
  // total (126976 MiB was one Strix Halo SKU) and never invent one:
  // an undetected total stays 0 and the UI shows "unknown".
  if (const auto host = platform::QueryHostMemory(); host.has_value()) {
    snap.host_total_bytes = host->total_bytes;
    snap.host_available_bytes = host->available_bytes;
  }
#if defined(_WIN32)
  PROCESS_MEMORY_COUNTERS counters{sizeof(counters)};
  if (GetProcessMemoryInfo(GetCurrentProcess(), &counters,
                           sizeof(counters)) != FALSE) {
    snap.process_rss_bytes =
        static_cast<std::size_t>(counters.WorkingSetSize);
  }
#else
  snap.process_rss_bytes =
      ReadProcMemKiB("/proc/self/status", "VmRSS:") * 1024ull;
#endif
  if (probe) {
    snap.device_free_bytes = probe();
  }
  return snap;
}

enum class GgufRole {
  kMainModel,
  kMmproj,
  kDraftMtp,
  kDraftDFlash,
  kDraftDSpark,
};

GgufRole ClassifyGguf(const std::filesystem::path& p) {
  const std::string lower_name = ToLowerAscii(p.filename().string());
  const std::string lower_parent =
      p.has_parent_path() ? ToLowerAscii(p.parent_path().filename().string())
                          : "";
  if (lower_name.rfind("mmproj", 0) == 0 ||
      lower_name.find("mmproj") != std::string::npos) {
    return GgufRole::kMmproj;
  }
  if (lower_parent == "mtp" || lower_name.rfind("mtp-", 0) == 0 ||
      lower_name.find("-mtp-") != std::string::npos) {
    return GgufRole::kDraftMtp;
  }
  if (lower_parent == "draft" || lower_parent == "drafts" ||
      lower_name.find("draft") != std::string::npos) {
    if (lower_name.find("dspark") != std::string::npos) {
      return GgufRole::kDraftDSpark;
    }
    if (lower_name.find("mtp") != std::string::npos) {
      return GgufRole::kDraftMtp;
    }
    return GgufRole::kDraftDFlash;
  }
  if (lower_name.find("dflash") != std::string::npos) {
    return GgufRole::kDraftDFlash;
  }
  if (lower_name.find("dspark") != std::string::npos ||
      lower_name.find("dfly") != std::string::npos) {
    return GgufRole::kDraftDSpark;
  }
  return GgufRole::kMainModel;
}

}  // namespace

void ApplyCompanionDraft(AdminLoadRequest* request) {
  if (!request->speculative.empty())
    return;
  request->speculative = "off";
  if (request->device != "gpu" || request->path.empty() ||
      !request->draft_model_path.empty())
    return;
  const auto companions = CompanionDefaultsFor(
      ReadGgufCatalogFacts(request->path).architecture, request->path);
  if (companions.speculative.empty())
    return;
  request->speculative = companions.speculative;
  request->draft_model_path = companions.draft_model_path;
  if (request->max_draft_tokens == 0 && companions.default_draft_tokens > 0) {
    request->max_draft_tokens = companions.default_draft_tokens;
  }
}

ModelCapabilityProfile ClassifyModelCapabilities(std::string_view id_or_name,
                                                 std::string_view family,
                                                 std::string_view path,
                                                 bool has_mmproj,
                                                 std::string_view spec_kind,
                                                 bool mmproj_has_audio = false) {
  ModelCapabilityProfile prof;
  const std::string hay =
      ToLowerAscii(std::string(id_or_name) + " " + std::string(family) + " " +
                   std::string(path));
  if (hay.find("rerank") != std::string::npos) {
    prof.task = "reranker";
    prof.badges.push_back("RERANKER");
  } else if (hay.find("embed") != std::string::npos ||
             hay.find("bge-m3") != std::string::npos) {
    prof.task = "embedding";
    prof.badges.push_back("EMBEDDING");
  } else if (hay.find("asr") != std::string::npos ||
             hay.find("whisper") != std::string::npos ||
             hay.find("cohere-transcribe") != std::string::npos) {
    prof.task = "audio";
    prof.has_audio = true;
    prof.badges.push_back("AUDIO");
  } else if (hay.find("tts") != std::string::npos) {
    prof.task = "tts";
    prof.has_audio = true;
    prof.badges.push_back("SPEECH");
  } else if (hay.find("d3-") != std::string::npos ||
             hay.find("d3:") != std::string::npos ||
             hay.find("d3_decide") != std::string::npos ||
             hay.find("decision") != std::string::npos ||
             hay.find("systemone") != std::string::npos) {
    prof.task = "decide";
    prof.badges.push_back("DECIDE");
  } else {
    prof.task = "chat";
    prof.badges.push_back("CHAT");
  }

  const bool is_gemma4 = hay.find("gemma-4") != std::string::npos ||
                         hay.find("gemma4") != std::string::npos;
  const bool is_glimmer = hay.find("muse-glimmer") != std::string::npos ||
                          hay.find("glimmer") != std::string::npos;
  const bool is_qwen38 = hay.find("qwen3.8") != std::string::npos ||
                         hay.find("qwen4") != std::string::npos;
  const bool is_inkling = hay.find("inkling") != std::string::npos;
  const bool is_neutrino = hay.find("neutrino") != std::string::npos;

  if (has_mmproj || is_glimmer || is_qwen38 || (is_inkling && !is_neutrino) ||
                     hay.find("-vl") != std::string::npos ||
                     hay.find("vision") != std::string::npos) {
    prof.has_vision = true;
    prof.badges.push_back("VISION");
  }
  if ((is_gemma4 && has_mmproj && mmproj_has_audio) ||
      hay.find("audio") != std::string::npos ||
      hay.find("omni") != std::string::npos ||
      hay.find("asr") != std::string::npos ||
      hay.find("whisper") != std::string::npos ||
      hay.find("cohere-transcribe") != std::string::npos) {
    prof.has_audio = true;
    if (prof.task != "audio")
      prof.badges.push_back("AUDIO");
  }
  if (prof.task == "chat") {
    prof.has_tools = true;
    prof.badges.push_back("TOOLS");
  }
  if (!spec_kind.empty() && spec_kind != "off") {
    std::string upper_spec(spec_kind);
    for (char& c : upper_spec) {
      c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    prof.badges.push_back(upper_spec);
  }
  return prof;
}

struct ModelAdminService::NpuHolderStorage {
#ifdef MBUFO_ENABLE_NPU
  npu_wire::NpuServableHost host;
#endif
};

ModelAdminService::ModelAdminService(std::shared_ptr<ModelRegistry> registry,
                                     ModelLoader loader, MemoryProbe probe,
                                     DeviceUsageProbe usage,
                                     std::filesystem::path observed_file)
    : registry_(std::move(registry)),
      loader_(std::move(loader)),
      probe_(std::move(probe)),
      usage_(std::move(usage)),
      observed_(observed_file.empty() ? nullptr
                                      : std::make_unique<ObservedMemoryStore>(
                                            std::move(observed_file))),
      npu_holder_(std::make_unique<NpuHolderStorage>()) {}

ModelAdminService::~ModelAdminService() = default;

std::uint64_t ModelAdminService::DeviceUsageBytes() const {
  if (!usage_)
    return 0;
  const auto info = usage_();
  return info.has_value() ? info->usage_bytes : 0;
}

std::string ModelAdminService::ExceedsDevice(const LoadMemory& memory) const {
  const auto device = usage_ ? usage_() : std::nullopt;
  if (!device.has_value() || memory.gate_bytes <= device->budget_bytes)
    return {};
  return "this configuration needs ~" +
         std::to_string(memory.total_bytes >> 20) +
         " MiB and the device allows " +
         std::to_string(device->budget_bytes >> 20) +
         " MiB; nothing was ejected. Lower the context or change the device";
}

ModelMemoryFacts ModelAdminService::CachedFacts(
    const std::string& path) const {
  std::error_code ec;
  const auto written = std::filesystem::last_write_time(path, ec);
  if (ec)
    return {};
  const std::lock_guard<std::mutex> lock(facts_mutex_);
  if (const auto it = facts_.find(path);
      it != facts_.end() && it->second.written == written)
    return it->second.facts;
  std::uint64_t weights = 0;
  for (const auto& shard : CollectGgufShards(path)) {
    const auto size = std::filesystem::file_size(shard, ec);
    if (ec)
      continue;
    const std::uint64_t streamed = GgufSsdPleBytes(shard);
    weights += size > streamed ? size - streamed : size;
  }
  ModelMemoryFacts facts;
  facts.weight_bytes = weights;
  if (const auto reader = core::GgufReader::OpenFile(path))
    facts = ReadModelMemoryFacts(*reader, weights);
  facts_[path] = {written, facts};
  return facts;
}

ModelAdminService::LoadMemory ModelAdminService::PlanMemory(
    const AdminLoadRequest& request) const {
  LoadMemory out;
  const ModelMemoryFacts facts = CachedFacts(request.path);
  if (facts.weight_bytes == 0)
    return out;
  MemoryRequest memory{.device = request.device,
                       .max_context = request.max_context,
                       .sessions = request.session_count,
                       .kv_quant = request.kv_cache_quant};
  if (request.speculative != "off" && !request.draft_model_path.empty())
    memory.draft_bytes = TotalGgufBytes(request.draft_model_path);
  if (!request.vision_model_path.empty())
    memory.vision_bytes = TotalGgufBytes(request.vision_model_path);

  if (memory.max_context == 0)
    memory.max_context = facts.native_context;
  out.estimate = EstimateLoadMemory(facts, memory);
  out.key = ObservedMemoryStore::Key(request.path, memory);
  out.total_bytes = out.estimate.Total();
  if (observed_ != nullptr) {
    if (const auto seen = observed_->Find(out.key)) {
      out.total_bytes = *seen;
      out.measured = true;
    }
  }
  // The budget moves a little between queries: a load within 1% is attempted.
  out.gate_bytes = out.measured || out.estimate.exact
                       ? out.total_bytes / 100 * 99
                       : EstimateResidentBytes(request.path);
  return out;
}

std::uint64_t ModelAdminService::ResidentBytesOf(
    const ModelRegistry::Info& info) const {
  if (info.path.empty())
    return 0;
  // Alone on the device, the model holds whatever the process has committed.
  if (info.backend != "npu" && registry_->List().size() == 1) {
    if (const auto used = DeviceUsageBytes(); used != 0)
      return used;
  }
  AdminLoadRequest request;
  request.path = info.path;
  request.max_context = info.max_context;
  request.session_count = std::max<std::size_t>(1, info.total_sessions);
  request.kv_cache_quant = info.config.kv_cache_quant;
  request.speculative = info.config.speculative;
  request.draft_model_path = info.config.draft_model_path;
  request.vision_model_path = info.config.vision_model_path;
  request.device = NormalizeComputeDevice(info.backend);
  return PlanMemory(request).total_bytes;
}

void ModelAdminService::RecordLoad(const std::string& key,
                                   std::uint64_t usage_before,
                                   bool others_loaded) {
  constexpr std::uint64_t kCleanProcessBytes = std::uint64_t{512} << 20;
  if (observed_ == nullptr || key.empty() || failed_load_.load() ||
      (!others_loaded && usage_before > kCleanProcessBytes))
    return;
  const std::uint64_t after = DeviceUsageBytes();
  if (after <= usage_before)
    return;
  if (!observed_->Record(key, after - usage_before))
    Logger::Warn("admin", "event=observed_memory_write_failed");
}

HttpResponse ModelAdminService::Handle(const HttpRequest& req) {
  if (req.method == "GET" &&
      (req.path == "/" || req.path == "/admin" || req.path == "/admin/" ||
       req.path == "/admin/ui")) {
    return HandleUi(req);
  }
  // Single-modality servers (asr/tts/image): no GPU registry here.
  // Only static/read-only routes stay reachable; the rest 404s
  // instead of dereferencing a null registry.
  if (registry_ == nullptr) {
    const bool safe =
        ((req.method == "GET" &&
          (req.path == "/" || req.path == "/admin" || req.path == "/admin/" ||
           req.path == "/admin/ui" || req.path == "/admin/models" ||
           req.path == "/admin/catalog" || req.path == "/admin/model-mapping" ||
           req.path == "/admin/npu/status")) ||
         (req.method == "POST" &&
          (req.path == "/admin/load" || req.path == "/admin/eject")));
    if (!safe) {
      return AdminErr(404, "Not Found",
                      "admin registry not mounted on this server", "not_found");
    }
  }
  if (req.path == "/admin/models" && req.method == "GET")
    return HandleList(req);
  if (req.path == "/admin/catalog" && req.method == "GET")
    return HandleCatalog(req);
  if (req.path == "/admin/npu/status" && req.method == "GET")
    return HandleNpuStatus(req);
  if (req.path == "/admin/model-mapping" && req.method == "GET")
    return admin_ops::HandleGetModelMapping(req);
  if (req.path == "/admin/model-mapping/sync" && req.method == "POST")
    return admin_ops::HandleSyncModelMapping(req);
  if (req.path == "/admin/hf/files" && req.method == "GET")
    return admin_ops::HandleHfListFiles(req);
  if (req.path == "/admin/download" && req.method == "POST")
    return admin_ops::HandleStartDownload(req);
  if (req.path == "/admin/downloads" && req.method == "GET")
    return admin_ops::HandleListDownloads(req);
  if (req.path == "/admin/download/cancel" && req.method == "POST")
    return admin_ops::HandleCancelDownload(req);
  if (req.path == "/admin/update/check" && req.method == "GET")
    return admin_ops::HandleUpdateCheck(req);
  if (req.path == "/admin/update/apply" && req.method == "POST")
    return admin_ops::HandleUpdateApply(req);
  if (req.path == "/admin/update/status" && req.method == "GET")
    return admin_ops::HandleUpdateStatus(req);
  if (req.path == "/admin/auth/status" && req.method == "GET")
    return admin_ops::HandleAuthStatus(req);
  if (req.path == "/admin/auth/login" && req.method == "POST")
    return admin_ops::HandleAuthLogin(req);
  if (req.path == "/admin/auth/logout" && req.method == "POST")
    return admin_ops::HandleAuthLogout(req);
  if (req.path == "/admin/settings" && req.method == "GET") {
    std::string live_def;
    for (const auto& info : registry_->List()) {
      if (info.is_default) {
        live_def = info.id;
        break;
      }
    }
    return admin_ops::HandleGetSettings(req, live_def);
  }
  if (req.path == "/admin/settings" && req.method == "POST")
    return admin_ops::HandleSaveSettings(req);
  if (req.path == "/admin/mcp/schema" && req.method == "GET")
    return admin_ops::HandleGetMcpSchema(req);
  if (req.path == "/admin/server/restart" && req.method == "POST")
    return admin_ops::HandleServerRestart(req);
  if (req.path == "/admin/disk-cache" && req.method == "GET")
    return HandleDiskCacheList(req);
  if (req.path == "/admin/disk-cache/delete" && req.method == "POST")
    return HandleDiskCacheDelete(req);
  if (req.path == "/admin/load" && req.method == "POST")
    return HandleLoad(req);
  if (req.path == "/admin/estimate" && req.method == "POST")
    return HandleEstimate(req);
  if (req.path == "/admin/load/cancel" && req.method == "POST")
    return HandleLoadCancel(req);
  if (req.path == "/admin/reload" && req.method == "POST")
    return HandleReload(req);
  if (req.path == "/admin/eject" && req.method == "POST")
    return HandleEject(req);
  if (req.path == "/admin/reasoning" && req.method == "GET")
    return HandleReasoningList(req);
  if (req.path == "/admin/reasoning" && req.method == "POST")
    return HandleReasoningSet(req);
  if (req.path == "/admin/default" && req.method == "POST")
    return HandleSetDefault(req);
  return AdminErr(404, "Not Found", "no admin route for this path",
                  "not_found");
}

HttpResponse ModelAdminService::HandleNpuStatus(const HttpRequest&) {
  json::Value resp = json::Value::object();
  json::Value arr = json::Value::array();
  if (npu_registry_) {
    for (const auto& info : npu_registry_->List()) {
      json::Value row = json::Value::object();
      row["id"] = info.id;
      json::Value names = json::Value::array();
      for (const auto& n : info.names)
        names.push_back(n);
      row["names"] = std::move(names);
      row["lane"] = npu_wire::NpuLaneName(info.lane);
      row["kind"] = npu_wire::NpuKindName(info.kind);
      row["artifact"] = info.artifact;
      row["ready"] = info.ready;
      row["is_default"] = info.is_default;
      row["estimated_resident_mib"] =
          static_cast<std::size_t>(info.estimated_resident_mib);
      row["last_used_ms"] = static_cast<std::size_t>(info.last_used_ms);
      arr.push_back(std::move(row));
    }
  }
  resp["npu_models"] = std::move(arr);
  return AdminOk(std::move(resp));
}

HttpResponse ModelAdminService::HandleUi(const HttpRequest&) {
  HttpResponse resp;
  resp.status = 200;
  resp.reason = "OK";
  resp.headers.emplace_back("Content-Type", "text/html; charset=utf-8");
  resp.headers.emplace_back("Cache-Control",
                            "no-store, no-cache, must-revalidate, max-age=0");
  resp.headers.emplace_back("Pragma", "no-cache");
  resp.body = std::string(kModelAdminUiHtml);
  return resp;
}

HttpResponse ModelAdminService::HandleList(const HttpRequest&) {
  const bool has_gpu = (registry_ != nullptr);
  json::Value resp = json::Value::object();
  resp["object"] = "list";
  const auto lru_order =
      has_gpu ? registry_->LruCandidates() : std::vector<std::string>{};
  json::Value data = json::Value::array();
  const auto gpu_list =
      has_gpu ? registry_->List() : decltype(registry_->List()){};
  for (const auto& info : gpu_list) {
    json::Value row = json::Value::object();
    row["id"] = info.id;
    row["path"] = info.path;
    row["model_path"] = info.path;
    json::Value names = json::Value::array();
    for (const auto& name : info.names)
      names.push_back(name);
    row["names"] = std::move(names);
    row["context_length"] = static_cast<std::size_t>(info.max_context);
    row["ready"] = info.ready;
    row["reasoning"] = ReasoningCapabilityJson(info.reasoning);
    row["is_default"] = info.is_default;
    row["last_used_ms"] = static_cast<std::size_t>(info.last_used_ms);
    row["idle_ms"] = static_cast<std::size_t>(info.idle_ms);
    row["supports_images"] = info.supports_images;
    row["speculative"] = info.speculative;
    {
      std::string spec_s =
          (!info.config.speculative.empty() && info.config.speculative != "off")
              ? info.config.speculative
              : (info.speculative ? std::string("mtp") : std::string{});
      if (spec_s.empty() && !info.path.empty()) {
        // Capability (not active state): a companion draft sitting beside
        // the model earns the speculative badge on the loaded card even
        // when this load did not enable it. Active state stays in
        // row["speculative"] from the registry info.
        const auto comp = CompanionDefaultsFor(
            ReadGgufCatalogFacts(info.path).architecture, info.path);
        spec_s = comp.speculative;
      }
      const bool loaded_mm_audio =
          !info.config.vision_model_path.empty() &&
          ReadGgufCatalogFacts(info.config.vision_model_path)
              .mmproj_has_audio_encoder;
      const auto prof = ClassifyModelCapabilities(
          info.id, "", info.path,
          info.supports_images || !info.config.vision_model_path.empty(),
          spec_s, loaded_mm_audio);
      row["task"] = prof.task;
      row["has_vision"] = prof.has_vision;
      row["has_audio"] = prof.has_audio;
      row["has_tools"] = prof.has_tools;
      json::Value caps = json::Value::array();
      for (const auto& b : prof.badges)
        caps.push_back(b);
      row["capabilities"] = std::move(caps);
    }
    {
      json::Value aliases = json::Value::array();
      for (const auto& n : info.names) {
        if (n != info.id)
          aliases.push_back(n);
      }
      row["aliases"] = std::move(aliases);
    }
    row["kv_cache_quant"] = info.config.kv_cache_quant;
    row["is_implicit_default"] = info.is_implicit_default;
    {
      const GgufCatalogFacts facts = info.path.empty()
                                         ? GgufCatalogFacts{}
                                         : ReadGgufCatalogFacts(info.path);
      row["architecture"] = facts.architecture;
      row["native_context"] = facts.native_context;
      row["yarn_extension_supported"] = facts.yarn_extension_supported;
      row["rope_scaling_type"] = facts.rope_scaling_type;
      row["rope_scaling_factor"] = facts.rope_scaling_factor;
      row["rope_scaling_original_context"] =
          facts.rope_scaling_original_context;
      row["allowed_devices"] = AllowedDevicesJson(facts);
    }
    row["speculative_mode"] =
        info.config.speculative.empty() ? "off" : info.config.speculative;
    row["draft_model_path"] = info.config.draft_model_path;
    row["vision_model_path"] = info.config.vision_model_path;
    row["enable_yarn"] = info.config.enable_yarn;
    row["enable_disk_cache"] = info.config.enable_disk_cache;
    row["npu_quant"] = info.config.npu_quant;
    row["total_sessions"] = info.total_sessions;
    row["active_sessions"] = info.active_sessions;
    row["busy"] = info.active_sessions > 0;
    const std::size_t file_bytes =
        info.path.empty() ? 0 : TotalGgufBytes(info.path);
    const std::size_t est_bytes = ResidentBytesOf(info);
    row["file_size_mib"] = file_bytes >> 20;
    row["estimated_resident_mib"] = est_bytes >> 20;
    // True device residency when the backend can report one; the
    // memory bar segments on this, never on the file-size estimate
    // (which overstates weights-only models by the KV/session state
    // it cannot see and swallowed the System & KV residual).
    {
      std::size_t dev_bytes = 0;
      if (auto backend = registry_->Resolve(info.id); backend != nullptr)
        dev_bytes = backend->device_resident_bytes();
      if (dev_bytes > 0) row["device_resident_mib"] = dev_bytes >> 20;
    }
    row["backend"] = info.backend.empty() ? "gpu" : info.backend;
    if (gpu_list.size() == 1 && info.backend != "npu") {
      if (const auto used = DeviceUsageBytes(); used != 0)
        row["measured_resident_mib"] = used >> 20;
    }

    int lru_rank = -1;
    for (std::size_t i = 0; i < lru_order.size(); ++i) {
      if (lru_order[i] == info.id) {
        lru_rank = static_cast<int>(i + 1);
        break;
      }
    }
    row["lru_rank"] = lru_rank;

    json::Value sessions = json::Value::array();
    for (std::size_t i = 0; i < info.sessions.size(); ++i) {
      const auto& s = info.sessions[i];
      json::Value slot = json::Value::object();
      slot["id"] = i;
      slot["index"] = i;
      slot["processing"] = s.processing;
      slot["busy"] = s.processing;
      slot["speculative"] = s.speculative;
      slot["request_id"] =
          s.processing ? static_cast<std::int64_t>(s.request_id) : -1;
      slot["generated_tokens"] = s.generated_tokens;
      slot["cached_tokens"] = s.generated_tokens;
      slot["remaining_tokens"] =
          s.processing ? static_cast<std::int64_t>(s.remaining_tokens) : -1;
      sessions.push_back(std::move(slot));
    }
    row["sessions"] = std::move(sessions);
    data.push_back(std::move(row));
  }
  // Running sidecars appear as loaded models so the UI renders the same
  // cards (with Eject) as GPU models.
  for (const auto& st : GlobalSidecarManager().ListRunning()) {
    // Key by id, never by base_url: the five d3 tiers share port 8766 and
    // one base_url, so a base_url lookup always resolves to the first tier
    // (d3-lite-npu) and mislabels whichever tier is actually running.
    const SidecarLaunchSpec* spec = FindSidecarSpec(st.id);
    if (spec == nullptr)
      continue;
    json::Value row = json::Value::object();
    row["id"] = spec->id;
    row["path"] = spec->base_url;
    row["model_path"] = spec->base_url;
    json::Value names = json::Value::array();
    names.push_back(spec->id);
    row["names"] = std::move(names);
    row["context_length"] = 0;
    row["ready"] = true;
    row["is_default"] = false;
    row["task"] = spec->task;
    row["has_vision"] = false;
    row["has_audio"] = spec->task == "asr" || spec->task == "tts";
    row["has_tools"] = false;
    json::Value caps = json::Value::array();
    caps.push_back(spec->capability);
    row["capabilities"] = std::move(caps);
    row["total_sessions"] = 0;
    row["active_sessions"] = 0;
    row["busy"] = false;
    row["file_size_mib"] = 0;
    row["estimated_resident_mib"] =
        static_cast<std::uint64_t>(spec->estimated_resident_mib);
    row["id_suggestion"] = spec->id;
    row["backend"] = spec->backend;
    row["sidecar"] = true;
    row["default_port"] = spec->port;
    row["endpoint"] = spec->endpoint;
    row["pid"] = static_cast<std::int64_t>(st.pid);
    if (const std::size_t rss = ProcessRssBytes(st.pid); rss > 0)
      row["device_resident_mib"] = rss >> 20;
    row["external"] = st.external;
    row["warm"] = st.warm;
    row["warmup_ms"] = st.warmup_ms;
    if (!st.warmup_error.empty())
      row["warmup_error"] = st.warmup_error;
    row["ready"] = st.running && (st.warm || st.warmup_skipped);
    row["lru_rank"] = -1;
    if (spec->is_image()) {
      row["file_size_mib"] =
          static_cast<std::uint64_t>(spec->estimated_resident_mib);
      row["image_dtype"] = st.options.dtype;
      row["image_steps"] = static_cast<std::size_t>(st.options.steps);
      row["image_size"] = st.options.default_size;
      row["image_cpu_offload"] = st.options.cpu_offload;
    }
    json::Value sessions = json::Value::array();
    row["sessions"] = std::move(sessions);
    data.push_back(std::move(row));
  }
  // Loaded NPU in-process servables appear as loaded models so the UI
  // renders the same cards (amber border, NPU slots bar, Eject) as GPU
  // models. Task/capability mirror the catalog ExtraDir rows.
#ifdef MBUFO_ENABLE_NPU
  if (npu_registry_ != nullptr) {
    for (const auto& info : npu_registry_->List()) {
      if (!npu_holder_->host.IsLoaded(info.id))
        continue;
      std::string task = "chat";
      std::string cap = "NPU";
      if (info.lane == mbufo::core::npu::NpuModelLane::kAsr) {
        task = "audio";
        cap = "AUDIO";
      } else if (info.lane == mbufo::core::npu::NpuModelLane::kTts) {
        task = "tts";
        cap = "SPEECH";
      } else if (info.lane == mbufo::core::npu::NpuModelLane::kImage) {
        task = "image_generation";
        cap = "IMAGE";
      }
      json::Value row = json::Value::object();
      row["id"] = info.id;
      row["path"] = info.artifact;
      row["model_path"] = info.artifact;
      json::Value names = json::Value::array();
      for (const auto& n : info.names)
        names.push_back(n);
      row["names"] = std::move(names);
      row["context_length"] = 0;
      row["ready"] = true;
      row["is_default"] = info.is_default;
      row["task"] = task;
      row["has_vision"] = false;
      row["has_audio"] = task == "audio" || task == "tts";
      row["has_tools"] = false;
      json::Value caps = json::Value::array();
      caps.push_back(cap);
      row["capabilities"] = std::move(caps);
      row["total_sessions"] = 0;
      row["active_sessions"] = 0;
      row["busy"] = false;
      row["file_size_mib"] = 0;
      row["estimated_resident_mib"] =
          static_cast<std::uint64_t>(info.estimated_resident_mib);
      row["id_suggestion"] = info.id;
      row["backend"] = "npu";
      row["sidecar"] = false;
      row["lru_rank"] = -1;
      json::Value sessions = json::Value::array();
      row["sessions"] = std::move(sessions);
      data.push_back(std::move(row));
    }
  }
#endif
  for (const auto& v : GlobalNpuVisionService().LoadedModels()) {
    json::Value row = json::Value::object();
    row["id"] = v.id;
    row["path"] = v.path;
    row["model_path"] = v.path;
    json::Value names = json::Value::array();
    names.push_back(v.id);
    row["names"] = std::move(names);
    row["context_length"] = 2048;
    row["ready"] = true;
    row["is_default"] = false;
    row["task"] = v.task;
    row["has_vision"] = (v.task != "embedding");
    row["has_audio"] = false;
    row["has_tools"] = false;
    json::Value caps = json::Value::array();
    caps.push_back(v.capability);
    row["capabilities"] = std::move(caps);
    row["total_sessions"] = 0;
    row["active_sessions"] = 0;
    row["busy"] = false;
    row["file_size_mib"] = static_cast<std::uint64_t>(v.disk_mib);
    row["estimated_resident_mib"] = static_cast<std::uint64_t>(v.resident_mib);
    row["id_suggestion"] = v.id;
    row["backend"] = "npu";
    row["sidecar"] = false;
    row["lru_rank"] = -1;
    row["sessions"] = json::Value::array();
    data.push_back(std::move(row));
  }
  resp["build_sha"] = std::string(mbufo::build::kGitCommit) + "@" + mbufo::build::kBuildTimeUtc;
  resp["models"] = data;
  resp["data"] = std::move(data);
  resp["memory"] = QueryMemorySnapshot(probe_).ToJson();

  {
    // Uniform lifecycle of every in-process NPU servable (INpuServable).
    json::Value servables = json::Value::array();
    for (const auto& [sid, st] :
         mbufo::core::npu::NpuServableRegistry::Global().Snapshot()) {
      json::Value item = json::Value::object();
      item["id"] = sid;
      item["state"] = mbufo::core::npu::NpuServableStateName(st.state);
      item["ready"] = st.state == mbufo::core::npu::NpuServableState::kReady;
      item["warm"] = st.warmed;
      item["load_ms"] = st.load_ms;
      item["warmup_ms"] = st.warmup_ms;
      if (!st.last_error.empty())
        item["error"] = st.last_error;
      servables.push_back(std::move(item));
    }
    resp["npu_servables"] = std::move(servables);
  }

  {
    std::lock_guard lock(loading_state_mutex_);
    if (!loading_id_.empty()) {
      json::Value loading = json::Value::object();
      loading["active"] = true;
      loading["id"] = loading_id_;
      loading["path"] = loading_path_;
      const std::uint64_t now = NowSteadyMs();
      loading["elapsed_ms"] =
          now >= loading_started_ms_ ? (now - loading_started_ms_) : 0;
      loading["cancel_requested"] = loading_cancel_requested_;
      resp["loading"] = std::move(loading);
    } else {
      json::Value loading = json::Value::object();
      loading["active"] = false;
      resp["loading"] = std::move(loading);
    }
  }
  return AdminOk(std::move(resp));
}

HttpResponse ModelAdminService::HandleCatalog(const HttpRequest& req) {
  std::vector<std::filesystem::path> roots;
  if (const auto q = req.query_param("dir"); !q.empty()) {
    roots.emplace_back(q);
  } else if (const char* env_dir = std::getenv("MBUFO_MODELS_DIR");
             env_dir != nullptr && *env_dir != '\0') {
    roots.emplace_back(env_dir);
  } else {
    roots.emplace_back("models");
  }

  // Also include the ancestor models root of any currently loaded model
  // (walking up to 3 levels to find a directory containing multiple model
  // folders or named *models*) plus /mnt/nvme-data/mbufo-models if present.
  auto add_root_unique = [&](const std::filesystem::path& cand) {
    std::error_code ec;
    if (!std::filesystem::exists(cand, ec) ||
        !std::filesystem::is_directory(cand, ec))
      return;
    const std::string cs = cand.string();
    for (const auto& r : roots) {
      if (r.string() == cs)
        return;
    }
    roots.push_back(cand);
  };
  if (std::getenv("MBUFO_MODELS_DIR") == nullptr) {
    add_root_unique("/mnt/nvme-data/mbufo-models");
  }
  const auto loaded_list =
      registry_ ? registry_->List() : decltype(registry_->List()){};
  for (const auto& info : loaded_list) {
    if (info.path.empty())
      continue;
    std::filesystem::path p(info.path);
    std::filesystem::path cur = p.parent_path();
    std::filesystem::path best;
    for (int up = 0; up < 3 && cur.has_parent_path(); ++up) {
      cur = cur.parent_path();
      const std::string fname = ToLowerAscii(cur.filename().string());
      if (fname.find("models") != std::string::npos) {
        best = cur;
        break;
      }
      if (best.empty())
        best = cur;
    }
    if (!best.empty()) {
      bool covered = false;
      for (const auto& r : roots) {
        if (info.path.rfind(r.string(), 0) == 0 && r.string() != "models") {
          covered = true;
          break;
        }
      }
      if (!covered)
        add_root_unique(best);
    }
  }

  struct DiscoveredFile {
    std::filesystem::path path;
    std::string family;
    GgufRole role;
    std::size_t size_bytes{0};
  };
  std::vector<DiscoveredFile> files;

  for (const auto& root : roots) {
    std::error_code ec;
    if (!std::filesystem::exists(root, ec) ||
        !std::filesystem::is_directory(root, ec)) {
      continue;
    }
    std::filesystem::recursive_directory_iterator it(
        root,
        std::filesystem::directory_options::skip_permission_denied |
            std::filesystem::directory_options::follow_directory_symlink,
        ec);
    std::filesystem::recursive_directory_iterator end;
    for (; !ec && it != end; it.increment(ec)) {
      if (it.depth() > 4) {
        it.disable_recursion_pending();
        continue;
      }
      std::error_code entry_ec;
      if (!it->is_regular_file(entry_ec))
        continue;
      const auto& p = it->path();
      if (ToLowerAscii(p.extension().string()) != ".gguf")
        continue;
      const std::string fname = p.filename().string();
      if (IsNonFirstShard(fname))
        continue;

      std::string family = "other";
      std::error_code rel_ec;
      const auto rel = std::filesystem::relative(p, root, rel_ec);
      if (!rel_ec && rel.begin() != rel.end()) {
        family = rel.begin()->string();
      }

      DiscoveredFile df;
      df.path = p;
      df.family = std::move(family);
      df.role = ClassifyGguf(p);
      df.size_bytes = TotalGgufBytes(p.string());
      files.push_back(std::move(df));
    }
  }

  std::sort(files.begin(), files.end(),
            [](const DiscoveredFile& a, const DiscoveredFile& b) {
              return a.path.string() < b.path.string();
            });

  json::Value mmproj_list = json::Value::array();
  json::Value mmproj_files = json::Value::array();
  json::Value draft_list = json::Value::array();
  json::Value draft_files = json::Value::array();
  for (const auto& f : files) {
    if (f.role == GgufRole::kMmproj) {
      json::Value item = json::Value::object();
      item["path"] = f.path.string();
      item["name"] = f.path.filename().string();
      item["family"] = f.family;
      item["size_mib"] = f.size_bytes >> 20;
      mmproj_list.push_back(std::move(item));
      mmproj_files.push_back(f.path.string());
    } else if (f.role == GgufRole::kDraftMtp ||
               f.role == GgufRole::kDraftDFlash ||
               f.role == GgufRole::kDraftDSpark) {
      json::Value item = json::Value::object();
      item["path"] = f.path.string();
      item["name"] = f.path.filename().string();
      item["family"] = f.family;
      item["kind"] = f.role == GgufRole::kDraftMtp      ? "mtp"
                     : f.role == GgufRole::kDraftDFlash ? "dflash2"
                                                        : "dspark";
      item["size_mib"] = f.size_bytes >> 20;
      draft_list.push_back(std::move(item));
      draft_files.push_back(f.path.string());
    }
  }

  auto is_flash_next_family = [](const std::string& fam) {
    return fam == "qwen3.8-flash-next" || fam == "qwen3.8-rocmfp4" ||
           fam == "qwen3.8-mxfp4";
  };
  auto role_to_spec = [](GgufRole role) -> std::string {
    switch (role) {
      case GgufRole::kDraftMtp:
        return "mtp";
      case GgufRole::kDraftDFlash:
        return "dflash2";
      case GgufRole::kDraftDSpark:
        return "dspark";
      default:
        return "";
    }
  };

  json::Value models = json::Value::array();
  for (const auto& f : files) {
    if (f.role != GgufRole::kMainModel)
      continue;
    const std::string full_path = f.path.string();
    const std::string derived_id = DeriveId(full_path);

    bool is_loaded = false;
    bool is_default = false;
    std::string loaded_id;
    for (const auto& l : loaded_list) {
      if (l.path == full_path || l.id == derived_id) {
        is_loaded = true;
        is_default = l.is_default;
        loaded_id = l.id;
        break;
      }
    }

    const std::size_t est_bytes = EstimateResidentBytes(full_path);
    const std::string id_lower = ToLowerAscii(derived_id);
    const std::string fam_lower = ToLowerAscii(f.family);
    const bool is_agnes = fam_lower.find("agnes") != std::string::npos ||
                          id_lower.find("agnes") != std::string::npos;
    const bool is_qwen38_flash_next =
        is_agnes || is_flash_next_family(fam_lower) ||
        id_lower.find("flash-next") != std::string::npos ||
        id_lower.find("qwen4-35b") != std::string::npos ||
        fam_lower == "qwen4-35b-a3b";
    const bool is_qwen4_35b = id_lower.find("qwen4-35b") != std::string::npos ||
                              fam_lower == "qwen4-35b-a3b";
    const bool is_nemochonk =
        fam_lower.find("nemochonk") != std::string::npos ||
        id_lower.find("nemochonk") != std::string::npos;
    const bool is_qwen38_27b =
        fam_lower == "qwen3.8-27b" ||
        id_lower.find("qwen3.8-27b") != std::string::npos;
    const bool is_qwen35_35b_or_ornith =
        id_lower.find("qwen3.5-35b") != std::string::npos ||
        id_lower.find("ornith-1.5-35b") != std::string::npos;
    const bool is_gemma4_26b = fam_lower == "gemma-4-26b" ||
                               (id_lower.find("gemma-4") != std::string::npos &&
                                id_lower.find("26b") != std::string::npos);
    const bool is_glimmer = fam_lower.find("glimmer") != std::string::npos ||
                            id_lower.find("glimmer") != std::string::npos;
    const bool is_deepseek_v4 =
        fam_lower.find("deepseek") != std::string::npos ||
        id_lower.find("deepseek") != std::string::npos;
    const bool is_tiel_coder =
        fam_lower.find("tiel-coder") != std::string::npos ||
        id_lower.find("tiel-coder") != std::string::npos;
    const bool is_qwen35_dense =
        id_lower.find("qwen3.5-") != std::string::npos &&
        id_lower.find("35b") == std::string::npos;
    const bool is_lfm3_vl = fam_lower.find("lfm3") != std::string::npos ||
                            id_lower.find("lfm3") != std::string::npos;
    const bool is_inkling = fam_lower.find("inkling") != std::string::npos ||
                            id_lower.find("inkling") != std::string::npos;
    const bool is_neutrino = fam_lower.find("neutrino") != std::string::npos ||
                             id_lower.find("neutrino") != std::string::npos;
    const bool is_hy4_flash = fam_lower.find("hy4") != std::string::npos ||
                              id_lower.find("hy4") != std::string::npos;
    if (is_inkling && id_lower.find("q4_k_xl") != std::string::npos) {
      continue;
    }
    // Delisted: invalid GGUF magic (not a loadable model). Kept off the
    // catalog entirely rather than showing a card that can only fail.
    if (id_lower.find("llamaref") != std::string::npos) {
      continue;
    }

    // Supported speculative modes matched strictly against
    // inference_backend.cpp. Note: Qwen3.8-27B (QwenGpuModel) supports DFlash2
    // only and rejects MTP.
    std::vector<std::string> supported_spec;
    if (is_qwen38_flash_next || is_gemma4_26b || is_tiel_coder ||
        is_nemochonk || id_lower.find("gemma-4-12b") != std::string::npos) {
      supported_spec.push_back("mtp");
      // No DFlash2 draft exists for Agnes.
      if (is_qwen38_flash_next && !is_agnes)
        supported_spec.push_back("dflash2");
    } else if (is_qwen38_27b || is_glimmer) {
      supported_spec.push_back("dflash2");
    } else if (is_deepseek_v4 || is_hy4_flash) {
      supported_spec.push_back("dspark");
    } else if (is_inkling || is_neutrino) {
      supported_spec.push_back("dspark");
      supported_spec.push_back("dflash2");
      supported_spec.push_back("mtp");
    }

    auto family_matches = [&](const std::string& cand_family) {
      const std::string cf = ToLowerAscii(cand_family);
      if (cf == fam_lower)
        return true;
      // Swift shares the base model's draft and projector.
      if (is_agnes)
        return cf.find("agnes") != std::string::npos;
      if (is_qwen4_35b)
        return cf == "qwen4-35b-a3b";
      if (is_qwen38_flash_next && is_flash_next_family(cf))
        return true;
      return false;
    };

    std::vector<std::pair<bool, std::string>> draft_cands;
    for (const auto& cf : files) {
      const std::string mode = role_to_spec(cf.role);
      if (mode.empty())
        continue;
      if (std::find(supported_spec.begin(), supported_spec.end(), mode) ==
          supported_spec.end()) {
        continue;
      }
      if (!family_matches(cf.family))
        continue;
      draft_cands.emplace_back(ToLowerAscii(cf.family) != fam_lower,
                               cf.path.string());
    }
    std::stable_sort(
        draft_cands.begin(), draft_cands.end(),
        [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<std::string> compatible_drafts;
    std::string sug_mtp;
    std::string sug_dflash;
    std::string sug_dspark;
    std::string sug_draft;
    std::string sug_spec;
    auto is_bf16 = [](const std::string& p) {
      std::string lo = p;
      for (char& c : lo)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      return lo.find("bf16") != std::string::npos ||
             lo.find("f16") != std::string::npos;
    };
    for (const auto& [_, dpath] : draft_cands) {
      compatible_drafts.push_back(dpath);
      const GgufRole dr = ClassifyGguf(std::filesystem::path(dpath));
      if (dr == GgufRole::kDraftMtp && sug_mtp.empty())
        sug_mtp = dpath;
      if (dr == GgufRole::kDraftDFlash && sug_dflash.empty())
        sug_dflash = dpath;
      if (dr == GgufRole::kDraftDSpark &&
          (sug_dspark.empty() || (is_bf16(dpath) && !is_bf16(sug_dspark)))) {
        sug_dspark = dpath;
      }
    }
    if (!compatible_drafts.empty()) {
      sug_draft = !sug_dspark.empty() ? sug_dspark : compatible_drafts.front();
      sug_spec = role_to_spec(ClassifyGguf(std::filesystem::path(sug_draft)));
    }
    // The page suggests exactly what a load without a draft setting uses.
    const GgufCatalogFacts facts = ReadGgufCatalogFacts(full_path);
    const auto companions = CompanionDefaultsFor(facts.architecture, full_path);
    const auto put_first = [](std::vector<std::string>* list,
                              const std::string& value) {
      std::erase(*list, value);
      list->insert(list->begin(), value);
    };
    if (!companions.speculative.empty()) {
      put_first(&supported_spec, companions.speculative);
      put_first(&compatible_drafts, companions.draft_model_path);
      sug_spec = companions.speculative;
      sug_draft = companions.draft_model_path;
      (sug_spec == "mtp"       ? sug_mtp
       : sug_spec == "dflash2" ? sug_dflash
                               : sug_dspark) = sug_draft;
    }

    // External --mmproj is only accepted on Qwen3.8-Flash-Next, Qwen3.8-27B,
    // Qwen3.5/Ornith 35B-A3B, dense Qwen3.5 (0.8B-9B, embed 2560 gate in
    // the loader), and LFM3-VL. Prefer BF16 (matching mbufo.service).
    const bool arch_supports_mmproj =
        is_qwen38_flash_next || is_qwen38_27b || is_qwen35_35b_or_ornith ||
        (is_inkling && !is_neutrino) || is_hy4_flash || is_qwen35_dense ||
        is_lfm3_vl || is_gemma4_26b || is_nemochonk || is_glimmer ||
        id_lower.find("gemma-4") != std::string::npos;
    std::vector<std::pair<int, std::string>> mm_cands;
    if (arch_supports_mmproj) {
      for (const auto& cf : files) {
        if (cf.role != GgufRole::kMmproj)
          continue;
        if (!family_matches(cf.family))
          continue;
        const std::string lower_fn = ToLowerAscii(cf.path.filename().string());
        const int is_not_bf16 =
            lower_fn.find("bf16") == std::string::npos ? 1 : 0;
        const int not_exact_fam = ToLowerAscii(cf.family) != fam_lower ? 1 : 0;
        mm_cands.emplace_back(is_not_bf16 * 2 + not_exact_fam,
                              cf.path.string());
      }
      std::stable_sort(
          mm_cands.begin(), mm_cands.end(),
          [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    std::vector<std::string> compatible_mmprojs;
    for (const auto& [_, mpath] : mm_cands)
      compatible_mmprojs.push_back(mpath);
    if (arch_supports_mmproj && !companions.vision_model_path.empty())
      put_first(&compatible_mmprojs, companions.vision_model_path);
    const std::string sug_mm =
        compatible_mmprojs.empty() ? std::string{} : compatible_mmprojs.front();
    const bool supports_mmproj =
        arch_supports_mmproj && !compatible_mmprojs.empty();

    std::string rel_path = full_path;
    for (const auto& r : roots) {
      std::error_code rel_ec;
      const auto rel = std::filesystem::relative(f.path, r, rel_ec);
      if (!rel_ec && !rel.empty() && rel.string().rfind("..", 0) != 0) {
        rel_path = rel.string();
        break;
      }
    }
    json::Value item = json::Value::object();
    item["id"] = derived_id;
    item["id_suggestion"] = derived_id;
    item["name"] = f.path.filename().string();
    const bool mm_has_audio =
        !sug_mm.empty() &&
        ReadGgufCatalogFacts(sug_mm).mmproj_has_audio_encoder;
    const auto prof = ClassifyModelCapabilities(derived_id, f.family, full_path,
                                                supports_mmproj, sug_spec,
                                                mm_has_audio);
    item["task"] = prof.task;
    item["has_vision"] = prof.has_vision;
    item["has_audio"] = prof.has_audio;
    item["has_tools"] = prof.has_tools;
    {
      json::Value caps = json::Value::array();
      for (const auto& b : prof.badges)
        caps.push_back(b);
      item["capabilities"] = std::move(caps);
    }
    item["family"] = f.family;
    item["path"] = full_path;
    item["relative_path"] = rel_path;
    item["backend"] = "gpu";
    item["sidecar"] = false;
    item["actionable"] = true;
    item["execution_kind"] = "gguf";
    item["npu_capable"] = facts.npu_capable;
    item["fusion_capable"] = facts.fusion_capable;
    {
      item["allowed_devices"] = AllowedDevicesJson(facts);
      json::Value nqs = json::Value::array();
      if (facts.npu_capable) {
        if (facts.architecture == "embedding_gemma2") {
          nqs.push_back("bf16");
          nqs.push_back("q8");
          nqs.push_back("q4");
        } else {
          nqs.push_back("q8");
        }
      }
      item["allowed_npu_quants"] = std::move(nqs);
    }
    item["architecture"] = facts.architecture;
    item["native_context"] = facts.native_context;
    item["yarn_extension_supported"] = facts.yarn_extension_supported;
    item["rope_scaling_type"] = facts.rope_scaling_type;
    item["rope_scaling_factor"] = facts.rope_scaling_factor;
    item["rope_scaling_original_context"] = facts.rope_scaling_original_context;
    item["size_mib"] = f.size_bytes >> 20;
    item["file_size_mib"] = f.size_bytes >> 20;
    item["estimated_resident_mib"] = est_bytes >> 20;
    item["shards"] = 1;
    {
      // Split-GGUF completeness: "-00001-of-NNNNN" promises N shards;
      // an interrupted download leaves fewer on disk and every load
      // attempt fails. Report it on the card instead of actionable=true.
      const std::string fname = std::filesystem::path(full_path).filename().string();
      const auto of_pos = fname.find("-00001-of-");
      if (of_pos != std::string::npos) {
        const auto num_pos = of_pos + std::string("-00001-of-").size();
        const auto dot = fname.find('.', num_pos);
        int expected = 0;
        if (dot != std::string::npos) {
          try {
            expected = std::stoi(fname.substr(num_pos, dot - num_pos));
          } catch (...) {
            expected = 0;
          }
        }
        const auto present = static_cast<int>(CollectGgufShards(full_path).size());
        if (expected > 0) {
          item["shards"] = expected;
          item["shards_present"] = present;
          const bool complete = present >= expected;
          item["shards_complete"] = complete;
          if (!complete)
            item["actionable"] = false;
        }
      }
    }
    item["loaded"] = is_loaded;
    item["loaded_id"] = loaded_id;
    item["is_default"] = is_default;

    const bool is_enc_or_special = (prof.task != "chat");
    const bool supports_spec = !is_enc_or_special && !supported_spec.empty();
    // YaRN *checkbox* applies only when the runtime can extend past native:
    // qwen4exp arch AND native below the 1M ladder top (Flash-Next 262144).
    // Qwen4 (native 1048576) needs no extension, so no checkbox.
    const bool supports_yarn =
        !is_enc_or_special && facts.yarn_extension_supported &&
        facts.native_context > 0 && facts.native_context < 1048576;
    const bool supports_parallel_sessions = (prof.task == "chat");

    item["suggested_mmproj"] = is_enc_or_special ? std::string{} : sug_mm;
    item["suggested_draft"] = is_enc_or_special ? std::string{} : sug_draft;
    item["suggested_mtp"] = is_enc_or_special ? std::string{} : sug_mtp;
    item["suggested_dflash"] = is_enc_or_special ? std::string{} : sug_dflash;
    item["suggested_dspark"] = is_enc_or_special ? std::string{} : sug_dspark;
    item["supports_speculative"] = supports_spec;
    {
      json::Value spec_arr = json::Value::array();
      if (!is_enc_or_special) {
        for (const auto& s : supported_spec)
          spec_arr.push_back(s);
      }
      item["supported_speculative"] = std::move(spec_arr);
    }
    item["suggested_speculative"] =
        is_enc_or_special ? std::string{} : sug_spec;
    {
      json::Value cd_arr = json::Value::array();
      if (!is_enc_or_special) {
        for (const auto& p : compatible_drafts)
          cd_arr.push_back(p);
      }
      item["compatible_drafts"] = std::move(cd_arr);
    }
    item["supports_mmproj"] = (!is_enc_or_special && supports_mmproj);
    {
      json::Value mm_arr = json::Value::array();
      if (!is_enc_or_special) {
        for (const auto& p : compatible_mmprojs)
          mm_arr.push_back(p);
      }
      item["compatible_mmprojs"] = std::move(mm_arr);
    }
    item["supports_yarn"] = supports_yarn;
    item["supports_parallel_sessions"] = supports_parallel_sessions;
    {
      json::Value kv_arr = json::Value::array();
      for (const auto& kv :
           CatalogKvOptions(facts.architecture, prof.task == "chat")) {
        kv_arr.push_back(kv);
      }
      item["kv_cache_options"] = std::move(kv_arr);
    }
    models.push_back(std::move(item));
  }

  // Non-GGUF image-generation safetensors models present on disk (skipping
  // kernel bundles and duplicate weights already exposed as GGUFs/sidecars).
  {
    struct ExtraDir {
      const char* id;
      const char* subdir;
      const char* family;
      const char* task;
      const char* capability;
      const char* backend;
      bool npu_capable;
      bool has_audio;
      bool has_vision;
      std::size_t resident_mib;
      const char* note;
    };
    const ExtraDir kExtraDirs[] = {
        {"qwen-image-2.1", "qwen-image-2.1", "image", "image_generation",
         "IMAGE", "gpu", false, false, false, 0,
         "GPU safetensors image model (mbufo serve image)"},
        // The NPU variants of asr/tts/flux/z-image are *-npu sidecar cards
        // (npu_sidecar_proxy.cpp).
    };
    for (const auto& ed : kExtraDirs) {
      std::filesystem::path dir;
      for (const auto& r : roots) {
        std::error_code dec;
        auto cand = r / ed.subdir;
        if (std::filesystem::is_directory(cand, dec)) {
          dir = cand;
          break;
        }
      }
      if (dir.empty())
        continue;
      std::uintmax_t bytes = 0;
      {
        std::error_code wec;
        std::filesystem::recursive_directory_iterator it(dir, wec);
        std::filesystem::recursive_directory_iterator end;
        for (; !wec && it != end; it.increment(wec)) {
          std::error_code fec;
          if (it->is_regular_file(fec))
            bytes += it->file_size(fec);
        }
      }
      json::Value item = json::Value::object();
      item["id"] = ed.id;
      item["id_suggestion"] = ed.id;
      item["name"] = std::string(ed.subdir) + "/";
      item["relative_path"] = std::string(ed.subdir) + "/";
      item["family"] = ed.family;
      item["task"] = ed.task;
      item["has_vision"] = ed.has_vision;
      item["has_audio"] = ed.has_audio;
      item["has_tools"] = false;
      json::Value caps = json::Value::array();
      caps.push_back(ed.capability);
      item["capabilities"] = std::move(caps);
      item["backend"] = ed.backend;
      item["sidecar"] = false;
      item["actionable"] = true;
#ifdef MBUFO_ENABLE_NPU
      const bool npu_loaded = std::string(ed.backend) == "npu" &&
                              npu_holder_->host.IsLoaded(ed.id);
#else
      const bool npu_loaded = false;
#endif
      item["note"] = ed.note;
      const std::uint64_t mib = static_cast<std::uint64_t>(bytes >> 20);
      item["size_mib"] = mib;
      item["file_size_mib"] = mib;
      item["estimated_resident_mib"] =
          static_cast<std::uint64_t>(ed.resident_mib);
      item["shards"] = 0;
      item["loaded"] = npu_loaded;
      item["loaded_id"] = "";
      item["is_default"] = false;
      item["running"] = npu_loaded;
      item["npu_capable"] = ed.npu_capable;
      item["execution_kind"] = (std::string(ed.backend) == "npu")
                                   ? "npu_safetensors"
                                   : "gpu_safetensors";
      {
        json::Value devs = json::Value::array();
        devs.push_back(ed.backend);
        item["allowed_devices"] = std::move(devs);
        json::Value nqs = json::Value::array();
        if (ed.npu_capable)
          nqs.push_back("q8");
        item["allowed_npu_quants"] = std::move(nqs);
      }
      item["path"] = dir.string();
      item["suggested_mmproj"] = "";
      item["suggested_draft"] = "";
      item["suggested_mtp"] = "";
      item["suggested_dflash"] = "";
      item["suggested_dspark"] = "";
      item["supports_speculative"] = false;
      item["supported_speculative"] = json::Value::array();
      item["suggested_speculative"] = "";
      item["compatible_drafts"] = json::Value::array();
      item["supports_mmproj"] = false;
      item["compatible_mmprojs"] = json::Value::array();
      item["supports_yarn"] = false;
      item["supports_parallel_sessions"] = false;
      item["architecture"] = "";
      item["native_context"] = 0;
      item["yarn_extension_supported"] = false;
      item["rope_scaling_type"] = "";
      item["kv_cache_options"] = json::Value::array();
      models.push_back(std::move(item));
    }
  }

  // NPU/GPU sidecar entries for the router admin UI device switch.
  // Single-sourced from KnownSidecars() (the same table SidecarManager
  // spawns from); launched on demand via /admin/load, never at boot.
  {
    auto push_sidecar = [&](const SidecarLaunchSpec& spec) {
      const auto sc_status = GlobalSidecarManager().GetStatus(spec.id);
      // Catalog honesty: only list sidecars whose model files are present
      // on this host (a running sidecar is always listed).
      if (!sc_status.running && !SidecarModelAvailable(spec))
        return;
      std::filesystem::path img_dir;
      std::uint64_t disk_mib = spec.estimated_resident_mib;
      if (spec.is_image()) {
        for (const auto& r : roots) {
          std::error_code dec;
          auto cand = r / spec.flm_model;
          if (std::filesystem::is_directory(cand, dec)) {
            img_dir = cand;
            break;
          }
        }
        if (img_dir.empty() && !sc_status.running)
          return;
        if (!img_dir.empty()) {
          std::uintmax_t bytes = 0;
          std::error_code wec;
          std::filesystem::recursive_directory_iterator it(img_dir, wec);
          std::filesystem::recursive_directory_iterator end;
          for (; !wec && it != end; it.increment(wec)) {
            std::error_code fec;
            if (it->is_regular_file(fec))
              bytes += it->file_size(fec);
          }
          if (bytes > 0)
            disk_mib = static_cast<std::uint64_t>(bytes >> 20);
        }
      }

      json::Value item = json::Value::object();
      item["id"] = spec.id;
      item["id_suggestion"] = spec.id;
      item["name"] = spec.display_name;
      item["relative_path"] =
          img_dir.empty() ? spec.base_url : (spec.flm_model + "/");
      item["family"] = "sidecar";
      item["task"] = spec.task;
      item["has_vision"] = false;
      item["has_audio"] = spec.capability == "AUDIO";
      item["has_tools"] = false;
      json::Value caps = json::Value::array();
      caps.push_back(spec.capability);
      item["capabilities"] = std::move(caps);
      item["backend"] = spec.backend;
      item["sidecar"] = true;
      item["execution_kind"] =
          (std::string(spec.backend) == "npu") ? "npu_sidecar" : "gpu_sidecar";
      {
        json::Value devs = json::Value::array();
        devs.push_back(spec.backend);
        item["allowed_devices"] = std::move(devs);
        item["allowed_npu_quants"] = json::Value::array();
      }
      item["warm"] = sc_status.warm;
      item["warmup_ms"] = sc_status.warmup_ms;
      item["actionable"] = true;
      item["default_port"] = spec.port;
      item["endpoint"] = spec.endpoint;
      item["launch_cmd"] = SidecarLaunchDisplay(spec);
      item["size_mib"] = disk_mib;
      item["file_size_mib"] = disk_mib;
      item["estimated_resident_mib"] = spec.estimated_resident_mib;
      item["shards"] = 1;
      item["loaded"] = sc_status.running;
      item["loaded_id"] = sc_status.running ? spec.id : std::string{};
      item["is_default"] = false;
      item["running"] = sc_status.running;
      item["path"] = spec.base_url;
      if (spec.is_image()) {
        item["image_dtype"] = sc_status.options.dtype;
        item["image_steps"] = static_cast<std::size_t>(sc_status.options.steps);
        item["image_size"] = sc_status.options.default_size;
        item["image_cpu_offload"] = sc_status.options.cpu_offload;
      }
      item["suggested_mmproj"] = "";
      item["suggested_draft"] = "";
      item["suggested_mtp"] = "";
      item["suggested_dflash"] = "";
      item["suggested_dspark"] = "";
      item["supports_speculative"] = false;
      item["supported_speculative"] = json::Value::array();
      item["suggested_speculative"] = "";
      item["compatible_drafts"] = json::Value::array();
      item["supports_mmproj"] = false;
      item["compatible_mmprojs"] = json::Value::array();
      item["supports_yarn"] = false;
      item["supports_parallel_sessions"] = false;
      item["architecture"] = "";
      item["native_context"] = 0;
      item["yarn_extension_supported"] = false;
      item["rope_scaling_type"] = "";
      item["rope_scaling_factor"] = 0.0;
      item["rope_scaling_original_context"] = 0;
      item["kv_cache_options"] = json::Value::array();
      models.push_back(std::move(item));
    };
    for (const auto& spec : KnownSidecars())
      push_sidecar(spec);
  }

  for (const auto& v : GlobalNpuVisionService().DiscoverModels()) {
    const bool vloaded = GlobalNpuVisionService().IsLoaded(v.id);
    json::Value item = json::Value::object();
    item["id"] = v.id;
    item["id_suggestion"] = v.id;
    item["name"] = v.display_name;
    item["relative_path"] = v.path;
    item["family"] = (v.task == "embedding") ? "npu-embedding" : "npu-vision";
    item["task"] = v.task;
    item["has_vision"] = (v.task != "embedding");
    item["has_audio"] = false;
    item["has_tools"] = false;
    json::Value caps = json::Value::array();
    caps.push_back(v.capability);
    item["capabilities"] = std::move(caps);
    item["backend"] = "npu";
    item["sidecar"] = false;
    item["actionable"] = true;
    item["npu_capable"] = true;
    item["execution_kind"] = "npu_safetensors";
    {
      json::Value devs = json::Value::array();
      devs.push_back("npu");
      item["allowed_devices"] = std::move(devs);
      json::Value nqs = json::Value::array();
      const bool is_q4nx =
          (v.id.find("got-ocr") != std::string::npos ||
           v.id.find("lfm3") != std::string::npos);
      nqs.push_back(is_q4nx ? "q4nx" : "q8");
      item["allowed_npu_quants"] = std::move(nqs);
    }
    item["note"] = v.note;
    item["size_mib"] = static_cast<std::uint64_t>(v.disk_mib);
    item["file_size_mib"] = static_cast<std::uint64_t>(v.disk_mib);
    item["estimated_resident_mib"] = static_cast<std::uint64_t>(v.resident_mib);
    item["shards"] = 0;
    item["loaded"] = vloaded;
    item["loaded_id"] = vloaded ? v.id : std::string{};
    item["is_default"] = false;
    item["running"] = vloaded;
    item["path"] = v.path;
    item["suggested_mmproj"] = "";
    item["suggested_draft"] = "";
    item["suggested_mtp"] = "";
    item["suggested_dflash"] = "";
    item["suggested_dspark"] = "";
    item["supports_speculative"] = false;
    item["supported_speculative"] = json::Value::array();
    item["suggested_speculative"] = "";
    item["compatible_drafts"] = json::Value::array();
    item["supports_mmproj"] = false;
    item["compatible_mmprojs"] = json::Value::array();
    item["supports_yarn"] = false;
    item["supports_parallel_sessions"] = false;
    item["architecture"] = "";
    item["native_context"] = 0;
    item["yarn_extension_supported"] = false;
    item["rope_scaling_type"] = "";
    item["rope_scaling_factor"] = 0.0;
    item["rope_scaling_original_context"] = 0;
    item["kv_cache_options"] = json::Value::array();
    models.push_back(std::move(item));
  }

  json::Value sidecars = json::Value::object();
  sidecars["mmproj"] = std::move(mmproj_list);
  sidecars["draft"] = std::move(draft_list);

  json::Value resp = json::Value::object();
  resp["object"] = "catalog";
  resp["models"] = std::move(models);
  {
    json::Value roots_json = json::Value::array();
    for (const auto& r : roots)
      roots_json.push_back(r.string());
    resp["scan_roots"] = std::move(roots_json);
  }
  resp["mmproj_files"] = std::move(mmproj_files);
  resp["draft_files"] = std::move(draft_files);
  resp["sidecars"] = std::move(sidecars);
  resp["memory"] = QueryMemorySnapshot(probe_).ToJson();
  return AdminOk(std::move(resp));
}

HttpResponse ModelAdminService::HandleLoad(const HttpRequest& req) {
  // M6b L2: in-process NPU servables load weights via the servable host
  // (no GGUF path needed). Mirrors the sidecar branch response shape.
  // NOTE: body is parsed lazily here; the shared parse below reuses it.
  // NOTE: the loader_ gate lives BELOW the sidecar branch: sidecar
  // spawn/stop needs no GPU loader, so neutered single-modality
  // servers can manage sidecars too.
  {
    json::Value pre;
    try {
      pre = json::parse(req.body);
    } catch (const std::exception&) {
    }
    const std::string npu_id =
        pre.is_object() ? pre.member_str("id", pre.member_str("model", ""))
                        : "";
    if (!npu_id.empty() && npu_registry_ != nullptr) {
      auto npu_spec = npu_registry_->Resolve(npu_id);
      if (npu_spec != nullptr &&
          npu_spec->kind == mbufo::core::npu::NpuArtifactKind::kNpuInProcess) {
        const std::string req_dev =
            pre.is_object() ? pre.member_str("device", "npu") : "npu";
        if (req_dev != "npu") {
          return AdminErr(400, "Bad Request",
                          "NPU in-process model '" + npu_id +
                              "' only supports device='npu'",
                          "invalid_device");
        }
#ifdef MBUFO_ENABLE_NPU
        const std::string quant =
            pre.is_object() ? pre.member_str("npu_quant", "q8") : "q8";
        if (quant != "q8" && quant != "Q8") {
          return AdminErr(400, "Bad Request",
                          "npu_quant must be 'q8' for " + npu_id +
                              " (q4 is not allowed: accuracy drift too large)",
                          "invalid_npu_quant");
        }
        {
          std::lock_guard lock(loading_state_mutex_);
          loading_id_ = npu_id;
          loading_path_ = npu_spec->artifact;
          loading_started_ms_ = NowSteadyMs();
        }
        const auto t_load_start = NowSteadyMs();
        std::string npu_err;
        bool ok = false;
        {
          std::lock_guard serialize(load_mutex_);
          ok = npu_holder_->host.Load(npu_id, npu_spec->artifact, quant,
                                      &npu_err);
        }
        {
          std::lock_guard lock(loading_state_mutex_);
          loading_id_.clear();
          loading_path_.clear();
          loading_started_ms_ = 0;
        }
        if (!ok) {
          return AdminErr(502, "Bad Gateway",
                          npu_err.empty() ? "npu load failed" : npu_err,
                          "npu_load_failed");
        }
        const auto warm_info = npu_holder_->host.GetWarmInfo(npu_id);
        const bool warmed = warm_info.warmed;
        const std::string warm_err = warm_info.error;
        npu_registry_->SetReady(npu_id, true);
        json::Value resp = json::Value::object();
        resp["warm"] = warmed && warm_info.warmed;
        resp["warmup_ms"] = warm_info.ms;
        if (!warm_err.empty())
          resp["warmup_error"] = warm_err;
        resp["id"] = npu_id;
        resp["path"] = npu_spec->artifact;
        resp["model_path"] = npu_spec->artifact;
        resp["status"] = "running";
        resp["backend"] = "npu";
        resp["sidecar"] = false;
        resp["estimated_resident_mib"] =
            static_cast<std::uint64_t>(npu_spec->estimated_resident_mib);
        resp["load_ms"] = NowSteadyMs() >= t_load_start
                              ? NowSteadyMs() - t_load_start
                              : std::uint64_t{0};
        return AdminOk(std::move(resp));
#else
        return AdminErr(503, "Service Unavailable",
                        "NPU backend is disabled (-DMBUFO_ENABLE_NPU=OFF)",
                        "npu_disabled");
#endif
      }
    }
    if (!npu_id.empty() && GlobalNpuVisionService().IsKnown(npu_id)) {
      const std::string req_dev =
          pre.is_object() ? pre.member_str("device", "npu") : "npu";
      if (req_dev != "npu") {
        return AdminErr(400, "Bad Request",
                        "NPU vision model '" + npu_id +
                            "' only supports device='npu'",
                        "invalid_device");
      }
      const std::string req_nq =
          pre.is_object() ? pre.member_str("npu_quant", "") : "";
      if (!req_nq.empty()) {
        const bool is_q4nx =
            (npu_id.find("got-ocr") != std::string::npos ||
             npu_id.find("lfm3") != std::string::npos);
        const std::string want_nq = is_q4nx ? "q4nx" : "q8";
        if (req_nq != want_nq) {
          return AdminErr(400, "Bad Request",
                          "npu_quant for '" + npu_id + "' is fixed to '" +
                              want_nq + "'",
                          "invalid_npu_quant");
        }
      }
#ifdef MBUFO_ENABLE_NPU
      {
        std::lock_guard lock(loading_state_mutex_);
        loading_id_ = npu_id;
        loading_path_ = npu_id;
        loading_started_ms_ = NowSteadyMs();
      }
      const auto t_load_start = NowSteadyMs();
      std::string verr;
      bool ok = false;
      {
        std::lock_guard serialize(load_mutex_);
        ok = GlobalNpuVisionService().Load(npu_id, &verr);
      }
      {
        std::lock_guard lock(loading_state_mutex_);
        loading_id_.clear();
        loading_path_.clear();
        loading_started_ms_ = 0;
      }
      if (!ok) {
        return AdminErr(502, "Bad Gateway",
                        verr.empty() ? "npu vision load failed" : verr,
                        "npu_vision_load_failed");
      }
      json::Value resp = json::Value::object();
      resp["id"] = npu_id;
      resp["status"] = "running";
      resp["backend"] = "npu";
      resp["sidecar"] = false;
      resp["load_ms"] = NowSteadyMs() >= t_load_start
                            ? NowSteadyMs() - t_load_start
                            : std::uint64_t{0};
      return AdminOk(std::move(resp));
#else
      return AdminErr(503, "Service Unavailable",
                      "NPU backend is disabled", "npu_disabled");
#endif
    }
  }
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return AdminErr(400, "Bad Request", e.what(), "parse_error");
  }
  if (!body.is_object())
    return AdminErr(400, "Bad Request", "request body must be an object",
                    "invalid_request");
  AdminLoadRequest request;
  request.id = body.member_str("id");
  request.path = body.member_str("path");
  if (const auto* aliases = body.find("aliases");
      aliases != nullptr && aliases->is_array()) {
    for (const auto& item : aliases->items()) {
      if (item.is_string() && !item.str().empty())
        request.aliases.push_back(item.str());
    }
  }
  request.max_context = static_cast<std::uint32_t>(
      body.member_size("max_context", body.member_size("context_length", 0)));
  request.session_count =
      body.member_size("session_count", body.member_size("sessions", 1));
  request.kv_cache_quant = body.member_str(
      "kv_cache_quant",
      body.member_str("kv_quant", std::string(kDefaultKvQuant)));
  request.kv_cache_quant_supplied = body.find("kv_cache_quant") != nullptr ||
                                    body.find("kv_quant") != nullptr;
  if (!request.kv_cache_quant_supplied) {
    const GgufCatalogFacts facts = ReadGgufCatalogFacts(request.path);
    request.kv_cache_quant =
        std::string(DefaultKvQuantForArchitecture(facts.architecture));
  }
  // Sidecar default device follows its KnownSidecars() backend (e.g.
  // qwen3-asr/tts are NPU-default); GGUF loads keep the gpu default.
  const std::string want_dev_id =
      body.member_str("id", body.member_str("model", ""));
  const SidecarLaunchSpec* pre_sc =
      !want_dev_id.empty() ? FindSidecarSpec(want_dev_id) : nullptr;
  request.device = body.member_str(
      "device", pre_sc ? std::string(pre_sc->backend) : std::string("gpu"));
  if (request.device != "gpu" && request.device != "npu" &&
      request.device != "fusion") {
    return AdminErr(400, "Bad Request",
                    "device must be 'gpu', 'npu', or 'fusion'",
                    "invalid_device");
  }
  request.npu_quant = body.member_str("npu_quant", "");
  request.vision_model_path =
      body.member_str("vision_model_path", body.member_str("mmproj_path", ""));
  request.enable_yarn = body.find("enable_yarn") != nullptr &&
                        body.find("enable_yarn")->as_bool(false);
  request.speculative = body.member_str("speculative");
  request.draft_model_path = body.member_str("draft_model_path");
  request.max_draft_tokens = body.member_size("max_draft_tokens", 0);
  ApplyCompanionDraft(&request);
  // Vision works without a flag too: the projector beside the model.
  if (request.vision_model_path.empty() && !request.path.empty()) {
    const auto companions = CompanionDefaultsFor(
        ReadGgufCatalogFacts(request.path).architecture, request.path);
    request.vision_model_path = companions.vision_model_path;
  }
  request.enable_disk_cache = body.find("enable_disk_cache") != nullptr &&
                              body.find("enable_disk_cache")->as_bool(false);
  const bool set_default = body.find("set_default") != nullptr &&
                           body.find("set_default")->as_bool(false);

  // allow_evict (default true): under memory pressure, LRU-eject other
  // models to make room. When false, a short-free load fails with 409.
  const bool allow_evict = body.find("allow_evict") == nullptr ||
                           body.find("allow_evict")->as_bool(true);

  // Sidecars are not GGUFs: spawn (or adopt) the sidecar process instead of
  // loading a model. Same Load button as GPU models; the UI shows RUNNING.
  // Checked before the GGUF path requirement since sidecars carry no file.
  {
    const std::string want_id =
        body.member_str("id", body.member_str("model", ""));
    if (const auto* sc0 = !want_id.empty() ? FindSidecarSpec(want_id) : nullptr;
        sc0 != nullptr) {
      if (request.device != sc0->backend) {
        return AdminErr(400, "Bad Request",
                        "Sidecar '" + want_id + "' only supports device='" +
                            std::string(sc0->backend) + "'",
                        "invalid_device");
      }
      request.id = want_id;
      std::lock_guard serialize(load_mutex_);
      {
        std::lock_guard lock(loading_state_mutex_);
        loading_id_ = request.id;
        loading_path_ = sc0->base_url;
        loading_started_ms_ = NowSteadyMs();
      }
      SidecarStartOptions sc_opts;
      sc_opts.dtype = body.member_str("image_dtype", "bf16");
      sc_opts.steps =
          static_cast<int>(body.member_size("image_steps", sc0->default_steps));
      sc_opts.default_size =
          body.member_str("image_size", sc0->default_size.c_str());
      sc_opts.cpu_offload = body.member_str("image_cpu_offload", "none");

      const std::uint64_t t_load_start = NowSteadyMs();
      std::string sc_err;
      const bool was_running = GlobalSidecarManager().IsRunning(request.id);
      const bool ok =
          GlobalSidecarManager().Start(request.id, &sc_err, 180000, sc_opts);
      {
        std::lock_guard lock(loading_state_mutex_);
        loading_id_.clear();
        loading_path_.clear();
        loading_started_ms_ = 0;
      }
      if (!ok) {
        return AdminErr(502, "Bad Gateway",
                        sc_err.empty() ? "sidecar failed to start" : sc_err,
                        "sidecar_start_failed");
      }
      const auto st = GlobalSidecarManager().GetStatus(request.id);
      if (!st.running) {
        return AdminErr(
            409, "Conflict",
            "'" + request.id + "' stopped while loading (cancelled or crashed)",
            "load_cancelled");
      }
      json::Value resp = json::Value::object();
      resp["id"] = request.id;
      resp["path"] = sc0->base_url;
      resp["model_path"] = sc0->base_url;
      resp["status"] = was_running ? "already_running" : "running";
      resp["backend"] = sc0->backend;
      resp["sidecar"] = true;
      resp["endpoint"] = sc0->endpoint;
      resp["default_port"] = sc0->port;
      resp["estimated_resident_mib"] =
          static_cast<std::uint64_t>(sc0->estimated_resident_mib);
      resp["pid"] = static_cast<std::int64_t>(st.pid);
      resp["external"] = st.external;
      resp["warm"] = st.warm;
      resp["warmup_ms"] = st.warmup_ms;
      if (!st.warmup_error.empty())
        resp["warmup_error"] = st.warmup_error;
      if (sc0->is_image()) {
        resp["image_dtype"] = st.options.dtype;
        resp["image_steps"] = static_cast<std::size_t>(st.options.steps);
        resp["image_size"] = st.options.default_size;
        resp["image_cpu_offload"] = st.options.cpu_offload;
      }
      resp["load_ms"] = NowSteadyMs() >= t_load_start
                            ? NowSteadyMs() - t_load_start
                            : std::uint64_t{0};
      return AdminOk(std::move(resp));
    }
  }

  if (!loader_)
    return AdminErr(503, "Service Unavailable",
                    "dynamic model loading is not enabled", "loader_disabled");
  if (request.path.empty())
    return AdminErr(400, "Bad Request", "'path' is required", "missing_path");
  {
    const GgufCatalogFacts gf = ReadGgufCatalogFacts(request.path);
    if (request.device == "fusion" && !gf.fusion_capable) {
      return AdminErr(400, "Bad Request",
                      "GGUF architecture '" + gf.architecture +
                          "' does not support device='fusion'",
                      "invalid_device");
    }
    if (request.device == "npu" && !gf.npu_capable) {
      return AdminErr(400, "Bad Request",
                      "GGUF architecture '" + gf.architecture +
                          "' only supports device='gpu'",
                      "invalid_device");
    }
    if (request.device == "npu" && !request.npu_quant.empty()) {
      if (gf.architecture == "embedding_gemma2") {
        if (request.npu_quant != "bf16" && request.npu_quant != "q8" &&
            request.npu_quant != "q4") {
          return AdminErr(400, "Bad Request",
                          "npu_quant for embeddinggemma-2 must be bf16, q8, or q4",
                          "invalid_npu_quant");
        }
      } else if (request.npu_quant != "q8") {
        return AdminErr(400, "Bad Request",
                        "npu_quant for '" + gf.architecture +
                            "' is fixed to 'q8'",
                        "invalid_npu_quant");
      }
    }
    if (request.device == "gpu") {
      request.npu_quant.clear();
    }
  }
  if (request.session_count == 0)
    request.session_count = 1;
  if (request.id.empty())
    request.id = DeriveId(request.path);

  if (registry_->HasName(request.id))
    return AdminErr(409, "Conflict",
                    "model '" + request.id + "' is already loaded",
                    "already_loaded");

  // Serialize loads/ejects so concurrent admin calls cannot both pass the
  // free-memory gate and over-commit the device.
  std::lock_guard serialize(load_mutex_);

  // Memory gate: estimate this model's resident bytes and, when free memory
  // is short, LRU-eject other loaded models until it fits. A probe that
  // reports nothing (no HIP) skips the gate and loads optimistically.
  json::Value evicted = json::Value::array();
  const LoadMemory memory = PlanMemory(request);
  const std::size_t needed = memory.gate_bytes;
  if (const auto refusal = ExceedsDevice(memory); !refusal.empty())
    return AdminErr(409, "Conflict", refusal, "insufficient_memory");
  if (probe_ && needed > 0) {
    auto free_bytes = probe_();
    if (free_bytes.has_value() && *free_bytes < needed) {
      if (!allow_evict) {
        return AdminErr(409, "Conflict",
                        "insufficient free device memory for '" + request.id +
                            "': need ~" + std::to_string(needed >> 20) +
                            " MiB, have ~" + std::to_string(*free_bytes >> 20) +
                            " MiB; set allow_evict=true or eject a model",
                        "insufficient_memory");
      }
      for (const auto& victim : registry_->LruCandidates()) {
        ClearBackendRetainedCaches(victim, registry_.get());
        std::string rm_err;
        if (!registry_->Remove(victim, &rm_err))
          continue;
        evicted.push_back(victim);
        free_bytes = probe_();
        if (!free_bytes.has_value() || *free_bytes >= needed)
          break;
      }
      if (free_bytes.has_value() && *free_bytes < needed) {
        return AdminErr(409, "Conflict",
                        "insufficient free device memory for '" + request.id +
                            "': need ~" + std::to_string(needed >> 20) +
                            " MiB, have ~" + std::to_string(*free_bytes >> 20) +
                            " MiB after evicting loaded models",
                        "insufficient_memory");
      }
    }
  }

  request.cancel = std::make_shared<std::atomic<bool>>(false);
  {
    std::lock_guard lock(loading_state_mutex_);
    loading_id_ = request.id;
    loading_path_ = request.path;
    loading_started_ms_ = NowSteadyMs();
    loading_cancel_ = request.cancel;
    loading_cancel_requested_ = false;
  }
  struct ClearLoadingGuard {
    ModelAdminService* self;
    ~ClearLoadingGuard() {
      std::lock_guard lock(self->loading_state_mutex_);
      self->loading_id_.clear();
      self->loading_path_.clear();
      self->loading_started_ms_ = 0;
      self->loading_cancel_.reset();
      self->loading_cancel_requested_ = false;
    }
  } clear_guard{this};

  const std::uint64_t t_load_start = NowSteadyMs();
  const std::uint64_t usage_before = DeviceUsageBytes();
  const bool others_loaded = !registry_->List().empty();
  std::string error;
  std::shared_ptr<TextGenerationBackend> backend;
  {
    const mbufo::core::npu::NpuServableRegistry::TagScope tag(request.id);
    backend = loader_(request, &error);
  }
  if (backend == nullptr) {
    failed_load_.store(true);
    mbufo::core::npu::NpuServableRegistry::Global().Remove(request.id);
    const bool cancelled = request.cancel != nullptr &&
                           request.cancel->load(std::memory_order_relaxed);
    return AdminErr(
        cancelled ? 499 : 500,
        cancelled ? "Client Closed Request" : "Internal Server Error",
        error.empty() ? "load failed" : error,
        cancelled ? "load_cancelled" : "load_failed");
  }
  LoadedModelConfig reg_cfg;
  reg_cfg.kv_cache_quant = request.kv_cache_quant;
  reg_cfg.speculative = request.speculative;
  reg_cfg.draft_model_path = request.draft_model_path;
  reg_cfg.vision_model_path = request.vision_model_path;
  reg_cfg.enable_yarn = request.enable_yarn;
  reg_cfg.enable_disk_cache = request.enable_disk_cache;
  reg_cfg.device = request.device;
  reg_cfg.npu_quant = request.npu_quant;
  if (!registry_->Add(request.id, request.aliases, std::move(backend), &error,
                      std::move(reg_cfg)))
    return AdminErr(409, "Conflict", error, "register_failed");
  RecordLoad(memory.key, usage_before, others_loaded);
  if (set_default) {
    std::string def_err;
    (void)registry_->SetDefault(request.id, &def_err);
  }
  const std::uint64_t load_ms = NowSteadyMs() - t_load_start;

  json::Value resp = json::Value::object();
  resp["id"] = request.id;
  resp["path"] = request.path;
  resp["backend"] = request.device;
  resp["status"] = "loaded";
  resp["load_ms"] = static_cast<std::size_t>(load_ms);
  resp["estimated_resident_mib"] = memory.total_bytes >> 20;
  if (!evicted.empty())
    resp["evicted"] = std::move(evicted);
  return AdminOk(std::move(resp));
}

HttpResponse ModelAdminService::HandleEstimate(const HttpRequest& req) {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return AdminErr(400, "Bad Request", e.what(), "parse_error");
  }
  if (!body.is_object())
    return AdminErr(400, "Bad Request", "expected a JSON object",
                    "invalid_body");
  AdminLoadRequest request;
  request.path = body.member_str("path");
  if (request.path.empty())
    return AdminErr(400, "Bad Request", "'path' is required", "missing_path");
  request.device = NormalizeComputeDevice(body.member_str("device", "gpu"));
  request.max_context = static_cast<std::uint32_t>(
      body.member_size("max_context", body.member_size("context_length", 0)));
  request.session_count = std::max<std::size_t>(
      1, body.member_size("session_count", body.member_size("sessions", 1)));
  request.kv_cache_quant = body.member_str(
      "kv_cache_quant",
      body.member_str("kv_quant", std::string(kDefaultKvQuant)));
  request.speculative = body.member_str("speculative", "off");
  request.draft_model_path = body.member_str("draft_model_path");
  request.vision_model_path =
      body.member_str("vision_model_path", body.member_str("mmproj_path"));
  const std::string target = body.member_str("target_id");

  const LoadMemory memory = PlanMemory(request);
  if (memory.total_bytes == 0)
    return AdminErr(404, "Not Found", "model file is not readable",
                    "missing_file");

  json::Value resp = json::Value::object();
  resp["device"] = request.device;
  resp["total_mib"] = memory.total_bytes >> 20;
  resp["source"] = memory.measured         ? "measured"
                   : memory.estimate.exact ? "calculated"
                                           : "rough";
  json::Value parts = json::Value::array();
  for (const auto& part : memory.estimate.parts) {
    json::Value row = json::Value::object();
    row["key"] = part.key;
    row["label"] = part.label;
    row["mib"] = part.bytes >> 20;
    parts.push_back(std::move(row));
  }
  resp["parts"] = std::move(parts);
  if (const auto host = platform::QueryHostMemory())
    resp["host_available_mib"] =
        static_cast<std::size_t>(host->available_bytes >> 20);

  const auto free_now = probe_ ? probe_() : std::nullopt;
  if (!free_now.has_value()) {
    resp["free_mib"] = json::Value(nullptr);
    return AdminOk(std::move(resp));
  }
  std::uint64_t free_bytes = *free_now;
  std::uint64_t others = 0;
  const auto loaded = registry_ != nullptr ? registry_->List()
                                           : std::vector<ModelRegistry::Info>{};
  const auto resident = [&](const std::string& id) -> std::uint64_t {
    for (const auto& info : loaded)
      if (info.id == id)
        return ResidentBytesOf(info);
    return 0;
  };
  // A reload frees the model it replaces first.
  if (!target.empty())
    free_bytes += resident(target);
  for (const auto& info : loaded)
    if (info.id != target)
      others += ResidentBytesOf(info);
  resp["free_mib"] = free_bytes >> 20;
  resp["other_models_mib"] = others >> 20;

  // The same order and rule as the load gate.
  json::Value evict = json::Value::array();
  std::uint64_t available = free_bytes;
  const std::uint64_t held = !target.empty() ? resident(target) : 0;
  json::Value kept = json::Value::array();
  if (registry_ != nullptr) {
    const auto candidates = registry_->LruCandidates();
    for (const auto& info : loaded) {
      if (info.id != target && std::find(candidates.begin(), candidates.end(),
                                         info.id) == candidates.end())
        kept.push_back(info.id);
    }
    for (const auto& victim : candidates) {
      if (available >= memory.gate_bytes)
        break;
      if (victim == target)
        continue;
      available += resident(victim);
      evict.push_back(victim);
    }
  }
  const bool fits = available >= memory.gate_bytes;
  const std::uint64_t evicted = available - free_bytes;
  resp["evicted_mib"] = evicted >> 20;
  // Device memory is host memory here: below this the OS starts paging.
  if (const auto host = platform::QueryHostMemory())
    resp["host_low"] =
        host->available_bytes + held + evicted < memory.total_bytes;
  resp["fits_now"] = free_bytes >= memory.gate_bytes;
  resp["fits_after_evict"] = fits;
  resp["shortfall_mib"] =
      fits ? std::size_t{0}
           : static_cast<std::size_t>((memory.gate_bytes - available) >> 20);
  resp["evict"] = std::move(evict);
  // Loaded models that are never ejected automatically.
  resp["protected"] = std::move(kept);
  return AdminOk(std::move(resp));
}

HttpResponse ModelAdminService::HandleLoadCancel(const HttpRequest& req) {
  json::Value body;
  try {
    body = req.body.empty() ? json::Value::object() : json::parse(req.body);
  } catch (const std::exception& e) {
    return AdminErr(400, "Bad Request", e.what(), "parse_error");
  }
  const std::string want_id = body.is_object() ? body.member_str("id") : "";
  std::shared_ptr<std::atomic<bool>> token;
  std::string loading_id;
  {
    std::lock_guard lock(loading_state_mutex_);
    loading_id = loading_id_;
    if (loading_cancel_ != nullptr &&
        (want_id.empty() || want_id == loading_id_)) {
      token = loading_cancel_;
      loading_cancel_requested_ = true;
    }
  }
  // A sidecar has no cooperative token: stopping its process ends the load.
  if (token == nullptr && FindSidecarSpec(loading_id) != nullptr &&
      (want_id.empty() || want_id == loading_id) &&
      GlobalSidecarManager().IsRunning(loading_id)) {
    std::string stop_err;
    const bool stopped = GlobalSidecarManager().Stop(loading_id, &stop_err);
    Logger::Warn("admin", "event=load_cancel_requested id=" + loading_id);
    json::Value resp = json::Value::object();
    resp["cancelled"] = stopped;
    resp["loading_id"] = loading_id;
    resp["note"] = stopped ? "model process stopped" : stop_err;
    return AdminOk(std::move(resp));
  }
  if (token == nullptr) {
    json::Value resp = json::Value::object();
    resp["cancelled"] = false;
    resp["loading_id"] = loading_id;
    resp["note"] = loading_id.empty()
                       ? "no load in progress"
                       : "a load of a different model is in progress";
    return AdminOk(std::move(resp));
  }
  token->store(true, std::memory_order_relaxed);
  Logger::Warn("admin", "event=load_cancel_requested id=" + loading_id);
  json::Value resp = json::Value::object();
  resp["cancelled"] = true;
  resp["loading_id"] = loading_id;
  resp["note"] =
      "cancellation requested; the load aborts cooperatively at its next "
      "checkpoint and frees partial allocations";
  return AdminOk(std::move(resp));
}

HttpResponse ModelAdminService::HandleEject(const HttpRequest& req) {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return AdminErr(400, "Bad Request", e.what(), "parse_error");
  }
  if (!body.is_object())
    return AdminErr(400, "Bad Request", "request body must be an object",
                    "invalid_request");
  const std::string id = body.member_str("id");
  if (id.empty())
    return AdminErr(400, "Bad Request", "'id' is required", "missing_id");
  // M6b L2: in-process NPU servables unload weights via the host.
  // NPU registry wins ties (same id can exist as a sidecar spec).
  if (npu_registry_ != nullptr) {
    auto npu_spec = npu_registry_->Resolve(id);
    if (npu_spec != nullptr &&
        npu_spec->kind == mbufo::core::npu::NpuArtifactKind::kNpuInProcess) {
#ifdef MBUFO_ENABLE_NPU
      std::lock_guard serialize(load_mutex_);
      if (!npu_holder_->host.IsLoaded(id)) {
        npu_registry_->SetReady(id, false);
        json::Value resp = json::Value::object();
        resp["id"] = id;
        resp["status"] = "ejected";
        resp["note"] = "npu model was already unloaded";
        return AdminOk(std::move(resp));
      }
      std::string npu_err;
      if (!npu_holder_->host.Unload(id, &npu_err)) {
        return AdminErr(502, "Bad Gateway",
                        npu_err.empty() ? "npu eject failed" : npu_err,
                        "npu_eject_failed");
      }
      npu_registry_->SetReady(id, false);
      json::Value resp = json::Value::object();
      resp["id"] = id;
      resp["status"] = "ejected";
      resp["note"] = "npu weights unloaded";
      return AdminOk(std::move(resp));
#else
      return AdminErr(503, "Service Unavailable",
                      "NPU backend is disabled (-DMBUFO_ENABLE_NPU=OFF)",
                      "npu_disabled");
#endif
    }
  }
  if (GlobalNpuVisionService().IsKnown(id)) {
    std::lock_guard serialize(load_mutex_);
    if (!GlobalNpuVisionService().IsLoaded(id)) {
      json::Value resp = json::Value::object();
      resp["id"] = id;
      resp["status"] = "ejected";
      resp["note"] = "npu vision model was already unloaded";
      return AdminOk(std::move(resp));
    }
    std::string verr;
    if (!GlobalNpuVisionService().Unload(id, &verr)) {
      return AdminErr(502, "Bad Gateway", verr, "npu_vision_eject_failed");
    }
    json::Value resp = json::Value::object();
    resp["id"] = id;
    resp["status"] = "ejected";
    resp["note"] = "npu vision model unloaded";
    return AdminOk(std::move(resp));
  }
  // Sidecars stop their OS process; mirrors the GPU eject flow above.
  if (FindSidecarSpec(id) != nullptr) {
    std::lock_guard serialize(load_mutex_);
    const auto st = GlobalSidecarManager().GetStatus(id);
    const bool was_live = st.running;
    std::string sc_err;
    if (!GlobalSidecarManager().Stop(id, &sc_err)) {
      return AdminErr(502, "Bad Gateway",
                      sc_err.empty() ? "failed to stop sidecar" : sc_err,
                      "sidecar_stop_failed");
    }
    if (!was_live) {
      json::Value already = json::Value::object();
      already["id"] = id;
      already["status"] = "ejected";
      already["note"] = "sidecar was already stopped";
      return AdminOk(std::move(already));
    }
    json::Value resp = json::Value::object();
    resp["id"] = id;
    resp["status"] = "ejected";
    resp["note"] = st.external ? "stopped an adopted external sidecar process"
                               : "sidecar process stopped; port released";
    return AdminOk(std::move(resp));
  }
  if (registry_ == nullptr)
    return AdminErr(404, "Not Found", "model '" + id + "' is not loaded",
                    "not_loaded");
  std::lock_guard serialize(load_mutex_);
  if (!registry_->HasId(id))
    return AdminErr(404, "Not Found", "model '" + id + "' is not loaded",
                    "not_loaded");
  const auto mem_before = QueryMemorySnapshot(probe_);
  std::string error;
  // Release the NPU weights through the servable contract while the backend
  // (which owns the model) is still alive, then drop the backend.
  // Unload is synchronous (it waits for an in-flight NPU run), so Remove only
  // starts after the weights are released. Guard the reverse case: if Remove
  // still fails, the model is either already gone (the goal state, treat as
  // ejected) or, impossible under load_mutex_ but checked anyway, still
  // listed with its NPU weights released: report that precisely and retry
  // once instead of leaving a half-ejected model behind silently.
  mbufo::core::npu::NpuServableRegistry::Global().Unload(id);
  ClearBackendRetainedCaches(id, registry_.get());
  if (!registry_->Remove(id, &error) && registry_->HasId(id)) {
    Logger::Warn("admin", "event=eject_retry id=" + id + " error=" + error);
    error.clear();
    if (!registry_->Remove(id, &error) && registry_->HasId(id)) {
      return AdminErr(
          500, "Internal Server Error",
          "NPU weights of '" + id +
              "' were released but the model could not be removed (" + error +
              "); call /admin/eject again",
          "eject_incomplete");
    }
  }
#if defined(__GLIBC__)
  ::malloc_trim(0);
#endif
  const auto mem_after = QueryMemorySnapshot(probe_);
  Logger::Info("admin",
               "event=model_ejected id=" + id + " host_avail_before_mib=" +
                   std::to_string(mem_before.host_available_bytes >> 20) +
                   " host_avail_after_mib=" +
                   std::to_string(mem_after.host_available_bytes >> 20) +
                   " rss_before_mib=" +
                   std::to_string(mem_before.process_rss_bytes >> 20) +
                   " rss_after_mib=" +
                   std::to_string(mem_after.process_rss_bytes >> 20));
  json::Value resp = json::Value::object();
  resp["id"] = id;
  resp["status"] = "ejected";
  resp["memory"] = mem_after.ToJson();
  resp["note"] =
      "model dropped from registry and GPU/host memory reclaimed (in-flight "
      "requests finish cleanly first if busy)";
  return AdminOk(std::move(resp));
}

namespace {

json::Value ReasoningDefaultsJson(const ReasoningOptions& defaults) {
  json::Value out = json::Value::object();
  if (defaults.enabled.has_value())
    out["enabled"] = *defaults.enabled;
  else
    out["enabled"] = json::Value(nullptr);
  if (defaults.effort.has_value())
    out["effort"] = std::string(ReasoningEffortName(*defaults.effort));
  else
    out["effort"] = json::Value(nullptr);
  if (defaults.preserve_thinking.has_value())
    out["preserve_thinking"] = *defaults.preserve_thinking;
  else
    out["preserve_thinking"] = json::Value(nullptr);
  if (defaults.budget_tokens.has_value())
    out["budget_tokens"] = static_cast<std::size_t>(*defaults.budget_tokens);
  else
    out["budget_tokens"] = json::Value(nullptr);
  return out;
}

}  // namespace

HttpResponse ModelAdminService::HandleReasoningList(const HttpRequest&) {
  json::Value resp = json::Value::object();
  json::Value data = json::Value::array();
  for (const auto& info : registry_->List()) {
    json::Value row = json::Value::object();
    row["id"] = info.id;
    row["ready"] = info.ready;
    row["reasoning"] = ReasoningCapabilityJson(info.reasoning);
    const auto backend = registry_->Resolve(info.id);
    if (backend != nullptr)
      row["defaults"] = ReasoningDefaultsJson(backend->reasoning_defaults());
    else
      row["defaults"] = json::Value(nullptr);
    data.push_back(std::move(row));
  }
  resp["data"] = std::move(data);
  return AdminOk(std::move(resp));
}

HttpResponse ModelAdminService::HandleReasoningSet(const HttpRequest& req) {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return AdminErr(400, "Bad Request", e.what(), "parse_error");
  }
  if (!body.is_object())
    return AdminErr(400, "Bad Request", "request body must be an object",
                    "invalid_request");
  const std::string model = body.member_str("model");
  if (model.empty())
    return AdminErr(400, "Bad Request", "'model' is required", "missing_model");
  const auto backend = registry_->Resolve(model);
  if (backend == nullptr)
    return AdminErr(404, "Not Found", "model '" + model + "' is not loaded",
                    "model_not_found");
  ReasoningOptions defaults = backend->reasoning_defaults();
  if (const auto* enabled = body.find("enabled");
      enabled != nullptr && !enabled->is_null()) {
    if (!enabled->is_bool())
      return AdminErr(400, "Bad Request", "'enabled' must be a boolean",
                      "invalid_reasoning");
    defaults.enabled = enabled->as_bool();
  }
  if (const auto* effort = body.find("effort");
      effort != nullptr && !effort->is_null()) {
    if (!effort->is_string())
      return AdminErr(400, "Bad Request", "'effort' must be a string",
                      "invalid_reasoning");
    const std::string name = effort->get_str();
    if (name == "none" || name == "off") {
      defaults.enabled = false;
    } else if (const auto parsed = TryParseReasoningEffort(name)) {
      defaults.effort = *parsed;
    } else {
      return AdminErr(400, "Bad Request",
                      "'effort' must be none, minimal, low, medium, high, "
                      "xhigh, or max",
                      "invalid_reasoning");
    }
  }
  if (const auto* preserve = body.find("preserve_thinking");
      preserve != nullptr && !preserve->is_null()) {
    if (!preserve->is_bool())
      return AdminErr(400, "Bad Request",
                      "'preserve_thinking' must be a boolean",
                      "invalid_reasoning");
    defaults.preserve_thinking = preserve->as_bool();
  }
  if (const auto* budget = body.find("budget_tokens");
      budget != nullptr && !budget->is_null()) {
    if (!budget->is_number())
      return AdminErr(400, "Bad Request", "'budget_tokens' must be a number",
                      "invalid_reasoning");
    const double value = budget->as_double();
    if (!std::isfinite(value) || value < -1.0 || value > 2147483647.0 ||
        std::floor(value) != value)
      return AdminErr(400, "Bad Request",
                      "'budget_tokens' must be -1 or a nonnegative integer",
                      "invalid_reasoning");
    if (value < 0.0)
      defaults.budget_tokens = std::nullopt;
    else
      defaults.budget_tokens = static_cast<std::size_t>(value);
  }
  if (!backend->set_reasoning_defaults(defaults))
    return AdminErr(503, "Service Unavailable",
                    "model backend does not retain reasoning defaults",
                    "reasoning_not_supported");
  json::Value resp = json::Value::object();
  resp["model"] = backend->model_id();
  resp["defaults"] = ReasoningDefaultsJson(backend->reasoning_defaults());
  resp["reasoning"] = ReasoningCapabilityJson(backend->reasoning_capability());
  return AdminOk(std::move(resp));
}

HttpResponse ModelAdminService::HandleSetDefault(const HttpRequest& req) {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return AdminErr(400, "Bad Request", e.what(), "parse_error");
  }
  if (!body.is_object())
    return AdminErr(400, "Bad Request", "request body must be an object",
                    "invalid_request");
  const std::string id = body.member_str("id");
  if (id.empty())
    return AdminErr(400, "Bad Request", "'id' is required", "missing_id");
  std::string error;
  if (!registry_->SetDefault(id, &error))
    return AdminErr(404, "Not Found", error, "not_loaded");
  json::Value resp = json::Value::object();
  resp["id"] = id;
  resp["status"] = "default_updated";
  return AdminOk(std::move(resp));
}

HttpResponse ModelAdminService::HandleReload(const HttpRequest& req) {
  if (!loader_)
    return AdminErr(503, "Service Unavailable",
                    "dynamic model loading is not enabled", "loader_disabled");
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return AdminErr(400, "Bad Request", e.what(), "parse_error");
  }
  if (!body.is_object())
    return AdminErr(400, "Bad Request", "request body must be an object",
                    "invalid_request");

  const std::string target_id =
      body.member_str("target_id", body.member_str("id"));
  if (target_id.empty())
    return AdminErr(400, "Bad Request", "'target_id' or 'id' is required",
                    "missing_id");

  // Sidecar reload: stop existing process and restart with updated options
  if (const auto* sc0 = FindSidecarSpec(target_id); sc0 != nullptr) {
    SidecarStartOptions sc_opts;
    sc_opts.dtype = body.member_str("image_dtype", "bf16");
    sc_opts.steps =
        static_cast<int>(body.member_size("image_steps", sc0->default_steps));
    sc_opts.default_size =
        body.member_str("image_size", sc0->default_size.c_str());
    sc_opts.cpu_offload = body.member_str("image_cpu_offload", "none");

    std::lock_guard serialize(load_mutex_);
    {
      std::lock_guard lock(loading_state_mutex_);
      loading_id_ = target_id;
      loading_path_ = sc0->base_url;
      loading_started_ms_ = NowSteadyMs();
    }
    struct ClearSidecarGuard {
      ModelAdminService* self;
      ~ClearSidecarGuard() {
        std::lock_guard lock(self->loading_state_mutex_);
        self->loading_id_.clear();
        self->loading_path_.clear();
        self->loading_started_ms_ = 0;
      }
    } sc_guard{this};

    const std::uint64_t t_start = NowSteadyMs();
    std::string sc_err;
    if (GlobalSidecarManager().IsRunning(target_id)) {
      if (!GlobalSidecarManager().Stop(target_id, &sc_err)) {
        return AdminErr(502, "Bad Gateway",
                        sc_err.empty() ? "failed stopping sidecar" : sc_err,
                        "sidecar_stop_failed");
      }
    }
    if (!GlobalSidecarManager().Start(target_id, &sc_err, 180000, sc_opts)) {
      return AdminErr(502, "Bad Gateway",
                      sc_err.empty() ? "failed restarting sidecar" : sc_err,
                      "sidecar_start_failed");
    }
    const auto st = GlobalSidecarManager().GetStatus(target_id);
    json::Value resp = json::Value::object();
    resp["id"] = target_id;
    resp["status"] = "reloaded";
    resp["sidecar"] = true;
    resp["backend"] = sc0->backend;
    resp["pid"] = static_cast<std::int64_t>(st.pid);
    resp["image_dtype"] = st.options.dtype;
    resp["image_steps"] = static_cast<std::size_t>(st.options.steps);
    resp["image_size"] = st.options.default_size;
    resp["image_cpu_offload"] = st.options.cpu_offload;
    resp["load_ms"] = NowSteadyMs() >= t_start ? NowSteadyMs() - t_start : 0;
    return AdminOk(std::move(resp));
  }

  std::lock_guard serialize(load_mutex_);
  std::optional<ModelRegistry::Info> old_info;
  for (const auto& info : registry_->List()) {
    if (info.id == target_id) {
      old_info = info;
      break;
    }
  }
  if (!old_info.has_value())
    return AdminErr(404, "Not Found", "model '" + target_id + "' is not loaded",
                    "not_loaded");

  AdminLoadRequest request;
  request.id = body.member_str("id", target_id);
  if (request.id.empty())
    request.id = target_id;
  if (request.id != target_id && registry_->HasName(request.id)) {
    return AdminErr(409, "Conflict",
                    "target id '" + request.id + "' is already in use",
                    "id_conflict");
  }
  request.path = body.member_str("path", old_info->path);
  if (request.path.empty())
    return AdminErr(400, "Bad Request", "'path' is required", "missing_path");
  {
    const GgufCatalogFacts gf = ReadGgufCatalogFacts(request.path);
    if (request.device == "fusion" && !gf.fusion_capable) {
      return AdminErr(400, "Bad Request",
                      "GGUF architecture '" + gf.architecture +
                          "' does not support device='fusion'",
                      "invalid_device");
    }
    if (request.device == "npu" && !gf.npu_capable) {
      return AdminErr(400, "Bad Request",
                      "GGUF architecture '" + gf.architecture +
                          "' only supports device='gpu'",
                      "invalid_device");
    }
    if (request.device == "npu" && !request.npu_quant.empty()) {
      if (gf.architecture == "embedding_gemma2") {
        if (request.npu_quant != "bf16" && request.npu_quant != "q8" &&
            request.npu_quant != "q4") {
          return AdminErr(400, "Bad Request",
                          "npu_quant for embeddinggemma-2 must be bf16, q8, or q4",
                          "invalid_npu_quant");
        }
      } else if (request.npu_quant != "q8") {
        return AdminErr(400, "Bad Request",
                        "npu_quant for '" + gf.architecture +
                            "' is fixed to 'q8'",
                        "invalid_npu_quant");
      }
    }
    if (request.device == "gpu") {
      request.npu_quant.clear();
    }
  }

  if (const auto* aliases = body.find("aliases");
      aliases != nullptr && aliases->is_array()) {
    for (const auto& item : aliases->items()) {
      if (item.is_string() && !item.str().empty())
        request.aliases.push_back(item.str());
    }
  } else if (body.find("aliases") == nullptr) {
    for (const auto& n : old_info->names) {
      if (n != old_info->id)
        request.aliases.push_back(n);
    }
  }

  request.max_context = static_cast<std::uint32_t>(body.member_size(
      "max_context",
      body.member_size("context_length", old_info->max_context)));
  request.session_count = body.member_size(
      "session_count",
      body.member_size("sessions",
                       std::max<std::size_t>(1, old_info->total_sessions)));
  request.kv_cache_quant = body.member_str(
      "kv_cache_quant",
      body.member_str("kv_quant", old_info->config.kv_cache_quant));
  request.kv_cache_quant_supplied = true;
  request.device = body.member_str(
      "device", old_info->backend.empty() ? "gpu" : old_info->backend);
  if (request.device != "gpu" && request.device != "npu" &&
      request.device != "fusion") {
    return AdminErr(400, "Bad Request",
                    "device must be 'gpu', 'npu', or 'fusion'",
                    "invalid_device");
  }
  request.npu_quant = body.member_str("npu_quant", old_info->config.npu_quant);
  request.vision_model_path = body.member_str(
      "vision_model_path",
      body.member_str("mmproj_path", old_info->config.vision_model_path));
  request.enable_yarn = body.find("enable_yarn") != nullptr
                            ? body.find("enable_yarn")->as_bool(false)
                            : old_info->config.enable_yarn;
  request.speculative =
      body.member_str("speculative", old_info->config.speculative.empty()
                                         ? "off"
                                         : old_info->config.speculative);
  request.draft_model_path =
      body.member_str("draft_model_path", old_info->config.draft_model_path);
  request.max_draft_tokens = body.member_size("max_draft_tokens", 0);
  ApplyCompanionDraft(&request);
  request.enable_disk_cache =
      body.find("enable_disk_cache") != nullptr
          ? body.find("enable_disk_cache")->as_bool(false)
          : old_info->config.enable_disk_cache;

  const bool was_default = old_info->is_default;
  const bool set_default =
      was_default || (body.find("set_default") != nullptr &&
                      body.find("set_default")->as_bool(false));
  const bool allow_evict = body.find("allow_evict") == nullptr ||
                           body.find("allow_evict")->as_bool(true);

  AdminLoadRequest rollback_req;
  rollback_req.id = old_info->id;
  for (const auto& n : old_info->names) {
    if (n != old_info->id)
      rollback_req.aliases.push_back(n);
  }
  rollback_req.path = old_info->path;
  rollback_req.max_context = old_info->max_context;
  rollback_req.session_count =
      std::max<std::size_t>(1, old_info->total_sessions);
  rollback_req.kv_cache_quant = old_info->config.kv_cache_quant;
  rollback_req.kv_cache_quant_supplied = true;
  rollback_req.vision_model_path = old_info->config.vision_model_path;
  rollback_req.enable_yarn = old_info->config.enable_yarn;
  rollback_req.speculative = old_info->config.speculative;
  rollback_req.draft_model_path = old_info->config.draft_model_path;
  rollback_req.enable_disk_cache = old_info->config.enable_disk_cache;
  rollback_req.device = old_info->config.device.empty()
                            ? old_info->backend
                            : old_info->config.device;
  rollback_req.npu_quant = old_info->config.npu_quant;

  request.cancel = std::make_shared<std::atomic<bool>>(false);
  {
    std::lock_guard lock(loading_state_mutex_);
    loading_id_ = request.id;
    loading_path_ = request.path;
    loading_started_ms_ = NowSteadyMs();
    loading_cancel_ = request.cancel;
    loading_cancel_requested_ = false;
  }
  struct ClearReloadGuard {
    ModelAdminService* self;
    ~ClearReloadGuard() {
      std::lock_guard lock(self->loading_state_mutex_);
      self->loading_id_.clear();
      self->loading_path_.clear();
      self->loading_started_ms_ = 0;
      self->loading_cancel_.reset();
      self->loading_cancel_requested_ = false;
    }
  } clear_guard{this};

  if (const auto refusal = ExceedsDevice(PlanMemory(request));
      !refusal.empty())
    return AdminErr(409, "Conflict", refusal, "insufficient_memory");
  std::string rm_err;
  ClearBackendRetainedCaches(target_id, registry_.get());
  if (!registry_->Remove(target_id, &rm_err))
    return AdminErr(409, "Conflict", rm_err, "eject_failed");
#if defined(__GLIBC__)
  ::malloc_trim(0);
#endif

  auto try_rollback = [&](const std::string& reason) -> HttpResponse {
    std::string rb_err;
    std::shared_ptr<TextGenerationBackend> rb_backend;
    {
      const mbufo::core::npu::NpuServableRegistry::TagScope tag(
          rollback_req.id);
      rb_backend = loader_(rollback_req, &rb_err);
    }
    if (rb_backend != nullptr) {
      std::string add_err;
      if (registry_->Add(rollback_req.id, rollback_req.aliases,
                         std::move(rb_backend), &add_err, old_info->config)) {
        if (was_default) {
          std::string def_err;
          (void)registry_->SetDefault(rollback_req.id, &def_err);
        }
        return AdminErr(500, "Internal Server Error",
                        reason + " (restored previous configuration for '" +
                            rollback_req.id + "')",
                        "reload_rolled_back");
      }
    }
    return AdminErr(500, "Internal Server Error",
                    reason + " (rollback also failed: " + rb_err + ")",
                    "reload_failed");
  };

  json::Value evicted = json::Value::array();
  const LoadMemory memory = PlanMemory(request);
  const std::size_t needed = memory.gate_bytes;
  if (probe_ && needed > 0) {
    auto free_bytes = probe_();
    if (free_bytes.has_value() && *free_bytes < needed) {
      if (!allow_evict) {
        return try_rollback("insufficient free device memory for '" +
                            request.id + "': need ~" +
                            std::to_string(needed >> 20) + " MiB, have ~" +
                            std::to_string(*free_bytes >> 20) + " MiB");
      }
      for (const auto& victim : registry_->LruCandidates()) {
        ClearBackendRetainedCaches(victim, registry_.get());
        std::string v_err;
        if (!registry_->Remove(victim, &v_err))
          continue;
        evicted.push_back(victim);
        free_bytes = probe_();
        if (!free_bytes.has_value() || *free_bytes >= needed)
          break;
      }
      if (free_bytes.has_value() && *free_bytes < needed) {
        return try_rollback("insufficient free device memory for '" +
                            request.id + "' after LRU eviction");
      }
    }
  }

  const std::uint64_t t_load_start = NowSteadyMs();
  std::string load_err;
  std::shared_ptr<TextGenerationBackend> backend;
  {
    const mbufo::core::npu::NpuServableRegistry::TagScope tag(request.id);
    backend = loader_(request, &load_err);
  }
  if (backend == nullptr) {
    return try_rollback(load_err.empty() ? "reload failed" : load_err);
  }
  LoadedModelConfig reg_cfg;
  reg_cfg.kv_cache_quant = request.kv_cache_quant;
  reg_cfg.speculative = request.speculative;
  reg_cfg.draft_model_path = request.draft_model_path;
  reg_cfg.vision_model_path = request.vision_model_path;
  reg_cfg.enable_yarn = request.enable_yarn;
  reg_cfg.enable_disk_cache = request.enable_disk_cache;
  reg_cfg.device = request.device;
  reg_cfg.npu_quant = request.npu_quant;
  std::string add_err;
  if (!registry_->Add(request.id, request.aliases, std::move(backend), &add_err,
                      std::move(reg_cfg))) {
    return try_rollback(add_err);
  }
  if (set_default) {
    std::string def_err;
    (void)registry_->SetDefault(request.id, &def_err);
  }
  const std::uint64_t load_ms = NowSteadyMs() - t_load_start;

  json::Value resp = json::Value::object();
  resp["id"] = request.id;
  resp["target_id"] = target_id;
  resp["path"] = request.path;
  resp["backend"] = request.device;
  resp["status"] = "reloaded";
  resp["is_default"] = set_default;
  resp["load_ms"] = static_cast<std::size_t>(load_ms);
  resp["estimated_resident_mib"] = memory.total_bytes >> 20;
  if (!evicted.empty())
    resp["evicted"] = std::move(evicted);
  return AdminOk(std::move(resp));
}

HttpResponse ModelAdminService::HandleDiskCacheList(const HttpRequest&) {
  bool live = false;
  DiskCacheSnapshot snap;
  if (auto live_snap = registry_->InspectDiskCache()) {
    live = true;
    snap = std::move(*live_snap);
  } else {
    snap = admin_ops::ListDiskCacheOffline(
        admin_ops::GetConfiguredCacheDiskDir(),
        admin_ops::GetConfiguredCacheDiskBytes());
  }

  std::uint64_t total_chunk_refs_bytes = 0;
  std::uint64_t total_private_bytes = 0;
  std::uint64_t total_manifest_bytes = 0;
  std::size_t compat_count = 0;
  std::size_t incompat_count = 0;

  json::Value entries = json::Value::array();
  for (const auto& e : snap.entries) {
    total_chunk_refs_bytes += e.chunk_bytes;
    total_private_bytes += e.private_bytes;
    total_manifest_bytes += e.manifest_bytes;
    if (e.compatible)
      ++compat_count;
    else
      ++incompat_count;

    json::Value row = json::Value::object();
    row["checkpoint_id"] = static_cast<std::size_t>(e.checkpoint_id);
    row["lineage_id"] = static_cast<std::size_t>(e.lineage_id);
    row["manifest_file"] = e.manifest_file;
    row["compatibility_hex"] = e.compatibility_hex;
    row["token_count"] = e.token_count;
    row["chunk_count"] = e.chunk_count;
    row["chunk_bytes"] = static_cast<std::size_t>(e.chunk_bytes);
    row["private_bytes"] = static_cast<std::size_t>(e.private_bytes);
    row["manifest_bytes"] = static_cast<std::size_t>(e.manifest_bytes);
    row["total_referenced_bytes"] = static_cast<std::size_t>(
        e.chunk_bytes + e.private_bytes + e.manifest_bytes);
    row["mtime_epoch"] =
        static_cast<std::size_t>(e.mtime_epoch > 0 ? e.mtime_epoch : 0);
    row["purpose"] = e.purpose;
    row["compatible"] = e.compatible;
    row["invalid"] = e.invalid;
    entries.push_back(std::move(row));
  }

  json::Value resp = json::Value::object();
  resp["enabled"] = snap.enabled;
  resp["live"] = live;
  resp["directory"] = snap.directory;
  resp["capacity_bytes"] = static_cast<std::size_t>(snap.capacity_bytes);
  resp["managed_bytes"] = static_cast<std::size_t>(snap.managed_bytes);
  resp["active_compatibility"] = snap.active_compatibility;
  resp["checkpoint_count"] = snap.entries.size();
  resp["compatible_count"] = compat_count;
  resp["incompatible_count"] = incompat_count;
  resp["sum_private_bytes"] = static_cast<std::size_t>(total_private_bytes);
  resp["sum_manifest_bytes"] = static_cast<std::size_t>(total_manifest_bytes);
  resp["sum_chunk_referenced_bytes"] =
      static_cast<std::size_t>(total_chunk_refs_bytes);
  resp["entries"] = std::move(entries);
  return AdminOk(std::move(resp));
}

HttpResponse ModelAdminService::HandleDiskCacheDelete(const HttpRequest& req) {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return AdminErr(400, "Bad Request", e.what(), "parse_error");
  }
  if (!body.is_object())
    return AdminErr(400, "Bad Request", "request body must be an object",
                    "invalid_request");

  std::vector<std::uint64_t> ids;
  if (const auto* arr = body.find("ids"); arr != nullptr && arr->is_array()) {
    for (const auto& item : arr->items()) {
      if (item.is_number()) {
        ids.push_back(static_cast<std::uint64_t>(item.as_size(0)));
      } else if (item.is_string()) {
        try {
          ids.push_back(std::stoull(item.str()));
        } catch (...) {
        }
      }
    }
  }
  const bool delete_all = body.find("delete_all") != nullptr &&
                          body.find("delete_all")->as_bool(false);
  const bool delete_incompatible =
      body.find("delete_incompatible") != nullptr &&
      body.find("delete_incompatible")->as_bool(false);

  if (!delete_all && !delete_incompatible && ids.empty()) {
    return AdminErr(400, "Bad Request",
                    "Specify ids, delete_incompatible=true, or delete_all=true",
                    "missing_targets");
  }

  DiskCacheDeleteResult res;
  bool live = false;
  if (auto live_res =
          registry_->RetireDiskCache(ids, delete_all, delete_incompatible)) {
    live = true;
    res = *live_res;
  } else {
    res = admin_ops::DeleteDiskCacheOffline(
        admin_ops::GetConfiguredCacheDiskDir(), ids, delete_all,
        delete_incompatible, "");
  }

  json::Value resp = json::Value::object();
  resp["live"] = live;
  resp["deleted"] = res.deleted;
  resp["skipped_pinned"] = res.skipped_pinned;
  resp["skipped_busy"] = res.skipped_busy;
  resp["not_found"] = res.not_found;
  resp["remaining_managed_bytes"] =
      static_cast<std::size_t>(res.remaining_managed_bytes);
  return AdminOk(std::move(resp));
}

}  // namespace mbufo::server
