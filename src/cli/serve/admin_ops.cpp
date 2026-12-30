#include "src/cli/serve/admin_ops.hpp"
#include "src/cli/serve/memory_estimate.hpp"

#include <curl/curl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/types.h>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#else
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mbufo_build_version.hpp"
#include "src/cli/serve/npu_sidecar_proxy.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/json.hpp"
#include "src/core/platform/fs.hpp"
#include "src/core/platform/mapped_file.hpp"

namespace mbufo::server::admin_ops {
namespace {

namespace fs = std::filesystem;

constexpr const char* kGithubTagsUrl =
    "https://api.github.com/repos/dardeaw/MBufo/tags?per_page=100";
constexpr std::uint64_t kSafetyDiskMarginBytes =
    2ULL * 1024ULL * 1024ULL * 1024ULL;

HttpResponse OkJson(json::Value body) {
  return {.status = 200,
          .reason = "OK",
          .body = body.dump(),
          .headers = {{"Cache-Control", "no-store, no-cache, must-revalidate"},
                      {"Content-Type", "application/json; charset=utf-8"}}};
}

HttpResponse OkRawJson(std::string body) {
  return {.status = 200,
          .reason = "OK",
          .body = std::move(body),
          .headers = {{"Cache-Control", "no-store, no-cache, must-revalidate"},
                      {"Content-Type", "application/json; charset=utf-8"}}};
}

HttpResponse ErrJson(int status, const std::string& reason,
                     const std::string& message, const std::string& code) {
  json::Value obj = json::Value::object();
  obj["message"] = message;
  obj["type"] = "admin_error";
  obj["code"] = code;
  json::Value e = json::Value::object();
  e["error"] = std::move(obj);
  return {.status = status,
          .reason = reason,
          .body = e.dump(),
          .headers = {{"Content-Type", "application/json; charset=utf-8"}}};
}

std::string ToLower(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

std::uint64_t NowEpochSec() {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::seconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
}

std::string NowIsoUtc() {
  const std::time_t t = std::time(nullptr);
  std::tm tm_utc{};
#if defined(_WIN32)
  (void)gmtime_s(&tm_utc, &t);
#else
  gmtime_r(&t, &tm_utc);
#endif
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
  return std::string(buf);
}

std::string ReadWholeFile(const fs::path& p) {
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs)
    return {};
  return std::string((std::istreambuf_iterator<char>(ifs)),
                     std::istreambuf_iterator<char>());
}

bool WriteFileAtomic(const fs::path& p, const std::string& content,
                     std::string* error = nullptr) {
  std::error_code ec;
  if (p.has_parent_path()) {
    fs::create_directories(p.parent_path(), ec);
    if (ec) {
      if (error != nullptr)
        *error = "mkdir failed: " + ec.message();
      return false;
    }
  }
  const fs::path tmp = p.string() + ".tmp";
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      if (error != nullptr)
        *error = "cannot write temp file: " + tmp.string();
      return false;
    }
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    if (!ofs) {
      if (error != nullptr)
        *error = "write failed: " + tmp.string();
      return false;
    }
  }
  fs::rename(tmp, p, ec);
  if (ec) {
    if (error != nullptr)
      *error = "rename failed: " + ec.message();
    return false;
  }
  return true;
}

std::string ReadTailLines(const fs::path& p, std::size_t max_lines = 30) {
  const std::string raw = ReadWholeFile(p);
  if (raw.empty())
    return {};
  std::vector<std::string> lines;
  std::istringstream iss(raw);
  std::string line;
  while (std::getline(iss, line)) {
    // A Windows line end, then progress bars: keep the segment after the last \r.
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    const auto cr = line.rfind('\r');
    if (cr != std::string::npos) {
      line = line.substr(cr + 1);
    }
    if (!line.empty())
      lines.push_back(std::move(line));
  }
  if (lines.size() > max_lines) {
    lines.erase(lines.begin(), lines.begin() + static_cast<std::ptrdiff_t>(
                                                   lines.size() - max_lines));
  }
  std::string out;
  for (std::size_t i = 0; i < lines.size(); ++i) {
    if (i > 0)
      out.push_back('\n');
    out += lines[i];
  }
  return out;
}

fs::path SelfExeDir() {
#if defined(_WIN32)
  wchar_t buf[MAX_PATH]{};
  const DWORD n =
      GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(MAX_PATH));
  if (n == 0)
    return {};
  return fs::path(buf, buf + n).parent_path();
#else
  char buf[4096]{};
  const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0)
    return {};
  return fs::path(buf, buf + n).parent_path();
#endif
}

fs::path ResolveRepoDir() {
  if (const char* e = std::getenv("MBUFO_REPO_DIR");
      e != nullptr && *e != '\0') {
    return fs::path(e);
  }
  if (const char* home = std::getenv("HOME");
      home != nullptr && *home != '\0') {
    const fs::path p = fs::path(home) / "git" / "gufo";
    if (fs::exists(p))
      return p;
  }
  return fs::current_path();
}

fs::path ResolveModelsRoot() {
  if (const char* e = std::getenv("MBUFO_MODELS_DIR");
      e != nullptr && *e != '\0') {
    return fs::path(e);
  }
#if defined(_WIN32)
  if (const char* home = std::getenv("USERPROFILE");
      home != nullptr && *home != '\0') {
    const fs::path p = fs::path(home) / ".mbufo" / "models";
    if (fs::exists(p)) return p;
  }
  if (fs::exists("C:/mt/mbufo-models")) {
    return fs::path("C:/mt/mbufo-models");
  }
#else
  if (fs::exists("/mnt/nvme-data/mbufo-models")) {
    return fs::path("/mnt/nvme-data/mbufo-models");
  }
#endif
  return fs::path("models");
}

fs::path ResolveCacheRoot() {
  if (fs::exists("/mnt/nvme-data/mbufo-cache")) {
    return fs::path("/mnt/nvme-data/mbufo-cache");
  }
  const char* home = std::getenv("HOME");
  if (home == nullptr || *home == '\0')
    home = std::getenv("USERPROFILE");
  if (home != nullptr && *home != '\0') {
    return fs::path(home) / ".cache/mbufo";
  }
  return fs::path("/tmp/mbufo-cache");
}

// ---- Model-card (model_mapping.json) support tiers for the HF browser ----
// The card is the certification source for what the engine can run:
// quant_formats declares quant tokens the engine accepts, the optional
// certified_quants list marks tokens actually verified in production
// (.55), speculative[] lists acceptable draft kinds, and mmproj=true
// declares an external mmproj sidecar is acceptable.
struct HfCardInfo {
  std::string id;
  std::string name;
  std::vector<std::string> repos;
  std::vector<std::string> filename_patterns;
  std::set<std::string> quant_tokens_declared;
  std::set<std::string> quant_tokens_certified;
  std::set<std::string> speculative_kinds;
  bool mmproj{false};
  std::string default_subdir;
};

std::string NormalizeQuantToken(std::string_view raw) {
  std::string s(raw);
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (c == '-')
      c = '_';
  }
  if (s.rfind("ud_", 0) == 0)
    s.erase(0, 3);
  return s;
}

bool QuantTokenMatches(const std::set<std::string>& tokens,
                       const std::string& norm_file_quant) {
  if (tokens.count(norm_file_quant) != 0)
    return true;
  // Tolerate trailing variant segments: Q4_K_M -> Q4_K, Q2_K_XL -> Q2_K,
  // MXFP4_MOE -> MXFP4.
  std::string t = norm_file_quant;
  while (true) {
    const auto pos = t.rfind('_');
    if (pos == std::string::npos || pos == 0)
      break;
    t.erase(pos);
    if (tokens.count(t) != 0)
      return true;
  }
  return false;
}

bool WildcardMatchLower(std::string_view pattern, std::string_view text) {
  // Only '*' wildcards; both inputs expected pre-lowered by caller for
  // pattern, text is lowered here.
  std::string pat(pattern);
  std::string txt(text);
  for (char& c : txt)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  std::size_t p = 0, t = 0, star = std::string::npos, mark = 0;
  while (t < txt.size()) {
    if (p < pat.size() && pat[p] == txt[t]) {
      ++p;
      ++t;
    } else if (p < pat.size() && pat[p] == '*') {
      star = p++;
      mark = t;
    } else if (star != std::string::npos) {
      p = star + 1;
      t = ++mark;
    } else {
      return false;
    }
  }
  while (p < pat.size() && pat[p] == '*')
    ++p;
  return p == pat.size();
}

std::vector<HfCardInfo> LoadHfCards() {
  std::vector<HfCardInfo> out;
  const fs::path repo_dir = ResolveRepoDir();
  const fs::path exe_dir = SelfExeDir();
  const fs::path cache_file = ResolveCacheRoot() / "model_mapping.json";
  std::string content;
  for (const fs::path& cand :
       {repo_dir / "model_mapping.json", exe_dir / "model_mapping.json",
        exe_dir / ".." / "share" / "mbufo" / "model_mapping.json",
        fs::path("model_mapping.json"), cache_file}) {
    content = ReadWholeFile(cand);
    if (!content.empty())
      break;
  }
  if (content.empty())
    return out;
  json::Value root;
  try {
    root = json::parse(content);
  } catch (...) {
    return out;
  }
  const auto* models = root.is_object() ? root.find("models") : nullptr;
  if (models == nullptr || !models->is_array())
    return out;
  const auto collect_tokens = [](const json::Value* arr,
                                 std::set<std::string>* into) {
    if (arr == nullptr || !arr->is_array() || into == nullptr)
      return;
    for (const auto& v : arr->items()) {
      if (v.is_string())
        into->insert(NormalizeQuantToken(v.str()));
    }
  };
  for (const auto& m : models->items()) {
    if (!m.is_object())
      continue;
    HfCardInfo c;
    c.id = m.member_str("id");
    c.name = m.member_str("name");
    c.default_subdir = m.member_str("default_subdir");
    if (const auto* mm = m.find("mmproj"); mm != nullptr)
      c.mmproj = mm->as_bool(false);
    if (const auto* hf = m.find("huggingface");
        hf != nullptr && hf->is_object()) {
      const std::string primary = hf->member_str("repo");
      if (!primary.empty())
        c.repos.push_back(primary);
      if (const auto* repos = hf->find("repos");
          repos != nullptr && repos->is_array()) {
        for (const auto& v : repos->items()) {
          if (v.is_string())
            c.repos.push_back(v.str());
        }
      }
    }
    if (const auto* match = m.find("match");
        match != nullptr && match->is_object()) {
      if (const auto* pats = match->find("filename_patterns");
          pats != nullptr && pats->is_array()) {
        for (const auto& v : pats->items()) {
          if (v.is_string())
            c.filename_patterns.push_back(ToLower(v.str()));
        }
      }
    }
    if (const auto* qf = m.find("quant_formats");
        qf != nullptr && qf->is_object()) {
      collect_tokens(qf->find("dense_attention"), &c.quant_tokens_declared);
      collect_tokens(qf->find("routed_experts"), &c.quant_tokens_declared);
      if (const auto* rec = qf->find("recommended");
          rec != nullptr && rec->is_string()) {
        c.quant_tokens_declared.insert(NormalizeQuantToken(rec->str()));
      }
    }
    collect_tokens(m.find("certified_quants"), &c.quant_tokens_certified);
    if (const auto* spec = m.find("speculative");
        spec != nullptr && spec->is_array()) {
      for (const auto& v : spec->items()) {
        if (v.is_string())
          c.speculative_kinds.insert(ToLower(v.str()));
      }
    }
    out.push_back(std::move(c));
  }
  return out;
}

void QueryDiskSpace(const fs::path& dir, std::uint64_t* out_free,
                    std::uint64_t* out_total) {
  std::error_code ec;
  fs::path probe = dir;
  if (!fs::exists(probe, ec) && probe.has_parent_path()) {
    probe = probe.parent_path();
  }
  const auto sp = fs::space(probe, ec);
  if (!ec) {
    *out_free = static_cast<std::uint64_t>(sp.available);
    *out_total = static_cast<std::uint64_t>(sp.capacity);
  } else {
    *out_free = 0;
    *out_total = 0;
  }
}

std::size_t CurlWriteCallback(void* ptr, std::size_t size, std::size_t nmemb,
                              void* userdata) {
  const std::size_t total = size * nmemb;
  auto* out = static_cast<std::string*>(userdata);
  out->append(static_cast<const char*>(ptr), total);
  return total;
}

bool HttpGet(const std::string& url,
             const std::vector<std::string>& extra_headers, long timeout_sec,
             long* out_http_status, std::string* out_body,
             std::string* out_err) {
  static std::once_flag s_curl_init;
  std::call_once(s_curl_init, []() { curl_global_init(CURL_GLOBAL_DEFAULT); });

  CURL* curl = curl_easy_init();
  if (curl == nullptr) {
    if (out_err != nullptr)
      *out_err = "curl_easy_init failed";
    return false;
  }

  std::string buf;
  struct curl_slist* headers = nullptr;
  headers = curl_slist_append(headers, "User-Agent: mbufo-admin/1.0");
  headers = curl_slist_append(headers, "Accept: application/json");
  for (const auto& h : extra_headers) {
    headers = curl_slist_append(headers, h.c_str());
  }

  curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
  curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
  curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 5L);
  curl_easy_setopt(curl, CURLOPT_TIMEOUT, timeout_sec);
  curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 10L);
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, CurlWriteCallback);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &buf);

  const CURLcode rc = curl_easy_perform(curl);
  long http_code = 0;
  curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);
  curl_slist_free_all(headers);
  curl_easy_cleanup(curl);

  if (out_http_status != nullptr)
    *out_http_status = http_code;
  if (rc != CURLE_OK) {
    if (out_err != nullptr)
      *out_err = curl_easy_strerror(rc);
    return false;
  }
  if (out_body != nullptr)
    *out_body = std::move(buf);
  return true;
}

// Accept a pasted HuggingFace repo hyperlink as readily as org/model:
// strip the host prefix and any trailing path (/tree/main, ?query, ...).
std::string NormalizeRepoSlug(std::string_view raw) {
  std::string s(raw);
  for (const char* prefix :
       {"https://huggingface.co/", "http://huggingface.co/",
        "https://hf.co/", "http://hf.co/", "huggingface.co/"}) {
    if (s.rfind(prefix, 0) == 0) {
      s.erase(0, std::string(prefix).size());
      break;
    }
  }
  const auto cut = s.find_first_of("?#");
  if (cut != std::string::npos)
    s.erase(cut);
  while (!s.empty() && s.back() == '/')
    s.pop_back();
  const auto first = s.find('/');
  if (first != std::string::npos) {
    const auto second = s.find('/', first + 1);
    if (second != std::string::npos)
      s.erase(second);
  }
  return s;
}

bool IsValidRepoSlug(std::string_view repo) {
  const auto slash = repo.find('/');
  if (slash == std::string_view::npos || slash == 0 ||
      slash + 1 >= repo.size()) {
    return false;
  }
  if (repo.find('/', slash + 1) != std::string_view::npos)
    return false;
  if (repo.find("..") != std::string_view::npos)
    return false;
  for (char c : repo) {
    const bool ok = std::isalnum(static_cast<unsigned char>(c)) || c == '/' ||
                    c == '.' || c == '_' || c == '-';
    if (!ok)
      return false;
  }
  return true;
}

bool SanitizeSubdir(std::string_view raw, std::string* out) {
  std::string s(raw);
  while (!s.empty() && (s.front() == '/' || s.front() == ' '))
    s.erase(0, 1);
  while (!s.empty() && (s.back() == '/' || s.back() == ' '))
    s.pop_back();
  if (s.empty() || s.find("..") != std::string::npos ||
      s.find('\\') != std::string::npos) {
    return false;
  }
  for (char& c : s) {
    const bool ok = std::isalnum(static_cast<unsigned char>(c)) || c == '.' ||
                    c == '_' || c == '-' || c == '/';
    if (!ok)
      c = '-';
  }
  *out = std::move(s);
  return true;
}

bool IsValidRepoFilePath(std::string_view fp) {
  if (fp.empty() || fp.front() == '/' || fp.find("..") != std::string::npos ||
      fp.find('\\') != std::string::npos) {
    return false;
  }
  return true;
}

#if defined(_WIN32)
// MSVC's <sys/types.h> has no pid_t (MinGW provides it). DWORD process ids
// fit int for every use here (job table keys, -1 = none).
using pid_t = int;
// Handles for spawned download children, keyed by pid (Windows has no
// waitpid; the job table stores only the pid). Guarded by g_dl_mutex at
// every use site below (spawn stores before the job is published).
std::unordered_map<long, HANDLE>& JobHandles() {
  static std::unordered_map<long, HANDLE> handles;
  return handles;
}
HANDLE JobHandleFor(long pid) {
  const auto it = JobHandles().find(pid);
  return it != JobHandles().end() ? it->second : nullptr;
}
void JobCloseHandle(long pid) {
  const auto it = JobHandles().find(pid);
  if (it != JobHandles().end()) {
    CloseHandle(it->second);
    JobHandles().erase(it);
  }
}
void WinTerminateJobPid(long pid) {
  HANDLE proc = JobHandleFor(pid);
  bool opened = false;
  if (proc == nullptr) {
    proc = OpenProcess(PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION,
                       FALSE, static_cast<DWORD>(pid));
    opened = proc != nullptr;
  }
  if (proc != nullptr) {
    if (WaitForSingleObject(proc, 0) != WAIT_OBJECT_0) {
      (void)TerminateProcess(proc, 1);
    }
    if (opened) {
      CloseHandle(proc);
    }
  }
}
std::wstring WinQuoteJobArg(const std::string& argument) {
  // Narrow args in this codebase are ANSI-codepage strings (e.g.
  // fs::path::string()); convert properly instead of casting bytes
  // to wchar_t, which mangles non-ASCII paths (e.g. a CJK username
  // in C:\Users\<name>\...) into a nonexistent path.
  std::wstring wide;
  if (!argument.empty()) {
    const int n =
        MultiByteToWideChar(CP_ACP, 0, argument.c_str(), -1, nullptr, 0);
    if (n > 0) {
      wide.resize(static_cast<std::size_t>(n - 1));
      MultiByteToWideChar(CP_ACP, 0, argument.c_str(), -1, wide.data(), n);
    }
  }
  std::wstring quoted = L"\"";
  std::size_t backslashes = 0;
  for (const wchar_t ch : wide) {
    if (ch == L'\\') {
      ++backslashes;
      continue;
    }
    if (ch == L'"') {
      quoted.append(backslashes * 2 + 1, L'\\');
      quoted.push_back(L'"');
    } else {
      quoted.append(backslashes, L'\\');
      quoted.push_back(ch);
    }
    backslashes = 0;
  }
  quoted.append(backslashes * 2, L'\\');
  quoted.push_back(L'"');
  return quoted;
}
#endif  // _WIN32 job helpers

void CloseInheritedFdsAndExec(const std::vector<std::string>& args,
                              const std::string& log_path,
                              const std::string& extra_hf_token, pid_t* out_pid,
                              std::string* error) {
  std::error_code ec;
  fs::create_directories(fs::path(log_path).parent_path(), ec);
#if defined(_WIN32)
  SECURITY_ATTRIBUTES inherit_sa{};
  inherit_sa.nLength = sizeof(inherit_sa);
  inherit_sa.bInheritHandle = TRUE;
  HANDLE log_handle =
      CreateFileW(fs::path(log_path).wstring().c_str(), FILE_APPEND_DATA,
                  FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit_sa, OPEN_ALWAYS,
                  FILE_ATTRIBUTE_NORMAL, nullptr);
  if (log_handle == INVALID_HANDLE_VALUE) {
    if (error != nullptr) {
      *error = "cannot open log " + log_path + ": windows error " +
               std::to_string(GetLastError());
    }
    *out_pid = -1;
    return;
  }
  HANDLE null_input =
      CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                  &inherit_sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  std::wstring command_line;
  for (std::size_t i = 0; i < args.size(); ++i) {
    if (i != 0) command_line.push_back(L' ');
    command_line += WinQuoteJobArg(args[i]);
  }
  std::vector<wchar_t> env_block;
  wchar_t* env_ptr = nullptr;
  if (!extra_hf_token.empty()) {
    std::vector<std::wstring> entries;
    if (LPWCH raw = GetEnvironmentStringsW()) {
      for (const wchar_t* p = raw; *p != L'\0'; p += wcslen(p) + 1) {
        entries.emplace_back(p);
      }
      FreeEnvironmentStringsW(raw);
    }
    const std::wstring needle = L"HF_TOKEN=";
    const std::wstring value(extra_hf_token.begin(), extra_hf_token.end());
    bool replaced = false;
    for (std::wstring& entry : entries) {
      if (entry.size() >= needle.size() &&
          _wcsnicmp(entry.c_str(), needle.c_str(), needle.size()) == 0) {
        entry = needle + value;
        replaced = true;
        break;
      }
    }
    if (!replaced) {
      entries.push_back(needle + value);
    }
    for (const std::wstring& entry : entries) {
      env_block.insert(env_block.end(), entry.begin(), entry.end());
      env_block.push_back(L'\0');
    }
    env_block.push_back(L'\0');
    env_ptr = env_block.data();
  }
  STARTUPINFOW startup{};
  startup.cb = sizeof(startup);
  startup.dwFlags = STARTF_USESTDHANDLES;
  startup.hStdInput = null_input != INVALID_HANDLE_VALUE
                            ? null_input
                            : GetStdHandle(STD_INPUT_HANDLE);
  startup.hStdOutput = log_handle;
  startup.hStdError = log_handle;
  PROCESS_INFORMATION info{};
  const BOOL spawned = CreateProcessW(
      nullptr, command_line.data(), nullptr, nullptr, TRUE,
      CREATE_NEW_PROCESS_GROUP, env_ptr, nullptr, &startup, &info);
  const DWORD spawn_error = GetLastError();
  CloseHandle(log_handle);
  if (null_input != INVALID_HANDLE_VALUE) {
    CloseHandle(null_input);
  }
  if (!spawned) {
    if (error != nullptr) {
      *error = "fork failed: windows error " + std::to_string(spawn_error);
    }
    *out_pid = -1;
    return;
  }
  *out_pid = static_cast<pid_t>(info.dwProcessId);
  JobHandles()[static_cast<long>(*out_pid)] = info.hProcess;
  CloseHandle(info.hThread);
  return;
#else
  const int log_fd =
      ::open(log_path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
  if (log_fd < 0) {
    if (error != nullptr) {
      *error = "cannot open log " + log_path + ": " + std::strerror(errno);
    }
    *out_pid = -1;
    return;
  }

  std::vector<std::string> args_copy = args;
  std::vector<char*> argv;
  argv.reserve(args_copy.size() + 1);
  for (auto& a : args_copy)
    argv.push_back(a.data());
  argv.push_back(nullptr);

  long max_fd = ::sysconf(_SC_OPEN_MAX);
  if (max_fd < 256 || max_fd > 65536)
    max_fd = 4096;

  const pid_t child = ::fork();
  if (child < 0) {
    const int e = errno;
    ::close(log_fd);
    if (error != nullptr) {
      *error = std::string("fork failed: ") + std::strerror(e);
    }
    *out_pid = -1;
    return;
  }
  if (child == 0) {
    ::setsid();
    ::signal(SIGPIPE, SIG_DFL);
    ::signal(SIGTERM, SIG_DFL);
    if (::dup2(log_fd, STDOUT_FILENO) < 0)
      ::_exit(127);
    if (::dup2(log_fd, STDERR_FILENO) < 0)
      ::_exit(127);
    for (int fd = 3; fd < static_cast<int>(max_fd); ++fd) {
      if (fd != log_fd)
        ::close(fd);
    }
    if (log_fd >= 3)
      ::close(log_fd);
    const int dev_null = ::open("/dev/null", O_RDONLY);
    if (dev_null >= 0) {
      if (dev_null != STDIN_FILENO) {
        ::dup2(dev_null, STDIN_FILENO);
        ::close(dev_null);
      }
    }
    if (!extra_hf_token.empty()) {
      ::setenv("HF_TOKEN", extra_hf_token.c_str(), 1);
    }
    ::execvp(argv[0], argv.data());
    ::_exit(127);
  }
  ::close(log_fd);
  *out_pid = child;
#endif
}

// ---- Quantization & shard grouping for Option B HF Browser ----

struct ParsedGgufInfo {
  std::string quant;
  std::string role;  // "main", "mmproj", "draft", "imatrix"
  std::string kind;  // draft subkind: "mtp", "dflash2", "dspark", "draft"
  std::string group_key;
  int shard_idx{1};
  int shard_total{1};
};

std::string DetectQuantFromFilename(const std::string& path_str) {
  static const std::regex kQuantRe(
      "(ROCmFP4-FAST|ROCmFP4|Q4_0_ROCMFP4_FAST|ROCmFP3|MXFP4|BF16|F16|F32|"
      "UD-Q8_K_XL|UD-Q6_K_XL|UD-Q5_K_XL|UD-Q4_K_XL|UD-Q3_K_XL|UD-Q2_K_XL|"
      "UD-IQ4_XS|UD-IQ4_NL|UD-IQ3_XXS|UD-IQ3_S|UD-IQ3_M|UD-IQ2_XXS|UD-IQ2_XS|"
      "UD-IQ2_S|UD-IQ2_M|UD-IQ1_M|UD-IQ1_S|"
      "IQ4_NL|IQ4_XS|IQ3_S|IQ3_XS|IQ3_M|IQ3_XXS|IQ2_XXS|IQ2_XS|IQ2_S|IQ2_M|"
      "IQ1_S|IQ1_M|Q8_0|Q6_K_L|Q6_K|Q5_K_M|Q5_K_S|Q5_K_L|Q5_K|Q5_0|Q5_1|"
      "Q4_K_M|Q4_K_S|Q4_K_L|Q4_K|Q4_0|Q4_1|Q3_K_L|Q3_K_M|Q3_K_S|Q2_K_L|Q2_K|"
      "v2q8k|W8A8|W4A16)",
      std::regex::icase);

  // Check basename first, then parent directory name
  const fs::path p(path_str);
  const std::string base = p.filename().string();
  std::smatch m;
  // FP4 family tokens are definitive when present (e.g. kingjones777's
  // "Q4_0-ROCmFP4-STRIX_LEAN" main model is GGML type ROCmFP4, not Q4_0,
  // and leftmost-match would otherwise return Q4_0).
  static const std::regex kFp4Re("(ROCmFP4-FAST|ROCmFP4|MXFP4|ROCmFP3)",
                                 std::regex::icase);
  if (std::regex_search(base, m, kFp4Re)) {
    return m.str(1);
  }
  if (std::regex_search(base, m, kQuantRe)) {
    return m.str(1);
  }
  const std::string parent = p.parent_path().filename().string();
  if (!parent.empty() && std::regex_search(parent, m, kQuantRe)) {
    return m.str(1);
  }
  return "GGUF";
}

ParsedGgufInfo ParseGgufPath(const std::string& rel_path) {
  ParsedGgufInfo info;
  const std::string lower = ToLower(rel_path);
  info.quant = DetectQuantFromFilename(rel_path);
  if (lower.find("mmproj") != std::string::npos) {
    info.role = "mmproj";
  } else if (lower.find("dflash") != std::string::npos) {
    info.role = "draft";
    info.kind = "dflash2";
  } else if (lower.find("dspark") != std::string::npos) {
    info.role = "draft";
    info.kind = "dspark";
  } else if (lower.find("mtp") != std::string::npos) {
    // Covers mtp-* filenames and files under an MTP/ folder.
    info.role = "draft";
    info.kind = "mtp";
  } else if (lower.find("draft") != std::string::npos) {
    info.role = "draft";
    info.kind = "draft";
  } else if (lower.find("overlay") != std::string::npos) {
    // Shared-experts overlay sidecar (kingjones777 STRIX_LEAN): loaded
    // alongside its main model, never a standalone model.
    info.role = "overlay";
  } else if (lower.find("imatrix") != std::string::npos &&
             info.quant == "GGUF") {
    // A quant-bearing file that merely mentions imatrix in its name
    // (e.g. kingjones777's "...-ROCmFP4-STRIX_LEAN-imatrix-...gguf"
    // main model) is a main model, not an imatrix data file.
    info.role = "imatrix";
  } else {
    info.role = "main";
  }

  static const std::regex kShardRe("^(.*)-([0-9]{5})-of-([0-9]{5})\\.gguf$",
                                   std::regex::icase);
  std::smatch sm;
  if (std::regex_match(rel_path, sm, kShardRe)) {
    info.group_key = sm.str(1) + ".gguf";
    info.shard_idx = std::atoi(sm.str(2).c_str());
    info.shard_total = std::atoi(sm.str(3).c_str());
  } else {
    info.group_key = rel_path;
    info.shard_idx = 1;
    info.shard_total = 1;
  }
  return info;
}

bool AllFilesExistUnder(const fs::path& dir,
                        const std::vector<std::string>& files) {
  if (files.empty())
    return false;
  std::error_code ec;
  if (!fs::exists(dir, ec))
    return false;
  for (const auto& f : files) {
    if (!fs::exists(dir / f, ec) &&
        !fs::exists(dir / fs::path(f).filename(), ec)) {
      return false;
    }
  }
  return true;
}

// ---- Background Download Job Registry ----

struct DownloadWorkerState {
  std::atomic<bool> cancel{false};
  std::atomic<bool> done{false};
  bool cancelled{false};
  int exit_code{0};
  std::string error;
};

struct DownloadJob {
  std::string id;
  std::string repo;
  std::string target_subdir;
  std::string target_dir;
  std::string log_path;
  std::vector<std::string> files;
  bool full_repo{false};
  std::uint64_t expected_bytes{0};
  std::uint64_t started_epoch{0};
  std::uint64_t finished_epoch{0};
  std::string status{"running"};  // running, completed, failed, cancelled
  int exit_code{0};
  std::string error;
  std::thread worker;
  std::shared_ptr<DownloadWorkerState> worker_state;
};

std::mutex g_dl_mutex;
std::vector<DownloadJob> g_dl_jobs;
std::uint64_t g_dl_seq = 0;

std::uint64_t SumDirectoryBytes(const fs::path& dir) {
  std::error_code ec;
  if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec))
    return 0;
  std::uint64_t total = 0;
  fs::recursive_directory_iterator it(
      dir, fs::directory_options::skip_permission_denied, ec);
  fs::recursive_directory_iterator end;
  for (; !ec && it != end; it.increment(ec)) {
    std::error_code fec;
    if (!it->is_regular_file(fec))
      continue;
    const std::string fname = it->path().filename().string();
    // Skip lock/metadata tiny files if desired, count weights + .incomplete
    // blobs
    if (fname.size() >= 5 && fname.substr(fname.size() - 5) == ".lock")
      continue;
    const auto sz = it->file_size(fec);
    if (!fec)
      total += static_cast<std::uint64_t>(sz);
  }
  return total;
}

// ---- Built-in HF downloader (no external `hf` CLI required) ----
// One worker thread per job downloads the resolved file list with
// libcurl straight into the target directory. Same code path on
// Windows and Linux; cancellation is cooperative via the write
// callback aborting the transfer.
std::string UrlEncodeRepoPath(std::string_view path) {
  static const char* hex = "0123456789ABCDEF";
  std::string out;
  for (const unsigned char ch : path) {
    const bool keep = (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
                      (ch >= '0' && ch <= '9') || ch == '-' || ch == '.' ||
                      ch == '_' || ch == '~' || ch == '/';
    if (keep) {
      out.push_back(static_cast<char>(ch));
    } else {
      out.push_back('%');
      out.push_back(hex[(ch >> 4) & 0xF]);
      out.push_back(hex[ch & 0xF]);
    }
  }
  return out;
}

struct DownloadWriteCtx {
  FILE* fp{nullptr};
  const std::atomic<bool>* cancel{nullptr};
};

std::size_t DownloadWriteCb(void* ptr, std::size_t size, std::size_t nmemb,
                            void* userdata) {
  const auto* ctx = static_cast<const DownloadWriteCtx*>(userdata);
  if (ctx->cancel != nullptr && ctx->cancel->load(std::memory_order_acquire))
    return 0;  // aborts the transfer with CURLE_WRITE_ERROR
  return std::fwrite(ptr, size, nmemb, ctx->fp);
}

void DownloadWorkerMain(std::shared_ptr<DownloadWorkerState> state,
                        std::string repo, std::vector<std::string> files,
                        bool full_repo, fs::path target_dir,
                        std::string hf_token, fs::path log_path) {
  const auto finish = [&state](bool cancelled, int code, std::string error) {
    state->cancelled = cancelled;
    state->exit_code = code;
    state->error = std::move(error);
    state->done.store(true, std::memory_order_release);
  };
  std::ofstream log(log_path, std::ios::app);
  const auto logline = [&log](const std::string& s) {
    if (log) {
      log << s << "\n";
      log.flush();
    }
  };
  static std::once_flag curl_once;
  std::call_once(curl_once, []() { curl_global_init(CURL_GLOBAL_DEFAULT); });

  std::map<std::string, std::uint64_t> sizes;
  std::vector<std::string> tree_paths;
  {
    std::vector<std::string> hdrs;
    if (!hf_token.empty())
      hdrs.push_back("Authorization: Bearer " + hf_token);
    long code = 0;
    std::string body, err;
    const std::string url = "https://huggingface.co/api/models/" + repo +
                            "/tree/main?recursive=true";
    const bool ok = HttpGet(url, hdrs, 30, &code, &body, &err) && code == 200;
    if (!ok) {
      if (full_repo) {
        const std::string msg = "failed to list repo files (HTTP " +
                                std::to_string(code) +
                                (err.empty() ? "" : ": " + err) + ")";
        logline("[failed] " + msg);
        finish(false, 1, msg);
        return;
      }
      logline("warning: repo tree listing failed (HTTP " +
              std::to_string(code) + "), downloading requested files");
    } else {
      try {
        const auto tree = json::parse(body);
        if (tree.is_array()) {
          for (const auto& item : tree.items()) {
            if (!item.is_object() || item.member_str("type") != "file")
              continue;
            const std::string p = item.member_str("path");
            if (p.empty())
              continue;
            std::uint64_t sz = 0;
            if (const auto* lfs = item.find("lfs");
                lfs != nullptr && lfs->is_object()) {
              if (const auto* lsz = lfs->find("size");
                  lsz != nullptr && lsz->is_number())
                sz = static_cast<std::uint64_t>(lsz->as_double(0.0));
            }
            if (sz == 0) {
              if (const auto* rsz = item.find("size");
                  rsz != nullptr && rsz->is_number())
                sz = static_cast<std::uint64_t>(rsz->as_double(0.0));
            }
            sizes[p] = sz;
            tree_paths.push_back(p);
          }
        }
      } catch (const std::exception& e) {
        logline(std::string("warning: failed to parse repo tree: ") + e.what());
      }
    }
  }

  std::vector<std::string> todo;
  if (full_repo) {
    for (const auto& p : tree_paths) {
      const std::string low = ToLower(p);
      const auto has_suffix = [&low](const char* suf) {
        const std::string s(suf);
        return low.size() >= s.size() &&
               low.compare(low.size() - s.size(), s.size(), s) == 0;
      };
      if (has_suffix(".png") || has_suffix(".jpg") || has_suffix(".jpeg") ||
          has_suffix(".webp") || has_suffix(".mp4") || has_suffix(".gif"))
        continue;
      todo.push_back(p);
    }
  } else {
    todo = files;
  }
  logline("[start] repo=" + repo + " files=" + std::to_string(todo.size()) +
          " dir=" + target_dir.string());

  for (const auto& rel : todo) {
    if (state->cancel.load(std::memory_order_acquire)) {
      logline("[cancelled] at " + rel);
      finish(true, 130, "");
      return;
    }
    if (!IsValidRepoFilePath(rel)) {
      logline("[skip-invalid] " + rel);
      continue;
    }
    const fs::path dest = target_dir / fs::path(rel);
    const auto size_it = sizes.find(rel);
    const bool have_size = size_it != sizes.end() && size_it->second > 0;
    if (have_size) {
      std::error_code ec;
      const auto existing = fs::file_size(dest, ec);
      if (!ec && existing == size_it->second) {
        logline("[skip-existing] " + rel);
        continue;
      }
    }
    if (dest.has_parent_path()) {
      std::error_code ec;
      fs::create_directories(dest.parent_path(), ec);
    }
    FILE* fp = std::fopen(dest.string().c_str(), "wb");
    if (fp == nullptr) {
      const std::string msg = "cannot create file: " + rel;
      logline("[failed] " + msg);
      finish(false, 1, msg);
      return;
    }
    const std::string url = "https://huggingface.co/" + repo +
                            "/resolve/main/" + UrlEncodeRepoPath(rel);
    DownloadWriteCtx ctx{fp, &state->cancel};
    struct curl_slist* chdrs = nullptr;
    chdrs = curl_slist_append(chdrs, "User-Agent: mbufo-downloader/1.0");
    if (!hf_token.empty())
      chdrs =
          curl_slist_append(chdrs, ("Authorization: Bearer " + hf_token).c_str());
    CURL* c = curl_easy_init();
    CURLcode rc = CURLE_FAILED_INIT;
    if (c != nullptr) {
      curl_easy_setopt(c, CURLOPT_URL, url.c_str());
      curl_easy_setopt(c, CURLOPT_HTTPHEADER, chdrs);
      curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
      curl_easy_setopt(c, CURLOPT_MAXREDIRS, 10L);
      curl_easy_setopt(c, CURLOPT_FAILONERROR, 1L);
      curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, &DownloadWriteCb);
      curl_easy_setopt(c, CURLOPT_WRITEDATA, &ctx);
      curl_easy_setopt(c, CURLOPT_LOW_SPEED_LIMIT, 1024L);
      curl_easy_setopt(c, CURLOPT_LOW_SPEED_TIME, 120L);
      rc = curl_easy_perform(c);
      curl_easy_cleanup(c);
    }
    curl_slist_free_all(chdrs);
    std::fclose(fp);
    if (state->cancel.load(std::memory_order_acquire)) {
      std::error_code ec;
      fs::remove(dest, ec);
      logline("[cancelled] during " + rel);
      finish(true, 130, "");
      return;
    }
    if (rc != CURLE_OK) {
      const std::string msg =
          "curl error downloading " + rel + ": " + curl_easy_strerror(rc);
      logline("[failed] " + msg);
      finish(false, 1, msg);
      return;
    }
    if (have_size) {
      std::error_code ec;
      const auto got = fs::file_size(dest, ec);
      if (!ec && got != size_it->second) {
        const std::string msg = "size mismatch for " + rel + ": got " +
                                std::to_string(got) + " expected " +
                                std::to_string(size_it->second);
        logline("[failed] " + msg);
        finish(false, 1, msg);
        return;
      }
    }
    logline("[done] " + rel);
  }
  logline("[complete] " + std::to_string(todo.size()) + " file(s)");
  // The slow first conversion of an NPU model belongs to the download, not to
  // the first load.
  logline("[prepare] converting weights for the NPU where needed");
  if (const std::string line =
          GlobalSidecarManager().PrepareModel(target_dir.string());
      !line.empty())
    logline("[prepare] " + line);
  finish(false, 0, "");
}

void ReapDownloadJobsLocked() {
  for (auto& job : g_dl_jobs) {
    if (job.status != "running" || !job.worker_state)
      continue;
    if (!job.worker_state->done.load(std::memory_order_acquire))
      continue;
    if (job.worker.joinable())
      job.worker.join();
    job.finished_epoch = NowEpochSec();
    job.exit_code = job.worker_state->exit_code;
    job.error = job.worker_state->error;
    job.status = job.worker_state->cancelled
                     ? "cancelled"
                     : (job.exit_code == 0 ? "completed" : "failed");
    job.worker_state.reset();
  }
}

// ---- Version Check Cache ----

struct UpdateCheckCache {
  std::mutex mu;
  std::uint64_t fetched_epoch{0};
  std::string remote_sha;
  std::string remote_short;
  std::string remote_tag;
  std::string check_error;
};

UpdateCheckCache g_upd_cache;

struct SemverTag {
  int major{0};
  int minor{0};
  int patch{0};
  bool mbufo_prefixed{false};
  bool valid{false};
};

SemverTag ParseSemverTag(std::string_view tag) {
  SemverTag res;
  if (tag.rfind("mbufo-v", 0) == 0) {
    res.mbufo_prefixed = true;
    tag.remove_prefix(7);
  } else if (!tag.empty() && tag.front() == 'v') {
    tag.remove_prefix(1);
  } else {
    return {};
  }
  auto parse_num = [&](std::string_view sv, int* out) -> bool {
    if (sv.empty())
      return false;
    long v = 0;
    for (char c : sv) {
      if (!std::isdigit(static_cast<unsigned char>(c)))
        return false;
      v = v * 10 + (c - '0');
      if (v > 999999)
        return false;
    }
    *out = static_cast<int>(v);
    return true;
  };
  const std::size_t d1 = tag.find('.');
  if (d1 == std::string_view::npos)
    return {};
  const std::size_t d2 = tag.find('.', d1 + 1);
  if (d2 == std::string_view::npos)
    return {};
  std::string_view tail = tag.substr(d2 + 1);
  if (const auto dash = tail.find('-'); dash != std::string_view::npos) {
    tail = tail.substr(0, dash);
  }
  if (!parse_num(tag.substr(0, d1), &res.major) ||
      !parse_num(tag.substr(d1 + 1, d2 - d1 - 1), &res.minor) ||
      !parse_num(tail, &res.patch)) {
    return {};
  }
  res.valid = true;
  return res;
}

bool SemverGreater(const SemverTag& a, const SemverTag& b) {
  return std::tie(a.major, a.minor, a.patch) >
         std::tie(b.major, b.minor, b.patch);
}

std::string RandomHex(std::size_t num_bytes) {
  std::vector<std::uint8_t> buf(num_bytes, 0);
  std::ifstream urand("/dev/urandom", std::ios::binary);
  if (urand) {
    urand.read(reinterpret_cast<char*>(buf.data()),
               static_cast<std::streamsize>(buf.size()));
  }
  if (!urand || urand.gcount() < static_cast<std::streamsize>(buf.size())) {
    const std::uint64_t seed =
        NowEpochSec() ^ static_cast<std::uint64_t>(::getpid());
    for (std::size_t i = 0; i < buf.size(); ++i) {
      buf[i] = static_cast<std::uint8_t>((seed >> ((i % 8) * 8)) ^ (i * 37U));
    }
  }
  constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(buf.size() * 2);
  for (std::uint8_t b : buf) {
    out.push_back(kHex[b >> 4]);
    out.push_back(kHex[b & 15]);
  }
  return out;
}

std::string HashSecret(std::string_view salt, std::string_view secret) {
  const std::string material = std::string(salt) + ":" + std::string(secret);
  return crypto::Sha256Hex(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(material.data()), material.size()));
}

std::string ComputeWebSessionToken(const ServerConfig& cfg) {
  if (cfg.web_password_hash.empty())
    return {};
  return HashSecret(cfg.web_password_salt + ":session", cfg.web_password_hash);
}

std::string TrimOws(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t' ||
                        s.front() == '\r' || s.front() == '\n')) {
    s.remove_prefix(1);
  }
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' ||
                        s.back() == '\r' || s.back() == '\n')) {
    s.remove_suffix(1);
  }
  return std::string(s);
}

std::string ExtractCookie(std::string_view cookie_hdr, std::string_view key) {
  while (!cookie_hdr.empty()) {
    const std::size_t semi = cookie_hdr.find(';');
    const std::string_view part = semi == std::string_view::npos
                                      ? cookie_hdr
                                      : cookie_hdr.substr(0, semi);
    const std::size_t eq = part.find('=');
    if (eq != std::string_view::npos) {
      if (TrimOws(part.substr(0, eq)) == key) {
        return TrimOws(part.substr(eq + 1));
      }
    }
    if (semi == std::string_view::npos)
      break;
    cookie_hdr.remove_prefix(semi + 1);
  }
  return {};
}

std::string ExtractBearerToken(std::string_view auth_hdr) {
  const std::string trimmed = TrimOws(auth_hdr);
  const std::size_t sp = trimmed.find(' ');
  if (sp == std::string::npos)
    return {};
  if (ToLower(trimmed.substr(0, sp)) != "bearer")
    return {};
  return TrimOws(trimmed.substr(sp + 1));
}

bool WritePrivateFileAtomic(const fs::path& p, const std::string& content,
                            std::string* error = nullptr) {
  std::error_code ec;
  if (p.has_parent_path()) {
    fs::create_directories(p.parent_path(), ec);
    if (ec) {
      if (error != nullptr)
        *error = "mkdir failed: " + ec.message();
      return false;
    }
  }
#if defined(_WIN32)
  const fs::path tmp = p.string() + ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
      if (error != nullptr)
        *error = "cannot open temp file: " + tmp.string();
      return false;
    }
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    out.flush();
    if (!out) {
      out.close();
      fs::remove(tmp, ec);
      if (error != nullptr)
        *error = "write failed: " + tmp.string();
      return false;
    }
    out.close();
    // Best-effort durability flush (the POSIX path fsyncs before rename).
    HANDLE h = CreateFileW(tmp.wstring().c_str(), GENERIC_WRITE,
                           FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
      FlushFileBuffers(h);
      CloseHandle(h);
    }
  }
  fs::rename(tmp, p, ec);
  if (ec) {
    fs::remove(tmp, ec);
    if (error != nullptr)
      *error = "rename failed: " + ec.message();
    return false;
  }
  return true;
#else
  const fs::path tmp = p.string() + ".tmp";
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (fd < 0) {
    if (error != nullptr)
      *error = "cannot open temp file: " + tmp.string();
    return false;
  }
  std::size_t off = 0;
  while (off < content.size()) {
    const ssize_t w = ::write(fd, content.data() + off, content.size() - off);
    if (w <= 0) {
      ::close(fd);
      ::unlink(tmp.c_str());
      if (error != nullptr)
        *error = "write failed: " + tmp.string();
      return false;
    }
    off += static_cast<std::size_t>(w);
  }
  ::fchmod(fd, 0600);
  ::fsync(fd);
  ::close(fd);
  fs::rename(tmp, p, ec);
  if (ec) {
    ::unlink(tmp.c_str());
    if (error != nullptr)
      *error = "rename failed: " + ec.message();
    return false;
  }
  return true;
#endif
}

json::Value DefaultModelToJson(const DefaultModelConfig& d) {
  json::Value obj = json::Value::object();
  obj["configured"] = d.configured;
  obj["primary"] = d.primary;
  obj["sidecar"] = d.sidecar;
  obj["task"] = d.task;
  obj["id"] = d.id;
  json::Value aliases = json::Value::array();
  for (const auto& a : d.aliases) {
    if (!a.empty())
      aliases.push_back(a);
  }
  obj["aliases"] = std::move(aliases);
  obj["path"] = d.path;
  obj["max_context"] = static_cast<std::size_t>(d.max_context);
  obj["session_count"] = d.session_count;
  obj["kv_cache_quant"] = d.kv_cache_quant;
  obj["device"] = d.device;
  obj["npu_quant"] = d.npu_quant;
  obj["speculative"] = d.speculative;
  obj["draft_model_path"] = d.draft_model_path;
  obj["vision_model_path"] = d.vision_model_path;
  obj["enable_yarn"] = d.enable_yarn;
  obj["enable_disk_cache"] = d.enable_disk_cache;
  obj["image_dtype"] = d.image_dtype;
  obj["image_steps"] = static_cast<std::size_t>(std::max(0, d.image_steps));
  obj["image_size"] = d.image_size;
  obj["image_cpu_offload"] = d.image_cpu_offload;
  return obj;
}

json::Value StartupModelsToJson(const std::vector<DefaultModelConfig>& items) {
  json::Value arr = json::Value::array();
  for (const auto& m : items) {
    arr.push_back(DefaultModelToJson(m));
  }
  return arr;
}

void SyncStartupModels(ServerConfig* cfg) {
  if (cfg == nullptr)
    return;
  std::vector<DefaultModelConfig> clean;
  clean.reserve(cfg->startup_models.size());
  for (auto& m : cfg->startup_models) {
    if (m.id.empty())
      continue;
    if (!m.sidecar && m.path.empty())
      continue;
    m.configured = true;
    if (m.sidecar)
      m.primary = false;
    bool dup = false;
    for (const auto& prev : clean) {
      if (prev.id == m.id) {
        dup = true;
        break;
      }
    }
    if (!dup)
      clean.push_back(std::move(m));
  }

  std::size_t primary_idx = clean.size();
  for (std::size_t i = 0; i < clean.size(); ++i) {
    if (!clean[i].sidecar && clean[i].primary) {
      primary_idx = i;
      break;
    }
  }
  if (primary_idx == clean.size()) {
    for (std::size_t i = 0; i < clean.size(); ++i) {
      if (!clean[i].sidecar &&
          (clean[i].task.empty() || clean[i].task == "chat")) {
        primary_idx = i;
        break;
      }
    }
  }
  if (primary_idx == clean.size()) {
    for (std::size_t i = 0; i < clean.size(); ++i) {
      if (!clean[i].sidecar) {
        primary_idx = i;
        break;
      }
    }
  }
  for (std::size_t i = 0; i < clean.size(); ++i) {
    clean[i].primary = (i == primary_idx);
  }
  cfg->startup_models = std::move(clean);
  if (primary_idx < cfg->startup_models.size()) {
    cfg->default_model = cfg->startup_models[primary_idx];
  } else {
    cfg->default_model = DefaultModelConfig{};
  }
}

namespace {

json::Value BuildMcpJson(const ServerConfig& cfg, bool include_false_video) {
  json::Value mcp = json::Value::object();
  mcp["enabled"] = cfg.mcp_enabled;
  if (include_false_video || cfg.mcp_video_enabled)
    mcp["video_enabled"] = cfg.mcp_video_enabled;
  mcp["auth_header"] = cfg.mcp_auth_header;
  mcp["timeout_sec"] = static_cast<std::size_t>(cfg.mcp_timeout_sec);
  mcp["http_port"] = static_cast<std::size_t>(cfg.mcp_http_port);
  mcp["organs"] =
      cfg.mcp_organs.is_object() ? cfg.mcp_organs : json::Value::object();
  return mcp;
}

std::string ReadMcpSchemaJsonText(const fs::path& cfg_path) {
  std::vector<fs::path> candidates;
  if (const char* e = std::getenv("MBUFO_MCP_SCHEMA_FILE");
      e != nullptr && *e != '\0') {
    candidates.emplace_back(e);
  }
  if (!cfg_path.empty()) {
    candidates.push_back(cfg_path.parent_path() / "params.schema.json");
  }
  const fs::path repo_dir = ResolveRepoDir();
  candidates.push_back(repo_dir / "tools/mbufo-mcp/params.schema.json");
  candidates.push_back(repo_dir / "../mbufo-mcp/params.schema.json");
  candidates.push_back(repo_dir / "params.schema.json");
  candidates.push_back(fs::current_path() / "../mbufo-mcp/params.schema.json");
  candidates.push_back(fs::current_path() / "params.schema.json");
  candidates.push_back(ResolveCacheRoot() / "params.schema.json");

  for (const auto& cand : candidates) {
    if (cand.empty())
      continue;
    std::string content = ReadWholeFile(cand);
    if (content.empty())
      continue;
    try {
      const auto parsed = json::parse(content);
      if (parsed.is_object() && parsed.find("capabilities") != nullptr &&
          parsed.find("capabilities")->is_object()) {
        return content;
      }
    } catch (...) {
    }
  }
  return {};
}

bool ValidateCardParamsAgainstSchema(const std::string& cap,
                                     const json::Value& card_params,
                                     const json::Value& schema_defs,
                                     json::Value* out_clean,
                                     std::string* error) {
  if (!card_params.is_object()) {
    if (error != nullptr)
      *error = "mcp.organs." + cap + " entries must be objects";
    return false;
  }
  json::Value clean = json::Value::object();
  for (const auto& [key, val] : card_params.members()) {
    if (val.is_null())
      continue;
    const json::Value* pdef = nullptr;
    for (const auto& item : schema_defs.items()) {
      if (item.is_object() && item.member_str("key") == key) {
        pdef = &item;
        break;
      }
    }
    if (pdef == nullptr) {
      if (error != nullptr)
        *error = "unknown param '" + key + "' for capability '" + cap + "'";
      return false;
    }
    const std::string kind = pdef->member_str("kind");
    if (kind == "bool") {
      if (!val.is_bool()) {
        if (error != nullptr)
          *error = "'" + key + "' must be true/false";
        return false;
      }
      clean[key] = val.as_bool(false);
    } else if (kind == "int") {
      if (!val.is_number()) {
        if (error != nullptr)
          *error = "'" + key + "' must be an integer";
        return false;
      }
      const double d = val.as_double(0.0);
      if (!std::isfinite(d) || std::floor(d) != d) {
        if (error != nullptr)
          *error = "'" + key + "' must be an integer";
        return false;
      }
      if (const auto* mn = pdef->find("min");
          mn != nullptr && mn->is_number() && d < mn->as_double(0.0)) {
        if (error != nullptr)
          *error = "'" + key + "' must be >= " + std::to_string(mn->as_double(0.0));
        return false;
      }
      if (const auto* mx = pdef->find("max");
          mx != nullptr && mx->is_number() && d > mx->as_double(0.0)) {
        if (error != nullptr)
          *error = "'" + key + "' must be <= " + std::to_string(mx->as_double(0.0));
        return false;
      }
      clean[key] = static_cast<long long>(d);
    } else if (kind == "float") {
      if (!val.is_number()) {
        if (error != nullptr)
          *error = "'" + key + "' must be a number";
        return false;
      }
      const double d = val.as_double(0.0);
      if (!std::isfinite(d)) {
        if (error != nullptr)
          *error = "'" + key + "' must be finite";
        return false;
      }
      if (const auto* mn = pdef->find("min");
          mn != nullptr && mn->is_number() && d < mn->as_double(0.0)) {
        if (error != nullptr)
          *error = "'" + key + "' must be >= " + std::to_string(mn->as_double(0.0));
        return false;
      }
      if (const auto* mx = pdef->find("max");
          mx != nullptr && mx->is_number() && d > mx->as_double(0.0)) {
        if (error != nullptr)
          *error = "'" + key + "' must be <= " + std::to_string(mx->as_double(0.0));
        return false;
      }
      clean[key] = d;
    } else if (kind == "enum") {
      if (!val.is_string()) {
        if (error != nullptr)
          *error = "'" + key + "' must be a string";
        return false;
      }
      bool ok = false;
      if (const auto* ev = pdef->find("enum"); ev != nullptr && ev->is_array()) {
        for (const auto& opt : ev->items()) {
          if (opt.is_string() && opt.str() == val.str()) {
            ok = true;
            break;
          }
        }
      }
      if (!ok) {
        if (error != nullptr)
          *error = "'" + key + "' has invalid enum value '" + val.str() + "'";
        return false;
      }
      clean[key] = val.str();
    } else {
      if (!val.is_string()) {
        if (error != nullptr)
          *error = "'" + key + "' must be a string";
        return false;
      }
      clean[key] = val.str();
    }
  }
  if (out_clean != nullptr)
    *out_clean = std::move(clean);
  return true;
}

bool ValidateAndNormalizeMcpOrgans(const json::Value& raw_organs,
                                   const fs::path& cfg_path,
                                   json::Value* out_clean,
                                   std::string* error) {
  if (!raw_organs.is_object()) {
    if (error != nullptr)
      *error = "mcp.organs must be an object";
    return false;
  }
  const std::string schema_txt = ReadMcpSchemaJsonText(cfg_path);
  if (schema_txt.empty()) {
    if (error != nullptr)
      *error = "params.schema.json not found on server; cannot validate mcp.organs";
    return false;
  }
  json::Value schema;
  try {
    schema = json::parse(schema_txt);
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error = std::string("invalid params.schema.json: ") + e.what();
    return false;
  }
  const json::Value* caps = schema.find("capabilities");
  if (caps == nullptr || !caps->is_object()) {
    if (error != nullptr)
      *error = "params.schema.json missing capabilities object";
    return false;
  }

  json::Value clean_organs = json::Value::object();
  for (const auto& [cap_name, cards_val] : raw_organs.members()) {
    const json::Value* schema_defs = caps->find(cap_name);
    if (schema_defs == nullptr || !schema_defs->is_array()) {
      if (error != nullptr)
        *error = "unknown mcp.organs capability: '" + cap_name + "'";
      return false;
    }
    if (!cards_val.is_object()) {
      if (error != nullptr)
        *error = "mcp.organs." + cap_name + " must be an object";
      return false;
    }
    json::Value clean_cards = json::Value::object();
    for (const auto& [model_id, params_val] : cards_val.members()) {
      if (model_id.empty())
        continue;
      json::Value clean_card;
      if (!ValidateCardParamsAgainstSchema(cap_name, params_val, *schema_defs,
                                            &clean_card, error)) {
        return false;
      }
      if (!clean_card.members().empty()) {
        clean_cards[model_id] = std::move(clean_card);
      }
    }
    if (!clean_cards.members().empty()) {
      clean_organs[cap_name] = std::move(clean_cards);
    }
  }
  if (out_clean != nullptr)
    *out_clean = std::move(clean_organs);
  return true;
}

}  // namespace

json::Value ServerConfigToJson(const ServerConfig& cfg) {
  json::Value obj = json::Value::object();
  obj["port"] = static_cast<std::size_t>(cfg.port);
  obj["web_auth_enabled"] = cfg.web_auth_enabled;
  obj["web_password_salt"] = cfg.web_password_salt;
  obj["web_password_hash"] = cfg.web_password_hash;
  obj["api_auth_enabled"] = cfg.api_auth_enabled;
  obj["api_auth_share_web_password"] = cfg.api_auth_share_web_password;
  obj["api_key_salt"] = cfg.api_key_salt;
  obj["api_key_hash"] = cfg.api_key_hash;
  obj["mcp"] = BuildMcpJson(cfg, false);
  obj["default_model"] = DefaultModelToJson(cfg.default_model);
  obj["startup_models"] = StartupModelsToJson(cfg.startup_models);
  return obj;
}

bool ParseDefaultModelJson(const json::Value& v, DefaultModelConfig* out) {
  if (!v.is_object())
    return false;
  DefaultModelConfig d;
  if (const auto* f = v.find("configured"); f != nullptr && f->is_bool())
    d.configured = f->as_bool(false);
  if (const auto* f = v.find("primary"); f != nullptr && f->is_bool())
    d.primary = f->as_bool(false);
  if (const auto* f = v.find("sidecar"); f != nullptr && f->is_bool())
    d.sidecar = f->as_bool(false);
  d.task = v.member_str("task");
  d.id = v.member_str("id");
  if (const auto* al = v.find("aliases"); al != nullptr && al->is_array()) {
    for (const auto& x : al->items()) {
      if (x.is_string() && !x.str().empty())
        d.aliases.push_back(x.str());
    }
  }
  d.path = v.member_str("path");
  d.max_context = static_cast<std::uint32_t>(
      v.member_size("max_context", v.member_size("context_length", 0)));
  d.session_count = std::max<std::size_t>(
      1, v.member_size("session_count", v.member_size("sessions", 1)));
  d.kv_cache_quant =
      v.member_str("kv_cache_quant", std::string(kDefaultKvQuant));
  d.device = NormalizeComputeDevice(v.member_str("device", "gpu"));
  d.npu_quant = v.member_str("npu_quant");
  d.speculative = v.member_str("speculative");
  d.draft_model_path = v.member_str("draft_model_path");
  d.vision_model_path = v.member_str("vision_model_path");
  if (const auto* f = v.find("enable_yarn"); f != nullptr && f->is_bool())
    d.enable_yarn = f->as_bool(false);
  if (const auto* f = v.find("enable_disk_cache"); f != nullptr && f->is_bool())
    d.enable_disk_cache = f->as_bool(false);
  d.image_dtype = v.member_str("image_dtype");
  d.image_steps = static_cast<int>(v.member_size("image_steps", 0));
  d.image_size = v.member_str("image_size");
  d.image_cpu_offload = v.member_str("image_cpu_offload");
  if ((!d.path.empty() || d.sidecar) && v.find("configured") == nullptr)
    d.configured = true;
  *out = std::move(d);
  return true;
}

struct RuntimeConfigState {
  std::mutex mu;
  fs::path config_path;
  int running_port{8741};
  fs::path cache_disk_dir;
  std::size_t cache_disk_bytes{0};
  bool cli_api_key_active{false};
  ServerConfig cfg;
};

RuntimeConfigState g_rt;

fs::path ActiveConfigPathLocked() {
  if (!g_rt.config_path.empty())
    return g_rt.config_path;
  if (const char* e = std::getenv("MBUFO_CONFIG_FILE");
      e != nullptr && *e != '\0') {
    return fs::path(e);
  }
  return ResolveCacheRoot() / "server_config.json";
}

struct OfflineManifestMeta {
  std::string path;
  std::string filename;
  std::uint64_t checkpoint_id{0};
  std::uint64_t lineage_id{0};
  std::string compatibility_hex;
  std::size_t token_count{0};
  std::size_t chunk_count{0};
  std::uint64_t chunk_bytes{0};
  std::uint64_t private_bytes{0};
  std::uint64_t manifest_bytes{0};
  std::int64_t mtime_epoch{0};
  std::string purpose;
  std::vector<std::string> chunk_filenames;
  std::vector<std::string> private_filenames;
};

std::string DiskIdToFilename(const std::uint8_t* bytes16) {
  constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(36);
  for (int i = 0; i < 16; ++i) {
    out.push_back(kHex[bytes16[i] >> 4]);
    out.push_back(kHex[bytes16[i] & 15]);
  }
  out += ".bin";
  return out;
}

std::uint32_t ReadLe32(const std::uint8_t* p) {
  return static_cast<std::uint32_t>(p[0]) |
         (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) |
         (static_cast<std::uint32_t>(p[3]) << 24);
}

std::uint64_t ReadLe64(const std::uint8_t* p) {
  std::uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= (static_cast<std::uint64_t>(p[i]) << (8 * i));
  }
  return v;
}

bool ParseOfflineManifest(const fs::path& file_path, OfflineManifestMeta* out) {
  std::ifstream ifs(file_path, std::ios::binary);
  if (!ifs)
    return false;
  std::vector<std::uint8_t> b((std::istreambuf_iterator<char>(ifs)),
                              std::istreambuf_iterator<char>());
  if (b.size() < 8 + 4 + 8 + 8 + 32 + 1 + 4 + 4 + 4 + 4 + 8)
    return false;
  if (std::memcmp(b.data(), "GUFOMNF2", 8) != 0)
    return false;
  std::size_t pos = 8;
  auto need = [&](std::size_t n) { return pos + n <= b.size(); };
  if (!need(4))
    return false;
  const std::uint32_t ver = ReadLe32(b.data() + pos);
  pos += 4;
  if (ver != 2)
    return false;
  if (!need(16))
    return false;
  const std::uint64_t ckpt = ReadLe64(b.data() + pos);
  const std::uint64_t lin = ReadLe64(b.data() + pos + 8);
  pos += 16;
  if (!need(32))
    return false;
  constexpr char kHex[] = "0123456789abcdef";
  std::string compat_hex;
  compat_hex.reserve(64);
  for (std::size_t i = 0; i < 32; ++i) {
    compat_hex.push_back(kHex[b[pos + i] >> 4]);
    compat_hex.push_back(kHex[b[pos + i] & 15]);
  }
  pos += 32;
  if (!need(1 + 4 + 4))
    return false;
  const std::uint8_t purpose = b[pos];
  pos += 1;
  pos += 4;
  const std::uint32_t in_len = ReadLe32(b.data() + pos);
  pos += 4;
  if (!need(in_len + 4))
    return false;
  pos += in_len;
  const std::uint32_t tok_cnt = ReadLe32(b.data() + pos);
  pos += 4;
  if (static_cast<std::uint64_t>(tok_cnt) * 4ULL + 4ULL > b.size() - pos)
    return false;
  pos += static_cast<std::size_t>(tok_cnt) * 4;
  if (!need(4))
    return false;
  const std::uint32_t comp_cnt = ReadLe32(b.data() + pos);
  pos += 4;

  std::set<std::string> seen_chunks;
  std::set<std::string> seen_priv;
  std::uint64_t chunk_bytes = 0;
  std::uint64_t priv_bytes = 0;

  for (std::uint32_t ci = 0; ci < comp_cnt; ++ci) {
    if (!need(41 + 4))
      return false;
    pos += 41;
    const std::uint32_t cc = ReadLe32(b.data() + pos);
    pos += 4;
    for (std::uint32_t j = 0; j < cc; ++j) {
      if (!need(32))
        return false;
      std::string fname = DiskIdToFilename(b.data() + pos);
      const std::uint64_t sz = ReadLe64(b.data() + pos + 16);
      pos += 32;
      if (seen_chunks.insert(fname).second) {
        chunk_bytes += sz;
      }
    }
    if (!need(1))
      return false;
    const std::uint8_t has_tail = b[pos++];
    if (has_tail) {
      if (!need(32))
        return false;
      std::string fname = DiskIdToFilename(b.data() + pos);
      const std::uint64_t sz = ReadLe64(b.data() + pos + 16);
      pos += 32;
      if (seen_priv.insert(fname).second)
        priv_bytes += sz;
    }
    if (!need(1))
      return false;
    const std::uint8_t has_ps = b[pos++];
    if (has_ps) {
      if (!need(32))
        return false;
      std::string fname = DiskIdToFilename(b.data() + pos);
      const std::uint64_t sz = ReadLe64(b.data() + pos + 16);
      pos += 32;
      if (seen_priv.insert(fname).second)
        priv_bytes += sz;
    }
  }

  OfflineManifestMeta meta;
  meta.path = file_path.string();
  meta.filename = file_path.filename().string();
  meta.checkpoint_id = ckpt;
  meta.lineage_id = lin;
  meta.compatibility_hex = std::move(compat_hex);
  meta.token_count = tok_cnt;
  meta.chunk_count = seen_chunks.size();
  meta.chunk_bytes = chunk_bytes;
  meta.private_bytes = priv_bytes;
  meta.manifest_bytes = b.size();
  meta.purpose = purpose == 1 ? "learned" : "prompt";
  meta.chunk_filenames.assign(seen_chunks.begin(), seen_chunks.end());
  meta.private_filenames.assign(seen_priv.begin(), seen_priv.end());

  {
    std::string open_error;
    const platform::PlatformFile mf =
        platform::OpenReadFile(file_path, &open_error);
    if (platform::FileValid(mf)) {
      platform::FileInfo mf_info{};
      std::error_code stat_ec;
      if (platform::Stat(mf, &mf_info, stat_ec)) {
        meta.mtime_epoch = mf_info.modified_ns / 1000000000LL;
      }
      platform::CloseFile(mf);
    }
  }
  *out = std::move(meta);
  return true;
}

std::vector<OfflineManifestMeta> ScanOfflineManifests(const fs::path& dir) {
  std::vector<OfflineManifestMeta> list;
  const fs::path mf_dir = dir / "v2" / "manifests";
  std::error_code ec;
  if (!fs::exists(mf_dir, ec) || !fs::is_directory(mf_dir, ec))
    return list;
  for (const auto& entry : fs::directory_iterator(mf_dir, ec)) {
    if (ec)
      break;
    if (!entry.is_regular_file(ec))
      continue;
    if (entry.path().extension() != ".bin")
      continue;
    OfflineManifestMeta meta;
    if (ParseOfflineManifest(entry.path(), &meta)) {
      list.push_back(std::move(meta));
    }
  }
  return list;
}

json::Value ReadPersistentUpdateStatus() {
  const fs::path sf = ResolveCacheRoot() / "update_status.json";
  const std::string raw = ReadWholeFile(sf);
  if (raw.empty()) {
    json::Value obj = json::Value::object();
    obj["phase"] = "idle";
    obj["active"] = false;
    return obj;
  }
  try {
    auto v = json::parse(raw);
    if (v.is_object()) {
      // systemd KillMode=control-group terminates mbufo_self_update.sh when
      // SERVER_PID exits, so finalize "restarting" -> "completed" once the
      // new binary is up.
      if (v.member_str("phase") == "restarting") {
        const std::string tsha = v.member_str("target_sha");
        const std::string rbefore = v.member_str("running_before");
        const std::string cur_sha = mbufo::build::kGitCommit;
        if ((!tsha.empty() && tsha == cur_sha) ||
            (!rbefore.empty() && rbefore != cur_sha && cur_sha != "unknown")) {
          v["phase"] = "completed";
          v["active"] = false;
          v["message"] = "Server updated to " +
                         std::string(mbufo::build::kGitShort) +
                         " and restarted cleanly.";
          v["error"] = "";
          v["updated_at"] = NowIsoUtc();
          WriteFileAtomic(sf, v.dump());
        }
      }
      return v;
    }
  } catch (...) {
  }
  json::Value obj = json::Value::object();
  obj["phase"] = "idle";
  obj["active"] = false;
  return obj;
}

}  // namespace

// ---- Local repository model_mapping.json ----

HttpResponse HandleGetModelMapping(const HttpRequest&) {
  const fs::path repo_dir = ResolveRepoDir();
  const fs::path exe_dir = SelfExeDir();
  const fs::path cache_file = ResolveCacheRoot() / "model_mapping.json";
  // Staged beside the exe at build time (and under share/mbufo when
  // installed) so release users get a populated catalog/dropdown without
  // running from a repo checkout.
  for (const fs::path& cand :
       {repo_dir / "model_mapping.json", exe_dir / "model_mapping.json",
        exe_dir / ".." / "share" / "mbufo" / "model_mapping.json",
        fs::path("model_mapping.json"), cache_file}) {
    std::string content = ReadWholeFile(cand);
    if (!content.empty()) {
      try {
        auto parsed = json::parse(content);
        if (parsed.is_object())
          return OkRawJson(std::move(content));
      } catch (...) {
      }
    }
  }
  return ErrJson(404, "Not Found",
                 "model_mapping.json not found in local repository",
                 "mapping_not_found");
}

HttpResponse HandleSyncModelMapping(const HttpRequest& req) {
  return HandleGetModelMapping(req);
}

HttpResponse HandleGetMcpSchema(const HttpRequest&) {
  fs::path cfg_path;
  {
    std::lock_guard<std::mutex> lock(g_rt.mu);
    cfg_path = ActiveConfigPathLocked();
  }
  std::string content = ReadMcpSchemaJsonText(cfg_path);
  if (!content.empty()) {
    return OkRawJson(std::move(content));
  }
  return ErrJson(404, "Not Found",
                 "params.schema.json not found on server",
                 "mcp_schema_not_found");
}

// ---- Option B: Dynamic HF Repo File Browser ----

HttpResponse HandleHfListFiles(const HttpRequest& req) {
  const std::string repo = NormalizeRepoSlug(req.query_param("repo"));
  const std::string subdir_q = req.query_param("subdir");
  if (!IsValidRepoSlug(repo)) {
    return ErrJson(400, "Bad Request",
                   "Invalid HuggingFace repo slug (expected org/model)",
                   "invalid_repo");
  }

  std::vector<std::string> hdrs;
  std::string hf_token = req.header("X-HF-Token");
  if (hf_token.empty()) {
    if (const char* env_tok = std::getenv("HF_TOKEN");
        env_tok != nullptr && *env_tok != '\0') {
      hf_token = env_tok;
    }
  }
  if (!hf_token.empty()) {
    hdrs.push_back("Authorization: Bearer " + hf_token);
  }

  const std::string api_url =
      "https://huggingface.co/api/models/" + repo + "/tree/main?recursive=true";
  long http_code = 0;
  std::string body;
  std::string err;
  if (!HttpGet(api_url, hdrs, 20, &http_code, &body, &err)) {
    return ErrJson(502, "Bad Gateway", "HuggingFace API request failed: " + err,
                   "hf_api_failed");
  }
  if (http_code == 401 || http_code == 403) {
    return ErrJson(
        static_cast<int>(http_code), "Forbidden",
        "HuggingFace access denied (gated/private repo? Provide HF_TOKEN).",
        "hf_auth_required");
  }
  if (http_code != 200) {
    return ErrJson(502, "Bad Gateway",
                   "HuggingFace API returned HTTP " +
                       std::to_string(http_code) + " for " + repo,
                   "hf_http_error");
  }

  json::Value tree;
  try {
    tree = json::parse(body);
  } catch (const std::exception& e) {
    return ErrJson(502, "Bad Gateway",
                   std::string("Failed parsing HF tree response: ") + e.what(),
                   "hf_parse_error");
  }
  if (!tree.is_array()) {
    return ErrJson(502, "Bad Gateway", "HF tree response is not an array",
                   "hf_unexpected_response");
  }

  struct GroupEntry {
    std::string id;
    std::string quant;
    std::string role;
    std::string kind;
    std::string display_name;
    std::vector<std::string> files;
    std::uint64_t size_bytes{0};
    int shards{0};
    bool full_repo{false};
  };

  std::map<std::string, GroupEntry> gguf_groups;
  std::uint64_t safetensors_total_bytes = 0;
  int safetensors_count = 0;

  for (const auto& item : tree.items()) {
    if (!item.is_object())
      continue;
    if (item.member_str("type") != "file")
      continue;
    const std::string path_str = item.member_str("path");
    if (path_str.empty())
      continue;

    std::uint64_t sz = 0;
    if (const auto* lfs = item.find("lfs");
        lfs != nullptr && lfs->is_object()) {
      if (const auto* lsz = lfs->find("size");
          lsz != nullptr && lsz->is_number()) {
        sz = static_cast<std::uint64_t>(lsz->as_double(0.0));
      }
    }
    if (sz == 0) {
      if (const auto* rsz = item.find("size");
          rsz != nullptr && rsz->is_number()) {
        sz = static_cast<std::uint64_t>(rsz->as_double(0.0));
      }
    }

    const std::string low = ToLower(path_str);
    if (low.size() >= 5 && low.substr(low.size() - 5) == ".gguf") {
      const ParsedGgufInfo pi = ParseGgufPath(path_str);
      auto& g = gguf_groups[pi.group_key];
      if (g.files.empty()) {
        g.id = pi.group_key;
        g.quant = pi.quant;
        g.role = pi.role;
        g.kind = pi.kind;
        g.display_name = pi.group_key;
      }
      g.files.push_back(path_str);
      g.size_bytes += sz;
      g.shards = std::max(g.shards + 1, pi.shard_total);
    } else if (low.size() >= 12 &&
               low.substr(low.size() - 12) == ".safetensors") {
      ++safetensors_count;
      safetensors_total_bytes += sz;
    } else {
      // Skip large media sample images/videos in README when estimating
      // safetensors repo size
      const bool is_media =
          (low.size() >= 4 && (low.substr(low.size() - 4) == ".png" ||
                               low.substr(low.size() - 4) == ".jpg" ||
                               low.substr(low.size() - 4) == ".mp4" ||
                               low.substr(low.size() - 4) == ".wav")) ||
          (low.size() >= 5 && low.substr(low.size() - 5) == ".webp");
      if (!is_media)
        safetensors_total_bytes += sz;
    }
  }

  // Card (model_mapping.json) matching: exact repo registration first,
  // then filename-pattern match for unregistered publishers of a known
  // base model. The card certifies which quants / mmproj / draft kinds
  // the engine accepts; the download list only ever shows those.
  const std::vector<HfCardInfo> cards = LoadHfCards();
  const HfCardInfo* card = nullptr;
  std::string card_match;
  {
    const std::string repo_lower = ToLower(repo);
    for (const auto& c : cards) {
      for (const auto& r : c.repos) {
        if (ToLower(r) == repo_lower) {
          card = &c;
          card_match = "repo";
          break;
        }
      }
      if (card != nullptr)
        break;
    }
    if (card == nullptr) {
      for (const auto& c : cards) {
        bool hit = false;
        for (const auto& [k, g] : gguf_groups) {
          for (const auto& pat : c.filename_patterns) {
            if (WildcardMatchLower(pat, g.display_name)) {
              hit = true;
              break;
            }
          }
          if (hit)
            break;
        }
        if (hit) {
          card = &c;
          card_match = "pattern";
          break;
        }
      }
    }
  }

  std::string default_subdir = subdir_q;
  if (default_subdir.empty() && card != nullptr &&
      !card->default_subdir.empty()) {
    default_subdir = card->default_subdir;
  }
  if (default_subdir.empty()) {
    const auto slash = repo.find('/');
    default_subdir = ToLower(repo.substr(slash + 1));
  }
  std::string clean_subdir;
  if (!SanitizeSubdir(default_subdir, &clean_subdir))
    clean_subdir = "model";
  const fs::path models_root = ResolveModelsRoot();
  const fs::path check_dir = models_root / clean_subdir;

  std::vector<GroupEntry> entries;
  if (safetensors_count > 0) {
    GroupEntry bundle;
    bundle.id = "full-safetensors-repo";
    bundle.quant = "BF16 / Safetensors";
    bundle.role = "safetensors_bundle";
    bundle.display_name = "Full Safetensors Model (" +
                          std::to_string(safetensors_count) +
                          " weight files + configs)";
    bundle.files = {"*"};
    bundle.size_bytes = safetensors_total_bytes;
    bundle.shards = safetensors_count;
    bundle.full_repo = true;
    entries.push_back(std::move(bundle));
  }

  for (auto& [k, g] : gguf_groups) {
    g.shards = static_cast<int>(g.files.size());
    entries.push_back(std::move(g));
  }

  std::sort(entries.begin(), entries.end(),
            [](const GroupEntry& a, const GroupEntry& b) {
              auto rank = [](const GroupEntry& e) {
                if (e.full_repo)
                  return 0;
                if (e.role == "main")
                  return 1;
                if (e.role == "mmproj")
                  return 2;
                return 3;
              };
              const int ra = rank(a), rb = rank(b);
              if (ra != rb)
                return ra < rb;
              return a.size_bytes < b.size_bytes;
            });

  // NOTE: no per-shard safetensors entries. A lone
  // model-00001-of-00008.safetensors (without its sibling shards and
  // config/tokenizer files) is an unusable fragment, and listing the
  // shards alongside the full-repo bundle double-counted their bytes
  // in the UI selection total. Safetensors models are only offered as
  // the single full-repo group above; HandleStartDownload likewise
  // rejects individual .safetensors files.

  json::Value out_files = json::Value::array();
  for (const auto& g : entries) {
    json::Value item = json::Value::object();
    item["id"] = g.id;
    item["name"] = g.display_name;
    item["quant"] = g.quant;
    item["role"] = g.role;
    item["shards"] = g.shards;
    item["full_repo"] = g.full_repo;
    item["size_bytes"] = static_cast<double>(g.size_bytes);
    item["kind"] = g.kind;
    // Support tier vs the matched card (see LoadHfCards). The UI list
    // only shows certified/supported/companion groups; everything else
    // (untested repo, undeclared quant, wrong draft kind, imatrix) is
    // not offered for download.
    std::string support;
    if (g.role == "imatrix") {
      support = "unsupported";
    } else if (g.full_repo) {
      support = card != nullptr ? "supported" : "untested";
    } else if (card == nullptr) {
      support = "untested";
    } else if (g.role == "overlay") {
      support = "companion";
    } else if (g.role == "mmproj") {
      support = card->mmproj ? "companion" : "untested";
    } else if (g.role == "draft") {
      support = card->speculative_kinds.count(g.kind) != 0 ? "companion"
                                                           : "unsupported";
    } else {
      const std::string q = NormalizeQuantToken(g.quant);
      if (!card->quant_tokens_certified.empty() &&
          QuantTokenMatches(card->quant_tokens_certified, q)) {
        support = "certified";
      } else if (QuantTokenMatches(card->quant_tokens_declared, q)) {
        support = "supported";
      } else {
        support = "unsupported";
      }
    }
    item["support"] = support;
    std::error_code on_ec;
    const bool on_disk =
        g.full_repo ? (fs::exists(check_dir / "config.json", on_ec) ||
                       fs::exists(check_dir / "model_index.json", on_ec))
                    : AllFilesExistUnder(check_dir, g.files);
    item["on_disk"] = on_disk;
    json::Value farr = json::Value::array();
    for (const auto& f : g.files)
      farr.push_back(f);
    item["files"] = std::move(farr);
    out_files.push_back(std::move(item));
  }

  std::uint64_t disk_free = 0, disk_total = 0;
  QueryDiskSpace(models_root, &disk_free, &disk_total);

  json::Value resp = json::Value::object();
  resp["repo"] = repo;
  resp["card_id"] = card != nullptr ? card->id : "";
  resp["card_name"] = card != nullptr ? card->name : "";
  resp["card_match"] = card_match;
  resp["suggested_subdir"] = clean_subdir;
  resp["models_dir"] = models_root.string();
  resp["disk_free_bytes"] = static_cast<double>(disk_free);
  resp["disk_total_bytes"] = static_cast<double>(disk_total);
  resp["files"] = std::move(out_files);
  return OkJson(std::move(resp));
}

// ---- Server-side built-in download manager (libcurl worker threads) ----

HttpResponse HandleStartDownload(const HttpRequest& req) {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return ErrJson(400, "Bad Request", e.what(), "parse_error");
  }
  if (!body.is_object()) {
    return ErrJson(400, "Bad Request", "request body must be an object",
                   "invalid_request");
  }

  const std::string repo = NormalizeRepoSlug(body.member_str("repo"));
  if (!IsValidRepoSlug(repo)) {
    return ErrJson(400, "Bad Request", "invalid HuggingFace repo slug",
                   "invalid_repo");
  }

  std::string raw_subdir = body.member_str("target_subdir");
  if (raw_subdir.empty()) {
    raw_subdir = ToLower(repo.substr(repo.find('/') + 1));
  }
  std::string clean_subdir;
  if (!SanitizeSubdir(raw_subdir, &clean_subdir)) {
    return ErrJson(400, "Bad Request", "invalid target_subdir",
                   "invalid_subdir");
  }

  const bool full_repo = body.find("full_repo") != nullptr &&
                         body.find("full_repo")->as_bool(false);
  std::vector<std::string> files;
  if (const auto* farr = body.find("files");
      farr != nullptr && farr->is_array()) {
    for (const auto& v : farr->items()) {
      if (!v.is_string())
        continue;
      const std::string fp = v.str();
      if (fp == "*")
        continue;
      if (!IsValidRepoFilePath(fp)) {
        return ErrJson(400, "Bad Request", "invalid file path: " + fp,
                       "invalid_file");
      }
      files.push_back(fp);
    }
  }
  if (!full_repo && files.empty()) {
    return ErrJson(400, "Bad Request", "no files selected for download",
                   "no_files");
  }

  if (!full_repo) {
    // Dedupe (a group and its constituent files must never be sent twice).
    std::set<std::string> seen;
    std::vector<std::string> deduped;
    for (const auto& fp : files) {
      if (seen.insert(fp).second)
        deduped.push_back(fp);
    }
    files = std::move(deduped);

    // A single .safetensors shard without its siblings/config files is
    // an unusable fragment. Safetensors models must go through the
    // full-repo path (the Browse UI only offers that one group now).
    for (const auto& fp : files) {
      const std::string low = ToLower(fp);
      if (low.size() >= 12 &&
          low.substr(low.size() - 12) == ".safetensors") {
        return ErrJson(400, "Bad Request",
                       "Safetensors shards cannot be downloaded "
                       "individually; select the full Safetensors Model "
                       "group instead: " +
                           fp,
                       "incomplete_safetensors");
      }
    }

    // Split GGUFs (*-00001-of-00003.gguf) are only usable when every
    // shard of the group is present. Reject partial sets here; the
    // Browse UI selects whole groups, so this only fires for stale
    // UIs or direct API callers.
    struct SplitExpect {
      int total{0};
      std::set<int> idx;
    };
    std::map<std::string, SplitExpect> splits;
    for (const auto& fp : files) {
      const ParsedGgufInfo pi = ParseGgufPath(fp);
      if (pi.shard_total > 1) {
        auto& e = splits[pi.group_key];
        e.total = pi.shard_total;
        e.idx.insert(pi.shard_idx);
      }
    }
    for (const auto& [key, e] : splits) {
      if (static_cast<int>(e.idx.size()) != e.total) {
        return ErrJson(400, "Bad Request",
                       "Incomplete split GGUF '" + key + "': got " +
                           std::to_string(e.idx.size()) + " of " +
                           std::to_string(e.total) +
                           " shards; select the whole group",
                       "incomplete_split_gguf");
      }
    }
  }

  std::uint64_t expected_bytes = 0;
  if (const auto* tb = body.find("total_bytes");
      tb != nullptr && tb->is_number()) {
    expected_bytes = static_cast<std::uint64_t>(tb->as_double(0.0));
  }

  const fs::path models_root = ResolveModelsRoot();
  const fs::path target_dir = models_root / clean_subdir;
  std::error_code ec;
  fs::create_directories(target_dir, ec);
  if (ec) {
    return ErrJson(500, "Internal Server Error",
                   "cannot create target dir: " + ec.message(), "mkdir_failed");
  }

  std::uint64_t disk_free = 0, disk_total = 0;
  QueryDiskSpace(models_root, &disk_free, &disk_total);
  if (expected_bytes > 0 && disk_free > 0 &&
      expected_bytes + kSafetyDiskMarginBytes > disk_free) {
    return ErrJson(409, "Conflict",
                   "Insufficient disk space on " + models_root.string() +
                       " (need ~" + std::to_string(expected_bytes >> 30) +
                       " GiB + 2 GiB safety, available " +
                       std::to_string(disk_free >> 30) + " GiB)",
                   "insufficient_disk");
  }

  std::string hf_token = body.member_str("hf_token");
  if (hf_token.empty()) {
    if (const char* env_tok = std::getenv("HF_TOKEN");
        env_tok != nullptr && *env_tok != '\0')
      hf_token = env_tok;
  }

  std::lock_guard<std::mutex> lock(g_dl_mutex);
  ReapDownloadJobsLocked();

  // Prevent duplicate active download to same repo + target_subdir
  for (const auto& j : g_dl_jobs) {
    if (j.status == "running" && j.repo == repo &&
        j.target_subdir == clean_subdir) {
      return ErrJson(409, "Conflict",
                     "A download for " + repo + " into " + clean_subdir +
                         " is already running (job " + j.id + ")",
                     "already_downloading");
    }
  }

  const std::string job_id =
      "dl-" + std::to_string(NowEpochSec()) + "-" + std::to_string(++g_dl_seq);
  const fs::path log_path =
      ResolveCacheRoot() / "downloads" / (job_id + ".log");

  auto worker_state = std::make_shared<DownloadWorkerState>();
  DownloadJob job;
  job.id = job_id;
  job.repo = repo;
  job.target_subdir = clean_subdir;
  job.target_dir = target_dir.string();
  job.log_path = log_path.string();
  job.files = files;
  job.full_repo = full_repo;
  job.expected_bytes = expected_bytes;
  job.started_epoch = NowEpochSec();
  job.status = "running";
  job.worker_state = worker_state;
  try {
    job.worker = std::thread(DownloadWorkerMain, worker_state, repo, files,
                             full_repo, target_dir, hf_token, log_path);
  } catch (const std::exception& e) {
    return ErrJson(500, "Internal Server Error",
                   std::string("failed launching download worker: ") +
                       e.what(),
                   "download_launch_failed");
  }
  g_dl_jobs.push_back(std::move(job));

  json::Value resp = json::Value::object();
  resp["id"] = job_id;
  resp["repo"] = repo;
  resp["target_dir"] = target_dir.string();
  resp["status"] = "running";
  resp["pid"] = 0;
  return OkJson(std::move(resp));
}

HttpResponse HandleListDownloads(const HttpRequest&) {
  std::lock_guard<std::mutex> lock(g_dl_mutex);
  ReapDownloadJobsLocked();

  json::Value arr = json::Value::array();
  for (auto it = g_dl_jobs.rbegin(); it != g_dl_jobs.rend(); ++it) {
    const auto& j = *it;
    const std::uint64_t downloaded_bytes = SumDirectoryBytes(j.target_dir);
    json::Value row = json::Value::object();
    row["id"] = j.id;
    row["repo"] = j.repo;
    row["target_subdir"] = j.target_subdir;
    row["target_dir"] = j.target_dir;
    row["full_repo"] = j.full_repo;
    row["file_count"] = static_cast<std::size_t>(j.files.size());
    row["status"] = j.status;
    row["pid"] = 0;
    row["expected_bytes"] = static_cast<double>(j.expected_bytes);
    row["downloaded_bytes"] = static_cast<double>(downloaded_bytes);
    row["started_epoch"] = static_cast<double>(j.started_epoch);
    row["finished_epoch"] = static_cast<double>(j.finished_epoch);
    row["exit_code"] = j.exit_code;
    row["error"] = j.error;
    row["log_tail"] = ReadTailLines(j.log_path, 8);
    arr.push_back(std::move(row));
  }

  const fs::path models_root = ResolveModelsRoot();
  std::uint64_t disk_free = 0, disk_total = 0;
  QueryDiskSpace(models_root, &disk_free, &disk_total);

  json::Value resp = json::Value::object();
  resp["models_dir"] = models_root.string();
  resp["disk_free_bytes"] = static_cast<double>(disk_free);
  resp["disk_total_bytes"] = static_cast<double>(disk_total);
  resp["jobs"] = std::move(arr);
  return OkJson(std::move(resp));
}

HttpResponse HandleCancelDownload(const HttpRequest& req) {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return ErrJson(400, "Bad Request", e.what(), "parse_error");
  }
  const std::string id = body.is_object() ? body.member_str("id") : "";
  if (id.empty()) {
    return ErrJson(400, "Bad Request", "'id' is required", "missing_id");
  }

  std::lock_guard<std::mutex> lock(g_dl_mutex);
  ReapDownloadJobsLocked();
  for (auto& j : g_dl_jobs) {
    if (j.id == id) {
      if (j.status == "running" && j.worker_state) {
        // Cooperative cancel: the worker aborts its current transfer
        // at the next write chunk. Wait briefly for it to wind down;
        // if it does not, the reap path finalizes it later.
        j.worker_state->cancel.store(true, std::memory_order_release);
        for (int i = 0; i < 100 &&
                        !j.worker_state->done.load(std::memory_order_acquire);
             ++i) {
          std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (j.worker_state->done.load(std::memory_order_acquire)) {
          if (j.worker.joinable())
            j.worker.join();
          j.finished_epoch = NowEpochSec();
          j.exit_code = j.worker_state->exit_code;
          j.error = j.worker_state->error;
          j.status = j.worker_state->cancelled
                         ? "cancelled"
                         : (j.exit_code == 0 ? "completed" : "failed");
          j.worker_state.reset();
        }
      }
      json::Value resp = json::Value::object();
      resp["id"] = j.id;
      resp["status"] = j.status;
      return OkJson(std::move(resp));
    }
  }
  return ErrJson(404, "Not Found", "unknown download job id: " + id,
                 "job_not_found");
}

// ---- Real-Time GitHub Tag-Based Self-Update Check ----

HttpResponse HandleUpdateCheck(const HttpRequest& req) {
  const bool force =
      (req.query_param("force") == "1" || req.query_param("force") == "true");
  const std::string running_sha = mbufo::build::kGitCommit;
  const std::string running_short = mbufo::build::kGitShort;
  const std::string running_tag = mbufo::build::kGitTag;
  const std::string build_time = mbufo::build::kBuildTimeUtc;

  std::lock_guard<std::mutex> lock(g_upd_cache.mu);
  const std::uint64_t now = NowEpochSec();
  if (force || g_upd_cache.fetched_epoch == 0 ||
      now - g_upd_cache.fetched_epoch >= 60) {
    std::vector<std::string> hdrs;
    if (const char* ght = std::getenv("GITHUB_TOKEN");
        ght != nullptr && *ght != '\0') {
      hdrs.push_back("Authorization: Bearer " + std::string(ght));
    }

    long tcode = 0;
    std::string tbody;
    std::string terr;
    g_upd_cache.check_error.clear();

    if (HttpGet(kGithubTagsUrl, hdrs, 10, &tcode, &tbody, &terr) &&
        tcode == 200) {
      try {
        auto tags = json::parse(tbody);
        if (tags.is_array()) {
          std::string best_mbufo_name, best_mbufo_sha;
          SemverTag best_mbufo_ver;
          std::string best_any_name, best_any_sha;
          SemverTag best_any_ver;

          for (const auto& t : tags.items()) {
            if (!t.is_object())
              continue;
            const std::string name = t.member_str("name");
            const SemverTag sv = ParseSemverTag(name);
            if (!sv.valid)
              continue;
            std::string sha;
            if (const auto* co = t.find("commit");
                co != nullptr && co->is_object()) {
              sha = co->member_str("sha");
            }
            if (sv.mbufo_prefixed) {
              if (!best_mbufo_ver.valid || SemverGreater(sv, best_mbufo_ver)) {
                best_mbufo_ver = sv;
                best_mbufo_name = name;
                best_mbufo_sha = sha;
              }
            } else {
              if (!best_any_ver.valid || SemverGreater(sv, best_any_ver)) {
                best_any_ver = sv;
                best_any_name = name;
                best_any_sha = sha;
              }
            }
          }
          if (best_mbufo_ver.valid) {
            g_upd_cache.remote_tag = best_mbufo_name;
            g_upd_cache.remote_sha = best_mbufo_sha;
          } else if (best_any_ver.valid) {
            g_upd_cache.remote_tag = best_any_name;
            g_upd_cache.remote_sha = best_any_sha;
          } else {
            g_upd_cache.check_error =
                "No semantic release tags found on GitHub";
          }
          g_upd_cache.remote_short = g_upd_cache.remote_sha.size() >= 8
                                         ? g_upd_cache.remote_sha.substr(0, 8)
                                         : g_upd_cache.remote_sha;
        }
      } catch (const std::exception& e) {
        g_upd_cache.check_error =
            std::string("GitHub tags parse error: ") + e.what();
      }
    } else {
      g_upd_cache.check_error =
          terr.empty() ? ("GitHub HTTP " + std::to_string(tcode)) : terr;
    }
    g_upd_cache.fetched_epoch = now;
  }

  const SemverTag local_sv = ParseSemverTag(running_tag);
  const SemverTag remote_sv = ParseSemverTag(g_upd_cache.remote_tag);
  const bool update_available =
      local_sv.valid && remote_sv.valid && SemverGreater(remote_sv, local_sv);

  json::Value resp = json::Value::object();
  resp["compare_mode"] = "tag";
  resp["running_sha"] = running_sha;
  resp["running_short"] = running_short;
  resp["running_tag"] = running_tag;
  resp["build_time_utc"] = build_time;
  resp["remote_sha"] = g_upd_cache.remote_sha;
  resp["remote_short"] = g_upd_cache.remote_short;
  resp["remote_tag"] = g_upd_cache.remote_tag;
  resp["remote_message"] = g_upd_cache.remote_tag.empty()
                               ? ""
                               : ("Release tag " + g_upd_cache.remote_tag);
  resp["update_available"] = update_available;
  resp["check_error"] = g_upd_cache.check_error;
  resp["checked_at_utc"] = NowIsoUtc();
  resp["repo_dir"] = ResolveRepoDir().string();
  resp["status"] = ReadPersistentUpdateStatus();
  return OkJson(std::move(resp));
}

HttpResponse HandleUpdateApply(const HttpRequest&) {
  const auto cur = ReadPersistentUpdateStatus();
  if (const auto* act = cur.find("active");
      act != nullptr && act->as_bool(false)) {
    return ErrJson(409, "Conflict",
                   "A server self-update is already in progress",
                   "update_in_progress");
  }

  const fs::path repo_dir = ResolveRepoDir();
  const fs::path script = repo_dir / "scripts/mbufo_self_update.sh";
  if (!fs::exists(script)) {
    return ErrJson(500, "Internal Server Error",
                   "Missing updater script: " + script.string(),
                   "missing_updater");
  }

  const fs::path cache_dir = ResolveCacheRoot();
  const fs::path status_file = cache_dir / "update_status.json";
  const fs::path log_file = cache_dir / "update.log";
  const fs::path mapping_cache = cache_dir / "model_mapping.json";

  // Pre-seed status file synchronously so immediate UI polls see active=true
  json::Value init_st = json::Value::object();
  init_st["phase"] = "fetching";
  init_st["active"] = true;
  init_st["running_before"] = mbufo::build::kGitCommit;
  init_st["target_sha"] = "";
  init_st["message"] = "Launching self-update worker...";
  init_st["error"] = "";
  init_st["started_at"] = NowIsoUtc();
  init_st["updated_at"] = NowIsoUtc();
  WriteFileAtomic(status_file, init_st.dump());

  const std::string pid_str =
      std::to_string(static_cast<long long>(::getpid()));
  const std::vector<std::string> args = {
      "/bin/bash",
      script.string(),
      pid_str,
      repo_dir.string(),
      status_file.string(),
      log_file.string(),
      mapping_cache.string(),
  };

  pid_t child = -1;
  std::string err;
  CloseInheritedFdsAndExec(args, log_file.string(), "", &child, &err);
  if (child < 0) {
    init_st["phase"] = "failed";
    init_st["active"] = false;
    init_st["error"] = err;
    WriteFileAtomic(status_file, init_st.dump());
    return ErrJson(500, "Internal Server Error",
                   "Failed launching self-update worker: " + err,
                   "updater_launch_failed");
  }

  json::Value resp = json::Value::object();
  resp["started"] = true;
  resp["worker_pid"] = static_cast<long long>(child);
  resp["running_sha"] = mbufo::build::kGitCommit;
  resp["status_file"] = status_file.string();
  resp["log_file"] = log_file.string();
  return OkJson(std::move(resp));
}

HttpResponse HandleUpdateStatus(const HttpRequest&) {
  const fs::path cache_dir = ResolveCacheRoot();
  json::Value resp = ReadPersistentUpdateStatus();
  resp["running_sha"] = mbufo::build::kGitCommit;
  resp["running_short"] = mbufo::build::kGitShort;
  resp["running_tag"] = mbufo::build::kGitTag;
  resp["build_time_utc"] = mbufo::build::kBuildTimeUtc;
  resp["log_tail"] = ReadTailLines(cache_dir / "update.log", 25);
  return OkJson(std::move(resp));
}

// ---- Persistent ServerConfig, Dual-Layer Auth & Offline Disk Cache ----

bool LoadServerConfigFile(const fs::path& path, ServerConfig* out,
                          std::string* error) {
  if (out == nullptr)
    return false;
  const std::string raw = ReadWholeFile(path);
  if (raw.empty()) {
    if (error != nullptr)
      *error = "config file empty or missing";
    return false;
  }
  try {
    const auto v = json::parse(raw);
    if (!v.is_object()) {
      if (error != nullptr)
        *error = "config JSON must be an object";
      return false;
    }
    ServerConfig cfg;
    const int p = static_cast<int>(v.member_size("port", 8741));
    cfg.port = (p >= 1 && p <= 65535) ? p : 8741;
    if (const auto* f = v.find("web_auth_enabled");
        f != nullptr && f->is_bool())
      cfg.web_auth_enabled = f->as_bool(false);
    cfg.web_password_salt = v.member_str("web_password_salt");
    cfg.web_password_hash = v.member_str("web_password_hash");
    if (const auto* f = v.find("api_auth_enabled");
        f != nullptr && f->is_bool())
      cfg.api_auth_enabled = f->as_bool(false);
    if (const auto* f = v.find("api_auth_share_web_password");
        f != nullptr && f->is_bool())
      cfg.api_auth_share_web_password = f->as_bool(false);
    if (const auto* mcp = v.find("mcp"); mcp != nullptr && mcp->is_object()) {
      if (const auto* f = mcp->find("enabled"); f != nullptr && f->is_bool())
        cfg.mcp_enabled = f->as_bool(false);
      if (const auto* f = mcp->find("video_enabled");
          f != nullptr && f->is_bool())
        cfg.mcp_video_enabled = f->as_bool(false);
      cfg.mcp_auth_header = mcp->member_str("auth_header");
      if (const auto* tf = mcp->find("timeout_sec"); tf != nullptr && tf->is_number()) {
        const int t = static_cast<int>(tf->as_size(660));
        if (t >= 10 && t <= 3600) cfg.mcp_timeout_sec = t;
      }
      if (const auto* pf = mcp->find("http_port"); pf != nullptr && pf->is_number()) {
        const int p = static_cast<int>(pf->as_size(8742));
        if (p >= 1025 && p <= 65535) cfg.mcp_http_port = p;
      }
      if (const auto* org = mcp->find("organs"); org != nullptr && org->is_object()) {
        cfg.mcp_organs = *org;
      }
    }
    cfg.api_key_salt = v.member_str("api_key_salt");
    cfg.api_key_hash = v.member_str("api_key_hash");
    if (const auto* dm = v.find("default_model"); dm != nullptr) {
      ParseDefaultModelJson(*dm, &cfg.default_model);
    }
    if (const auto* sm = v.find("startup_models");
        sm != nullptr && sm->is_array()) {
      for (const auto& item : sm->items()) {
        DefaultModelConfig entry;
        if (ParseDefaultModelJson(item, &entry) && !entry.id.empty() &&
            (entry.sidecar || !entry.path.empty())) {
          cfg.startup_models.push_back(std::move(entry));
        }
      }
    } else if (cfg.default_model.configured &&
               (!cfg.default_model.path.empty() || cfg.default_model.sidecar)) {
      cfg.default_model.primary = true;
      cfg.startup_models.push_back(cfg.default_model);
    }
    SyncStartupModels(&cfg);
    *out = std::move(cfg);
    return true;
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error = e.what();
    return false;
  }
}

bool SeedServerConfigIfMissing(const fs::path& path, const ServerConfig& seed,
                               std::string* error) {
  std::error_code ec;
  if (fs::exists(path, ec))
    return true;
  return WritePrivateFileAtomic(path, ServerConfigToJson(seed).dump(), error);
}

fs::path ActiveConfigPath() {
  std::lock_guard<std::mutex> lock(g_rt.mu);
  return ActiveConfigPathLocked();
}

void InitServerRuntime(const fs::path& config_path, int running_port,
                       const fs::path& cache_disk_dir,
                       std::size_t cache_disk_bytes, bool cli_api_key_active) {
  std::lock_guard<std::mutex> lock(g_rt.mu);
  g_rt.config_path = config_path;
  g_rt.running_port = running_port > 0 ? running_port : 8741;
  g_rt.cache_disk_dir = cache_disk_dir;
  g_rt.cache_disk_bytes = cache_disk_bytes;
  g_rt.cli_api_key_active = cli_api_key_active;
  g_rt.cfg = ServerConfig{};
  g_rt.cfg.port = g_rt.running_port;
  if (!config_path.empty()) {
    ServerConfig loaded;
    if (LoadServerConfigFile(config_path, &loaded)) {
      g_rt.cfg = std::move(loaded);
    }
  }
}

int GetRunningPort() {
  std::lock_guard<std::mutex> lock(g_rt.mu);
  return g_rt.running_port;
}

fs::path GetConfiguredCacheDiskDir() {
  std::lock_guard<std::mutex> lock(g_rt.mu);
  if (!g_rt.cache_disk_dir.empty())
    return g_rt.cache_disk_dir;
  return ResolveCacheRoot();
}

std::size_t GetConfiguredCacheDiskBytes() {
  std::lock_guard<std::mutex> lock(g_rt.mu);
  return g_rt.cache_disk_bytes;
}

bool IsWebAuthEnabled() {
  std::lock_guard<std::mutex> lock(g_rt.mu);
  return g_rt.cfg.web_auth_enabled && !g_rt.cfg.web_password_hash.empty();
}

bool CheckWebAuth(const HttpRequest& req) {
  ServerConfig cfg;
  {
    std::lock_guard<std::mutex> lock(g_rt.mu);
    if (!g_rt.cfg.web_auth_enabled || g_rt.cfg.web_password_hash.empty())
      return true;
    cfg = g_rt.cfg;
  }
  const std::string expected_cookie = ComputeWebSessionToken(cfg);
  const std::string cookie_tok =
      ExtractCookie(req.header("Cookie"), "mbufo_admin_session");
  if (!cookie_tok.empty() && cookie_tok == expected_cookie)
    return true;

  const std::string bearer = ExtractBearerToken(req.header("Authorization"));
  if (!bearer.empty() &&
      HashSecret(cfg.web_password_salt, bearer) == cfg.web_password_hash) {
    return true;
  }
  const std::string hdr_pw = req.header("X-Admin-Password");
  if (!hdr_pw.empty() &&
      HashSecret(cfg.web_password_salt, hdr_pw) == cfg.web_password_hash) {
    return true;
  }
  return false;
}

bool IsApiAuthEnabled() {
  std::lock_guard<std::mutex> lock(g_rt.mu);
  if (!g_rt.cfg.api_auth_enabled)
    return false;
  if (g_rt.cfg.api_auth_share_web_password)
    return !g_rt.cfg.web_password_hash.empty();
  return !g_rt.cfg.api_key_hash.empty();
}

bool CheckApiAuth(const HttpRequest& req) {
  ServerConfig cfg;
  {
    std::lock_guard<std::mutex> lock(g_rt.mu);
    if (!g_rt.cfg.api_auth_enabled)
      return true;
    cfg = g_rt.cfg;
  }
  std::string supplied = ExtractBearerToken(req.header("Authorization"));
  if (supplied.empty())
    supplied = TrimOws(req.header("x-api-key"));
  if (supplied.empty())
    return false;

  if (cfg.api_auth_share_web_password) {
    return !cfg.web_password_hash.empty() &&
           HashSecret(cfg.web_password_salt, supplied) == cfg.web_password_hash;
  }
  return !cfg.api_key_hash.empty() &&
         HashSecret(cfg.api_key_salt, supplied) == cfg.api_key_hash;
}

HttpResponse HandleAuthStatus(const HttpRequest& req) {
  bool web_enabled = false;
  bool api_enabled = false;
  bool web_set = false;
  {
    std::lock_guard<std::mutex> lock(g_rt.mu);
    web_set = !g_rt.cfg.web_password_hash.empty();
    web_enabled = g_rt.cfg.web_auth_enabled && web_set;
    api_enabled =
        g_rt.cfg.api_auth_enabled &&
        (g_rt.cfg.api_auth_share_web_password ? web_set
                                              : !g_rt.cfg.api_key_hash.empty());
  }
  const bool authenticated = !web_enabled || CheckWebAuth(req);
  json::Value resp = json::Value::object();
  resp["web_auth_enabled"] = web_enabled;
  resp["api_auth_enabled"] = api_enabled;
  resp["authenticated"] = authenticated;
  return OkJson(std::move(resp));
}

HttpResponse HandleAuthLogin(const HttpRequest& req) {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return ErrJson(400, "Bad Request", e.what(), "parse_error");
  }
  const std::string password =
      body.is_object() ? body.member_str("password") : "";
  ServerConfig cfg;
  {
    std::lock_guard<std::mutex> lock(g_rt.mu);
    cfg = g_rt.cfg;
  }
  if (!cfg.web_auth_enabled || cfg.web_password_hash.empty()) {
    json::Value resp = json::Value::object();
    resp["authenticated"] = true;
    resp["web_auth_enabled"] = false;
    return OkJson(std::move(resp));
  }
  if (HashSecret(cfg.web_password_salt, password) != cfg.web_password_hash) {
    return ErrJson(401, "Unauthorized", "Invalid Web UI password",
                   "invalid_password");
  }
  const std::string tok = ComputeWebSessionToken(cfg);
  json::Value resp = json::Value::object();
  resp["authenticated"] = true;
  HttpResponse r = OkJson(std::move(resp));
  r.headers.emplace_back(
      "Set-Cookie", "mbufo_admin_session=" + tok +
                        "; Path=/; HttpOnly; SameSite=Lax; Max-Age=604800");
  return r;
}

HttpResponse HandleAuthLogout(const HttpRequest&) {
  json::Value resp = json::Value::object();
  resp["authenticated"] = false;
  HttpResponse r = OkJson(std::move(resp));
  r.headers.emplace_back(
      "Set-Cookie",
      "mbufo_admin_session=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0");
  return r;
}

HttpResponse HandleGetSettings(const HttpRequest&,
                               const std::string& live_default_id) {
  ServerConfig cfg;
  int running_port = 8741;
  bool cli_api = false;
  fs::path cfg_path;
  fs::path cache_dir;
  std::size_t cache_bytes = 0;
  {
    std::lock_guard<std::mutex> lock(g_rt.mu);
    cfg = g_rt.cfg;
    running_port = g_rt.running_port;
    cli_api = g_rt.cli_api_key_active;
    cfg_path = ActiveConfigPathLocked();
    cache_dir =
        g_rt.cache_disk_dir.empty() ? ResolveCacheRoot() : g_rt.cache_disk_dir;
    cache_bytes = g_rt.cache_disk_bytes;
  }
  json::Value resp = json::Value::object();
  resp["config_path"] = cfg_path.string();
  resp["running_port"] = static_cast<std::size_t>(running_port);
  resp["configured_port"] = static_cast<std::size_t>(cfg.port);
  resp["restart_required"] = (cfg.port != running_port);
  resp["web_auth_enabled"] = cfg.web_auth_enabled;
  resp["web_password_set"] = !cfg.web_password_hash.empty();
  resp["api_auth_enabled"] = cfg.api_auth_enabled;
  resp["api_auth_share_web_password"] = cfg.api_auth_share_web_password;
  resp["api_key_set"] = !cfg.api_key_hash.empty();
  resp["cli_api_key_active"] = cli_api;
  resp["live_default_id"] = live_default_id;
  resp["mcp"] = BuildMcpJson(cfg, true);
  resp["mcp_enabled"] = cfg.mcp_enabled;
  resp["mcp_auth_header"] = cfg.mcp_auth_header;
  resp["mcp_timeout_sec"] = static_cast<std::size_t>(cfg.mcp_timeout_sec);
  resp["mcp_http_port"] = static_cast<std::size_t>(cfg.mcp_http_port);
  resp["mcp_organs"] =
      cfg.mcp_organs.is_object() ? cfg.mcp_organs : json::Value::object();
  resp["default_model"] = DefaultModelToJson(cfg.default_model);
  resp["startup_models"] = StartupModelsToJson(cfg.startup_models);
  resp["cache_disk_dir"] = cache_dir.string();
  resp["cache_disk_bytes"] = static_cast<std::size_t>(cache_bytes);
  return OkJson(std::move(resp));
}

HttpResponse HandleSaveSettings(const HttpRequest& req) {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return ErrJson(400, "Bad Request", e.what(), "parse_error");
  }
  if (!body.is_object()) {
    return ErrJson(400, "Bad Request", "request body must be an object",
                   "invalid_request");
  }

  std::lock_guard<std::mutex> lock(g_rt.mu);
  ServerConfig next = g_rt.cfg;

  if (const auto* pf = body.find("port"); pf != nullptr && pf->is_number()) {
    const int p = static_cast<int>(pf->as_size(0));
    if (p < 1 || p > 65535) {
      return ErrJson(400, "Bad Request", "port must be in 1..65535",
                     "invalid_port");
    }
    next.port = p;
  }

  if (const auto* f = body.find("clear_web_password");
      f != nullptr && f->as_bool(false)) {
    next.web_password_salt.clear();
    next.web_password_hash.clear();
    next.web_auth_enabled = false;
  }
  if (const std::string new_pw = body.member_str("web_password");
      !new_pw.empty()) {
    next.web_password_salt = RandomHex(16);
    next.web_password_hash = HashSecret(next.web_password_salt, new_pw);
  }
  if (const auto* f = body.find("web_auth_enabled");
      f != nullptr && f->is_bool()) {
    next.web_auth_enabled = f->as_bool(false);
  }
  if (next.web_auth_enabled && next.web_password_hash.empty()) {
    return ErrJson(
        400, "Bad Request",
        "Set a Web UI password before enabling Web UI authentication",
        "missing_web_password");
  }

  if (const auto* f = body.find("clear_api_key");
      f != nullptr && f->as_bool(false)) {
    next.api_key_salt.clear();
    next.api_key_hash.clear();
    if (!next.api_auth_share_web_password)
      next.api_auth_enabled = false;
  }
  if (const std::string new_key = body.member_str("api_key");
      !new_key.empty()) {
    next.api_key_salt = RandomHex(16);
    next.api_key_hash = HashSecret(next.api_key_salt, new_key);
  }
  if (const auto* f = body.find("api_auth_share_web_password");
      f != nullptr && f->is_bool()) {
    next.api_auth_share_web_password = f->as_bool(false);
  }
  if (const auto* f = body.find("api_auth_enabled");
      f != nullptr && f->is_bool()) {
    next.api_auth_enabled = f->as_bool(false);
  }
  if (const auto* f = body.find("mcp_enabled");
      f != nullptr && f->is_bool()) {
    next.mcp_enabled = f->as_bool(false);
  }
  if (const auto* ah = body.find("mcp_auth_header");
      ah != nullptr && ah->is_string()) {
    next.mcp_auth_header = ah->str();
  }
  if (const auto* tf = body.find("mcp_timeout_sec");
      tf != nullptr && tf->is_number()) {
    const int t = static_cast<int>(tf->as_size(0));
    if (t < 10 || t > 3600) {
      return ErrJson(400, "Bad Request",
                     "mcp_timeout_sec must be between 10 and 3600",
                     "invalid_mcp_timeout");
    }
    next.mcp_timeout_sec = t;
  }
  if (const auto* mcp = body.find("mcp"); mcp != nullptr && mcp->is_object()) {
    if (const auto* f = mcp->find("enabled"); f != nullptr && f->is_bool())
      next.mcp_enabled = f->as_bool(false);
    if (const auto* f = mcp->find("video_enabled");
        f != nullptr && f->is_bool())
      next.mcp_video_enabled = f->as_bool(false);
    if (const auto* ah = mcp->find("auth_header");
        ah != nullptr && ah->is_string())
      next.mcp_auth_header = ah->str();
    if (const auto* tf = mcp->find("timeout_sec");
        tf != nullptr && tf->is_number()) {
      const int t = static_cast<int>(tf->as_size(0));
      if (t < 10 || t > 3600) {
        return ErrJson(400, "Bad Request",
                       "mcp.timeout_sec must be between 10 and 3600",
                       "invalid_mcp_timeout");
      }
      next.mcp_timeout_sec = t;
    }
    if (const auto* org = mcp->find("organs"); org != nullptr) {
      json::Value clean_organs;
      std::string oerr;
      if (!ValidateAndNormalizeMcpOrgans(*org, ActiveConfigPathLocked(),
                                         &clean_organs, &oerr)) {
        return ErrJson(400, "Bad Request", oerr, "invalid_mcp_organs");
      }
      next.mcp_organs = std::move(clean_organs);
    }
  }
  if (const auto* top_org = body.find("mcp_organs"); top_org != nullptr) {
    json::Value clean_organs;
    std::string oerr;
    if (!ValidateAndNormalizeMcpOrgans(*top_org, ActiveConfigPathLocked(),
                                       &clean_organs, &oerr)) {
      return ErrJson(400, "Bad Request", oerr, "invalid_mcp_organs");
    }
    next.mcp_organs = std::move(clean_organs);
  }
  if (const auto* card_upd = body.find("mcp_organ_card"); card_upd != nullptr) {
    if (!card_upd->is_object()) {
      return ErrJson(400, "Bad Request", "mcp_organ_card must be an object",
                     "invalid_mcp_organs");
    }
    const std::string cap = card_upd->member_str("capability");
    const std::string mid = card_upd->member_str("model_id");
    if (cap.empty() || mid.empty()) {
      return ErrJson(400, "Bad Request",
                     "mcp_organ_card requires non-empty capability and model_id",
                     "invalid_mcp_organs");
    }
    const bool reset =
        (card_upd->find("reset") != nullptr &&
         card_upd->find("reset")->as_bool(false)) ||
        card_upd->find("params") == nullptr ||
        card_upd->find("params")->is_null();
    json::Value updated =
        next.mcp_organs.is_object() ? next.mcp_organs : json::Value::object();
    json::Value cap_cards = json::Value::object();
    if (const auto* existing_cap = updated.find(cap);
        existing_cap != nullptr && existing_cap->is_object()) {
      for (const auto& [k, v] : existing_cap->members()) {
        if (k != mid)
          cap_cards[k] = v;
      }
    }
    if (!reset) {
      cap_cards[mid] = *card_upd->find("params");
    }
    json::Value rebuilt = json::Value::object();
    for (const auto& [c, cards] : updated.members()) {
      if (c != cap)
        rebuilt[c] = cards;
    }
    if (!cap_cards.members().empty()) {
      rebuilt[cap] = std::move(cap_cards);
    }
    json::Value clean_organs;
    std::string oerr;
    if (!ValidateAndNormalizeMcpOrgans(rebuilt, ActiveConfigPathLocked(),
                                       &clean_organs, &oerr)) {
      return ErrJson(400, "Bad Request", oerr, "invalid_mcp_organs");
    }
    next.mcp_organs = std::move(clean_organs);
  }
  if (next.api_auth_enabled) {
    if (next.api_auth_share_web_password) {
      if (next.web_password_hash.empty()) {
        return ErrJson(
            400, "Bad Request",
            "Set a Web UI password before sharing it with /v1/* API auth",
            "missing_web_password");
      }
    } else if (next.api_key_hash.empty()) {
      return ErrJson(400, "Bad Request",
                     "Set an API Key before enabling /v1/* API authentication",
                     "missing_api_key");
    }
  }

  if (const auto* sm = body.find("startup_models"); sm != nullptr) {
    if (!sm->is_array()) {
      return ErrJson(400, "Bad Request", "startup_models must be an array",
                     "invalid_startup_models");
    }
    std::vector<DefaultModelConfig> parsed_list;
    for (const auto& item : sm->items()) {
      DefaultModelConfig entry;
      if (!ParseDefaultModelJson(item, &entry) || entry.id.empty() ||
          (!entry.sidecar && entry.path.empty())) {
        return ErrJson(
            400, "Bad Request",
            "Each startup_models item requires id and path (or sidecar=true)",
            "invalid_startup_model_item");
      }
      entry.configured = true;
      parsed_list.push_back(std::move(entry));
    }
    next.startup_models = std::move(parsed_list);
  }

  if (const auto* um = body.find("upsert_startup_model"); um != nullptr) {
    DefaultModelConfig entry;
    if (!ParseDefaultModelJson(*um, &entry) || entry.id.empty() ||
        (!entry.sidecar && entry.path.empty())) {
      return ErrJson(400, "Bad Request",
                     "upsert_startup_model requires an object with id and path "
                     "(or sidecar=true)",
                     "invalid_startup_model");
    }
    entry.configured = true;
    const std::string target_id = !um->member_str("target_id").empty()
                                      ? um->member_str("target_id")
                                      : body.member_str("target_id");
    std::size_t match_idx = next.startup_models.size();
    for (std::size_t i = 0; i < next.startup_models.size(); ++i) {
      const auto& cur = next.startup_models[i];
      if (!target_id.empty()) {
        if (cur.id == target_id) {
          match_idx = i;
          break;
        }
      } else if (cur.id == entry.id || (!entry.sidecar && !entry.path.empty() &&
                                        cur.path == entry.path)) {
        match_idx = i;
        break;
      }
    }
    if (um->find("primary") == nullptr &&
        match_idx < next.startup_models.size()) {
      entry.primary = next.startup_models[match_idx].primary;
    }
    if (entry.primary && !entry.sidecar) {
      for (auto& cur : next.startup_models)
        cur.primary = false;
    }
    if (match_idx < next.startup_models.size()) {
      next.startup_models[match_idx] = std::move(entry);
    } else {
      next.startup_models.push_back(std::move(entry));
    }
  }

  if (const std::string rem_id = body.member_str("remove_startup_model");
      !rem_id.empty()) {
    std::erase_if(next.startup_models, [&](const DefaultModelConfig& cur) {
      return cur.id == rem_id;
    });
  }

  if (const std::string prim_id = body.member_str("set_primary_startup_model");
      !prim_id.empty()) {
    bool found = false;
    for (const auto& cur : next.startup_models) {
      if (cur.id == prim_id && !cur.sidecar) {
        found = true;
        break;
      }
    }
    if (!found) {
      return ErrJson(
          400, "Bad Request",
          "set_primary_startup_model must match a non-sidecar startup model",
          "invalid_primary_target");
    }
    for (auto& cur : next.startup_models) {
      cur.primary = (!cur.sidecar && cur.id == prim_id);
    }
  }

  if (const auto* dm = body.find("default_model"); dm != nullptr) {
    DefaultModelConfig parsed_dm;
    if (!ParseDefaultModelJson(*dm, &parsed_dm)) {
      return ErrJson(400, "Bad Request", "default_model must be an object",
                     "invalid_default_model");
    }
    if (parsed_dm.configured && !parsed_dm.sidecar && parsed_dm.path.empty()) {
      return ErrJson(400, "Bad Request", "default_model.path is required",
                     "missing_default_path");
    }
    if (parsed_dm.configured) {
      if (parsed_dm.id.empty()) {
        parsed_dm.id = fs::path(parsed_dm.path).stem().string();
      }
      parsed_dm.primary = true;
      for (auto& cur : next.startup_models)
        cur.primary = false;
      bool replaced = false;
      for (auto& cur : next.startup_models) {
        if (cur.id == parsed_dm.id ||
            (!parsed_dm.sidecar && cur.path == parsed_dm.path)) {
          cur = parsed_dm;
          replaced = true;
          break;
        }
      }
      if (!replaced) {
        next.startup_models.insert(next.startup_models.begin(), parsed_dm);
      }
    }
  }

  SyncStartupModels(&next);

  const fs::path cfg_path = ActiveConfigPathLocked();
  std::string err;
  if (!WritePrivateFileAtomic(cfg_path, ServerConfigToJson(next).dump(),
                              &err)) {
    return ErrJson(500, "Internal Server Error",
                   "Failed writing server_config.json: " + err,
                   "config_write_failed");
  }
  g_rt.cfg = next;

  json::Value resp = json::Value::object();
  resp["saved"] = true;
  resp["config_path"] = cfg_path.string();
  resp["running_port"] = static_cast<std::size_t>(g_rt.running_port);
  resp["configured_port"] = static_cast<std::size_t>(next.port);
  resp["restart_required"] = (next.port != g_rt.running_port);
  resp["web_auth_enabled"] = next.web_auth_enabled;
  resp["web_password_set"] = !next.web_password_hash.empty();
  resp["api_auth_enabled"] = next.api_auth_enabled;
  resp["api_auth_share_web_password"] = next.api_auth_share_web_password;
  resp["api_key_set"] = !next.api_key_hash.empty();
  resp["mcp"] = BuildMcpJson(next, true);
  resp["mcp_enabled"] = next.mcp_enabled;
  resp["mcp_auth_header"] = next.mcp_auth_header;
  resp["mcp_timeout_sec"] = static_cast<std::size_t>(next.mcp_timeout_sec);
  resp["mcp_http_port"] = static_cast<std::size_t>(next.mcp_http_port);
  resp["mcp_organs"] =
      next.mcp_organs.is_object() ? next.mcp_organs : json::Value::object();
  resp["default_model"] = DefaultModelToJson(next.default_model);
  resp["startup_models"] = StartupModelsToJson(next.startup_models);

  HttpResponse r = OkJson(std::move(resp));
  if (next.web_auth_enabled && !next.web_password_hash.empty()) {
    const std::string tok = ComputeWebSessionToken(next);
    r.headers.emplace_back(
        "Set-Cookie", "mbufo_admin_session=" + tok +
                          "; Path=/; HttpOnly; SameSite=Lax; Max-Age=604800");
  }
  return r;
}

HttpResponse HandleServerRestart(const HttpRequest&) {
  int target_port = 8741;
  {
    std::lock_guard<std::mutex> lock(g_rt.mu);
    target_port = g_rt.cfg.port;
  }
  json::Value resp = json::Value::object();
  resp["status"] = "restarting";
  resp["target_port"] = static_cast<std::size_t>(target_port);
  std::thread([]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
#if defined(_WIN32)
    ::raise(SIGTERM);
#else
    ::kill(::getpid(), SIGTERM);
#endif
  }).detach();
  return OkJson(std::move(resp));
}

DiskCacheSnapshot ListDiskCacheOffline(const fs::path& directory,
                                       std::uint64_t capacity_bytes) {
  DiskCacheSnapshot snap;
  snap.directory = directory.string();
  snap.capacity_bytes = capacity_bytes;
  if (directory.empty())
    return snap;
  const fs::path v2_dir = directory / "v2";
  std::error_code ec;
  snap.enabled = fs::exists(v2_dir, ec);
  if (!snap.enabled)
    return snap;

  snap.managed_bytes = SumDirectoryBytes(v2_dir / "manifests") +
                       SumDirectoryBytes(v2_dir / "chunks") +
                       SumDirectoryBytes(v2_dir / "private");

  auto metas = ScanOfflineManifests(directory);
  std::sort(metas.begin(), metas.end(),
            [](const OfflineManifestMeta& a, const OfflineManifestMeta& b) {
              if (a.mtime_epoch != b.mtime_epoch)
                return a.mtime_epoch > b.mtime_epoch;
              return a.checkpoint_id > b.checkpoint_id;
            });
  snap.entries.reserve(metas.size());
  for (auto& m : metas) {
    DiskCacheEntryInfo row;
    row.checkpoint_id = m.checkpoint_id;
    row.lineage_id = m.lineage_id;
    row.manifest_file = std::move(m.filename);
    row.compatibility_hex = std::move(m.compatibility_hex);
    row.token_count = m.token_count;
    row.chunk_count = m.chunk_count;
    row.chunk_bytes = m.chunk_bytes;
    row.private_bytes = m.private_bytes;
    row.manifest_bytes = m.manifest_bytes;
    row.mtime_epoch = m.mtime_epoch;
    row.purpose = std::move(m.purpose);
    row.compatible = false;
    row.invalid = false;
    snap.entries.push_back(std::move(row));
  }
  return snap;
}

DiskCacheDeleteResult DeleteDiskCacheOffline(
    const fs::path& directory, const std::vector<std::uint64_t>& ids,
    bool delete_all, bool delete_incompatible,
    std::string_view active_compatibility) {
  DiskCacheDeleteResult res;
  if (directory.empty())
    return res;
  auto metas = ScanOfflineManifests(directory);

  std::set<std::uint64_t> target_ids(ids.begin(), ids.end());
  auto is_target = [&](const OfflineManifestMeta& m) {
    if (delete_all)
      return true;
    if (delete_incompatible && (active_compatibility.empty() ||
                                m.compatibility_hex != active_compatibility)) {
      return true;
    }
    return target_ids.count(m.checkpoint_id) != 0;
  };

  std::map<std::string, int> chunk_refs;
  std::map<std::string, int> priv_refs;
  for (const auto& m : metas) {
    for (const auto& f : m.chunk_filenames)
      ++chunk_refs[f];
    for (const auto& f : m.private_filenames)
      ++priv_refs[f];
  }

  std::vector<OfflineManifestMeta> removed;
  std::set<std::uint64_t> found_ids;
  for (const auto& m : metas) {
    if (is_target(m)) {
      found_ids.insert(m.checkpoint_id);
      removed.push_back(m);
    }
  }
  if (!delete_all && !delete_incompatible) {
    for (const auto id : ids) {
      if (found_ids.count(id) == 0)
        ++res.not_found;
    }
  }

  const fs::path mf_dir = directory / "v2" / "manifests";
  const fs::path ch_dir = directory / "v2" / "chunks";
  const fs::path pr_dir = directory / "v2" / "private";

  std::error_code ec;
  for (const auto& m : removed) {
    if (fs::remove(mf_dir / m.filename, ec) ||
        !fs::exists(mf_dir / m.filename)) {
      ++res.deleted;
      for (const auto& f : m.chunk_filenames) {
        if (--chunk_refs[f] <= 0)
          fs::remove(ch_dir / f, ec);
      }
      for (const auto& f : m.private_filenames) {
        if (--priv_refs[f] <= 0)
          fs::remove(pr_dir / f, ec);
      }
    }
  }

  res.remaining_managed_bytes = SumDirectoryBytes(mf_dir) +
                                SumDirectoryBytes(ch_dir) +
                                SumDirectoryBytes(pr_dir);
  return res;
}

}  // namespace mbufo::server::admin_ops
