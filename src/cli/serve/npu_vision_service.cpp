#include "src/cli/serve/npu_vision_service.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef __linux__
#include <malloc.h>
#endif

#include "src/core/compute/npu/engine/npu_builtin_ops.hpp"
#include "src/core/compute/npu/engine/npu_paddle_graph.hpp"
#include "src/core/compute/npu/engine/npu_ppocr.hpp"
#include "src/core/compute/npu/engine/npu_vlm_lm.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"
#include "src/core/compute/npu/npu_servable.hpp"
#include "src/core/image.hpp"
#include "src/core/json.hpp"
#include "src/models/qwen3_asr/bpe.hpp"
#include "src/models/qwen3_asr/tokenizer.hpp"

namespace mbufo::server {
namespace {

namespace fs = std::filesystem;
namespace npu = mbufo::core::npu;
namespace eng = mbufo::core::npu::engine;
using mbufo::models::qwen3_asr::tokenization::BpeTokenizer;
using mbufo::models::qwen3_asr::tokenization::TokenId;

struct ModelSpec {
  enum class Kind {
    kPpOcr,
    kGotOcr,
    kInternVl,
    kQwen3Vl,
    kQwen35,
    kSiglip,
  };
  std::string id;
  std::string display_name;
  std::string task;
  std::string capability;
  Kind kind;
  std::string primary_dir;
  std::string secondary_dir;  // rec_dir for PP-OCR, or vision graph_dir for VLMs
  std::size_t resident_mib;
  std::string note;
  int image_size{448};
};

std::string HomeDir() {
  if (const char* h = std::getenv("HOME"); h != nullptr && *h != '\0')
    return h;
  return "/home/dardeaw";
}

std::string VisionRoot() {
  if (const char* v = std::getenv("MBUFO_VISION_MODELS_DIR");
      v != nullptr && *v != '\0')
    return v;
  return "/mnt/nvme-data/vision-models";
}

std::string GraphRefRoot() {
  if (const char* v = std::getenv("MBUFO_VISION_GRAPHS_DIR");
      v != nullptr && *v != '\0')
    return v;
  return HomeDir() + "/testsets/graph_ref";
}

std::vector<ModelSpec> BuildSpecs() {
  const std::string vr = VisionRoot();
  const std::string gr = GraphRefRoot();
  const std::string ppocr_base = HomeDir() + "/models_f04/converted";
  return {
      {
          "ppocrv5-npu",
          "PP-OCRv5 (Det + Rec, NPU+CPU)",
          "ocr",
          "OCR",
          ModelSpec::Kind::kPpOcr,
          ppocr_base + "/ppocrv5_server_det",
          ppocr_base + "/ppocrv5_server_rec",
          250,
          "PaddleOCR v5 text detection + recognition (graph.json + safetensors)",
          960,
      },
      {
          "got-ocr2-npu",
          "GOT-OCR2 (1024px SAM + Qwen2 NPU)",
          "ocr",
          "OCR",
          ModelSpec::Kind::kGotOcr,
          vr + "/got-ocr2-hf",
          gr + "/got_1024",
          1500,
          "GOT-OCR 2.0 document OCR (SAM ViTDet 1024 + Qwen2 Q8 NPU decoder)",
          1024,
      },
      {
          "internvl2.5-1b-npu",
          "InternVL2.5-1B (InternViT + Qwen2.5 NPU)",
          "vision",
          "VISION",
          ModelSpec::Kind::kInternVl,
          vr + "/internvl2_5-1b",
          gr + "/internvl_1b",
          2400,
          "InternVL 2.5 1B multimodal VLM (448px ViT + Qwen2.5-0.5B Q8 NPU)",
          448,
      },
      {
          "qwen3-vl-2b-npu",
          "Qwen3-VL-2B (ViT+DeepStack + Qwen3 NPU)",
          "vision",
          "VISION",
          ModelSpec::Kind::kQwen3Vl,
          vr + "/qwen3-vl-2b",
          gr + "/qwen3vl_2b",
          4200,
          "Qwen3-VL 2B multimodal VLM (448px ViT + DeepStack + M-RoPE Q8 NPU)",
          448,
      },
      {
          "qwen3.5-4b-npu",
          "Qwen3.5-4B (ViT + hybrid GDN LM, NPU)",
          "vision",
          "VISION",
          ModelSpec::Kind::kQwen35,
          vr + "/qwen3.5-4b",
          gr + "/qwen35_4b",
          4600,
          "Qwen3.5 4B multimodal VLM (448px ViT + Qwen3.5 hybrid LM Q4NX NPU)",
          448,
      },
      {
          "siglip-base-npu",
          "SigLIP-Base-224 (NPU Image Embedding)",
          "embedding",
          "EMBEDDING",
          ModelSpec::Kind::kSiglip,
          gr + "/siglip_base_real",
          vr + "/siglip-base",
          420,
          "SigLIP base 224px image embedding encoder (768-dim, /v1/embeddings)",
          224,
      },
      {
          "siglip-so400m-npu",
          "SigLIP-SO400M-384 (NPU Image Embedding)",
          "embedding",
          "EMBEDDING",
          ModelSpec::Kind::kSiglip,
          gr + "/siglip_so400m_real",
          vr + "/siglip-so400m",
          1750,
          "SigLIP SO400M 384px image embedding encoder (1152-dim, /v1/embeddings)",
          384,
      },
  };
}

bool SpecAvailableOnDisk(const ModelSpec& sp) {
  std::error_code ec;
  if (sp.kind == ModelSpec::Kind::kPpOcr) {
    return fs::exists(fs::path(sp.primary_dir) / "graph.json", ec) &&
           fs::exists(fs::path(sp.secondary_dir) / "graph.json", ec);
  }
  if (sp.kind == ModelSpec::Kind::kSiglip) {
    return fs::exists(fs::path(sp.primary_dir) / "graph.json", ec);
  }
  const bool has_weights =
      fs::exists(fs::path(sp.primary_dir) / "model.safetensors", ec) ||
      fs::exists(fs::path(sp.primary_dir) / "model.safetensors.index.json", ec);
  return has_weights &&
         fs::exists(fs::path(sp.secondary_dir) / "graph.json", ec);
}

std::size_t DirSizeMib(const fs::path& p) {
  std::error_code ec;
  if (!fs::exists(p, ec)) return 0;
  std::uintmax_t bytes = 0;
  for (fs::recursive_directory_iterator it(p, ec), end; !ec && it != end;
       it.increment(ec)) {
    std::error_code fec;
    if (it->is_regular_file(fec)) bytes += it->file_size(fec);
  }
  return static_cast<std::size_t>(bytes >> 20);
}

std::string ReadSmallFile(const fs::path& p, std::size_t max_bytes) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + p.string());
  f.seekg(0, std::ios::end);
  const auto sz = f.tellg();
  if (sz < 0 || static_cast<std::size_t>(sz) > max_bytes) {
    throw std::runtime_error("unexpected file size: " + p.string());
  }
  f.seekg(0, std::ios::beg);
  std::string buf(static_cast<std::size_t>(sz), '\0');
  f.read(buf.data(), sz);
  if (!f) throw std::runtime_error("cannot read " + p.string());
  return buf;
}

bool DecodeBase64(std::string_view in, std::vector<std::uint8_t>* out) {
  static constexpr int kDec[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
      52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
      15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
      41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  };
  out->clear();
  std::uint32_t val = 0;
  int valb = -8;
  for (unsigned char c : in) {
    if (c == '=') break;
    if (c == '\r' || c == '\n' || c == ' ' || c == '\t') continue;
    const int d = kDec[c];
    if (d == -1) return false;
    val = (val << 6) + static_cast<std::uint32_t>(d);
    valb += 6;
    if (valb >= 0) {
      out->push_back(static_cast<std::uint8_t>((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  return !out->empty();
}

/// Bilinear resize RGB8 -> normalized CHW float32 [1, 3, dst_h, dst_w].
std::vector<float> ResizeNormalizeChw(const mbufo::core::Image& img,
                                      int dst_w, int dst_h,
                                      const std::array<float, 3>& mean,
                                      const std::array<float, 3>& stdv) {
  std::vector<float> out(static_cast<std::size_t>(3) * dst_h * dst_w);
  const int sw = static_cast<int>(img.width);
  const int sh = static_cast<int>(img.height);
  if (sw <= 0 || sh <= 0 || img.pixels.size() < static_cast<std::size_t>(sw) * sh * 3) {
    return out;
  }
  const float scale_x = static_cast<float>(sw) / static_cast<float>(dst_w);
  const float scale_y = static_cast<float>(sh) / static_cast<float>(dst_h);
  const std::size_t plane = static_cast<std::size_t>(dst_h) * dst_w;

  for (int y = 0; y < dst_h; ++y) {
    const float sy = std::clamp((static_cast<float>(y) + 0.5F) * scale_y - 0.5F,
                                0.0F, static_cast<float>(sh - 1));
    const int y0 = static_cast<int>(std::floor(sy));
    const int y1 = std::min(y0 + 1, sh - 1);
    const float wy = sy - static_cast<float>(y0);

    for (int x = 0; x < dst_w; ++x) {
      const float sx = std::clamp((static_cast<float>(x) + 0.5F) * scale_x - 0.5F,
                                  0.0F, static_cast<float>(sw - 1));
      const int x0 = static_cast<int>(std::floor(sx));
      const int x1 = std::min(x0 + 1, sw - 1);
      const float wx = sx - static_cast<float>(x0);

      const std::size_t p00 = (static_cast<std::size_t>(y0) * sw + x0) * 3;
      const std::size_t p01 = (static_cast<std::size_t>(y0) * sw + x1) * 3;
      const std::size_t p10 = (static_cast<std::size_t>(y1) * sw + x0) * 3;
      const std::size_t p11 = (static_cast<std::size_t>(y1) * sw + x1) * 3;
      const std::size_t idx = static_cast<std::size_t>(y) * dst_w + x;

      for (int c = 0; c < 3; ++c) {
        const float v0 = static_cast<float>(img.pixels[p00 + c]) * (1.0F - wx) +
                         static_cast<float>(img.pixels[p01 + c]) * wx;
        const float v1 = static_cast<float>(img.pixels[p10 + c]) * (1.0F - wx) +
                         static_cast<float>(img.pixels[p11 + c]) * wx;
        const float v = (v0 * (1.0F - wy) + v1 * wy) / 255.0F;
        out[static_cast<std::size_t>(c) * plane + idx] = (v - mean[c]) / stdv[c];
      }
    }
  }
  return out;
}

/// Builds Qwen3-VL [1, 784, 1536] spatial-merged patches from normalized [3, 448, 448] CHW.
std::vector<float> MakeQwen3VlPatches(const std::vector<float>& chw448) {
  constexpr int S = 448;
  constexpr int P = 16;
  constexpr int G = S / P;  // 28
  constexpr int M = 2;
  constexpr int MB = G / M;  // 14
  constexpr int N = G * G;   // 784
  constexpr int Kp = 3 * 2 * P * P;  // 1536
  std::vector<float> out(static_cast<std::size_t>(N) * Kp);
  const std::size_t plane = static_cast<std::size_t>(S) * S;

  std::size_t patch_idx = 0;
  for (int by = 0; by < MB; ++by) {
    for (int bx = 0; bx < MB; ++bx) {
      for (int my = 0; my < M; ++my) {
        for (int mx = 0; mx < M; ++mx) {
          const int y0 = (by * M + my) * P;
          const int x0 = (bx * M + mx) * P;
          float* dst = out.data() + patch_idx * Kp;
          for (int c = 0; c < 3; ++c) {
            for (int t = 0; t < 2; ++t) {
              for (int py = 0; py < P; ++py) {
                for (int px = 0; px < P; ++px) {
                  const std::size_t src_idx =
                      static_cast<std::size_t>(c) * plane +
                      static_cast<std::size_t>(y0 + py) * S + (x0 + px);
                  const std::size_t d_idx =
                      (((static_cast<std::size_t>(c) * 2 + t) * P + py) * P) + px;
                  dst[d_idx] = chw448[src_idx];
                }
              }
            }
          }
          ++patch_idx;
        }
      }
    }
  }
  return out;
}

struct UnifiedBpe {
  std::unique_ptr<BpeTokenizer> bpe;
  std::unordered_set<std::uint32_t> special_ids;

  [[nodiscard]] std::vector<TokenId> Encode(std::string_view s) const {
    return bpe->Encode(s);
  }
  [[nodiscard]] std::string Decode(std::span<const TokenId> ids) const {
    std::vector<TokenId> filtered;
    filtered.reserve(ids.size());
    for (TokenId id : ids) {
      if (!special_ids.contains(id)) filtered.push_back(id);
    }
    return bpe->Decode(filtered);
  }
};

bool LoadUnifiedBpe(const fs::path& dir, UnifiedBpe* out, std::string* error) {
  try {
    const fs::path tok_json = dir / "tokenizer.json";
    if (fs::exists(tok_json) && !fs::exists(dir / "vocab.json")) {
      const json::Value root = json::parse(ReadSmallFile(tok_json, 64U << 20U));
      const json::Value* model = root.find("model");
      if (model == nullptr || !model->is_object()) {
        throw std::runtime_error("tokenizer.json missing model");
      }
      const json::Value* vocab = model->find("vocab");
      const json::Value* merges_val = model->find("merges");
      if (vocab == nullptr || !vocab->is_object() || merges_val == nullptr ||
          !merges_val->is_array()) {
        throw std::runtime_error("tokenizer.json missing vocab/merges");
      }
      std::size_t max_id = 0;
      for (const auto& [sym, idv] : vocab->members()) {
        (void)sym;
        max_id = std::max(max_id, idv.as_size());
      }
      if (const json::Value* added = root.find("added_tokens");
          added != nullptr && added->is_array()) {
        for (const auto& item : added->items()) {
          if (item.is_object()) {
            if (const json::Value* iv = item.find("id");
                iv != nullptr && iv->is_number()) {
              max_id = std::max(max_id, iv->as_size());
            }
          }
        }
      }
      std::vector<std::string> tokens(max_id + 1U);
      for (const auto& [sym, idv] : vocab->members()) {
        tokens[idv.as_size()] = sym;
      }
      std::unordered_map<std::string, TokenId> specials;
      std::unordered_set<std::uint32_t> special_ids;
      if (const json::Value* added = root.find("added_tokens");
          added != nullptr && added->is_array()) {
        for (const auto& item : added->items()) {
          if (!item.is_object()) continue;
          const std::size_t id = item.find("id")->as_size();
          const std::string content = item.member_str("content");
          tokens[id] = content;
          specials[content] = static_cast<TokenId>(id);
          const json::Value* sp = item.find("special");
          if (sp != nullptr && sp->is_bool() && sp->as_bool()) {
            special_ids.insert(static_cast<std::uint32_t>(id));
          }
        }
      }
      for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i].empty()) tokens[i] = "<|gap_" + std::to_string(i) + "|>";
      }
      std::vector<std::string> merges;
      merges.reserve(merges_val->items().size());
      for (const auto& mv : merges_val->items()) {
        if (mv.is_string()) {
          merges.push_back(mv.str());
        } else if (mv.is_array() && mv.items().size() == 2) {
          merges.push_back(mv.items()[0].str() + " " + mv.items()[1].str());
        }
      }
      std::string bpe_err;
      auto bpe = BpeTokenizer::CreateFromVocabulary(
          tokens, merges, specials, &bpe_err, {.eager_decoded_tokens = false});
      if (!bpe) throw std::runtime_error(bpe_err);
      out->bpe = std::move(bpe);
      out->special_ids = std::move(special_ids);
      return true;
    }

    // vocab.json + merges.txt + tokenizer_config.json
    const json::Value vocab =
        json::parse(ReadSmallFile(dir / "vocab.json", 32U << 20U));
    const json::Value tcfg =
        json::parse(ReadSmallFile(dir / "tokenizer_config.json", 4U << 20U));
    std::size_t max_id = 0;
    for (const auto& [sym, idv] : vocab.members()) {
      (void)sym;
      max_id = std::max(max_id, idv.as_size());
    }
    const json::Value* dec = tcfg.find("added_tokens_decoder");
    if (dec != nullptr && dec->is_object()) {
      for (const auto& [id_s, spec] : dec->members()) {
        (void)spec;
        max_id = std::max(max_id, static_cast<std::size_t>(std::stoul(id_s)));
      }
    }
    std::vector<std::string> tokens(max_id + 1U);
    for (const auto& [sym, idv] : vocab.members()) {
      tokens[idv.as_size()] = sym;
    }
    std::unordered_map<std::string, TokenId> specials;
    std::unordered_set<std::uint32_t> special_ids;
    if (dec != nullptr && dec->is_object()) {
      for (const auto& [id_s, spec] : dec->members()) {
        const std::size_t id = std::stoul(id_s);
        const std::string content = spec.member_str("content");
        tokens[id] = content;
        specials[content] = static_cast<TokenId>(id);
        const json::Value* sp = spec.find("special");
        if (sp != nullptr && sp->is_bool() && sp->as_bool()) {
          special_ids.insert(static_cast<std::uint32_t>(id));
        }
      }
    }
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      if (tokens[i].empty()) tokens[i] = "<|gap_" + std::to_string(i) + "|>";
    }
    std::vector<std::string> merges;
    {
      std::ifstream mf(dir / "merges.txt");
      if (!mf) throw std::runtime_error("cannot open merges.txt");
      std::string line;
      while (std::getline(mf, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty() && !line.starts_with('#')) merges.push_back(line);
      }
    }
    std::string bpe_err;
    auto bpe = BpeTokenizer::CreateFromVocabulary(
        tokens, merges, specials, &bpe_err, {.eager_decoded_tokens = false});
    if (!bpe) throw std::runtime_error(bpe_err);
    out->bpe = std::move(bpe);
    out->special_ids = std::move(special_ids);
    return true;
  } catch (const std::exception& e) {
    if (error != nullptr) *error = e.what();
    return false;
  }
}

void BuildQwen3VlMrope(std::size_t pre_text_len, int grid_hw,
                       std::size_t post_text_len, std::size_t max_new,
                       std::vector<float>* cs, std::vector<float>* sn,
                       std::size_t* total_rows) {
  constexpr std::size_t kHd = 128;
  constexpr std::size_t kHalf = kHd / 2;
  constexpr float kTheta = 5000000.0F;
  const std::size_t img_len = static_cast<std::size_t>(grid_hw) * grid_hw;
  const std::size_t rows = pre_text_len + img_len + post_text_len + max_new + 8;
  *total_rows = rows;
  cs->assign(rows * kHalf, 0.0F);
  sn->assign(rows * kHalf, 0.0F);

  std::array<float, kHalf> inv_freq{};
  for (std::size_t k = 0; k < kHalf; ++k) {
    inv_freq[k] = 1.0F / std::pow(kTheta, (2.0F * static_cast<float>(k)) /
                                              static_cast<float>(kHd));
  }

  auto write_row = [&](std::size_t row, int pt, int ph, int pw) {
    float* c_dst = cs->data() + row * kHalf;
    float* s_dst = sn->data() + row * kHalf;
    for (std::size_t k = 0; k < kHalf; ++k) {
      int pos = pt;
      if (k < 60) {
        if (k % 3 == 1) pos = ph;
        else if (k % 3 == 2) pos = pw;
      }
      const float ang = static_cast<float>(pos) * inv_freq[k];
      c_dst[k] = std::cos(ang);
      s_dst[k] = std::sin(ang);
    }
  };

  std::size_t r = 0;
  int cur_pos = 0;
  for (std::size_t i = 0; i < pre_text_len; ++i) {
    write_row(r++, cur_pos, cur_pos, cur_pos);
    ++cur_pos;
  }
  for (int h = 0; h < grid_hw; ++h) {
    for (int w = 0; w < grid_hw; ++w) {
      write_row(r++, cur_pos, cur_pos + h, cur_pos + w);
    }
  }
  cur_pos += grid_hw;
  while (r < rows) {
    write_row(r++, cur_pos, cur_pos, cur_pos);
    ++cur_pos;
  }
}

}  // namespace

struct LoadedInstance {
  ModelSpec spec;
  std::unique_ptr<eng::PpOcrEngine> ppocr;
  std::shared_ptr<const eng::PaddleGraph> vision_graph;
  std::unique_ptr<eng::VlmLanguageModel> vlm_lm;
  UnifiedBpe tokenizer;
};

struct NpuVisionService::Impl {
  mutable std::mutex mu;
  bool infra_ready{false};
  eng::NpuOpLibrary op_lib;
  eng::HrxNpuRuntime hrx_rt;
  npu::NpuQuantGemmEngine quant_engine;
  std::map<std::string, std::unique_ptr<LoadedInstance>> loaded;

  bool EnsureInfra(std::string* error) {
    if (infra_ready) return true;
    eng::RegisterBuiltinOps(&op_lib);
    if (!hrx_rt.Init(error)) return false;
    if (!quant_engine.Init("/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm", error)) {
      return false;
    }
    infra_ready = true;
    return true;
  }

  LoadedInstance* FindLoaded(const std::string& requested,
                             std::string_view wanted_task_or_empty) {
    if (!requested.empty()) {
      auto it = loaded.find(requested);
      return it == loaded.end() ? nullptr : it->second.get();
    }
    for (auto& [id, inst] : loaded) {
      (void)id;
      if (wanted_task_or_empty.empty() || inst->spec.task == wanted_task_or_empty) {
        return inst.get();
      }
    }
    return nullptr;
  }
};

NpuVisionService::~NpuVisionService() = default;

NpuVisionService::Impl* NpuVisionService::impl() const {
  static Impl* s = new Impl();
  return s;
}

NpuVisionService& GlobalNpuVisionService() {
  static NpuVisionService svc;
  return svc;
}

std::vector<NpuVisionCatalogEntry> NpuVisionService::DiscoverModels() const {
  std::vector<NpuVisionCatalogEntry> out;
  for (const auto& sp : BuildSpecs()) {
    if (!SpecAvailableOnDisk(sp)) continue;
    NpuVisionCatalogEntry e;
    e.id = sp.id;
    e.display_name = sp.display_name;
    e.task = sp.task;
    e.capability = sp.capability;
    e.path = sp.primary_dir;
    e.note = sp.note;
    e.resident_mib = sp.resident_mib;
    e.disk_mib = DirSizeMib(sp.primary_dir) +
                 (sp.kind == ModelSpec::Kind::kSiglip ? 0 : DirSizeMib(sp.secondary_dir));
    out.push_back(std::move(e));
  }
  return out;
}

bool NpuVisionService::IsKnown(const std::string& id) const {
  for (const auto& sp : BuildSpecs()) {
    if (sp.id == id) return true;
  }
  return false;
}

bool NpuVisionService::IsLoaded(const std::string& id) const {
  std::lock_guard lock(impl()->mu);
  return impl()->loaded.contains(id);
}

std::vector<NpuVisionCatalogEntry> NpuVisionService::LoadedModels() const {
  std::lock_guard lock(impl()->mu);
  std::vector<NpuVisionCatalogEntry> out;
  for (const auto& [id, inst] : impl()->loaded) {
    (void)id;
    NpuVisionCatalogEntry e;
    e.id = inst->spec.id;
    e.display_name = inst->spec.display_name;
    e.task = inst->spec.task;
    e.capability = inst->spec.capability;
    e.path = inst->spec.primary_dir;
    e.note = inst->spec.note;
    e.resident_mib = inst->spec.resident_mib;
    out.push_back(std::move(e));
  }
  return out;
}

bool NpuVisionService::Load(const std::string& id, std::string* error) {
  std::lock_guard lock(impl()->mu);
  if (impl()->loaded.contains(id)) return true;

  ModelSpec spec;
  bool found = false;
  for (const auto& sp : BuildSpecs()) {
    if (sp.id == id) {
      spec = sp;
      found = true;
      break;
    }
  }
  if (!found) {
    if (error != nullptr) *error = "unknown NPU vision/ocr model: " + id;
    return false;
  }
  if (!SpecAvailableOnDisk(spec)) {
    if (error != nullptr) *error = "model weights/graph missing on disk for " + id;
    return false;
  }
  if (!impl()->EnsureInfra(error)) return false;

  auto inst = std::make_unique<LoadedInstance>();
  inst->spec = spec;

  if (spec.kind == ModelSpec::Kind::kPpOcr) {
    eng::PpOcrOptions opt;
    opt.det_run.runtime = &impl()->hrx_rt;
    opt.det_run.npu_attention_min_tokens = 600;
    opt.rec_run.runtime = &impl()->hrx_rt;
    opt.rec_run.npu_attention_min_tokens = 600;
    inst->ppocr = eng::PpOcrEngine::Load(spec.primary_dir, spec.secondary_dir,
                                         &impl()->op_lib, opt, error);
    if (!inst->ppocr) return false;
  } else if (spec.kind == ModelSpec::Kind::kSiglip) {
    inst->vision_graph = eng::PaddleGraph::Load(spec.primary_dir, error);
    if (!inst->vision_graph) return false;
  } else {
    inst->vision_graph = eng::PaddleGraph::Load(spec.secondary_dir, error);
    if (!inst->vision_graph) return false;
    if (!LoadUnifiedBpe(spec.primary_dir, &inst->tokenizer, error)) return false;

    eng::VlmLmConfig cfg;
    if (spec.kind == ModelSpec::Kind::kGotOcr) {
      cfg.core.layers_prefix = "language_model.model.layers";
      cfg.core.norm_key = "language_model.model.norm.weight";
      cfg.core.layers = 24;
      cfg.core.hidden = 1024;
      cfg.core.inter = 2816;
      cfg.core.n_heads = 16;
      cfg.core.n_kv_heads = 16;
      cfg.core.head_dim = 64;
      cfg.core.rms_eps = 1e-6F;
      cfg.core.rope_theta = 1e6F;
      cfg.core.qkv_bias = true;
      cfg.core.qk_norm = false;
      cfg.core.max_seq = 2048;
      cfg.embed_name = "language_model.model.embed_tokens.weight";
      cfg.head_name = "";
      cfg.vocab = 151860;
      cfg.mode = npu::NpuQuantMode::kQ8Bfp16;
      cfg.eos = {151645, 151643};
    } else if (spec.kind == ModelSpec::Kind::kInternVl) {
      cfg.core.layers_prefix = "language_model.model.layers";
      cfg.core.norm_key = "language_model.model.norm.weight";
      cfg.core.layers = 24;
      cfg.core.hidden = 896;
      cfg.core.inter = 4864;
      cfg.core.n_heads = 14;
      cfg.core.n_kv_heads = 2;
      cfg.core.head_dim = 64;
      cfg.core.rms_eps = 1e-6F;
      cfg.core.rope_theta = 1e6F;
      cfg.core.qkv_bias = true;
      cfg.core.qk_norm = false;
      cfg.core.max_seq = 2048;
      cfg.embed_name = "language_model.model.embed_tokens.weight";
      cfg.head_name = "language_model.lm_head.weight";
      cfg.vocab = 151674;
      cfg.mode = npu::NpuQuantMode::kQ8Bfp16;
      cfg.eos = {151645, 151643};
    } else if (spec.kind == ModelSpec::Kind::kQwen3Vl) {
      cfg.core.layers_prefix = "model.language_model.layers";
      cfg.core.norm_key = "model.language_model.norm.weight";
      cfg.core.layers = 28;
      cfg.core.hidden = 2048;
      cfg.core.inter = 6144;
      cfg.core.n_heads = 16;
      cfg.core.n_kv_heads = 8;
      cfg.core.head_dim = 128;
      cfg.core.rms_eps = 1e-6F;
      cfg.core.rope_theta = 5000000.0F;
      cfg.core.qkv_bias = false;
      cfg.core.qk_norm = true;
      cfg.core.max_seq = 2048;
      cfg.embed_name = "model.language_model.embed_tokens.weight";
      cfg.head_name = "";
      cfg.vocab = 151936;
      cfg.mode = npu::NpuQuantMode::kQ8Bfp16;
      cfg.eos = {151645, 151643};
    } else if (spec.kind == ModelSpec::Kind::kQwen35) {
      cfg.core.layers_prefix = "model.language_model.layers";
      cfg.core.norm_key = "model.language_model.norm.weight";
      cfg.core.layers = 32;
      cfg.core.hidden = 2560;
      cfg.core.inter = 9216;
      cfg.core.n_heads = 16;
      cfg.core.n_kv_heads = 4;
      cfg.core.head_dim = 256;
      cfg.core.rms_eps = 1e-6F;
      cfg.core.rope_theta = 10000000.0F;
      cfg.core.qkv_bias = false;
      cfg.core.qk_norm = true;
      cfg.core.max_seq = 4096;
      cfg.core.layer_types = {
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention"};
      cfg.core.gdn_num_k_heads = 16;
      cfg.core.gdn_num_v_heads = 32;
      cfg.core.gdn_key_dim = 128;
      cfg.core.gdn_val_dim = 128;
      cfg.core.gdn_conv_kernel = 4;
      cfg.core.rotary_factor = 0.25F;
      cfg.core.attn_output_gate = true;
      cfg.core.rms_zero_centered = true;
      cfg.embed_name = "model.language_model.embed_tokens.weight";
      cfg.head_name = "";
      cfg.vocab = 248320;
      cfg.mode = npu::NpuQuantMode::kQ4Q4nx;
      cfg.eos = {248044, 248046};
    }
    inst->vlm_lm = std::make_unique<eng::VlmLanguageModel>();
    if (!inst->vlm_lm->Open(spec.primary_dir, &impl()->quant_engine, std::move(cfg), error)) {
      return false;
    }
  }

  impl()->loaded[id] = std::move(inst);
  return true;
}

bool NpuVisionService::Unload(const std::string& id, std::string* error) {
  std::lock_guard lock(impl()->mu);
  auto it = impl()->loaded.find(id);
  if (it == impl()->loaded.end()) {
    if (error != nullptr) *error = "model not loaded: " + id;
    return false;
  }
  impl()->loaded.erase(it);
#ifdef __linux__
  malloc_trim(0);
#endif
  return true;
}

bool NpuVisionService::LoadImageSpec(std::string_view spec,
                                     std::vector<std::uint8_t>* bytes,
                                     std::string* error) {
  while (!spec.empty() && (spec.front() == ' ' || spec.front() == '\t'))
    spec.remove_prefix(1);
  if (spec.empty()) {
    if (error != nullptr) *error = "empty image specification";
    return false;
  }
  try {
    if (spec.starts_with("data:") || spec.starts_with("http://") ||
        spec.starts_with("https://")) {
      mbufo::core::ImageReadBudget budget;
      budget.accepts_images = true;
      *bytes = mbufo::core::ReadImageUrl(spec, budget);
      return !bytes->empty();
    }
    std::error_code ec;
    if (spec.size() < 4096 && fs::exists(fs::path(spec), ec)) {
      *bytes = mbufo::core::ReadImageFile(fs::path(spec));
      return !bytes->empty();
    }
    if (DecodeBase64(spec, bytes)) return true;
    if (error != nullptr) *error = "invalid image path, URL, or base64 payload";
    return false;
  } catch (const std::exception& e) {
    if (error != nullptr) *error = e.what();
    return false;
  }
}

namespace {

bool RunVlmInference(LoadedInstance& inst, eng::NpuOpLibrary& lib,
                     eng::HrxNpuRuntime& rt,
                     std::span<const std::uint8_t> image_bytes,
                     std::string_view prompt, std::size_t max_tokens,
                     std::string* reply_text, std::size_t* prompt_tokens,
                     std::size_t* completion_tokens, std::string* error) {
  mbufo::core::Image img = mbufo::core::DecodeImage(image_bytes);
  eng::PaddleRunOptions run_opt;
  run_opt.runtime = &rt;
  run_opt.npu_attention_min_tokens = 600;
  eng::PaddleGraphRunner vis_runner(inst.vision_graph, &lib, run_opt);

  std::vector<eng::PaddleTensor> vis_out;
  eng::PaddleTensor x_in;

  if (inst.spec.kind == ModelSpec::Kind::kGotOcr) {
    x_in.shape = {1, 3, 1024, 1024};
    x_in.data = ResizeNormalizeChw(
        img, 1024, 1024, {0.48145466F, 0.4578275F, 0.40821073F},
        {0.26862954F, 0.26130258F, 0.27577711F});
  } else if (inst.spec.kind == ModelSpec::Kind::kInternVl) {
    x_in.shape = {1, 3, 448, 448};
    x_in.data = ResizeNormalizeChw(
        img, 448, 448, {0.485F, 0.456F, 0.406F}, {0.229F, 0.224F, 0.225F});
  } else {
    x_in.shape = {1, 784, 1536};
    auto chw = ResizeNormalizeChw(img, 448, 448, {0.5F, 0.5F, 0.5F},
                                  {0.5F, 0.5F, 0.5F});
    x_in.data = MakeQwen3VlPatches(chw);
  }

  if (!vis_runner.Run(x_in, &vis_out, error)) return false;
  if (vis_out.empty()) {
    if (error != nullptr) *error = "vision graph returned no outputs";
    return false;
  }

  std::vector<TokenId> pre_ids;
  std::vector<TokenId> post_ids;
  std::size_t img_tok_count = 0;

  const std::string pstr =
      prompt.empty()
          ? (inst.spec.kind == ModelSpec::Kind::kGotOcr
                 ? "OCR: "
                 : "Describe the image and transcribe any visible text.")
          : std::string(prompt);

  if (inst.spec.kind == ModelSpec::Kind::kGotOcr) {
    img_tok_count = 256;
    pre_ids = inst.tokenizer.Encode(
        "<|im_start|>system\nYou should follow the instructions carefully and explain your answers in detail.<|im_end|>\n<|im_start|>user\n<img>");
    post_ids = inst.tokenizer.Encode("</img>\n" + pstr + "<|im_end|>\n<|im_start|>assistant\n");
  } else if (inst.spec.kind == ModelSpec::Kind::kInternVl) {
    img_tok_count = 256;
    pre_ids = inst.tokenizer.Encode(
        "<|im_start|>system\n你是书生·万象，英文名是InternVL，是由上海人工智能实验室、清华大学及多家合作单位联合开发的多模态大语言模型。<|im_end|>\n<|im_start|>user\n<img>");
    post_ids = inst.tokenizer.Encode("</img>\n" + pstr + "<|im_end|>\n<|im_start|>assistant\n");
  } else {
    img_tok_count = 196;
    pre_ids = inst.tokenizer.Encode("<|im_start|>user\n<|vision_start|>");
    post_ids = inst.tokenizer.Encode(
        "<|vision_end|>" + pstr + "<|im_end|>\n<|im_start|>assistant\n");
  }

  const std::size_t H = inst.spec.kind == ModelSpec::Kind::kGotOcr
                            ? 1024
                            : (inst.spec.kind == ModelSpec::Kind::kInternVl
                                   ? 896
                                   : (inst.spec.kind == ModelSpec::Kind::kQwen35 ? 2560 : 2048));
  if (vis_out[0].data.size() < img_tok_count * H) {
    if (error != nullptr) *error = "vision output size mismatch";
    return false;
  }

  const std::size_t T = pre_ids.size() + img_tok_count + post_ids.size();
  const std::size_t cap_new = std::clamp<std::size_t>(
      max_tokens == 0 ? 512 : max_tokens, 1, 2048 - std::min<std::size_t>(T + 8, 2040));

  std::vector<float> prompt_rows;
  prompt_rows.reserve(T * H);
  {
    const auto e_pre = inst.vlm_lm->Embed(pre_ids);
    prompt_rows.insert(prompt_rows.end(), e_pre.begin(), e_pre.end());
    prompt_rows.insert(prompt_rows.end(), vis_out[0].data.begin(),
                       vis_out[0].data.begin() + img_tok_count * H);
    const auto e_post = inst.vlm_lm->Embed(post_ids);
    prompt_rows.insert(prompt_rows.end(), e_post.begin(), e_post.end());
  }

  if (inst.spec.kind == ModelSpec::Kind::kQwen3Vl) {
    std::vector<float> cs, sn;
    std::size_t rope_rows = 0;
    BuildQwen3VlMrope(pre_ids.size(), 14, post_ids.size(), cap_new, &cs, &sn,
                      &rope_rows);
    inst.vlm_lm->SetRope(std::move(cs), std::move(sn), rope_rows);
    static constexpr std::array<std::size_t, 3> kDsLayers = {0, 1, 2};
    for (std::size_t k = 0; k < 3; ++k) {
      if (1 + k < vis_out.size() && vis_out[1 + k].data.size() >= img_tok_count * H) {
        std::vector<float> inj(T * H, 0.0F);
        std::copy_n(vis_out[1 + k].data.data(), img_tok_count * H,
                    inj.data() + pre_ids.size() * H);
        inst.vlm_lm->SetDeepstack(kDsLayers[k], std::move(inj));
      }
    }
  }

  std::vector<std::uint32_t> gen_ids;
  eng::VlmLmStats st;
  if (!inst.vlm_lm->Generate(prompt_rows, T, cap_new, &gen_ids, &st, error)) {
    return false;
  }

  *reply_text = inst.tokenizer.Decode(gen_ids);
  if (prompt_tokens != nullptr) *prompt_tokens = T;
  if (completion_tokens != nullptr) *completion_tokens = gen_ids.size();
  return true;
}

}  // namespace

bool NpuVisionService::RunOcr(const std::string& requested_model,
                              std::span<const std::uint8_t> image_bytes,
                              std::string_view prompt,
                              std::string* used_model,
                              json::Value* result_json,
                              std::string* error) {
  std::lock_guard lock(impl()->mu);
  LoadedInstance* inst = impl()->FindLoaded(requested_model, "ocr");
  if (inst == nullptr && requested_model.empty()) {
    // Allow VLM fallback if user loaded internvl/qwen3-vl for OCR
    inst = impl()->FindLoaded("", "vision");
  }
  if (inst == nullptr) {
    if (error != nullptr) {
      *error = requested_model.empty()
                   ? "no OCR or Vision model loaded (load ppocrv5-npu or got-ocr2-npu in /admin)"
                   : "model '" + requested_model + "' is not loaded";
    }
    return false;
  }
  *used_model = inst->spec.id;

  if (inst->spec.kind == ModelSpec::Kind::kPpOcr) {
    mbufo::core::Image img = mbufo::core::DecodeImage(image_bytes);
    eng::PpOcrEngine::PageResult page;
    if (!inst->ppocr->RecognizePage(img, &page, error)) return false;

    std::string full_text;
    json::Value lines = json::Value::array();
    for (std::size_t i = 0; i < page.lines.size(); ++i) {
      if (i > 0) full_text.push_back('\n');
      full_text += page.lines[i].text;
      json::Value row = json::Value::object();
      row["text"] = page.lines[i].text;
      row["score"] = page.lines[i].det_score;
      json::Value box = json::Value::array();
      box.push_back(page.lines[i].x0);
      box.push_back(page.lines[i].y0);
      box.push_back(page.lines[i].x1);
      box.push_back(page.lines[i].y1);
      row["box"] = std::move(box);
      lines.push_back(std::move(row));
    }
    json::Value out = json::Value::object();
    out["model"] = inst->spec.id;
    out["text"] = std::move(full_text);
    out["lines"] = std::move(lines);
    out["det_ms"] = page.det_ms;
    out["rec_ms"] = page.rec_ms;
    *result_json = std::move(out);
    return true;
  }

  if (inst->spec.kind == ModelSpec::Kind::kSiglip) {
    if (error != nullptr) {
      *error = "siglip is an image embedding encoder, not an OCR model";
    }
    return false;
  }

  std::string reply;
  std::size_t p_tok = 0, c_tok = 0;
  const std::string ocr_prompt =
      prompt.empty()
          ? (inst->spec.kind == ModelSpec::Kind::kGotOcr
                 ? "OCR: "
                 : "Transcribe all visible text in this image accurately without commentary.")
          : std::string(prompt);
  if (!RunVlmInference(*inst, impl()->op_lib, impl()->hrx_rt, image_bytes,
                       ocr_prompt, 768, &reply, &p_tok, &c_tok, error)) {
    return false;
  }
  json::Value out = json::Value::object();
  out["model"] = inst->spec.id;
  out["text"] = std::move(reply);
  out["lines"] = json::Value::array();
  out["prompt_tokens"] = static_cast<std::uint64_t>(p_tok);
  out["completion_tokens"] = static_cast<std::uint64_t>(c_tok);
  *result_json = std::move(out);
  return true;
}

bool NpuVisionService::RunVisionChat(const std::string& requested_model,
                                     std::span<const std::uint8_t> image_bytes,
                                     std::string_view prompt,
                                     std::size_t max_tokens,
                                     std::string* used_model,
                                     std::string* reply_text,
                                     std::size_t* prompt_tokens,
                                     std::size_t* completion_tokens,
                                     std::string* error) {
  std::lock_guard lock(impl()->mu);
  LoadedInstance* inst = impl()->FindLoaded(requested_model, "embedding");
  if (inst == nullptr && requested_model.empty()) {
    inst = impl()->FindLoaded("", "ocr");
  }
  if (inst == nullptr) {
    if (error != nullptr) {
      *error = requested_model.empty()
                   ? "no Vision or OCR model loaded"
                   : "model '" + requested_model + "' is not loaded";
    }
    return false;
  }
  *used_model = inst->spec.id;

  if (inst->spec.kind == ModelSpec::Kind::kPpOcr) {
    mbufo::core::Image img = mbufo::core::DecodeImage(image_bytes);
    eng::PpOcrEngine::PageResult page;
    if (!inst->ppocr->RecognizePage(img, &page, error)) return false;
    std::string full_text;
    for (std::size_t i = 0; i < page.lines.size(); ++i) {
      if (i > 0) full_text.push_back('\n');
      full_text += page.lines[i].text;
    }
    *reply_text = std::move(full_text);
    if (prompt_tokens != nullptr) *prompt_tokens = 0;
    if (completion_tokens != nullptr) *completion_tokens = 0;
    return true;
  }

  if (inst->spec.kind == ModelSpec::Kind::kSiglip) {
    if (error != nullptr) {
      *error = "siglip produces image embeddings (/v1/embeddings), not chat text";
    }
    return false;
  }

  return RunVlmInference(*inst, impl()->op_lib, impl()->hrx_rt, image_bytes,
                         prompt, max_tokens, reply_text, prompt_tokens,
                         completion_tokens, error);
}

bool NpuVisionService::RunVisionEmbed(const std::string& requested_model,
                                      std::span<const std::uint8_t> image_bytes,
                                      std::string* used_model,
                                      std::vector<float>* embedding,
                                      std::string* error) {
  std::lock_guard lock(impl()->mu);
  LoadedInstance* inst = impl()->FindLoaded(requested_model, "vision");
  if (inst == nullptr || inst->spec.kind != ModelSpec::Kind::kSiglip) {
    for (auto& [id, cand] : impl()->loaded) {
      (void)id;
      if (cand->spec.kind == ModelSpec::Kind::kSiglip &&
          (requested_model.empty() || cand->spec.id == requested_model)) {
        inst = cand.get();
        break;
      }
    }
  }
  if (inst == nullptr || inst->spec.kind != ModelSpec::Kind::kSiglip) {
    if (error != nullptr) {
      *error = "no SigLIP model loaded (load siglip-base-npu or siglip-so400m-npu in /admin)";
    }
    return false;
  }
  *used_model = inst->spec.id;

  mbufo::core::Image img = mbufo::core::DecodeImage(image_bytes);
  const int S = inst->spec.image_size;
  eng::PaddleRunOptions run_opt;
  run_opt.runtime = &impl()->hrx_rt;
  run_opt.npu_attention_min_tokens = 600;
  eng::PaddleGraphRunner runner(inst->vision_graph, &impl()->op_lib, run_opt);

  eng::PaddleTensor x_in;
  x_in.shape = {1, 3, S, S};
  x_in.data = ResizeNormalizeChw(img, S, S, {0.5F, 0.5F, 0.5F},
                                 {0.5F, 0.5F, 0.5F});
  std::vector<eng::PaddleTensor> outs;
  if (!runner.Run(x_in, &outs, error)) return false;
  if (outs.empty() || outs[0].data.empty()) {
    if (error != nullptr) *error = "siglip returned empty output";
    return false;
  }
  *embedding = std::move(outs[0].data);
  double norm_sq = 0.0;
  for (float v : *embedding) norm_sq += static_cast<double>(v) * v;
  const float inv = norm_sq > 0.0 ? static_cast<float>(1.0 / std::sqrt(norm_sq)) : 1.0F;
  for (float& v : *embedding) v *= inv;
  return true;
}

}  // namespace mbufo::server
