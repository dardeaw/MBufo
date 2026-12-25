#include "src/cli/serve/npu_vision_service.hpp"

#include <algorithm>
#include <array>
#include <bit>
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

#include "src/cli/serve/chat_dialect.hpp"
#include "src/cli/serve/chat_streaming.hpp"
#include "src/cli/serve/logging.hpp"

#ifdef __linux__
#include <malloc.h>
#endif

#include "src/core/compute/npu/dit_host_ops.hpp"
#include "src/core/compute/npu/engine/npu_builtin_ops.hpp"
#include "src/core/compute/npu/engine/npu_paddle_graph.hpp"
#include "src/core/compute/npu/engine/npu_ppocr.hpp"
#include "src/core/compute/npu/engine/npu_vlm_lm.hpp"
#include "src/core/compute/npu/npu_device_hrx.hpp"
#include "src/core/compute/npu/npu_host_act.hpp"
#include "src/core/compute/npu/npu_host_attention.hpp"
#include "src/core/compute/npu/npu_host_norm.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_prefix_cache.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"
#include "src/core/compute/npu/npu_servable.hpp"
#include "src/core/compute/npu/npu_vision_bundle_gen.hpp"
#include "src/core/compute/npu/qwen3_decoder_npu.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/fair_mutex.hpp"
#include "src/core/image.hpp"
#include "src/core/json.hpp"
#include "src/core/json_constraint.hpp"
#include "src/core/reasoning.hpp"
#include "src/core/sampling.hpp"
#include "src/models/qwen3_asr/bpe.hpp"
#include "src/models/qwen3_asr/tokenizer.hpp"

namespace mbufo::server {
namespace {

namespace fs = std::filesystem;
namespace npuc = mbufo::core::npu;
namespace eng = mbufo::core::npu::engine;
using mbufo::models::qwen3_asr::tokenization::BpeTokenizer;
using mbufo::models::qwen3_asr::tokenization::TokenId;

// LFM3-VL vision weights (full definition further below, before
// RunVlmInference).
struct Lfm3VisionWeights;
bool LoadLfm3Vision(npuc::NpuQuantGemmEngine* engine, const fs::path& model_dir,
                    Lfm3VisionWeights* w, std::string* error);
bool RunLfm3Vision(npuc::NpuQuantGemmEngine* engine, const Lfm3VisionWeights& w,
                   const mbufo::core::Image& img, std::vector<float>* features,
                   std::size_t* token_count, std::string* error);

struct ModelSpec {
  enum class Kind {
    kPpOcr,
    kGotOcr,
    kInternVl,
    kQwen3Vl,
    kQwen35,
    kLfm3Vl,
    kSiglip,
  };
  std::string id;
  std::string display_name;
  std::string task;
  std::string capability;
  Kind kind;
  std::string primary_dir;
  std::string
      secondary_dir;  // rec_dir for PP-OCR, or vision graph_dir for VLMs
  std::size_t resident_mib;
  std::string note;
  int image_size{448};
  /// LM hidden width for kQwen35 (0 = 2560, the 4B default). Distinguishes
  /// Qwen3.5-2B (2048) from Qwen3.5-4B (2560) sharing the same kind.
  std::size_t hidden{0};
};

std::string HomeDir() {
  if (const char* h = std::getenv("HOME"); h != nullptr && *h != '\0')
    return h;
#if defined(_WIN32)
  if (const char* h = std::getenv("USERPROFILE"); h != nullptr && *h != '\0')
    return h;
#endif
  return ".";
}

std::string VisionRoot() {
  if (const char* v = std::getenv("MBUFO_VISION_MODELS_DIR");
      v != nullptr && *v != '\0')
    return v;
#if defined(_WIN32)
  return HomeDir() + "/.mbufo/vision-models";
#else
  return "/mnt/nvme-data/vision-models";
#endif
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
          "PaddleOCR v5 text detection + recognition (graph.json + "
          "safetensors)",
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
          "qwen3.5-4b-opus-distilled-npu",
          "Qwen3.5-4B Claude-4.6-Opus Reasoning Distilled v2 (ViT + "
          "hybrid GDN LM, NPU)",
          "vision",
          "VISION",
          ModelSpec::Kind::kQwen35,
          vr + "/qwen3.5-4b-distilled-lm",
          gr + "/qwen35_4b",
          4600,
          "Qwen3.5 4B Opus-distilled reasoning VLM (448px ViT + Qwen3.5 "
          "hybrid LM Q4NX NPU); base Qwen/Qwen3.5-4B, vision tower "
          "unchanged from the stock checkpoint",
          448,
      },
      {
          "qwen3.5-2b-npu",
          "Qwen3.5-2B (ViT + hybrid GDN LM, NPU)",
          "vision",
          "VISION",
          ModelSpec::Kind::kQwen35,
          vr + "/qwen3.5-2b",
          gr + "/qwen35_2b",
          3800,
          "Qwen3.5 2B multimodal VLM (448px ViT + Qwen3.5 hybrid LM Q8 NPU)",
          448,
          2048,
      },
      {
          "lfm3-vl-2b-npu",
          "LFM3-VL-2B (conv+attention ViT + LFM3 LM, NPU)",
          "vision",
          "VISION",
          ModelSpec::Kind::kLfm3Vl,
          vr + "/lfm3-vl-2b",
          "",
          3000,
          "LiquidAI LFM3-VL 2B multimodal VLM (host vision tower + LFM3 LM "
          "Q4NX NPU)",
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
          "SigLIP SO400M 384px image embedding encoder (1152-dim, "
          "/v1/embeddings)",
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
  // LFM3-VL loads weights directly; Qwen3.5 bundles are generated from the
  // checkpoint on first load when missing (see GenerateQwen35Bundle).
  if (sp.kind == ModelSpec::Kind::kLfm3Vl ||
      sp.kind == ModelSpec::Kind::kQwen35)
    return has_weights;
  return has_weights &&
         fs::exists(fs::path(sp.secondary_dir) / "graph.json", ec);
}

std::size_t DirSizeMib(const fs::path& p) {
  std::error_code ec;
  if (!fs::exists(p, ec))
    return 0;
  std::uintmax_t bytes = 0;
  for (fs::recursive_directory_iterator it(p, ec), end; !ec && it != end;
       it.increment(ec)) {
    std::error_code fec;
    if (it->is_regular_file(fec))
      bytes += it->file_size(fec);
  }
  return static_cast<std::size_t>(bytes >> 20);
}

std::string ReadSmallFile(const fs::path& p, std::size_t max_bytes) {
  std::ifstream f(p, std::ios::binary);
  if (!f)
    throw std::runtime_error("cannot open " + p.string());
  f.seekg(0, std::ios::end);
  const auto sz = f.tellg();
  if (sz < 0 || static_cast<std::size_t>(sz) > max_bytes) {
    throw std::runtime_error("unexpected file size: " + p.string());
  }
  f.seekg(0, std::ios::beg);
  std::string buf(static_cast<std::size_t>(sz), '\0');
  f.read(buf.data(), sz);
  if (!f)
    throw std::runtime_error("cannot read " + p.string());
  return buf;
}

bool DecodeBase64(std::string_view in, std::vector<std::uint8_t>* out) {
  static constexpr int kDec[256] = {
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, 62, -1, -1, -1, 63, 52, 53, 54, 55, 56, 57,
      58, 59, 60, 61, -1, -1, -1, -1, -1, -1, -1, 0,  1,  2,  3,  4,  5,  6,
      7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
      25, -1, -1, -1, -1, -1, -1, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36,
      37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1,
  };
  out->clear();
  std::uint32_t val = 0;
  int valb = -8;
  for (unsigned char c : in) {
    if (c == '=')
      break;
    if (c == '\r' || c == '\n' || c == ' ' || c == '\t')
      continue;
    const int d = kDec[c];
    if (d == -1)
      return false;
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
std::vector<float> ResizeNormalizeChw(const mbufo::core::Image& img, int dst_w,
                                      int dst_h,
                                      const std::array<float, 3>& mean,
                                      const std::array<float, 3>& stdv) {
  std::vector<float> out(static_cast<std::size_t>(3) * dst_h * dst_w);
  const int sw = static_cast<int>(img.width);
  const int sh = static_cast<int>(img.height);
  if (sw <= 0 || sh <= 0 ||
      img.pixels.size() < static_cast<std::size_t>(sw) * sh * 3) {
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
      const float sx =
          std::clamp((static_cast<float>(x) + 0.5F) * scale_x - 0.5F, 0.0F,
                     static_cast<float>(sw - 1));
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
        out[static_cast<std::size_t>(c) * plane + idx] =
            (v - mean[c]) / stdv[c];
      }
    }
  }
  return out;
}

/// Builds Qwen3-VL [1, 784, 1536] spatial-merged patches from normalized [3,
/// 448, 448] CHW.
std::vector<float> MakeQwen3VlPatches(const std::vector<float>& chw448) {
  constexpr int S = 448;
  constexpr int P = 16;
  constexpr int G = S / P;  // 28
  constexpr int M = 2;
  constexpr int MB = G / M;          // 14
  constexpr int N = G * G;           // 784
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
                      (((static_cast<std::size_t>(c) * 2 + t) * P + py) * P) +
                      px;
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
      if (!special_ids.contains(id))
        filtered.push_back(id);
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
          if (!item.is_object())
            continue;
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
        if (tokens[i].empty())
          tokens[i] = "<|gap_" + std::to_string(i) + "|>";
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
      if (!bpe)
        throw std::runtime_error(bpe_err);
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
      if (tokens[i].empty())
        tokens[i] = "<|gap_" + std::to_string(i) + "|>";
    }
    std::vector<std::string> merges;
    {
      std::ifstream mf(dir / "merges.txt");
      if (!mf)
        throw std::runtime_error("cannot open merges.txt");
      std::string line;
      while (std::getline(mf, line)) {
        if (!line.empty() && line.back() == '\r')
          line.pop_back();
        if (!line.empty() && !line.starts_with('#'))
          merges.push_back(line);
      }
    }
    std::string bpe_err;
    auto bpe = BpeTokenizer::CreateFromVocabulary(
        tokens, merges, specials, &bpe_err, {.eager_decoded_tokens = false});
    if (!bpe)
      throw std::runtime_error(bpe_err);
    out->bpe = std::move(bpe);
    out->special_ids = std::move(special_ids);
    return true;
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error = e.what();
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
        if (k % 3 == 1)
          pos = ph;
        else if (k % 3 == 2)
          pos = pw;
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

namespace {

ReasoningFamily ReasoningFamilyForVisionKind(ModelSpec::Kind kind) noexcept {
  switch (kind) {
    case ModelSpec::Kind::kQwen35:
    case ModelSpec::Kind::kQwen3Vl:
      return ReasoningFamily::kQwen;
    case ModelSpec::Kind::kLfm3Vl:
      return ReasoningFamily::kLfm3;
    default:
      return ReasoningFamily::kUnknown;
  }
}

/// The family contract, narrowed to what the vision checkpoints do.
ReasoningCapability CapabilityForVisionKind(ModelSpec::Kind kind) {
  ReasoningCapability cap =
      CapabilityForFamily(ReasoningFamilyForVisionKind(kind));
  // The vision prompts only open or close the think block; they carry no
  // effort instruction.
  cap.can_select_effort = false;
  cap.native_efforts.clear();
  // Qwen3-VL and LFM3-VL are not trained to leave a forced-open think block:
  // they write the whole answer inside it. Thinking is opt-in for them.
  if (kind == ModelSpec::Kind::kQwen3Vl || kind == ModelSpec::Kind::kLfm3Vl)
    cap.default_enabled = false;
  return cap;
}

}  // namespace

struct LoadedInstance {
  ModelSpec spec;
  std::unique_ptr<eng::PpOcrEngine> ppocr;
  std::unique_ptr<eng::PaddleGraphRunner> vision;  ///< null for LFM3 and PP-OCR
  std::unique_ptr<eng::VlmLanguageModel> vlm_lm;
  std::vector<eng::VlmGeneration*> replies;  ///< being generated
  std::size_t users{0};  ///< requests that hold this model across slices
  bool closing{false};
  UnifiedBpe tokenizer;
  std::vector<std::uint32_t> eos;
  std::mutex vocab_mu;
  std::shared_ptr<const mbufo::sampling::ConstraintVocabulary> constraint_vocab;
  // LFM3-VL packed Q4NX vision weights (Lfm3VisionWeights, defined below).
  std::shared_ptr<void> lfm3_vision;
};

namespace {
/// The runner stays with the model: it owns the packed weights.
bool OpenVisionTower(const std::string& dir, const eng::NpuOpLibrary& lib,
                     eng::HrxNpuRuntime& rt, LoadedInstance* inst,
                     std::string* error) {
  auto graph = eng::PaddleGraph::Load(dir, error);
  if (!graph)
    return false;
  eng::PaddleRunOptions opt;
  opt.runtime = &rt;
  opt.npu_matmul_min_macs = std::size_t{1} << 25;
  inst->vision =
      std::make_unique<eng::PaddleGraphRunner>(std::move(graph), &lib, opt);
  return true;
}
}  // namespace

/// Keeps a model from being unloaded while a request that uses it lets others
/// have the NPU.
class ModelUse {
public:
  explicit ModelUse(LoadedInstance& inst) : inst_(inst) { ++inst_.users; }
  ~ModelUse() { --inst_.users; }
  ModelUse(const ModelUse&) = delete;
  ModelUse& operator=(const ModelUse&) = delete;

private:
  LoadedInstance& inst_;
};

struct NpuVisionService::Impl {
  /// Serializes load, unload and inference. Replies are generated in slices,
  /// so that other requests get in between.
  mutable core::FairMutex mu;
  /// Guards `loaded` alone, so that listing models and routing a request do
  /// not wait for a running generation. Writers hold `mu` as well.
  mutable std::mutex map_mu;
  bool infra_ready{false};  ///< op_lib filled (once per process)
  bool hrx_ready{false};    ///< hrx_rt up (redone after device shutdown)
  eng::NpuOpLibrary op_lib;
  eng::HrxNpuRuntime hrx_rt;
  npuc::NpuPrefixCache prefix_cache{[] {
    npuc::NpuPrefixCacheOptions opts;
    if (const char* d = std::getenv("MBUFO_NPU_CACHE_DIR"); d && d[0] != '\0') {
      opts.disk_dir = d;
    }
    if (const char* mb = std::getenv("MBUFO_NPU_CACHE_RAM_MIB");
        mb && mb[0] != '\0') {
      const auto v = static_cast<std::size_t>(std::strtoull(mb, nullptr, 10));
      if (v > 0) opts.ram_budget_bytes = v * 1024ull * 1024ull;
    }
    return opts;
  }()};
  std::map<std::string, std::unique_ptr<LoadedInstance>> loaded;

  bool EnsureInfra(std::string* error) {
    if (!infra_ready) {
      eng::RegisterBuiltinOps(&op_lib);
      infra_ready = true;
    }
    if (!hrx_ready) {
      if (!hrx_rt.Init(error)) {
        return false;
      }
      hrx_ready = true;
    }
    return true;
  }

  LoadedInstance* FindLoaded(const std::string& requested,
                             std::string_view wanted_task_or_empty) {
    if (!requested.empty()) {
      auto it = loaded.find(requested);
      return it == loaded.end() || it->second->closing ? nullptr
                                                       : it->second.get();
    }
    for (auto& [id, inst] : loaded) {
      (void)id;
      if (!inst->closing && (wanted_task_or_empty.empty() ||
                             inst->spec.task == wanted_task_or_empty)) {
        return inst.get();
      }
    }
    return nullptr;
  }

  /// The model a chat request without a name goes to: VLM first, then OCR.
  LoadedInstance* FindChat(const std::string& requested) {
    LoadedInstance* inst = FindLoaded(requested, "vision");
    if (inst == nullptr && requested.empty())
      inst = FindLoaded("", "ocr");
    return inst;
  }
};

/// One small request through every stage of the model (defined below).
bool WarmInstance(LoadedInstance& inst, core::FairMutex& mu,
                  eng::HrxNpuRuntime& rt, npuc::NpuPrefixCache& prefix_cache,
                  std::string* error);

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
    if (!SpecAvailableOnDisk(sp))
      continue;
    NpuVisionCatalogEntry e;
    e.id = sp.id;
    e.display_name = sp.display_name;
    e.task = sp.task;
    e.capability = sp.capability;
    e.path = sp.primary_dir;
    e.note = sp.note;
    e.resident_mib = sp.resident_mib;
    e.reasoning = CapabilityForVisionKind(sp.kind);
    e.disk_mib =
        DirSizeMib(sp.primary_dir) + (sp.kind == ModelSpec::Kind::kSiglip
                                          ? 0
                                          : DirSizeMib(sp.secondary_dir));
    out.push_back(std::move(e));
  }
  return out;
}

bool NpuVisionService::IsKnown(const std::string& id) const {
  for (const auto& sp : BuildSpecs()) {
    if (sp.id == id)
      return true;
  }
  return false;
}

bool NpuVisionService::IsLoaded(const std::string& id) const {
  std::lock_guard lock(impl()->map_mu);
  return impl()->loaded.contains(id);
}

std::vector<NpuVisionCatalogEntry> NpuVisionService::LoadedModels() const {
  std::lock_guard lock(impl()->map_mu);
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
    e.reasoning = CapabilityForVisionKind(inst->spec.kind);
    out.push_back(std::move(e));
  }
  return out;
}

ReasoningCapability NpuVisionService::reasoning_capability(
    const std::string& id) const {
  std::lock_guard lock(impl()->map_mu);
  const LoadedInstance* inst = impl()->FindChat(id);
  return inst == nullptr ? ReasoningCapability{}
                         : CapabilityForVisionKind(inst->spec.kind);
}

bool NpuVisionService::Load(const std::string& id, std::string* error) {
  std::lock_guard lock(impl()->mu);
  if (impl()->loaded.contains(id))
    return true;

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
    if (error != nullptr)
      *error = "unknown NPU vision/ocr model: " + id;
    return false;
  }
  if (!SpecAvailableOnDisk(spec)) {
    if (error != nullptr)
      *error = "model weights/graph missing on disk for " + id;
    return false;
  }
  if (!impl()->EnsureInfra(error))
    return false;

  auto inst = std::make_unique<LoadedInstance>();
  inst->spec = spec;

  if (spec.kind == ModelSpec::Kind::kPpOcr) {
    eng::PpOcrOptions opt;
    opt.det_run.runtime = &impl()->hrx_rt;
    opt.rec_run.runtime = &impl()->hrx_rt;
    inst->ppocr = eng::PpOcrEngine::Load(spec.primary_dir, spec.secondary_dir,
                                         &impl()->op_lib, opt, error);
    if (!inst->ppocr)
      return false;
  } else if (spec.kind == ModelSpec::Kind::kSiglip) {
    if (!OpenVisionTower(spec.primary_dir, impl()->op_lib, impl()->hrx_rt,
                         inst.get(), error))
      return false;
  } else {
    if (spec.kind != ModelSpec::Kind::kLfm3Vl) {
      if (spec.kind == ModelSpec::Kind::kQwen35) {
        std::error_code bec;
        const fs::path bundle_dir(spec.secondary_dir);
        if (!fs::exists(bundle_dir / "graph.json", bec) ||
            !fs::exists(bundle_dir / "model.safetensors", bec)) {
          // No prebuilt bundle: generate it from the HF checkpoint weights
          // (one-time, ~1.3 GB write) so admin download alone is sufficient.
          if (!npuc::GenerateQwen35Bundle(spec.primary_dir,
                                         spec.secondary_dir, error))
            return false;
        }
      }
      if (!OpenVisionTower(spec.secondary_dir, impl()->op_lib, impl()->hrx_rt,
                           inst.get(), error))
        return false;
    }
    if (spec.kind == ModelSpec::Kind::kLfm3Vl) {
      auto vw = std::make_shared<Lfm3VisionWeights>();
      if (!LoadLfm3Vision(impl()->hrx_rt.quant(), spec.primary_dir, vw.get(),
                          error))
        return false;
      inst->lfm3_vision = vw;
    }
    if (!LoadUnifiedBpe(spec.primary_dir, &inst->tokenizer, error))
      return false;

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
      cfg.mode = npuc::NpuQuantMode::kQ4Q4nx;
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
      cfg.mode = npuc::NpuQuantMode::kQ8Bfp16;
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
      cfg.mode = npuc::NpuQuantMode::kQ8Bfp16;
      cfg.eos = {151645, 151643};
    } else if (spec.kind == ModelSpec::Kind::kQwen35) {
      const bool is2b = spec.hidden == 2048;
      cfg.core.layers_prefix = "model.language_model.layers";
      cfg.core.norm_key = "model.language_model.norm.weight";
      cfg.core.layers = is2b ? 24 : 32;
      cfg.core.hidden = is2b ? 2048 : 2560;
      cfg.core.inter = is2b ? 6144 : 9216;
      cfg.core.n_heads = is2b ? 8 : 16;
      cfg.core.n_kv_heads = is2b ? 2 : 4;
      cfg.core.head_dim = 256;
      cfg.core.rms_eps = 1e-6F;
      cfg.core.rope_theta = 10000000.0F;
      cfg.core.qkv_bias = false;
      cfg.core.qk_norm = true;
      cfg.core.max_seq = 4096;
      cfg.core.layer_types = {
          "linear_attention", "linear_attention", "linear_attention",
          "full_attention",   "linear_attention", "linear_attention",
          "linear_attention", "full_attention",   "linear_attention",
          "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention",
          "full_attention",   "linear_attention", "linear_attention",
          "linear_attention", "full_attention",   "linear_attention",
          "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention",
          "full_attention",   "linear_attention", "linear_attention",
          "linear_attention", "full_attention"};
      cfg.core.gdn_num_k_heads = 16;
      cfg.core.gdn_num_v_heads = is2b ? 16 : 32;
      cfg.core.gdn_key_dim = 128;
      cfg.core.gdn_val_dim = 128;
      cfg.core.gdn_conv_kernel = 4;
      cfg.core.rotary_factor = 0.25F;
      cfg.core.attn_output_gate = true;
      cfg.core.rms_zero_centered = true;
      cfg.embed_name = "model.language_model.embed_tokens.weight";
      cfg.head_name = "";
      cfg.vocab = 248320;
      // Q8 (bfp16ebs8) has a real M<=16 GEMV path (q8_gemv4_kv); Q4NX does
      // not (falls to the 64-row stock kernel, ~2.4 tok/s decode measured).
      cfg.mode = npuc::NpuQuantMode::kQ8Bfp16;
      cfg.eos = {248044, 248046};
    } else if (spec.kind == ModelSpec::Kind::kLfm3Vl) {
      cfg.core.layers_prefix = "model.language_model.layers";
      cfg.core.norm_key = "model.language_model.embedding_norm.weight";
      cfg.core.layers = 24;
      cfg.core.hidden = 2048;
      cfg.core.inter = 7680;
      cfg.core.n_heads = 16;
      cfg.core.n_kv_heads = 4;
      cfg.core.head_dim = 128;
      cfg.core.rms_eps = 1e-5F;
      cfg.core.rope_theta = 1000000.0F;
      cfg.core.qkv_bias = false;
      cfg.core.qk_norm = true;
      cfg.core.max_seq = 4096;
      cfg.core.layer_types = {"conv",
                              "conv",
                              "full_attention",
                              "conv",
                              "sliding_attention",
                              "conv",
                              "full_attention",
                              "conv",
                              "sliding_attention",
                              "conv",
                              "full_attention",
                              "conv",
                              "sliding_attention",
                              "conv",
                              "full_attention",
                              "conv",
                              "sliding_attention",
                              "conv",
                              "full_attention",
                              "conv",
                              "sliding_attention",
                              "conv",
                              "full_attention",
                              "conv"};
      cfg.core.rotary_factor = 0.5F;
      cfg.core.lfm3 = true;
      cfg.core.lfm_conv_kernel = 7;
      cfg.core.lfm_sliding_window = 256;
      cfg.core.lfm_sliding_rope_theta = 10000.0F;
      cfg.core.lfm_sliding_rotary_factor = 1.0F;
      cfg.embed_name = "model.language_model.embed_tokens.weight";
      cfg.head_name = "";
      cfg.vocab = 128000;
      cfg.mode = npuc::NpuQuantMode::kQ4Q4nx;
      cfg.eos = {124900, 124894};
    }
    inst->eos = cfg.eos;
    inst->vlm_lm = std::make_unique<eng::VlmLanguageModel>();
    if (!inst->vlm_lm->Open(spec.primary_dir, impl()->hrx_rt.quant(),
                            std::move(cfg), error)) {
      return false;
    }
  }

  // Published only when warm, so a listed model answers at full speed.
  const auto warm_start = std::chrono::steady_clock::now();
  std::string warm_error;
  if (!WarmInstance(*inst, impl()->mu, impl()->hrx_rt, impl()->prefix_cache,
                    &warm_error)) {
    if (error != nullptr)
      *error = "warmup: " + (warm_error.empty() ? "failed" : warm_error);
    return false;
  }
  Logger::Info(
      "loader",
      "event=npu_vision_warm model=" + id + " ms=" +
          std::to_string(std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - warm_start)
                             .count()));

  std::lock_guard map_lock(impl()->map_mu);
  impl()->loaded[id] = std::move(inst);
  return true;
}

bool NpuVisionService::Unload(const std::string& id, std::string* error) {
  std::lock_guard lock(impl()->mu);
  auto it = impl()->loaded.find(id);
  if (it == impl()->loaded.end()) {
    if (error != nullptr)
      *error = "model not loaded: " + id;
    return false;
  }
  {
    std::lock_guard map_lock(impl()->map_mu);
    it->second->closing = true;  // no new requests; the current ones finish
  }
  while (it->second->users > 0) {
    impl()->mu.LetOthers();
    it = impl()->loaded.find(id);
    if (it == impl()->loaded.end())
      return true;  // somebody else unloaded it meanwhile
  }
  {
    // Taken out under the lock, freed (slow) after it.
    std::unique_lock map_lock(impl()->map_mu);
    const auto node = impl()->loaded.extract(it);
    map_lock.unlock();
  }
#if defined(_WIN32)
  // HRX keeps freed buffer memory in the device heap for reuse and never gives
  // it back while the device lives: an ejected 4B model left ~2.7 GB resident
  // and ~4.7 GB committed behind. With nothing left on the device, shut it
  // down (resident memory drops to ~0.3 GB); the next Load starts it again.
  // Windows only for now: the Linux amdxdna path has not been checked with a
  // device restart.
  if (impl()->loaded.empty() && impl()->hrx_ready) {
    impl()->hrx_rt.Shutdown();
    impl()->hrx_ready = false;
    if (::mbufo::core::npu::graph::SharedQuantEngineIdle())
      ::mbufo::core::npu::ShutdownHrxDevice();
  }
#endif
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
    if (error != nullptr)
      *error = "empty image specification";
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
    if (DecodeBase64(spec, bytes))
      return true;
    if (error != nullptr)
      *error = "invalid image path, URL, or base64 payload";
    return false;
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error = e.what();
    return false;
  }
}

namespace {

// ------------------------------------------------------------- LFM3-VL vision
// tower Dynamic smart_resize grid, merge-block patch order and axial RoPE
// matching the reference processor. Vision GEMMs default to host FP32: the NPU
// GEMM's BF16 partial sums catastrophically amplify error on this tower's
// cancellation-heavy activations (feat cos 0.40 vs 0.9994 in FP32; see
// tests/core/npu_q4_probe_test.cpp). Set MBUFO_LFM3_VISION_Q4NX=1 to pack
// them Q4NX instead (known-inaccurate, for experimentation only). The LM
// itself always runs Q4NX on the NPU.
struct Lfm3VisionWeights {
  bool ok{false};
  bool use_q4nx{false};
  // Each linear keeps both forms when Q4NX is enabled; in the default FP32
  // form only the fp32 member is populated.
  struct Lin {
    // Weights are stored BF16 (the checkpoint's native format, 2 bytes/elem):
    // converting to FP32 on use is exact, so host GEMMs keep full precision
    // at half the resident memory of FP32 storage (379 MB vs 758 MB total).
    std::vector<std::uint16_t> bf16;     // W[N,K] row-major, BF16 bits
    npuc::QuantWeightMatrix q4;           // packed (when use_q4nx)
    std::size_t n{0}, k{0};
  };
  Lin patch_w;                    // [1024, 1536]
  std::vector<float> emb_norm_w;  // [1024]
  struct Layer {
    bool is_attention{false};
    std::vector<float> op_norm_w, ffn_norm_w;
    Lin conv_in_w, conv_out_w;     // [3072,1024], [1024,1024]
    std::vector<float> spatial_w;  // [3 * 3, 1024]
    Lin q_w, k_w, v_w, o_w;
    std::vector<float> qn_w, kn_w;
    Lin w1, w3, w2;
  };
  std::vector<Layer> layers;
  std::vector<float> proj_ln_w, proj_ln_b, proj1_b, proj2_b;
  Lin proj1_w, proj2_w;
};

bool ReadW(const npuc::NpuShardReader& r, const std::string& name,
           std::size_t elems, std::vector<float>* out, std::string* error) {
  return r.ReadF32(name, elems, out, error);
}

std::size_t Up256Vision(std::size_t v) {
  return (v + 255u) / 256u * 256u;
}

// Read W[N,K] into a Lin (FP32 always kept; Q4NX packing on request).
bool ReadLin(npuc::NpuQuantGemmEngine* engine, bool use_q4nx,
             const npuc::NpuShardReader& r, const std::string& name,
             std::size_t n, std::size_t k, Lfm3VisionWeights::Lin* out,
             std::string* error) {
  out->n = n;
  out->k = k;
  std::vector<float> fp32;
  if (!r.ReadF32(name, n * k, &fp32, error))
    return false;
  // The checkpoint stores these weights in BF16, so FP32 -> BF16 here is
  // exact (every value came from a BF16 bit pattern).
  out->bf16.resize(fp32.size());
  for (std::size_t i = 0; i < fp32.size(); ++i) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &fp32[i], sizeof(bits));
    out->bf16[i] = static_cast<std::uint16_t>(bits >> 16U);
  }
  if (use_q4nx) {
    const std::size_t np = Up256Vision(n), kp = Up256Vision(k);
    std::vector<float> padded(fp32.begin(), fp32.begin() + n * k);
    if (np != n || kp != k) {
      padded.assign(np * kp, 0.0F);
      for (std::size_t i = 0; i < n; ++i)
        std::copy_n(fp32.data() + i * k, k, padded.data() + i * kp);
    }
    if (!engine->PackMatrixNK(padded.data(), np, kp, npuc::NpuQuantMode::kQ4Q4nx,
                              true, &out->q4, error))
      return false;
  }
  return true;
}

bool LoadLfm3Vision(npuc::NpuQuantGemmEngine* engine, const fs::path& model_dir,
                    Lfm3VisionWeights* w, std::string* error) {
  npuc::NpuShardReader r;
  if (!npuc::NpuShardReader::OpenDir(model_dir.string(), &r, error))
    return false;
  constexpr std::size_t VH = 1024, FFN = 2560, NH = 16, HD = 64, NKV = 8;
  constexpr std::size_t QD = NH * HD, KD = NKV * HD;
  const char* q4env = std::getenv("MBUFO_LFM3_VISION_Q4NX");
  w->use_q4nx = q4env != nullptr && *q4env != '\0' && *q4env != '0';
  const bool use_q4nx = w->use_q4nx;
  const std::string vt = "model.vision_tower.";
  if (!ReadLin(engine, use_q4nx, r, vt + "patchifier.weight", VH, 1536,
               &w->patch_w, error) ||
      !ReadW(r, vt + "embedding_norm.weight", VH, &w->emb_norm_w, error))
    return false;
  static const bool kAttn[14] = {false, false, true,  false, true,
                                 false, true,  false, true,  false,
                                 true,  false, true,  false};
  w->layers.resize(14);
  for (std::size_t li = 0; li < 14; ++li) {
    auto& L = w->layers[li];
    L.is_attention = kAttn[li];
    const std::string p = vt + "layers." + std::to_string(li) + ".";
    if (!ReadW(r, p + "operator_norm.weight", VH, &L.op_norm_w, error) ||
        !ReadW(r, p + "ffn_norm.weight", VH, &L.ffn_norm_w, error) ||
        !ReadLin(engine, use_q4nx, r, p + "feed_forward.w1.weight", FFN, VH,
                 &L.w1, error) ||
        !ReadLin(engine, use_q4nx, r, p + "feed_forward.w3.weight", FFN, VH,
                 &L.w3, error) ||
        !ReadLin(engine, use_q4nx, r, p + "feed_forward.w2.weight", VH, FFN,
                 &L.w2, error))
      return false;
    if (L.is_attention) {
      if (!ReadLin(engine, use_q4nx, r, p + "self_attn.q_proj.weight", QD, VH,
                   &L.q_w, error) ||
          !ReadLin(engine, use_q4nx, r, p + "self_attn.k_proj.weight", KD, VH,
                   &L.k_w, error) ||
          !ReadLin(engine, use_q4nx, r, p + "self_attn.v_proj.weight", KD, VH,
                   &L.v_w, error) ||
          !ReadLin(engine, use_q4nx, r, p + "self_attn.out_proj.weight", VH, QD,
                   &L.o_w, error) ||
          !ReadW(r, p + "self_attn.q_layernorm.weight", HD, &L.qn_w, error) ||
          !ReadW(r, p + "self_attn.k_layernorm.weight", HD, &L.kn_w, error))
        return false;
    } else {
      if (!ReadLin(engine, use_q4nx, r, p + "conv.in_proj.weight", 3 * VH, VH,
                   &L.conv_in_w, error) ||
          !ReadLin(engine, use_q4nx, r, p + "conv.out_proj.weight", VH, VH,
                   &L.conv_out_w, error) ||
          !ReadW(r, p + "conv.spatial_conv.weight", VH * 9, &L.spatial_w,
                 error))
        return false;
      const std::vector<float> by_channel = L.spatial_w;
      for (std::size_t c = 0; c < VH; ++c)
        for (std::size_t tap = 0; tap < 9; ++tap)
          L.spatial_w[tap * VH + c] = by_channel[c * 9 + tap];
    }
  }
  const std::string pr = "model.multi_modal_projector.";
  if (!ReadW(r, pr + "layer_norm.weight", VH, &w->proj_ln_w, error) ||
      !ReadW(r, pr + "layer_norm.bias", VH, &w->proj_ln_b, error) ||
      !ReadLin(engine, use_q4nx, r, pr + "linear_1.weight", 4096, 4096,
               &w->proj1_w, error) ||
      !ReadW(r, pr + "linear_1.bias", 4096, &w->proj1_b, error) ||
      !ReadLin(engine, use_q4nx, r, pr + "linear_2.weight", 2048, 4096,
               &w->proj2_w, error) ||
      !ReadW(r, pr + "linear_2.bias", 2048, &w->proj2_b, error))
    return false;
  w->ok = true;
  return true;
}

void RmsNormRows(const float* x, std::size_t rows, std::size_t dim,
                 const float* wgt, float eps, float* out) {
  npuc::PoolFor(
      rows,
      [&](std::size_t b, std::size_t e) {
        for (std::size_t r = b; r < e; ++r)
          npuc::RmsNormRow(x + r * dim, wgt, dim, eps, 1.0F, out + r * dim);
      },
      8);
}

// Vision linear: x[M,K] @ W^T. Default host FP32 (correct under the tower's
// cancellation-heavy activations); Q4NX only when the weights were packed
// (use_q4nx) -- see the Lfm3VisionWeights note.
bool LinearQ4(npuc::NpuQuantGemmEngine* engine, const std::vector<float>& x,
              std::size_t M, std::size_t K, const Lfm3VisionWeights::Lin& lin,
              std::size_t N, const float* bias, std::vector<float>* y,
              std::string* error) {
  if (lin.bf16.empty() || lin.n != N || lin.k != K) {
    if (error != nullptr)
      *error = "lfm3 vision linear shape mismatch";
    return false;
  }
  const bool use_q4nx = lin.q4.blocks.size() > 0;
  if (!use_q4nx) {
    // One expansion buffer for the whole tower; inference is serialised.
    static std::vector<float> wide;
    if (wide.size() < lin.bf16.size())
      wide.resize(lin.bf16.size());
    npuc::PoolFor(
        lin.bf16.size(),
        [&](std::size_t b, std::size_t e) {
          for (std::size_t i = b; i < e; ++i)
            wide[i] = std::bit_cast<float>(
                static_cast<std::uint32_t>(lin.bf16[i]) << 16U);
        },
        65536);
    y->resize(M * N);
    return npuc::NpuQuantGemmEngine::CpuGemmNK(x.data(), M, wide.data(), N, K,
                                               bias, y->data(), nullptr);
  }
  const npuc::QuantWeightMatrix& w = lin.q4;
  const std::size_t kp = Up256Vision(K);
  std::vector<float> xp;
  const float* xptr = x.data();
  if (kp != K) {
    xp.assign(M * kp, 0.0F);
    for (std::size_t r = 0; r < M; ++r)
      std::copy_n(x.data() + r * K, K, xp.data() + r * kp);
    xptr = xp.data();
  }
  y->resize(M * N);
  // Gemm with a padded weight returns the padded Np columns; copy the logical
  // prefix.
  const std::size_t np = Up256Vision(N);
  if (np == N) {
    return engine->Gemm(xptr, M, w, y->data(), bias, nullptr, error);
  }
  std::vector<float> yp(M * np);
  if (!engine->Gemm(xptr, M, w, yp.data(), bias, nullptr, error))
    return false;
  for (std::size_t r = 0; r < M; ++r)
    std::copy_n(yp.data() + r * np, N, y->data() + r * N);
  return true;
}

// Official smart_resize (factor = patch*merge = 32), Python round-half-even.
void Lfm3SmartResize(int height, int width, int factor, int* out_h,
                     int* out_w) {
  constexpr int kMinPixels = 65536;
  constexpr int kMaxPixels = 16777216;
  auto round_half_even = [](double v) {
    const double fl = std::floor(v);
    const double diff = v - fl;
    if (diff > 0.5)
      return static_cast<long long>(fl + 1.0);
    if (diff < 0.5)
      return static_cast<long long>(fl);
    const long long base = static_cast<long long>(fl);
    return base % 2 == 0 ? base : base + 1;
  };
  long long h_bar =
      round_half_even(static_cast<double>(height) / factor) * factor;
  long long w_bar =
      round_half_even(static_cast<double>(width) / factor) * factor;
  const long long pixels = static_cast<long long>(h_bar) * w_bar;
  if (pixels > kMaxPixels) {
    const double beta = std::sqrt(static_cast<double>(height) *
                                  static_cast<double>(width) / kMaxPixels);
    h_bar = std::max<long long>(
        factor,
        static_cast<long long>(std::floor(height / beta / factor)) * factor);
    w_bar = std::max<long long>(
        factor,
        static_cast<long long>(std::floor(width / beta / factor)) * factor);
  } else if (pixels < kMinPixels) {
    const double beta = std::sqrt(static_cast<double>(kMinPixels) /
                                  (static_cast<double>(height) * width));
    h_bar = static_cast<long long>(std::ceil(height * beta / factor)) * factor;
    w_bar = static_cast<long long>(std::ceil(width * beta / factor)) * factor;
  }
  *out_h = static_cast<int>(h_bar);
  *out_w = static_cast<int>(w_bar);
}

// Dynamic-grid RGB image -> projector output [grid_h/2 * grid_w/2, 2048].
bool RunLfm3Vision(npuc::NpuQuantGemmEngine* engine, const Lfm3VisionWeights& w,
                   const mbufo::core::Image& img, std::vector<float>* features,
                   std::size_t* token_count, std::string* error) {
  constexpr std::size_t VH = 1024, OUT_DIM = 2048;
  constexpr int P = 16;
  constexpr float kEps = 1e-5F;
  int resized_h = 0, resized_w = 0;
  Lfm3SmartResize(static_cast<int>(img.height), static_cast<int>(img.width), 32,
                  &resized_h, &resized_w);
  const int GH = resized_h / P, GW = resized_w / P;
  const int MBH = GH / 2, MBW = GW / 2;
  if (GH <= 0 || GW <= 0 || GH % 2 != 0 || GW % 2 != 0) {
    if (error)
      *error = "lfm3 smart_resize produced an invalid grid";
    return false;
  }
  const std::size_t NTOK = static_cast<std::size_t>(GH) * GW;
  const std::size_t NFEAT = static_cast<std::size_t>(MBH) * MBW;

  // Patchify in merge-block order [block, in-block, C, T(=2 dup), Ph, Pw].
  auto chw = ResizeNormalizeChw(img, resized_w, resized_h, {0.5F, 0.5F, 0.5F},
                                {0.5F, 0.5F, 0.5F});
  constexpr std::size_t KP = 3 * 2 * P * P;  // 1536
  std::vector<float> patches(NTOK * KP);
  {
    std::size_t patch_idx = 0;
    for (int by = 0; by < MBH; ++by)
      for (int bx = 0; bx < MBW; ++bx)
        for (int my = 0; my < 2; ++my)
          for (int mx = 0; mx < 2; ++mx) {
            const int y0 = (by * 2 + my) * P, x0 = (bx * 2 + mx) * P;
            float* dst = patches.data() + patch_idx * KP;
            for (int c = 0; c < 3; ++c)
              for (int t = 0; t < 2; ++t)
                for (int py = 0; py < P; ++py)
                  for (int px = 0; px < P; ++px) {
                    const std::size_t src =
                        static_cast<std::size_t>(c) * resized_h * resized_w +
                        (y0 + py) * resized_w + (x0 + px);
                    dst[(((static_cast<std::size_t>(c) * 2 + t) * P + py) * P) +
                        px] = chw[src];
                  }
            ++patch_idx;
          }
  }
  // Patchifier + norm.
  std::vector<float> h;
  if (!LinearQ4(engine, patches, NTOK, KP, w.patch_w, VH, nullptr, &h, error)) {
    if (error)
      *error = "lfm3 patchifier failed";
    return false;
  }
  RmsNormRows(h.data(), NTOK, VH, w.emb_norm_w.data(), kEps, h.data());

  // Axial RoPE tables: spatial_dim = head_dim/2 = 32, inv_freq over 32 (16
  // values). Final layout per Lfm3VlVisionRotaryEmbedding: freq_hw =
  // concat(freq_h, freq_w) (32), then concat(freq_hw, freq_hw) (64) so the
  // rotate-half pairs (i, i+32) share the same angle.
  constexpr std::size_t HD = 64, SPATIAL = HD / 2, NFREQ = SPATIAL / 2;
  std::vector<float> inv_freq(NFREQ);
  for (std::size_t i = 0; i < NFREQ; ++i)
    inv_freq[i] = static_cast<float>(
        1.0 / std::pow(1000000.0, (2.0 * static_cast<double>(i)) /
                                      static_cast<double>(SPATIAL)));
  std::vector<float> rcos(NTOK * HD), rsin(NTOK * HD);
  {
    std::size_t idx = 0;
    for (int by = 0; by < MBH; ++by)
      for (int bx = 0; bx < MBW; ++bx)
        for (int my = 0; my < 2; ++my)
          for (int mx = 0; mx < 2; ++mx) {
            const int ph = by * 2 + my, pw = bx * 2 + mx;
            for (std::size_t k = 0; k < HD; ++k) {
              const std::size_t kk = k % SPATIAL;  // inside freq_hw
              const double pos = static_cast<double>(kk < NFREQ ? ph : pw);
              const double ang = pos * inv_freq[kk % NFREQ];
              rcos[idx * HD + k] = static_cast<float>(std::cos(ang));
              rsin[idx * HD + k] = static_cast<float>(std::sin(ang));
            }
            ++idx;
          }
  }
  constexpr std::size_t HALF = HD / 2;

  std::vector<float> x, op_out, normed;
  std::vector<float> q, k, v, ctx;
  const auto add_to = [](std::vector<float>& to, const std::vector<float>& y) {
    npuc::PoolFor(
        to.size(),
        [&](std::size_t b, std::size_t e) {
          for (std::size_t i = b; i < e; ++i)
            to[i] += y[i];
        },
        16384);
  };
  for (const auto& L : w.layers) {
    x.resize(NTOK * VH);
    RmsNormRows(h.data(), NTOK, VH, L.op_norm_w.data(), kEps, x.data());
    if (L.is_attention) {
      constexpr std::size_t NH = 16, NKV = 8, QD = NH * HD, KD = NKV * HD;
      if (!LinearQ4(engine, x, NTOK, VH, L.q_w, QD, nullptr, &q, error) ||
          !LinearQ4(engine, x, NTOK, VH, L.k_w, KD, nullptr, &k, error) ||
          !LinearQ4(engine, x, NTOK, VH, L.v_w, KD, nullptr, &v, error)) {
        if (error)
          *error = "lfm3 vision attention projection failed";
        return false;
      }
      // Per-head norm, then axial RoPE (rotate-half over the whole head_dim).
      npuc::PoolFor(
          NTOK,
          [&](std::size_t b, std::size_t e) {
            for (std::size_t row = b; row < e; ++row) {
              const float* cs = rcos.data() + row * HD;
              const float* sn = rsin.data() + row * HD;
              const auto turn = [&](float* vec, const float* wgt) {
                npuc::RmsNormRow(vec, wgt, HD, kEps, 1.0F, vec);
                for (std::size_t i = 0; i < HALF; ++i) {
                  const float x0 = vec[i], x1 = vec[HALF + i];
                  vec[i] = x0 * cs[i] - x1 * sn[i];
                  vec[HALF + i] = x1 * cs[i] + x0 * sn[i];
                }
              };
              for (std::size_t hh = 0; hh < NH; ++hh)
                turn(q.data() + row * QD + hh * HD, L.qn_w.data());
              for (std::size_t hh = 0; hh < NKV; ++hh)
                turn(k.data() + row * KD + hh * HD, L.kn_w.data());
            }
          },
          16);
      ctx.resize(NTOK * QD);
      npuc::HostAttentionParams ap;
      ap.n = NTOK;
      ap.heads = NH;
      ap.kv_heads = NKV;
      ap.head_dim = HD;
      ap.scale = 1.0F / std::sqrt(static_cast<float>(HD));
      npuc::HostAttention(q.data(), k.data(), v.data(), ap, ctx.data());
      if (!LinearQ4(engine, ctx, NTOK, QD, L.o_w, VH, nullptr, &op_out,
                    error)) {
        if (error)
          *error = "lfm3 vision out_proj failed";
        return false;
      }
    } else {
      // Gated depthwise 3x3 conv on the patch grid.
      std::vector<float> bcx;
      if (!LinearQ4(engine, x, NTOK, VH, L.conv_in_w, 3 * VH, nullptr, &bcx,
                    error)) {
        if (error)
          *error = "lfm3 vision conv in_proj failed";
        return false;
      }
      std::vector<float> gated(NTOK * VH), gated2(NTOK * VH);
      npuc::PoolFor(
          NTOK,
          [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) {
              const float* in = bcx.data() + i * 3 * VH;
              for (std::size_t c = 0; c < VH; ++c)
                gated[i * VH + c] = in[c] * in[2 * VH + c];
            }
          },
          16);
      // Token of a grid position: 2x2 blocks in raster order.
      const auto token_at = [&](int gy, int gx) {
        return static_cast<std::size_t>((gy / 2 * MBW + gx / 2) * 4 +
                                        gy % 2 * 2 + gx % 2);
      };
      npuc::PoolFor(
          NTOK,
          [&](std::size_t b, std::size_t e) {
            for (std::size_t at = b; at < e; ++at) {
              const int gy = static_cast<int>(at) / GW;
              const int gx = static_cast<int>(at) % GW;
              const std::size_t token = token_at(gy, gx);
              float* dst = gated2.data() + token * VH;
              std::fill_n(dst, VH, 0.0F);
              for (int tap = 0; tap < 9; ++tap) {
                const int yy = gy + tap / 3 - 1, xx = gx + tap % 3 - 1;
                if (yy < 0 || xx < 0 || yy >= GH || xx >= GW)
                  continue;
                const float* src = gated.data() + token_at(yy, xx) * VH;
                const float* wgt =
                    L.spatial_w.data() + static_cast<std::size_t>(tap) * VH;
                for (std::size_t c = 0; c < VH; ++c)
                  dst[c] += src[c] * wgt[c];
              }
              const float* gate = bcx.data() + (token * 3 + 1) * VH;
              for (std::size_t c = 0; c < VH; ++c)
                dst[c] *= gate[c];
            }
          },
          16);
      if (!LinearQ4(engine, gated2, NTOK, VH, L.conv_out_w, VH, nullptr,
                    &op_out, error)) {
        if (error)
          *error = "lfm3 vision conv out_proj failed";
        return false;
      }
    }
    add_to(h, op_out);
    // FFN sandwich-free: ffn_norm -> MLP -> residual (vision layers have no
    // post norms).
    normed.resize(NTOK * VH);
    RmsNormRows(h.data(), NTOK, VH, L.ffn_norm_w.data(), kEps, normed.data());
    std::vector<float> w1o, w3o;
    if (!LinearQ4(engine, normed, NTOK, VH, L.w1, 2560, nullptr, &w1o, error) ||
        !LinearQ4(engine, normed, NTOK, VH, L.w3, 2560, nullptr, &w3o, error)) {
      if (error)
        *error = "lfm3 vision MLP proj failed";
      return false;
    }
    npuc::PoolFor(
        NTOK,
        [&](std::size_t b, std::size_t e) {
          for (std::size_t i = b; i < e; ++i)
            npuc::dit::SwigluRow(&w1o[i * 2560], &w3o[i * 2560], &w1o[i * 2560],
                                 2560);
        },
        8);
    std::vector<float> ffn;
    if (!LinearQ4(engine, w1o, NTOK, 2560, L.w2, VH, nullptr, &ffn, error)) {
      if (error)
        *error = "lfm3 vision MLP down failed";
      return false;
    }
    add_to(h, ffn);
  }

  // Projector: LayerNorm per vision token, merge 2x2 (block-major already),
  // linear1 + GELU(exact in config) + linear2.
  std::vector<float> ln(NTOK * VH);
  for (std::size_t row = 0; row < NTOK; ++row) {
    const float* src = h.data() + row * VH;
    float* dst = ln.data() + row * VH;
    double mean = 0.0;
    for (std::size_t c = 0; c < VH; ++c)
      mean += src[c];
    mean /= static_cast<double>(VH);
    double var = 0.0;
    for (std::size_t c = 0; c < VH; ++c) {
      const double d = src[c] - mean;
      var += d * d;
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(var / VH + 1e-6));
    for (std::size_t c = 0; c < VH; ++c)
      dst[c] = (src[c] - static_cast<float>(mean)) * inv * w.proj_ln_w[c] +
               w.proj_ln_b[c];
  }
  std::vector<float> merged_feat(NFEAT * 4 * VH);
  std::copy(ln.begin(), ln.end(), merged_feat.begin());
  std::vector<float> hid;
  if (!LinearQ4(engine, merged_feat, NFEAT, 4 * VH, w.proj1_w, 4096,
                w.proj1_b.data(), &hid, error)) {
    if (error)
      *error = "lfm3 projector linear1 failed";
    return false;
  }
  npuc::PoolFor(
      hid.size(),
      [&](std::size_t b, std::size_t e) {
        npuc::Gelu(&hid[b], &hid[b], e - b, false);
      },
      16384);
  if (!LinearQ4(engine, hid, NFEAT, 4096, w.proj2_w, OUT_DIM, w.proj2_b.data(),
                features, error)) {
    if (error)
      *error = "lfm3 projector linear2 failed";
    return false;
  }
  *token_count = NFEAT;
  if (const char* dump = std::getenv("MBUFO_LFM3_FEAT_DUMP");
      dump != nullptr && *dump != '\0') {
    if (FILE* f = std::fopen(dump, "wb")) {
      std::fwrite(features->data(), sizeof(float), features->size(), f);
      std::fclose(f);
    }
  }
  return true;
}

npuc::SnapshotKvFormat ResolveSnapshotKvFormat() {
  const char* env = std::getenv("MBUFO_NPU_KV_CACHE_FORMAT");
  if (env == nullptr || *env == '\0') return npuc::SnapshotKvFormat::kF32;
  if (std::strcmp(env, "q8") == 0 || std::strcmp(env, "q8_blocked") == 0) {
    return npuc::SnapshotKvFormat::kQ8Blocked;
  }
  if (std::strcmp(env, "q8_rot") == 0) {
    return npuc::SnapshotKvFormat::kQ8RotBlocked;
  }
  if (std::strcmp(env, "k8v4") == 0) {
    return npuc::SnapshotKvFormat::kK8V4Blocked;
  }
  if (std::strcmp(env, "k8v4_rot") == 0) {
    return npuc::SnapshotKvFormat::kK8V4RotBlocked;
  }
  if (std::strcmp(env, "q4") == 0 || std::strcmp(env, "q4_blocked") == 0) {
    return npuc::SnapshotKvFormat::kQ4Blocked;
  }
  if (std::strcmp(env, "q4_rot") == 0) {
    return npuc::SnapshotKvFormat::kQ4RotBlocked;
  }
  return npuc::SnapshotKvFormat::kF32;
}

std::string MakeSnapshotCompatId(const LoadedInstance& inst,
                                 npuc::SnapshotKvFormat kv_fmt) {
  const auto& dc = inst.vlm_lm->decoder_config();
  std::ostringstream oss;
  oss << inst.spec.id << "|m=" << static_cast<int>(inst.vlm_lm->quant_mode())
      << "|h=" << dc.hidden << "|l=" << dc.layers
      << "|kvh=" << dc.n_kv_heads << "|hd=" << dc.head_dim
      << "|lfm=" << (dc.lfm3 ? 1 : 0) << "|sw=" << dc.lfm_sliding_window
      << "|kv=" << npuc::SnapshotKvFormatName(kv_fmt)
      << "|v1";
  return oss.str();
}

std::string EncodeTokenIdsBlob(std::span<const TokenId> ids) {
  std::string out(ids.size() * sizeof(std::uint32_t), '\0');
  if (!ids.empty()) {
    std::memcpy(out.data(), ids.data(), out.size());
  }
  return out;
}

std::size_t ImageTokenCountFor(const LoadedInstance& inst,
                               const std::vector<eng::PaddleTensor>& vis_out) {
  if (inst.spec.kind == ModelSpec::Kind::kGotOcr ||
      inst.spec.kind == ModelSpec::Kind::kInternVl) {
    return 256;
  }
  if (inst.spec.kind == ModelSpec::Kind::kLfm3Vl) {
    return (!vis_out.empty() && vis_out[0].shape.size() >= 2)
               ? static_cast<std::size_t>(vis_out[0].shape[1])
               : 0;
  }
  return 196;
}

std::shared_ptr<const mbufo::sampling::ConstraintVocabulary>
GetOrBuildConstraintVocab(LoadedInstance& inst) {
  std::lock_guard<std::mutex> lk(inst.vocab_mu);
  if (inst.constraint_vocab) return inst.constraint_vocab;
  if (!inst.tokenizer.bpe || !inst.vlm_lm) return nullptr;
  const std::uint32_t bpe_size =
      static_cast<std::uint32_t>(inst.tokenizer.bpe->GetVocabSize());
  // Pad ConstraintVocabulary to the LM-head logits width so SamplerState
  // never rejects a padded embedding matrix (e.g. Qwen3.5 248077 -> 248320).
  const std::uint32_t logits_size =
      static_cast<std::uint32_t>(inst.vlm_lm->vocab());
  const std::uint32_t vocab_size = std::max(bpe_size, logits_size);
  std::unordered_set<std::uint32_t> stops(inst.eos.begin(), inst.eos.end());
  auto vocab = std::make_shared<mbufo::sampling::ConstraintVocabulary>(
      vocab_size, [&](std::uint32_t id) {
        mbufo::sampling::ConstraintVocabulary::Piece piece;
        if (id >= bpe_size) {
          piece.stop = false;
          return piece;
        }
        piece.stop = stops.contains(id);
        if (!inst.tokenizer.special_ids.contains(id) &&
            !inst.tokenizer.bpe->IsSpecialToken(id)) {
          piece.text = inst.tokenizer.bpe->DecodeTokenCopy(id);
        }
        return piece;
      });
  inst.constraint_vocab = vocab;
  return vocab;
}

std::shared_ptr<const mbufo::sampling::TokenConstraint>
CompileResponseFormatConstraint(LoadedInstance& inst,
                                const json::Value& response_format,
                                std::string* error) {
  if (!response_format.is_object()) return nullptr;
  const std::string type = response_format.member_str("type", "");
  if (type.empty() || type == "text") return nullptr;
  std::shared_ptr<const mbufo::sampling::JsonConstraint> grammar;
  try {
    if (type == "json_object") {
      grammar = mbufo::sampling::JsonConstraint::Object();
    } else if (type == "json_schema") {
      const json::Value* js = response_format.find("json_schema");
      const json::Value* schema =
          (js != nullptr && js->is_object()) ? js->find("schema") : nullptr;
      const json::Value* strict_v =
          (js != nullptr && js->is_object()) ? js->find("strict") : nullptr;
      const bool strict =
          (strict_v != nullptr && strict_v->is_bool()) ? strict_v->as_bool(false) : false;
      if (schema == nullptr || !schema->is_object()) {
        if (error != nullptr) *error = "json_schema requires object 'schema'";
        return nullptr;
      }
      grammar = mbufo::sampling::JsonConstraint::Compile(*schema, strict,
                                                         /*open_objects=*/true);
    } else {
      if (error != nullptr) *error = "unsupported response_format type: " + type;
      return nullptr;
    }
  } catch (const std::exception& e) {
    if (error != nullptr) *error = std::string("invalid response_format: ") + e.what();
    return nullptr;
  }
  auto vocab = GetOrBuildConstraintVocab(inst);
  if (!vocab) {
    if (error != nullptr) *error = "tokenizer vocabulary unavailable for json constraint";
    return nullptr;
  }
  auto tc = std::make_shared<mbufo::sampling::TokenConstraint>();
  tc->grammar = std::move(grammar);
  tc->vocabulary = std::move(vocab);
  return tc;
}

namespace {
// Adapts the LM's token-id sink to the serve-layer piece sink: decodes
// one token at a time and forwards complete UTF-8 prefixes.
// Forced dialect per NPU model kind: every kind declares its reasoning
// envelope handling here; unknown kinds fail loudly instead of leaking
// raw think markup into content. Qwen3.5/Qwen3-VL/LFM3-VL emit <think>
// blocks (their prompts open the envelope); the rest declare none.
const IChatDialect& DialectForNpuKind(ModelSpec::Kind kind) {
  switch (kind) {
    case ModelSpec::Kind::kQwen35:
    case ModelSpec::Kind::kQwen3Vl:
    case ModelSpec::Kind::kLfm3Vl:
      return QwenDialectInstance();
    case ModelSpec::Kind::kGotOcr:
    case ModelSpec::Kind::kInternVl:
    case ModelSpec::Kind::kSiglip:
    case ModelSpec::Kind::kPpOcr:
      return LlamaDialectInstance();  // declared: no reasoning envelope
  }
  throw std::logic_error("unhandled NPU model kind in DialectForNpuKind");
}

struct TokenPieceAdapter final : public eng::INpuTokenSink {
  template <typename DecodeFn>
  TokenPieceAdapter(DecodeFn&& decode_one,
                    TextGenerationBackend::ITokenSink* sink)
      : decode_one_(std::forward<DecodeFn>(decode_one)), sink_(sink) {}
  // Route pieces through the dialect reasoning filter when the model
  // declares an envelope; reasoning pieces go to reasoning_sink_ (or are
  // discarded), content pieces to sink_.
  void InitReasoningFilter(const IChatDialect& dialect, bool initial_inside,
                           TextGenerationBackend::ITokenSink* reasoning_sink) {
    const auto env = dialect.GetReasoningEnvelope();
    if (env.opener.empty() || sink_ == nullptr) return;
    reasoning_sink_ = reasoning_sink;
    filter_ = std::make_unique<chat_internal::StreamingTextFilter>(
        initial_inside ? TextGenerationBackend::InitialOutputState::kReasoning
                       : TextGenerationBackend::InitialOutputState::kAuto,
        [this](std::string_view piece, bool is_reasoning) {
          if (is_reasoning) {
            if (reasoning_sink_ == nullptr) return true;
            return reasoning_sink_->OnPiece(TokenPiece(piece, nullptr));
          }
          return sink_->OnPiece(TokenPiece(piece, nullptr));
        },
        false, false, false, std::span<const std::string_view>{},
        std::span<const std::string_view>{},
        std::span<const tokenization::ChatTool>{}, env.opener, env.closer);
  }

  bool OnToken(std::uint32_t id) override {
    pending_ += decode_one_(id);
    std::size_t cut = pending_.size();
    if (cut > 0) {
      std::size_t i = cut;
      while (i > 0 &&
             (static_cast<unsigned char>(pending_[i - 1]) & 0xC0) == 0x80 &&
             cut - i < 3)
        --i;
      if (i > 0) {
        const auto lead = static_cast<unsigned char>(pending_[i - 1]);
        const std::size_t need = lead < 0x80 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
        if (i - 1 + need > cut) cut = i - 1;
      }
    }
    if (cut == 0) return true;
    std::string emit = pending_.substr(0, cut);
    pending_.erase(0, cut);
    if (filter_ != nullptr) return filter_->Push(emit);
    return sink_->OnPiece(
        TokenPiece(std::string_view(emit), nullptr));
  }
  bool Flush() {
    if (filter_ != nullptr) {
      if (!pending_.empty()) {
        std::string tail = std::move(pending_);
        pending_.clear();
        if (!filter_->Push(tail)) return false;
      }
      return filter_->Finish(false);
    }
    if (pending_.empty()) return true;
    std::string tail = std::move(pending_);
    pending_.clear();
    return sink_->OnPiece(
        TokenPiece(std::string_view(tail), nullptr));
  }
  std::function<std::string(std::uint32_t)> decode_one_;
  TextGenerationBackend::ITokenSink* sink_;
  std::string pending_;
  std::unique_ptr<chat_internal::StreamingTextFilter> filter_;
  TextGenerationBackend::ITokenSink* reasoning_sink_{nullptr};
};
}  // namespace

/// Writes the reply together with those of other requests to this model. `mu`
/// is held on entry and exit; whoever holds it advances all replies.
void GenerateShared(LoadedInstance& inst, std::span<const float> last_hidden,
                    eng::VlmGeneration* g, core::FairMutex& mu) {
  using Clock = std::chrono::steady_clock;
  constexpr auto kSlice = std::chrono::milliseconds(250);
  inst.vlm_lm->Start(last_hidden, g);
  if (g->done)
    return;
  inst.replies.push_back(g);
  auto slice = Clock::now();
  while (!g->done) {
    inst.vlm_lm->Step(inst.replies);
    std::erase_if(inst.replies, [](const auto* r) { return r->done; });
    if (!g->done && Clock::now() - slice >= kSlice) {
      if (mu.Contended())
        mu.LetOthers();
      slice = Clock::now();
    }
  }
}

/// `mu` serializes the NPU and is held by the caller.
bool RunVlmInference(LoadedInstance& inst, core::FairMutex& mu,
                     npuc::NpuQuantGemmEngine* quant_engine,
                     npuc::NpuPrefixCache& prefix_cache,
                     std::span<const std::uint8_t> image_bytes,
                     std::string_view prompt,
                     const NpuVisionRequestOptions& options,
                     std::string* reply_text, std::size_t* prompt_tokens,
                     std::size_t* completion_tokens,
                     NpuVisionTelemetry* telemetry, std::string* error) {
  using Clock = std::chrono::steady_clock;
  const bool is_lfm3 = inst.spec.kind == ModelSpec::Kind::kLfm3Vl;
  const auto kv_fmt = ResolveSnapshotKvFormat();
  // Each reply keeps its own KV cache; more of them would not be any faster.
  while (inst.replies.size() >= npuc::Qwen3NpuDecoder::kBatchRows)
    mu.LetOthers();
  if (!inst.vlm_lm->BeginText(error))
    return false;
  inst.vlm_lm->SetRuntimeKvFormat(kv_fmt);
  const std::string compat_id = MakeSnapshotCompatId(inst, kv_fmt);
  const std::string image_sha = mbufo::crypto::Sha256Hex(image_bytes);
  const ReasoningCapability reasoning_cap =
      CapabilityForVisionKind(inst.spec.kind);

  NpuVisionTelemetry tel;
  tel.kv_format = npuc::SnapshotKvFormatName(kv_fmt);

  // Validate / compile sampling + optional response_format JSON constraint
  // BEFORE encoding post_ids so reasoning-capable templates can close the
  // <think> block when pure JSON output is requested.
  mbufo::sampling::SamplingConfig sc = options.sampling;
  if (options.response_format.is_object() && !sc.constraint) {
    std::string cerr;
    sc.constraint =
        CompileResponseFormatConstraint(inst, options.response_format, &cerr);
    if (!sc.constraint && !cerr.empty()) {
      if (error != nullptr) *error = cerr;
      return false;
    }
  }
  try {
    sc.Validate();
  } catch (const std::exception& e) {
    if (error != nullptr) *error = e.what();
    return false;
  }

  // Build prompt token templates up-front so we can compute prefix cache keys
  // BEFORE running the vision tower.
  std::vector<TokenId> pre_ids;
  std::vector<TokenId> post_ids;
  const std::string pstr =
      prompt.empty()
          ? (inst.spec.kind == ModelSpec::Kind::kGotOcr
                 ? "OCR: "
                 : "Describe the image and transcribe any visible text.")
          : std::string(prompt);
  const bool force_direct_json = sc.constraint != nullptr;
  const IChatDialect& reasoning_dialect = DialectForNpuKind(inst.spec.kind);
  // Thinking off = the closed empty-think generation prompt; if the model
  // opens a think block itself the kAuto filter still splits it.
  const bool closed_think =
      force_direct_json ||
      !options.reasoning.enabled.value_or(reasoning_cap.default_enabled);
  const bool reasoning_initial_inside =
      !closed_think && reasoning_cap.support == ThinkingSupport::kNative;

  if (inst.spec.kind == ModelSpec::Kind::kGotOcr) {
    pre_ids = inst.tokenizer.Encode(
        "<|im_start|>system\nYou should follow the instructions carefully and "
        "explain your answers in detail.<|im_end|>\n<|im_start|>user\n<img>");
    post_ids = inst.tokenizer.Encode("</img>\n" + pstr +
                                     "<|im_end|>\n<|im_start|>assistant\n");
  } else if (inst.spec.kind == ModelSpec::Kind::kInternVl) {
    pre_ids = inst.tokenizer.Encode(
        "<|im_start|>"
        "system\n你是书生·万象，英文名是InternVL，是由上海人工智能实验室、清华"
        "大学及多家合作单位联合开发的多模态大语言模型。<|im_end|>\n<|im_start|>"
        "user\n<img>");
    post_ids = inst.tokenizer.Encode("</img>\n" + pstr +
                                     "<|im_end|>\n<|im_start|>assistant\n");
  } else if (is_lfm3) {
    pre_ids = inst.tokenizer.Encode(
        "<|startoftext|><|im_start|>user\n<|vision_start|>");
    post_ids = inst.tokenizer.Encode(
        "<|vision_end|>" + pstr +
        (closed_think
             ? "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
             : "<|im_end|>\n<|im_start|>assistant\n<think>\n"));
  } else {
    pre_ids = inst.tokenizer.Encode("<|im_start|>user\n<|vision_start|>");
    post_ids = inst.tokenizer.Encode(
        "<|vision_end|>" + pstr +
        (closed_think
             ? "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
             : "<|im_end|>\n<|im_start|>assistant\n<think>\n"));
  }

  const std::size_t H =
      inst.spec.kind == ModelSpec::Kind::kGotOcr
          ? 1024
          : (inst.spec.kind == ModelSpec::Kind::kInternVl
                 ? 896
                 : (inst.spec.kind == ModelSpec::Kind::kQwen35
                        ? (inst.spec.hidden != 0 ? inst.spec.hidden : 2560)
                        : 2048));

  const std::string pre_blob = EncodeTokenIdsBlob(pre_ids);
  const std::string post_blob = EncodeTokenIdsBlob(post_ids);
  const std::string img_key =
      npuc::NpuPrefixCache::MakeKey(compat_id, "img", image_sha, pre_blob);
  const std::string full_key = npuc::NpuPrefixCache::MakeKey(
      compat_id, "full", image_sha, pre_blob + post_blob);

  std::shared_ptr<const npuc::Qwen3NpuSnapshot> full_snap;
  std::shared_ptr<const npuc::Qwen3NpuSnapshot> img_snap;
  const bool cache_allowed = options.use_cache &&
                             std::getenv("MBUFO_NPU_NO_PREFIX_CACHE") == nullptr;
  if (cache_allowed) {
    full_snap = prefix_cache.Lookup(full_key, compat_id);
    if (full_snap && full_snap->last_hidden.size() < H) {
      full_snap.reset();
    }
    if (!full_snap) {
      img_snap = prefix_cache.Lookup(img_key, compat_id);
    }
  }

  std::vector<float> last_hidden;
  std::size_t T = 0;
  std::size_t cap_new = 0;
  double npu_ms = 0.0;

  if (full_snap) {
    // EXACT REPEAT HIT: skip ViT and 100% of prefill!
    T = full_snap->pos;
    cap_new = std::clamp<std::size_t>(
        options.max_tokens == 0 ? 512 : options.max_tokens, 1,
        2048 - std::min<std::size_t>(T + 8, 2040));
    if (inst.spec.kind == ModelSpec::Kind::kQwen3Vl) {
      std::vector<float> cs, sn;
      std::size_t rope_rows = 0;
      BuildQwen3VlMrope(pre_ids.size(), 14, post_ids.size(), cap_new, &cs, &sn,
                        &rope_rows);
      inst.vlm_lm->SetRope(std::move(cs), std::move(sn), rope_rows);
    }
    const auto tr0 = Clock::now();
    if (!inst.vlm_lm->RestoreSnapshot(*full_snap, error)) return false;
    tel.cache_restore_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();
    tel.cache_hit = true;
    tel.cache_kind = "full_prefix";
    tel.cached_prefix_tokens = T;
    last_hidden = full_snap->last_hidden;
  } else if (img_snap) {
    // IMAGE-PREFIX HIT: skip ViT and image-prefix prefill; append only post_ids!
    const std::size_t P_img = img_snap->pos;
    T = P_img + post_ids.size();
    cap_new = std::clamp<std::size_t>(
        options.max_tokens == 0 ? 512 : options.max_tokens, 1,
        2048 - std::min<std::size_t>(T + 8, 2040));
    if (inst.spec.kind == ModelSpec::Kind::kQwen3Vl) {
      std::vector<float> cs, sn;
      std::size_t rope_rows = 0;
      BuildQwen3VlMrope(pre_ids.size(), 14, post_ids.size(), cap_new, &cs, &sn,
                        &rope_rows);
      inst.vlm_lm->SetRope(std::move(cs), std::move(sn), rope_rows);
    }
    const auto tr0 = Clock::now();
    if (!inst.vlm_lm->RestoreSnapshot(*img_snap, error)) return false;
    tel.cache_restore_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();
    tel.cache_hit = true;
    tel.cache_kind = "image_prefix";
    tel.cached_prefix_tokens = P_img;
    const auto tp0 = Clock::now();
    const auto e_post = inst.vlm_lm->Embed(post_ids);
    if (!inst.vlm_lm->PrefillAppend(e_post, post_ids.size(), &last_hidden,
                                    &npu_ms, error)) {
      return false;
    }
    tel.prefill_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
    if (cache_allowed) {
      prefix_cache.Store(full_key,
                         inst.vlm_lm->CaptureSnapshot(compat_id, kv_fmt,
                                                      last_hidden));
    }
  } else {
    // COLD MISS: run ViT, prefill image prefix (cache img_key), append post_ids
    // (cache full_key).
    const auto tv0 = Clock::now();
    mbufo::core::Image img = mbufo::core::DecodeImage(image_bytes);
    std::vector<eng::PaddleTensor> vis_out;
    eng::PaddleTensor x_in;
    if (is_lfm3) {
      const auto* vw =
          static_cast<const Lfm3VisionWeights*>(inst.lfm3_vision.get());
      if (vw == nullptr || !vw->ok) {
        if (error != nullptr) *error = "lfm3 vision weights not loaded";
        return false;
      }
      eng::PaddleTensor feat;
      std::size_t ntok = 0;
      if (quant_engine == nullptr ||
          !RunLfm3Vision(quant_engine, *vw, img, &feat.data, &ntok, error)) {
        if (error != nullptr && error->empty())
          *error = "lfm3 vision tower failed";
        return false;
      }
      feat.shape = {1, static_cast<long long>(ntok), 2048};
      vis_out.push_back(std::move(feat));
    } else if (inst.spec.kind == ModelSpec::Kind::kGotOcr) {
      x_in.shape = {1, 3, 1024, 1024};
      x_in.data = ResizeNormalizeChw(img, 1024, 1024,
                                     {0.48145466F, 0.4578275F, 0.40821073F},
                                     {0.26862954F, 0.26130258F, 0.27577711F});
    } else if (inst.spec.kind == ModelSpec::Kind::kInternVl) {
      x_in.shape = {1, 3, 448, 448};
      x_in.data = ResizeNormalizeChw(img, 448, 448, {0.485F, 0.456F, 0.406F},
                                     {0.229F, 0.224F, 0.225F});
    } else {
      x_in.shape = {1, 784, 1536};
      auto chw = ResizeNormalizeChw(img, 448, 448, {0.5F, 0.5F, 0.5F},
                                    {0.5F, 0.5F, 0.5F});
      x_in.data = MakeQwen3VlPatches(chw);
    }
    if (!is_lfm3 && !inst.vision->Run(x_in, &vis_out, error))
      return false;
    if (vis_out.empty()) {
      if (error != nullptr) *error = "vision graph returned no outputs";
      return false;
    }
    const std::size_t img_tok_count = ImageTokenCountFor(inst, vis_out);
    if (vis_out[0].data.size() < img_tok_count * H) {
      if (error != nullptr) *error = "vision output size mismatch";
      return false;
    }
    tel.vision_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();

    const std::size_t P_img = pre_ids.size() + img_tok_count;
    T = P_img + post_ids.size();
    cap_new = std::clamp<std::size_t>(
        options.max_tokens == 0 ? 512 : options.max_tokens, 1,
        2048 - std::min<std::size_t>(T + 8, 2040));

    if (inst.spec.kind == ModelSpec::Kind::kQwen3Vl) {
      std::vector<float> cs, sn;
      std::size_t rope_rows = 0;
      BuildQwen3VlMrope(pre_ids.size(), 14, post_ids.size(), cap_new, &cs, &sn,
                        &rope_rows);
      inst.vlm_lm->SetRope(std::move(cs), std::move(sn), rope_rows);
      static constexpr std::array<std::size_t, 3> kDsLayers = {0, 1, 2};
      for (std::size_t k = 0; k < 3; ++k) {
        if (1 + k < vis_out.size() &&
            vis_out[1 + k].data.size() >= img_tok_count * H) {
          std::vector<float> inj(P_img * H, 0.0F);
          std::copy_n(vis_out[1 + k].data.data(), img_tok_count * H,
                      inj.data() + pre_ids.size() * H);
          inst.vlm_lm->SetDeepstack(kDsLayers[k], std::move(inj));
        }
      }
    }

    const auto tp0 = Clock::now();
    std::vector<float> img_rows;
    img_rows.reserve(P_img * H);
    const auto e_pre = inst.vlm_lm->Embed(pre_ids);
    img_rows.insert(img_rows.end(), e_pre.begin(), e_pre.end());
    img_rows.insert(img_rows.end(), vis_out[0].data.begin(),
                    vis_out[0].data.begin() + img_tok_count * H);
    std::vector<float> img_last_hidden;
    if (!inst.vlm_lm->PrefillPrefix(img_rows, P_img, &img_last_hidden, &npu_ms,
                                    error)) {
      return false;
    }
    if (cache_allowed) {
      prefix_cache.Store(img_key,
                         inst.vlm_lm->CaptureSnapshot(compat_id, kv_fmt,
                                                      img_last_hidden));
    }
    const auto e_post = inst.vlm_lm->Embed(post_ids);
    if (!inst.vlm_lm->PrefillAppend(e_post, post_ids.size(), &last_hidden,
                                    &npu_ms, error)) {
      return false;
    }
    if (cache_allowed) {
      prefix_cache.Store(full_key,
                         inst.vlm_lm->CaptureSnapshot(compat_id, kv_fmt,
                                                      last_hidden));
    }
    tel.prefill_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
  }

  if (reasoning_initial_inside && reasoning_cap.supports_budget &&
      options.reasoning.budget_tokens) {
    const auto env = reasoning_dialect.GetReasoningEnvelope();
    const auto closer = inst.tokenizer.Encode(std::string(env.closer));
    // Close the block the way the model writes it; a bare closer in the middle
    // of a line makes it write its own closer again.
    const auto forced =
        inst.tokenizer.Encode("\n" + std::string(env.closer) + "\n\n");
    if (closer.size() == 1) {
      auto budget = std::make_shared<mbufo::sampling::ReasoningBudget>();
      budget->tokens = *options.reasoning.budget_tokens;
      budget->forced.assign(forced.begin(), forced.end());
      budget->ends.assign(closer.begin(), closer.end());
      sc.reasoning_budget = std::move(budget);
    }
  }
  std::vector<mbufo::sampling::TokenId> history;
  history.reserve(pre_ids.size() + post_ids.size());
  history.insert(history.end(), pre_ids.begin(), pre_ids.end());
  history.insert(history.end(), post_ids.begin(), post_ids.end());
  mbufo::sampling::SamplerState sampler(sc, history);

  eng::VlmGeneration reply;
  reply.max_new = cap_new;
  eng::VlmGenerateOptions& gen_opt = reply.opt;
  gen_opt.sampler = &sampler;
  gen_opt.is_cancelled = options.is_cancelled;

  static const bool prof_on = std::getenv("MBUFO_VISION_PROF") != nullptr;
  if (prof_on) {
    std::fprintf(stderr, "[vision-prof] prompt laps:");
    for (int k = 0; k < 12; ++k)
      std::fprintf(stderr, " %.0f", core::npu::qwen3_detail::g_prof2[1][k]);
    std::fprintf(stderr, "\n");
    std::memset(core::npu::qwen3_detail::g_prof2, 0,
                sizeof(core::npu::qwen3_detail::g_prof2));
    std::memset(core::npu::qwen3_detail::g_prof, 0,
                sizeof(core::npu::qwen3_detail::g_prof));
    if (quant_engine != nullptr) quant_engine->ResetStats();
  }

  const auto td0 = Clock::now();
  TokenPieceAdapter token_adapter(
      [&inst](std::uint32_t id) {
        const std::array<mbufo::sampling::TokenId, 1> one{id};
        return inst.tokenizer.Decode(one);
      },
      options.token_sink);
  if (options.token_sink != nullptr) {
    token_adapter.InitReasoningFilter(reasoning_dialect,
                                      reasoning_initial_inside,
                                      options.reasoning_sink);
    gen_opt.token_sink = &token_adapter;
  }
  GenerateShared(inst, last_hidden, &reply, mu);
  if (!reply.error.empty()) {
    if (error != nullptr)
      *error = reply.error;
    return false;
  }
  const std::vector<std::uint32_t>& gen_ids = reply.out;
  npu_ms += reply.npu_ms;
  if (options.token_sink != nullptr) (void)token_adapter.Flush();
  tel.decode_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
  tel.npu_ms = npu_ms;

  if (prof_on) {
    using namespace core::npu::qwen3_detail;
    static const char* nm[] = {"reads+resid", "in-norm", "qkv-gemm",
                               "qknorm+rope", "attention", "o-gemm+kvcopy",
                               "resid+post-norm", "gateup-gemm", "silu*up",
                               "down-gemm", "kv-commit"};
    for (int r = 0; r < 2; ++r) {
      std::fprintf(stderr, "[vision-prof] %s (%.0f calls, %zu new):",
                   r == 0 ? "decode" : "prefill", g_prof2[r][11],
                   gen_ids.size());
      for (int k = 0; k < 11; ++k)
        std::fprintf(stderr, " %s %.0f", nm[k], g_prof2[r][k]);
      std::fprintf(stderr, "\n");
    }
    std::fprintf(stderr,
                 "[vision-prof] run_layers %.0f linear %.0f head %.0f reads "
                 "%.0f | vis %.0fms prefill %.0fms decode %.0fms npu %.0fms "
                 "cache=%s(%zu)\n",
                 g_prof[0], g_prof[1], g_prof[2], g_prof[3], tel.vision_ms,
                 tel.prefill_ms, tel.decode_ms, tel.npu_ms,
                 tel.cache_kind.c_str(), tel.cached_prefix_tokens);
  }

  *reply_text = inst.tokenizer.Decode(gen_ids);
  {
    auto parts = reasoning_dialect.SplitReasoning(*reply_text,
                                                  reasoning_initial_inside, {});
    if (parts.found) {
      if (options.reasoning_text != nullptr)
        *options.reasoning_text = std::move(parts.reasoning);
      *reply_text = std::move(parts.content);
    }
  }
  if (prompt_tokens != nullptr) *prompt_tokens = T;
  if (completion_tokens != nullptr) *completion_tokens = gen_ids.size();
  tel.hit_token_limit =
      !gen_ids.empty() && gen_ids.size() >= cap_new &&
      std::ranges::find(inst.eos, gen_ids.back()) == inst.eos.end();
  if (telemetry != nullptr) *telemetry = std::move(tel);
  return true;
}

}  // namespace

namespace {
bool EmbedImage(const LoadedInstance& inst,
                std::span<const std::uint8_t> image_bytes,
                std::vector<float>* embedding, std::string* error) {
  mbufo::core::Image img = mbufo::core::DecodeImage(image_bytes);
  const int S = inst.spec.image_size;
  eng::PaddleTensor x_in;
  x_in.shape = {1, 3, S, S};
  x_in.data =
      ResizeNormalizeChw(img, S, S, {0.5F, 0.5F, 0.5F}, {0.5F, 0.5F, 0.5F});
  std::vector<eng::PaddleTensor> outs;
  if (!inst.vision->Run(x_in, &outs, error))
    return false;
  if (outs.empty() || outs[0].data.empty()) {
    if (error != nullptr)
      *error = "siglip returned empty output";
    return false;
  }
  *embedding = std::move(outs[0].data);
  double norm_sq = 0.0;
  for (float v : *embedding)
    norm_sq += static_cast<double>(v) * v;
  const float inv =
      norm_sq > 0.0 ? static_cast<float>(1.0 / std::sqrt(norm_sq)) : 1.0F;
  for (float& v : *embedding)
    v *= inv;
  return true;
}

// 192x64 PNG reading "Hello": the OCR recognizer only runs on detected text.
constexpr std::uint8_t kWarmupPng[] = {
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d,
    0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0xc0, 0x00, 0x00, 0x00, 0x40,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x64, 0x17, 0x45, 0x72, 0x00, 0x00, 0x00,
    0xa5, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0xed, 0xd4, 0x31, 0x0e, 0x82,
    0x40, 0x10, 0x85, 0xe1, 0x7f, 0x90, 0x82, 0x0e, 0x4a, 0x3a, 0x36, 0xde,
    0xc2, 0x9b, 0x59, 0xc9, 0x86, 0x13, 0x78, 0x24, 0x3a, 0x6f, 0x61, 0xb6,
    0xb0, 0xa0, 0x73, 0xb5, 0xc2, 0x84, 0x30, 0x16, 0x36, 0x90, 0x5d, 0x13,
    0x29, 0x31, 0x4c, 0xfb, 0x65, 0xf2, 0xe6, 0x6d, 0xb1, 0xa2, 0xc4, 0x27,
    0x61, 0x83, 0xd5, 0xc3, 0x8d, 0x27, 0x60, 0xcc, 0x8a, 0x7a, 0x34, 0xc0,
    0x6b, 0x76, 0x70, 0x0a, 0x80, 0xd6, 0x23, 0x74, 0x5d, 0xb8, 0x31, 0xd2,
    0x82, 0x1b, 0x42, 0x18, 0x4e, 0x0e, 0x2e, 0xd7, 0x59, 0x88, 0xaa, 0x43,
    0xbc, 0xe6, 0x55, 0x95, 0x7b, 0x9d, 0xcc, 0x67, 0x43, 0xb0, 0x50, 0x64,
    0xbf, 0x9e, 0xbb, 0x53, 0x7f, 0x17, 0x8b, 0x82, 0x5d, 0xd2, 0xbc, 0x07,
    0x13, 0x01, 0xd1, 0x1e, 0xdc, 0x92, 0xb7, 0x2a, 0x00, 0x89, 0x85, 0x2b,
    0xe7, 0x6f, 0xe1, 0x16, 0x7c, 0x1f, 0x42, 0x56, 0x17, 0x70, 0x7c, 0x84,
    0x90, 0x36, 0xc0, 0x61, 0x1f, 0x42, 0x82, 0x01, 0x93, 0x46, 0x7a, 0xd8,
    0x16, 0xca, 0x72, 0x0a, 0xb2, 0x7d, 0x32, 0xff, 0x0a, 0x6f, 0xae, 0xa3,
    0x36, 0xab, 0x22, 0x0c, 0x22, 0xfc, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
    0x4e, 0x44, 0xae, 0x42, 0x60, 0x82};
}  // namespace

// No default case: a new kind does not compile until it defines its warmup.
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic error "-Wswitch"
#endif
bool WarmInstance(LoadedInstance& inst, core::FairMutex& mu,
                  eng::HrxNpuRuntime& rt, npuc::NpuPrefixCache& prefix_cache,
                  std::string* error) {
  try {
    switch (inst.spec.kind) {
      case ModelSpec::Kind::kPpOcr: {
        eng::PpOcrEngine::PageResult page;
        return inst.ppocr->RecognizePage(mbufo::core::DecodeImage(kWarmupPng),
                                         &page, error);
      }
      case ModelSpec::Kind::kSiglip: {
        std::vector<float> embedding;
        return EmbedImage(inst, kWarmupPng, &embedding, error);
      }
      case ModelSpec::Kind::kGotOcr:
      case ModelSpec::Kind::kInternVl:
      case ModelSpec::Kind::kQwen3Vl:
      case ModelSpec::Kind::kQwen35:
      case ModelSpec::Kind::kLfm3Vl: {
        NpuVisionRequestOptions options;
        options.max_tokens = 2;
        options.sampling.temperature = 0.0F;
        options.reasoning.enabled = false;
        options.use_cache = false;
        std::string reply;
        std::size_t prompt_tokens = 0, completion_tokens = 0;
        return RunVlmInference(inst, mu, rt.quant(), prefix_cache, kWarmupPng,
                               "OCR: ", options, &reply, &prompt_tokens,
                               &completion_tokens, nullptr, error);
      }
    }
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error = e.what();
  }
  return false;
}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

bool NpuVisionService::RunOcr(const std::string& requested_model,
                              std::span<const std::uint8_t> image_bytes,
                              std::string_view prompt, std::string* used_model,
                              json::Value* result_json, std::string* error) {
  std::lock_guard lock(impl()->mu);
  LoadedInstance* inst = impl()->FindLoaded(requested_model, "ocr");
  if (inst == nullptr && requested_model.empty()) {
    // Allow VLM fallback if user loaded internvl/qwen3-vl for OCR
    inst = impl()->FindLoaded("", "vision");
  }
  if (inst == nullptr) {
    if (error != nullptr) {
      *error = requested_model.empty()
                   ? "no OCR or Vision model loaded (load ppocrv5-npu or "
                     "got-ocr2-npu in /admin)"
                   : "model '" + requested_model + "' is not loaded";
    }
    return false;
  }
  *used_model = inst->spec.id;
  const ModelUse use(*inst);

  if (inst->spec.kind == ModelSpec::Kind::kPpOcr) {
    mbufo::core::Image img = mbufo::core::DecodeImage(image_bytes);
    eng::PpOcrEngine::PageResult page;
    if (!inst->ppocr->RecognizePage(img, &page, error))
      return false;

    std::string full_text;
    json::Value lines = json::Value::array();
    for (std::size_t i = 0; i < page.lines.size(); ++i) {
      if (i > 0)
        full_text.push_back('\n');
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
      prompt.empty() ? (inst->spec.kind == ModelSpec::Kind::kGotOcr
                            ? "OCR: "
                            : "Transcribe all visible text in this image "
                              "accurately without commentary.")
                     : std::string(prompt);
  NpuVisionRequestOptions ocr_opt;
  ocr_opt.max_tokens = 768;
  ocr_opt.reasoning.enabled = false;  // the reply is the transcript itself
  if (!RunVlmInference(*inst, impl()->mu, impl()->hrx_rt.quant(),
                       impl()->prefix_cache, image_bytes, ocr_prompt, ocr_opt,
                       &reply, &p_tok, &c_tok, nullptr, error)) {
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

bool NpuVisionService::RunVisionChat(
    const std::string& requested_model,
    std::span<const std::uint8_t> image_bytes, std::string_view prompt,
    std::size_t max_tokens, std::string* used_model, std::string* reply_text,
    std::size_t* prompt_tokens, std::size_t* completion_tokens,
    std::string* error) {
  NpuVisionRequestOptions opt;
  opt.max_tokens = max_tokens;
  return RunVisionChatWithOptions(requested_model, image_bytes, prompt, opt,
                                  used_model, reply_text, prompt_tokens,
                                  completion_tokens, nullptr, error);
}

bool NpuVisionService::RunVisionChatWithOptions(
    const std::string& requested_model,
    std::span<const std::uint8_t> image_bytes, std::string_view prompt,
    const NpuVisionRequestOptions& options, std::string* used_model,
    std::string* reply_text, std::size_t* prompt_tokens,
    std::size_t* completion_tokens, NpuVisionTelemetry* telemetry,
    std::string* error) {
  std::lock_guard lock(impl()->mu);
  LoadedInstance* inst = impl()->FindChat(requested_model);
  if (inst == nullptr) {
    if (error != nullptr) {
      *error = requested_model.empty()
                   ? "no Vision or OCR model loaded"
                   : "model '" + requested_model + "' is not loaded";
    }
    return false;
  }
  *used_model = inst->spec.id;
  const ModelUse use(*inst);

  if (inst->spec.kind == ModelSpec::Kind::kPpOcr) {
    mbufo::core::Image img = mbufo::core::DecodeImage(image_bytes);
    eng::PpOcrEngine::PageResult page;
    if (!inst->ppocr->RecognizePage(img, &page, error))
      return false;
    std::string full_text;
    for (std::size_t i = 0; i < page.lines.size(); ++i) {
      if (i > 0)
        full_text.push_back('\n');
      full_text += page.lines[i].text;
    }
    *reply_text = std::move(full_text);
    if (prompt_tokens != nullptr)
      *prompt_tokens = 0;
    if (completion_tokens != nullptr)
      *completion_tokens = 0;
    return true;
  }

  if (inst->spec.kind == ModelSpec::Kind::kSiglip) {
    if (error != nullptr) {
      *error =
          "siglip produces image embeddings (/v1/embeddings), not chat text";
    }
    return false;
  }

  return RunVlmInference(*inst, impl()->mu, impl()->hrx_rt.quant(),
                         impl()->prefix_cache, image_bytes, prompt, options,
                         reply_text, prompt_tokens, completion_tokens,
                         telemetry, error);
}

void NpuVisionService::SetPrefixCacheDiskDir(const std::string& dir,
                                             std::size_t budget_bytes) {
  impl()->prefix_cache.SetDiskDir(dir, budget_bytes);
}

mbufo::core::npu::NpuPrefixCacheStats NpuVisionService::PrefixCacheStats() const {
  return impl()->prefix_cache.Stats();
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
      *error =
          "no SigLIP model loaded (load siglip-base-npu or siglip-so400m-npu "
          "in /admin)";
    }
    return false;
  }
  *used_model = inst->spec.id;
  const ModelUse use(*inst);

  return EmbedImage(*inst, image_bytes, embedding, error);
}

}  // namespace mbufo::server
