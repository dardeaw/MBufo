// DFlash draft artifact binding: `dflash` GGUF (depth-pruned dense decoder).
// Q4_K/Q6_K/Q8_0 weights dequantize to F32 once at load (the draft is tiny;
// F32 keeps the draft GEMM path uniform via fn::SmallGemm).
#include "src/models/glimmer/draft_model.hpp"

#include <cstring>

#include "src/core/compute/gemm/gemm.hpp"
#include "src/core/quant/ggml_dequant.hpp"

namespace mbufo::models::glimmer::draft {
namespace {

struct Reader {
  const core::GgufReader& gguf;
  std::string* error;
  bool ok{true};

  void Fail(std::string message) {
    if (ok && error != nullptr) {
      *error = std::move(message);
    }
    ok = false;
  }

  std::uint32_t U32(std::string_view key) {
    const auto value = gguf.GetMetadataUint32(key);
    if (!value.has_value()) {
      Fail("missing or invalid GGUF integer " + std::string(key));
      return 0;
    }
    return *value;
  }

  std::uint32_t U32Opt(std::string_view key, std::uint32_t fallback) {
    return gguf.GetMetadataUint32(key).value_or(fallback);
  }
};

}  // namespace

std::optional<DraftConfig> DraftConfig::FromGguf(
    const core::GgufReader& gguf, std::string* error_msg) {
  Reader r{gguf, error_msg};
  if (gguf.GetMetadataString("general.architecture") != "dflash") {
    r.Fail("GGUF architecture is not dflash");
    return std::nullopt;
  }
  DraftConfig c;
  c.num_layers = r.U32("dflash.block_count");
  // Geometry from the artifact (fall back to the Glimmer family defaults).
  c.hidden_size = r.U32Opt("dflash.embedding_length", 6656);
  c.intermediate_size = r.U32Opt("dflash.feed_forward_length", 19968);
  c.num_heads = r.U32Opt("dflash.attention.head_count", 32);
  c.num_kv_heads = r.U32Opt("dflash.attention.head_count_kv", 8);
  c.head_dim = r.U32Opt("dflash.attention.key_length", 128);
  if (c.head_dim == 0)
    c.head_dim = r.U32Opt("dflash.attention.value_length", 128);
  c.context_length = r.U32Opt("dflash.context_length", 131072);
  if (const auto theta = gguf.GetMetadataFloat32("dflash.rope.freq_base")) {
    c.rope_theta = *theta;
  }
  if (const auto eps =
          gguf.GetMetadataFloat32("dflash.attention.layer_norm_rms_epsilon")) {
    c.rms_eps = *eps;
  }
  c.sliding_window = r.U32Opt("dflash.attention.sliding_window", 2048);
  c.block_size = r.U32Opt("dflash.block_size", 16);
  c.conv_kernel = r.U32Opt("dflash.conv_kernel_size", 0);
  c.conv_group = r.U32Opt("dflash.conv_group_size", 0);
  c.selector_rank = r.U32Opt("dflash.selector_rank", 0);
  c.selector_top_k = r.U32Opt("dflash.selector_top_k", 0);
  if (const auto v = gguf.GetMetadataFloat32("dflash.logit_scale"))
    c.logit_scale = *v;
  if (const auto v = gguf.GetMetadataFloat32("dflash.final_logit_softcapping"))
    c.final_logit_softcapping = *v;
  if (gguf.FindTensor("selector_hidden.weight") != nullptr &&
      (c.selector_rank == 0 || c.selector_top_k == 0 || c.conv_kernel == 0 ||
       c.conv_group == 0 || c.hidden_size % c.conv_group != 0 ||
       c.selector_top_k * c.selector_top_k > 1024 || c.selector_top_k > 32)) {
    r.Fail("dflash2 artifact is missing or has invalid conv/selector metadata");
    return std::nullopt;
  }
  // target layers: `dflash.target_layers` (also accept `target_layer_ids`).
  c.target_layer_ids.clear();
  {
    const auto* meta = gguf.FindMetadata("dflash.target_layers");
    if (meta == nullptr)
      meta = gguf.FindMetadata("dflash.target_layer_ids");
    if (meta != nullptr) {
      if (const auto* u =
              std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
        for (auto v : *u)
          c.target_layer_ids.push_back(static_cast<std::uint32_t>(v));
      } else if (const auto* s =
                     std::get_if<std::vector<std::int64_t>>(&meta->value)) {
        for (auto v : *s)
          c.target_layer_ids.push_back(static_cast<std::uint32_t>(v));
      }
    }
  }
  // Block-diffusion mask token for the [id_last, mask * k] draft block.
  c.mask_token_id = r.U32("tokenizer.ggml.mask_token_id");
  // No embedding and no vocabulary head in the artifact: the draft
  // consumes fused target features and predicts with the target head.
  // The backend fills vocab_size from the target model.
  c.vocab_size = 0;
  if (c.num_layers == 0 ||
      c.target_layer_ids.size() != c.num_layers) {
    r.Fail("dflash artifact has inconsistent dimensions");
    return std::nullopt;
  }
  if (!r.ok)
    return std::nullopt;
  return c;
}

namespace {

// Dequantize one GGUF tensor to host F32 (F32/BF16 pass through, Q4_K/Q6_K
// and Q8_0 ride the shared core dequantizers).
bool DequantToF32(const core::GgufTensorInfo& info, std::vector<float>& out,
                  std::string* error) {
  namespace quant = mbufo::quant;
  const std::uint64_t elems = info.ElementCount();
  if (elems == 0) {
    if (error != nullptr && error->empty())
      *error = "dflash tensor is empty";
    return false;
  }
  out.assign(static_cast<std::size_t>(elems), 0.0f);
  switch (info.type) {
    case core::GgmlType::kF32:
      std::memcpy(out.data(), info.data, out.size() * sizeof(float));
      return true;
    case core::GgmlType::kBF16: {
      const auto* s = static_cast<const std::uint16_t*>(info.data);
      for (std::size_t i = 0; i < out.size(); ++i) {
        const std::uint32_t bits = static_cast<std::uint32_t>(s[i]) << 16;
        std::memcpy(&out[i], &bits, sizeof(float));
      }
      return true;
    }
    case core::GgmlType::kF16: {
      const auto* s = static_cast<const std::uint16_t*>(info.data);
      for (std::size_t i = 0; i < out.size(); ++i) {
        const std::uint32_t bits = static_cast<std::uint32_t>(s[i]) << 16;
        // F16 -> F32 via bit manipulation (exponent rebias).
        std::uint32_t sign = (bits >> 16) & 0x8000u;
        std::uint32_t exp = (bits >> 10) & 0x1Fu;
        std::uint32_t mant = bits & 0x3FFu;
        std::uint32_t f;
        if (exp == 0) {
          f = 0;
        } else if (exp == 31) {
          f = (sign << 16) | 0x7F800000u;
        } else {
          f = (sign << 16) | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
        std::memcpy(&out[i], &f, sizeof(float));
      }
      return true;
    }
    case core::GgmlType::kQ8_0:
    case core::GgmlType::kQ4_K:
    case core::GgmlType::kQ6_K: {
      // Contiguous row-major dequant via the shared per-row kernels.
      const std::size_t row_elems = static_cast<std::size_t>(info.dimensions[0]);
      const std::size_t nrows = out.size() / row_elems;
      const std::uint8_t* src = static_cast<const std::uint8_t*>(info.data);
      const std::size_t row_bytes = info.size_bytes / nrows;
      for (std::size_t r = 0; r < nrows; ++r) {
        float* dst = out.data() + r * row_elems;
        switch (info.type) {
          case core::GgmlType::kQ8_0:
            quant::DequantizeQ8_0(src + r * row_bytes, dst, row_elems);
            break;
          case core::GgmlType::kQ4_K:
            quant::DequantizeQ4_K(src + r * row_bytes, dst, row_elems);
            break;
          case core::GgmlType::kQ6_K:
            quant::DequantizeQ6_K(src + r * row_bytes, dst, row_elems);
            break;
          default:
            break;
        }
      }
      return true;
    }
    default:
      break;
  }
  if (error != nullptr && error->empty())
    *error = "dflash tensor has unsupported quant type";
  return false;
}

}  // namespace

std::optional<DraftModelWeights> DraftModelWeights::Bind(
    const core::GgufReader& reader, std::vector<void*>& owned,
    std::string* error_msg) {
  auto config = DraftConfig::FromGguf(reader, error_msg);
  if (!config.has_value())
    return std::nullopt;
  DraftModelWeights w;
  w.config = *config;
  const std::uint64_t hidden = config->hidden_size;
  // Fusion width: one hidden vector per tapped target layer.
  const std::uint64_t enc_in =
      static_cast<std::uint64_t>(config->target_layer_ids.size()) * hidden;

  auto mirror = [&](const std::string& name, DraftTensorRef& ref,
                    std::uint64_t cols, std::uint64_t rows,
                    bool as_f32 = false) -> bool {
    const auto* info = reader.FindTensor(name);
    if (info == nullptr) {
      if (error_msg != nullptr && error_msg->empty())
        *error_msg = "missing draft tensor " + name;
      return false;
    }
    if (info->dimensions.size() < 1 || info->dimensions[0] != cols ||
        (info->dimensions.size() > 1 && info->dimensions[1] != rows)) {
      if (error_msg != nullptr && error_msg->empty()) {
        std::string dims = "[";
        for (std::size_t i = 0; i < info->dimensions.size(); ++i) {
          if (i != 0)
            dims += ",";
          dims += std::to_string(info->dimensions[i]);
        }
        dims += "]";
        *error_msg = "draft tensor has unexpected dimensions: " + name +
                     " got " + dims + " want [" + std::to_string(cols) +
                     "," + std::to_string(rows) + "]";
      }
      return false;
    }
    // Q4_K and Q6_K matrices stay packed (the Q6_K ones through the multi-token WMMA kernel: 0.82 byte/weight instead of
    // the 2 of an F16 copy); other matrices go to F16; vectors stay F32.
    const bool force_f16 =
        name == "selector_predecessor.weight" ||
        name == "selector_successor.weight";
    const bool packed_q6k = !force_f16 && info->type == core::GgmlType::kQ6_K &&
                            rows % 16 == 0 &&
                            std::getenv("MBUFO_DRAFT_NO_PACKED_Q6K") == nullptr;  // env: A/B against the F16 copy
    const bool keep_packed =
        !force_f16 && (info->type == core::GgmlType::kQ4_K || packed_q6k) &&
        rows > 1 && cols % 256 == 0;
    std::vector<float> host;
    std::vector<__half> half;
    const void* src = nullptr;
    std::size_t bytes = 0;
    int ref_type = 0;
    if (keep_packed) {
      src = info->data;
      bytes = info->size_bytes;
      ref_type = info->type == core::GgmlType::kQ6_K ? 14 : 12;
    } else {
      if (!DequantToF32(*info, host, error_msg))
        return false;
      if (rows > 1 && !as_f32) {
        half.resize(host.size());
        for (std::size_t i = 0; i < host.size(); ++i) half[i] = __float2half(host[i]);
        src = half.data();
        bytes = half.size() * sizeof(__half);
        ref_type = 1;
      } else {
        src = host.data();
        bytes = host.size() * sizeof(float);
        ref_type = 0;
      }
    }
    void* dev = nullptr;
    if (hipMalloc(&dev, bytes) != hipSuccess || dev == nullptr) {
      if (error_msg != nullptr && error_msg->empty())
        *error_msg = "draft weight mirror allocation failed: " + name;
      return false;
    }
    if (hipMemcpy(dev, src, bytes, hipMemcpyHostToDevice) != hipSuccess) {
      (void)hipFree(dev);
      if (error_msg != nullptr && error_msg->empty())
        *error_msg = "draft weight mirror copy failed: " + name;
      return false;
    }
    ref.device = dev;
    ref.type = ref_type;
    ref.cols = cols;
    ref.rows = rows;
    owned.push_back(dev);
    return true;
  };

  if (!mirror("fc.weight", w.fc, enc_in, hidden))
    return std::nullopt;
  // Encoder norm over the fused features.
  if (!mirror("enc.output_norm.weight", w.enc_norm, hidden, 1))
    return std::nullopt;
  if (!mirror("output_norm.weight", w.output_norm, hidden, 1))
    return std::nullopt;

  if (config->dflash2()) {
    const std::uint64_t vocab_rows = 0;  // vocabulary comes from the tensor itself
    (void)vocab_rows;
    const auto* prev = reader.FindTensor("selector_predecessor.weight");
    if (prev == nullptr || prev->dimensions.size() < 2) {
      if (error_msg != nullptr && error_msg->empty())
        *error_msg = "missing draft tensor selector_predecessor.weight";
      return std::nullopt;
    }
    const std::uint64_t vocab = prev->dimensions[1];
    if (!mirror("selector_hidden.weight", w.selector_hidden, hidden,
                config->selector_rank) ||
        !mirror("selector_predecessor.weight", w.selector_prev,
                config->selector_rank, vocab) ||
        !mirror("selector_successor.weight", w.selector_next,
                config->selector_rank, vocab))
      return std::nullopt;
  }
  w.layers.resize(config->num_layers);
  const std::uint64_t qdim =
      static_cast<std::uint64_t>(config->num_heads) * config->head_dim;
  const std::uint64_t kvdim =
      static_cast<std::uint64_t>(config->num_kv_heads) * config->head_dim;
  for (std::uint32_t il = 0; il < config->num_layers; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    auto& l = w.layers[il];
    if (!mirror(p + "attn_norm.weight", l.attn_norm, hidden, 1))
      return std::nullopt;
    if (!mirror(p + "attn_q.weight", l.wq, hidden, qdim))
      return std::nullopt;
    if (!mirror(p + "attn_k.weight", l.wk, hidden, kvdim))
      return std::nullopt;
    if (!mirror(p + "attn_v.weight", l.wv, hidden, kvdim))
      return std::nullopt;
    if (!mirror(p + "attn_q_norm.weight", l.attn_q_norm, config->head_dim,
                1))
      return std::nullopt;
    if (!mirror(p + "attn_k_norm.weight", l.attn_k_norm, config->head_dim,
                1))
      return std::nullopt;
    if (!mirror(p + "attn_output.weight", l.wo, qdim, hidden))
      return std::nullopt;
    if (!mirror(p + "ffn_norm.weight", l.ffn_norm, hidden, 1))
      return std::nullopt;
    if (!mirror(p + "ffn_gate.weight", l.ffn_gate, hidden,
                config->intermediate_size))
      return std::nullopt;
    if (!mirror(p + "ffn_up.weight", l.ffn_up, hidden,
                config->intermediate_size))
      return std::nullopt;
    if (!mirror(p + "ffn_down.weight", l.ffn_down, config->intermediate_size,
                hidden))
      return std::nullopt;
    if (config->dflash2()) {
      const std::uint64_t projected = config->conv_projected();
      if (!mirror(p + "attn_conv_base", l.attn_conv_base, hidden,
                  config->conv_kernel, true) ||
          !mirror(p + "attn_conv_proj.weight", l.attn_conv_proj, hidden,
                  projected) ||
          !mirror(p + "ffn_conv_base", l.ffn_conv_base, hidden,
                  config->conv_kernel, true) ||
          !mirror(p + "ffn_conv_proj.weight", l.ffn_conv_proj, hidden,
                  projected))
        return std::nullopt;
    }
  }
  return w;
}

}  // namespace mbufo::models::glimmer::draft
