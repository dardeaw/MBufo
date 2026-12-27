#include "src/models/hy4_flash/engine_adapter.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <utility>

#include "src/models/hy4_flash/runtime/hy4_dfly.hpp"
#include "src/models/hy4_flash/runtime/hy4_runtime.hpp"
#include "src/models/hy4_flash/chat_template.hpp"
#include "src/models/hy4_flash/runtime/hy4_vision.hpp"
#include "src/models/hy4_flash/runtime/tokenizer.hpp"

namespace mbufo::models::hy4_flash {

struct ServingModel::Impl {
  std::unique_ptr<Model> target;
  std::unique_ptr<Drafter> drafter;
  std::unique_ptr<Tokenizer> tokenizer;
  std::unique_ptr<VisionEncoder> vision;
  std::string display_name{"Hy4-Flash"};
  std::uint32_t max_context{0};
  std::uint32_t max_draft_tokens{0};
  std::uint64_t resident_bytes{0};
};

ServingModel::ServingModel(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

ServingModel::~ServingModel() = default;

std::shared_ptr<ServingModel> ServingModel::Load(
    const std::string& model_path, const ServingOptions& options,
    std::string* error) {
  auto impl = std::make_unique<Impl>();
  const std::uint32_t requested_ctx =
      options.max_context > 0 ? options.max_context : 131072u;

  impl->target = Model::Load(model_path, error, requested_ctx);
  if (!impl->target) return nullptr;

  core::GgufOpenOptions gguf_opts;
  gguf_opts.allow_unsized_tensors = true;
  auto reader = core::GgufReader::OpenFile(model_path, error, gguf_opts);
  if (!reader) return nullptr;

  impl->tokenizer = Tokenizer::Load(*reader, error, true);
  if (!impl->tokenizer) return nullptr;

  impl->max_context = impl->target->SessionContext(requested_ctx);
  {
    const auto slash = model_path.find_last_of("/\\");
    const std::string base =
        slash == std::string::npos ? model_path : model_path.substr(slash + 1);
    std::string lower = base;
    for (char& ch : lower)
      ch = static_cast<char>(ch >= 'A' && ch <= 'Z' ? ch - 'A' + 'a' : ch);
    if (lower.find("hy4.1") != std::string::npos ||
        lower.find("hy4_1") != std::string::npos ||
        lower.find("hy-4.1") != std::string::npos) {
      impl->display_name = "Hy4.1-Flash";
    }
  }
  impl->resident_bytes = impl->target->ResidentBytes();

  if (!options.dfly_model_path.empty()) {
    impl->drafter =
        Drafter::Load(options.dfly_model_path, *impl->target, error);
    if (!impl->drafter) return nullptr;
    impl->resident_bytes += impl->drafter->ResidentBytes();
    const std::uint32_t native_max = impl->drafter->MaxDraftTokens();
    if (options.max_draft_tokens > 0) {
      impl->max_draft_tokens = std::min(options.max_draft_tokens, native_max);
    } else if (!impl->drafter->HasConfidenceHead()) {
      // Measured on DFly2-B6 (conf=0): capping at 2 doubles acceptance
      // (24%->48-52%) and maximizes C1-C4 throughput with 256/256 AR parity.
      impl->max_draft_tokens = std::min<std::uint32_t>(2u, native_max);
    } else {
      impl->max_draft_tokens = native_max;
    }
  }

  {
    std::string vis_path = options.vision_model_path;
    if (vis_path.empty()) {
      std::error_code ec;
      const auto dir = std::filesystem::path(model_path).parent_path();
      const auto exact = dir / "mmproj-Hy4-flash-bf16.gguf";
      if (std::filesystem::exists(exact, ec)) {
        vis_path = exact.string();
      } else if (!dir.empty() && std::filesystem::is_directory(dir, ec)) {
        for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
          const auto fn = ent.path().filename().string();
          if (fn.rfind("mmproj", 0) == 0 &&
              ent.path().extension() == ".gguf") {
            vis_path = ent.path().string();
            break;
          }
        }
      }
    }
    if (!vis_path.empty()) {
      std::string v_err;
      impl->vision = VisionEncoder::Load(
          vis_path, impl->target->config().n_embd, nullptr, &v_err);
      if (impl->vision) {
        const auto pad_ids =
            impl->tokenizer->Encode(Hy4Tokens::kImagePad);
        if (pad_ids.size() == 1) {
          impl->target->SetImageToken(pad_ids[0]);
        }
        impl->resident_bytes += impl->vision->ResidentBytes();
        std::fprintf(stderr, "hy4: vision encoder loaded from %s (%.1f MiB)\n",
                     vis_path.c_str(),
                     static_cast<double>(impl->vision->ResidentBytes()) /
                         (1024.0 * 1024.0));
      } else {
        std::fprintf(stderr, "hy4: vision encoder load failed (%s): %s\n",
                     vis_path.c_str(), v_err.c_str());
      }
    }
  }

  return std::shared_ptr<ServingModel>(new ServingModel(std::move(impl)));
}

Model& ServingModel::Target() const noexcept { return *impl_->target; }
Drafter* ServingModel::Draft() const noexcept { return impl_->drafter.get(); }
Tokenizer& ServingModel::Tok() const noexcept { return *impl_->tokenizer; }
std::uint32_t ServingModel::MaxContext() const noexcept {
  return impl_->max_context;
}
std::uint32_t ServingModel::VocabSize() const noexcept {
  return impl_->target->config().n_vocab;
}
std::uint32_t ServingModel::MaxDraftTokens() const noexcept {
  return impl_->max_draft_tokens;
}
bool ServingModel::HasDrafter() const noexcept {
  return impl_->drafter != nullptr;
}
VisionEncoder* ServingModel::Vision() const noexcept {
  return impl_->vision.get();
}
bool ServingModel::HasVision() const noexcept {
  return impl_->vision != nullptr;
}
bool ServingModel::DrafterHasConfidence() const noexcept {
  return impl_->drafter != nullptr && impl_->drafter->HasConfidenceHead();
}
const std::string& ServingModel::ModelDisplayName() const noexcept {
  return impl_->display_name;
}

std::uint64_t ServingModel::ResidentBytes() const noexcept {
  return impl_->resident_bytes;
}

void ServingModel::ReleaseAllDeviceMemory() const {
  if (!impl_) return;
  impl_->vision.reset();
  impl_->drafter.reset();
  impl_->target.reset();
  impl_->resident_bytes = 0;
}

core::engine::AttentionGeometry DescribeHy4FlashAttentionGeometry(
    const core::GgufReader& reader) {
  auto u32 = [&](const char* key) {
    return reader.GetMetadataUint32(key).value_or(0);
  };
  core::engine::AttentionGeometry g;
  const std::uint32_t total_blocks = u32("hy_v4_flash.block_count");
  const std::uint32_t nextn = u32("hy_v4_flash.nextn_predict_layers");
  const std::uint32_t n_layers =
      total_blocks > nextn ? total_blocks - nextn : total_blocks;
  const std::uint32_t window = u32("hy_v4_flash.attention.sliding_window");
  const std::uint32_t kv_heads = u32("hy_v4_flash.attention.head_count_kv");
  const std::uint32_t head_dim = u32("hy_v4_flash.attention.key_length");

  // 11 sparse MLA + indexer layers (1:3) and 31 sliding-window layers.
  core::engine::AttentionGroup mla;
  mla.kind = core::engine::AttentionKind::kMla;
  mla.heads = 64u;
  mla.kv_heads = kv_heads > 0 ? kv_heads : 1u;
  mla.head_dim = head_dim > 0 ? head_dim : 576u;
  mla.kv_format = core::engine::AttentionKvFormat::kModelSpecific;

  core::engine::AttentionGroup swa;
  swa.kind = core::engine::AttentionKind::kSoftmaxGqa;
  swa.heads = 64u;
  swa.kv_heads = kv_heads > 0 ? kv_heads : 1u;
  swa.head_dim = 256u;
  swa.window = window > 0 ? window : 512u;
  swa.sink = true;
  swa.kv_format = core::engine::AttentionKvFormat::kModelSpecific;

  for (std::uint32_t i = 0; i < n_layers; ++i) {
    // Every 4th layer (3, 7, 11, ..., 39) + final layer is sparse MLA.
    if ((i % 4u) == 3u || i + 1u == n_layers) {
      g.AddLayer(mla);
    } else {
      g.AddLayer(swa);
    }
  }
  return g;
}

core::engine::AttentionKernelInfo DescribeHy4FlashAttentionKernels() {
  core::engine::AttentionKernelInfo k;
  k.decode = {
      core::engine::AttentionKernelOrigin::kModelPrivate,
      "hy4_flash hybrid sparse MLA + compressed indexer + SWA ring decode",
      "hybrid sparse MLA with pooled indexer and fixed 512-token SWA rings; "
      "core softmax-GQA kernels cannot serve it",
      "", false, core::engine::SplitKOrigin::kNone,
      "hy4_flash sparse MLA + SWA ring decodes directly without core split-K"};
  k.prefill = {
      core::engine::AttentionKernelOrigin::kModelPrivate,
      "hy4_flash hybrid sparse MLA + compressed indexer + SWA ring prefill",
      "hybrid sparse MLA with pooled indexer and fixed 512-token SWA rings; "
      "core WMMA prefill kernels cannot serve it",
      "", false};
  return k;
}

core::engine::KvSupport DescribeHy4FlashKvSupport() {
  core::engine::KvSupport kv;
  kv.native_modes = core::engine::KvMode::kF16;
  kv.default_fallback = core::engine::KvMode::kF16;
  kv.fallback_reason =
      "hy4_flash sparse MLA + pooled indexer + SWA rings currently use fixed "
      "F16/latent layout";
  kv.baseline_gap_reason =
      "hy4_flash uses hybrid sparse MLA and SWA ring buffers; blocked Q8/K8V4 "
      "are not yet enabled on this engine";
  return kv;
}

core::engine::MoeGeometry DescribeHy4FlashMoeGeometry(
    const core::GgufReader& reader) {
  auto u32 = [&](const char* key) {
    return reader.GetMetadataUint32(key).value_or(0);
  };
  core::engine::MoeGeometry g;
  const std::uint32_t total_blocks = u32("hy_v4_flash.block_count");
  const std::uint32_t nextn = u32("hy_v4_flash.nextn_predict_layers");
  const std::uint32_t n_layers =
      total_blocks > nextn ? total_blocks - nextn : total_blocks;
  const std::uint32_t experts = u32("hy_v4_flash.expert_count");
  if (experts == 0) return g;
  for (std::uint32_t i = 0; i < n_layers; ++i) {
    const std::string base = "blk." + std::to_string(i) + ".";
    const auto* gate = reader.FindTensor(base + "ffn_gate_exps.weight");
    const auto* up = reader.FindTensor(base + "ffn_up_exps.weight");
    const auto* down = reader.FindTensor(base + "ffn_down_exps.weight");
    if (!gate || !up || !down) continue;
    g.AddLayer(static_cast<int>(gate->type), static_cast<int>(up->type),
               static_cast<int>(down->type));
  }
  g.experts = experts;
  g.top_k = u32("hy_v4_flash.expert_used_count");
  g.hidden = u32("hy_v4_flash.embedding_length");
  g.expert_ff = u32("hy_v4_flash.expert_feed_forward_length");
  g.shared_ff = g.expert_ff * u32("hy_v4_flash.expert_shared_count");
  return g;
}

core::engine::MoeKernelInfo DescribeHy4FlashMoeKernels() {
  core::engine::MoeKernelInfo k;
  k.origin = core::engine::MoeKernelOrigin::kModelPrivate;
  k.gate_up_kernel = "hy4_flash LatentMoE hy4_gemv / mmq / exl3";
  k.down_kernel = "hy4_flash LatentMoE hy4_gemv / mmq / exl3";
  k.private_reason =
      "Hy4-Flash uses LatentMoE (1536 latent projection) with iHC=4, Engram "
      "N-gram lookup, and custom HIP GEMV/MMQ/EXL3 kernels";
  k.masks_inactive_slots = true;
  k.graph_capture_safe = true;
  return k;
}

core::engine::ContinuationDeclaration DescribeHy4FlashContinuation() {
  using core::engine::ContinuationFeature;
  return {
      ContinuationFeature::No(
          "hy4_flash runner snapshot/component-cache wiring is queued after "
          "initial serving bring-up"),
      ContinuationFeature::No(
          "hy4_flash runner prefix reuse is queued after initial serving "
          "bring-up"),
      ContinuationFeature::No(
          "hy4_flash component cache adapter is not yet attached to the "
          "serving runner"),
  };
}

}  // namespace mbufo::models::hy4_flash
