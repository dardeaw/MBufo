// EmbeddingGemma 2: GGUF metadata + tokenizer loading. The device forward is
// in hip/session.hip.
#include "src/models/embeddinggemma2/engine.hpp"

#include "src/core/compute/npu/npu_scheduler.hpp"
#ifdef MBUFO_ENABLE_NPU
#include "src/core/compute/npu/npu_embgemma2_runtime.hpp"
#include "src/core/compute/npu/npu_graph_models.hpp"
#endif

#include <algorithm>
#include <cstdlib>
#include <utility>

namespace mbufo::models::embeddinggemma2 {

#ifdef MBUFO_ENABLE_NPU
struct EngineModel::NpuState {
  // Every text encoder's shared flow (npu_text_encoder.hpp), Q8.
  core::npu::NpuGraphEmbGemma2 encoder;
  // Set only when the user asks for Q4 weights, which the graph does not have.
  std::unique_ptr<core::npu::NpuEmbGemma2Runtime> q4;
};

namespace {
// The Q4 runtime has no batched forward: its texts run one after the other.
class Q4Job final : public core::npu::NpuBatchJob {
public:
  Q4Job(core::npu::NpuEmbGemma2Runtime* runtime,
        std::span<const std::vector<std::uint32_t>> texts)
      : runtime_(runtime), texts_(texts) {}
  [[nodiscard]] const void* Group() const noexcept override { return nullptr; }
  [[nodiscard]] std::size_t Rows() const noexcept override { return 0; }
  void RunBatch(std::span<core::npu::NpuBatchJob* const>) override {
    result.ok = true;
    for (const auto& ids : texts_) {
      double one_ms = 0.0;
      if (!runtime_->Forward(ids, &rows.emplace_back(), &one_ms,
                             &result.error)) {
        result.ok = false;
        return;
      }
      ms += one_ms;
    }
  }
  std::vector<std::vector<float>> rows;
  double ms{0.0};

private:
  core::npu::NpuEmbGemma2Runtime* runtime_;
  std::span<const std::vector<std::uint32_t>> texts_;
};
}  // namespace
#else
struct EngineModel::NpuState {};
#endif

bool EngineModel::LoadNpuWeights(std::string* error_msg) {
#ifdef MBUFO_ENABLE_NPU
  auto state = std::make_shared<NpuState>();
  const char* quant = std::getenv("MBUFO_NPU_QUANT");
  bool ok = false;
  if (quant != nullptr &&
      (std::string(quant) == "q4" || std::string(quant) == "Q4")) {
    state->q4 = std::make_unique<core::npu::NpuEmbGemma2Runtime>();
    ok = state->q4->InitQuant(*reader_, config_,
                              core::npu::NpuQuantMode::kQ4Q4nx, "", error_msg);
  } else {
    ok = state->encoder.Init(
        *reader_, config_, core::npu::graph::LinearBackend::kNpuQ8, error_msg);
  }
  std::lock_guard<std::mutex> lock(npu_mu_);
  if (!ok) {
    npu_.reset();
    npu_weights_resident_ = false;
    return false;
  }
  npu_ = std::move(state);
  npu_weights_resident_ = true;
  return true;
#else
  if (error_msg != nullptr) {
    *error_msg = "embeddinggemma2 NPU runtime disabled (MBUFO_ENABLE_NPU=OFF)";
  }
  return false;
#endif
}

void EngineModel::ReleaseAllDeviceMemory() const { UnloadNpuWeights(); }

void EngineModel::UnloadNpuWeights() const {
#ifdef MBUFO_ENABLE_NPU
  std::shared_ptr<NpuState> state;
  {
    std::lock_guard<std::mutex> lock(npu_mu_);
    state = std::move(npu_);
    npu_weights_resident_ = false;
  }
  if (state != nullptr)
    state->encoder.Release();  // waits for a run
  // The Q4 runtime frees its BOs when the last reference drops.
#endif
}

bool EngineModel::NpuEmbedBatch(
    std::span<const std::vector<std::uint32_t>> texts,
    std::optional<std::vector<EmbedResult>>* out, std::string* error_msg) {
  std::shared_ptr<NpuState> st;
  {
    std::lock_guard<std::mutex> lock(npu_mu_);
    if (npu_weights_resident_)
      st = npu_;
  }
  const bool device_ready =
      npu_scheduler_ != nullptr && !npu_scheduler_->device_lost();
  std::size_t total = 0;
  std::size_t longest = 0;
  for (const auto& ids : texts) {
    total += ids.size();
    longest = std::max(longest, ids.size());
  }
  if (npu::DecideNpuEmbed(npu_config_, longest, st != nullptr, device_ready) !=
      npu::EmbedNpuRoute::kIron) {
    return false;
  }
#ifdef MBUFO_ENABLE_NPU
  constexpr std::size_t kQ4MaxTokens = 512;
  if (st->q4 != nullptr && longest > kQ4MaxTokens)
    return false;
  std::vector<std::vector<float>> rows;
  double ms = 0.0;
  std::string run_err;
  const auto job = [&] {
    if (st->q4 == nullptr)
      return st->encoder.Submit(*npu_scheduler_,
                                core::npu::NpuWorkLane::kEmbedding, texts,
                                &rows, &ms, &run_err);
    const auto q4 = std::make_shared<Q4Job>(st->q4.get(), texts);
    const auto done = npu_scheduler_->Submit(
        {.lane = core::npu::NpuWorkLane::kEmbedding, .seq_len = total}, q4);
    rows = std::move(q4->rows);
    ms = q4->ms;
    run_err = done.error;
    return done.ok;
  };
  if (!job()) {
    if (error_msg != nullptr)
      *error_msg = "embeddinggemma2 NPU: " + run_err;
    *out = std::nullopt;
    return true;
  }
  std::vector<EmbedResult> results(texts.size());
  for (std::size_t i = 0; i < texts.size(); ++i) {
    results[i].values = std::move(rows[i]);
    results[i].prefill_ms =
        ms * static_cast<double>(texts[i].size()) / static_cast<double>(total);
  }
  *out = std::move(results);
  return true;
#else
  (void)out;
  (void)error_msg;
  return false;
#endif
}

#ifndef ENGINE_ENABLE_HIP
struct EngineModel::HipState {};
EngineModel::EngineModel() = default;
EngineModel::~EngineModel() = default;
std::optional<std::vector<EmbedResult>> EngineModel::EmbedBatch(
    std::span<const std::vector<std::uint32_t>> batch, std::string* error_msg) {
  std::optional<std::vector<EmbedResult>> results;
  if (NpuEmbedBatch(batch, &results, error_msg))
    return results;
  if (error_msg != nullptr)
    *error_msg = "EmbeddingGemma 2 requires the HIP backend";
  return std::nullopt;
}
#endif

std::optional<EmbedResult> EngineModel::Embed(
    std::span<const std::uint32_t> ids, std::string* error_msg) {
  const std::vector<std::uint32_t> one(ids.begin(), ids.end());
  auto batch = EmbedBatch({&one, 1}, error_msg);
  if (!batch.has_value())
    return std::nullopt;
  return std::move(batch->front());
}

std::unique_ptr<EngineModel> EngineModel::Create(const std::string& model_path,
                                                 std::string* error_msg) {
  auto fail = [&](const std::string& message) {
    if (error_msg != nullptr) *error_msg = message;
    return std::unique_ptr<EngineModel>{};
  };
  auto reader = core::GgufReader::OpenFile(model_path, error_msg);
  if (reader == nullptr) return nullptr;
  if (reader->GetMetadataString("general.architecture").value_or("") !=
      "embedding_gemma2") {
    return fail("not an embedding_gemma2 GGUF");
  }
  constexpr const char* p = "embedding_gemma2.";
  auto u32 = [&](const std::string& key) -> std::uint32_t {
    return reader->GetMetadataUint32(p + key).value_or(0);
  };
  auto f32 = [&](const std::string& key, float fallback) -> float {
    return reader->GetMetadataFloat32(p + key).value_or(fallback);
  };
  Config c;
  c.layers = u32("block_count");
  c.hidden = u32("embedding_length");
  c.ffn = u32("feed_forward_length");
  c.heads = u32("attention.head_count");
  c.head_dim_local = u32("attention.head_dim_local");
  c.head_dim_full = u32("attention.head_dim_full");
  c.kv_local = u32("attention.head_count_kv_local");
  c.kv_full = u32("attention.head_count_kv_full");
  c.sliding_window = u32("attention.sliding_window");
  c.ple_dim = u32("per_layer_input_dim");
  c.out_dim = u32("output_embedding_length");
  c.rms_eps = f32("attention.layer_norm_rms_epsilon", 1e-6F);
  c.rope_local = f32("rope.freq_base_local", 10000.0F);
  c.rope_full = f32("rope.freq_base_full", 1000000.0F);
  c.embed_scale = f32("embed_scale", 1.0F);
  const std::uint32_t period = u32("attention.full_layer_period");
  if (c.layers == 0 || c.hidden == 0 || c.heads == 0 || c.out_dim == 0 ||
      c.head_dim_local == 0 || c.head_dim_full == 0 || c.kv_local == 0 ||
      c.kv_full == 0 || period == 0 || c.heads % c.kv_local != 0 ||
      c.heads % c.kv_full != 0) {
    return fail("embedding_gemma2 metadata is incomplete");
  }
  c.layer_is_full.resize(c.layers);
  for (std::uint32_t i = 0; i < c.layers; ++i) {
    c.layer_is_full[i] = ((i + 1) % period == 0) ? 1 : 0;
  }
  auto tokenizer = tokenization::QwenTokenizer::CreateFromGguf(*reader, error_msg);
  if (tokenizer == nullptr) return nullptr;
  auto model = std::unique_ptr<EngineModel>(new EngineModel());
  model->reader_ = std::move(reader);
  model->tokenizer_ = std::move(tokenizer);
  model->config_ = std::move(c);
  return model;
}

std::vector<std::uint32_t> EngineModel::Encode(const std::string& text) const {
  tokenization::TokenizerOptions options;
  options.add_bos = true;
  options.add_eos = true;
  options.parse_special_tokens = false;
  return tokenizer_->Encode(text, options);
}

}  // namespace mbufo::models::embeddinggemma2
