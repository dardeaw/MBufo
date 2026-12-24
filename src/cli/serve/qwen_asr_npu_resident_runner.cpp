// Variant of qwen_asr_npu_runner.cpp whose thinker is the device-resident Qwen3
// decoder engine (opt-in: MBUFO_ASR_THINKER=resident). Measured slower than the
// host-chained decoder on real audio (see docs).
#include <cstdlib>
#include <memory>

#include "src/cli/serve/qwen_asr_npu_runner.hpp"
#include "src/cli/serve/qwen_asr_pipeline.hpp"
#include "src/core/compute/npu/engine/npu_builtin_ops.hpp"
#include "src/core/compute/npu/engine/qwen3_embedding_engine.hpp"

namespace mbufo::server {
namespace {

namespace eng = core::npu::engine;

// Thinker = device-resident Qwen3 decoder (device KV cache, overlay
// element-wise ops, device LM head + argmax).
class QwenAsrResident final : public QwenAsrPipeline {
public:
  bool Open(const std::string& root, std::string* error) {
    if (!OpenShared(root, error) || !runtime_.Init(error))
      return false;
    eng::RegisterBuiltinOps(&lib_);
    eng::Qwen3EmbeddingEngine::SafetensorsConfig sc;
    sc.dir = root;
    sc.prefix = "thinker.model.";
    sc.hidden = kHidden;
    sc.inter = 6144;
    sc.layers = 28;
    sc.heads = 16;
    sc.kv_heads = 8;
    sc.head_dim = 128;
    sc.decoder = true;
    thinker_ = std::make_unique<eng::Qwen3EmbeddingEngine>(
        &runtime_, &lib_, sc, eng::PlacementPolicy::kNpuOnly);
    if (!thinker_->valid()) {
      if (error != nullptr)
        *error = thinker_->load_error();
      return false;
    }
    thinker_->EnableDecoder(kMaxCtx);
    if (!thinker_->Load({}, error))
      return false;
    if (std::getenv("MBUFO_NPU_WEIGHT_BUDGET_MIB") == nullptr)
      (void)thinker_->ReleaseHostWeights();  // keep only the token table
    return true;
  }

protected:
  bool TokenRow(std::uint32_t id, float* row) override {
    return thinker_->TokenEmbedding(id, row);
  }
  bool Prefill(std::span<const float> rows, std::size_t tokens,
               std::uint32_t* top, std::string* error) override {
    return thinker_->StepEmbeds(rows, tokens, 0, top, nullptr, error);
  }
  bool Step(std::uint32_t id, std::size_t position, std::uint32_t* top,
            std::string* error) override {
    const std::uint32_t one[1] = {id};
    return thinker_->StepToken(one, position, top, nullptr, error);
  }

private:
  eng::HrxNpuRuntime runtime_;
  eng::NpuOpLibrary lib_;
  std::unique_ptr<eng::Qwen3EmbeddingEngine> thinker_;
};

}  // namespace

AsrServiceOptions::Runner MakeQwenAsrNpuResidentRunner(const std::string& root,
                                                       std::string* error) {
  auto engine = std::make_shared<QwenAsrResident>();
  if (!engine->Open(root, error))
    return {};
  return AsrPipeline::AsRunner(std::move(engine), error);
}

}  // namespace mbufo::server
