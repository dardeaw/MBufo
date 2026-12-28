#pragma once

// Factories for the concrete text runners. Each family's State/Snapshot/
// Runner classes stay inside its own runners/<family>_runner.cpp; only
// these factory declarations are visible to the backend, so the complete
// runner types never leak into headers (spec R5).

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "src/cli/serve/text_model_runner.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/speculative/speculative_verifier.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include "src/models/deepseek_v4_flash/engine.hpp"
#include "src/models/deepseek41flash/engine.hpp"
#include "src/models/gemma4/engine.hpp"
#include "src/models/glimmer/engine.hpp"
#include "src/models/gptoss/engine.hpp"
#include "src/models/inkling/engine.hpp"
#include "src/models/flint/engine.hpp"
#include "src/models/laguna/engine.hpp"
#include "src/models/lfm3/engine.hpp"
#include "src/models/llama/engine.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"
#endif

namespace mbufo::server {

#if defined(ENGINE_ENABLE_HIP)
[[nodiscard]] std::shared_ptr<TextModelRunner> MakeQwenRunner(
    std::shared_ptr<const ::mbufo::hip::QwenGpuModel> model,
    std::uint32_t max_context,
    std::shared_ptr<const ::mbufo::hip::QwenDFlashGpuModel> dflash_model,
    ::mbufo::speculative::SpeculativeOptions speculative_options,
    std::string artifact_fingerprint, std::string draft_artifact_fingerprint,
    ::mbufo::hip::QwenExecutionPolicy execution_policy);

[[nodiscard]] std::shared_ptr<TextModelRunner> MakeDeepSeekRunner(
    std::shared_ptr<models::deepseek_v4_flash::Model> model,
    std::uint32_t max_context, bool use_dspark, std::uint32_t max_draft_tokens,
    std::string artifact_fingerprint, std::string support_fingerprint,
    std::optional<core::engine::AttentionGeometry> attention_geometry =
        std::nullopt,
    std::optional<core::engine::MoeGeometry> moe_geometry = std::nullopt);

[[nodiscard]] std::shared_ptr<TextModelRunner> MakeDeepSeek41Runner(
    std::shared_ptr<models::deepseek41flash::Model> model,
    std::uint32_t max_context, bool use_dspark, std::uint32_t max_draft_tokens,
    std::string artifact_fingerprint, std::string support_fingerprint,
    std::size_t ram_share_bytes = 0, std::size_t sessions = 1,
    std::optional<core::engine::AttentionGeometry> attention_geometry =
        std::nullopt,
    std::optional<core::engine::MoeGeometry> moe_geometry = std::nullopt);

[[nodiscard]] core::engine::AttentionGeometry
DescribeDeepSeek41AttentionGeometry(const core::GgufReader& reader);
[[nodiscard]] core::engine::AttentionKernelInfo
DescribeDeepSeek41AttentionKernels();
[[nodiscard]] core::engine::KvSupport DescribeDeepSeek41KvSupport();
[[nodiscard]] core::engine::MoeGeometry DescribeDeepSeek41MoeGeometry(
    const core::GgufReader& reader);
[[nodiscard]] core::engine::MoeKernelInfo DescribeDeepSeek41MoeKernels();

[[nodiscard]] core::engine::KvSupport DescribeNemoChonkKvSupport();

[[nodiscard]] std::shared_ptr<TextModelRunner> MakeFlashNextRunner(
    std::shared_ptr<models::qwen38_flash_next::Model> model,
    std::uint32_t max_context, bool use_mtp, std::uint32_t max_draft_tokens,
    std::string artifact_fingerprint, std::string mtp_fingerprint,
    std::string kv_cache_quant);

[[nodiscard]] std::shared_ptr<TextModelRunner> MakeGptOssRunner(
    std::shared_ptr<models::gptoss::Model> model, std::uint32_t max_context);

[[nodiscard]] std::shared_ptr<TextModelRunner> MakeFlintRunner(
    std::shared_ptr<models::flint::Model> model, std::uint32_t max_context,
    const std::shared_ptr<void>& shared_draft = {},
    std::uint32_t max_draft_tokens = 0);

[[nodiscard]] std::shared_ptr<TextModelRunner> MakeLagunaRunner(
    std::shared_ptr<models::laguna::Model> model, std::uint32_t max_context);

[[nodiscard]] std::shared_ptr<TextModelRunner> MakeInklingRunner(
    std::shared_ptr<models::inkling::Model> model, std::uint32_t max_context,
    std::string dspark_model_path, std::uint32_t max_draft_tokens);

[[nodiscard]] std::shared_ptr<TextModelRunner> MakeLlamaRunner(
    std::shared_ptr<models::llama::Model> model, std::uint32_t max_context);

[[nodiscard]] std::shared_ptr<TextModelRunner> MakeNemoChonkRunner(const std::string& model_path, std::uint32_t max_context, std::string* error, const std::string& mtp_model_path = {}, std::uint32_t max_drafts = 3, std::uint32_t min_drafts = 1, const std::string& vision_model_path = {}, const std::string& kv_cache_quant = "f16", bool kv_key_4bit = false, bool kv_value_4bit = false);

[[nodiscard]] std::shared_ptr<TextModelRunner> MakeGlimmerRunner(
    std::shared_ptr<models::glimmer::Model> model, std::uint32_t max_context,
    const std::shared_ptr<void>& shared_draft, std::uint32_t draft_tokens,
    const std::string& vision_model_path = {});

[[nodiscard]] std::shared_ptr<TextModelRunner> MakeGemma4Runner(
    std::shared_ptr<models::gemma4::Model> model, std::uint32_t max_context,
    std::string mtp_model_path, std::uint32_t max_draft_tokens);

[[nodiscard]] std::shared_ptr<TextModelRunner> MakeLfm3Runner(
    std::shared_ptr<models::lfm3::Model> model, std::uint32_t max_context);
#endif

}  // namespace mbufo::server
