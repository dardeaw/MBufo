// DFlash2 batch-vs-solo microbenchmark (menu item #7).
//
// Measures ForwardBlockBatch (shared pass) against per-session ForwardBlock
// for widths 1..8, greedy and sampled, and verifies the batched proposals
// match the solo proposals bit-exact (the upstream row-invariance contract).
// Usage: dflash_batch_bench <target.gguf> <dflash.gguf> [rounds]

#include <hip/hip_runtime.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace {

using Token = mbufo::tokenization::TokenId;

void Fail(const char* what, const std::string& error) {
  std::fprintf(stderr, "bench error at %s: %s\n", what, error.c_str());
  std::exit(1);
}

double Median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: %s <target.gguf> <dflash.gguf> [rounds]\n", argv[0]);
    return 2;
  }
  const int rounds = argc > 3 ? std::atoi(argv[3]) : 15;
  std::string error;

  auto target_reader = mbufo::core::GgufReader::OpenFile(argv[1], &error);
  if (!target_reader)
    Fail("open target", error);
  auto dflash_reader = mbufo::core::GgufReader::OpenFile(argv[2], &error);
  if (!dflash_reader)
    Fail("open dflash", error);
  std::shared_ptr<const mbufo::core::GgufReader> target_gguf(
      std::move(target_reader));
  std::shared_ptr<const mbufo::core::GgufReader> dflash_gguf(
      std::move(dflash_reader));
  auto target_model =
      mbufo::hip::QwenGpuModel::CreateFromGguf(target_gguf, &error);
  if (!target_model)
    Fail("target model", error);
  auto draft_model = mbufo::hip::QwenDFlashGpuModel::Create(
      dflash_gguf, target_model, &error);
  if (!draft_model)
    Fail("dflash model", error);

  // Capture target hidden states for a fixed prompt (same recipe as
  // dflash_test.cpp TestConcurrentBlocks).
  using namespace mbufo::hip;
  auto target = QwenGpuExecutor::Create(target_model, &error, 128);
  if (!target)
    Fail("target executor", error);
  const auto& config = draft_model->GetDFlashConfig();
  target->SetPromptHiddenCapture(true, config.target_layer_ids);
  auto prompt = target->GetTokenizer().Encode(
      "Virtual memory gives every process a separate address space. The "
      "operating system maps virtual pages to physical memory, handles page "
      "faults, and keeps unrelated processes from changing each other's data.");
  if (prompt.size() < 25) {
    std::fprintf(stderr, "prompt too short: %zu\n", prompt.size());
    return 1;
  }
  prompt.resize(25);
  (void)target->ForwardPromptBatch(prompt);
  const auto captured = target->GetPromptHiddenStates();
  const std::vector<float> features(captured.begin(), captured.end());
  const auto feature_width =
      config.target_layer_ids.size() * target_model->GetConfig().hidden_size;
  target.reset();

  constexpr std::size_t kSessions = 8;
  std::array<std::unique_ptr<QwenDFlashGpuExecutor>, kSessions> executors;
  std::array<std::uint32_t, kSessions> positions{};
  std::array<std::array<float, 7>, kSessions> uniforms{};
  for (std::size_t i = 0; i < kSessions; ++i) {
    executors[i] = QwenDFlashGpuExecutor::Create(draft_model, 128, &error);
    if (!executors[i])
      Fail("draft executor", error);
    positions[i] = 3U * static_cast<std::uint32_t>(i + 1U);
    if (!executors[i]->InjectTargetContext(
            std::span(features).first(positions[i] * feature_width), 0,
            positions[i]))
      Fail("inject context", error);
    for (std::size_t row = 0; row < uniforms[i].size(); ++row)
      uniforms[i][row] =
          (static_cast<float>((i * 13U + row * 7U) % 101U) + 0.5F) / 101.0F;
  }

  std::printf("width  mode     solo_ms(med)  batch_ms(med)  speedup  exact\n");
  for (const float temperature : {0.0F, 0.8F}) {
    for (std::size_t width : {1U, 2U, 4U, 8U}) {
      // Solo reference proposals.
      std::array<mbufo::speculative::DraftProposal, kSessions> reference;
      for (std::size_t i = 0; i < width; ++i) {
        auto& proposal = reference[i];
        proposal.start_pos = positions[i];
        proposal.candidates_per_token =
            temperature > 0.0F ? config.selector_top_k : 0;
        proposal.tokens = executors[i]->ForwardBlock(
            prompt[positions[i]], positions[i], 7, temperature, uniforms[i],
            nullptr,
            temperature > 0.0F ? &proposal.candidate_ids : nullptr,
            temperature > 0.0F ? &proposal.candidate_probabilities : nullptr);
      }
      // Timed solo pass.
      std::vector<double> solo_ms;
      for (int round = 0; round < rounds; ++round) {
        const auto begin = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < width; ++i) {
          (void)executors[i]->ForwardBlock(prompt[positions[i]], positions[i],
                                           7, temperature, uniforms[i]);
        }
        (void)hipStreamSynchronize(nullptr);
        const auto end = std::chrono::steady_clock::now();
        solo_ms.push_back(
            std::chrono::duration<double, std::milli>(end - begin).count());
      }
      // Batched pass + exactness vs solo reference.
      std::vector<mbufo::hip::QwenDFlashBlockRequest> requests;
      requests.reserve(width);
      for (std::size_t i = 0; i < width; ++i) {
        requests.push_back({executors[i].get(), prompt[positions[i]],
                            positions[i], 7, temperature, uniforms[i], {}});
      }
      bool exact = true;
      std::vector<double> batch_ms;
      for (int round = 0; round < rounds; ++round) {
        const auto begin = std::chrono::steady_clock::now();
        auto actual = QwenDFlashGpuExecutor::ForwardBlockBatch(requests);
        (void)hipStreamSynchronize(nullptr);
        const auto end = std::chrono::steady_clock::now();
        batch_ms.push_back(
            std::chrono::duration<double, std::milli>(end - begin).count());
        if (round == 0) {
          for (std::size_t i = 0; i < width; ++i) {
            const auto& expected = reference[i];
            const auto& got = actual[i];
            exact &= got.start_pos == expected.start_pos &&
                     got.tokens == expected.tokens &&
                     got.candidate_ids == expected.candidate_ids &&
                     got.candidate_probabilities.size() ==
                         expected.candidate_probabilities.size() &&
                     (got.candidate_probabilities.empty() ||
                      std::memcmp(got.candidate_probabilities.data(),
                                  expected.candidate_probabilities.data(),
                                  got.candidate_probabilities.size() *
                                      sizeof(float)) == 0);
          }
        }
      }
      const double solo = Median(solo_ms);
      const double batch = Median(batch_ms);
      std::printf("%zu  %-8s %10.3f %14.3f %9.2fx  %s\n", width,
                  temperature == 0.0F ? "greedy" : "sampled", solo, batch,
                  solo / batch, exact ? "YES" : "NO");
      std::fflush(stdout);
    }
  }
  return 0;
}
