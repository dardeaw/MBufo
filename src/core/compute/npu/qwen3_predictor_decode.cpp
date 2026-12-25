// Qwen3-TTS code predictor NPU-only implementation.

#include "src/core/compute/npu/qwen3_predictor_decode.hpp"

#include <algorithm>
#include <cstdlib>

#include "src/core/compute/npu/npu_whisper_decoder.hpp"

namespace mbufo::core::npu {

namespace {
Qwen3NpuDecoderConfig ToGeneric(const PredictorDecodeConfig& c) {
  Qwen3NpuDecoderConfig g;
  g.layers_prefix = c.layers_prefix;
  g.norm_key = c.norm_key;
  g.layers = c.layers;
  g.hidden = c.hidden;
  g.inter = c.inter;
  g.n_heads = c.n_heads;
  g.n_kv_heads = c.n_kv_heads;
  g.head_dim = c.head_dim;
  g.rms_eps = c.rms_eps;
  g.rope_theta = c.rope_theta;
  g.max_seq = c.max_seq;
  g.cache_weights = true;  // decode loops reuse every weight each step
  // Five small layers, fifteen steps a frame: a step costs less on the CPU,
  // which reads the weights at full memory bandwidth, than its dispatches.
  g.fused_decode = false;
  return g;
}
}  // namespace

bool PredictorNpuDecoder::Open(const std::string& model_dir,
                               NpuQuantGemmEngine* engine, NpuQuantMode mode,
                               const PredictorDecodeConfig& config,
                               std::string* error) {
  cfg_ = config;
  if (!dec_.Open(model_dir, engine, mode, ToGeneric(config), error)) {
    return false;
  }
  if (!dec_.ReadF32(cfg_.proj_key, cfg_.hidden * cfg_.talker_hidden, &proj_w_,
                     error) ||
      !dec_.ReadF32(cfg_.proj_bias_key, cfg_.hidden, &proj_b_, error) ||
      !dec_.ReadF32(cfg_.group0_embed_key,
                     cfg_.group0_vocab * cfg_.talker_hidden, &group0_embed_,
                     error)) {
    return false;
  }
  if (HostQ8Rows::Supported()) {
    proj_rows_.Set(proj_w_.data(), cfg_.hidden, cfg_.talker_hidden);
    proj_w_ = {};
  }
  group_embeds_.assign(cfg_.num_heads, {});
  heads_.assign(cfg_.num_heads, {});
  for (std::size_t g = 0; g < cfg_.num_heads; ++g) {
    const std::string gn = std::to_string(g);
    if (!dec_.ReadF32(cfg_.embed_prefix + gn + ".weight",
                       cfg_.vocab * cfg_.talker_hidden, &group_embeds_[g],
                       error) ||
        !dec_.ReadF32(cfg_.heads_prefix + gn + ".weight",
                       cfg_.vocab * cfg_.hidden, &heads_[g], error)) {
      return false;
    }
  }
  return true;
}

bool PredictorNpuDecoder::ProjectInput(std::span<const float> rows_2048,
                                       std::size_t n,
                                       std::vector<float>* out_1024,
                                       std::string* error) const {
  if (n == 0 || rows_2048.size() < n * cfg_.talker_hidden) {
    if (error != nullptr) *error = "bad predictor projection input";
    return false;
  }
  out_1024->resize(n * cfg_.hidden);
  if (proj_w_.empty()) {
    for (std::size_t r = 0; r < n; r += HostQ8Rows::kHostRows)
      proj_rows_.Multiply(rows_2048.data() + r * cfg_.talker_hidden,
                          std::min(HostQ8Rows::kHostRows, n - r),
                          out_1024->data() + r * cfg_.hidden);
    for (std::size_t i = 0; i < n * cfg_.hidden; ++i)
      (*out_1024)[i] += proj_b_[i % cfg_.hidden];
    return true;
  }
  for (std::size_t r = 0; r < n; ++r) {
    MatVec(proj_w_.data(), cfg_.hidden, cfg_.talker_hidden,
           rows_2048.data() + r * cfg_.talker_hidden, proj_b_.data(),
           out_1024->data() + r * cfg_.hidden);
  }
  return true;
}

bool PredictorNpuDecoder::Prefill(std::span<const float> rows_1024,
                                  std::size_t n,
                                  std::vector<float>* last_hidden,
                                  double* npu_ms, std::string* error) {
  return dec_.Prefill(rows_1024, n, last_hidden, npu_ms, error);
}

bool PredictorNpuDecoder::DecodeStep(std::span<const float> row_1024,
                                     std::vector<float>* next_hidden,
                                     double* npu_ms, std::string* error) {
  return dec_.DecodeStep(row_1024, next_hidden, npu_ms, error);
}

bool PredictorNpuDecoder::HeadLogits(std::size_t head,
                                     std::span<const float> hidden,
                                     std::vector<float>* logits, double* npu_ms,
                                     std::string* error) {
  if (head >= heads_.size()) {
    if (error != nullptr) *error = "predictor head out of range";
    return false;
  }
  std::vector<float> normed;
  dec_.NormLastHidden(hidden, &normed);
  HostLmHeadDumpHidden(0x1000 + static_cast<std::uint32_t>(head), normed.data(),
                        normed.size());
  // Shared RowQ8 head (1/4 the FP32 traffic), on by default;
  // MBUFO_TTS_FP32_HEAD=1 forces the FP32 engine path for A/B.
  if (std::getenv("MBUFO_TTS_FP32_HEAD") == nullptr) {
    if (heads_q8_.size() != heads_.size()) heads_q8_.resize(heads_.size());
    RowQ8Head& q8 = heads_q8_[head];
    // Per-row mode (same gate outcome as the talker codec head; see
    // docs/WINDOWS_NPU_PORT.md). Group-wise remains available in
    // HostLmHead for paths that pass the real-hidden verification.
    if (!q8.ready) q8.Build(heads_[head].data(), cfg_.vocab, cfg_.hidden);
    if (q8.ready) {
      logits->resize(cfg_.vocab);
      q8.Logits(normed.data(), logits->data());
      return true;
    }
  }
  return dec_.HeadLogits(normed, heads_[head], cfg_.vocab, logits, npu_ms,
                         error);
}

bool PredictorNpuDecoder::HeadTop1(std::size_t head,
                                   std::span<const float> hidden,
                                   std::uint32_t* top1, double* npu_ms,
                                   std::string* error) {
  if (head >= heads_.size()) {
    if (error != nullptr) *error = "predictor head out of range";
    return false;
  }
  return dec_.LogitsTop1(hidden, heads_[head], cfg_.vocab, top1, npu_ms,
                         error);
}

bool PredictorNpuDecoder::PredictFrame(std::span<const float> talker_hidden,
                                       std::uint32_t first_code,
                                       std::vector<std::uint32_t>* codes,
                                       std::vector<float>* head1_logits,
                                       double* npu_ms, std::string* error,
                                       const PickCode& pick) {
  if (head1_logits == nullptr && !pick &&
      std::getenv("NPU_PRED_JACOBI") != nullptr)
    return PredictFrameJacobi(talker_hidden, first_code, codes, npu_ms, error);
  if (codes == nullptr || talker_hidden.size() < cfg_.talker_hidden ||
      first_code >= cfg_.group0_vocab) {
    if (error != nullptr) *error = "bad predictor frame input";
    return false;
  }
  // Seed rows: talker hidden + group-0 codec embedding, both projected.
  std::vector<float> seed(2 * cfg_.talker_hidden);
  std::copy(talker_hidden.begin(), talker_hidden.begin() + cfg_.talker_hidden,
            seed.begin());
  const float* g0 =
      group0_embed_.data() + static_cast<std::size_t>(first_code) *
                                 cfg_.talker_hidden;
  std::copy(g0, g0 + cfg_.talker_hidden,
            seed.begin() + cfg_.talker_hidden);
  std::vector<float> rows0;
  if (!ProjectInput(seed, 2, &rows0, error)) return false;

  std::vector<float> hidden;
  if (!dec_.Prefill(rows0, 2, &hidden, npu_ms, error)) return false;
  codes->clear();
  codes->reserve(cfg_.num_heads + 1);
  codes->push_back(first_code);
  std::uint32_t code = 0;
  std::vector<float> logits;
  const auto choose = [&](std::size_t head) {
    if (!pick)
      return HeadTop1(head, hidden, &code, npu_ms, error);
    if (!HeadLogits(head, hidden, &logits, npu_ms, error))
      return false;
    code = pick(logits);
    return true;
  };
  if (!choose(0))
    return false;
  codes->push_back(code);
  for (std::size_t h = 1; h < heads_.size(); ++h) {
    const float* emb =
        group_embeds_[h - 1].data() + static_cast<std::size_t>(code) *
                                          cfg_.talker_hidden;
    std::vector<float> row2048(emb, emb + cfg_.talker_hidden);
    std::vector<float> row1024;
    if (!ProjectInput(row2048, 1, &row1024, error)) return false;
    if (!dec_.DecodeStep(row1024, &hidden, npu_ms, error)) return false;
    if (h == 1 && head1_logits != nullptr) {
      if (!HeadLogits(1, hidden, head1_logits, npu_ms, error)) return false;
    }
    if (!choose(h))
      return false;
    codes->push_back(code);
  }
  return true;
}

bool PredictorNpuDecoder::PredictFrameJacobi(
    std::span<const float> talker_hidden, std::uint32_t first_code,
    std::vector<std::uint32_t>* codes, double* npu_ms, std::string* error) {
  if (codes == nullptr || talker_hidden.size() < cfg_.talker_hidden ||
      first_code >= cfg_.group0_vocab) {
    if (error != nullptr) *error = "bad predictor frame input";
    return false;
  }
  const std::size_t G = heads_.size();  // 15 group codes to predict
  const std::size_t Hd = cfg_.talker_hidden;
  std::vector<float> seed(2 * Hd);
  std::copy(talker_hidden.begin(), talker_hidden.begin() + Hd, seed.begin());
  std::copy(group0_embed_.begin() + static_cast<std::size_t>(first_code) * Hd,
            group0_embed_.begin() + static_cast<std::size_t>(first_code + 1) * Hd,
            seed.begin() + Hd);
  std::vector<float> rows_head;
  if (!ProjectInput(seed, 2, &rows_head, error)) return false;
  const std::size_t D = rows_head.size() / 2;  // predictor hidden width
  // guesses c[0..G-1] = codes of groups 1..G; start from the previous frame
  std::vector<std::uint32_t> c = prev_codes_.size() == G ? prev_codes_
                                                          : std::vector<std::uint32_t>(G, 0);
  std::vector<std::uint32_t> nc(G);
  std::size_t verified = 0;  // c[0..verified-1] are exact
  for (std::size_t it = 0; it < G; ++it) {
    // rows: [seed0, seed1, emb_0[c0], ..., emb_{G-2}[c_{G-2}]]  (G+1 rows)
    std::vector<float> emb((G - 1) * Hd);
    for (std::size_t j = 0; j + 1 < G; ++j)
      std::copy(group_embeds_[j].begin() + static_cast<std::size_t>(c[j]) * Hd,
                group_embeds_[j].begin() + static_cast<std::size_t>(c[j] + 1) * Hd,
                emb.begin() + j * Hd);
    std::vector<float> proj, rows(rows_head);
    if (!ProjectInput(emb, G - 1, &proj, error)) return false;
    rows.insert(rows.end(), proj.begin(), proj.end());
    std::vector<float> all;
    if (!dec_.PrefillFull(rows, G + 1, &all, npu_ms, error)) return false;
    // output at row p (1..G) predicts group p with head p-1
    nc = c;
    for (std::size_t p = verified; p < G; ++p) {
      std::uint32_t code = 0;
      if (!HeadTop1(p, std::span<const float>(all.data() + (p + 1) * D, D), &code,
                    npu_ms, error))
        return false;
      nc[p] = code;
    }
    // positions whose inputs were already exact are now exact too
    std::size_t first_bad = verified;
    while (first_bad < G && nc[first_bad] == c[first_bad]) ++first_bad;
    // nc[0..first_bad] were computed from exact inputs, so they are exact
    verified = std::min(G, first_bad + 1);
    c = nc;
    ++jacobi_iters_total;
    if (verified >= G) break;
  }
  codes->clear();
  codes->push_back(first_code);
  codes->insert(codes->end(), c.begin(), c.end());
  prev_codes_ = c;
  ++jacobi_frames;
  return true;
}

}  // namespace mbufo::core::npu
