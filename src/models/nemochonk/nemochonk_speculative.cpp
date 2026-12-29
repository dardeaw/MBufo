#include "src/models/nemochonk/nemochonk_speculative.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/core/hip/device_error.hpp"
#include "src/core/speculative/draft_plan.hpp"
#include "src/core/speculative/draft_registry.hpp"
#include "src/models/nemochonk/text/nemochonk_tokenizer.hpp"

namespace mbufo::models::nemochonk {
namespace {

void Hip(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw hip::DeviceError(std::string("nemochonk speculative: ") + what +
                               ": " + hipGetErrorString(e),
                           hip::IsDeviceLoss(e));
}

constexpr std::size_t kVocabRow = Config::kVocab;

}  // namespace

// ---- shared ----

NemoChonkVerifyShared::NemoChonkVerifyShared(
    Engine& engine, const ::nemochonk::text::Tokenizer& tok)
    : engine_(&engine), tok_(&tok) {
  Hip(hipMalloc(&verify_logits_,
                std::size_t{Engine::kMaxBatchRows} * kVocabRow * sizeof(float)),
      "verification logits");
  Hip(hipHostMalloc(
          reinterpret_cast<void**>(&host_rows_),
          std::size_t{Engine::kMaxVerifyRows} * kVocabRow * sizeof(float),
          hipHostMallocDefault),
      "verification logits");
}

NemoChonkVerifyShared::~NemoChonkVerifyShared() {
  if (verify_logits_ != nullptr)
    (void)hipFree(verify_logits_);
  if (host_rows_ != nullptr)
    (void)hipHostFree(host_rows_);
}

const float* NemoChonkVerifyShared::CopyRowsToHost(const float* device_rows,
                                                   std::size_t rows) {
  if (rows > static_cast<std::size_t>(Engine::kMaxVerifyRows))
    throw std::logic_error("NemoChonk host rows out of range");
  Hip(hipMemcpyAsync(host_rows_, device_rows, rows * kVocabRow * sizeof(float),
                     hipMemcpyDeviceToHost, engine_->stream()),
      "logits copy");
  Hip(hipStreamSynchronize(engine_->stream()), "logits copy");
  return host_rows_;
}

void NemoChonkVerifyShared::SettleAll() {
  // Settle removes the executor from pending_.
  while (!pending_.empty())
    pending_.back()->Settle();
  Hip(hipStreamSynchronize(engine_->stream()), "accept");
}

void NemoChonkVerifyShared::Abandon() noexcept {
  engine_->AbandonVerify();
  for (auto* executor : pending_)
    executor->pending_.reset();
  pending_.clear();
}

// ---- target ----

NemoChonkTargetExecutor::NemoChonkTargetExecutor(NemoChonkVerifyShared& shared,
                                                 NemoChonkSlot& slot)
    : shared_(&shared),
      slot_(&slot),
      copier_(shared.engine().stream(), kVocabRow * sizeof(float)) {}

NemoChonkTargetExecutor::~NemoChonkTargetExecutor() {
  if (pending_)
    shared_->Abandon();
}

Session& NemoChonkTargetExecutor::session() const {
  return slot_->session();
}

tokenization::TokenId NemoChonkTargetExecutor::ForwardPromptBatch(
    std::span<const tokenization::TokenId>) {
  throw std::logic_error("NemoChonk prompts run through the runner's prefill");
}

void NemoChonkTargetExecutor::BeginPass(std::uint32_t start_pos,
                                        std::size_t rows) {
  // A pass reuses the verification snapshots and rows: every verification
  // still pending keeps what its verifier committed first.
  shared_->SettleAll();
  Session& s = session();
  if (start_pos != s.position())
    throw std::logic_error("NemoChonk verification position mismatch");
  if (s.position() + rows > shared_->engine().max_context())
    throw std::runtime_error("NemoChonk context is full");
  slot_->BeforeWrite(s.position(), s.position() + rows);
  slot_->has_logits = false;
}

std::span<const float> NemoChonkTargetExecutor::HostRow(
    const float* device_row) {
  host_.resize(VocabularySize());
  Hip(copier_.ToHost(host_.data(), device_row, host_.size() * sizeof(float)),
      "logits copy");
  return host_;
}

std::vector<tokenization::TokenId> NemoChonkTargetExecutor::Predictions(
    const float* logits, int rows) {
  auto& e = shared_->engine();
  std::int32_t ids[Engine::kMaxBatchRows];
  float values[Engine::kMaxBatchRows];
  e.ArgmaxHost(logits, rows, ids);
  for (int r = 0; r < rows; ++r) {
    const std::size_t id = static_cast<std::size_t>(
        std::clamp<std::int32_t>(ids[r], 0, 0x7fffffff));
    Hip(hipMemcpyAsync(&values[r],
                       logits + static_cast<std::size_t>(r) * kVocabRow +
                           std::min(id, kVocabRow - 1),
                       sizeof(float), hipMemcpyDeviceToHost, e.stream()),
        "argmax logit");
  }
  Hip(hipStreamSynchronize(e.stream()), "argmax logit");
  std::vector<tokenization::TokenId> out(static_cast<std::size_t>(rows));
  const std::size_t vocab = VocabularySize();
  for (int r = 0; r < rows; ++r) {
    if (!std::isfinite(values[r]))
      throw std::runtime_error("NemoChonk logits are not finite");
    if (ids[r] >= 0 && static_cast<std::size_t>(ids[r]) < vocab) {
      out[static_cast<std::size_t>(r)] = static_cast<tokenization::TokenId>(ids[r]);
      continue;
    }
    // The winner is a padding row: the argmax among the tokenizer's ids.
    const auto row = HostRow(logits + static_cast<std::size_t>(r) * kVocabRow);
    out[static_cast<std::size_t>(r)] = static_cast<tokenization::TokenId>(
        std::max_element(row.begin(), row.end()) - row.begin());
  }
  return out;
}

tokenization::TokenId NemoChonkTargetExecutor::ForwardToken(
    tokenization::TokenId token_id, std::uint32_t pos, bool compute_logits) {
  BeginPass(pos, 1);
  Session& s = session();
  auto& e = shared_->engine();
  const auto id = static_cast<std::int32_t>(token_id);
  e.Decode(s, std::span<const std::int32_t>(&id, 1), nullptr);
  slot_->has_logits = true;
  if (!compute_logits) {
    Hip(hipStreamSynchronize(e.stream()), "decode");
    return 0;
  }
  return Predictions(s.logits(), 1).front();
}

void NemoChonkTargetExecutor::SaveState(std::uint32_t) {
  // Verification records every row's recurrent state itself (Engine::Verify).
}

void NemoChonkTargetExecutor::RestoreState() {
  if (!pending_)
    throw std::logic_error("NemoChonk restore without a verification");
}

std::span<const float> NemoChonkTargetExecutor::CopyLastLogits() {
  Settle();
  shared_->engine().FullLogits(session());
  return HostRow(session().logits());
}

std::span<const float> NemoChonkTargetExecutor::CopyVerificationLogits(
    std::size_t row) {
  return HostRow(shared_->verify_logits() +
                 (static_cast<std::size_t>(last_row0_) + row) * kVocabRow);
}

std::size_t NemoChonkTargetExecutor::VocabularySize() const noexcept {
  return std::min<std::size_t>(shared_->tokenizer().VocabSize(), kVocabRow);
}

speculative::VerificationChunkResult
NemoChonkTargetExecutor::ForwardVerificationChunk(
    std::span<const tokenization::TokenId> candidate_tokens,
    std::uint32_t start_pos, bool capture_hidden, bool capture_logits) {
  if (capture_hidden)
    throw std::logic_error("NemoChonk MTP needs no verification hidden states");
  const auto rows = candidate_tokens.size();
  if (rows < 1 || rows > static_cast<std::size_t>(Engine::kMaxVerifyRows))
    throw std::logic_error("NemoChonk verification rows out of range");
  BeginPass(start_pos, rows);
  std::vector<std::int32_t> ids(candidate_tokens.begin(),
                                candidate_tokens.end());
  auto& e = shared_->engine();
  // Greedy verification reads only each row's argmax, sampled rows only
  // the tokens their filters can keep: a screened head.
  const std::optional<float> screen =
      capture_logits ? sampled_screen_ : std::optional<float>(0.0F);
  e.Verify(session(), ids, shared_->verify_logits(), screen);
  pending_ = Pending{.pos0 = start_pos,
                     .rows = static_cast<int>(rows),
                     .row0 = 0,
                     .keep = 0,
                     .screened = screen.has_value()};
  shared_->pending_.push_back(this);
  last_row0_ = 0;
  speculative::VerificationChunkResult result;
  result.predictions =
      Predictions(shared_->verify_logits(), static_cast<int>(rows));
  if (capture_logits) {
    result.vocab_size = VocabularySize();
    // One copy of every row into pinned memory (one wait), then the
    // tokenizer's ids of each row: the values CopyVerificationLogits returns.
    const float* host = shared_->CopyRowsToHost(
        shared_->verify_logits() +
            static_cast<std::size_t>(last_row0_) * kVocabRow,
        rows);
    result.logits.reserve(rows * result.vocab_size);
    for (std::size_t r = 0; r < rows; ++r) {
      const float* row = host + r * kVocabRow;
      result.logits.insert(result.logits.end(), row, row + result.vocab_size);
    }
  }
  return result;
}

speculative::TargetVerificationBatch
NemoChonkTargetExecutor::ForwardVerificationBatch(
    std::span<const speculative::TargetVerificationItem> items) {
  if (items.size() < 2)
    return ISpeculativeTargetExecutor::ForwardVerificationBatch(items);
  std::vector<NemoChonkTargetExecutor*> executors;
  std::size_t rows = 0;
  for (const auto& item : items) {
    auto* executor = dynamic_cast<NemoChonkTargetExecutor*>(item.executor);
    if (executor == nullptr || executor->shared_ != shared_)
      throw std::logic_error("NemoChonk verification batch mixes engines");
    if (item.capture_hidden)
      throw std::logic_error(
          "NemoChonk MTP needs no verification hidden states");
    if (item.tokens.empty() ||
        item.tokens.size() > static_cast<std::size_t>(Engine::kMaxVerifyRows))
      throw std::logic_error("NemoChonk verification rows out of range");
    executors.push_back(executor);
    rows += item.tokens.size();
  }
  if (items.size() > static_cast<std::size_t>(Engine::kMaxVerifyBatch) ||
      rows > static_cast<std::size_t>(Engine::kMaxBatchRows))
    throw std::logic_error("NemoChonk verification batch too wide");
  shared_->SettleAll();
  std::vector<Session*> sessions;
  std::vector<std::vector<std::int32_t>> ids;
  std::vector<std::span<const std::int32_t>> spans;
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto* x = executors[i];
    Session& s = x->session();
    if (items[i].position != s.position())
      throw std::logic_error("NemoChonk verification position mismatch");
    x->slot_->BeforeWrite(s.position(), s.position() + items[i].tokens.size());
    x->slot_->has_logits = false;
    sessions.push_back(&s);
    ids.emplace_back(items[i].tokens.begin(), items[i].tokens.end());
  }
  for (const auto& v : ids)
    spans.emplace_back(v);
  // One margin for the pass: the widest of its sessions' (every session's
  // rows stay exact for its own).
  std::optional<float> screen = 0.0F;
  for (std::size_t i = 0; i < items.size() && screen; ++i) {
    if (!items[i].capture_logits)
      continue;
    const auto m = executors[i]->sampled_screen_;
    screen = m ? std::optional<float>(std::min(*screen, *m)) : std::nullopt;
  }
  shared_->engine().VerifyBatch(sessions, spans, shared_->verify_logits(),
                                screen);
  speculative::TargetVerificationBatch result;
  result.physical_width = items.size();
  const auto predictions = executors.front()->Predictions(
      shared_->verify_logits(), static_cast<int>(rows));
  int row0 = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto* x = executors[i];
    const int n = static_cast<int>(items[i].tokens.size());
    x->pending_ = Pending{.pos0 = items[i].position,
                          .rows = n,
                          .row0 = row0,
                          .keep = 0,
                          .screened = screen.has_value()};
    x->last_row0_ = row0;
    shared_->pending_.push_back(x);
    auto& chunk = result.chunks.emplace_back();
    chunk.predictions.assign(predictions.begin() + row0,
                             predictions.begin() + row0 + n);
    if (items[i].capture_logits) {
      chunk.vocab_size = x->VocabularySize();
      const float* host = shared_->CopyRowsToHost(
          shared_->verify_logits() + static_cast<std::size_t>(row0) * kVocabRow,
          static_cast<std::size_t>(n));
      chunk.logits.reserve(static_cast<std::size_t>(n) * chunk.vocab_size);
      for (int r = 0; r < n; ++r) {
        const float* row = host + static_cast<std::size_t>(r) * kVocabRow;
        chunk.logits.insert(chunk.logits.end(), row, row + chunk.vocab_size);
      }
    }
    row0 += n;
  }
  return result;
}

void NemoChonkTargetExecutor::CommitVerificationChunk(
    std::span<const tokenization::TokenId> committed_tokens,
    std::uint32_t start_pos) {
  if (!pending_)
    throw std::logic_error("NemoChonk commit without a verification");
  const std::size_t end = start_pos + committed_tokens.size();
  if (end <= pending_->pos0 ||
      end > pending_->pos0 + static_cast<std::size_t>(pending_->rows))
    throw std::logic_error("NemoChonk commit outside its verification");
  pending_->keep = static_cast<int>(end - pending_->pos0);
  Settle();
}

void NemoChonkTargetExecutor::Settle() {
  if (!pending_)
    return;
  const Pending p = *pending_;
  pending_.reset();
  auto& list = shared_->pending_;
  list.erase(std::remove(list.begin(), list.end(), this), list.end());
  const int keep = p.keep > 0 ? p.keep : p.rows;
  auto& e = shared_->engine();
  Session& s = session();
  e.Accept(s, keep);
  // The frontier's logits: SelectNext's and the cache's.
  e.SetFrontierLogits(
      s,
      shared_->verify_logits() +
          static_cast<std::size_t>(p.row0 + keep - 1) * kVocabRow,
      p.screened);
  slot_->has_logits = true;
}

tokenization::TokenId NemoChonkTargetExecutor::GetEosTokenId() const noexcept {
  return shared_->tokenizer().eos_id();
}

bool NemoChonkTargetExecutor::IsStopToken(
    tokenization::TokenId token) const noexcept {
  return shared_->tokenizer().IsStop(token);
}

std::string_view NemoChonkTargetExecutor::DecodeToken(
    tokenization::TokenId token_id) const noexcept {
  if (token_id >= shared_->tokenizer().VocabSize())
    return {};
  return shared_->tokenizer().TokenBytes(token_id);
}

// ---- MTP draft ----

NemoChonkMtpDraftBackend::NemoChonkMtpDraftBackend(
    NemoChonkVerifyShared& shared, NemoChonkSlot& slot)
    : shared_(&shared), slot_(&slot) {}

speculative::DraftProposal NemoChonkMtpDraftBackend::Propose(
    std::span<const tokenization::TokenId> prompt_tokens, std::uint32_t current_pos,
    std::uint32_t max_tokens) {
  return Run(prompt_tokens, current_pos, max_tokens, 0.0F, nullptr);
}

speculative::DraftProposal NemoChonkMtpDraftBackend::ProposeSampled(
    std::span<const tokenization::TokenId> prompt_tokens, std::uint32_t current_pos,
    std::uint32_t max_tokens, float temperature, std::uint64_t* rng_state) {
  if (!std::isfinite(temperature) || temperature <= 0.0F ||
      rng_state == nullptr)
    throw std::invalid_argument("invalid NemoChonk sampled draft request");
  return Run(prompt_tokens, current_pos, max_tokens, temperature, rng_state);
}

namespace {

/// Context lookup: the shortest and longest suffix of the context that a
/// lookup matches, and how far back it searches.
constexpr std::size_t kLookupMinMatch = 8, kLookupMaxMatch = 32;
constexpr std::size_t kLookupWindow = 16384;
/// A match of at least kLookupLong tokens drafts up to `long_depth` tokens,
/// a shorter one `depth`.
constexpr std::size_t kLookupLong = 16;

/// The `depth` tokens that followed the earlier occurrence of the longest
/// suffix of `ctx` (kLookupMinMatch..kLookupMaxMatch tokens, the latest of
/// equal ones), or none. Model-free drafts: exact verification keeps the
/// output that of plain decoding.
std::vector<tokenization::TokenId> LookupDrafts(
    std::span<const tokenization::TokenId> ctx, std::size_t depth,
    std::size_t long_depth) {
  std::vector<tokenization::TokenId> out;
  const std::size_t n = ctx.size();
  if (depth == 0 || n < kLookupMinMatch + depth + 1)
    return out;
  // Occurrence ending at i (exclusive) with depth tokens after it: i <= n -
  // depth; the suffix itself ends at n.
  const std::size_t lo = n > kLookupWindow ? n - kLookupWindow : 0;
  std::size_t best_len = 0, best_end = 0;
  for (std::size_t i = n - depth; i > lo + kLookupMinMatch - 1; --i) {
    if (i == n || ctx[i - 1] != ctx[n - 1])
      continue;
    std::size_t len = 0;
    const std::size_t limit = std::min({kLookupMaxMatch, i - lo});
    while (len < limit && ctx[i - 1 - len] == ctx[n - 1 - len])
      ++len;
    if (len >= kLookupMinMatch && len > best_len) {
      best_len = len;
      best_end = i;
      if (len == kLookupMaxMatch)
        break;
    }
  }
  if (best_len == 0)
    return out;
  const std::size_t take =
      std::min(best_len >= kLookupLong ? long_depth : depth, n - best_end);
  out.assign(ctx.begin() + static_cast<std::ptrdiff_t>(best_end),
             ctx.begin() + static_cast<std::ptrdiff_t>(best_end + take));
  return out;
}

/// Chance that a context lookup's next token is accepted.
constexpr float kLookupAccept = 0.95F;

}  // namespace

int NemoChonkMtpDraftBackend::Begin(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t current_pos, std::uint32_t max_tokens, bool sampled,
    speculative::DraftProposal& proposal) const {
  proposal.start_pos = current_pos;
  auto& e = shared_->engine();
  Session& s = slot_->session();
  // MTP row position - 1 needs the session's exact rows below it.
  if (prompt_tokens.empty() || current_pos == 0 ||
      current_pos != s.position() || s.mtp_rows() + 1 != current_pos)
    return 0;
  // Rows [current_pos, current_pos + 1 + drafts) must fit the context.
  const std::size_t room = e.max_context() - current_pos - 1;
  const auto depth = std::min<std::size_t>(
      {static_cast<std::size_t>(Engine::kDraftDepth), max_tokens, room});
  if (sampled)
    proposal.candidates_per_token = kSampledCandidates;
  // A context lookup hit drafts without the MTP head. Sampled, each draft
  // is a certain proposal (probability 1), so verification stays exact.
  const auto hist = s.history();
  if (hist.size() != current_pos)
    return static_cast<int>(depth);
  // The session's known context and the current token.
  std::vector<tokenization::TokenId> ctx(hist.begin(), hist.end());
  ctx.push_back(prompt_tokens.back());
  proposal.tokens = LookupDrafts(
      ctx, depth,
      std::min<std::size_t>(
          {static_cast<std::size_t>(Engine::kLookupDepth), max_tokens, room}));
  if (proposal.tokens.empty())
    return static_cast<int>(depth);
  if (sampled) {
    const std::size_t vocab = shared_->tokenizer().VocabSize();
    for (const tokenization::TokenId t : proposal.tokens)
      // The token, then distinct ids of probability 0.
      for (std::size_t i = 0; i < kSampledCandidates; ++i) {
        proposal.candidate_ids.push_back(
            static_cast<tokenization::TokenId>((t + i) % vocab));
        proposal.candidate_probabilities.push_back(i == 0 ? 1.0F : 0.0F);
      }
  }
  return 0;
}

bool NemoChonkMtpDraftBackend::ValidCandidates(const std::int32_t* top,
                                               const float* logits) const {
  const std::size_t vocab = shared_->tokenizer().VocabSize();
  return std::isfinite(logits[0]) &&
         std::all_of(top, top + kSampledCandidates, [&](std::int32_t id) {
           return id >= 0 && static_cast<std::size_t>(id) < vocab;
         });
}

float NemoChonkMtpDraftBackend::PlainProbability(const float* logits,
                                                 std::size_t index) {
  double plain = 0.0;
  for (std::size_t i = 0; i < kSampledCandidates; ++i)
    if (std::isfinite(logits[i]))
      plain += std::exp(static_cast<double>(logits[i] - logits[0]));
  return static_cast<float>(
      std::exp(static_cast<double>(logits[index] - logits[0])) / plain);
}

float NemoChonkMtpDraftBackend::SampleDraft(
    const std::int32_t* top, const float* logits, float temperature,
    std::uint64_t* rng_state, speculative::DraftProposal& proposal) {
  constexpr std::size_t k = kSampledCandidates;
  double weights[k];
  double total = 0.0;
  for (std::size_t i = 0; i < k; ++i) {
    const float v = logits[i];
    weights[i] =
        std::isfinite(v)
            ? std::exp(static_cast<double>(v - logits[0]) / temperature)
            : 0.0;
    total += weights[i];
  }
  const double u = sampling::Uniform(rng_state) * total;
  double acc = 0.0;
  std::size_t chosen = 0;
  for (std::size_t i = 0; i < k; ++i) {
    acc += weights[i];
    chosen = i;
    if (u < acc)
      break;
  }
  for (std::size_t i = 0; i < k; ++i) {
    proposal.candidate_ids.push_back(
        static_cast<tokenization::TokenId>(top[i]));
    proposal.candidate_probabilities.push_back(
        static_cast<float>(weights[i] / total));
  }
  proposal.tokens.push_back(static_cast<tokenization::TokenId>(top[chosen]));
  // The gate reads the head's own probability, as in greedy drafting: a low
  // temperature sharpens the proposal, not the chance that the verifier
  // agrees with it.
  return PlainProbability(logits, chosen);
}

speculative::DraftProposal NemoChonkMtpDraftBackend::Run(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t current_pos, std::uint32_t max_tokens, float temperature,
    std::uint64_t* rng_state) {
  speculative::DraftProposal proposal;
  const bool sampled = temperature > 0.0F;
  const int depth =
      Begin(prompt_tokens, current_pos, max_tokens, sampled, proposal);
  if (depth == 0)
    return proposal;
  auto& e = shared_->engine();
  Session& s = slot_->session();
  const std::size_t vocab = shared_->tokenizer().VocabSize();
  auto last = static_cast<std::int32_t>(prompt_tokens.back());
  for (int d = 0; d < depth; ++d) {
    float prob = 0.0F;
    if (!sampled) {
      const auto pick = e.MtpDraftGreedy(s, last, d);
      if (pick.token < 0 || static_cast<std::size_t>(pick.token) >= vocab)
        break;
      proposal.tokens.push_back(static_cast<tokenization::TokenId>(pick.token));
      prob = pick.prob;
    } else {
      // The kSampledCandidates best logits of the draft's shortlist, best
      // first, selected on the device.
      std::int32_t top[kSampledCandidates];
      float topv[kSampledCandidates];
      e.MtpDraftTop(s, last, d, static_cast<int>(kSampledCandidates), top,
                    topv);
      if (!ValidCandidates(top, topv))
        break;
      prob = SampleDraft(top, topv, temperature, rng_state, proposal);
    }
    last = static_cast<std::int32_t>(proposal.tokens.back());
    if (prob < Engine::kDraftGate)
      break;
  }
  return proposal;
}

std::vector<speculative::DraftProposal> NemoChonkMtpDraftBackend::ProposeBatch(
    std::span<const speculative::DraftProposalRequest> requests) {
  struct Draft {
    std::size_t request;
    int depth;
    float reach;  // chance that every draft so far is accepted
    Engine::DraftLane lane;
  };
  std::vector<speculative::DraftProposal> proposals(requests.size());
  std::vector<std::vector<float>> reach(requests.size());
  std::vector<Draft> drafts;
  drafts.reserve(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    auto* backend = dynamic_cast<NemoChonkMtpDraftBackend*>(r.backend);
    if (backend == nullptr || backend->shared_ != shared_)
      throw std::logic_error("NemoChonk draft batch mixes engines");
    const bool sampled = r.temperature > 0.0F;
    if (sampled && (!std::isfinite(r.temperature) || r.rng_state == nullptr))
      throw std::invalid_argument("invalid NemoChonk sampled draft request");
    const int depth = backend->Begin(r.tokens, r.position, r.max_tokens,
                                     sampled, proposals[i]);
    if (depth > 0)
      drafts.push_back({i,
                        depth,
                        1.0F,
                        {.s = &backend->slot_->session(),
                         .token = static_cast<std::int32_t>(r.tokens.back()),
                         .top = sampled}});
    float p = 1.0F;
    for (std::size_t t = 0; t < proposals[i].tokens.size(); ++t)
      reach[i].push_back(p *= kLookupAccept);
  }
  const float sampled_gate = Engine::JointSampledGate(requests.size());
  std::size_t fixed = 0;
  const std::size_t vocab = shared_->tokenizer().VocabSize();
  for (int d = 0; !drafts.empty(); ++d) {
    std::vector<Engine::DraftLane*> lanes;
    for (auto& draft : drafts)
      lanes.push_back(&draft.lane);
    shared_->engine().MtpDraftLanes(lanes, d,
                                    static_cast<int>(kSampledCandidates));
    std::erase_if(drafts, [&](Draft& draft) {
      auto& lane = draft.lane;
      auto& proposal = proposals[draft.request];
      const auto& r = requests[draft.request];
      float prob = 0.0F;
      if (!lane.top) {
        if (lane.pick.token < 0 ||
            static_cast<std::size_t>(lane.pick.token) >= vocab)
          return true;
        prob = lane.pick.prob;
        if (draft.reach * prob < Engine::kJointDraftFloor)
          return true;
        proposal.tokens.push_back(
            static_cast<tokenization::TokenId>(lane.pick.token));
        reach[draft.request].push_back(draft.reach * prob);
      } else {
        // Whether to draft here is decided before the draw, from the head's
        // distribution, and the plan keeps it: the drawn token must not
        // decide its own fate.
        if (!ValidCandidates(lane.ids.data(), lane.logits.data()) ||
            draft.reach * PlainProbability(lane.logits.data(), 0) <
                sampled_gate)
          return true;
        ++fixed;
        prob = SampleDraft(lane.ids.data(), lane.logits.data(), r.temperature,
                           r.rng_state, proposal);
      }
      lane.token = static_cast<std::int32_t>(proposal.tokens.back());
      draft.reach *= prob;
      return d + 1 >= draft.depth ||
             draft.reach < (lane.top ? sampled_gate : Engine::kJointDraftFloor);
    });
  }
  const auto& nemo_engine = shared_->engine();
  const auto keep = speculative::PlanDrafts(
      reach, fixed, Engine::kMaxBatchRows,
      [&](std::size_t rows) { return nemo_engine.CalibratedJointVerifyMs(rows); });
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (reach[i].empty())
      continue;
    auto& proposal = proposals[i];
    proposal.tokens.resize(keep[i]);
    proposal.candidate_ids.resize(keep[i] * proposal.candidates_per_token);
    proposal.candidate_probabilities.resize(keep[i] *
                                            proposal.candidates_per_token);
  }
  return proposals;
}

speculative::SpeculativeOptions NemoChonkSpeculativeOptions(
    std::uint32_t max_drafts, std::uint32_t min_drafts) {
  const auto depth = static_cast<std::uint32_t>(Engine::kLookupDepth);
  speculative::SpeculativeOptions o;
  o.max_draft_tokens = std::clamp<std::uint32_t>(max_drafts, 1, depth);
  o.min_draft_tokens =
      std::clamp<std::uint32_t>(min_drafts, 1, o.max_draft_tokens);
  o.initial_draft_tokens = o.max_draft_tokens;
  o.enable_adaptive_draft_length = false;
  // Verification is one pass of the token and its drafts (Engine::Verify).
  o.use_batched_verification = true;
  o.retain_frontier_logits = false;
  return o;
}

namespace {

bool RegisterNemoChonkMtpDraftBackend() {
  speculative::RegisterDraftBackend(
      speculative::DraftBackendInfo{
          .name = "nemochonk-mtp",
          .description =
              "NemoChonk MTP + prompt-lookup draft backend (session-bound; "
              "shares engine KV slot and supports ProposeBatch)",
          .requires_target_model = false,
          .requires_session = true,
      },
      [](const speculative::DraftBackendRequest& request,
         std::string* error_msg) -> std::unique_ptr<speculative::IDraftBackend> {
        if (request.session_kind != "nemochonk" ||
            request.session_handle == nullptr) {
          if (error_msg != nullptr) {
            *error_msg =
                "nemochonk-mtp backend requires a live nemochonk slot "
                "(session_kind=\"nemochonk\")";
          }
          return nullptr;
        }
        auto* pair = static_cast<
            std::pair<NemoChonkVerifyShared*, NemoChonkSlot*>*>(
            request.session_handle);
        if (pair->first == nullptr || pair->second == nullptr) {
          if (error_msg != nullptr) {
            *error_msg =
                "nemochonk-mtp backend received null shared/slot handle";
          }
          return nullptr;
        }
        return std::make_unique<NemoChonkMtpDraftBackend>(*pair->first,
                                                          *pair->second);
      });
  return true;
}

const bool kNemoChonkMtpDraftRegistered = RegisterNemoChonkMtpDraftBackend();

}  // namespace

}  // namespace mbufo::models::nemochonk
