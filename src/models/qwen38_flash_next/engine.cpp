#include "src/models/qwen38_flash_next/engine.hpp"
#include "src/models/qwen38_flash_next/draft_backend.hpp"

#include <algorithm>
#include <numeric>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <type_traits>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen38_flash_next/continuation_hooks.hpp"
#include "src/models/qwen38_flash_next/draft_vocab.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/device_model.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/executor.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/mtp_sampling.hpp"
#include "src/models/qwen38_flash_next/ngram.hpp"
#include "src/models/qwen38_flash_next/weights.hpp"

namespace mbufo::models::qwen38_flash_next {
namespace {

// gfx1151, served repository prompts: 4096-token chunks prefill 24K-102K
// tokens 6-11% faster than 2048 (pp4096 +5% at d0, +6% at d32K). Each
// chunk's n-gram gather doubles; next-chunk prefetch overlaps that read.
// Prefill logits do not depend on the chunk size
// (pre-budget queries always take the dense attention tiles).
// A wider prefill tile borrowed from a sibling fork (UD-IQ4_XS 40K: 8192
// +3.2%) does not reproduce here: on UD-Q4_K_XL this box measured 4096 vs
// 8192 within run-to-run noise at 24K (1390 vs 1369) and 48K (1333 vs
// 1351), and 16384 is no better. 4096 stays the default; MBUFO_PREFILL_TILE
// overrides it for re-measurement.
std::uint32_t PrefillChunkTokens() {
  static const std::uint32_t value = [] {
    const char* const raw = std::getenv("MBUFO_PREFILL_TILE");
    if (raw != nullptr && raw[0] != '\0') {
      char* end = nullptr;
      const unsigned long parsed = std::strtoul(raw, &end, 10);
      if (end != nullptr && *end == '\0' && parsed > 0) {
        return static_cast<std::uint32_t>(parsed);
      }
    }
    return 4096u;
  }();
  return value;
}
// A prompt ending this close past a chunk finishes in that chunk: a separate
// tail pass costs about as much as this many more chunk rows.
constexpr std::uint32_t kPrefillTailTokens = 128;

void AssignError(std::string* error_msg, std::string_view message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
}

constexpr std::array<char, 8> kSessionSnapshotMagic{'Q', 'F', 'N', 'S',
                                                    'E', 'S', 'S', '1'};

/// Host-side session fields ahead of the executor payload: the token
/// history and the logits of the last token.
struct SessionSnapshotHeader {
  std::array<char, 8> magic;
  std::uint32_t version;
  std::uint32_t vocab_size;
  std::uint32_t token_count;
  std::uint32_t hidden_rows;
  std::uint64_t executor_bytes;
  MtpLengthState draft_policy;
  std::uint32_t image_identity_bytes;
  std::uint32_t policy_concurrency;
  std::uint32_t reserved{0};
  speculative::PromptLookup<>::State lookup;
};
static_assert(std::is_trivially_copyable_v<SessionSnapshotHeader>);

std::uint64_t SessionSnapshotHostBytes(std::uint32_t token_count,
                                       std::uint32_t vocab_size,
                                       std::size_t image_bytes) {
  return sizeof(SessionSnapshotHeader) + image_bytes +
         std::uint64_t{token_count} * sizeof(std::int32_t) +
         std::uint64_t{vocab_size} * sizeof(float);
}

struct SamplerGrammar {
  sampling::SamplerState state;
  [[nodiscard]] bool Allows(std::int32_t token) const {
    return token >= 0 &&
           state.AllowsToken(static_cast<sampling::TokenId>(token));
  }
  void Accept(std::int32_t token) {
    state.Accept(static_cast<sampling::TokenId>(token));
  }
};

void ConstrainDflash2Drafts(Dflash2::Request& rq,
                            const sampling::SamplerState& sampler) {
  if (!rq.constrained || rq.n == 0)
    return;
  SamplerGrammar grammar{sampler};
  grammar.Accept(rq.anchor);
  FitDflash2Block(rq, grammar);
}

}  // namespace

void Model::ReleaseAllDeviceMemory() const {
  // DeviceModel/Executor own the device allocations; resetting them here
  // (in declaration-reverse order via explicit resets) makes eject release
  // deterministic instead of relying on member destruction order alone.
  executor_.reset();
  device_.reset();
  dflash_.reset();
  ngram_.reset();
  vision_.reset();
}

Model::~Model() { ReleaseAllDeviceMemory(); }

std::shared_ptr<Model> Model::Load(const std::string& model_path,
                                   const ModelOptions& options,
                                   std::string* error_msg) {
  std::shared_ptr<Model> m(new Model());
  if (options.decode_concurrency == 0 || options.decode_concurrency > 16) {
    AssignError(error_msg, "decode concurrency must be between one and sixteen");
    return nullptr;
  }
  if (options.kv_cache_quant != "f16" && options.kv_cache_quant != "q8") {
    AssignError(error_msg,
                "kv cache quant must be f16 or q8 (fp8 removed, use q8)");
    return nullptr;
  }
  if (options.max_draft_tokens == 0) {
    AssignError(error_msg, "draft token limit must be positive");
    return nullptr;
  }
  if (!options.mtp_model_path.empty() && !options.dflash_model_path.empty()) {
    AssignError(error_msg, "MTP and DFlash2 drafters are exclusive");
    return nullptr;
  }
  if ((!options.mtp_model_path.empty() || !options.dflash_model_path.empty()) &&
      options.max_draft_tokens > kMaxMtpDraftTokens) {
    AssignError(error_msg,
                "Flash-Next MTP supports at most seven draft tokens");
    return nullptr;
  }
  m->options_ = options;
  m->reader_ = core::GgufReader::OpenFile(model_path, error_msg);
  if (!m->reader_) {
    return nullptr;
  }
  auto weights = ModelWeights::Bind(*m->reader_, error_msg);
  if (!weights) {
    return nullptr;
  }
  m->weights_ = std::make_unique<ModelWeights>(std::move(*weights));
  if (options.rope_scaling.has_value()) {
    if (!ValidateRopeScaling(*options.rope_scaling,
                             m->weights_->config.context_length, error_msg)) {
      return nullptr;
    }
    m->weights_->config.rope_scaling = *options.rope_scaling;
  }
  const Config& c = m->weights_->config;
  if (options.max_context == 0 || options.max_context > c.MaxContextLength()) {
    AssignError(error_msg, "context exceeds the model's " +
                               std::to_string(c.MaxContextLength()) +
                               " tokens");
    return nullptr;
  }
  try {
    m->vision_ = qwen::vision::Encoder::Open(
        model_path, options.vision_model_path, c.hidden_size);
  } catch (const std::exception& e) {
    AssignError(error_msg, e.what());
    return nullptr;
  }
  m->tokenizer_ =
      tokenization::QwenTokenizer::CreateFromGguf(*m->reader_, error_msg);
  if (!m->tokenizer_) {
    return nullptr;
  }
  if (c.ple_layer >= 0) {
    const auto& t = m->weights_->ple_table;
    m->ngram_ = NgramTable::Open(
        m->reader_->GetMappedRegions()[t.shard].file_descriptor, t.file_offset,
        t.rows, c.ple_head_dim, t.type, error_msg);
    if (!m->ngram_) {
      return nullptr;
    }
  }
  if (!options.mtp_model_path.empty()) {
    m->mtp_reader_ =
        core::GgufReader::OpenFile(options.mtp_model_path, error_msg);
    if (!m->mtp_reader_) {
      return nullptr;
    }
    auto mtp = MtpWeights::Bind(*m->mtp_reader_, c, error_msg);
    if (!mtp) {
      return nullptr;
    }
    m->mtp_weights_ = std::make_unique<MtpWeights>(std::move(*mtp));
  }
  m->device_ = rocm::DeviceModel::Upload(*m->weights_, *m->reader_,
                                         m->mtp_weights_.get(),
                                         m->mtp_reader_.get(), error_msg);
  if (!m->device_) {
    return nullptr;
  }
  if ((m->mtp_weights_ || !options.dflash_model_path.empty()) &&
      m->device_->output().rows > kMtpDraftVocab) {
    std::vector<std::int32_t> specials;
    for (std::uint32_t id = kMtpDraftVocab; id < m->device_->output().rows;
         ++id)
      if (m->tokenizer_->IsSpecialToken(id))
        specials.push_back(static_cast<std::int32_t>(id));
    // A vocabulary with more special tokens than table rows drafts over the
    // full head.
    if (specials.size() < kMtpDraftExtraRows &&
        !m->mtp_weights_) {
      m->draft_specials_ = static_cast<std::uint32_t>(specials.size());
      m->d2_specials_ = std::move(specials);
      m->d2_subset_ = true;
    } else if (specials.size() < kMtpDraftExtraRows) {
      m->draft_specials_ = static_cast<std::uint32_t>(specials.size());
      if (!m->device_->SetDraftVocab(kMtpDraftVocab, std::move(specials),
                                     error_msg))
        return nullptr;
      m->draft_subset_ = true;
    }
  }
  if (!options.dflash_model_path.empty()) {
    const auto& embd = m->device_->token_embd();
    const auto& head = m->device_->output();
    if (embd.type != core::GgmlType::kQ8_0 ||
        head.type != core::GgmlType::kQ8_0) {
      AssignError(error_msg,
                  "DFlash2 needs the Q8_0 token embedding and output head");
      return nullptr;
    }
    m->dflash_ = Dflash2::Open(
        options.dflash_model_path,
        {.token_embd = embd.data,
         .output = head.data,
         .width = static_cast<int>(c.hidden_size),
         .layers = static_cast<int>(c.num_layers),
         .vocab = static_cast<int>(c.vocab_size),
         .prefix = m->d2_subset_ ? static_cast<int>(kMtpDraftVocab) : 0},
        error_msg);
    if (!m->dflash_)
      return nullptr;
  }
  rocm::Executor::Options exec;
  exec.max_batch = m->PrefillThroughCapacity();
  exec.max_logit_rows =
      (m->mtp_weights_ || m->dflash_)
          ? static_cast<std::uint32_t>(std::min<std::uint64_t>(
                exec.max_batch, std::uint64_t{options.max_draft_tokens} + 1))
          : 1;
  exec.max_speculative = exec.max_logit_rows;
  if (m->dflash_) {
    exec.dflash2_layers = m->dflash_->TargetLayers();
    exec.dflash2_mixed = m->dflash_->feature() == Dflash2::Feature::kMixedRead;
  }
  // YaRN changes the RoPE frequencies and the blocked Q8 kernels do not
  // apply it yet, so an extended-context session stays on the f16 KV
  // layout.
  exec.kv_format = options.kv_cache_quant == "q8" && !options.rope_scaling
                       ? rocm::KvFormat::kQ8
                   : options.kv_cache_quant == "fp8" ? rocm::KvFormat::kFp8
                                                     : rocm::KvFormat::kF16;
  // The 4-bit grids arrive as process-wide switches. Read them once: loading
  // another model must not change the row layout of one already serving.
  if (exec.kv_format == rocm::KvFormat::kQ8) {
    const auto enabled = [](const char* name) {
      const char* value = std::getenv(name);
      return value != nullptr && *value != '\0' && *value != '0';
    };
    m->kv_key_4bit_ = enabled("MBUFO_KV_Q4");
    m->kv_value_4bit_ = enabled("MBUFO_KV_V4");
  }
  exec.kv_key_4bit = m->kv_key_4bit_;
  exec.kv_value_4bit = m->kv_value_4bit_;
  exec.max_context = options.max_context;
  m->executor_ =
      rocm::Executor::Create(*m->device_, m->ngram_.get(), exec, error_msg);
  if (!m->executor_) {
    return nullptr;
  }
  return m;
}

std::unique_ptr<Session> Model::CreateSession(core::SessionMode mode,
                                              std::uint32_t max_context,
                                              std::string* error_msg) {
  if (max_context == 0 || max_context > options_.max_context) {
    AssignError(error_msg, "session context is outside the model limits");
    return nullptr;
  }
  auto native = executor_->CreateSession(mode, max_context, error_msg);
  if (!native) {
    return nullptr;
  }
  if (vision_) {
    // Image-capable slots can first serve text. Prepare the stable RoPE
    // descriptor before any graphs capture a null pointer: replacing it
    // later destroys those graphs during image admission (5–12 ms here).
    try {
      native->PrepareVision(executor_->stream());
    } catch (const std::exception& exception) {
      AssignError(error_msg, exception.what());
      return nullptr;
    }
  }
  std::unique_ptr<Session> session(
      new Session(shared_from_this(), std::move(native)));
  if (mode == core::SessionMode::kSpeculative && dflash_ &&
      !dflash_->NewState(&session->d2_, error_msg))
    return nullptr;
  return session;
}

std::vector<std::int32_t> Model::Tokenize(std::string_view text) const {
  std::vector<std::int32_t> out;
  for (auto id : tokenizer_->Encode(text)) {
    out.push_back(static_cast<std::int32_t>(id));
  }
  return out;
}

std::string Model::Decode(std::span<const std::int32_t> tokens) const {
  std::vector<tokenization::TokenId> ids(tokens.begin(), tokens.end());
  return tokenizer_->Decode(ids);
}

std::string Model::TokenText(std::int32_t token) const {
  return tokenizer_->DecodeTokenCopy(static_cast<tokenization::TokenId>(token));
}

std::int32_t Model::EosToken() const noexcept {
  return static_cast<std::int32_t>(tokenizer_->GetEosTokenId());
}

bool Model::IsStopToken(std::int32_t token) const noexcept {
  return tokenizer_->IsStopToken(static_cast<tokenization::TokenId>(token));
}

std::uint32_t Model::VocabSize() const noexcept {
  return weights_->config.vocab_size;
}

std::uint32_t Model::PrefillCapacity() const noexcept {
  return std::min(PrefillChunkTokens(), options_.max_context);
}

std::uint32_t Model::PrefillThroughCapacity() const noexcept {
  return std::min(PrefillChunkTokens() + kPrefillTailTokens,
                  options_.max_context);
}

float Model::MtpConfidenceGate() noexcept {
  static const float gate = [] {
    const char* e = std::getenv("MBUFO_MTP_GATE_P");
    // Default off: on ROCmFP4-FAST every gate 0.5..0.9 measured ~25%
    // decode TPS regression (head top-1 mass is intrinsically low, so
    // chains trim to 1-2 tokens while MTP overhead stays).
    return e != nullptr ? std::strtof(e, nullptr) : 0.0F;
  }();
  return gate;
}

MtpCostProfile Model::MtpProfile() const noexcept {
  return MtpCostProfileFor(weights_->config.hidden_size);
}
bool Model::HasMtp() const noexcept {
  return device_->has_mtp();
}

bool Model::HasDflash2() const noexcept {
  return dflash_ != nullptr;
}

bool Model::InDraftSubset(std::int32_t token) const {
  return token >= 0 && (static_cast<std::uint32_t>(token) < kMtpDraftVocab ||
                        tokenizer_->IsSpecialToken(
                            static_cast<tokenization::TokenId>(token)));
}

std::string Model::ModelName() const {
  return std::string(reader_->GetMetadataString("general.name")
                         .value_or("Qwen3.8-Flash-Next"));
}

const Config& Model::config() const noexcept {
  return weights_->config;
}

std::size_t Model::ResidentBytes() const noexcept {
  return device_->resident_bytes() + (vision_ ? vision_->ResidentBytes() : 0);
}

std::size_t Model::SessionBytes(core::SessionMode mode,
                                std::uint32_t context) const noexcept {
  const std::size_t vision =
      vision_ ? std::size_t{context} * (config().hidden_size * sizeof(float) +
                                        3 * sizeof(std::int32_t)) +
                    64
              : 0;
  return executor_->SessionBytes(mode, context,
                                 mode == core::SessionMode::kSpeculative
                                     ? executor_->max_speculative() - 1
                                     : 0) +
         vision +
         (mode == core::SessionMode::kSpeculative && dflash_
              ? dflash_->StateBytes()
              : 0);
}

std::size_t Model::DeferredScratchBytes() const {
  return executor_->DeferredScratchBytes();
}

std::size_t Session::AllocatedBytes() const noexcept {
  return session_->AllocatedBytes();
}

NgramTotals Session::NgramRowTotals() const noexcept {
  return session_->NgramRowTotals();
}

bool Session::MtpEnabled() const noexcept {
  return session_->mtp_enabled();
}

Session::Session(std::shared_ptr<Model> model,
                 std::unique_ptr<rocm::Session> session)
    : model_(std::move(model)),
      session_(std::move(session)),
      draft_length_(model_->options_.max_draft_tokens,
                    model_->DecodeConcurrency(), model_->MtpProfile()),
      draft_vocab_(kMtpDraftExtraRows - model_->draft_specials_) {
  logits_.resize(model_->VocabSize());
}

bool Session::SyncDraftVocab(std::string* error_msg) {
  if (!model_->draft_subset_ || !MtpEnabled())
    return true;
  auto& exec = *model_->executor_;
  const auto first = model_->draft_specials_;
  if (draft_vocab_stale_ || draft_vocab_.scanned() > tokens_.size()) {
    if (!exec.ClearDraftRows(*session_, first, error_msg))
      return false;
    draft_vocab_.Reset();
    draft_vocab_stale_ = false;
  }
  const auto tabled = static_cast<std::uint32_t>(draft_vocab_.rare().size());
  draft_added_.clear();
  draft_vocab_.CatchUp(
      tokens_, [&](std::int32_t token) { return model_->InDraftSubset(token); },
      &draft_added_);
  return exec.AppendDraftRows(*session_, first + tabled, draft_added_,
                              error_msg);
}

Session::~Session() {
  Dflash2::FreeState(d2_);
}

void Session::ResetDraftPolicy() {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  draft_length_.Reset();
  // A fully reused prompt can start decoding without SyncImpl. It still
  // starts a new request: do not inherit a copy cursor or widen its first step.
  lookup_.BeginRequest();
}

std::uint32_t Session::Position() const noexcept {
  return session_->position();
}
std::uint32_t Session::ContextSize() const noexcept {
  return session_->max_context();
}

void Session::Reset() {
  ResetImpl(false);
}

void Session::ResetImpl(bool reuse_mtp) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeReset();
  valid_ = false;
  session_->Reset(reuse_mtp);
  tokens_.clear();
  ForgetDraftVocab();
  lookup_.Clear();
  hidden_base_ = 0;
  draft_length_.Reset();
  model_->executor_->MtpRewind(*session_, 0);
  if (continuation_hooks_)
    continuation_hooks_->AfterReset();
  valid_ = true;
}

void Session::SetCancellationCheck(std::function<bool()> check) {
  session_->SetCancellationCheck(std::move(check));
}

void Session::ConfigureVision(
    std::shared_ptr<const qwen::vision::Prompt> prompt) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  const auto identity = prompt ? prompt->IdentityForPrefix(tokens_.size())
                               : std::span<const std::uint8_t>{};
  if (!tokens_.empty() &&
      !std::ranges::equal(identity, ImageIdentity(tokens_.size())))
    Reset();
  const bool was_valid = valid_;
  valid_ = false;
  session_->ConfigureVision(prompt, model_->vision_,
                            model_->executor_->stream());
  image_prompt_ = std::move(prompt);
  valid_ = was_valid;
}

std::span<const std::uint8_t> Session::ImageIdentity(
    std::size_t token_count) const {
  return image_prompt_ ? image_prompt_->IdentityForPrefix(token_count)
                       : std::span<const std::uint8_t>{};
}

std::uint32_t Session::KeptHiddenRows() const noexcept {
  return MtpEnabled()
             ? static_cast<std::uint32_t>(tokens_.size() - hidden_base_)
             : 0;
}

std::uint64_t Session::SnapshotBytes() const {
  if (!valid_)
    return 0;
  return SessionSnapshotHostBytes(static_cast<std::uint32_t>(tokens_.size()),
                                  model_->VocabSize(),
                                  ImageIdentity(tokens_.size()).size()) +
         model_->executor_->SnapshotBytes(*session_, KeptHiddenRows());
}

std::uint64_t Session::PrefillCheckpointBytes(std::uint32_t position) const {
  if (!session_->VisionLayout().images.empty())
    return 0;
  return SessionSnapshotHostBytes(position, model_->VocabSize(), 0) +
         model_->executor_->PrefillCheckpointBytes(*session_, position);
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshot(
    std::string* error_msg, SnapshotMode mode) const {
  if (!valid_ || tokens_.empty() || tokens_.size() != session_->position() ||
      tokens_.size() > std::numeric_limits<std::uint32_t>::max()) {
    AssignError(error_msg, "snapshot needs a synced, non-empty context");
    return nullptr;
  }
  if (!session_->CheckCancellation(error_msg))
    return nullptr;
  return SaveSnapshotImpl(*session_, tokens_, logits_, KeptHiddenRows(),
                          error_msg, mode);
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshotImpl(
    const rocm::Session& state, std::span<const std::int32_t> tokens,
    std::span<const float> logits, std::uint32_t hidden_rows,
    std::string* error_msg, SnapshotMode mode) const {
  const auto token_count = static_cast<std::uint32_t>(tokens.size());
  const auto identity = ImageIdentity(token_count);
  const std::uint64_t executor_bytes =
      model_->executor_->SnapshotBytes(state, hidden_rows);
  const std::uint64_t host_bytes = SessionSnapshotHostBytes(
      token_count, model_->VocabSize(), identity.size());
  std::unique_ptr<SessionSnapshot> snapshot(
      new SessionSnapshot(host_bytes + executor_bytes));
  std::uint8_t* out = snapshot->data_.get();
  const SessionSnapshotHeader header{
      .magic = kSessionSnapshotMagic,
      .version = kSnapshotPayloadVersion,
      .vocab_size = model_->VocabSize(),
      .token_count = token_count,
      .hidden_rows = hidden_rows,
      .executor_bytes = executor_bytes,
      .draft_policy = draft_length_.State(),
      .image_identity_bytes = static_cast<std::uint32_t>(identity.size()),
      .policy_concurrency = model_->DecodeConcurrency(),
      .lookup = lookup_.Save(),
  };
  std::memcpy(out, &header, sizeof(header));
  out += sizeof(header);
  if (!identity.empty())
    std::memcpy(out, identity.data(), identity.size());
  out += identity.size();
  std::memcpy(out, tokens.data(), tokens.size_bytes());
  out += tokens.size_bytes();
  std::memcpy(out, logits.data(), logits.size_bytes());
  out += logits.size_bytes();
  if (!model_->executor_->SaveSnapshot(
          state, hidden_rows,
          std::span<std::uint8_t>(out,
                                  static_cast<std::size_t>(executor_bytes)),
          error_msg,
          mode == SnapshotMode::kBorrowed ? &snapshot->deferred_ : nullptr,
          snapshot->data_)) {
    return nullptr;
  }
  return snapshot;
}

bool Session::RestoreSnapshot(const SessionSnapshot& snapshot,
                              std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeRestore();
  return RestoreSnapshotImpl({snapshot.data_.get(), snapshot.size_},
                             snapshot.deferred_.get(), error_msg);
}

bool Session::OwnsSnapshot(const SessionSnapshot& snapshot) const noexcept {
  return snapshot.deferred_ && session_->OwnsSnapshot(*snapshot.deferred_);
}

std::uint64_t SessionSnapshot::DeviceBytes() const {
  return deferred_ ? deferred_->DeviceBytes() : 0;
}

bool Session::RestoreSnapshot(std::span<const std::uint8_t> payload,
                              std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeRestore();
  return RestoreSnapshotImpl(payload, nullptr, error_msg);
}

bool Session::RestoreSnapshotImpl(std::span<const std::uint8_t> payload,
                                  const rocm::SnapshotState* deferred,
                                  std::string* error_msg) {
  SessionSnapshotHeader header{};
  if (payload.size() < sizeof(header)) {
    AssignError(error_msg, "session snapshot is truncated");
    return false;
  }
  std::memcpy(&header, payload.data(), sizeof(header));
  if (header.magic != kSessionSnapshotMagic ||
      header.version != kSnapshotPayloadVersion) {
    AssignError(error_msg, "session snapshot format is not supported");
    return false;
  }
  if (header.vocab_size != model_->VocabSize() || header.token_count == 0 ||
      header.policy_concurrency != model_->DecodeConcurrency() ||
      header.token_count > ContextSize() ||
      (header.image_identity_bytes != 0 && header.image_identity_bytes != 32) ||
      payload.size() != SessionSnapshotHostBytes(header.token_count,
                                                 header.vocab_size,
                                                 header.image_identity_bytes) +
                            header.executor_bytes) {
    AssignError(error_msg, "session snapshot does not fit this session");
    return false;
  }
  auto restored_policy = draft_length_;
  if (!restored_policy.Restore(header.draft_policy)) {
    AssignError(error_msg, "session snapshot draft policy is invalid");
    return false;
  }
  if (!speculative::PromptLookup<>::Valid(header.lookup, header.token_count)) {
    AssignError(error_msg, "session snapshot prompt-lookup state is invalid");
    return false;
  }
  const std::uint8_t* in = payload.data() + sizeof(header);
  std::vector<std::uint8_t> image_identity(in,
                                           in + header.image_identity_bytes);
  if (!image_identity.empty() &&
      !std::ranges::equal(image_identity, ImageIdentity(header.token_count))) {
    AssignError(error_msg,
                "image snapshot requires its matching prompt attachment");
    return false;
  }
  in += header.image_identity_bytes;
  std::vector<std::int32_t> tokens(header.token_count);
  std::memcpy(tokens.data(), in, tokens.size() * sizeof(std::int32_t));
  in += tokens.size() * sizeof(std::int32_t);
  std::vector<float> logits(header.vocab_size);
  std::memcpy(logits.data(), in, logits.size() * sizeof(float));
  in += logits.size() * sizeof(float);

  if (image_identity.empty())
    ConfigureVision(nullptr);
  valid_ = false;
  rocm::Executor::SnapshotInfo info;
  const auto remaining = ContextSize() - header.token_count;
  const auto next_drafts =
      MtpEnabled() ? restored_policy.Choose(remaining ? remaining - 1 : 0,
                                            header.token_count)
                   : 0;
  if (!model_->executor_->RestoreSnapshot(
          *session_,
          std::span<const std::uint8_t>(
              in, static_cast<std::size_t>(header.executor_bytes)),
          &info, error_msg, next_drafts, deferred)) {
    Reset();
    return false;
  }
  if (info.position != header.token_count ||
      info.hidden_rows != header.hidden_rows) {
    Reset();
    AssignError(error_msg, "session snapshot positions are inconsistent");
    return false;
  }
  tokens_ = std::move(tokens);
  ForgetDraftVocab();
  lookup_.Restore(header.lookup);
  logits_ = std::move(logits);
  hidden_base_ = info.position - info.hidden_rows;
  draft_token_ = 0;
  draft_length_ = restored_policy;
  stats_ = {};
  valid_ = true;
  return true;
}

SessionSnapshot::SessionSnapshot(std::uint64_t size)
    : data_(new std::uint8_t[size]), size_(size) {
  // Leave append-only sections untouched: a warm checkpoint borrows those
  // rows from the live session, so faulting their pages here is wasted work.
}

SessionSnapshot::~SessionSnapshot() = default;

std::span<const std::uint8_t> SessionSnapshot::bytes() const {
  if (deferred_)
    deferred_->Materialize();
  return {data_.get(), size_};
}

bool SessionSnapshot::CopyTo(
    std::span<std::uint8_t> destination) const noexcept {
  if (destination.size() != size_)
    return false;
  try {
    const auto payload = bytes();
    std::memcpy(destination.data(), payload.data(), payload.size());
    return true;
  } catch (...) {
    return false;
  }
}

bool Session::DraftReplay(std::int32_t next_token,
                          std::vector<std::int32_t>* replay,
                          std::int32_t* hidden_row,
                          std::string* error_msg) const {
  // The draft block trails the trunk: MTP position i consumes token i+1 and
  // the trunk's hidden of position i, so positions up to the current one are
  // replayed once their successor token is known. The session keeps hidden
  // rows of positions [hidden_base_, tokens_.size()).
  rocm::Executor& exec = *model_->executor_;
  const auto size = static_cast<std::uint32_t>(tokens_.size());
  const std::uint32_t mp = exec.MtpPosition(*session_);
  if (mp >= size) {
    return true;
  }
  if (mp < hidden_base_) {
    AssignError(error_msg, "draft block fell behind the kept hidden rows");
    return false;
  }
  replay->assign(tokens_.begin() + mp + 1, tokens_.end());
  replay->push_back(next_token);
  *hidden_row = static_cast<std::int32_t>(mp - hidden_base_);
  return true;
}

bool Session::DraftCatchUp(std::int32_t next_token, bool propose,
                           std::string* error_msg,
                           MtpCandidateLogits* candidates, bool draft_subset) {
  std::vector<std::int32_t> replay;
  std::int32_t hidden_row = 0;
  if (!DraftReplay(next_token, &replay, &hidden_row, error_msg))
    return false;
  if (replay.empty())
    return true;
  auto& exec = *model_->executor_;
  if (!exec.MtpForward(
          *session_, replay, hidden_row,
          {.token = propose && candidates == nullptr ? &draft_token_ : nullptr,
           .candidates = candidates,
           .kv_only = !propose,
           .draft_subset = draft_subset},
          error_msg)) {
    return false;
  }
  return true;
}

bool Session::DraftCatchUpBatch(std::span<const AdvanceRequest> requests,
                                std::string* error_msg,
                                std::span<const std::uint8_t> propose) {
  if (requests.empty())
    return true;
  if (!propose.empty() && propose.size() != requests.size()) {
    AssignError(error_msg, "draft catch-up head count differs from requests");
    return false;
  }
  auto& exec = *requests.front().session->model_->executor_;
  std::vector<std::vector<std::int32_t>> replays(requests.size());
  std::vector<rocm::Executor::MtpBatchItem> items;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& session = *requests[i].session;
    if (!session.MtpEnabled())
      continue;
    std::int32_t hidden_row = 0;
    if (!session.DraftReplay(requests[i].token, &replays[i], &hidden_row,
                             error_msg))
      return false;
    if (replays[i].empty())
      continue;
    items.push_back({session.session_.get(), replays[i], hidden_row,
                     propose.empty() || !propose[i]});
  }
  return items.empty() || exec.MtpForwardBatch(items, error_msg);
}

bool Session::Feed(std::span<const std::int32_t> tokens, std::string* error_msg,
                   bool prefill, std::uint32_t boundary,
                   std::unique_ptr<SessionSnapshot>* checkpoint,
                   double* capture_ms, std::span<const std::int32_t> after,
                   const PrefillCapture& consume) {
  rocm::Executor& exec = *model_->executor_;
  for (std::size_t off = 0; off < tokens.size();) {
    const auto remaining = tokens.size() - off;
    const auto capacity = remaining <= exec.max_batch()
                              ? exec.max_batch()
                              : model_->PrefillCapacity();
    std::size_t n = std::min<std::size_t>(capacity, remaining);
    // Extended-context attention can fall back from WMMA to the per-token
    // kernel. Its checkpoint must end a pass: the fused in-pass path requires
    // WMMA for both query groups. Preserve ordinary split-pass arithmetic on
    // either side of the boundary. Use the actual launch capability rather
    // than the model's independently configured native context length.
    if ((checkpoint || consume) && boundary > tokens_.size() &&
        boundary < tokens_.size() + n &&
        tokens_.size() + n >
            rocm::WmmaCausalAttentionContextLimit(
                model_->config().num_heads, model_->config().num_kv_heads,
                model_->config().head_dim, model_->config().compress_ratio)) {
      n = boundary - tokens_.size();
    }
    const auto chunk = tokens.subspan(off, n);
    if (MtpEnabled() && !tokens_.empty() &&
        !DraftCatchUp(chunk[0], false, error_msg)) {
      return false;
    }
    const auto mode = prefill ? rocm::Executor::ForwardMode::kPrefill
                              : rocm::Executor::ForwardMode::kDecode;
    std::unique_ptr<rocm::PrefillCheckpoint> capture;
    if ((checkpoint || consume) && boundary > tokens_.size() &&
        boundary <= tokens_.size() + n) {
      capture = exec.MakePrefillCheckpoint(
          *session_, chunk,
          static_cast<std::uint32_t>(boundary - tokens_.size()), error_msg);
      if (!capture)
        return false;
    }
    // The chunk this loop, or the following Sync, takes next.
    const auto rest = off + n < tokens.size() ? tokens.subspan(off + n) : after;
    const auto next = rest.first(std::min<std::size_t>(
        rest.size() <= exec.max_batch() ? exec.max_batch()
                                        : model_->PrefillCapacity(),
        rest.size()));
    if (D2Enabled())
      exec.ClearDflashFeatures(prefill);
    if (!exec.Forward(*session_, chunk, 1, logits_.data(), mode, error_msg,
                      capture.get(), next)) {
      return false;
    }
    if (capture) {
      D2CheckpointWindow(*capture, tokens_.size());
      if (D2Enabled() &&
          hipStreamSynchronize(exec.stream()) != hipSuccess) {
        AssignError(error_msg, "DFlash2 checkpoint window failed");
        return false;
      }
    }
    D2Commit(prefill, tokens_.size(), static_cast<std::uint32_t>(n));
    const auto kept = capture && capture->tokens < n ? n - capture->tokens : n;
    hidden_base_ = static_cast<std::uint32_t>(
        tokens_.size() + n -
        std::min<std::size_t>(kept, exec.max_speculative()));
    tokens_.insert(tokens_.end(), chunk.begin(), chunk.end());
    if (capture) {
      const auto started = std::chrono::steady_clock::now();
      if (consume) {
        consume(*capture);
      } else {
        *checkpoint = SaveSnapshotImpl(
            *capture->state,
            std::span<const std::int32_t>(tokens_).first(boundary),
            capture->logits, capture->hidden_rows, error_msg,
            SnapshotMode::kBorrowed);
        if (capture_ms)
          *capture_ms += std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - started)
                             .count();
        if (!*checkpoint)
          return false;
      }
    }
    off += n;
  }
  return true;
}

bool Session::Sync(std::span<const std::int32_t> prompt, std::string* error_msg,
                   std::span<const std::int32_t> next) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  return SyncImpl(prompt, error_msg, 0, nullptr, nullptr, next);
}

bool Session::SyncThrough(std::span<const std::int32_t> prompt,
                          std::uint32_t boundary,
                          std::unique_ptr<SessionSnapshot>* checkpoint,
                          std::string* error_msg, double* capture_ms) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!checkpoint || boundary == 0 || boundary > prompt.size() ||
      prompt.size() - boundary > 8 || boundary <= tokens_.size()) {
    AssignError(error_msg,
                "checkpoint must extend the frontier in the text tail");
    return false;
  }
  checkpoint->reset();
  if (capture_ms)
    *capture_ms = 0;
  return SyncImpl(prompt, error_msg, boundary, checkpoint, capture_ms);
}

bool Session::SyncThroughComponents(std::span<const std::int32_t> prompt,
                                    std::uint32_t boundary,
                                    const PrefillCapture& capture,
                                    std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!capture || boundary == 0 || boundary > prompt.size() ||
      prompt.size() - boundary > 8 || boundary <= tokens_.size()) {
    AssignError(
        error_msg,
        "component checkpoint must extend the frontier in the text tail");
    return false;
  }
  return SyncImpl(prompt, error_msg, boundary, nullptr, nullptr, {}, capture);
}

bool Session::SyncImpl(std::span<const std::int32_t> prompt,
                       std::string* error_msg, std::uint32_t boundary,
                       std::unique_ptr<SessionSnapshot>* checkpoint,
                       double* capture_ms, std::span<const std::int32_t> next,
                       const PrefillCapture& capture) {
  if (prompt.empty()) {
    AssignError(error_msg, "prompt is empty");
    return false;
  }
  if (prompt.size() > ContextSize()) {
    AssignError(error_msg, "prompt exceeds the session context");
    return false;
  }
  lookup_.BeginRequest();
  if (!valid_)
    Reset();
  // Recurrent state cannot be rewound, so any divergence restarts the
  // session; an extension only feeds the new tail.
  std::size_t common = 0;
  while (common < tokens_.size() && common < prompt.size() &&
         tokens_[common] == prompt[common]) {
    ++common;
  }
  if (common == prompt.size() && common == tokens_.size()) {
    return true;
  }
  if (common != tokens_.size()) {
    Reset();
    common = 0;
  }
  valid_ = false;
  const bool ok = Feed(prompt.subspan(common), error_msg, true, boundary,
                       checkpoint, capture_ms, next, capture);
  valid_ = ok;
  return ok;
}

bool Session::Evaluate(std::int32_t token, std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!valid_) {
    AssignError(error_msg,
                "session needs a successful Sync after a failed operation");
    return false;
  }
  if (tokens_.size() >= ContextSize()) {
    AssignError(error_msg, "session context is full");
    return false;
  }
  valid_ = false;
  const bool ok = Feed(std::span<const std::int32_t>(&token, 1), error_msg);
  valid_ = ok;
  return ok;
}

struct Session::PendingDecode {
  std::vector<std::int32_t> chain;
  std::vector<MtpProposal> proposals;
  std::uint32_t base{0};
  bool speculative{false};
  bool sampled{false};
  bool gpu_greedy{false};
  bool gpu_verification{false};
  std::size_t width{0};
  std::optional<sampling::SamplerState> draft_sampler;
  std::uint64_t draft_rng{0};
  MtpCandidateLogits candidates;
  std::int32_t draft{0};
  bool draft_subset{false};  ///< this cycle drafts through the subset head
  /// Trailing chain tokens copied by prompt lookup (after the MTP drafts).
  std::uint32_t lookup{0};
  std::uint32_t grammar_forced{0};
  /// Committed index the copied tokens were taken from.
  std::size_t lookup_start{0};
  bool lookup_from_shadow{false};
  /// Identical copy budget in isolated and batched execution; zero on the
  /// request's first speculative step.
  std::size_t lookup_cap{0};
  std::uint32_t policy_concurrency{0};
  bool wide{false};
  bool d2{false};
  std::uint32_t d2_drafts{0};
  std::array<float, Dflash2::kMaxDraft> d2_top{};
  std::uint32_t batch_offset{0};
};

void Session::AppendDraft(PendingDecode& pending) {
  if (pending.sampled) {
    pending.proposals.push_back(SampleMtpProposal(
        pending.candidates, *pending.draft_sampler, &pending.draft_rng));
    pending.draft = static_cast<std::int32_t>(pending.proposals.back().token);
    pending.draft_sampler->Accept(pending.proposals.back().token);
  }
  pending.chain.push_back(pending.draft);
}

bool Session::AppendLookup(PendingDecode& pending, bool stop_at_eos,
                           std::size_t minimum, bool require_resume) {
  const auto cap = pending.lookup_cap;
  if (pending.chain.size() >= cap) {
    return false;
  }
  if (stop_at_eos && model_->IsStopToken(pending.chain.back())) {
    return false;
  }
  const auto match = lookup_.Find(
      tokens_, pending.chain,
      pending.sampled ? speculative::PromptLookup<>::kSampledMinMatch
                      : speculative::PromptLookup<>::kMinMatch,
      require_resume);
  if (match.length == 0) {
    return false;
  }
  const std::size_t available = std::min(cap - pending.chain.size(),
                                         lookup_.AvailableAfter(match));
  if (available < minimum)
    return false;
  std::size_t count = 0;
  for (; count < available; ++count) {
    const std::int32_t token = lookup_.TokenAt(match, count, tokens_);
    pending.chain.push_back(token);
    if (pending.sampled) {
      // A point-mass proposal: accepted with the target's p(token), and a
      // rejection resamples from the target with the token removed.
      MtpProposal proposal;
      proposal.ids[0] = static_cast<sampling::TokenId>(token);
      proposal.probabilities[0] = 1.0F;
      proposal.size = 1;
      proposal.token = proposal.ids[0];
      proposal.probability = 1.0F;
      pending.proposals.push_back(proposal);
    }
    if (stop_at_eos && model_->IsStopToken(token)) {
      ++count;
      break;
    }
  }
  pending.lookup = static_cast<std::uint32_t>(count);
  pending.lookup_start = match.start;
  pending.lookup_from_shadow = match.from_shadow;
  pending.width = pending.chain.size();
  return count != 0;
}

void Session::D2Commit(bool prompt, std::size_t pos0, std::uint32_t keep,
                       std::uint32_t offset) {
  if (!D2Enabled() || keep == 0)
    return;
  auto& exec = *model_->executor_;
  model_->dflash_->Rebuild(exec.stream(), d2_);
  const auto f = exec.LastDflashFeatures(prompt);
  const std::uint32_t end = offset + keep;
  const rocm::Executor::DflashRange* range = nullptr;
  for (std::uint32_t i = 0; i < f.count; ++i)
    if (f.ranges[i].first <= end - 1 &&
        end - 1 < f.ranges[i].first + f.ranges[i].rows)
      range = &f.ranges[i];
  if (range == nullptr)
    return;
  const std::uint32_t lo =
      std::max({offset, range->first,
                end > Dflash2::kWindow
                    ? end - static_cast<std::uint32_t>(Dflash2::kWindow)
                    : 0U});
  model_->dflash_->Inject(
      exec.stream(), d2_,
      f.data + static_cast<std::size_t>(range->row + (lo - range->first)) *
                   model_->dflash_->FeatureValues(),
      pos0 + (lo - offset), static_cast<int>(end - lo));
}

void Session::D2CheckpointWindow(rocm::PrefillCheckpoint& checkpoint,
                                 std::size_t pos0) {
  if (!D2Enabled() || checkpoint.dflash_window == nullptr)
    return;
  auto& exec = *model_->executor_;
  model_->dflash_->Rebuild(exec.stream(), d2_);
  const auto f = exec.LastDflashFeatures(true);
  const std::size_t t = checkpoint.tokens;
  const std::size_t boundary = pos0 + t;
  const std::size_t lo =
      boundary > Dflash2::kWindow ? boundary - Dflash2::kWindow : 0;
  const rocm::Executor::DflashRange* range = nullptr;
  for (std::uint32_t i = 0; i < f.count; ++i)
    if (f.ranges[i].first < t && t <= f.ranges[i].first + f.ranges[i].rows)
      range = &f.ranges[i];
  std::size_t pass_lo = boundary;
  if (range != nullptr)
    pass_lo = std::max(lo, pos0 + range->first);
  std::size_t ring_lo = pass_lo;
  if (pass_lo == pos0 && d2_.valid == pos0)
    ring_lo = std::max(
        {lo, d2_.first, pos0 > Dflash2::kWindow ? pos0 - Dflash2::kWindow : 0});
  auto* out = static_cast<_Float16*>(checkpoint.dflash_window);
  const std::size_t row_bytes = model_->dflash_->WindowRowBytes();
  std::size_t at = 0;
  for (std::size_t p = ring_lo; p < pass_lo;) {
    const std::size_t r = p % Dflash2::kWindow;
    const std::size_t chunk = std::min(pass_lo - p, Dflash2::kWindow - r);
    (void)hipMemcpyAsync(reinterpret_cast<std::byte*>(out) + at * row_bytes,
                         d2_.ctx + r * model_->dflash_->Width(),
                         chunk * row_bytes, hipMemcpyDeviceToDevice,
                         exec.stream());
    at += chunk;
    p += chunk;
  }
  if (range != nullptr && pass_lo < boundary) {
    const std::size_t row = range->row + (pass_lo - pos0 - range->first);
    model_->dflash_->Encode(
        exec.stream(), f.data + row * model_->dflash_->FeatureValues(),
        static_cast<int>(boundary - pass_lo),
        reinterpret_cast<_Float16*>(reinterpret_cast<std::byte*>(out) +
                                    at * row_bytes));
    at += boundary - pass_lo;
  }
  checkpoint.dflash_rows = static_cast<std::uint32_t>(at);
}

bool Session::D2DraftSubset(std::int32_t anchor) {
  if (!model_->dflash_->HasSubset())
    return false;
  const hipStream_t s = model_->executor_->stream();
  if (draft_vocab_stale_ || draft_vocab_.scanned() == 0 ||
      draft_vocab_.scanned() > tokens_.size()) {
    draft_vocab_.Reset();
    draft_vocab_stale_ = false;
    Dflash2::SetTable(s, d2_, 0, model_->d2_specials_);
  }
  const auto common = [&](std::int32_t token) {
    return model_->InDraftSubset(token);
  };
  draft_added_.clear();
  draft_vocab_.CatchUp(tokens_, common, &draft_added_);
  Dflash2::SetTable(s, d2_, d2_.table_count, draft_added_);
  return draft_vocab_.Fits(anchor, common);
}

Dflash2::Request Session::D2Request(const PendingDecode& pending,
                                    const sampling::SamplerState& sampler,
                                    std::int32_t anchor) {
  Dflash2::Request rq;
  rq.st = &d2_;
  rq.anchor = anchor;
  rq.subset = D2DraftSubset(anchor);
  rq.constrained = sampler.NeedsConstraintMask();
  rq.pos = pending.base;
  rq.n = static_cast<int>(pending.width) - 1;
  rq.sampled = pending.sampled;
  if (pending.sampled) {
    const auto& cfg = sampler.config();
    rq.temperature = cfg.temperature;
    rq.top_p = cfg.top_p > 0 && cfg.top_p < 1 ? cfg.top_p : 1.0F;
    rq.min_p = cfg.min_p > 0 ? cfg.min_p : 0.0F;
    std::uint64_t rng = pending.draft_rng;
    for (auto& u : rq.u)
      u = static_cast<float>(sampling::Uniform(&rng));
    for (auto& u : rq.redraw)
      u = static_cast<float>(sampling::Uniform(&rng));
  }
  return rq;
}

void Session::D2Append(PendingDecode& pending, const Dflash2::Request& rq,
                       int width, bool stop_at_eos) {
  pending.d2_drafts = 0;
  for (int j = 0; j < width && j < rq.n; ++j) {
    const std::int32_t token = rq.tokens[j];
    pending.chain.push_back(token);
    pending.d2_top[pending.d2_drafts++] = rq.top[j];
    if (pending.sampled) {
      MtpProposal proposal;
      proposal.size = Dflash2::kTopK;
      for (int c = 0; c < Dflash2::kTopK; ++c) {
        proposal.ids[c] = static_cast<sampling::TokenId>(rq.ids[j][c]);
        proposal.probabilities[c] =
            static_cast<float>(rq.mass[j][c]) / static_cast<float>(1U << 24);
      }
      proposal.token = static_cast<sampling::TokenId>(token);
      proposal.probability = rq.confidence[j];
      pending.proposals.push_back(proposal);
      pending.draft_sampler->Accept(proposal.token);
    }
    if (stop_at_eos && model_->IsStopToken(token))
      break;
  }
  pending.width = pending.chain.size();
  if (pending.chain.size() < pending.lookup_cap &&
      !(stop_at_eos && model_->IsStopToken(pending.chain.back())))
    (void)AppendLookup(pending, stop_at_eos);
  pending.speculative = pending.chain.size() > 1;
}

/// Verify rows a DFlash2 cycle may spend per session. DFlash2 drafts from the
/// hidden features of the verify pass, and those are only faithful for one
/// session on the C1-exact routes: verified with other sessions (one packed
/// group, or split into groups) its acceptance falls with the occupancy (code,
/// six drafts: 47 % at C1, 32 % at C2, 17 % at C4), while every extra row also
/// restreams the experts. Measured on Qwen4-35B-A3B Q4_K_M, a cohort of two or
/// more sessions never beat plain decoding by more than 5 % and lost up to
/// 30 % (C4 prose 94 against 128 tok/s), so a cohort decodes plainly and
/// skips the drafter: C2..C8 then match plain decoding (C8 prose 163).
/// MBUFO_D2_ROW_BUDGET=N shares N rows per cohort instead (0 = no limit).
std::uint32_t Dflash2RowBudget(std::size_t occupancy) {
  static const long total = [] {
    const char* e = std::getenv("MBUFO_D2_ROW_BUDGET");
    return e != nullptr && e[0] != '\0' ? std::strtol(e, nullptr, 10) : -1L;
  }();
  if (occupancy <= 1 || total == 0)
    return 64;
  if (total < 0)
    return 1;
  return std::max<std::uint32_t>(
      1, static_cast<std::uint32_t>(total) /
             static_cast<std::uint32_t>(occupancy));
}

void Session::D2ProposeBatch(std::span<const DecodeRequest> requests,
                             std::vector<PendingDecode>& pending) {
  const std::uint32_t row_budget = Dflash2RowBudget(requests.size());
  for (auto& p : pending)
    if (p.d2)
      p.width = std::min<std::size_t>(p.width, row_budget);
  std::array<Dflash2::Request, Dflash2::kMaxSessions> rq{};
  std::array<std::size_t, Dflash2::kMaxSessions> who{};
  int n = 0;
  int fixed_rows = 0, fixed_sessions = 0;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& p = pending[i];
    auto& session = *requests[i].session;
    if (p.chain.empty())
      continue;
    if (!p.d2 || p.chain.size() != 1 || p.width < 2 ||
        session.session_->Cancelled()) {
      if (p.d2) {
        p.width = p.chain.size();
        p.speculative = p.chain.size() > 1;
      }
      fixed_rows += static_cast<int>(p.chain.size());
      ++fixed_sessions;
      continue;
    }
    who[n] = i;
    rq[n++] = session.D2Request(p, *requests[i].sampler, p.chain.front());
  }
  if (n == 0)
    return;
  std::array<int, Dflash2::kMaxSessions> order{};
  std::iota(order.begin(), order.begin() + n, 0);
  const int shared = static_cast<int>(
      std::stable_partition(order.begin(), order.begin() + n,
                            [&](int g) { return !rq[g].sampled; }) -
      order.begin());
  {
    const auto unsorted = rq;
    const auto unsorted_who = who;
    for (int g = 0; g < n; ++g) {
      rq[g] = unsorted[order[g]];
      who[g] = unsorted_who[order[g]];
    }
  }
  auto& model = *requests.front().session->model_;
  static const bool serial_propose = std::getenv("MBUFO_D2_SERIAL_PROPOSE") != nullptr;
  if (shared != 0 && serial_propose) {
    for (int g = 0; g < shared; ++g)
      model.dflash_->Propose(model.executor_->stream(), std::span(&rq[g], 1));
  } else if (shared != 0) {
    model.dflash_->Propose(model.executor_->stream(),
                           std::span(rq).first(shared));
  }
  for (int g = shared; g < n; ++g)
    model.dflash_->Propose(model.executor_->stream(), std::span(&rq[g], 1));
  for (int g = 0; g < n; ++g)
    ConstrainDflash2Drafts(rq[g], *requests[who[g]].sampler);
  std::array<int, Dflash2::kMaxSessions> widths{}, greedy{};
  int joint = 0;
  for (int g = 0; g < n; ++g) {
    const auto& p = pending[who[g]];
    if (!p.sampled) {
      greedy[joint++] = g;
      continue;
    }
    const auto& own = *requests[who[g]].session;
    widths[g] = ChooseDflash2SessionWidth(rq[g].top.data(), rq[g].n,
                                          own.d2_cal_sampled_, own.d2_costs_,
                                          own.d2_rate_sampled_, p.base, false);
    fixed_rows += 1 + widths[g];
    ++fixed_sessions;
  }
  if (joint != 0) {
    std::array<const float*, Dflash2::kMaxSessions> conf{};
    std::array<int, Dflash2::kMaxSessions> count{}, joint_widths{};
    std::array<const Dflash2Calibration*, Dflash2::kMaxSessions> cal{};
    std::uint32_t context = 0;
    for (int j = 0; j < joint; ++j) {
      const int g = greedy[j];
      conf[j] = rq[g].top.data();
      count[j] = rq[g].n;
      cal[j] = &requests[who[g]].session->d2_cal_;
      context = std::max<std::uint32_t>(context, pending[who[g]].base);
    }
    const Dflash2Costs& costs = requests[who[greedy[0]]].session->d2_costs_;
    ChooseDflash2BatchWidths(joint, conf.data(), count.data(), cal.data(),
                             costs, context, costs.Draft(n), true,
                             joint_widths.data(), fixed_rows, fixed_sessions);
    for (int j = 0; j < joint; ++j)
      widths[greedy[j]] = joint_widths[j];
  }
  if (Dflash2ForcedWidth() >= 0)
    for (int g = 0; g < n; ++g)
      widths[g] = std::min(Dflash2ForcedWidth(), static_cast<int>(rq[g].n));
  for (int g = 0; g < n; ++g)
    widths[g] = std::min(widths[g], static_cast<int>(row_budget) - 1);
  for (int g = 0; g < n; ++g)
    requests[who[g]].session->D2Append(pending[who[g]], rq[g], widths[g],
                                       requests[who[g]].stop_at_eos);
}

bool Session::PrepareDecode(const DecodeRequest& request,
                            PendingDecode* pending, std::string* error_msg,
                            bool defer_head,
                            std::optional<std::uint32_t> batch_drafts,
                            std::uint32_t occupancy) {
  const auto max_tokens = request.max_tokens;
  auto& sampler = *request.sampler;
  auto* result = request.result;
  const bool stop_at_eos = request.stop_at_eos;
  if (result == nullptr || max_tokens == 0 || tokens_.empty()) {
    AssignError(
        error_msg,
        "decode needs an output, a positive budget and a synced prompt");
    return false;
  }
  *result = {};
  const auto is_stop = [&](std::int32_t token) {
    return stop_at_eos && model_->IsStopToken(token);
  };
  rocm::Executor& exec = *model_->executor_;
  const std::size_t room = ContextSize() - tokens_.size();
  const std::size_t cap =
      std::min<std::size_t>({max_tokens, room, exec.max_speculative()});
  const auto concurrency = model_->DecodeConcurrency();
  // Head eligibility is MtpDraftSubsetAllowed. Sampled cohorts are never
  // jointly planned (DecodeBatchImpl), so a sampled request decides the same
  // way alone and in any batch. Every request keeps the established length
  // controller and AR backoff.
  const bool unmodified = !sampler.config().uses_random_sampling() &&
                          !sampler.config().penalties_enabled() &&
                          !sampler.config().constraint;
  const bool allow_subset =
      MtpDraftSubsetAllowed(sampler.config().uses_random_sampling(), unmodified,
                            concurrency, batch_drafts.has_value());
  pending->policy_concurrency = MtpPolicyConcurrency(
      sampler.config().uses_random_sampling(), sampler.config().seed >= 0,
      batch_drafts.has_value(), occupancy);
  std::uint32_t drafts = 0;
  const bool d2 = D2Enabled() && cap > 1;
  if (d2)
    drafts = std::min<std::uint32_t>(static_cast<std::uint32_t>(cap - 1),
                                     model_->options_.max_draft_tokens);
  if (MtpEnabled() && cap > 1) {
    drafts = batch_drafts ? std::min<std::uint32_t>(*batch_drafts, cap - 1)
                          : draft_length_.Choose(
                                static_cast<std::uint32_t>(cap - 1),
                                static_cast<std::uint32_t>(tokens_.size()),
                                pending->policy_concurrency);
  }
  const std::size_t width = (MtpEnabled() || d2) && cap > 1 ? 1 + drafts : cap;
  if (width == 0) {
    result->stop = true;
    return true;
  }
  const auto anchor = static_cast<std::int32_t>(sampler.Sample(logits_));
  auto anchor_logprobs =
      sampling::CollectLogprobs(logits_, anchor, sampler.config().logprobs);
  if (is_stop(anchor)) {
    result->terminal_logprobs = std::move(anchor_logprobs);
    result->stop = true;
    return true;
  }
  if (anchor_logprobs)
    result->logprobs.push_back(std::move(*anchor_logprobs));
  if ((!MtpEnabled() && !d2) || width < 2) {
    if (MtpEnabled() && !defer_head &&
        !DraftCatchUp(anchor, false, error_msg)) {
      return false;
    }
    pending->chain = {anchor};
    pending->base = static_cast<std::uint32_t>(tokens_.size());
    return true;
  }

  const std::uint32_t base = static_cast<std::uint32_t>(tokens_.size());
  const bool sampled = sampler.config().uses_random_sampling();
  const bool gpu_greedy = sampler.config().temperature == 0.0F;
  const bool gpu_verification =
      gpu_greedy || rocm::Executor::CanCompactMtpVerification(sampler);
  // A cycle-local proposal stream needs no pending RNG state in snapshots.
  // Target verification keeps its own draws after this independent seed.
  pending->draft_rng =
      sampled ? sampling::NextRandom(sampler.mutable_rng_state()) : 0;
  pending->draft_sampler = sampler.WithoutConstraint();
  pending->draft_sampler->Accept(static_cast<sampling::TokenId>(anchor));
  pending->chain = {anchor};
  pending->draft = draft_token_;
  pending->width = width;
  pending->base = base;
  pending->speculative = true;
  pending->sampled = sampled;
  pending->gpu_greedy = gpu_greedy;
  pending->gpu_verification = gpu_verification;
  if (!gpu_verification &&
      verify_logits_.size() < exec.max_speculative() * model_->VocabSize()) {
    verify_logits_.resize(exec.max_speculative() * model_->VocabSize());
  }
  // Both execution paths use the same request-local copy rule. Scheduling
  // a peer must not change a sampled request's proposals or RNG sequence.
  // Grammar-forced drafter: when JSON schema / strict tools uniquely
  // determine the next tokens, emit them directly without running MTP.
  if (sampler.config().constraint && cap > 1) {
    auto forced = sampler.ForcedConstraintTokens(
        cap - 1, static_cast<sampling::TokenId>(anchor));
    if (!forced.empty()) {
      for (const auto tok : forced) {
        if (stop_at_eos && model_->IsStopToken(static_cast<std::int32_t>(tok)))
          break;
        pending->chain.push_back(static_cast<std::int32_t>(tok));
        if (sampled) {
          MtpProposal proposal;
          proposal.ids[0] = tok;
          proposal.probabilities[0] = 1.0F;
          proposal.size = 1;
          proposal.token = tok;
          proposal.probability = 1.0F;
          pending->proposals.push_back(proposal);
        }
        ++pending->grammar_forced;
      }
      if (pending->grammar_forced > 0) {
        return defer_head || d2 || DraftCatchUp(anchor, false, error_msg);
      }
    }
  }
  // A request's first speculative step copies nothing (see
  // speculative::PromptLookup<>).
  pending->lookup_cap = lookup_.Step(base) ? cap : 0;
  if (pending->lookup_cap != 0) {
    lookup_.Extend(tokens_, sampled);
    if (!lookup_.HasShadow() && tokens_.size() >= 64) {
      std::vector<tokenization::TokenId> uids;
      uids.reserve(tokens_.size());
      for (auto tk : tokens_) uids.push_back(static_cast<tokenization::TokenId>(tk));
      const auto raw_text = model_->tokenizer().Decode(uids);
      if (const auto cleaned = speculative::NormalizeToolPromptText(raw_text)) {
        auto enc = model_->tokenizer().Encode(*cleaned);
        std::vector<std::int32_t> shadow_ids;
        shadow_ids.reserve(enc.size());
        for (auto id : enc) shadow_ids.push_back(static_cast<std::int32_t>(id));
        lookup_.SetShadow(std::move(shadow_ids));
      } else {
        lookup_.MarkShadowAttempted();
      }
    }
  }
  // A sampled copy can skip the neural head only after an accepted copy
  // established its source and a full sampled match still holds. New or
  // short matches retain the neural proposal: replacing it based only on
  // shared syntax previously regressed an identical Pi code write by 9%.
  if (AppendLookup(*pending, stop_at_eos, 3, sampled)) {
    return defer_head || d2 || DraftCatchUp(anchor, false, error_msg);
  }
  if (d2) {
    pending->d2 = true;
    model_->dflash_->Rebuild(exec.stream(), d2_);
    if (!Dflash2::Ready(d2_, base))
      d2_.first = d2_.valid = base;
    if (defer_head)
      return true;
    Dflash2::Request rq = D2Request(*pending, sampler, anchor);
    model_->dflash_->Propose(exec.stream(), std::span(&rq, 1));
    ConstrainDflash2Drafts(rq, sampler);
    const auto& cal = sampled ? d2_cal_sampled_ : d2_cal_;
    const auto& rate = sampled ? d2_rate_sampled_ : d2_rate_;
    int w = ChooseDflash2SessionWidth(rq.top.data(), rq.n, cal, d2_costs_,
                                      rate, base, !sampled);
    if (Dflash2ForcedWidth() >= 0)
      w = std::min(Dflash2ForcedWidth(), static_cast<int>(rq.n));
    D2Append(*pending, rq, w, stop_at_eos);
    return true;
  }
  if (allow_subset && !SyncDraftVocab(error_msg))
    return false;
  pending->draft_subset = allow_subset && model_->draft_subset_ &&
                          draft_vocab_.Fits(anchor, [&](std::int32_t token) {
                            return model_->InDraftSubset(token);
                          });
  FlashNextMtpDraftBackend draft_backend(*this);
  if (!defer_head && !draft_backend.ProposeChain(
                          anchor,
                          sampled ? &pending->candidates : nullptr,
                          pending->draft_subset, error_msg)) {
    return false;
  }
  pending->draft = draft_token_;
  if (!defer_head) {
    while (pending->chain.size() < width) {
      AppendDraft(*pending);
      if (stop_at_eos && model_->IsStopToken(pending->chain.back())) {
        pending->width = pending->chain.size();
        break;
      }
      if (AppendLookup(*pending, stop_at_eos)) {
        break;
      }
      // Confidence gate: stop at the first draft position the head is
      // unsure about. Greedy chains read top-1 mass from candidates;
      // sampled chains read the proposal probability.
      if (const float gate = Model::MtpConfidenceGate(); gate > 0.0F) {
        const float confidence =
            sampled ? (pending->proposals.empty()
                           ? 1.0F
                           : pending->proposals.back().probability)
                    : DraftConfidence(pending->candidates);
        if (confidence < gate) {
          pending->width = pending->chain.size();
          break;
        }
      }
      if (pending->chain.size() < width &&
          !exec.MtpForward(
              *session_, std::span<const std::int32_t>(&pending->draft, 1), -1,
              {.token = sampled ? nullptr : &pending->draft,
               .candidates = sampled ? &pending->candidates : nullptr,
               .draft_subset = pending->draft_subset},
              error_msg)) {
        return false;
      }
    }
  }
  return true;
}

bool Session::FinishDecode(const DecodeRequest& request,
                           const PendingDecode& pending,
                           std::string* error_msg) {
  auto& sampler = *request.sampler;
  auto* result = request.result;
  auto& exec = *model_->executor_;
  const auto& chain = pending.chain;
  const auto& proposals = pending.proposals;
  const auto base = pending.base;
  const bool sampled = pending.sampled;
  const bool gpu_greedy = pending.gpu_greedy;
  const bool gpu_verification = pending.gpu_verification;
  const auto anchor = chain.front();
  const auto k = static_cast<std::uint32_t>(chain.size());
  const auto vocab = model_->VocabSize();
  const auto is_stop = [&](std::int32_t token) {
    return request.stop_at_eos && model_->IsStopToken(token);
  };
  if (!pending.speculative) {
    // Ordinary decode is a cycle too. Leaving it uncounted made `cycles` a
    // speculative-only denominator, so any configuration that fell back to
    // plain decode reported an inflated per-cycle cost.
    stats_.cycles += 1;
    stats_.widths[0] += 1;
    draft_length_.ObserveArToken();
    hidden_base_ = base;
    tokens_.push_back(anchor);
    sampler.Accept(static_cast<sampling::TokenId>(anchor));
    result->tokens.push_back(anchor);
    return true;
  }
  sampler.Accept(static_cast<sampling::TokenId>(anchor));
  std::array<rocm::ArgmaxCandidate, kMaxMtpDraftTokens> greedy{};
  if (gpu_greedy &&
      !exec.GreedyMtpPredictions(std::span(greedy).first(k - 1), sampler,
                                 std::span(chain).subspan(1), error_msg)) {
    return false;
  }
  std::uint32_t keep = 1;
  std::optional<std::int32_t> correction;
  std::optional<std::int32_t> stop_token;
  bool cpu_rows = false;
  const auto download_remaining = [&](std::uint32_t first) {
    verify_logits_.resize(exec.max_speculative() * vocab);
    auto rows =
        std::span(verify_logits_).subspan(first * vocab, (k - first) * vocab);
    if (!exec.ReadVerificationRows(first, rows, error_msg))
      return false;
    cpu_rows = true;
    return true;
  };
  std::array<std::span<const sampling::LogitCandidate>, kMaxMtpDraftTokens>
      candidates{};
  if (gpu_verification && !gpu_greedy) {
    // Accepting the anchor may activate a tool grammar, reasoning budget,
    // or exceed the bounded penalty workspace. Keep the complete-row path.
    if (!rocm::Executor::CanCompactMtpVerification(sampler)) {
      if (!download_remaining(0))
        return false;
    } else if (!exec.SampledMtpCandidates(std::span(candidates).first(k - 1),
                                          sampler, std::span(chain).subspan(1),
                                          error_msg)) {
      return false;
    }
  }
  while (keep < k) {
    if (gpu_greedy && !cpu_rows) {
      const auto& prediction = greedy[keep - 1];
      if (!std::isfinite(prediction.value)) {
        AssignError(error_msg, "logit distribution contains no finite values");
        return false;
      }
      if (!sampler.CanSelectArgmax(prediction.index,
                                   /*penalties_applied=*/true)) {
        // Most native tool tokens already obey the grammar. On the first
        // forbidden argmax, download the remaining rows once and use exact
        // masked selection. Avoid one synchronization per rejected candidate.
        // SelectBatchLogits has already installed this session's row offset.
        if (!download_remaining(keep - 1))
          return false;
        continue;
      }
      if (is_stop(prediction.index)) {
        stop_token = prediction.index;
        result->stop = true;
        break;
      }
      if (prediction.index != chain[keep]) {
        break;
      }
      sampler.Accept(static_cast<sampling::TokenId>(prediction.index));
      ++keep;
      continue;
    }
    if (sampled) {
      if (gpu_verification && !cpu_rows && sampler.NeedsConstraintMask() &&
          !download_remaining(keep - 1))
        return false;
      const auto verified =
          gpu_verification && !cpu_rows
              ? VerifyMtpProposal(candidates[keep - 1], vocab,
                                  proposals[keep - 1], sampler)
              : VerifyMtpProposal(std::span<const float>(verify_logits_)
                                      .subspan((keep - 1) * vocab, vocab),
                                  proposals[keep - 1], sampler);
      const auto token = static_cast<std::int32_t>(verified.token);
      const bool accepted = verified.accepted;
      if (is_stop(token)) {
        stop_token = token;
        result->stop = true;
        break;
      }
      if (!accepted) {
        correction = token;
        break;
      }
      sampler.Accept(static_cast<sampling::TokenId>(token));
      ++keep;
      continue;
    }
    const auto decision = VerifyDraft(std::span<const float>(verify_logits_)
                                          .subspan((keep - 1) * vocab, vocab),
                                      chain[keep], sampler, is_stop);
    if (decision != DraftDecision::kAccept) {
      result->stop = decision == DraftDecision::kStop;
      if (result->stop && sampler.config().logprobs) {
        auto copy = sampler;
        stop_token = static_cast<std::int32_t>(
            copy.Sample(std::span<const float>(verify_logits_)
                            .subspan((keep - 1) * vocab, vocab)));
      }
      break;
    }
    ++keep;
  }
  if (sampler.config().logprobs) {
    const auto rows = keep - 1 + (stop_token ? 1 : 0);
    std::vector<float> raw(rows * vocab);
    if (rows && !exec.ReadVerificationRows(0, raw, error_msg))
      return false;
    for (std::uint32_t i = 1; i < keep; ++i)
      result->logprobs.push_back(*sampling::CollectLogprobs(
          std::span<const float>(raw).subspan((i - 1) * vocab, vocab), chain[i],
          sampler.config().logprobs));
    if (stop_token)
      result->terminal_logprobs = sampling::CollectLogprobs(
          std::span<const float>(raw).subspan((keep - 1) * vocab, vocab),
          *stop_token, sampler.config().logprobs);
  }
  D2Commit(false, base, keep, pending.batch_offset);
  FlashNextMtpDraftBackend draft_rollback(*this);
  if (!draft_rollback.Rollback(keep, gpu_verification && !cpu_rows,
                               error_msg)) {
    return false;
  }
  if (pending.d2) {
    auto& cal = sampled ? d2_cal_sampled_ : d2_cal_;
    const std::uint32_t seen =
        std::min(pending.d2_drafts, keep - 1 + (result->stop ? 0 : 1));
    for (std::uint32_t j = 0; j < seen; ++j)
      cal.Observe(pending.d2_top[j], j + 1 < keep);
    (sampled ? d2_rate_sampled_ : d2_rate_)
        .Observe(keep, pending.d2_drafts, base);
  }
  if (!gpu_verification || cpu_rows) {
    std::copy_n(verify_logits_.data() + (keep - 1) * vocab, vocab,
                logits_.begin());
  }
  hidden_base_ = base;
  tokens_.insert(tokens_.end(), chain.begin(), chain.begin() + keep);
  result->tokens.assign(chain.begin(), chain.begin() + keep);
  stats_.cycles += 1;
  stats_.drafted += k - 1;
  stats_.accepted += keep - 1;
  stats_.small_head_cycles += pending.draft_subset;
  stats_.widths[std::min<std::size_t>(k - 1, kMaxMtpDraftTokens)] += 1;
  // Copied proposals trail the MTP drafts. After a fully accepted MTP part,
  // the length controller also counts the accepted copied tokens as accepted
  // drafts: a copy that ended drafting early would otherwise make a perfect
  // chain look short, and the controller would probe shallower afterwards. A
  // rejected copy says nothing about the MTP head, so it is not a failure.
  const std::uint32_t mtp_drafts = k - 1 - pending.lookup - pending.grammar_forced;
  const std::uint32_t mtp_accepted = std::min(keep - 1, mtp_drafts);
  stats_.lookup += pending.lookup;
  stats_.lookup_accepted += keep - 1 - mtp_accepted;
  if (pending.lookup != 0) {
    lookup_.Observe(pending.lookup_start, pending.lookup,
                    keep - 1 - mtp_accepted, pending.lookup_from_shadow);
  }
  const bool mtp_all = mtp_accepted == mtp_drafts;
  const std::uint32_t observed = mtp_all ? keep - 1 : mtp_accepted;
  // A target stop ends the request; it does not classify the remaining
  // proposals as failed predictions.
  draft_length_.Observe(observed,
                        result->stop || mtp_all ? observed : mtp_drafts, base,
                        pending.policy_concurrency);

  // The next call knows the next sampled anchor. Defer draft catch-up until
  // then, retaining this session's target hidden rows across interleaving.
  if (MtpEnabled()) exec.MtpRewind(*session_, base);
  if (correction) {
    // Evaluate the residual as the next cycle's anchor, avoiding a separate
    // target pass. Preserve the actual draw: resampling p would be biased.
    sampler.DeferSample(static_cast<sampling::TokenId>(*correction));
  }
  return true;
}

bool Session::DecodeStep(std::size_t max_tokens,
                         sampling::SamplerState& sampler, DecodeResult* result,
                         std::string* error_msg, bool stop_at_eos,
                         std::uint32_t occupancy) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!valid_) {
    AssignError(error_msg,
                "session needs a successful Sync after a failed operation");
    return false;
  }
  valid_ = false;
  const DecodeRequest request{this, max_tokens, &sampler, result, stop_at_eos};
  PendingDecode pending;
  if (!PrepareDecode(request, &pending, error_msg, false, std::nullopt,
                     occupancy)) {
    return false;
  }
  if (pending.chain.empty()) {
    valid_ = true;
    return true;
  }
  if (pending.lookup != 0)
    model_->batch_policy_.SkipCycle();
  float* logits = !pending.speculative       ? logits_.data()
                  : pending.gpu_verification ? nullptr
                                             : verify_logits_.data();
  if (D2Enabled())
    model_->executor_->ClearDflashFeatures(false);
  if (!model_->executor_->Forward(
          *session_, pending.chain, pending.chain.size(), logits,
          pending.speculative ? rocm::Executor::ForwardMode::kVerify
                              : rocm::Executor::ForwardMode::kDecode,
          error_msg)) {
    return false;
  }
  const bool ok = FinishDecode(request, pending, error_msg);
  valid_ = ok;
  return ok;
}

template<class Request>
bool Session::RunIsolatedBatch(std::span<const Request> requests,
                               std::string* error_msg) {
  if (requests.empty() || requests.size() > 16) {
    AssignError(error_msg, "batch must contain 1..16 sessions");
    return false;
  }
  std::array<BatchOutcome, 16> outcomes{};
  std::array<std::uint64_t, 16> epochs{};
  std::array<sampling::SamplerState::DrawState, 16> draws{};
  std::array<speculative::PromptLookup<>::State, 16> lookup_states{};
  std::vector<Request> active;
  active.reserve(requests.size());
  Model* model = nullptr;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    auto& outcome = outcomes[i];
    if (r.session)
      epochs[i] = r.session->session_->MutationEpoch();
    bool valid = r.session && r.session->valid_;
    if constexpr (std::is_same_v<Request, DecodeRequest>) {
      valid = valid && r.sampler && r.result && r.max_tokens > 0 &&
              !r.session->tokens_.empty();
    } else {
      valid = valid && r.token >= 0 &&
              static_cast<std::uint32_t>(r.token) <
                  r.session->model_->VocabSize() &&
              r.session->Position() < r.session->ContextSize();
    }
    for (std::size_t j = 0; j < requests.size(); ++j) {
      if (i == j)
        continue;
      valid = valid && r.session != requests[j].session;
      if constexpr (std::is_same_v<Request, DecodeRequest>)
        valid = valid && r.sampler != requests[j].sampler &&
                r.result != requests[j].result;
    }
    if (valid && model && r.session->model_.get() != model)
      valid = false;
    if (!valid) {
      outcome.error = "invalid or non-independent batch request";
      continue;
    }
    try {
      if (r.session->continuation_hooks_)
        r.session->continuation_hooks_->BeforeExecution();
    } catch (const std::exception& exception) {
      outcome.error = exception.what();
      continue;
    }
    if (!r.session->session_->CheckCancellation(&outcome.error))
      continue;
    model = r.session->model_.get();
    if constexpr (std::is_same_v<Request, DecodeRequest>) {
      draws[i] = r.sampler->SaveDrawState();
      lookup_states[i] = r.session->lookup_.Save();
    }
    auto copy = r;
    copy.outcome = &outcome;
    active.push_back(copy);
  }
  std::string shared_error;
  try {
    if (!active.empty()) {
      if constexpr (std::is_same_v<Request, DecodeRequest>)
        (void)DecodeBatchImpl(active, &shared_error);
      else
        (void)EvaluateBatchImpl(active, &shared_error);
    }
  } catch (const std::exception& exception) {
    shared_error = exception.what();
  }
  bool success = true;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    auto& outcome = outcomes[i];
    if (!outcome.completed && outcome.error.empty()) {
      auto& session = *r.session;
      if (session.session_->Cancelled()) {
        outcome.error = "generation cancelled";
      } else if (session.session_->MutationEpoch() == epochs[i]) {
        // A preparation/batch-allocation failure did not touch this peer.
        // Retry it independently, without changing its cached frontier.
        session.valid_ = true;
        if constexpr (std::is_same_v<Request, DecodeRequest>) {
          r.sampler->RestoreDrawState(draws[i]);
          session.lookup_.Restore(lookup_states[i]);
        }
        try {
          if constexpr (std::is_same_v<Request, DecodeRequest>)
            outcome.completed =
                session.DecodeStep(r.max_tokens, *r.sampler, r.result,
                                   &outcome.error, r.stop_at_eos);
          else
            outcome.completed = session.Evaluate(r.token, &outcome.error);
        } catch (const std::exception& exception) {
          outcome.error = exception.what();
        }
      } else {
        outcome.error =
            shared_error.empty() ? "batch execution failed" : shared_error;
      }
    }
    if (!outcome.completed) {
      if (outcome.error.empty())
        outcome.error = "batch request failed";
      if (r.session && r.session->session_->MutationEpoch() != epochs[i])
        r.session->valid_ = false;
      if (success)
        AssignError(error_msg, outcome.error);
      success = false;
    } else {
      r.session->valid_ = true;
    }
    if (r.outcome)
      *r.outcome = std::move(outcome);
  }
  return success;
}

bool Session::DecodeBatch(std::span<const DecodeRequest> requests,
                          std::string* error_msg) {
  return RunIsolatedBatch(requests, error_msg);
}

bool Session::EvaluateBatch(std::span<const AdvanceRequest> requests,
                            std::string* error_msg) {
  return RunIsolatedBatch(requests, error_msg);
}

bool Session::DecodeBatchWithChunk(std::span<const DecodeRequest> requests,
                                   Session* chunk_session,
                                   std::span<const std::int32_t> chunk,
                                   BatchOutcome* chunk_outcome,
                                   std::string* error_msg) {
  // Validation first: a refusal returns false with every outcome untouched,
  // so the caller can run the ordinary decode batch and prefill instead.
  const auto refuse = [&](const char* what) {
    AssignError(error_msg, what);
    return false;
  };
  if (requests.empty() || requests.size() > 16 || chunk_session == nullptr ||
      chunk.empty() || chunk_outcome == nullptr)
    return refuse("mixed MTP batch needs decodes and a chunk");
  Model* model = chunk_session->model_.get();
  if (!chunk_session->valid_ ||
      chunk_session->Position() + chunk.size() > chunk_session->ContextSize())
    return refuse("mixed MTP batch chunk is not runnable");
  for (const auto token : chunk) {
    if (token < 0 || static_cast<std::uint32_t>(token) >= model->VocabSize())
      return refuse("mixed MTP batch chunk token out of range");
  }
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    bool valid = r.session != nullptr && r.session != chunk_session &&
                 r.session->valid_ && r.session->model_.get() == model &&
                 r.sampler != nullptr && r.result != nullptr &&
                 r.outcome != nullptr && r.max_tokens > 0 &&
                 !r.session->tokens_.empty();
    for (std::size_t j = 0; valid && j < i; ++j)
      valid = r.session != requests[j].session &&
              r.sampler != requests[j].sampler &&
              r.result != requests[j].result &&
              r.outcome != requests[j].outcome;
    if (!valid)
      return refuse("invalid or non-independent mixed MTP batch");
  }
  try {
    for (const auto& r : requests) {
      if (r.session->continuation_hooks_)
        r.session->continuation_hooks_->BeforeExecution();
      if (r.session->session_->Cancelled())
        return refuse("mixed MTP batch peer cancelled");
    }
    if (chunk_session->continuation_hooks_)
      chunk_session->continuation_hooks_->BeforeExecution();
    if (chunk_session->session_->Cancelled())
      return refuse("mixed MTP batch chunk cancelled");
  } catch (const std::exception& exception) {
    return refuse(exception.what());
  }
  std::array<std::uint64_t, 16> epochs{};
  std::array<sampling::SamplerState::DrawState, 16> draws{};
  std::array<speculative::PromptLookup<>::State, 16> lookup_states{};
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    *r.outcome = {};
    epochs[i] = r.session->session_->MutationEpoch();
    draws[i] = r.sampler->SaveDrawState();
    lookup_states[i] = r.session->lookup_.Save();
  }
  *chunk_outcome = {};
  const auto chunk_epoch = chunk_session->session_->MutationEpoch();

  std::string shared_error;
  try {
    (void)DecodeBatchImpl(requests, &shared_error, chunk_session, chunk,
                          chunk_outcome);
  } catch (const std::exception& exception) {
    shared_error = exception.what();
  }
  // Decodes: exactly RunIsolatedBatch's settlement.
  bool success = true;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    auto& outcome = *r.outcome;
    auto& session = *r.session;
    if (!outcome.completed && outcome.error.empty()) {
      if (session.session_->Cancelled()) {
        outcome.error = "generation cancelled";
      } else if (session.session_->MutationEpoch() == epochs[i]) {
        session.valid_ = true;
        r.sampler->RestoreDrawState(draws[i]);
        session.lookup_.Restore(lookup_states[i]);
        try {
          outcome.completed = session.DecodeStep(
              r.max_tokens, *r.sampler, r.result, &outcome.error,
              r.stop_at_eos);
        } catch (const std::exception& exception) {
          outcome.error = exception.what();
        }
      } else {
        outcome.error =
            shared_error.empty() ? "batch execution failed" : shared_error;
      }
    }
    if (!outcome.completed) {
      if (outcome.error.empty())
        outcome.error = "batch request failed";
      if (session.session_->MutationEpoch() != epochs[i])
        session.valid_ = false;
      if (success)
        AssignError(error_msg, outcome.error);
      success = false;
    } else {
      session.valid_ = true;
    }
  }
  // Chunk: completed, re-synced alone when untouched, or poisoned.
  if (!chunk_outcome->completed && chunk_outcome->error.empty()) {
    if (chunk_session->session_->Cancelled()) {
      chunk_outcome->error = "generation cancelled";
    } else if (chunk_session->session_->MutationEpoch() == chunk_epoch) {
      chunk_session->valid_ = true;
      std::vector<std::int32_t> full(chunk_session->tokens_.begin(),
                                     chunk_session->tokens_.end());
      full.insert(full.end(), chunk.begin(), chunk.end());
      try {
        chunk_outcome->completed =
            chunk_session->Sync(full, &chunk_outcome->error);
      } catch (const std::exception& exception) {
        chunk_outcome->error = exception.what();
      }
    } else {
      chunk_outcome->error =
          shared_error.empty() ? "batch execution failed" : shared_error;
    }
  }
  if (!chunk_outcome->completed) {
    if (chunk_outcome->error.empty())
      chunk_outcome->error = "mixed chunk failed";
    if (chunk_session->session_->MutationEpoch() != chunk_epoch)
      chunk_session->valid_ = false;
    if (success)
      AssignError(error_msg, chunk_outcome->error);
    success = false;
  } else {
    chunk_session->valid_ = true;
  }
  return success;
}

bool Session::DecodeBatchImpl(std::span<const DecodeRequest> requests,
                              std::string* error_msg, Session* chunk_session,
                              std::span<const std::int32_t> chunk,
                              BatchOutcome* chunk_outcome) {
  const bool with_chunk = chunk_session != nullptr && !chunk.empty();
  if (requests.size() == 1 && !with_chunk) {
    const auto& r = requests.front();
    r.outcome->completed = r.session->DecodeStep(
        r.max_tokens, *r.sampler, r.result, &r.outcome->error, r.stop_at_eos);
    return r.outcome->completed;
  }
  auto& exec = *requests.front().session->model_->executor_;
  std::optional<std::uint32_t> batch_drafts;
  std::uint32_t batch_context = 0;
  auto& policy = requests.front().session->model_->batch_policy_;
  if (std::ranges::all_of(
          requests, [](const auto& r) { return r.session->MtpEnabled(); }) &&
      std::ranges::none_of(requests, [](const auto& request) {
        return request.sampler->config().uses_random_sampling();
      })) {
    std::array<MtpBatchController::Row, 16> rows{};
    for (std::size_t i = 0; i < requests.size(); ++i) {
      const auto& r = requests[i];
      const auto cap = std::min<std::size_t>(
          r.max_tokens, r.session->ContextSize() - r.session->Position());
      rows[i] = {&r.session->draft_length_,
                 static_cast<std::uint32_t>(
                     std::min<std::size_t>(cap, exec.max_speculative())) -
                     (cap != 0)};
      batch_context = std::max(batch_context, r.session->Position());
    }
    policy.SetProfile(requests.front().session->model_->MtpProfile());
    batch_drafts =
        policy.Choose(std::span(rows).first(requests.size()), batch_context);
  }
  const auto cycle_start = std::chrono::steady_clock::now();
  std::vector<PendingDecode> pending(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    try {
      if (!r.session->PrepareDecode(
              r, &pending[i], &r.outcome->error, true, batch_drafts,
              static_cast<std::uint32_t>(requests.size())))
        pending[i] = {};
    } catch (const std::exception& exception) {
      r.outcome->error = exception.what();
      pending[i] = {};
    }
  }
  std::vector<AdvanceRequest> catchup;
  std::vector<std::uint8_t> propose;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (!pending[i].chain.empty()) {
      catchup.push_back({requests[i].session, pending[i].chain.front()});
      propose.push_back(pending[i].speculative &&
                        pending[i].chain.size() < pending[i].width);
    }
  }
  if (!DraftCatchUpBatch(catchup, error_msg, propose))
    return false;
  D2ProposeBatch(requests, pending);
  // Feed protocol for the riding chunk: consume a pending predictor frontier
  // with its first token before the trunk appends it.
  if (with_chunk && chunk_session->MtpEnabled() &&
      !chunk_session->tokens_.empty() &&
      !chunk_session->DraftCatchUp(chunk.front(), false, error_msg))
    return false;
  // Each round shares predictor projections across ready sessions.
  // Attention state, proposal distributions and RNG streams stay private.
  for (;;) {
    std::vector<rocm::Executor::MtpHeadItem> heads;
    std::vector<rocm::Executor::MtpBatchItem> bodies;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& p = pending[i];
      if (!requests[i].session->session_->Cancelled() && p.speculative &&
          p.chain.size() < p.width) {
        heads.push_back({requests[i].session->session_.get(),
                         {.token = p.sampled ? nullptr : &p.draft,
                          .candidates = p.sampled ? &p.candidates : nullptr,
                          .draft_subset = p.draft_subset}});
      }
    }
    if (heads.empty())
      break;
    if (!exec.MtpHeads(heads, error_msg))
      return false;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& p = pending[i];
      if (requests[i].session->session_->Cancelled() || !p.speculative ||
          p.chain.size() >= p.width)
        continue;
      AppendDraft(p);
      auto& session = *requests[i].session;
      if (requests[i].stop_at_eos &&
          session.model_->IsStopToken(p.chain.back())) {
        p.width = p.chain.size();
        continue;
      }
      if (session.AppendLookup(p, requests[i].stop_at_eos))
        continue;
      if (const float gate = Model::MtpConfidenceGate(); gate > 0.0F) {
        const float confidence =
            p.sampled
                ? (p.proposals.empty() ? 1.0F : p.proposals.back().probability)
                : DraftConfidence(p.candidates);
        if (confidence < gate) {
          p.width = p.chain.size();
          continue;
        }
      }
      if (p.chain.size() < p.width)
        bodies.push_back({requests[i].session->session_.get(),
                          std::span<const std::int32_t>(&p.draft, 1), -1});
    }
    if (!bodies.empty() && !exec.MtpForwardBatch(bodies, error_msg))
      return false;
  }
  // In an all-greedy cohort, full copies can widen verification far beyond
  // the neural planner's chosen shape and delay peers producing new text.
  // Keep full width when every active row copies. In a mixed cohort, bound
  // copies to half the verifier, or the already planned width if larger.
  // Only copied suffixes are trimmed; sampled proposal/RNG streams are fixed.
  const bool mixed_lookup =
      batch_drafts && std::ranges::any_of(pending, [](const auto& p) {
        return !p.chain.empty() && p.lookup == 0;
      });
  if (mixed_lookup) {
    for (auto& p : pending) {
      if (p.lookup == 0)
        continue;
      const auto cap =
          std::max<std::size_t>(1 + *batch_drafts, (p.lookup_cap + 1) / 2);
      if (p.chain.size() > cap) {
        p.lookup -= static_cast<std::uint32_t>(p.chain.size() - cap);
        p.chain.resize(cap);
        p.width = cap;
      }
    }
  }
  struct VerifyCohortItem {
    rocm::Executor::BatchItem batch;
    std::size_t request;
  };
  std::vector<VerifyCohortItem> items;
  bool any_speculative = false;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    if (!r.session->session_->Cancelled() && !pending[i].chain.empty()) {
      items.push_back({{r.session->session_.get(), pending[i].chain,
                        pending[i].speculative},
                       i});
      any_speculative = any_speculative || pending[i].speculative;
    }
  }
  // Verify-batch grouping: a cohort carrying speculative verify chains is
  // split into ForwardBatch groups of at most this many packed rows. Above 8
  // rows the batched GEMM routes use different numerics from single Forward,
  // so greedy outputs can differ from C1 at near-ties; they are not less
  // accurate. Splitting at 8 restreams the experts once per group, and the
  // draft-length controller learns short drafts. Measured C4 (q8, MTP,
  // 16 requests): cap 8 -> 2.52 tokens per verify round, 88.5 tok/s;
  // cap 64 -> 3.17 tokens per round, 96.5 tok/s, 20% fewer rounds.
  // MBUFO_VERIFY_BATCH_ROWS=8 restores the C1-exact grouping.
  static const std::uint32_t kVerifyBatchMaxRows = [] {
    const char* e = std::getenv("MBUFO_VERIFY_BATCH_ROWS");
    const long v = e != nullptr ? std::strtol(e, nullptr, 10) : 0;
    return v > 0 ? static_cast<std::uint32_t>(v) : 64U;
  }();
  // DFlash2 drafts from the verify pass's hidden features, which are only
  // faithful on the C1-exact (<= 8 rows) GEMM routes: with wider groups its
  // acceptance falls with the occupancy (code, six drafts: 47 % at C1, 32 % at
  // C2, 17 % at C4; 41 % at C2 and 45 % at C4 with groups of at most 8 rows).
  // MTP does not mind, so only DFlash2 cohorts default to the exact grouping.
  static const bool cap_from_env = std::getenv("MBUFO_VERIFY_BATCH_ROWS");
  const std::uint32_t verify_cap =
      !cap_from_env && std::ranges::any_of(pending, [](const auto& p) {
        return p.d2 && !p.chain.empty();
      })
          ? 8U
          : kVerifyBatchMaxRows;
  std::vector<std::pair<std::size_t, std::size_t>> groups;
  if (with_chunk) {
    // One pass: every verify chain plus the chunk, which rides last so the
    // chains keep their row offsets and the chunk's logit row is `offset`.
    groups.emplace_back(0, items.size());
  } else if (!items.empty()) {
    if (!any_speculative || items.size() <= 1) {
      groups.emplace_back(0, items.size());
    } else {
      std::size_t begin = 0;
      std::uint32_t rows = 0;
      for (std::size_t i = 0; i < items.size(); ++i) {
        const auto n = static_cast<std::uint32_t>(
            items[i].batch.tokens.size());
        if (i > begin && rows + n > verify_cap) {
          groups.emplace_back(begin, i);
          begin = i;
          rows = 0;
        }
        rows += n;
      }
      groups.emplace_back(begin, items.size());
    }
  }
  std::vector<bool> launched(requests.size(), false);
  for (const auto [begin, end] : groups) {
    std::vector<rocm::Executor::BatchItem> group;
    group.reserve(end - begin);
    for (std::size_t i = begin; i < end; ++i)
      group.push_back(items[i].batch);
    if (with_chunk)
      group.push_back({chunk_session->session_.get(), chunk, false});
    const auto forward_start = std::chrono::steady_clock::now();
    if (!exec.ForwardBatch(group, error_msg))
      return false;
    if (with_chunk && std::getenv("MBUFO_MIXED_LOG") != nullptr) {
      const auto now = std::chrono::steady_clock::now();
      std::uint32_t verify_rows = 0;
      for (std::size_t i = begin; i < end; ++i)
        verify_rows += static_cast<std::uint32_t>(items[i].batch.tokens.size());
      std::fprintf(
          stderr,
          "[mixed-mtp] decodes=%zu verify_rows=%u chunk=%zu draft_ms=%.1f "
          "forward_ms=%.1f\n",
          end - begin, verify_rows, chunk.size(),
          std::chrono::duration<double, std::milli>(forward_start - cycle_start)
              .count(),
          std::chrono::duration<double, std::milli>(now - forward_start)
              .count());
    }
    std::uint32_t offset = 0;
    for (std::size_t i = begin; i < end; ++i) {
      const auto& p = pending[items[i].request];
      const auto& r = requests[items[i].request];
      auto& session = *r.session;
      const auto row_offset = offset;
      offset += static_cast<std::uint32_t>(p.chain.size());
      launched[items[i].request] = true;
      if (!r.outcome->error.empty())
        continue;
      if (session.session_->Cancelled()) {
        r.outcome->error = "generation cancelled";
        continue;
      }
      float* logits = !p.speculative       ? session.logits_.data()
                      : p.gpu_verification ? nullptr
                                           : session.verify_logits_.data();
      try {
        r.outcome->completed =
            exec.SelectBatchLogits(row_offset,
                                   static_cast<std::uint32_t>(p.chain.size()),
                                   logits, &r.outcome->error) &&
            session.FinishDecode(r, p, &r.outcome->error);
      } catch (const std::exception& exception) {
        r.outcome->error = exception.what();
      }
    }
    if (with_chunk) {
      // Feed bookkeeping: last-row logits, the kept hidden rows the predictor
      // replays. ForwardBatch compacts a chunk longer than max_speculative to
      // its last row at `offset`; a shorter one keeps all its logit rows.
      const auto n = chunk.size();
      const auto logit_row =
          n > exec.max_speculative()
              ? offset
              : offset + static_cast<std::uint32_t>(n) - 1;
      try {
        if (chunk_session->session_->Cancelled()) {
          chunk_outcome->error = "generation cancelled";
        } else if (exec.SelectBatchLogits(logit_row, 1,
                                          chunk_session->logits_.data(),
                                          &chunk_outcome->error)) {
          chunk_session->hidden_base_ = static_cast<std::uint32_t>(
              chunk_session->tokens_.size() + n -
              std::min<std::size_t>(n, exec.max_speculative()));
          chunk_session->tokens_.insert(chunk_session->tokens_.end(),
                                        chunk.begin(), chunk.end());
          chunk_outcome->completed = true;
        }
      } catch (const std::exception& exception) {
        chunk_outcome->error = exception.what();
      }
    }
  }
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (launched[i])
      continue;
    const auto& r = requests[i];
    if (!r.outcome->error.empty())
      continue;
    if (r.session->session_->Cancelled()) {
      r.outcome->error = "generation cancelled";
      continue;
    }
    if (pending[i].chain.empty()) {
      r.outcome->completed = true;
      continue;
    }
  }
  const bool used_lookup = std::ranges::any_of(
      pending, [](const auto& p) { return p.lookup != 0 || p.grammar_forced != 0; });
  if (used_lookup || with_chunk)
    policy.SkipCycle();
  // A riding chunk's cost is not a decode cost: never train the controller.
  if (!used_lookup && !with_chunk && batch_drafts &&
      items.size() == requests.size() &&
      std::ranges::all_of(requests,
                          [](const auto& r) { return r.outcome->completed; })) {
    const auto ms = std::chrono::duration<float, std::milli>(
                        std::chrono::steady_clock::now() - cycle_start)
                        .count();
    policy.Observe(requests.size(), batch_context, *batch_drafts, ms);
  }
  return true;
}

/// Mixed prefill/decode step: decode requests run their ordinary MTP
/// dance while one prefill chunk rides the same ForwardBatch as a final
/// non-sampled item (no logits selection, no sampler, no drafts for it).
/// The scheduler guarantees the chunk holds no snapshot boundary or
/// checkpoint; anything else falls back to legacy Prefill. The chunk
/// session must be distinct from every decode session.
bool Session::MixedBatchImpl(std::span<const DecodeRequest> requests,
                             Session* chunk_session,
                             std::span<const std::int32_t> chunk,
                             std::string* error_msg) {
  auto fail = [&](const char* what) {
    if (error_msg != nullptr)
      *error_msg = what;
    return false;
  };
  if (requests.empty() || chunk_session == nullptr || chunk.empty())
    return fail("mixed batch needs decode requests and a chunk");
  auto* model = requests.front().session->model_.get();
  auto& exec = *model->executor_;
  for (const auto& r : requests) {
    if (r.session == chunk_session || r.session->model_.get() != model)
      return fail("mixed batch sessions must be distinct and share a model");
  }
  if (chunk_session->model_.get() != model)
    return fail("mixed batch sessions must be distinct and share a model");
  std::optional<std::uint32_t> batch_drafts;
  std::uint32_t batch_context = 0;
  auto& policy = model->batch_policy_;
  if (std::ranges::all_of(
          requests, [](const auto& r) { return r.session->MtpEnabled(); }) &&
      std::ranges::none_of(requests, [](const auto& request) {
        return request.sampler->config().uses_random_sampling();
      })) {
    std::array<MtpBatchController::Row, 16> rows{};
    for (std::size_t i = 0; i < requests.size(); ++i) {
      const auto& r = requests[i];
      const auto cap = std::min<std::size_t>(
          r.max_tokens, r.session->ContextSize() - r.session->Position());
      rows[i] = {&r.session->draft_length_,
                 static_cast<std::uint32_t>(
                     std::min<std::size_t>(cap, exec.max_speculative())) -
                     (cap != 0)};
      batch_context = std::max(batch_context, r.session->Position());
    }
    policy.SetProfile(requests.front().session->model_->MtpProfile());
    batch_drafts =
        policy.Choose(std::span(rows).first(requests.size()), batch_context);
  }
  const auto cycle_start = std::chrono::steady_clock::now();
  std::vector<PendingDecode> pending(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    try {
      if (!r.session->PrepareDecode(r, &pending[i], &r.outcome->error, true,
                                    batch_drafts))
        pending[i] = {};
    } catch (const std::exception& exception) {
      r.outcome->error = exception.what();
      pending[i] = {};
    }
  }
  std::vector<AdvanceRequest> catchup;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (!pending[i].chain.empty())
      catchup.push_back({requests[i].session, pending[i].chain.front()});
  }
  if (!DraftCatchUpBatch(catchup, error_msg))
    return false;
  // Each round shares predictor projections across ready sessions.
  // Attention state, proposal distributions and RNG streams stay private.
  for (;;) {
    std::vector<rocm::Executor::MtpHeadItem> heads;
    std::vector<rocm::Executor::MtpBatchItem> bodies;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& p = pending[i];
      if (!requests[i].session->session_->Cancelled() && p.speculative &&
          p.chain.size() < p.width) {
        heads.push_back({requests[i].session->session_.get(),
                         {.token = p.sampled ? nullptr : &p.draft,
                          .candidates = p.sampled ? &p.candidates : nullptr,
                          .draft_subset = p.draft_subset}});
      }
    }
    if (heads.empty())
      break;
    if (!exec.MtpHeads(heads, error_msg))
      return false;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& p = pending[i];
      if (requests[i].session->session_->Cancelled() || !p.speculative ||
          p.chain.size() >= p.width)
        continue;
      AppendDraft(p);
      if (const float gate = Model::MtpConfidenceGate(); gate > 0.0F) {
        const float confidence =
            p.sampled
                ? (p.proposals.empty() ? 1.0F : p.proposals.back().probability)
                : DraftConfidence(p.candidates);
        if (confidence < gate) {
          p.width = p.chain.size();
          continue;
        }
      }
      if (p.chain.size() < p.width)
        bodies.push_back({requests[i].session->session_.get(),
                          std::span<const std::int32_t>(&p.draft, 1), -1});
    }
    if (!bodies.empty() && !exec.MtpForwardBatch(bodies, error_msg))
      return false;
  }
  std::vector<rocm::Executor::BatchItem> items;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    if (!r.session->session_->Cancelled() && !pending[i].chain.empty()) {
      items.push_back({r.session->session_.get(), pending[i].chain,
                       pending[i].speculative});
    }
  }
  // The chunk rides last: decode row offsets below are unaffected, and its
  // rows get no logits selection or sampling.
  if (!chunk_session->session_->Cancelled() && !chunk.empty()) {
    items.push_back(
        {chunk_session->session_.get(), chunk, /*speculative=*/false});
  }
  if (!requests.empty() && requests.front().session->D2Enabled())
    exec.ClearDflashFeatures(false);
  if (!items.empty() && !exec.ForwardBatch(items, error_msg))
    return false;
  std::uint32_t offset = 0;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& p = pending[i];
    const auto& r = requests[i];
    auto& session = *r.session;
    const bool included =
        std::any_of(items.begin(), items.end(), [&](const auto& item) {
          return item.session == session.session_.get();
        });
    const auto row_offset = offset;
    p.batch_offset = row_offset;
    if (included)
      offset += static_cast<std::uint32_t>(p.chain.size());
    if (!r.outcome->error.empty())
      continue;
    if (session.session_->Cancelled()) {
      r.outcome->error = "generation cancelled";
      continue;
    }
    if (p.chain.empty()) {
      r.outcome->completed = true;
      continue;
    }
    float* logits = !p.speculative       ? session.logits_.data()
                    : p.gpu_verification ? nullptr
                                         : session.verify_logits_.data();
    try {
      r.outcome->completed =
          exec.SelectBatchLogits(row_offset,
                                 static_cast<std::uint32_t>(p.chain.size()),
                                 logits, &r.outcome->error) &&
          session.FinishDecode(r, p, &r.outcome->error);
    } catch (const std::exception& exception) {
      r.outcome->error = exception.what();
    }
  }
  // Chunk post: mirror the prefill frontier bookkeeping (no checkpoint or
  // capture inside a mixed chunk by scheduler contract).
  if (!chunk_session->session_->Cancelled() && !chunk.empty()) {
    chunk_session->hidden_base_ = static_cast<std::uint32_t>(
        chunk_session->tokens_.size() + chunk.size() -
        std::min<std::size_t>(chunk.size(), exec.max_speculative()));
    chunk_session->tokens_.insert(chunk_session->tokens_.end(), chunk.begin(),
                                  chunk.end());
  }
  if (batch_drafts && items.size() == requests.size() + 1 &&
      std::ranges::all_of(requests,
                          [](const auto& r) { return r.outcome->completed; })) {
    const auto ms = std::chrono::duration<float, std::milli>(
                        std::chrono::steady_clock::now() - cycle_start)
                        .count();
    policy.Observe(requests.size(), batch_context, *batch_drafts, ms);
  }
  return true;
}

bool Session::EvaluateBatchImpl(std::span<const AdvanceRequest> requests,
                                std::string* error_msg) {
  if (requests.size() == 1) {
    const auto& r = requests.front();
    r.outcome->completed = r.session->Evaluate(r.token, &r.outcome->error);
    return r.outcome->completed;
  }
  auto& exec = *requests.front().session->model_->executor_;
  if (!DraftCatchUpBatch(requests, error_msg))
    return false;
  std::vector<rocm::Executor::BatchItem> items;
  for (const auto& r : requests) {
    items.push_back({r.session->session_.get(), {&r.token, 1}, false});
  }
  if (!exec.ForwardBatch(items, error_msg)) {
    return false;
  }
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& session = *requests[i].session;
    auto& outcome = *requests[i].outcome;
    if (session.session_->Cancelled()) {
      outcome.error = "generation cancelled";
      continue;
    }
    try {
      if (!exec.SelectBatchLogits(i, 1, session.logits_.data(), &outcome.error))
        continue;
      session.D2Commit(false, session.tokens_.size(), 1,
                       static_cast<std::uint32_t>(i));
      session.hidden_base_ = static_cast<std::uint32_t>(session.tokens_.size());
      session.tokens_.push_back(requests[i].token);
      outcome.completed = true;
    } catch (const std::exception& exception) {
      outcome.error = exception.what();
    }
  }
  return true;
}

/// Plain advances plus one prefill chunk in a single ForwardBatch (the
/// P2 engine entry for scheduler merging). The chunk rides last as a
/// non-sampled item: no logits selection, no sampler. Assembles three proven
/// pieces: Feed's frontier catch-up (DraftCatchUp with chunk[0]) for the chunk
/// session, EvaluateBatchImpl's advance handling, and Feed's token/hidden
/// bookkeeping. The executor-side MTP predictor tail (ForwardBatch) feeds the
/// chunk's predictor KV; without it a later MTP decode would trip the
/// frontier check, so callers must not bypass ForwardBatch for the chunk.
/// Failure falls back per-peer: advances via Evaluate, chunk via full-prefix
/// Sync. The chunk must hold no snapshot/checkpoint boundary.
bool Session::EvaluateBatchWithChunk(std::span<const AdvanceRequest> advances,
                                     Session* chunk_session,
                                     std::span<const std::int32_t> chunk,
                                     std::string* error_msg) {
  auto fail = [&](const char* what) {
    if (error_msg != nullptr)
      *error_msg = what;
    return false;
  };
  if (advances.empty() || chunk_session == nullptr || chunk.empty())
    return fail("mixed batch needs advances and a chunk");
  auto* model = advances.front().session->model_.get();
  if (chunk_session->model_.get() != model)
    return fail("mixed batch sessions must be distinct and share a model");
  std::vector<std::uint64_t> epochs(advances.size() + 1, 0);
  for (std::size_t i = 0; i < advances.size(); ++i) {
    const auto& r = advances[i];
    if (r.session == chunk_session || r.session == nullptr ||
        r.session->model_.get() != model || r.outcome == nullptr)
      return fail("mixed batch sessions must be distinct and share a model");
    epochs[i] = r.session->session_->MutationEpoch();
    bool valid = r.session->valid_ && r.token >= 0 &&
                 static_cast<std::uint32_t>(r.token) < model->VocabSize() &&
                 r.session->Position() < r.session->ContextSize();
    for (std::size_t j = 0; j < advances.size(); ++j)
      valid = valid && (i == j || r.session != advances[j].session);
    if (!valid)
      return fail("invalid or non-independent batch request");
    try {
      if (r.session->continuation_hooks_)
        r.session->continuation_hooks_->BeforeExecution();
    } catch (const std::exception& exception) {
      return fail(exception.what());
    }
    if (!r.session->session_->CheckCancellation(error_msg))
      return false;
  }
  epochs.back() = chunk_session->session_->MutationEpoch();
  if (!chunk_session->valid_)
    return fail("invalid or non-independent batch request");
  try {
    if (chunk_session->continuation_hooks_)
      chunk_session->continuation_hooks_->BeforeExecution();
  } catch (const std::exception& exception) {
    return fail(exception.what());
  }
  if (!chunk_session->session_->CheckCancellation(error_msg))
    return false;
  auto& exec = *model->executor_;
  // Feed protocol: consume a pending predictor frontier with the chunk's
  // first token before appending (no-op when already caught up).
  if (chunk_session->MtpEnabled() && !chunk_session->tokens_.empty() &&
      !chunk_session->DraftCatchUp(chunk.front(), false, error_msg))
    return false;
  if (!DraftCatchUpBatch(advances, error_msg))
    return false;
  std::vector<rocm::Executor::BatchItem> items;
  for (const auto& r : advances) {
    items.push_back({r.session->session_.get(), {&r.token, 1}, false});
  }
  items.push_back({chunk_session->session_.get(), chunk, false});
  std::string shared_error;
  if (!exec.ForwardBatch(items, &shared_error)) {
    // Mirror RunIsolatedBatch: peers the batch did not touch (epoch
    // unchanged: validation/allocation failure) retry independently; peers it
    // partially mutated are poisoned, never retried in place.
    bool ok = true;
    for (std::size_t i = 0; i < advances.size(); ++i) {
      const auto& r = advances[i];
      auto& outcome = *r.outcome;
      if (r.session->session_->MutationEpoch() == epochs[i]) {
        r.session->valid_ = true;
        try {
          outcome.completed = r.session->Evaluate(r.token, &outcome.error);
        } catch (const std::exception& exception) {
          outcome.error = exception.what();
        }
      } else {
        r.session->valid_ = false;
        outcome.error =
            shared_error.empty() ? "batch execution failed" : shared_error;
      }
      if (!outcome.completed) {
        if (outcome.error.empty())
          outcome.error = "batch request failed";
        ok = false;
      }
    }
    if (chunk_session->session_->MutationEpoch() == epochs.back()) {
      chunk_session->valid_ = true;
      std::vector<std::int32_t> full(chunk_session->tokens_.begin(),
                                     chunk_session->tokens_.end());
      full.insert(full.end(), chunk.begin(), chunk.end());
      if (!chunk_session->Sync(full, error_msg))
        ok = false;
    } else {
      chunk_session->valid_ = false;
      if (ok)
        AssignError(error_msg, shared_error.empty() ? "batch execution failed"
                                                    : shared_error);
      ok = false;
    }
    if (!ok && error_msg != nullptr && error_msg->empty())
      AssignError(error_msg, shared_error.empty() ? "batch execution failed"
                                                  : shared_error);
    return ok;
  }
  for (std::size_t i = 0; i < advances.size(); ++i) {
    auto& session = *advances[i].session;
    auto& outcome = *advances[i].outcome;
    if (session.session_->Cancelled()) {
      outcome.error = "generation cancelled";
      continue;
    }
    try {
      if (!exec.SelectBatchLogits(i, 1, session.logits_.data(), &outcome.error))
        continue;
      session.hidden_base_ = static_cast<std::uint32_t>(session.tokens_.size());
      session.tokens_.push_back(advances[i].token);
      outcome.completed = true;
    } catch (const std::exception& exception) {
      outcome.error = exception.what();
    }
  }
  // Chunk bookkeeping mirrors Feed without capture: keep the tail hidden rows
  // the predictor may replay, drop nothing else. No logits, no sampling.
  {
    const auto n = chunk.size();
    const auto kept = n;
    chunk_session->hidden_base_ = static_cast<std::uint32_t>(
        chunk_session->tokens_.size() + n -
        std::min<std::size_t>(kept, exec.max_speculative()));
    chunk_session->tokens_.insert(chunk_session->tokens_.end(), chunk.begin(),
                                  chunk.end());
  }
  return true;
}

}  // namespace mbufo::models::qwen38_flash_next
