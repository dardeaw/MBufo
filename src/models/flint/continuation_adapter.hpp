#ifndef MBUFO_MODELS_FLINT_CONTINUATION_ADAPTER_HPP_
#define MBUFO_MODELS_FLINT_CONTINUATION_ADAPTER_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include <gufo/ext/adapter.hpp>
#include <gufo/ext/transfer_pool.hpp>

#include "src/models/flint/engine.hpp"

namespace mbufo::models::flint {

enum class ContinuationPart : std::uint8_t {
  kTokens,
  kKRows,
  kVRows,
  kLogits,
  kMetadata,
};

struct ContinuationComponent {
  cache::ComponentDescriptor descriptor;
  ContinuationPart part;
  std::uint32_t layer{0};
};

struct ContinuationBackingClass {
  std::size_t block_bytes{}, blocks{}, metadata_bytes{};
};

/// Component-cache adapter for Flint sessions across all 5 KV modes
/// (f16, q8, k8v4, k4v8, q4). Tokens and per-layer K/V rows are append rows;
/// frontier logits and metadata are private state.
class ContinuationAdapter final : public cache::Adapter {
 public:
  ContinuationAdapter(std::shared_ptr<Model> model, std::uint32_t context,
                      cache::Identity identity);
  ~ContinuationAdapter() override;

  [[nodiscard]] Session& GetSession(cache::Slot&);
  [[nodiscard]] std::vector<ContinuationBackingClass> BackingPlan(
      std::size_t ram_bytes) const;

  [[nodiscard]] cache::Capabilities GetCapabilities() const override;
  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override;
  [[nodiscard]] cache::Identity CompatibilityIdentity() const override;
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard&) override;
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot&) const override;
  [[nodiscard]] std::vector<cache::ComponentPosition>
  PrefillCheckpointPositions(const cache::Slot&,
                             cache::Rows boundary) const override;
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot&, cache::Rows first, cache::Rows end) const override;
  void BeginRestore(cache::Slot&,
                    std::span<const cache::ComponentPosition>) override;
  [[nodiscard]] cache::Completion CapturePrivate(const cache::Slot&,
                                                 cache::ComponentId,
                                                 std::span<std::byte>,
                                                 cache::Stream&) override;
  [[nodiscard]] cache::Completion CapturePrivatePiece(const cache::Slot&,
                                                      cache::ComponentId,
                                                      std::size_t,
                                                      std::span<std::byte>,
                                                      cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot&, cache::ComponentId,
                                              std::span<const std::byte>,
                                              cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivatePiece(cache::Slot&,
                                                   cache::ComponentId,
                                                   std::size_t,
                                                   std::span<const std::byte>,
                                                   cache::Stream&) override;
  [[nodiscard]] cache::Completion CopyRowsOut(const cache::Slot&,
                                              cache::ComponentId,
                                              cache::Rows first,
                                              cache::Rows end,
                                              std::span<std::byte>,
                                              cache::Stream&) override;
  [[nodiscard]] std::span<const std::byte> BorrowRowsView(const cache::Slot&,
                                                          cache::ComponentId,
                                                          cache::Rows,
                                                          cache::Rows)
      const override;
  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId,
                                             cache::Rows first, cache::Rows end,
                                             std::span<const std::byte>,
                                             cache::Stream&) override;
  [[nodiscard]] bool Validate(
      cache::Slot&, std::span<const cache::ComponentPosition>) override;
  [[nodiscard]] bool Invalidate(cache::Slot&) noexcept override;

 private:
  class State;
  [[nodiscard]] State& As(cache::Slot&) const;
  [[nodiscard]] const State& As(const cache::Slot&) const;
  [[nodiscard]] const ContinuationComponent& Component(
      cache::ComponentId) const;
  [[nodiscard]] std::vector<cache::ComponentPosition> PositionsAt(
      cache::Rows tokens) const;
  [[nodiscard]] void* RowData(const State&, const ContinuationComponent&) const;
  [[nodiscard]] cache::Completion Transfer(
      State&, bool load, cache::Stream&,
      const std::function<void(mbufo::hip::TransferStream&)>&);

  std::shared_ptr<Model> model_;
  std::uint32_t context_{0};
  std::vector<ContinuationComponent> components_;
  std::vector<cache::ComponentDescriptor> descriptors_;
  cache::Identity identity_;
};

}  // namespace mbufo::models::flint

#endif  // MBUFO_MODELS_FLINT_CONTINUATION_ADAPTER_HPP_
