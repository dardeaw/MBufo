#ifndef HY4FLASH_VISION_PROMPT_HPP_
#define HY4FLASH_VISION_PROMPT_HPP_

// Chat prompts with images (docs/PLAN.md, decision 19): each image renders
// as `<｜hy_image▁start｜>`, one pad token per row and `<｜hy_image▁end｜>`.

#include <array>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/image.hpp>
#include "ext_compat.hpp"
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "image_cache.hpp"
#include "runtime/hy4_runtime.hpp"
#include "runtime/tokenizer.hpp"

namespace mbufo::models::hy4_flash {

/// HY V4 VL's smart resize: sides rounded to multiples of 32, scaled into
/// [min_pixels, max_pixels] keeping the aspect ratio.
struct ImageSize {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
};
[[nodiscard]] ImageSize SmartResize(std::uint32_t width, std::uint32_t height,
                                    std::uint64_t min_pixels,
                                    std::uint64_t max_pixels);

/// An image part's bytes decoded and resized as prompts do: SmartResize into
/// the processor's pixel range (512² at most with `low_detail`), bicubic.
/// Throws std::invalid_argument for unreadable images.
[[nodiscard]] core::Image PrepareImage(std::span<const std::uint8_t> bytes,
                                       bool low_detail);

struct ImagePrompt {
  struct Image {
    std::shared_ptr<const PreparedImage> image;
    ImageSpan span;
    /// Covers every image up to and including this one, with its placement,
    /// the preprocessing version and the encoder identity.
    std::array<std::uint8_t, 32> prefix_identity{};
  };
  std::vector<std::int32_t> tokens;
  std::vector<Image> images;
  /// Tokens a following user turn keeps (RenderChat's stable prefix).
  std::size_t stable_prefix_tokens = 0;
  /// Tokens of the leading system turns (RenderChat's shared prefix).
  std::size_t shared_prefix_tokens = 0;
  /// Identity of all images.
  std::vector<std::uint8_t> cache_identity;
  /// The encoder identity the image identities hash; Realign hashes it again.
  std::string encoder_identity;
  /// Identity of the images starting before `token_count`.
  [[nodiscard]] std::span<const std::uint8_t> IdentityForPrefix(
      std::size_t token_count) const;
};

/// Renders `request`, decodes and resizes its images (through `cache` when
/// given), and expands each into its rows. Throws std::invalid_argument for
/// unreadable images and std::length_error past `max_context`.
[[nodiscard]] ImagePrompt PrepareImagePrompt(const Tokenizer& tokenizer,
                                             const ext::ChatRequest& request,
                                             std::string_view encoder_identity,
                                             std::uint32_t max_context,
                                             ImageCache* cache = nullptr);

/// `prompt` for `tokens`, another tokenization of its text that keeps its
/// first `common` tokens and continues with its tokens from `seam` on at
/// `aligned_seam` (TextPromptContext::Realigned): images from `seam` on move
/// with it, images inside `[common, seam)` move in order to the pad runs
/// `tokens` holds there, and the identities follow as PrepareImagePrompt would
/// compute them. The caller moves the prefix token counts, which are zero
/// here. Empty when an image straddles `common` or `seam` or its run is not
/// found.
[[nodiscard]] std::optional<ImagePrompt> Realign(
    const ImagePrompt& prompt, std::span<const std::int32_t> tokens,
    std::size_t common, std::size_t seam, std::size_t aligned_seam);

}  // namespace mbufo::models::hy4_flash

#endif  // HY4FLASH_VISION_PROMPT_HPP_
