#include "vision_prompt.hpp"

#include <algorithm>
#include <cmath>
#include <gufo/ext/sha256.hpp>
#include <stdexcept>
#include <string>

#include "chat_template.hpp"
#include "image_resize.hpp"
#include "runtime/hy4_vision.hpp"

namespace mbufo::models::hy4_flash {
namespace {

// processor_config.json's pixel range; `detail: low` caps at 512².
constexpr std::uint64_t kMinPixels = 4096;
constexpr std::uint64_t kMaxPixels = 4194304;
constexpr std::uint64_t kLowDetailPixels = 512 * 512;

void HashU32(crypto::Sha256Hasher& hash, std::uint32_t value) {
  const std::array<std::uint8_t, 4> bytes{
      static_cast<std::uint8_t>(value), static_cast<std::uint8_t>(value >> 8),
      static_cast<std::uint8_t>(value >> 16),
      static_cast<std::uint8_t>(value >> 24)};
  hash.Update(bytes);
}

void HashText(crypto::Sha256Hasher& hash, std::string_view text) {
  hash.Update(
      {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()});
}

crypto::Sha256Hasher StartIdentity(std::string_view encoder_identity) {
  crypto::Sha256Hasher identity;
  // v2: an image enters as the SHA-256 of its pixels, not the pixels.
  HashText(identity, "hy4-image-bicubic-rgb8-f32-v2");
  HashText(identity, encoder_identity);
  return identity;
}

// Appends an image to the prompt's identity and to its images.
void AddImage(ImagePrompt& prompt, crypto::Sha256Hasher& identity,
              std::shared_ptr<const PreparedImage> image, ImageSpan span) {
  HashU32(identity, span.first);
  HashU32(identity, image->pixels.width);
  HashU32(identity, image->pixels.height);
  identity.Update(image->digest);
  prompt.images.push_back({std::move(image), span, identity.Digest()});
}

std::int32_t SingleToken(const Tokenizer& tokenizer,
                         std::string_view spelling) {
  const auto tokens = tokenizer.EncodeWithSpecials(spelling);
  if (tokens.size() != 1)
    throw std::logic_error("Hy4 vocabulary lacks " + std::string(spelling));
  return tokens.front();
}

}  // namespace

ImageSize SmartResize(std::uint32_t width, std::uint32_t height,
                      std::uint64_t min_pixels, std::uint64_t max_pixels) {
  constexpr double factor = VisionEncoder::kFactor;
  if (width == 0 || height == 0)
    throw std::invalid_argument("empty image");
  if (std::max(width, height) / std::min(width, height) > 200) {
    throw std::invalid_argument("image aspect ratio exceeds 200");
  }
  // Python's round: halves to even, as nearbyint in the default mode.
  double h = std::nearbyint(height / factor) * factor;
  double w = std::nearbyint(width / factor) * factor;
  if (h * w > static_cast<double>(max_pixels)) {
    const double beta = std::sqrt(static_cast<double>(height) * width /
                                  static_cast<double>(max_pixels));
    h = std::max(factor, std::floor(height / beta / factor) * factor);
    w = std::max(factor, std::floor(width / beta / factor) * factor);
  } else if (h * w < static_cast<double>(min_pixels)) {
    const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                  (static_cast<double>(height) * width));
    h = std::ceil(height * beta / factor) * factor;
    w = std::ceil(width * beta / factor) * factor;
  }
  return {static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h)};
}

core::Image PrepareImage(std::span<const std::uint8_t> bytes, bool low_detail) {
  const core::Image decoded = core::DecodeImage(bytes);
  const ImageSize size =
      SmartResize(decoded.width, decoded.height, kMinPixels,
                  low_detail ? kLowDetailPixels : kMaxPixels);
  return ResizeBicubic(decoded, size.width, size.height);
}

std::span<const std::uint8_t> ImagePrompt::IdentityForPrefix(
    std::size_t token_count) const {
  for (auto image = images.rbegin(); image != images.rend(); ++image) {
    if (image->span.first < token_count)
      return image->prefix_identity;
  }
  return {};
}

ImagePrompt PrepareImagePrompt(const Tokenizer& tokenizer,
                               const ext::ChatRequest& request,
                               std::string_view encoder_identity,
                               std::uint32_t max_context, ImageCache* cache) {
  std::vector<std::size_t> offsets;
  std::vector<ContentSpan> spans;
  std::size_t stable = 0;
  std::size_t shared = 0;
  const std::string text =
      RenderChat(request, &offsets, &spans, &stable, &shared);
  const std::int32_t start = SingleToken(tokenizer, Hy4Tokens::kImageStart);
  const std::int32_t pad = SingleToken(tokenizer, Hy4Tokens::kImagePad);
  const std::int32_t end = SingleToken(tokenizer, Hy4Tokens::kImageEnd);

  ImagePrompt prompt;
  bool counted = false;
  const auto append = [&](std::string_view piece) {
    const auto base = static_cast<std::size_t>(piece.data() - text.data());
    const auto tokens = tokenizer.EncodeWithSpecials(piece, spans, base);
    // The stable prefix ends in this piece after a special token.
    if (!counted && stable <= base + piece.size()) {
      prompt.stable_prefix_tokens =
          prompt.tokens.size() + tokenizer.TokensBefore(piece, stable - base,
                                                        tokens.size(), spans,
                                                        base);
      counted = true;
    }
    // The leading system turns precede every image, so the first piece holds
    // them.
    if (base == 0)
      prompt.shared_prefix_tokens =
          tokenizer.TokensBefore(piece, shared, tokens.size(), spans, base);
    if (tokens.size() > max_context - std::min<std::size_t>(
                                          max_context, prompt.tokens.size())) {
      throw std::length_error(
          "prompt exceeds the " + std::to_string(max_context) +
          "-token context; increase --context or shorten the conversation");
    }
    prompt.tokens.insert(prompt.tokens.end(), tokens.begin(), tokens.end());
  };
  prompt.encoder_identity = encoder_identity;
  auto identity = StartIdentity(encoder_identity);

  // Image parts in render order: messages in order, each by offset.
  std::vector<const ext::ChatMessage::ImagePart*> parts;
  for (const auto& message : request.messages) {
    std::vector<const ext::ChatMessage::ImagePart*> own;
    for (const auto& part : message.images)
      own.push_back(&part);
    std::ranges::stable_sort(own, {},
                             [](const auto* part) { return part->offset; });
    parts.insert(parts.end(), own.begin(), own.end());
  }
  if (parts.size() != offsets.size())
    throw std::logic_error("Hy4 image rendering lost a part");

  std::size_t cursor = 0;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    append(std::string_view(text).substr(cursor, offsets[i] - cursor));
    cursor = offsets[i];
    if (!parts[i]->bytes)
      throw std::invalid_argument("image part has no data");
    const bool low = false;  // MBufo ImagePart has no detail field; default to full detail.
    auto image = cache ? cache->Get(parts[i]->bytes, low)
                       : PrepareAndHash(*parts[i]->bytes, low);
    const core::Image& pixels = image->pixels;
    const ImageSpan span{static_cast<std::uint32_t>(prompt.tokens.size() + 1),
                         pixels.height / VisionEncoder::kFactor,
                         pixels.width / VisionEncoder::kFactor};
    if (std::size_t{span.Rows()} + 2 >
        max_context -
            std::min<std::size_t>(max_context, prompt.tokens.size())) {
      throw std::length_error("image tokens exceed the model context");
    }
    prompt.tokens.push_back(start);
    prompt.tokens.insert(prompt.tokens.end(), span.Rows(), pad);
    prompt.tokens.push_back(end);
    AddImage(prompt, identity, std::move(image), span);
  }
  append(std::string_view(text).substr(cursor));
  const auto digest = identity.Finish();
  prompt.cache_identity.assign(digest.begin(), digest.end());
  return prompt;
}

std::optional<ImagePrompt> Realign(const ImagePrompt& prompt,
                                   std::span<const std::int32_t> tokens,
                                   std::size_t common, std::size_t seam,
                                   std::size_t aligned_seam) {
  ImagePrompt out;
  out.tokens.assign(tokens.begin(), tokens.end());
  out.encoder_identity = prompt.encoder_identity;
  auto identity = StartIdentity(prompt.encoder_identity);
  const auto replaced = tokens.first(std::min(aligned_seam, tokens.size()));
  std::size_t from = common;  // where the next replaced image may begin
  for (const auto& image : prompt.images) {
    const std::size_t rows = image.span.Rows();
    const std::int32_t pad = prompt.tokens.at(image.span.first);
    std::size_t first = image.span.first;
    if (first >= seam) {
      first = first - seam + aligned_seam;
    } else if (first + rows > common) {
      if (first < common || first + rows > seam)
        return std::nullopt;
      // The next run of exactly the image's rows.
      const auto is_pad = [&](std::int32_t token) { return token == pad; };
      auto run = replaced.begin() +
                 static_cast<std::ptrdiff_t>(std::min(from, replaced.size()));
      auto end = run;
      do {
        run = std::find_if(end, replaced.end(), is_pad);
        end = std::find_if_not(run, replaced.end(), is_pad);
      } while (run != replaced.end() &&
               static_cast<std::size_t>(end - run) != rows);
      if (run == replaced.end())
        return std::nullopt;
      first = static_cast<std::size_t>(run - replaced.begin());
      from = first + rows;
    }
    if (first + rows > tokens.size() ||
        std::ranges::count(tokens.subspan(first, rows), pad) !=
            static_cast<std::ptrdiff_t>(rows))
      return std::nullopt;
    ImageSpan span = image.span;
    span.first = static_cast<std::uint32_t>(first);
    AddImage(out, identity, image.image, span);
  }
  const auto digest = identity.Finish();
  out.cache_identity.assign(digest.begin(), digest.end());
  return out;
}

}  // namespace mbufo::models::hy4_flash
