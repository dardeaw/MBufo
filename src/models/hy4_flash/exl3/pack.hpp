// Read-only view of an EXL3 checkpoint directory: every `*.safetensors`
// file mapped, its tensors indexed by name, and the JSON configuration.
#ifndef HY4FLASH_EXL3_PACK_HPP_
#define HY4FLASH_EXL3_PACK_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mbufo::models::hy4_flash::exl3 {

enum class DType : std::uint8_t {
  kF16,
  kBF16,
  kF32,
  kI16,
  kI32,
  kI64,
  kU8,
  kF8E4M3
};

struct PackTensor {
  std::string name;
  DType dtype{DType::kF16};
  std::vector<std::uint64_t> shape;
  const void* data{nullptr};  ///< Mapped payload.
  std::uint64_t size_bytes{0};
  std::uint32_t file{0};         ///< Index into Pack::Regions().
  std::uint64_t file_offset{0};  ///< Payload offset inside that file.

  [[nodiscard]] std::uint64_t Elements() const noexcept {
    std::uint64_t n = 1;
    for (const auto d : shape)
      n *= d;
    return n;
  }
  /// Elements() times `element_bytes` into `*bytes`; false when the product
  /// overflows 64 bits. Pack::Open accepts only tensors whose product fits,
  /// so Elements() is exact for every tensor a Pack holds.
  [[nodiscard]] bool CheckedBytes(std::uint64_t element_bytes,
                                  std::uint64_t* bytes) const noexcept {
    std::uint64_t n = element_bytes;
    for (const auto d : shape) {
      if (__builtin_mul_overflow(n, d, &n))
        return false;
    }
    *bytes = n;
    return true;
  }
};

class Pack {
public:
  /// Maps the checkpoint under `directory`. Every safetensors file found
  /// there is indexed; `config.json` must exist.
  [[nodiscard]] static std::unique_ptr<Pack> Open(
      const std::filesystem::path& directory, std::string* error);

  [[nodiscard]] const PackTensor* Find(std::string_view name) const noexcept;
  [[nodiscard]] const json::Value& Config() const noexcept { return config_; }
  /// The `text_config` object, or the whole config when it has none.
  [[nodiscard]] const json::Value& TextConfig() const noexcept;
  [[nodiscard]] const std::filesystem::path& Directory() const noexcept {
    return directory_;
  }
  /// One region per safetensors file, in Regions() index order, with a
  /// borrowed handle the weight uploader reads with direct I/O.
  [[nodiscard]] std::span<const core::GgufMappedRegion> Regions() const {
    return regions_;
  }
  [[nodiscard]] std::size_t TensorCount() const noexcept {
    return tensors_.size();
  }
  /// sha256 over config.json, every safetensors header and the first and
  /// last 64 bytes of every tensor payload, in file and tensor order: the
  /// checkpoint's identity for cache keys. Re-quantizing any tensor under
  /// the same layout changes its ends, so the identity changes without the
  /// payload being read in full; a change confined to a tensor's interior
  /// bytes does not.
  [[nodiscard]] const std::string& Identity() const noexcept {
    return identity_;
  }
  /// Reads a whole text file next to the checkpoint ("" when missing).
  [[nodiscard]] std::string ReadText(std::string_view file) const;

private:
  Pack() = default;
  bool AddFile(const std::filesystem::path& path, std::string* error);

  std::filesystem::path directory_;
  json::Value config_;
  std::vector<platform::ReadOnlyMappedFile> files_;
  std::vector<core::GgufMappedRegion> regions_;
  std::vector<PackTensor> tensors_;
  std::unordered_map<std::string_view, std::size_t> index_;
  std::string identity_;
};

/// True when `directory` holds an EXL3 checkpoint of Hy4 Flash:
/// config.json with model_type hy_v4_flash and quant_method exl3.
[[nodiscard]] bool IsHy4FlashExl3Pack(const std::filesystem::path& directory);

/// The checkpoint's `quantization_config.bits` (4.05, ...), or 0.
[[nodiscard]] double PackBits(const std::filesystem::path& directory);

/// The text configuration's `max_position_embeddings`, or 0.
[[nodiscard]] std::uint32_t PackContextLength(
    const std::filesystem::path& directory);

}  // namespace mbufo::models::hy4_flash::exl3

#endif  // HY4FLASH_EXL3_PACK_HPP_
