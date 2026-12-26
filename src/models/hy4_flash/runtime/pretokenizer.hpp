#ifndef HY4FLASH_RUNTIME_PRETOKENIZER_HPP_
#define HY4FLASH_RUNTIME_PRETOKENIZER_HPP_

// The pre-tokenizer Hy4 Flash shares with DeepSeek V4.1 Flash.

#include <string_view>
#include <vector>

namespace mbufo::models::hy4_flash {

/// The pieces of `text` that BPE encodes separately, in order; they view and
/// cover `text`.
[[nodiscard]] std::vector<std::string_view> PreTokenize(std::string_view text);

}  // namespace mbufo::models::hy4_flash

#endif  // HY4FLASH_RUNTIME_PRETOKENIZER_HPP_
