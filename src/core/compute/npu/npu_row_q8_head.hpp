#pragma once
// Compatibility shim: the shared host LM-head implementation now lives in
// npu_host_lm_head.hpp (HostLmHead: per-row or group-wise int8, Argmax /
// Logits / TopK / EmbedRow). RowQ8Head remains as the alias existing
// callers (decoder tier cache, TTS, D3) were written against.

#include "src/core/compute/npu/npu_host_lm_head.hpp"

namespace mbufo::core::npu {
using RowQ8Head = HostLmHead;
}  // namespace mbufo::core::npu
