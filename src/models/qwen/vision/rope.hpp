#ifndef MBUFO_MODELS_QWEN_VISION_ROPE_HPP_
#define MBUFO_MODELS_QWEN_VISION_ROPE_HPP_
// Forwarding shim: the type now lives in core (spec R1, layering).
// Kept so existing qwen/vision callers need no churn.

#include "src/core/compute/attention/rope_types.hpp"

namespace mbufo::models::qwen::vision {
using DeviceRope = ::mbufo::core::compute::attention::DeviceRope;
#if defined(__HIPCC__)
using ::mbufo::core::compute::attention::RopePosition;
#endif
}  // namespace mbufo::models::qwen::vision

#endif
