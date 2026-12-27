// Registers the hy4_flash engine backend with MBufo's EngineRegistry.
#include "src/core/engine/engine_batch.hpp"
#include "src/models/hy4_flash/engine.hpp"

namespace mbufo::models::hy4_flash {

namespace {

const mbufo::core::engine::EngineRegistrar kHy4FlashRegistrar(
    mbufo::core::engine::EngineBackendInfo{
        .name = "hy4_flash",
        .description =
            "Tencent Hy4-Flash / Hy4.1-Flash (LatentMoE + Engram + MLA/SWA + DFly2)",
        .moe = true,
        .attention = true,
    },
    [](const mbufo::core::engine::EngineLoadRequest& request,
       std::string* /*error_msg*/)
        -> std::shared_ptr<mbufo::core::engine::EngineModel> {
      Hy4Config cfg;
      if (request.max_context > 0) cfg.default_context = request.max_context;
      if (request.kv_cache_quant == "f16") {
        cfg.kv_mode = KvMode::kF16;
      } else if (request.kv_cache_quant == "k8v4") {
        cfg.kv_mode = KvMode::kK8V4;
      } else {
        cfg.kv_mode = KvMode::kBlockedQ8;
      }
      return std::make_shared<Model>(cfg);
    });

}  // namespace

}  // namespace mbufo::models::hy4_flash
