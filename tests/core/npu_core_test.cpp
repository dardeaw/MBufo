#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "src/core/compute/kv_cache/gqa_kv_cache.hpp"
#include "src/core/compute/npu/npu_admission.hpp"
#include "src/core/compute/npu/npu_device.hpp"
#include "src/core/compute/npu/npu_host_attention.hpp"
#include "src/core/compute/npu/npu_host_bf16.hpp"
#include "src/core/compute/npu/npu_host_lm_head.hpp"
#include "src/core/compute/npu/npu_host_q8_rows.hpp"
#include "src/core/compute/npu/npu_host_subsample.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_kernels.hpp"
#include "src/core/compute/npu/npu_kernels_attn.hpp"
#include "src/core/compute/npu/npu_pooling.hpp"
#include "src/core/compute/npu/npu_safetensors_bridge.hpp"
#include "src/core/compute/npu/npu_scheduler.hpp"
#include "src/core/fair_mutex.hpp"
#include "src/models/bge_m3/npu_embed.hpp"
#include "src/models/bge_reranker/npu_score.hpp"
#include "src/models/d3_decide/d3_config.hpp"
#include "src/models/embeddinggemma2/npu_embed.hpp"

namespace {

using namespace mbufo::core::npu;

bool Near(float a, float b, float eps = 1e-4f) {
  return std::fabs(a - b) <= eps;
}

void TestAvailableOpsAndValidators() {
  const auto ops = AvailableOps();
  assert(ops.size() == 11);

  auto find_op = [&](const char* name) -> const NpuOpInfo* {
    for (const auto& info : ops) {
      if (std::string(info.name) == name) return &info;
    }
    return nullptr;
  };

  assert(find_op("mm") != nullptr &&
         find_op("mm")->status == NpuOpStatus::kVerified);
  assert(find_op("rms_norm_eps") != nullptr &&
         find_op("rms_norm_eps")->status == NpuOpStatus::kVerified);
  assert(find_op("add_sized") != nullptr &&
         find_op("add_sized")->status == NpuOpStatus::kVerified);
  assert(find_op("softmax") != nullptr &&
         find_op("softmax")->status == NpuOpStatus::kVerified);
  assert(find_op("mha") != nullptr &&
         find_op("mha")->status == NpuOpStatus::kVerified);
  assert(find_op("datamovement.rope") != nullptr &&
         find_op("datamovement.rope")->status == NpuOpStatus::kVerified);
  assert(find_op("linalg.mha_softmax") != nullptr &&
         find_op("linalg.mha_softmax")->status == NpuOpStatus::kSdkOnly);
  assert(find_op("quant.q4nx_dequant") != nullptr &&
         find_op("quant.q4nx_dequant")->status == NpuOpStatus::kVerified);

  assert(ValidateGemm(32, 256, 64, NpuDType::kBf16).empty());
  assert(ValidateGemm(32, 256, 64, NpuDType::kBfp16Ebs8).empty());
  assert(!ValidateGemm(32, 250, 64, NpuDType::kBfp16Ebs8).empty());
  assert(ValidateVectorOp(NpuOp::kRmsNorm, 64).empty());
  assert(!ValidateVectorOp(NpuOp::kRmsNorm, 24).empty());
  assert(ValidateRope(256, true).empty());
  assert(ValidateRope(512, true).empty());
  assert(!ValidateRope(16, true).empty());
  assert(ValidateRope(16, false).empty());

  // Q4NX pack validation: 32K standard AND upgraded 64K tile!
  Q4nxPackLayout l32{};
  assert(ValidateQ4nxPack(32, 256, 32, 128, 8, 8, 65536, &l32).empty());
  assert(l32.input_bytes == 5120 && l32.output_bytes == 9216);

  Q4nxPackLayout l64{};
  assert(ValidateQ4nxPack(64, 256, 32, 128, 8, 8, 65536, &l64).empty());
  assert(l64.total_l1_bytes == 28672);
  assert(ValidateQ4nxPack(64, 512, 32, 128, 8, 8, 65536).empty());
  // Exceeds 64 KiB CoreTile L1 when both input & output live together:
  assert(!ValidateQ4nxPack(64, 1024, 32, 128, 8, 8, 65536).empty());
  assert(!ValidateQ4nxPack(64, 256, 32, 128, 4, 8).empty());
}

void TestAttentionGuardsAndRefs() {
  for (std::size_t li = 0; li < 24; ++li) {
    const bool expect = (li == 5 || li == 11 || li == 17 || li == 23);
    assert(EmbGemma2LayerIsFull(li) == expect);
  }

  AttnHardwareBudget lb{};
  assert(ValidateSlidingAttn(EmbGemma2LocalSpec(128), &lb).empty());
  assert(lb.gqa_ratio == 2 && lb.q_tiles == 4 && lb.kv_tiles == 2);
  assert(lb.qkt_l1_bytes <= kNpu2CoreTileL1Bytes);
  assert(ValidateSlidingAttn(EmbGemma2LocalSpec(512)).empty());

  AttnHardwareBudget fb{};
  assert(ValidateSlidingAttn(EmbGemma2FullSpec(128), &fb).empty());
  assert(fb.gqa_ratio == 4 && fb.k_subtiles == 8);
  assert(ValidateSlidingAttn(EmbGemma2FullSpec(512)).empty());

  // BD / Shim / GQA / L1 / DMA guards catch unsafe configurations:
  {
    auto bad = EmbGemma2LocalSpec(128);
    bad.shim_batch_limit = 8;
    assert(!ValidateSlidingAttn(bad).empty());
  }
  {
    auto bad = EmbGemma2LocalSpec(130);  // unaligned seq_len
    assert(!ValidateSlidingAttn(bad).empty());
  }
  {
    auto bad = EmbGemma2LocalSpec(128);
    bad.num_kv_heads = 3;  // invalid GQA ratio
    assert(!ValidateSlidingAttn(bad).empty());
  }
  {
    auto bad = EmbGemma2LocalSpec(128);
    bad.core_in_channels = 3;  // >2 CoreTile DMA in channels
    assert(!ValidateSlidingAttn(bad).empty());
  }
  {
    auto bad = EmbGemma2LocalSpec(128);
    bad.m_q_tile = 128;
    bad.k_tile = 128;  // L1 overflow + seq alignment
    assert(!ValidateSlidingAttn(bad).empty());
  }

  assert(!ValidatePrefillFv(256, false).empty());
  assert(ValidatePrefillFv(512, true).empty());

  // Reference math smoke checks
  std::vector<float> rms_out;
  RefRmsNormRows({3.0f, 4.0f, 3.0f, 4.0f}, 2, 2, 1e-6, rms_out);
  const float expected_rms = 3.0f / std::sqrt(12.5f + 1e-6f);
  assert(Near(rms_out[0], expected_rms));

  std::vector<float> sm_out;
  RefSoftmaxRows({1.0f, 2.0f, 3.0f, 4.0f}, 1, 4, sm_out);
  float sm_sum = 0.0f;
  for (float v : sm_out) sm_sum += v;
  assert(Near(sm_sum, 1.0f, 1e-5f));

  // Two-halves RoPE identity + 90 deg rotation check
  std::vector<float> rope_out;
  const std::vector<float> rx{1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> lut{0.0f, 1.0f, 0.0f, 1.0f};  // cos=0, sin=1
  RefRopeTwoHalves(rx, lut, 1, 4, rope_out);
  assert(Near(rope_out[0], -3.0f) && Near(rope_out[1], -4.0f) &&
         Near(rope_out[2], 1.0f) && Near(rope_out[3], 2.0f));

  // Bidirectional sliding-window masking changes output vs unmasked
  AttnLayerSpec swa;
  swa.seq_len = 4;
  swa.num_q_heads = 2;
  swa.num_kv_heads = 1;
  swa.head_dim = 4;
  swa.sliding_window = 1;
  swa.is_full = false;
  swa.qk_scale = 1.0f;
  std::vector<float> q(2 * 4 * 4, 1.0f);
  std::vector<float> k(1 * 4 * 4, 1.0f);
  std::vector<float> v(1 * 4 * 4, 0.0f);
  for (std::size_t t = 0; t < 4; ++t) {
    for (std::size_t d = 0; d < 4; ++d) v[t * 4 + d] = static_cast<float>(t);
  }
  std::vector<float> out_swa, out_full;
  RefBidirectionalGqaAttention(swa, q, k, v, out_swa);
  swa.is_full = true;
  RefBidirectionalGqaAttention(swa, q, k, v, out_full);
  // Row 0 in window=1 averages tokens {0,1} -> 0.5; full averages {0,1,2,3} -> 1.5
  assert(Near(out_swa[0], 0.5f) && Near(out_full[0], 1.5f));
}

void TestPoolingAndRouteSeams() {
  // CLS pooling + L2 normalize in bf16
  const std::vector<float> raw{3.0f, 4.0f, 99.0f, 99.0f};
  std::vector<std::uint16_t> raw_bf16(4);
  for (std::size_t i = 0; i < 4; ++i) raw_bf16[i] = FloatToBf16Rne(raw[i]);
  std::vector<float> cls_out;
  double pre_norm = 0.0;
  assert(NpuPoolAndNormalizeBf16(
      raw_bf16, 2, 2, mbufo::core::embedding::PoolingStrategy::kCls, cls_out,
      &pre_norm));
  assert(Near(static_cast<float>(pre_norm), 5.0f));
  assert(Near(cls_out[0], 0.6f) && Near(cls_out[1], 0.8f));

  // Mean pooling
  std::vector<float> mean_out;
  assert(NpuPoolAndNormalizeBf16(
      raw_bf16, 2, 2, mbufo::core::embedding::PoolingStrategy::kMean,
      mean_out));
  assert(Near(static_cast<float>(mbufo::core::embedding::VectorNorm(mean_out)),
              1.0f, 1e-5f));

  // EmbeddingGemma 2 post-process: RMSNorm -> Mean -> 512->768 proj -> L2
  const std::size_t S = 4, H = 512, O = 768;
  std::vector<std::uint16_t> h_bf16(S * H), nw_bf16(H), pw_bf16(O * H);
  for (std::size_t i = 0; i < h_bf16.size(); ++i) {
    h_bf16[i] = FloatToBf16Rne(static_cast<float>((i % 7) - 3) * 0.25f);
  }
  for (std::size_t i = 0; i < H; ++i) nw_bf16[i] = FloatToBf16Rne(1.0f);
  for (std::size_t i = 0; i < pw_bf16.size(); ++i) {
    pw_bf16[i] = FloatToBf16Rne(((i % 13) - 6) * 0.01f);
  }
  std::vector<float> eg_out;
  double eg_pre = 0.0;
  assert(NpuEmbGemma2PostProcessBf16(h_bf16, S, H, nw_bf16, 1e-6f, pw_bf16, O,
                                     eg_out, &eg_pre));
  assert(eg_out.size() == O && eg_pre > 0.0);
  assert(Near(static_cast<float>(mbufo::core::embedding::VectorNorm(eg_out)),
              1.0f, 1e-5f));

  // Route gating: safe kNone by default
  mbufo::npu::NpuLaneConfig cfg;
  assert(mbufo::models::bge_m3::npu::DecideNpuEmbed(cfg, 16) ==
         mbufo::models::bge_m3::npu::EmbedNpuRoute::kNone);
  assert(mbufo::models::embeddinggemma2::npu::DecideNpuEmbed(cfg, 128) ==
         mbufo::models::embeddinggemma2::npu::EmbedNpuRoute::kNone);
  cfg.embedding = true;
  assert(mbufo::models::bge_m3::npu::DecideNpuEmbed(cfg, 16, false, true) ==
         mbufo::models::bge_m3::npu::EmbedNpuRoute::kNone);
  assert(mbufo::models::bge_m3::npu::DecideNpuEmbed(cfg, 16, true, true) ==
         mbufo::models::bge_m3::npu::EmbedNpuRoute::kIron);
  assert(mbufo::models::embeddinggemma2::npu::DecideNpuEmbed(cfg, 128, true,
                                                            true) ==
         mbufo::models::embeddinggemma2::npu::EmbedNpuRoute::kIron);
  // The whole context window stays on the NPU.
  assert(mbufo::models::bge_m3::npu::DecideNpuEmbed(cfg, 8192, true, true) ==
         mbufo::models::bge_m3::npu::EmbedNpuRoute::kIron);
  assert(mbufo::models::bge_m3::npu::DecideNpuEmbed(cfg, 8193, true, true) ==
         mbufo::models::bge_m3::npu::EmbedNpuRoute::kNone);
  assert(mbufo::models::embeddinggemma2::npu::DecideNpuEmbed(cfg, 8192, true,
                                                             true) ==
         mbufo::models::embeddinggemma2::npu::EmbedNpuRoute::kIron);
}

void TestBfpAndSafetensorsBridge() {
  // Exact byte-for-byte parity vs aie.utils.bfp.encode(..., rounding="floor")
  const std::vector<float> v1{0.0f,  -0.0f,  1.0f,   -1.0f,
                              1e-8f, -1e-8f, 0.125f, -0.125f};
  const std::vector<std::uint8_t> g1{127, 0, 255, 64, 192, 0, 255, 8, 248};
  std::vector<std::uint8_t> enc1;
  assert(PackFloatToBfp16Ebs8(v1, enc1, false));
  assert(enc1 == g1);

  const std::vector<float> v2{-3.5f,   0.25f,  -0.001f, 100.0f,
                              -100.0f, 0.0f,   1e-20f,  -1e-20f};
  const std::vector<std::uint8_t> g2{133, 252, 0, 255, 100, 156, 0, 0, 255};
  std::vector<std::uint8_t> enc2;
  assert(PackFloatToBfp16Ebs8(v2, enc2, false));
  assert(enc2 == g2);

  std::vector<float> dec2;
  assert(UnpackBfp16Ebs8ToFloat(enc2, dec2));
  assert(Near(dec2[3], 100.0f, 1e-3f) && Near(dec2[4], -100.0f, 1e-3f));

  // Tiled transpose pack check
  const std::vector<std::uint16_t> mat{1, 2, 3, 4, 5, 6, 7, 8};  // 2x4 -> 4x2
  std::vector<std::uint16_t> packed;
  assert(PrepackBf16MatrixTiled(mat, 2, 4, 2, 2, true, packed));
  // Transposed 4x2 = [1,5, 2,6 | 3,7, 4,8]
  assert(packed == (std::vector<std::uint16_t>{1, 5, 2, 6, 3, 7, 4, 8}));

  // Live 1.49 GB EmbeddingGemma 2 safetensors integration check (if present on host)
  const std::string st_path =
      "/mnt/nvme-data/mbufo-models/embeddinggemma-2/model.safetensors";
  if (std::filesystem::exists(st_path)) {
    std::string err;
    auto idx = SafetensorsIndex::Open(st_path, &err);
    assert(idx.has_value());
    const auto plan = PlanEmbGemma2NpuShards(*idx, true, 64ull << 20);
    assert(plan.layer_count == 24);
    assert(plan.shards.size() == 3);
    assert(plan.host_only_bytes > (1024ull << 20));
    const auto* q0 =
        idx->Find("language_model.layers.0.self_attn.q_proj.weight");
    const auto* u5 = idx->Find("language_model.layers.5.mlp.up_proj.weight");
    assert(q0 != nullptr && u5 != nullptr);
    std::vector<std::uint8_t> chunk;
    assert(idx->ReadChunk(*q0, 0, 8192, chunk, &err));
    std::vector<std::uint16_t> u16(4096);
    std::memcpy(u16.data(), chunk.data(), 8192);
    std::vector<std::uint8_t> bfp_chunk;
    assert(PackBf16ToBfp16Ebs8(u16, bfp_chunk));
    assert(bfp_chunk.size() == 4608);
  }
}

void TestDeviceLockAndHrxSeam() {
  NpuDeviceLock dev;
  assert(dev.xclbins().Register("ffn", "/tmp/ffn.xclbin", nullptr));
  assert(dev.xclbins().Has("ffn"));
  assert(dev.xclbins().Resolve("ffn") == "/tmp/ffn.xclbin");

  mbufo::core::NpuAdmissionQueue queue;
  const auto t = queue.Submit("clientA", std::chrono::milliseconds{100});
  assert(t > 0);
  std::uint64_t ran_ticket = 0;
  assert(dev.PumpOnce(queue, [&](std::uint64_t id) { ran_ticket = id; }) == t);
  assert(ran_ticket == t);

#ifndef MBUFO_ENABLE_NPU
  std::string bind_err;
  assert(!HrxBind(&bind_err));
  assert(bind_err.find("kHrxUnbound") != std::string::npos);
#endif
}

void TestSharedAdmissionQueue() {
  using mbufo::core::AdmissionPolicy;
  using mbufo::core::AdmissionQueue;
  using mbufo::core::AdmissionRejectReason;

  AdmissionQueue<std::string> q(AdmissionPolicy{
      .max_pending = 4,
      .max_pending_per_client = 2,
      .request_timeout = std::chrono::milliseconds{0},
  });
  std::atomic<std::int64_t> gauge{0};
  q.SetQueuedDeltaCallback([&](std::int64_t delta) { gauge.fetch_add(delta); });

  const auto r1 = q.SubmitPayload("c1", "c1-a");
  const auto r2 = q.SubmitPayload("c1", "c1-b");
  const auto r3 = q.SubmitPayload("c1", "c1-c");
  assert(r1.ticket > 0 && r2.ticket > 0);
  assert(r3.ticket == 0 && r3.reject == AdmissionRejectReason::kClientQueueFull);

  const auto r4 = q.SubmitPayload("c2", "c2-a");
  const auto r5 = q.SubmitPayload("c3", "c3-a");
  const auto r6 = q.SubmitPayload("c4", "c4-a");
  assert(r4.ticket > 0 && r5.ticket > 0);
  assert(r6.ticket == 0 && r6.reject == AdmissionRejectReason::kQueueFull);
  assert(q.queued() == 4 && gauge.load() == 4);

  // Round-robin fairness across client buckets: c1-a, c2-a, c3-a, c1-b.
  std::vector<std::string> order;
  while (auto pop = q.AdmitNextPayload()) {
    assert(q.active() == 1);
    q.MarkRunning(pop->first);
    order.push_back(pop->second);
    q.Finish(pop->first);
    assert(q.active() == 0);
  }
  assert((order == std::vector<std::string>{"c1-a", "c2-a", "c3-a", "c1-b"}));
  assert(q.queued() == 0 && q.pending() == 0 && gauge.load() == 0);

  // Single-ticket Cancel + Wait, and CancelAll drain.
  const auto tc1 = q.SubmitPayload("c1", "x1");
  const auto tc2 = q.SubmitPayload("c2", "x2");
  assert(q.Cancel(tc1.ticket, false));
  const auto w1 = q.Wait(tc1.ticket);
  assert(!w1.admitted && w1.reason == AdmissionRejectReason::kCancelled);
  q.Finish(tc1.ticket);
  auto drained = q.CancelAll();
  assert(drained.size() == 1 && drained[0].first == tc2.ticket);
  assert(q.queued() == 0 && gauge.load() == 0);

  // Per-request timeout.
  const auto t_exp = q.SubmitWithTimeout("c1", "expire",
                                         std::chrono::milliseconds{15});
  assert(t_exp.ticket > 0);
  const auto w_exp = q.Wait(t_exp.ticket);
  assert(!w_exp.admitted && w_exp.reason == AdmissionRejectReason::kTimeout);
  q.Finish(t_exp.ticket);
  assert(q.queued() == 0 && gauge.load() == 0);

  // Sticky device-lost circuit breaker.
  q.SetDeviceLost();
  assert(q.device_lost());
  const auto r_lost = q.SubmitPayload("c1", "blocked");
  assert(r_lost.ticket == 0 && r_lost.reject == AdmissionRejectReason::kDeviceLost);
}

// Succeeds; with a lock given, checks that the batch runs with the device held.
class CountingJob final : public NpuBatchJob {
public:
  CountingJob(const void* group, std::size_t rows,
              NpuDeviceLock* device = nullptr,
              std::atomic<int>* batches = nullptr)
      : group_(group), rows_(rows), device_(device), batches_(batches) {}
  [[nodiscard]] const void* Group() const noexcept override { return group_; }
  [[nodiscard]] std::size_t Rows() const noexcept override { return rows_; }
  void RunBatch(std::span<NpuBatchJob* const> jobs) override {
    if (device_ != nullptr) {
      // From another thread: re-locking a timed_mutex on its owner is UB.
      std::thread probe([this] {
        NpuDeviceLock::Hold hold(device_, std::chrono::milliseconds{0});
        assert(!hold.holds());
      });
      probe.join();
    }
    if (batches_ != nullptr)
      batches_->fetch_add(1);
    for (NpuBatchJob* job : jobs) {
      assert(job->Group() == group_);
      job->result.ok = true;
    }
  }

private:
  const void* group_;
  std::size_t rows_;
  NpuDeviceLock* device_;
  std::atomic<int>* batches_;
};

void TestNpuSchedulerPumpAndCoalesce() {
  using mbufo::core::AdmissionRejectReason;

  // Disabled shortcut never spawns or accepts work.
  {
    NpuScheduler disabled_sched(mbufo::npu::NpuLaneConfig{});
    const auto res = disabled_sched.Submit(
        NpuWorkDesc{.lane = NpuWorkLane::kEmbedding, .seq_len = 8},
        std::make_shared<CountingJob>(nullptr, 1));
    assert(!res.ok && res.ticket_id == 0 && res.error == "npu-disabled");
    assert(disabled_sched.pending() == 0);
  }

  // Pump + external NpuDeviceLock contention + cancel/timeout + coalescing.
  {
    NpuDeviceLock dev_lock;
    mbufo::npu::NpuLaneConfig cfg;
    cfg.embedding = true;
    cfg.reranker = true;
    cfg.decide = true;
    mbufo::core::NpuAdmissionPolicy policy{
        .max_pending = 5,
        .max_pending_per_client = 3,
        .request_timeout = std::chrono::milliseconds{0},
    };
    NpuSchedulerOptions opts{
        .max_batch_jobs = 4,
        .max_batch_rows = 192,
        .lock_acquire_timeout = std::chrono::milliseconds{5},
        .idle_poll_interval = std::chrono::milliseconds{5},
    };
    std::atomic<int> batches{0};
    NpuScheduler sched(cfg, policy, &dev_lock, opts);
    const int model = 0, other_model = 0;
    const auto job = [&](const void* group, std::size_t rows) {
      return std::make_shared<CountingJob>(group, rows, &dev_lock, &batches);
    };

    // External holder blocks admission until released.
    NpuDeviceLock::Hold ext_hold(&dev_lock, std::chrono::milliseconds{50});
    assert(ext_hold.holds());

    auto e1 = sched.SubmitAsync(NpuWorkDesc{.lane = NpuWorkLane::kEmbedding,
                                            .seq_len = 64,
                                            .client = "emb_client"},
                                job(&model, 64));
    auto e2 = sched.SubmitAsync(NpuWorkDesc{.lane = NpuWorkLane::kEmbedding,
                                            .seq_len = 64,
                                            .client = "emb_client"},
                                job(&model, 64));
    auto e3 = sched.SubmitAsync(NpuWorkDesc{.lane = NpuWorkLane::kEmbedding,
                                            .seq_len = 64,
                                            .client = "emb_client"},
                                job(&model, 64));
    // Per-client cap check while blocked on device lock.
    auto e_over = sched.Submit(NpuWorkDesc{.lane = NpuWorkLane::kEmbedding,
                                           .seq_len = 64,
                                           .client = "emb_client"},
                               job(&model, 64));
    assert(!e_over.ok &&
           e_over.reject_reason == AdmissionRejectReason::kClientQueueFull);

    // Enqueue 1 cancel + 1 short timeout -> hits max_pending=5.
    auto h_cancel =
        sched.SubmitAsync(NpuWorkDesc{.lane = NpuWorkLane::kEmbedding,
                                      .seq_len = 64,
                                      .client = "cancel_client"},
                          job(&model, 64));
    auto h_timeout =
        sched.SubmitAsync(NpuWorkDesc{.lane = NpuWorkLane::kEmbedding,
                                      .seq_len = 64,
                                      .client = "timeout_client",
                                      .timeout = std::chrono::milliseconds{15}},
                          job(&model, 64));
    assert(e1.valid() && e2.valid() && e3.valid() && h_cancel.valid() &&
           h_timeout.valid());

    // Queue full (5 items pending).
    auto q_full = sched.Submit(NpuWorkDesc{.lane = NpuWorkLane::kReranker,
                                           .seq_len = 16,
                                           .client = "full_client"},
                               job(&model, 64));
    assert(!q_full.ok && q_full.reject_reason == AdmissionRejectReason::kQueueFull);

    // Pump should not admit while external lock is held.
    assert(sched.active() == 0);
    assert(h_cancel.Cancel());
    std::this_thread::sleep_for(std::chrono::milliseconds{35});
    const auto r_cancel = h_cancel.Wait();
    const auto r_timeout = h_timeout.Wait();
    assert(!r_cancel.ok && r_cancel.reject_reason == AdmissionRejectReason::kCancelled);
    assert(!r_timeout.ok && r_timeout.reject_reason == AdmissionRejectReason::kTimeout);

    // Different lane must NOT coalesce with kEmbedding items.
    auto rr = sched.SubmitAsync(NpuWorkDesc{.lane = NpuWorkLane::kReranker,
                                            .seq_len = 16,
                                            .client = "rerank_client"},
                                job(&other_model, 16));
    assert(rr.valid());

    // Release external device lock: pump admits 3-item coalesced batch + 1 rerank.
    ext_hold.Reset();
    const auto re1 = e1.Wait();
    const auto re2 = e2.Wait();
    const auto re3 = e3.Wait();
    const auto r_rr = rr.Wait();
    assert(re1.ok && re2.ok && re3.ok);
    assert(re1.coalesced_batch_size == 3 && re2.coalesced_batch_size == 3 &&
           re3.coalesced_batch_size == 3);
    assert(batches.load() == 2);
    assert(r_rr.ok && r_rr.coalesced_batch_size == 1);
    assert(sched.pending() == 0);
  }

  // Device-lost propagation breaks queued + new requests immediately.
  {
    NpuDeviceLock dev_lock;
    NpuDeviceLock::Hold ext_hold(&dev_lock, std::chrono::milliseconds{50});
    mbufo::npu::NpuLaneConfig dec_cfg;
    dec_cfg.decide = true;
    NpuScheduler sched(dec_cfg, {}, &dev_lock);
    auto h = sched.SubmitAsync(
        NpuWorkDesc{.lane = NpuWorkLane::kDecide, .seq_len = 1},
        std::make_shared<CountingJob>(nullptr, 1));
    assert(h.valid());
    sched.SetDeviceLost();
    assert(sched.device_lost());
    const auto res_wait = h.Wait();
    assert(!res_wait.ok && res_wait.reject_reason == AdmissionRejectReason::kDeviceLost);
    const auto res_after =
        sched.Submit(NpuWorkDesc{.lane = NpuWorkLane::kDecide, .seq_len = 1},
                     std::make_shared<CountingJob>(nullptr, 1));
    assert(!res_after.ok &&
           res_after.reject_reason == AdmissionRejectReason::kDeviceLost);
  }

  // Reranker + Decide seam checks.
  {
    mbufo::npu::NpuLaneConfig off_cfg;
    assert(mbufo::models::bge_reranker::npu::DecideNpuScore(off_cfg, 16, true,
                                                             true) ==
           mbufo::models::bge_reranker::npu::ScoreNpuRoute::kNone);
    mbufo::npu::NpuLaneConfig rr_cfg;
    rr_cfg.reranker = true;
    assert(mbufo::models::bge_reranker::npu::DecideNpuScore(rr_cfg, 0, true,
                                                             true) ==
           mbufo::models::bge_reranker::npu::ScoreNpuRoute::kNone);
    assert(mbufo::models::bge_reranker::npu::DecideNpuScore(rr_cfg, 2049, true,
                                                             true) ==
           mbufo::models::bge_reranker::npu::ScoreNpuRoute::kNone);
    assert(mbufo::models::bge_reranker::npu::DecideNpuScore(rr_cfg, 16, false,
                                                             true) ==
           mbufo::models::bge_reranker::npu::ScoreNpuRoute::kNone);
    assert(mbufo::models::bge_reranker::npu::DecideNpuScore(rr_cfg, 14, true,
                                                             true) ==
           mbufo::models::bge_reranker::npu::ScoreNpuRoute::kIron);

    mbufo::models::d3_decide::DecideRequest d3_req;
    mbufo::models::d3_decide::DecideQuestion d3_q;
    d3_q.type = "noul";
    d3_q.criteria = {{"false", "no"}, {"true", "yes"}};
    d3_req.questions["q1"] = std::move(d3_q);
    mbufo::npu::NpuLaneConfig d3_cfg;
    d3_cfg.decide = true;
    NpuScheduler sched(d3_cfg);
    const auto off_d3 =
        mbufo::models::d3_decide::RunDecideSync(sched, d3_req, false);
    assert(!off_d3.ok && off_d3.error == "npu-disabled-or-unready");
    const auto on_d3 = mbufo::models::d3_decide::RunDecideSync(
        sched, d3_req, true, []() {
          return NpuWorkResult{.ok = true, .error = "d3-ran"};
        });
    assert(on_d3.ok && on_d3.error == "d3-ran");
  }
}

// Host int8 rows against the float product, with K off the group size, one
// large activation and more than one row.
void TestHostQ8Rows() {
  if (!HostQ8Rows::Supported())
    return;
  // 15 rows go through the bf16 path, its first 7 through the one for few rows.
  constexpr std::size_t kN = 137, kK = 200, kM = 15, kStride = kN + 5;
  std::vector<float> w(kN * kK), x(kM * kK), y(kM * kStride, -7.0F);
  for (std::size_t i = 0; i < w.size(); ++i)
    w[i] = std::sin(static_cast<float>(i) * 0.37F);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = std::cos(static_cast<float>(i) * 0.11F);
  x[5] = 40.0F;
  HostQ8Rows q;
  q.Set(w.data(), kN, kK);
  q.Multiply(x.data(), kM, y.data(), kStride);
  std::vector<float> few(7 * kN);
  q.Multiply(x.data(), 7, few.data());
  for (std::size_t m = 0; m < kM; ++m) {
    for (std::size_t n = kN; n < kStride; ++n)
      assert(y[m * kStride + n] == -7.0F);
    for (std::size_t n = 0; n < kN; ++n) {
      float want = 0.0F, bound = 0.0F;
      for (std::size_t k = 0; k < kK; ++k) {
        want += x[m * kK + k] * w[n * kK + k];
        bound += std::fabs(x[m * kK + k]);
      }
      // Rounding moves a weight by at most half a step of 1/127, and bf16
      // moves both factors by at most 1/256.
      const float half_step = bound * 0.5F / 127.0F + 1e-3F;
      assert(Near(y[m * kStride + n], want, half_step + bound / 128.0F));
      if (m < 7)
        assert(Near(few[m * kN + n], want, half_step));
    }
  }
}

// Rows of a batch must come out exactly as they do alone: replies that are
// generated together may not depend on each other.
void TestRowsAreIndependent() {
  constexpr std::size_t kN = 700, kK = 192, kM = 4;
  std::vector<float> w(kN * kK), x(kM * kK);
  for (std::size_t i = 0; i < w.size(); ++i)
    w[i] = std::sin(static_cast<float>(i) * 0.37F);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = std::cos(static_cast<float>(i) * 0.11F);
  if (HostQ8Rows::Supported()) {
    HostQ8Rows q;
    q.Set(w.data(), kN, kK);
    for (std::size_t rows = 1; rows <= kM; ++rows) {
      std::vector<float> all(rows * kN), one(kN);
      q.Multiply(x.data(), rows, all.data());
      for (std::size_t m = 0; m < rows; ++m) {
        q.Multiply(x.data() + m * kK, 1, one.data());
        assert(std::equal(one.begin(), one.end(), all.data() + m * kN));
      }
    }
  }
  for (const std::size_t group : {std::size_t{0}, std::size_t{64}}) {
    HostLmHead head;
    assert(head.Build(w.data(), kN, kK, group));
    std::vector<std::uint32_t> top(kM);
    head.ArgmaxRows(x.data(), kM, top.data());
    for (std::size_t m = 0; m < kM; ++m)
      assert(top[m] == head.Argmax(x.data() + m * kK));
  }
}

// More callers than the pool has slots: every index runs exactly once and no
// region returns before its work is done.
void TestHostPoolCallers() {
  std::vector<std::thread> callers;
  for (int c = 0; c < 6; ++c)
    callers.emplace_back([c] {
      for (int r = 0; r < 2000; ++r) {
        const std::size_t n = 1 + std::size_t(r * 37 + c * 11) % 700;
        std::vector<int> v(n, 0);
        PoolFor(
            n,
            [&](std::size_t b, std::size_t e) {
              for (; b < e; ++b)
                v[b] += int(b) + c;
            },
            1 + std::size_t(r) % 9);
        for (std::size_t i = 0; i < n; ++i)
          assert(v[i] == int(i) + c);
      }
    });
  for (std::thread& t : callers)
    t.join();
}

// Q8 products against the same integer arithmetic written out, with widths and
// row counts that leave a rest in every loop.
void TestQ8Products() {
  for (const auto& [n, k] :
       {std::pair<std::size_t, std::size_t>{77, 200}, {130, 1024}, {6, 129}}) {
    constexpr std::size_t kM = 3;
    std::vector<float> w(n * k), x(kM * k), y(kM * n), one(n);
    for (std::size_t i = 0; i < w.size(); ++i)
      w[i] = std::sin(static_cast<float>(i) * 0.37F);
    for (std::size_t i = 0; i < x.size(); ++i)
      x[i] = std::cos(static_cast<float>(i) * 0.11F);
    HostQ8Mat q;
    q.Set(w, n, k);
    MatMulQ8(q, x.data(), kM, y.data());
    for (std::size_t m = 0; m < kM; ++m) {
      const float* row = x.data() + m * k;
      MatVecQ8(q, row, nullptr, one.data());
      float top = 0.0F;
      for (std::size_t i = 0; i < k; ++i)
        top = std::max(top, std::fabs(row[i]));
      for (std::size_t r = 0; r < n; ++r) {
        std::int64_t dot = 0;
        for (std::size_t i = 0; i < k; ++i)
          dot += std::lrintf(row[i] * (127.0F / top)) * q.w[r * k + i];
        const float want = float(dot) * q.scale[r] * (top / 127.0F);
        const float eps = std::fabs(want) * 1e-5F + 1e-5F;
#if defined(__x86_64__)
        const bool exact = __builtin_cpu_supports("avx512vnni");
#else
        const bool exact = false;
#endif
        // Without VNNI the activations stay floating point.
        const float loose = exact ? eps : float(k) * 0.005F;
        assert(Near(y[m * n + r], want, loose));
        assert(Near(one[r], want, loose));
      }
    }
  }
}

// Shared-exponent blocks: no value is off by more than half a mantissa step.
void TestBfp16Row() {
  constexpr std::size_t kN = 64, kStride = 18;
  std::vector<float> x(kN);
  for (std::size_t i = 0; i < kN; ++i)
    x[i] = std::sin(float(i) * 1.7F) * std::exp2(float(i / 8) * 3.0F - 12.0F);
  std::fill_n(x.begin() + 16, 8, 0.0F);
  std::vector<std::uint8_t> out(kN / 8 * kStride, 0xEE);
  PackBfp16Row(x.data(), out.data(), kStride, kN);
  for (std::size_t b = 0; b < kN / 8; ++b) {
    const std::uint8_t* block = out.data() + b * kStride;
    const float step = std::exp2(float(block[0]) - 133.0F);
    for (std::size_t i = 0; i < 8; ++i) {
      const float got = float(static_cast<std::int8_t>(block[1 + i])) * step;
      assert(Near(got, x[b * 8 + i], step * 1.01F));
    }
    for (std::size_t i = 9; i < kStride; ++i)
      assert(block[i] == 0xEE);
  }
}

// The fused subsampler against one plain loop per layer.
void TestConvSubsampler() {
  constexpr std::size_t kC = 20;  // one whole vector and a rest
  ConvSubsampler8x net;
  float seed = 0.0F;
  const auto fill = [&](std::vector<float>& v, std::size_t n) {
    v.resize(n);
    for (float& x : v)
      x = 0.2F * std::sin(seed += 1.3F);
  };
  for (auto& c : net.conv) {
    fill(c.w, 9 * kC);
    fill(c.b, kC);
  }
  for (auto& p : net.point) {
    fill(p.w, kC * kC);
    fill(p.b, kC);
  }
  const auto silu = [](float v) { return v / (1.0F + std::exp(-v)); };
  for (const auto& [frames, bins] :
       {std::pair<std::size_t, std::size_t>{61, 16}, {8, 128}, {33, 24}}) {
    std::vector<float> mel;
    fill(mel, bins * frames);
    std::size_t t = frames, f = bins;
    std::vector<float> x(t * f * kC);
    for (std::size_t i = 0; i < t; ++i)
      for (std::size_t q = 0; q < f; ++q)
        std::fill_n(x.begin() + std::ptrdiff_t((i * f + q) * kC), kC,
                    mel[q * frames + i]);
    for (std::size_t layer = 0; layer < 3; ++layer) {
      const std::size_t to = (t + 1) / 2, fo = (f + 1) / 2;
      std::vector<float> y(to * fo * kC);
      for (std::size_t i = 0; i < to * fo * kC; ++i) {
        const std::size_t c = i % kC, q = i / kC % fo, r = i / kC / fo;
        float s = net.conv[layer].b[c];
        for (std::size_t k = 0; k < 9; ++k) {
          const std::size_t a = 2 * r + k / 3, b = 2 * q + k % 3;
          if (a >= 1 && a <= t && b >= 1 && b <= f)
            s += x[((a - 1) * f + b - 1) * kC + c] *
                 net.conv[layer].w[k * kC + c];
        }
        y[i] = layer == 0 ? silu(s) : s;
      }
      if (layer > 0) {
        const auto& p = net.point[layer - 1];
        const std::vector<float> in = y;
        for (std::size_t i = 0; i < y.size(); ++i) {
          float s = p.b[i % kC];
          for (std::size_t k = 0; k < kC; ++k)
            s += in[i / kC * kC + k] * p.w[i % kC * kC + k];
          y[i] = silu(s);
        }
      }
      x = std::move(y);
      t = to;
      f = fo;
    }
    std::vector<float> out;
    std::size_t tokens = 0;
    net.Run(mel, frames, bins, &out, &tokens);
    assert(tokens == t && out.size() == x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
      assert(Near(out[i], x[i], 1e-4F));
  }
}

void TestKvCacheReserve() {
  mbufo::core::kv::GqaKvCache kv({2, 1, 4, 0});
  for (std::size_t pos = 0; pos < 300; ++pos) {
    kv.Reserve(pos + 1, 300);
    for (std::size_t l = 0; l < 2; ++l)
      kv.KMut(l)[pos * 4] = kv.VMut(l)[pos * 4 + 3] =
          static_cast<float>(1000 * l + pos);
    kv.SetFilled(pos + 1);
  }
  assert(kv.config().max_seq == 300);
  for (std::size_t l = 0; l < 2; ++l)
    for (std::size_t pos = 0; pos < 300; ++pos)
      assert(kv.K(l)[pos * 4] == static_cast<float>(1000 * l + pos) &&
             kv.V(l)[pos * 4 + 3] == static_cast<float>(1000 * l + pos));
}

// Windows of a grid with relative positions, and a head width that is no
// multiple of a vector, against the definition.
void TestHostAttentionGridBias() {
  constexpr std::size_t kRows = 3, kCols = 5, kWindows = 2, kH = 2, kD = 24;
  constexpr std::size_t kL = kRows * kCols, kT = kL * kWindows, kC = kH * kD;
  const auto wave = [](std::size_t n, float step) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i)
      v[i] = std::sin(static_cast<float>(i) * step);
    return v;
  };
  const auto q = wave(kT * kC, 0.71F), k = wave(kT * kC, 0.37F),
             v = wave(kT * kC, 0.13F), row = wave(kT * kH * kRows, 0.9F),
             col = wave(kT * kH * kCols, 0.6F);
  const HostAttentionSegment windows[] = {{0, kL, 0}, {kL, kT, 0}};
  const HostAttentionGridBias grid{row.data(), col.data(), kRows, kCols};
  HostAttentionParams p;
  p.n = kT;
  p.heads = p.kv_heads = kH;
  p.head_dim = kD;
  p.scale = 0.2F;
  p.segments = windows;
  p.grid = &grid;
  std::vector<float> got(kT * kC);
  HostAttention(q.data(), k.data(), v.data(), p, got.data());
  for (std::size_t i = 0; i < kT; ++i)
    for (std::size_t h = 0; h < kH; ++h) {
      const std::size_t first = i / kL * kL, at = i * kH + h;
      std::vector<double> score(kL);
      double sum = 0.0;
      for (std::size_t j = 0; j < kL; ++j) {
        double dot = 0.0;
        for (std::size_t d = 0; d < kD; ++d)
          dot +=
              double(q[i * kC + h * kD + d]) * k[(first + j) * kC + h * kD + d];
        score[j] = std::exp(dot * p.scale + row[at * kRows + j / kCols] +
                            col[at * kCols + j % kCols]);
        sum += score[j];
      }
      for (std::size_t d = 0; d < kD; ++d) {
        double want = 0.0;
        for (std::size_t j = 0; j < kL; ++j)
          want += score[j] / sum * v[(first + j) * kC + h * kD + d];
        assert(Near(got[i * kC + h * kD + d], static_cast<float>(want), 1e-4F));
      }
    }
}

// The owner that asks again goes behind the one that was waiting.
void TestFairMutex() {
  mbufo::core::FairMutex mu;
  std::vector<int> order;
  mu.lock();
  assert(!mu.Contended());
  std::thread other([&] {
    mu.lock();
    order.push_back(2);
    mu.unlock();
  });
  while (!mu.Contended())
    std::this_thread::yield();
  order.push_back(1);
  mu.LetOthers();
  order.push_back(3);
  mu.unlock();
  other.join();
  assert((order == std::vector<int>{1, 2, 3}));
}

}  // namespace

int main() {
  TestAvailableOpsAndValidators();
  TestAttentionGuardsAndRefs();
  TestPoolingAndRouteSeams();
  TestBfpAndSafetensorsBridge();
  TestHostQ8Rows();
  TestRowsAreIndependent();
  TestHostPoolCallers();
  TestQ8Products();
  TestBfp16Row();
  TestConvSubsampler();
  TestKvCacheReserve();
  TestHostAttentionGridBias();
  TestFairMutex();
  TestDeviceLockAndHrxSeam();
  TestSharedAdmissionQueue();
  TestNpuSchedulerPumpAndCoalesce();
  std::cout << "ALL_NPU_CORE_TESTS_PASS\n";
  return 0;
}
