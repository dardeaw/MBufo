// Qwen3-ASR audio tower on the NPU (npu_asr_encoder.hpp) against the same
// pipeline run on the host in fp32 (naive convolutions, exact Linears), with the
// real qwen3-asr-1.7b weights. Synthetic log-mel input (the point is numerics,
// not transcription). Skips (77) when the model is absent.
//
//   npu_asr_encoder_test [layers] [frames] [window_tokens]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <vector>

#include "src/core/compute/npu/npu_asr_encoder.hpp"

using namespace mbufo::core::npu;

static double Cos(const std::vector<float>& a, const std::vector<float>& b) {
  double ab = 0, aa = 0, bb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    ab += double(a[i]) * b[i];
    aa += double(a[i]) * a[i];
    bb += double(b[i]) * b[i];
  }
  return ab / (std::sqrt(aa * bb) + 1e-30);
}

int main(int argc, char** argv) {
  const char* kModel = "/mnt/nvme-data/mbufo-models/qwen3-asr-1.7b";
  if (!std::filesystem::exists(std::string(kModel) + "/config.json")) {
    std::printf("SKIP: %s missing\n", kModel);
    return 77;
  }
  const std::size_t layers = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 24;
  const std::size_t frames = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 250;
  const std::size_t window = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 0;

  std::vector<float> mel(NpuAsrEncoder::kMel * frames);
  for (std::size_t m = 0; m < NpuAsrEncoder::kMel; ++m)
    for (std::size_t t = 0; t < frames; ++t)
      mel[m * frames + t] =
          0.6F * std::sin(0.07F * float(m) + 0.11F * float(t)) +
          0.3F * std::cos(0.013F * float(m * t % 97)) - 0.2F;

  std::string err;
  NpuAsrEncoder::Config cfg;
  cfg.model_dir = kModel;
  cfg.layers = layers;
  cfg.window_tokens = window;

  // Host fp32 reference.
  NpuAsrEncoder ref;
  NpuAsrEncoder::Config rc = cfg;
  rc.reference = true;
  auto t0 = std::chrono::steady_clock::now();
  if (!ref.Init(rc, nullptr, &err)) {
    std::printf("FAIL: reference init: %s\n", err.c_str());
    return 1;
  }
  std::vector<float> ref_fe, ref_out;
  std::size_t ref_tokens = 0, ref_fe_tokens = 0;
  NpuAsrEncoder::Stats rs;
  if (!ref.EncodeFrontend(mel, frames, &ref_fe, &ref_fe_tokens, &rs, &err) ||
      !ref.Encode(mel, frames, &ref_out, &ref_tokens, &rs, &err)) {
    std::printf("FAIL: reference run: %s\n", err.c_str());
    return 1;
  }
  std::printf("reference: %zu tokens in %.1f s\n", ref_tokens,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                  .count());

  auto engine = graph::SharedQuantEngine(&err);
  if (engine == nullptr) {
    std::printf("FAIL: engine: %s\n", err.c_str());
    return 1;
  }
  int bad = 0;
  for (const bool dev : {true, false}) {
    NpuAsrEncoder enc;
    NpuAsrEncoder::Config c = cfg;
    c.device_linear = dev;
    t0 = std::chrono::steady_clock::now();
    if (!enc.Init(c, engine, &err)) {
      std::printf("FAIL: NPU init: %s\n", err.c_str());
      return 1;
    }
    const double init_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    std::vector<float> fe, out;
    std::size_t fe_tokens = 0, tokens = 0;
    NpuAsrEncoder::Stats st;
    if (!enc.EncodeFrontend(mel, frames, &fe, &fe_tokens, &st, &err)) {
      std::printf("FAIL: NPU frontend: %s\n", err.c_str());
      return 1;
    }
    for (int rep = 0; rep < 2; ++rep) {  // second run = warm
      if (!enc.Encode(mel, frames, &out, &tokens, &st, &err)) {
        std::printf("FAIL: NPU encode: %s\n", err.c_str());
        return 1;
      }
    }
    const double cf = Cos(fe, ref_fe), co = Cos(out, ref_out);
    std::printf(
        "%s: init %.1f s, tokens %zu, frontend %.1f ms, layers %.1f ms, total "
        "%.1f ms (npu %.1f), cos frontend %.5f final %.5f\n",
        dev ? "device-linear" : "q8-linear", init_s, tokens, st.frontend_ms,
        st.layers_ms, st.total_ms, st.npu_ms, cf, co);
    if (tokens != ref_tokens || fe_tokens != ref_fe_tokens || cf < 0.998 ||
        co < (layers >= 24 ? 0.97 : 0.99)) {
      std::printf("FAIL: accuracy / token count (ref %zu tokens)\n", ref_tokens);
      bad = 1;
    }
  }
  std::printf(bad ? "ASR_ENCODER_FAIL\n" : "ASR_ENCODER_OK\n");
  return bad;
}
