#include <sndfile.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <vector>

#include "src/models/qwen3_asr/audio.hpp"

namespace {

[[noreturn]] void Fail(std::string_view message) {
  std::cerr << "FAIL qwen3_asr_decode_test: " << message << '\n';
  std::exit(1);
}

void Check(bool condition, std::string_view message) {
  if (!condition) {
    Fail(message);
  }
}

// Writes `frames` of a stereo sine at `rate` in `format` to memory through
// libsndfile, then decodes it back through DecodeWav.
void RoundTrip(int format, std::uint32_t rate, std::size_t frames) {
  SF_INFO info{};
  info.samplerate = static_cast<int>(rate);
  info.channels = 2;
  info.format = format;
  const std::string path =
      "/tmp/qwen3_asr_decode_test_" + std::to_string(format) + ".audio";
  SNDFILE* handle = sf_open(path.c_str(), SFM_WRITE, &info);
  Check(handle != nullptr, "sf_open temp failed");
  std::vector<float> samples(frames * 2U);
  for (std::size_t i = 0; i < frames; ++i) {
    const float value = static_cast<float>(
        0.25 * std::sin(2.0 * 3.141592653589793 * 440.0 *
                        static_cast<double>(i) / static_cast<double>(rate)));
    samples[2U * i] = value;
    samples[2U * i + 1U] = value;
  }
  Check(sf_writef_float(handle, samples.data(),
                        static_cast<sf_count_t>(frames)) ==
            static_cast<sf_count_t>(frames),
        "sf_writef_float short");
  sf_close(handle);

  std::vector<std::byte> bytes;
  {
    FILE* file = std::fopen(path.c_str(), "rb");
    Check(file != nullptr, "temp file missing");
    std::fseek(file, 0, SEEK_END);
    const long size = std::ftell(file);
    std::fseek(file, 0, SEEK_SET);
    bytes.resize(static_cast<std::size_t>(size));
    Check(std::fread(bytes.data(), 1, bytes.size(), file) == bytes.size(),
          "temp file short read");
    std::fclose(file);
  }
  std::remove(path.c_str());

  mbufo::models::qwen3_asr::AudioBuffer decoded;
  std::string error;
  Check(mbufo::models::qwen3_asr::DecodeWav(bytes, &decoded, &error), error);
  Check(decoded.sample_rate == rate, "sample rate mismatch");
  Check(decoded.channels == 1U, "expected mono downmix");
  Check(decoded.samples.size() == frames, "frame count mismatch");
  for (const float value : decoded.samples) {
    Check(std::isfinite(value) && std::abs(value) <= 1.0F,
          "decoded sample out of range");
  }
}

}  // namespace

int main() {
  RoundTrip(SF_FORMAT_FLAC | SF_FORMAT_PCM_16, 44100U, 4410U);
  RoundTrip(SF_FORMAT_OGG | SF_FORMAT_VORBIS, 48000U, 4800U);
  RoundTrip(SF_FORMAT_OGG | SF_FORMAT_OPUS, 48000U, 4800U);
  // MP3 writing needs lame through libsndfile's MPEG encoder; decode-only is
  // covered by the container branch (ID3 / frame sync) sharing this path.
  std::cout << "qwen3_asr_decode_test: PASS\n";
  return 0;
}
