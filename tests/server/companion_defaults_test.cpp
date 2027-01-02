// Golden test for companion defaults: speculative draft (and vision) are chosen
// from files beside the model when the caller names none.

#include "src/cli/serve/companion_defaults.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

namespace {
int failures = 0;
void Expect(bool c, std::string_view m) {
  if (!c) {
    std::cerr << "FAIL: " << m << '\n';
    ++failures;
  }
}
void Touch(const std::filesystem::path& p) {
  std::filesystem::create_directories(p.parent_path());
  std::ofstream(p) << "x";
}
// A GGUF whose embedding and output head have the given tensor type.
void WriteTarget(const std::filesystem::path& p, std::uint32_t type,
                 std::uint64_t bytes) {
  std::filesystem::create_directories(p.parent_path());
  std::string b = "GGUF";
  const auto num = [&](auto v) {
    b.append(reinterpret_cast<const char*>(&v), sizeof v);
  };
  const auto str = [&](std::string_view s) {
    num(std::uint64_t{s.size()});
    b += s;
  };
  num(std::uint32_t{3});
  num(std::uint64_t{2});
  num(std::uint64_t{1});
  str("general.architecture");
  num(std::uint32_t{8});
  str("qwen4exp");
  std::uint64_t offset = 0;
  for (const char* name : {"token_embd.weight", "output.weight"}) {
    str(name);
    num(std::uint32_t{1});
    num(std::uint64_t{32});
    num(type);
    num(offset);
    offset += (bytes + 31) / 32 * 32;
  }
  b.resize((b.size() + 31) / 32 * 32);
  b.resize(b.size() + offset);
  std::ofstream(p, std::ios::binary) << b;
}
}  // namespace

int main() {
  using namespace mbufo::server;
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "mbufo_companion_defaults_test";
  fs::remove_all(root);
  Touch(root / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf");
  const fs::path model = root / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf";

  Expect(CompanionDefaultsFor("muse-glimmer", model).speculative.empty(),
         "no draft present -> speculative stays off");
  Expect(CompanionDefaultsFor("qwen", model).speculative.empty(),
         "unrelated architecture -> off");

  Touch(root / "draft" / "dflash-Q8_0.gguf");
  Touch(root / "draft" / "prakhar-Q2_K.gguf");
  auto d = CompanionDefaultsFor("muse-glimmer", model);
  Expect(d.speculative == "dflash2", "dflash draft beside model -> dflash2");
  Expect(fs::path(d.draft_model_path).filename() == "dflash-Q8_0.gguf",
         "only dflash-* drafts are candidates (prakhar-* is not)");

  Touch(root / "draft" / "dflash-Q4_K_M.gguf");
  d = CompanionDefaultsFor("muse-glimmer", model);
  Expect(fs::path(d.draft_model_path).filename() == "dflash-Q4_K_M.gguf",
         "Q4_K_M draft preferred when present");

  Expect(CompanionDefaultsFor("muse-glimmer", model).vision_model_path.empty(),
         "glimmer without an mmproj file -> no vision");
  Touch(root / "mmproj-Muse-Q8_0.gguf");
  d = CompanionDefaultsFor("muse-glimmer", model);
  Expect(fs::path(d.vision_model_path).filename() == "mmproj-Muse-Q8_0.gguf",
         "glimmer mmproj beside the model");

  // Mistral 5 Nano: model in a quant subfolder, MTP head one level up.
  Touch(root / "nemo" / "q4kxl" / "NemoChonk-UD-Q4_K_XL-00001-of-00002.gguf");
  const fs::path nemo = root / "nemo" / "q4kxl" / "NemoChonk-UD-Q4_K_XL-00001-of-00002.gguf";
  Expect(CompanionDefaultsFor("nemochonk", nemo).speculative.empty(),
         "nemochonk without an MTP file -> off");
  Touch(root / "nemo" / "mtp-NemoChonk-Q8_0.gguf");
  d = CompanionDefaultsFor("nemochonk", nemo);
  Expect(d.speculative == "mtp", "mtp-*.gguf one level up -> mtp");
  Expect(fs::path(d.draft_model_path).filename() == "mtp-NemoChonk-Q8_0.gguf",
         "nemochonk draft is the mtp file");

  Expect(CompanionDefaultsFor("nemochonk", nemo).vision_model_path.empty(),
         "nemochonk without an mmproj file -> no vision");
  Touch(root / "nemo" / "mmproj-F16.gguf");
  Touch(root / "nemo" / "mmproj-BF16.gguf");
  d = CompanionDefaultsFor("nemochonk", nemo);
  Expect(fs::path(d.vision_model_path).filename() == "mmproj-BF16.gguf",
         "nemochonk mmproj one level up, BF16 preferred");

  // Gemma 4: mmproj beside the model, MTP draft in an MTP/ subdir.
  Touch(root / "gemma" / "gemma-4-12b-it-Q4_K_M.gguf");
  const fs::path gemma = root / "gemma" / "gemma-4-12b-it-Q4_K_M.gguf";
  Expect(CompanionDefaultsFor("gemma4", gemma).speculative.empty(),
         "gemma4 without an MTP file -> off");
  Expect(CompanionDefaultsFor("gemma4", gemma).vision_model_path.empty(),
         "gemma4 without an mmproj file -> no vision");
  Touch(root / "gemma" / "mmproj-F16.gguf");
  Touch(root / "gemma" / "MTP" / "mtp-gemma-4-12b-it.gguf");
  d = CompanionDefaultsFor("gemma4", gemma);
  Expect(d.speculative == "mtp", "gemma4 MTP/ subdir draft -> mtp");
  Expect(fs::path(d.draft_model_path).filename() == "mtp-gemma-4-12b-it.gguf",
         "gemma4 draft is the MTP file");
  Expect(fs::path(d.vision_model_path).filename() == "mmproj-F16.gguf",
         "gemma4 mmproj beside the model (vision+audio)");

  // Qwen4 family: MTP/ beside the model; Swift uses the base model's draft.
  const fs::path q4 = root / "qwen4-35b-a3b" / "Qwen4-35B-A3B-Q8_0.gguf";
  const fs::path swift =
      root / "swift-qwen4-35b-a3b" / "Swift-Qwen4-35B-A3B-Q8_0.gguf";
  Touch(q4);
  Touch(swift);
  Expect(CompanionDefaultsFor("qwen4exp", swift).speculative.empty(),
         "swift without the base draft -> off");
  Touch(root / "qwen4-35b-a3b" / "DFlash2" / "Qwen4-DFlash2-Q4_K_M.gguf");
  Touch(root / "qwen4-35b-a3b" / "MTP" / "mtp-Qwen4-35B-A3B-Q8_0.gguf");
  for (const auto& m : {q4, swift}) {
    d = CompanionDefaultsFor("qwen4exp", m);
    Expect(d.speculative == "mtp" && fs::path(d.draft_model_path).filename() ==
                                         "mtp-Qwen4-35B-A3B-Q8_0.gguf",
           "qwen4 35B and swift -> base MTP draft");
  }

  // Agnes ships every file in one folder, with the model's name in each.
  const fs::path agnes =
      root / "agnes-3.1-flash" / "Agnes-3.1-Flash-Q4_K_M-00001-of-00002.gguf";
  Touch(agnes);
  Touch(agnes.parent_path() / "mtp-Agnes-3.1-Flash-Q8_0.gguf");
  Touch(agnes.parent_path() / "mmproj-Agnes-3.1-Flash-BF16.gguf");
  d = CompanionDefaultsFor("qwen4exp", agnes);
  Expect(d.speculative == "mtp" && fs::path(d.draft_model_path).filename() ==
                                       "mtp-Agnes-3.1-Flash-Q8_0.gguf",
         "agnes -> its own MTP draft");
  Expect(fs::path(d.vision_model_path).filename() ==
             "mmproj-Agnes-3.1-Flash-BF16.gguf",
         "agnes -> its own projector");

  // Qwen3.8 Flash-Next: DFlash2 before MTP, drafts one level up, and only for
  // a target the draft can run with.
  const fs::path fn = root / "qwen3.8-flash-next";
  const fs::path fn_q8 = fn / "rocmfp4" / "Qwen3.8-Flash-Next-Q8-head.gguf";
  const fs::path fn_f16 = fn / "f16" / "Qwen3.8-Flash-Next-F16-head.gguf";
  WriteTarget(fn_q8, 8, 34);
  WriteTarget(fn_f16, 1, 64);
  Expect(CompanionDefaultsFor("qwen4exp", fn_q8).speculative.empty(),
         "flash-next without a draft -> off");
  Touch(fn / "MTP" / "mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf");
  Touch(fn / "DFlash2" / "Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf");
  Expect(
      CompanionDefaultsFor("qwen4exp", fn_q8).speculative == "mtp",
      "flash-next: a DFlash2 quant the engine cannot read -> MTP one level up");
  Touch(fn / "DFlash2" / "Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf");
  d = CompanionDefaultsFor("qwen4exp", fn_q8);
  Expect(d.speculative == "dflash2" &&
             fs::path(d.draft_model_path).filename() ==
                 "Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf",
         "flash-next -> DFlash2 before MTP");
  Expect(CompanionDefaultsFor("qwen4exp", fn_f16).speculative == "mtp",
         "flash-next without Q8_0 embedding and head -> MTP");

  // Qwen3.8-27B: DFlash2 beside the model; other qwen35 models have no draft.
  Touch(root / "q27" / "Qwen3.8-27B-DFlash2-Q4_K_M.gguf");
  Expect(CompanionDefaultsFor("qwen35", root / "q27" / "Qwen3.8-27B-Q4.gguf")
                 .speculative == "dflash2",
         "qwen 27B -> dflash2");
  Expect(CompanionDefaultsFor("qwen35", root / "q27" / "Qwen3.5-4B.gguf")
             .speculative.empty(),
         "small qwen35 -> off");

  // Inkling: Eagle3/Neutrino draft wins over DFlash2 and DSpark.
  Touch(root / "ink" / "dspark-Inkling-Q8_0.gguf");
  Touch(root / "ink" / "dspark-Inkling-BF16.gguf");
  d = CompanionDefaultsFor("inkling2", root / "ink" / "Inkling.gguf");
  Expect(d.speculative == "dspark" && fs::path(d.draft_model_path).filename() ==
                                          "dspark-Inkling-BF16.gguf",
         "inkling -> BF16 dspark (fallback)");
  Touch(root / "ink" / "Inkling-2-Mini-DFlash2-Q4_K_M.gguf");
  d = CompanionDefaultsFor("inkling2", root / "ink" / "Inkling.gguf");
  Expect(d.speculative == "dspark" &&
             fs::path(d.draft_model_path).filename() ==
                 "Inkling-2-Mini-DFlash2-Q4_K_M.gguf" &&
             d.default_draft_tokens == 7,
         "inkling -> DFlash2 over dspark");
  Touch(root / "ink" / "neutrino-2-draft.gguf");
  d = CompanionDefaultsFor("inkling2", root / "ink" / "Inkling.gguf");
  Expect(d.speculative == "dspark" &&
             fs::path(d.draft_model_path).filename() ==
                 "neutrino-2-draft.gguf" &&
             d.default_draft_tokens == 4,
         "inkling -> eagle3 neutrino draft preferred over dflash2 and dspark");
  Touch(root / "ds" / "dspark" / "DeepSeek-DSpark-draft.gguf");
  Expect(CompanionDefaultsFor("deepseek41", root / "ds" / "DeepSeek.gguf")
                 .speculative == "dspark",
         "deepseek -> dspark/ subdir");

  fs::remove_all(root);
  if (failures == 0) std::cout << "companion_defaults_test: ok\n";
  return failures == 0 ? 0 : 1;
}