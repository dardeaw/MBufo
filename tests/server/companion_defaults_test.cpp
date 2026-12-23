// Golden test for companion defaults: speculative draft (and vision) are chosen
// from files beside the model when the caller names none.

#include "src/cli/serve/companion_defaults.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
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

  fs::remove_all(root);
  if (failures == 0) std::cout << "companion_defaults_test: ok\n";
  return failures == 0 ? 0 : 1;
}