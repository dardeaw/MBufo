#include "src/core/speculative/draft_plan.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

int g_failures = 0;

void Expect(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failures;
  }
}

void TestPlanDraftsWithDraftCostMatchesPlanDraftsWhenFree() {
  std::vector<std::vector<float>> reach = {
      {0.9F, 0.7F, 0.4F, 0.1F},
      {0.8F, 0.5F, 0.2F, 0.05F},
  };
  std::array<std::uint32_t, 2> limits{4, 4};
  auto verify_ms = [](std::size_t rows) {
    return 20.0F + 4.0F * static_cast<float>(rows);
  };
  auto zero_draft = [](std::size_t) { return 0.0F; };
  const auto a = mbufo::speculative::PlanDrafts(reach, 0, 8, verify_ms);
  const auto b = mbufo::speculative::PlanDraftsWithDraftCost<std::vector<float>>(
      reach, limits, 0, 8, verify_ms, zero_draft);
  Expect(a == b, "PlanDraftsWithDraftCost matches PlanDrafts when draft_ms=0");
}

void TestCostGateStopsDraftingWhenAcceptanceIsLow() {
  mbufo::speculative::MeasuredAcceptModel accept(0.85, 0.70, 2.0);
  // Simulate 20 rounds of 7 drafts with only 15% acceptance (~0-1 accepted).
  for (int i = 0; i < 20; ++i)
    accept.Observe(7, (i % 4 == 0) ? 1 : 0);
  std::array<float, 7> chain{};
  accept.FillReach(chain);
  for (std::size_t k = 1; k < chain.size(); ++k)
    Expect(chain[k] <= chain[k - 1] + 1e-6F, "Measured reach is monotone");
  Expect(chain[0] < 0.35F, "Step 0 acceptance converged low");

  std::array<std::span<const float>, 2> lanes{chain, chain};
  std::array<std::uint32_t, 2> limits{7, 7};
  auto verify_ms = [](std::size_t rows) {
    return rows <= 8 ? 24.0 + 5.8 * static_cast<double>(rows)
                     : 76.0 + 1.4 * static_cast<double>(rows);
  };
  auto draft_ms = [](std::size_t d) {
    return d == 0 ? 0.0 : 5.0 + 1.75 * static_cast<double>(d);
  };
  const auto keep = mbufo::speculative::PlanDraftsWithDraftCost(
      std::span<const std::span<const float>>(lanes), limits, 0, 16, verify_ms,
      draft_ms);
  Expect(keep[0] == 0 && keep[1] == 0,
         "Low acceptance stops drafting when draft_ms is charged");
}

void TestHighAcceptanceExtendsDrafts() {
  mbufo::speculative::MeasuredAcceptModel accept(0.85, 0.50, 2.0);
  for (int i = 0; i < 25; ++i)
    accept.Observe(7, 6);
  std::array<float, 7> chain{};
  accept.FillReach(chain);
  Expect(chain[0] > 0.90F && chain[4] > 0.70F,
         "High acceptance raises deep survival");

  std::array<std::span<const float>, 1> lanes{chain};
  std::array<std::uint32_t, 1> limits{7};
  auto verify_ms = [](std::size_t rows) {
    return 24.0 + 3.0 * static_cast<double>(rows);
  };
  auto draft_ms = [](std::size_t d) {
    return d == 0 ? 0.0 : 3.0 + 1.0 * static_cast<double>(d);
  };
  const auto keep = mbufo::speculative::PlanDraftsWithDraftCost(
      std::span<const std::span<const float>>(lanes), limits, 0, 8, verify_ms,
      draft_ms);
  Expect(keep[0] >= 5, "High acceptance keeps deep draft block");
}

void TestCalibrationRatioFixesOverconfidentDrafter() {
  mbufo::speculative::MeasuredAcceptModel model(0.85, 0.50, 2.0);
  std::array<float, 4> overconfident{0.95F, 0.90F, 0.85F, 0.80F};
  for (int i = 0; i < 15; ++i)
    model.ObservePredicted(overconfident, 1);
  Expect(model.CalibrationRatio() < 0.50,
         "CalibrationRatio drops for overconfident drafter");
  std::array<float, 4> calibrated{};
  model.CalibrateReach(overconfident, calibrated);
  for (std::size_t k = 0; k < calibrated.size(); ++k) {
    Expect(calibrated[k] < overconfident[k],
           "Calibrated reach is lower than overconfident prediction");
    if (k > 0)
      Expect(calibrated[k] <= calibrated[k - 1] + 1e-6F,
             "Calibrated reach stays monotone");
  }
}

void TestPassCostCalibratorBlendsAndRejectsOutliers() {
  mbufo::speculative::PassCostCalibrator cal(0.5);
  Expect(std::fabs(cal.EstimateVerifyMs(4, 30.0) - 30.0) < 1e-9,
         "Cold calibrator returns prior");
  for (int i = 0; i < 4; ++i)
    cal.ObserveVerifyMs(4, 45.0, 30.0);
  Expect(std::fabs(cal.EstimateVerifyMs(4, 30.0) - 45.0) < 1e-6,
         "Warm calibrator adopts measured ratio");
  Expect(cal.EstimateVerifyMs(5, 35.0) > cal.EstimateVerifyMs(4, 30.0),
         "Calibrated verify cost stays strictly monotone across rows=4->5");
  // Extreme OS pause outlier should be ignored.
  cal.ObserveVerifyMs(4, 5000.0, 30.0);
  Expect(cal.EstimateVerifyMs(4, 30.0) < 55.0,
         "Calibrator rejects extreme spike outlier");
  cal.ObserveDraftMs(2, 9.0, 5.0);
  Expect(cal.DraftSamples(2) == 1 && cal.EstimateDraftMs(2, 5.0) > 5.0,
         "Draft latency blends smoothly");
}

}  // namespace

int main() {
  TestPlanDraftsWithDraftCostMatchesPlanDraftsWhenFree();
  TestCostGateStopsDraftingWhenAcceptanceIsLow();
  TestHighAcceptanceExtendsDrafts();
  TestCalibrationRatioFixesOverconfidentDrafter();
  TestPassCostCalibratorBlendsAndRejectsOutliers();
  if (g_failures != 0)
    return 1;
  std::printf("draft_plan_test: ALL PASS\n");
  return 0;
}
