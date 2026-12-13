// Golden behavior test for repeated-history dedup (frozen baseline).
// Locks the current collapse semantics: period-1 (same unit back to back)
// and period-2 (A B alternating) runs are collapsed with a note; system /
// developer units and units carrying images are never collapsed. Changing
// these expectations is a baseline change (see docs/baselines/).

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/chat_internal.hpp"

namespace {

using namespace mbufo::server::chat_internal;
using namespace mbufo::tokenization;
using mbufo::tokenization::ChatMessage;
using mbufo::tokenization::ChatRole;

int failures = 0;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

ChatMessage Msg(ChatRole role, std::string content) {
  ChatMessage m;
  m.role = role;
  m.content = std::move(content);
  return m;
}

ChatMessage ToolCallUnit(std::string args) {
  ChatMessage m;
  m.role = ChatRole::kAssistant;
  ChatMessage::ToolCall call;
  call.name = "bash";
  call.arguments.push_back(ChatMessage::ToolArgument{"command", args, true});
  m.tool_calls.push_back(std::move(call));
  return m;
}

ChatMessage ToolResult(std::string content) {
  return Msg(ChatRole::kTool, std::move(content));
}

void TestPeriod1Collapse() {
  std::vector<ChatMessage> history;
  history.push_back(Msg(ChatRole::kUser, "run it"));
  history.push_back(ToolCallUnit("ls"));
  history.push_back(ToolResult("a.txt"));
  history.push_back(ToolCallUnit("ls"));
  history.push_back(ToolResult("a.txt"));
  history.push_back(ToolCallUnit("ls"));
  history.push_back(ToolResult("a.txt"));
  CollapseConsecutiveRepeatedHistory(&history);
  // First pair kept, duplicates removed, note appended to kept unit tail.
  Expect(history.size() == 5, "period-1: size after collapse");
  if (history.size() == 5) {
    Expect(
        history[2].content.find("[Repeated consecutively") != std::string::npos,
        "period-1: note appended");
  }
}

void TestPeriod1TwoCopiesKept() {
  // Exactly two copies at the tail are preserved (only extras beyond the
  // second are removed), so a legitimate double poll survives.
  std::vector<ChatMessage> history;
  history.push_back(ToolCallUnit("poll"));
  history.push_back(ToolResult("done"));
  history.push_back(ToolCallUnit("poll"));
  history.push_back(ToolResult("done"));
  CollapseConsecutiveRepeatedHistory(&history);
  Expect(history.size() == 4, "period-1 tail pair preserved");
}

void TestPeriod2Alternating() {
  std::vector<ChatMessage> history;
  for (int i = 0; i < 3; ++i) {
    history.push_back(Msg(ChatRole::kUser, "step A"));
    history.push_back(Msg(ChatRole::kAssistant, "step B"));
  }
  CollapseConsecutiveRepeatedHistory(&history);
  Expect(history.size() < 6, "period-2: alternating run collapsed");
}

void TestSystemNotCollapsed() {
  std::vector<ChatMessage> history;
  history.push_back(Msg(ChatRole::kSystem, "be brief"));
  history.push_back(Msg(ChatRole::kSystem, "be brief"));
  history.push_back(Msg(ChatRole::kSystem, "be brief"));
  CollapseConsecutiveRepeatedHistory(&history);
  Expect(history.size() == 3, "system units never collapsed");
}

void TestDistinctKept() {
  std::vector<ChatMessage> history;
  history.push_back(Msg(ChatRole::kUser, "first"));
  history.push_back(Msg(ChatRole::kAssistant, "second"));
  history.push_back(Msg(ChatRole::kUser, "third"));
  CollapseConsecutiveRepeatedHistory(&history);
  Expect(history.size() == 3, "distinct history unchanged");
}

}  // namespace

int main() {
  // Frozen switch default: enabled unless MBUFO_DEDUP_REPEATED_HISTORY
  // opts out. (This binary runs without the env var set.)
  Expect(mbufo::server::chat_internal::RepeatedHistoryDedupEnabled(),
         "dedup default must stay enabled");
  TestPeriod1Collapse();
  TestPeriod1TwoCopiesKept();
  TestPeriod2Alternating();
  TestSystemNotCollapsed();
  TestDistinctKept();
  if (failures != 0) {
    std::cerr << failures << " dedup failure(s)\n";
    return 1;
  }
  std::cout << "chat dedup golden: PASS\n";
  return 0;
}
