#ifndef MBUFO_CLI_SERVE_RUNNERS_GLIMMER_CHAT_V15_HPP_
#define MBUFO_CLI_SERVE_RUNNERS_GLIMMER_CHAT_V15_HPP_

// Muse Glimmer 1.5 chat format ("recipient" messages).
//
// Every message is `<|start|>ROLE [to=RECIPIENT]<|message|>BODY<|eom||eot|>`.
// Assistant reasoning goes to `self`, user-visible interim text to
// `commentary`, the final answer to `user`, and a tool call to the tool name.
// This header holds the prompt renderer (a compiled port of the model's
// chat_template.jinja; the repo has no Jinja runtime) and the output
// translator that folds the recipient stream into the `<think>...</think>`
// plus content shape the shared chat parser/streamer already understands.

#include <algorithm>
#include <cctype>
#include <ctime>
#include <span>
#include <utility>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/json.hpp"
#include "src/core/reasoning.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace mbufo::server::glimmer_v15 {

inline std::string Replace(std::string text, std::string_view from,
                           std::string_view to) {
  std::size_t pos = 0;
  while ((pos = text.find(from, pos)) != std::string::npos) {
    text.replace(pos, from.size(), to);
    pos += to.size();
  }
  return text;
}

// Template `esc`: break control sequences so caller text never tokenizes as
// structure.
inline std::string Esc(std::string_view value) {
  std::string out = Replace(std::string(value), "<|", "< |");
  out = Replace(std::move(out), "<image>", "< image>");
  return Replace(std::move(out), "<video>", "< video>");
}

inline std::string EscHeader(std::string_view value) {
  std::string out = Esc(value);
  out = Replace(std::move(out), "\r", " ");
  return Replace(std::move(out), "\n", " ");
}

inline std::string EscAttr(std::string_view value) {
  std::string out = EscHeader(value);
  out = Replace(std::move(out), "&", "&amp;");
  out = Replace(std::move(out), "\"", "&quot;");
  out = Replace(std::move(out), "'", "&#39;");
  out = Replace(std::move(out), "<", "&lt;");
  return Replace(std::move(out), ">", "&gt;");
}

inline std::string CurrentDate() {
  const std::time_t now = std::time(nullptr);
  std::tm date{};
#if defined(_WIN32)
  localtime_s(&date, &now);
#else
  localtime_r(&now, &date);
#endif
  char buffer[16];
  std::strftime(buffer, sizeof(buffer), "%Y-%m-%d", &date);
  return buffer;
}

// reasoning_effort_map of the template: low 8, medium 32, high 256, xhigh 512.
// Unset means the template default (xhigh); there is no off switch, so
// `enabled=false` selects the lowest strength.
inline int ReasoningStrength(const ReasoningOptions& reasoning) {
  if (reasoning.enabled.has_value() && !*reasoning.enabled)
    return 8;
  if (!reasoning.effort.has_value())
    return 512;
  switch (*reasoning.effort) {
    case ReasoningEffort::kMinimal:
    case ReasoningEffort::kLow:
      return 8;
    case ReasoningEffort::kMedium:
      return 32;
    case ReasoningEffort::kHigh:
      return 256;
    case ReasoningEffort::kXHigh:
    case ReasoningEffort::kMax:
      break;
  }
  return 512;
}

// The template writes schemas with Jinja's `tojson`, which puts a space after
// every ':' and ','. Compact JSON is off-distribution: Muse then issued each
// call twice.
inline std::string SpacedJson(std::string_view compact) {
  std::string out;
  out.reserve(compact.size() + compact.size() / 4);
  bool in_string = false;
  bool escaped = false;
  for (const char c : compact) {
    out += c;
    if (escaped) {
      escaped = false;
    } else if (in_string && c == '\\') {
      escaped = true;
    } else if (c == '"') {
      in_string = !in_string;
    } else if (!in_string && (c == ':' || c == ',')) {
      out += ' ';
    }
  }
  return out;
}

inline std::string FunctionLine(const tokenization::ChatTool& tool) {
  json::Value params = tool.parameters_json.empty()
                           ? json::Value::object()
                           : json::parse(tool.parameters_json);
  std::string schema;
  const bool is_object = params.is_object();
  bool empty = true;
  bool has_additional = false;
  if (is_object) {
    for (const auto& [key, value] : params.members()) {
      (void)value;
      empty = false;
      if (key == "additionalProperties")
        has_additional = true;
    }
  }
  if (is_object && empty) {
    schema =
        "{\"type\": \"object\", \"properties\": {}, "
        "\"additionalProperties\": false}";
  } else if (is_object && !has_additional) {
    schema = SpacedJson(params.dump());
    schema.pop_back();
    schema += ", \"additionalProperties\": false}";
  } else {
    schema = SpacedJson(params.dump());
  }
  return "\n{\"name\": " + Esc(json::Value(tool.name).dump()) +
         ", \"description\": " + Esc(json::Value(tool.description).dump()) +
         ", \"parameters\": " + Esc(schema) + "}";
}

inline std::string ToolDefs(std::span<const tokenization::ChatTool> tools) {
  std::string out =
      "In this environment you have access to a set of tools you can use to "
      "answer the user's question.\n\n"
      "You can invoke a function by writing a \"<atem:function_calls>\" block "
      "like the following:\n"
      "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
      "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</"
      "atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
      "String and scalar parameters should be specified as is, while lists "
      "and objects should use JSON format. Note that spaces for string values "
      "are not stripped. The output is not expected to be valid XML and is "
      "parsed with regular expressions.\n"
      "Here are the functions available in JSONSchema format:\n"
      "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}"
      "\n// Function schemas";
  for (const auto& tool : tools)
    out += FunctionLine(tool);
  out +=
      "\n\nHere are examples of how to call functions in the tool set. To "
      "make parallel tool calls, emit each call as its own message (one tool "
      "call per message) in consecutive messages, as shown below:\n"
      "(If the tool namespace is not specified, invoke the function directly "
      "as `example_function_name_1` rather than "
      "`example_tool_name_1.example_function_name_1`)\n\n"
      "to=example_tool_name_1.example_function_name_1\n\n"
      "<atem:function_calls>\n<atem:invoke "
      "name=\"example_tool_name_1.example_function_name_1\">\n"
      "<atem:parameter name=\"example_parameter_1\">value_1</"
      "atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n"
      "to=example_tool_name_2.example_function_name_2\n\n"
      "<atem:function_calls>\n<atem:invoke "
      "name=\"example_tool_name_2.example_function_name_2\">\n"
      "<atem:parameter name=\"example_parameter_2\">This is the value for the "
      "second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
      "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
      "</atem:invoke>\n</atem:function_calls>\n\n"
      "Tool Use Constraints:\n"
      "You can only invoke one tool call in a single message. To invoke "
      "multiple tools in parallel, emit them across separate messages in the "
      "same assistant turn, one per message.";
  return out;
}

inline std::string ValidRecipients(
    std::span<const tokenization::ChatTool> tools) {
  std::string out =
      "Use the appropriate recipient for each message:\n\n"
      "- \"self\": private reasoning and tool planning.\n"
      "- \"commentary\": user-visible intermediate updates while the "
      "assistant will continue working, including messages sent to the user "
      "before or between tool calls.\n";
  std::string list = "\"self\", \"commentary\"";
  if (!tools.empty()) {
    list += ", \"" + EscHeader("[func_name] (e.g., " + tools.front().name +
                               ")") +
            "\"";
    out +=
        "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
  }
  list += ", \"user\"";
  out +=
      "- \"user\": messages that end the assistant turn, such as a completed "
      "response or clarification question that waits for the user's reply; "
      "do not use for pre-tool updates or partial responses.\n";
  out += "\n# Valid recipients: " + list + ".";
  return out;
}

inline std::string RenderAtemCall(
    std::string_view name,
    std::span<const tokenization::ChatMessage::ToolArgument> args) {
  std::string out = "<atem:function_calls>\n<atem:invoke name=\"";
  out += EscAttr(name);
  out += "\">\n";
  for (const auto& argument : args) {
    out += "<atem:parameter name=\"" + EscAttr(argument.name) + "\">";
    out += Esc(argument.value);
    out += "</atem:parameter>\n";
  }
  out += "</atem:invoke>\n</atem:function_calls>";
  return out;
}

inline std::string RenderPrompt(
    std::span<const tokenization::ChatMessage> messages,
    std::span<const tokenization::ChatTool> tools,
    const ReasoningOptions& reasoning) {
  using tokenization::ChatRole;
  std::size_t first = 0;
  std::string instructions;
  if (!messages.empty() && (messages.front().role == ChatRole::kSystem ||
                            messages.front().role == ChatRole::kDeveloper)) {
    instructions = Esc(messages.front().content +
                       messages.front().framing_suffix);
    for (const auto& [from, to] :
         {std::pair<std::string_view, std::string_view>{"Reasoning effort",
                                                        "Reasoning strength"},
          {"Reasoning Effort", "Reasoning Strength"},
          {"reasoning effort", "reasoning strength"},
          {"REASONING EFFORT", "REASONING STRENGTH"}}) {
      instructions = Replace(std::move(instructions), from, to);
    }
    first = 1;
  }
  std::vector<std::string> parts{
      "You are an open source large language model trained by Meta "
      "Superintelligence Labs",
      "Knowledge cutoff: 2026-02-28.", "Current date: " + CurrentDate() + "."};
  if (!instructions.empty())
    parts.push_back(instructions);
  if (!tools.empty()) {
    std::string defs = ToolDefs(tools);
    parts.push_back(std::move(defs));
  }
  std::string lowered = instructions;
  for (char& c : lowered)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (lowered.find("reasoning strength:") == std::string::npos) {
    parts.push_back("Reasoning strength: " +
                    std::to_string(ReasoningStrength(reasoning)) + ".");
  }
  parts.push_back(ValidRecipients(tools));

  std::string out = "<|start|>system<|message|>";
  for (std::size_t i = 0; i < parts.size(); ++i) {
    if (i != 0)
      out += "\n\n";
    out += parts[i];
  }
  out += "<|eot|>";

  const auto rest = messages.subspan(first);
  for (std::size_t i = 0; i < rest.size(); ++i) {
    const auto& message = rest[i];
    const bool same_next =
        i + 1 < rest.size() && rest[i + 1].role == message.role;
    const char* end_token = same_next ? "<|eom|>" : "<|eot|>";
    switch (message.role) {
      case ChatRole::kSystem:
      case ChatRole::kDeveloper:
        out += message.role == ChatRole::kSystem ? "<|start|>system<|message|>"
                                                 : "<|start|>developer<|message|>";
        out += Esc(message.content) + "<|eot|>";
        break;
      case ChatRole::kTool: {
        std::string name = message.name;
        if (name.empty() && !message.tool_call_id.empty()) {
          name = message.tool_call_id;
          for (const auto& earlier : messages) {
            for (const auto& call : earlier.tool_calls) {
              if (call.id == message.tool_call_id)
                name = call.name;
            }
          }
        }
        if (name.empty())
          name = "unknown";
        out += "<|start|>tool " + EscHeader(name) +
               "<|message|><tool_output name=\"" + EscAttr(name) + "\">\n" +
               Esc(message.content) + "\n</tool_output><|eot|>";
        break;
      }
      case ChatRole::kAssistant: {
        const bool has_reasoning = !message.thought.empty();
        if (has_reasoning) {
          out += "<|start|>assistant to=self<|message|>" + Esc(message.thought) +
                 "<|eom|>";
        }
        const bool has_body = !message.content.empty();
        if (!message.tool_calls.empty()) {
          if (has_body) {
            out += "<|start|>assistant to=commentary<|message|>" +
                   Esc(message.content) + "<|eom|>";
          }
          for (std::size_t k = 0; k < message.tool_calls.size(); ++k) {
            const auto& call = message.tool_calls[k];
            out += "<|start|>assistant to=" + EscHeader(call.name) +
                   "<|message|>" + RenderAtemCall(call.name, call.arguments);
            out += (k + 1 == message.tool_calls.size()) ? end_token : "<|eom|>";
          }
        } else if (has_body || !has_reasoning) {
          out += "<|start|>assistant to=user<|message|>" +
                 Esc(message.content) + "<|eot|>";
        }
        break;
      }
      default:
        out += "<|start|>user<|message|>" + Esc(message.content) + "<|eot|>";
        break;
    }
  }
  out += "<|start|>assistant";
  return out;
}

// Folds the generated recipient stream into `<think>reasoning</think>answer`
// (tool calls keep their `<atem:function_calls>` block as plain content).
// Byte-agnostic and incremental: feed decoded token pieces in order.
class OutputTranslator {
 public:
  void Reset() {
    buffer_.clear();
    in_body_ = false;
    recipient_self_ = false;
    emitted_content_ = false;
  }

  std::string Feed(std::string_view piece) {
    buffer_.append(piece);
    std::string out;
    for (;;) {
      if (!in_body_) {
        constexpr std::string_view kMessage = "<|message|>";
        const std::size_t at = buffer_.find(kMessage);
        if (at == std::string::npos) {
          if (buffer_.size() > 512) {  // no header ever closes: pass through
            out += buffer_;
            buffer_.clear();
            in_body_ = true;
            recipient_self_ = false;
          }
          return out;
        }
        const std::string header = buffer_.substr(0, at);
        buffer_.erase(0, at + kMessage.size());
        const std::size_t to = header.rfind("to=");
        std::string recipient =
            to == std::string::npos ? "" : header.substr(to + 3);
        while (!recipient.empty() &&
               std::isspace(static_cast<unsigned char>(recipient.back())))
          recipient.pop_back();
        recipient_self_ = recipient == "self";
        if (recipient_self_) {
          out += "<think>";
        } else if (emitted_content_) {
          out += "\n\n";
        }
        in_body_ = true;
        continue;
      }
      std::size_t cut = std::string::npos;
      std::size_t marker_size = 0;
      for (const std::string_view marker : {"<|eom|>", "<|eot|>"}) {
        const std::size_t at = buffer_.find(marker);
        if (at != std::string::npos && at < cut) {
          cut = at;
          marker_size = marker.size();
        }
      }
      if (cut == std::string::npos) {
        // Hold back a possible partial marker at the tail.
        std::size_t hold = 0;
        for (const std::string_view marker : {"<|eom|>", "<|eot|>"}) {
          for (std::size_t len = std::min(marker.size() - 1, buffer_.size());
               len > hold; --len) {
            if (marker.starts_with(
                    std::string_view(buffer_).substr(buffer_.size() - len))) {
              hold = len;
              break;
            }
          }
        }
        const std::size_t ready = buffer_.size() - hold;
        Emit(out, std::string_view(buffer_).substr(0, ready));
        buffer_.erase(0, ready);
        return out;
      }
      Emit(out, std::string_view(buffer_).substr(0, cut));
      buffer_.erase(0, cut + marker_size);
      if (recipient_self_)
        out += "</think>";
      in_body_ = false;
      recipient_self_ = false;
    }
  }

 private:
  void Emit(std::string& out, std::string_view text) {
    if (text.empty())
      return;
    out.append(text);
    if (!recipient_self_)
      emitted_content_ = true;
  }

  std::string buffer_;
  bool in_body_{false};
  bool recipient_self_{false};
  bool emitted_content_{false};
};

}  // namespace mbufo::server::glimmer_v15

#endif  // MBUFO_CLI_SERVE_RUNNERS_GLIMMER_CHAT_V15_HPP_
