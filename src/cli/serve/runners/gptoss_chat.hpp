#ifndef MBUFO_CLI_SERVE_RUNNERS_GPTOSS_CHAT_HPP_
#define MBUFO_CLI_SERVE_RUNNERS_GPTOSS_CHAT_HPP_

// GPT-OSS chat format (Harmony).
//
// Compiled port of the model's chat_template.jinja (the repo has no Jinja
// runtime). Whitespace is the template's own, including the line break before
// nested object members. Deviations are commented where they occur.

#include <algorithm>
#include <cstddef>
#include <exception>
#include <span>
#include <string>
#include <string_view>

#include "src/core/json.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace mbufo::server::gptoss_chat {

inline std::string Plain(const json::Value& value) {
  return value.is_string() ? value.str() : value.tojson();
}

inline std::string Join(const json::Value& values, std::string_view separator) {
  std::string out;
  for (const auto& value : values.items()) {
    if (!out.empty())
      out += separator;
    out += Plain(value);
  }
  return out;
}

inline bool Requires(const json::Value& schema, const std::string& name) {
  const auto* required = schema.find("required");
  return required && std::ranges::any_of(required->items(), [&](const auto& v) {
           return v.str() == name;
         });
}

// NOLINTNEXTLINE(misc-no-recursion)
inline std::string TypeName(const json::Value& spec) {
  const auto* type = spec.find("type");
  const auto* nullable = spec.find("nullable");
  const std::string null_suffix =
      nullable && nullable->as_bool() ? " | null" : "";
  const std::string name = type ? type->str() : "";
  if (name == "array") {
    const auto* items = spec.find("items");
    std::string inner =
        items && !items->empty() ? TypeName(*items) : std::string("any");
    if (items && items->member_str("type") == "string")
      inner = "string";
    if (inner.size() > 50)
      inner = "any";
    return inner + "[]" + null_suffix;
  }
  if (type && type->is_array() && !type->empty())
    return Join(*type, " | ");
  if (const auto* one_of = spec.find("oneOf"); one_of && !one_of->empty()) {
    std::string out;
    for (const auto& variant : one_of->items()) {
      if (!out.empty())
        out += " | \n";
      out += TypeName(variant);
      if (const auto text = variant.member_str("description"); !text.empty())
        out += "// " + text;
      if (const auto* value = variant.find("default"))
        out += std::string(20, ' ') + "// default: " + value->tojson();
    }
    return out;
  }
  if (name == "string") {
    if (const auto* values = spec.find("enum"); values && !values->empty())
      return '"' + Join(*values, "\" | \"") + '"';
    return "string" + null_suffix;
  }
  if (name == "number" || name == "integer")
    return "number";
  if (name == "boolean")
    return "boolean";
  if (name == "object") {
    const auto* properties = spec.find("properties");
    if (!properties || properties->empty())
      return "object";
    std::string out = "{\n";
    bool first = true;
    for (const auto& [key, value] : properties->members()) {
      if (!first)
        out += ", ";
      first = false;
      out += key + (Requires(spec, key) ? "" : "?") + ": \n                " +
             TypeName(value);
    }
    return out + "}";
  }
  return "any";
}

inline std::string ToolNamespace(
    std::span<const tokenization::ChatTool> tools) {
  std::string out = "# Tools\n\n## functions\n\nnamespace functions {\n\n";
  for (const auto& tool : tools) {
    out += "// " + tool.description + "\ntype " + tool.name + " = ";
    const json::Value schema = tool.parameters_json.empty()
                                   ? json::Value::object()
                                   : json::parse(tool.parameters_json);
    const auto* properties = schema.find("properties");
    if (!properties || properties->empty()) {
      out += "() => any;\n\n";
      continue;
    }
    out += "(_: {\n";
    for (const auto& [key, spec] : properties->members()) {
      if (const auto text = spec.member_str("description"); !text.empty())
        out += "// " + text + "\n";
      out += key + (Requires(schema, key) ? "" : "?") + ": " + TypeName(spec);
      if (const auto* value = spec.find("default")) {
        const auto* choices = spec.find("enum");
        const auto* one_of = spec.find("oneOf");
        if (choices && !choices->empty())
          out += ", // default: " + Plain(*value);
        else if (one_of && !one_of->empty())
          out += "// default: " + Plain(*value);
        else
          out += ", // default: " + value->tojson();
      }
      out += ",\n";
    }
    out += "}) => any;\n\n";
  }
  return out + "} // namespace functions";
}

inline std::string ArgumentsJson(
    std::span<const tokenization::ChatMessage::ToolArgument> args) {
  json::Value object = json::Value::object();
  for (const auto& arg : args) {
    if (arg.is_string) {
      object[arg.name] = arg.value;
      continue;
    }
    try {
      object[arg.name] = json::parse(arg.value);
    } catch (const std::exception&) {
      object[arg.name] = arg.value;
    }
  }
  return object.dump();
}

inline std::string RenderPrompt(
    std::span<const tokenization::ChatMessage> messages,
    std::span<const tokenization::ChatTool> tools, std::string_view effort,
    std::string_view date) {
  using tokenization::ChatRole;
  std::string developer_text;
  std::size_t body_begin = 0;
  if (!messages.empty() && (messages.front().role == ChatRole::kSystem ||
                            messages.front().role == ChatRole::kDeveloper)) {
    developer_text = messages.front().content + messages.front().framing_suffix;
    body_begin = 1;
  }
  std::string out =
      "<|start|>system<|message|>You are ChatGPT, a large language model "
      "trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: ";
  out += date;
  out += "\n\nReasoning: ";
  out += effort;
  out +=
      "\n\n# Valid channels: analysis, commentary, final. Channel must be "
      "included for every message.";
  if (!tools.empty())
    out +=
        "\nCalls to these tools must go to the commentary channel: "
        "'functions'.";
  out += "<|end|>";
  if (!developer_text.empty() || !tools.empty()) {
    out += "<|start|>developer<|message|>";
    if (!developer_text.empty())
      out += "# Instructions\n\n" + developer_text;
    if (!developer_text.empty() && !tools.empty())
      out += "\n\n";
    if (!tools.empty())
      out += ToolNamespace(tools);
    out += "<|end|>";
  }
  // Reasoning is replayed only for the tool calls of the unfinished turn: a
  // later final answer retires it.
  std::size_t last_final = 0;
  for (std::size_t i = body_begin; i < messages.size(); ++i) {
    if (messages[i].role == ChatRole::kAssistant &&
        messages[i].tool_calls.empty())
      last_final = i;
  }
  for (std::size_t i = body_begin; i < messages.size(); ++i) {
    const auto& message = messages[i];
    if (message.role == ChatRole::kTool) {
      std::string name = message.name;
      for (std::size_t j = i; name.empty() && j-- > body_begin;) {
        for (const auto& call : messages[j].tool_calls) {
          if (call.id == message.tool_call_id)
            name = call.name;
        }
      }
      if (name.empty())
        name = message.tool_call_id.empty() ? "unknown" : message.tool_call_id;
      out += "<|start|>functions." + name +
             " to=assistant<|channel|>commentary<|message|>" + message.content +
             "<|end|>";
      continue;
    }
    if (message.role != ChatRole::kAssistant) {
      out += "<|start|>user<|message|>" + message.content + "<|end|>";
      continue;
    }
    if (message.tool_calls.empty()) {
      out += "<|start|>assistant<|channel|>final<|message|>" + message.content +
             "<|end|>";
      continue;
    }
    if (!message.thought.empty() && i > last_final)
      out += "<|start|>assistant<|channel|>analysis<|message|>" +
             message.thought + "<|end|>";
    // The template cannot take reasoning and text beside a call. Harmony
    // writes such text as a commentary message ahead of the call.
    if (!message.content.empty())
      out += "<|start|>assistant<|channel|>commentary<|message|>" +
             message.content + "<|end|>";
    for (const auto& call : message.tool_calls)
      out += "<|start|>assistant to=functions." + call.name +
             "<|channel|>commentary json<|message|>" +
             ArgumentsJson(call.arguments) + "<|call|>";
  }
  return out + "<|start|>assistant";
}

}  // namespace mbufo::server::gptoss_chat

#endif  // MBUFO_CLI_SERVE_RUNNERS_GPTOSS_CHAT_HPP_