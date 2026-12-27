# Agent 客户端配置指南（Configuring Agent Clients）

> [English Version](AGENT_CLIENTS.md) · [繁體中文版](AGENT_CLIENTS.zh-Hant.md) · **简体中文版**  
> 返回 [README](../README.zh-CN.md) · 延伸阅读：[建议配置、双平台启动与 MCP 配置指南](RECOMMENDED_CONFIG_AND_SETUP.zh-CN.md) · [模型清单与量化格式](MODEL_CATALOG.zh-CN.md)

MBufo 提供与 OpenAI 兼容的 HTTP API（见 [SERVER.md](SERVER.md)）。常见的编程 Agent 框架——OpenCode、DSH、Codex、pi、Cline 类工具与自研 Agent——均通过同一组端点通信。多数实战中的质量问题（例如无限重复调用同一个 tool、或输出直到打满 token 上限），源头往往来自客户端而非模型本身：客户端若自行固定采样参数，就会默默覆盖引擎针对各模型与思考模式调优好的预设值。

## 黄金法则

1. **没有明确需求，不要在客户端发送采样字段。** 不要在模型选项、Agent 配置或每次请求 body 中写死 `temperature`、`top_p`、`top_k`、`presence_penalty`、`frequency_penalty` 或 `repeat_penalty`，除非你亲自针对该组合测试过。引擎会根据模型与思考状态套用实测过的预设（见下表与 [SERVER.md](SERVER.md)）。
2. **显式传入的值永远会覆盖预设——包含 `0`。** 许多框架只要模型配置里声明了参数字段，就会在每次请求带上 `presence_penalty: 0`，这会把非思考模式的防重复保护关掉，正是“思考关闭后模型无限循环”最常见的原因。
3. **同一段对话内请保持思考层级（thinking effort）一致。** 对话中途切换思考层级会改变渲染出来的 prompt prefix，进而强制重新 prefill；请以单次会话（session）为单位选择思考等级，而不是每轮来回切换。
4. **客户端也要加装防循环机制。** 采样预设加上引擎的重复历史清洗（见下）能大幅降低循环，但客户端自身的 tool 重复调用检测（连续重复即警告或拦截）是最后一道可靠防线。

## 端点、鉴权与模型发现

- **Base URL**：`http://<host>:<port>/v1`（本机默认为 `http://127.0.0.1:8741/v1`）。
- **鉴权**：默认关闭；若在 `/admin` 开启 API 鉴权，请在 `Authorization: Bearer <key>` 带入对应密钥（详见 [SERVER.md](SERVER.md) 的 "Authentication and Exposure"）。
- **查询模型 ID**：调用 `GET /v1/models`，客户端配置中的模型 ID 请务必与返回的 `id` 完全一致。
- **协议兼容**：同时支持 Chat（`/v1/chat/completions`）、Responses 与 Messages 接口，选择你的工具原生支持的格式即可。

## 思考模式（Thinking）控制

服务端启动时会有全局默认（`--think on|off|auto` 与可选的默认 effort）。单次请求可通过以下任一字段控制：

| 字段 | 可用值 |
| --- | --- |
| `reasoning_effort`（Chat / Responses） | `none`、`minimal`、`low`、`medium`、`high`、`xhigh`、`max` |
| `chat_template_kwargs.enable_thinking` | `true` / `false` |
| `thinking.type`（Messages 风格） | `enabled` / `disabled` |

`none`、`enable_thinking: false` 与 `disabled` 三者等价。若客户端未传任何字段，则套用服务端默认值。可用 `reasoning_budget_tokens` 限制单次思考 token 上限（详见 [SERVER.md](SERVER.md)）。

部分框架在 UI 选择“关闭思考”时会直接**省略** effort 字段而非发送 `none`。只要服务端默认也关闭（例如启动时带 `--think off`），省略同样会落入服务端的非思考预设参数。

## 采样预设表（客户端全省略时引擎套用的值）

| 模型／模式 | Temperature | Top-p | Top-k | Presence penalty |
| --- | --- | --- | --- | --- |
| Qwen（含 Flash-Next），思考开启 | 1.0 | 0.95 | 20 | 0 |
| Qwen（含 Flash-Next），思考关闭 | 0.7 | 0.8 | 20 | **1.5** |
| DeepSeek（agentic） | 1.0 | 0.95 | 0 | 0 |

优先级：**单次请求显式值 > 服务端启动 CLI 参数 > 引擎内置预设**。传 `null` 会继承上层；显式传 `0` 则会被保留。思考关闭时默认 `presence_penalty: 1.5` 是刻意设计：没有思考阶段做自我修正时，需要把已输出过的 token 稍微往下压，才能打断重复吸引子（attractor）。

## 重复历史清洗（Repeated-history washing）

当传入的对话历史已经出现重复循环——例如相同的 assistant tool call 与一模一样的 tool result 连续出现多次——服务端会把整段连续重复折叠回第一次出现，并在保留的那条 tool result 补上一行提示（两步一循环的 A-B-A-B 也会照样折叠；签名比对会忽略每条 call id、参数 key 顺序、`description` 与尾部空白）：`"Repeated consecutively N more time(s) ... omitted by the server to break a repetition loop"`。

此机制只改写送进引擎渲染的 prompt，不会改动客户端保存的历史。只有**连续且完全相同**的重复会被折叠；system/developer 与含图消息绝不会被折叠，若循环延伸至历史尾部则会保留最后一组。如需关闭，可设置环境变量 `MBUFO_DEDUP_REPEATED_HISTORY=0`。

> 这属于救援机制，不代表可以放任历史继续污染；一旦对话历史已积累大量循环，重开新会话的效果仍远优于硬撑下去。

## 各客户端配置模板

### OpenCode

在 provider 指向 MBufo，模型 `id` 照 `/v1/models` 返回填入，**不要在模型底下放采样 `options`**，并声明支持的 reasoning efforts 让 UI 切换映射到 `reasoning_effort`：

```jsonc
{
  "provider": {
    "mbufo": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "MBufo",
      "options": {
        "baseURL": "http://<host>:8741/v1",
        "apiKey": "<key-if-auth-enabled>"
      },
      "models": {
        "qwen4-35b-a3b": {
          "id": "Qwen4-35B-A3B-MXFP4_MOE",
          "tool_call": true,
          "reasoning": true,
          "capabilities": {
            "reasoning": {
              "supported": true,
              "effort": ["low", "medium", "xhigh"]
            }
          }
          // 不写 "options" 区块：让引擎预设的 temperature/top_p/presence_penalty 自动生效
        }
      }
    }
  }
}
```

### DSH（Cordis harness）

在 `cordis.patch.yml` 声明 provider 与对应的 `reasoningEfforts`；将 `off` 留空即可省略字段并套用服务端预设：

```yaml
mbufo:
  displayName: MBufo Qwen4-35B-A3B (local :8741)
  api: openai-completions
  baseURL: http://127.0.0.1:8741/v1
  apiKeyEnv: GUFO_API_KEY
  reasoning: off
  models:
    - id: Qwen4-35B-A3B-MXFP4_MOE
      name: MBufo Qwen4-35B-A3B MXFP4_MOE (262K, vision)
      contextWindow: 262144
      maxTokens: 8192
      reasoningEfforts:
        off:
        low: low
        medium: medium
        high: xhigh
        max: xhigh
      input: [text, image]
```

DSH 内置的 `@deepseek-ai/dsh-repeat-tool-reminder` 会在连续相同调用达阈值时注入提醒（不阻断执行），建议调高提醒频率以便尽早打断顽固循环：

```yaml
- id: repeat-tool-reminder
  name: '@deepseek-ai/dsh-repeat-tool-reminder'
  config:
    thresholds: [2, 3, 5, 8, 12, 20, 35, 60, 100]
```

### 其他通用 OpenAI 兼容 Agent

| 应当配置 | 请省略（交给引擎决定） |
| --- | --- |
| `model`（与 `/v1/models` 完全一致） | `temperature`、`top_p`、`top_k` |
| `baseURL`、如有启用鉴权则带 Bearer key | `presence_penalty`、`frequency_penalty` |
| UI 思考切换对应到 `reasoning_effort` | `repeat_penalty`、`repeat_last_n` |
| `tools`、`tool_choice`、`parallel_tool_calls` | 不必要的过小 `max_tokens` |

## 循环问题排查步骤

1. **检查客户端是否偷偷发送采样参数**：确认没有发送 `presence_penalty: 0` 或在无思考时发送 `top_p: 0.95`。
2. **确认思考开关信号有效**：确认 UI 切关闭时确实对应到 `reasoning_effort: "none"` 或服务端默认 `--think off`。
3. **重置已污染的会话**：历史里一旦充斥重复调用，直接开新会话通常最快恢复正常。
4. **加上客户端重复调用警告／阻断**：在连续 2–4 次完全相同工具调用时介入提醒或拦截。
5. **用原始重放比对服务端 trace**：把采样字段全拿掉后重发一次该历史，对比服务端日志实际套用的采样参数。
