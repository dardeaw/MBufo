# Agent 用戶端設定指南（Configuring Agent Clients）

> [English Version](AGENT_CLIENTS.md) · **繁體中文版** · [简体中文版](AGENT_CLIENTS.zh-CN.md)  
> 返回 [README](../README.zh-Hant.md) · 延伸閱讀：[建議配置、雙平台啟動與 MCP 設定指南](RECOMMENDED_CONFIG_AND_SETUP.zh-Hant.md) · [模型清單與量化格式](MODEL_CATALOG.zh-Hant.md)

MBufo 提供與 OpenAI 相容的 HTTP API（見 [SERVER.md](SERVER.md)）。常見的寫程式 Agent 框架——OpenCode、DSH、Codex、pi、Cline 類工具與自研 Agent——皆透過同一組端點溝通。多數實戰上的品質問題（例如無限重複呼叫同一個 tool、或胡言亂語直到打滿 token 上限），源頭往往來自用戶端而非模型本身：用戶端若自行釘死採樣參數，就會默默覆寫引擎針對各模型與思考模式調教好的預設值。

## 黃金法則

1. **沒有明確需求，不要在用戶端送採樣欄位。** 不要在模型選項、Agent 設定或每次請求 body 裡釘死 `temperature`、`top_p`、`top_k`、`presence_penalty`、`frequency_penalty` 或 `repeat_penalty`，除非你親自針對該組合作過測試。引擎會依模型與思考狀態套用實測過的預設（見下表與 [SERVER.md](SERVER.md)）。
2. **顯式傳入的值永遠會覆寫預設——包含 `0`。** 許多工具只要模型設定檔宣告了參數欄位，就會在每次請求帶上 `presence_penalty: 0`，這會把非思考模式的防重複保護關掉，正是「思考關掉後模型無限鬼打牆」最常見的原因。
3. **同一段對話內請維持思考層級（thinking effort）一致。** 對話中途切換思考層級會改變算繪出來的 prompt prefix，進而強制重新 prefill；請以單次對話（session）為單位挑選思考等級，而不是每輪一直切換。
4. **用戶端也要加裝防循環機制。** 採樣預設加上引擎的重複歷史清洗（見下）能大幅降低循環，但用戶端自己的 tool 重複呼叫偵測（連續重複就警告或攔截）是最後一道可靠防線。

## 端點、認證與模型探索

- **Base URL**：`http://<host>:<port>/v1`（本機預設為 `http://127.0.0.1:8741/v1`）。
- **認證**：預設關閉；若於 `/admin` 開啟 API 認證，請在 `Authorization: Bearer <key>` 帶入對應金鑰（詳見 [SERVER.md](SERVER.md) 的 "Authentication and Exposure"）。
- **查詢模型 ID**：呼叫 `GET /v1/models`，用戶端設定中的模型 ID 請務必與回傳的 `id` 完全一致。
- **協定相容**：同時支援 Chat（`/v1/chat/completions`）、Responses 與 Messages 介面，選擇你的工具原生支援的格式即可。

## 思考模式（Thinking）控制

伺服器啟動時會有全域預設（`--think on|off|auto` 與可選的預設 effort）。單次請求可透過以下任一種欄位控制：

| 欄位 | 可用值 |
| --- | --- |
| `reasoning_effort`（Chat / Responses） | `none`、`minimal`、`low`、`medium`、`high`、`xhigh`、`max` |
| `chat_template_kwargs.enable_thinking` | `true` / `false` |
| `thinking.type`（Messages 風格） | `enabled` / `disabled` |

`none`、`enable_thinking: false` 與 `disabled` 三者等價。若用戶端未傳任何欄位，則套用伺服器預設值。可用 `reasoning_budget_tokens` 限制單次思考 token 上限（詳見 [SERVER.md](SERVER.md)）。

部分框架在 UI 選擇「關閉思考」時會直接**省略** effort 欄位而非送出 `none`。只要伺服器預設也關閉（例如啟動時帶 `--think off`），省略同樣會落入伺服器的非思考預設參數。

## 採樣預設表（用戶端全省略時引擎套用的值）

| 模型／模式 | Temperature | Top-p | Top-k | Presence penalty |
| --- | --- | --- | --- | --- |
| Qwen（含 Flash-Next），思考開啟 | 1.0 | 0.95 | 20 | 0 |
| Qwen（含 Flash-Next），思考關閉 | 0.7 | 0.8 | 20 | **1.5** |
| DeepSeek（agentic） | 1.0 | 0.95 | 0 | 0 |

優先順序：**單次請求顯式值 > 伺服器啟動 CLI 參數 > 引擎內建預設**。傳 `null` 會繼承上層；顯式傳 `0` 則會被保留。思考關閉時預設 `presence_penalty: 1.5` 是刻意設計：沒有思考階段做自我修正時，需要把已經輸出過的 token 稍微往下壓，才能打斷重複吸引子（attractor）。

## 重複歷史清洗（Repeated-history washing）

當送入的對話歷史已經出現重複循環——例如相同的 assistant tool call 與一模一樣的 tool result 連續出現多次——伺服器會把整段連續重複摺疊回第一次出現，並在保留的那筆 tool result 補上一行提示（兩步一循環的 A-B-A-B 也會照樣摺疊；簽章比對會忽略每筆 call id、參數 key 順序、`description` 與尾端空白）：`"Repeated consecutively N more time(s) ... omitted by the server to break a repetition loop"`。

此機制只改寫送進引擎算繪的 prompt，不會更動用戶端保存的歷史。只有**連續且完全相同**的重複會被摺疊；system/developer 與含圖訊息絕不會被摺疊，若循環延伸至歷史尾端則會保留最後一組。若需關閉，可設定環境變數 `MBUFO_DEDUP_REPEATED_HISTORY=0`。

> 這屬於救援機制，不代表可以放任歷史繼續污染；一旦對話歷史已經累積大量循環，重開新對話的效果仍遠優於硬撐下去。

## 各用戶端設定範本

### OpenCode

在 provider 指向 MBufo，模型 `id` 照 `/v1/models` 回傳填入，**不要在模型底下放採樣 `options`**，並宣告支援的 reasoning efforts 讓 UI 切換映射到 `reasoning_effort`：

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
          // 不寫 "options" 區塊：讓引擎預設的 temperature/top_p/presence_penalty 自動生效
        }
      }
    }
  }
}
```

### DSH（Cordis harness）

在 `cordis.patch.yml` 宣告 provider 與對應的 `reasoningEfforts`；將 `off` 留空即可省略欄位並套用伺服器預設：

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

DSH 內建的 `@deepseek-ai/dsh-repeat-tool-reminder` 會在連續相同呼叫達門檻時注入提醒（不阻擋執行），建議調高提醒頻率以便盡早打斷頑固循環：

```yaml
- id: repeat-tool-reminder
  name: '@deepseek-ai/dsh-repeat-tool-reminder'
  config:
    thresholds: [2, 3, 5, 8, 12, 20, 35, 60, 100]
```

### 其他通用 OpenAI 相容 Agent

| 應該設定 | 請省略（交給引擎決定） |
| --- | --- |
| `model`（與 `/v1/models` 完全一致） | `temperature`、`top_p`、`top_k` |
| `baseURL`、若有啟用認證則帶 Bearer key | `presence_penalty`、`frequency_penalty` |
| UI 思考切換對應到 `reasoning_effort` | `repeat_penalty`、`repeat_last_n` |
| `tools`、`tool_choice`、`parallel_tool_calls` | 不必要的過小 `max_tokens` |

## 循環問題排查步驟

1. **檢查用戶端是否偷偷送出採樣參數**：確認沒有送 `presence_penalty: 0` 或在無思考時送 `top_p: 0.95`。
2. **確認思考開關訊號有效**：確認 UI 切關閉時確實對應到 `reasoning_effort: "none"` 或伺服器預設 `--think off`。
3. **重置已污染的對話**：歷史裡一旦充斥重複呼叫，直接開新對話通常最快恢復正常。
4. **加上用戶端重複呼叫警告／阻擋**：在連續 2–4 次完全相同工具呼叫時介入提醒或攔截。
5. **用原始重播比對伺服器 trace**：把採樣欄位全拿掉後重送一次該歷史，對比伺服器 log 實際套用的採樣參數。
