# Configuring Agent Clients

> **English** · [繁體中文版](AGENT_CLIENTS.zh-Hant.md) · [简体中文版](AGENT_CLIENTS.zh-CN.md)  
> Back to [README](../README.md) · See also: [Recommended Configuration, Startup & MCP Guide](RECOMMENDED_CONFIG_AND_SETUP.md) · [Model Catalog](MODEL_CATALOG.md)

MBufo serves an OpenAI-compatible HTTP API (see [SERVER.md](SERVER.md)).
Coding-agent harnesses — OpenCode, DSH, Codex, pi, Cline-style clients, and
custom agents — all talk to the same endpoint. Most agent quality problems
(looping tool calls, rambling until the token limit) trace back to the
client, not the model: a client that pins its own sampling values silently
overrides the engine's per-model, thinking-aware presets.

## Golden rules

1. **Omit sampling fields you do not specifically need.** Do not pin
   `temperature`, `top_p`, `top_k`, `presence_penalty`,
   `frequency_penalty`, or `repeat_penalty` in the client (model options,
   agent settings, or per-request bodies) unless you have tested the exact
   combination. The engine applies a tested preset per model and per
   thinking mode (see the table in [SERVER.md](SERVER.md)).
2. **Explicit values always win, including zero.** A client that sends
   `presence_penalty: 0` on every request disables the non-thinking
   anti-repetition preset below. This is the single most common cause of
   "the model loops forever when thinking is off".
3. **Keep the thinking effort consistent within a conversation.** Changing
   effort mid-conversation changes the rendered prompt prefix and forces a
   full re-prefill; pick the effort per session, not per turn.
4. **Guard loops at the client too.** Sampling presets and the engine's
   repeated-history washing (below) reduce loops, but a harness-level
   repeat guard (block or warn when the same tool call repeats) is the
   reliable last line of defense.

## Endpoint, authentication, and model discovery

- Base URL: `http://<host>:<port>/v1` (for example
  `http://127.0.0.1:8741/v1` against a local server).
- Authentication is off by default; when enabled in the server
  configuration, send the configured key as the bearer token. See
  "Authentication and Exposure" in [SERVER.md](SERVER.md).
- Discover served model ids with `GET /v1/models`. Use the exact `id`
  strings returned there in client model configuration.
- Chat (`/v1/chat/completions`), Responses, and Messages adapters are all
  served; pick whichever your harness speaks natively.

## Thinking control

The server starts with a default (`--think on|off|auto`, plus an optional
default effort). Per request, thinking can be controlled with any of:

| Field | Values |
| --- | --- |
| `reasoning_effort` (Chat/Responses) | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` |
| `chat_template_kwargs.enable_thinking` | `true` / `false` |
| `thinking.type` (Messages-style) | `enabled` / `disabled` |

`none`, `enable_thinking: false`, and `disabled` are equivalent. When the
client sends nothing, the server default applies. `reasoning_budget_tokens`
caps thinking tokens per request; see "Reasoning controls" in
[SERVER.md](SERVER.md).

Some harnesses translate a UI "thinking off" selection into *omitting* the
effort field instead of sending `none`. That is fine as long as the server
default is also off (for example `--think off`): omission then resolves to
the same non-thinking preset on the server.

## Sampling presets (what you get when you omit everything)

| Model / mode | Temperature | Top-p | Top-k | Presence penalty |
| --- | --- | --- | --- | --- |
| Qwen (incl. Flash-Next), thinking | 1.0 | 0.95 | 20 | 0 |
| Qwen (incl. Flash-Next), thinking off | 0.7 | 0.8 | 20 | **1.5** |
| DeepSeek (agentic) | 1.0 | 0.95 | 0 | 0 |

Precedence: explicit request value > explicit server CLI option > preset.
Null request values inherit; explicit zeros are preserved. The thinking-off
presence penalty of 1.5 is deliberate: without a reasoning phase, the model
has no self-correction pass, so already-generated tokens are pushed down to
break repetition attractors. Pinning `presence_penalty: 0` (many harnesses
send a default of 0 when a model entry declares it) turns that protection
off and is a known loop trigger.

If you must override, override deliberately and test looping behavior, for
example with a repeated identical tool call in history (see below).

## Repeated-history washing

When a request arrives whose history already contains a repetition loop —
the same assistant tool call and its identical result repeated consecutively
many times — the server collapses each such run to its first occurrence and
appends a note to the kept tool result (a verbatim two-step cycle,
A-B-A-B, collapses the same way; signatures ignore per-call ids,
argument key order, `description` labels, and trailing whitespace) ("Repeated consecutively N more
time(s) ... omitted by the server to break a repetition loop"). This
rewrites only the prompt the engine renders; the client's stored history is
unchanged. Only *consecutive* exact repeats collapse (non-consecutive
repeats may be legitimate), system/developer turns and image messages are
never collapsed, and a run that reaches the end of the history keeps its
last unit.

Disable with `MBUFO_DEDUP_REPEATED_HISTORY=0` in the server environment.

This is a rescue mechanism, not a license to loop: a session whose history
is already polluted works better restarted fresh than continued.

## Client recipes

### OpenCode

Point a provider at the server and declare the model id exactly as
`/v1/models` reports it. Leave sampling out of the model `options` so the
engine presets apply; expose reasoning efforts so the UI thinking toggle
maps onto `reasoning_effort`:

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
          // No "options" block: temperature/top_p/presence presets apply.
        }
      }
    }
  }
}
```

### DSH (Cordis harness)

Declare the provider in the patch layer (`cordis.patch.yml`). Map the UI
thinking levels onto wire efforts; `off` with an empty value omits the
effort, so the server default applies. Set the provider-level `reasoning`
to the level new sessions should start at:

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

DSH ships an advisory repeat guard (`@deepseek-ai/dsh-repeat-tool-reminder`)
that injects a warning after N consecutive identical calls. It never blocks.
For non-thinking local models, pair it with a blocking guard if your harness
offers one, and escalate the reminder instead of the defaults so a stubborn
loop keeps getting fresh warnings:

```yaml
- id: repeat-tool-reminder
  name: '@deepseek-ai/dsh-repeat-tool-reminder'
  config:
    thresholds: [2, 3, 5, 8, 12, 20, 35, 60, 100]
```

### Generic OpenAI-compatible agents

| Set | Omit (let the engine decide) |
| --- | --- |
| `model` (exact id from `/v1/models`) | `temperature`, `top_p`, `top_k` |
| `baseURL`, bearer key if auth is on | `presence_penalty`, `frequency_penalty` |
| `reasoning_effort` mapping for your thinking UI | `repeat_penalty`, `repeat_last_n` |
| `tools`, `tool_choice`, `parallel_tool_calls` as needed | `max_tokens` beyond what your UX requires |

## Troubleshooting loops

1. **Check for pinned sampling in the client.** A model entry or agent
   template that sends `presence_penalty: 0` or `top_p: 0.95` with thinking
   off defeats the preset. Remove the pin and retry.
2. **Check the thinking signal.** Confirm `reasoning_effort: "none"` (or
   your harness's off state) actually resolves to non-thinking on the
   server; the startup/request logs report the effective preset.
3. **Reset polluted sessions.** Once a history contains many identical
   call+result pairs, start a new session even though the engine collapses
   consecutive repeats — the client still stores and replays the full
   history, and non-consecutive repeats survive.
4. **Add a client-side repeat guard.** Warn or block after a small number
   (2–4) of consecutive identical tool calls. Advisory reminders alone are
   ignored by some non-thinking models.
5. **Verify with a replay.** Send the looping history once with sampling
   fields removed; if the model still repeats within a single response,
   the server trace shows the effective sampling for that request —
   compare it against the preset table above.
