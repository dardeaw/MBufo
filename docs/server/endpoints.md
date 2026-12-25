# Server Endpoints & API Adapters

> Back to [Server Overview](../SERVER.md)

## Endpoint Set

### Text endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/v1/models` | List loaded model aliases and capabilities |
| `POST` | `/v1/responses` | Text/images, structured output, optional SSE streaming |
| `POST` | `/v1/chat/completions` | Main chat, streaming, image and tool API |
| `POST` | `/v1/completions` | Optional legacy text completion adapter |
| `GET` | `/health` | Process liveness and GPU context (aliases: `/v1/health`, `/healthz`) |
| `GET` | `/ready` | Model and backend readiness (aliases: `/v1/ready`, `/readyz`) |
| `GET` | `/metrics` | Prometheus-format operational metrics (text LLM serving only) |

### Other model services

| Method | Path | Condition |
| --- | --- | --- |
| `POST` | `/v1/embeddings` | Not implemented (501) |
| `POST` | `/v1/audio/transcriptions` | An STT implementation is compiled and loaded |
| `POST` | `/v1/audio/speech` | A TTS implementation is compiled and loaded |
| `POST` | `/v1/images/generations` | Qwen-Image-2.1 image serving is configured |
| `POST` | `/v1/images/edits` | Qwen-Image-2.1 image serving is configured |
| `POST` | `/v1/videos` | A validated operator-supplied MiniMax H3 checkpoint is configured |
| `GET` | `/v1/videos/{id}` | MiniMax H3 video serving is configured |
| `GET` | `/v1/videos/{id}/content` | The requested MiniMax H3 job completed |
| `DELETE` | `/v1/videos/{id}` | MiniMax H3 video serving is configured |

Use `mbufo serve image --model SNAPSHOT_DIR` for
[Qwen-Image-2.1](../models/qwen-image-2.1/README.md). Generation accepts JSON;
editing accepts multipart PNG/JPEG references. Both return base64 PNG data
and work through llama-swap's image routes.

Qwen3-TTS serving is enabled with a dedicated model process. All three 12Hz
1.7B variants are supported; the variant is detected from the checkpoint's
`tts_model_type` and determines both the advertised model id and the request
fields that are required:

```sh
./result/bin/mbufo serve --port 8080 tts \
  --model /persist/models/audio/Qwen3-TTS-12Hz-1.7B-CustomVoice
```

Start ASR separately with `mbufo serve asr --model DIR`. Both speech
commands accept `--model`, `--context`, and `--served-model-name`, plus the
shared HTTP options. Context defaults are 4096 for TTS and 1024 per chunk
for ASR. Route separate model processes through llama-swap when one public
API URL should offer both synthesis and transcription.

| Variant | Model id | Voices | Additional required fields |
| --- | --- | --- | --- |
| CustomVoice | `qwen3-tts-12hz-1.7b-customvoice` | `talker_config.spk_id` names | `voice` |
| VoiceDesign | `qwen3-tts-12hz-1.7b-voice-design` | `voice-design` | `instructions` |
| Base | `qwen3-tts-12hz-1.7b-base` | `voice-clone` | `reference_audio`, plus `reference_text` unless `voice_clone_mode` is `speaker_embedding_only` |

`GET /v1/audio/voices` lists the advertised voices. CustomVoice exposes the
speaker names in `talker_config.spk_id`, while VoiceDesign and Base expose a
single placeholder name because their timbre comes from `instructions` or
`reference_audio` per request.

A Base checkpoint can additionally advertise operator-registered named voices,
so clients select a speaker by name instead of uploading a reference clip on
every request:

```sh
./result/bin/mbufo serve tts \
  --model /persist/models/audio/Qwen3-TTS-12Hz-1.7B-Base \
  --voice narrator_eng=/persist/models/audio/clear-english-voice.wav \
  --voice narrator_ita=/persist/models/audio/clear-italian-voice.wav
```

`--voice NAME=PATH` is repeatable. The reference transcript comes from
`--voice-text NAME=<transcript or path>`, which is also repeatable and may
appear before or after its matching `--voice`:

```sh
./result/bin/mbufo serve tts \
  --model /persist/models/audio/Qwen3-TTS-12Hz-1.7B-Base \
  --voice narrator_ita=/persist/models/audio/clear-italian-voice.wav \
  --voice-text "narrator_ita=Questo racconto e' cresciuto..." \
  --voice narrator_eng=/persist/models/audio/clear-english-voice.wav \
  --voice-text narrator_eng=/persist/models/audio/clear-english-voice.txt
```

A `--voice-text` value that names an existing file is read for its contents;
anything else is used as the transcript itself. Resolution order is
`--voice-text`, then a `.txt` sidecar beside the WAV
(`clear-english-voice.txt` for the example above), and with neither the preset
falls back to `speaker_embedding_only` cloning, which needs no transcript.

`--voice-lang NAME=LANGUAGE` binds a language to a voice. It supplies the
default when a request omits `language`, so a caller naming an Italian voice
does not have to repeat it -- without this the request would fall back to the
global `english` default and synthesize the voice in the wrong language. An
explicit request `language` still wins, so a voice can be driven in another
language deliberately.

A transcript that does not match its reference audio is worse than no
transcript: synthesis runs to the `max_new_tokens` cap, so a short input can
return several minutes of unusable audio. Preset names join
`voice-clone` in `/v1/audio/voices`, and a request naming a preset must not
also send `reference_audio`, `reference_text`, or `voice_clone_mode` --- the
preset already supplies them. Presets require a Base checkpoint; CustomVoice
selects a trained embedding and VoiceDesign is driven by `instructions`, so
neither has anything to apply them to.

`POST /v1/audio/speech` accepts `model`, `input`, `voice`, `response_format`,
`speed`, `language`, `instructions`, `seed`, `max_new_tokens`, `greedy`,
`stream_format`, talker `temperature`/`top_k`/`top_p`/`repetition_penalty`, and
predictor `subtalker_dosample`/`subtalker_temperature`/`subtalker_top_k`/`subtalker_top_p`.
Base additionally accepts `reference_audio`, `reference_text`, `voice_clone_mode`.
Unknown fields are rejected. `response_format` supports buffered `wav` and
streaming `pcm`; `stream_format: "sse"` emits OpenAI audio events with base64
PCM. `speed` supports `1.0` only; input is capped at 16384 UTF-8 bytes and
`max_new_tokens` at 8192 (default 3000). Output is 24 kHz mono 16-bit PCM.

`GET /v1/audio/speech/stream` upgrades to the vLLM-Omni incremental-text
WebSocket protocol. [TTS streaming examples](../models/qwen3-tts/README.md#sampling-and-streaming)
cover per-session configuration, audio events and optional sentence/clause
segmentation. Output streaming does not change model prompt construction.
HTTP/1.1 streams use chunked transfer encoding; failed generation omits the
terminal chunk so clients can detect truncated audio. SSE also reports an error
event, while WebSocket speech reports an error without `audio.done`.

Qwen3-ASR serving uses its own model process:

```sh
./result/bin/mbufo serve asr \
  --model /var/llms/huggingface/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots/<revision>
```

`POST /v1/audio/transcriptions` accepts OpenAI-compatible multipart fields
`file`, `model`, `language`, `prompt`, `response_format`, `temperature`, and
`max_tokens`, and `stream`. The native route is deterministic (`temperature=0`)
and supports `json`, `text`, and `verbose_json`. `stream=true` with JSON emits
OpenAI transcript delta/done events. Long uploads are split within model
capacity; `max_tokens` applies per chunk. Timestamp requests are rejected.

`GET /v1/realtime?intent=transcription` upgrades to OpenAI's manual-commit
transcription WebSocket interface. [ASR streaming examples](../models/qwen3-asr/README.md#streaming)
describe PCM format, append/commit/clear, event IDs and limits. WebSockets use
the same bearer authentication and connection limits as HTTP. Messages are
bounded to 4 MiB, queued input to 8 MiB/128 messages, and unconsumed output to
a five-second socket timeout. Native generation observes close/disconnect;
no per-server streaming flag or extra model is required.

The MiniMax H3 subset follows the asynchronous OpenAI-style video resource
shape and is versioned independently as `mbufo.video-api.v1`. Its supported
fields, frozen presets, queue behavior, and deliberate conditioning
omissions are documented in the [H3 upstream contract](../models/minimax-h3/QUALITY.md).
Create requests accept both `application/json` and OpenAI-client-compatible
`multipart/form-data`; duplicate form fields, malformed boundaries, unsupported
media types, and reference-image parts fail explicitly.
H3 accepts `seconds` as a JSON number or string (including multipart), at
`512x512` or `1344x768`. Durations from 5 seconds are converted to 24-fps frames
and rounded up to the official VAE grid (`17n + 5`), within upstream's
15-second ceiling: 5 → 124 frames, 10 → 243, 14 → 345. The maximum is
`14.375` seconds (345 frames); `15` would round to 362 frames and is rejected,
as upstream does. An explicit `mbufo.frames` must match the aligned duration.
The one-second/22-frame diagnostic extension remains available.
The encoder accepts at most 4,096 tokens after tokenization and normalization.
There is no 4,096-byte prompt limit. HTTP request bodies remain bounded by
`--max-request-bytes`; token-limit violations fail the asynchronous job before
prompt-encoder weights or activations are allocated.
The bounded worker retains prompt text only in volatile queued or active
request memory, persists only its SHA-256 digest, and wipes both source and
active string storage after transfer and completion. Completed MP4s are probed
for H.264/AAC codec, geometry, rates, duration, and A/V synchronization before
atomic publication.

## Responses API Subset

`POST /v1/responses` accepts `model`, `input` as text or message arrays,
`instructions`, `max_output_tokens`, `stream`, `reasoning.effort`,
`text.format`, `tools`, `tool_choice`, `parallel_tool_calls`, and the shared
sampling controls. Message content supports
`input_text` and `input_image` with an `image_url` (HTTPS or a data URL).
Image uploads accept PNG, JPEG and WebP. Base64 data URLs also accept
`image/jpg`, mixed-case media types/`base64`, and parameters such as `name=`.
Clients supply the complete conversation, including prior MBufo `output` items
when retaining reasoning. Replay `function_call` items with their `call_id`,
then supply `function_call_output` items using the same ID. Function tools use
the flat `{type:"function",name,parameters,strict}` shape. The Responses API
also defines hosted tool types (`web_search`, `file_search`, `code_interpreter`,
`mcp`, ...) that only OpenAI can execute; they are accepted and skipped so
the function tools still reach the model. A `namespace` entry is not hosted:
it groups client-executed function tools for organization only, and its
functions are flattened into the function list. Their `function_call` items
keep the plain `name` and add the owning `namespace`, so clients can route
them. Function names that collide across namespaces or with top-level
functions are rejected. Mid-conversation `system` and `developer` message
items are accepted as in Chat Completions. Standard Responses request fields
with
no native effect are accepted and ignored so conforming clients interoperate
(for example Codex): `include`, `reasoning.summary`, `text.verbosity`,
`client_metadata` and `prompt_cache_key`.
`store` and `background` must be false when present; server-side conversations
and `previous_response_id` remain unsupported.

Function-call output accepts either a text string or an array of `input_text`
and `input_image` parts. Images stay inside the corresponding tool result;
image-only output and interleaved text/images are supported. Historical
`custom_tool_call` items and their `custom_tool_call_output` use the same
association and output parts; the custom call's free-form `input` is retained
as literal tool-history data. This does not enable custom-tool generation.
Chat Completions also accepts `image_url` parts in `role:"tool"` content.
Existing text-string outputs keep their prompt representation. Images remain
unsupported in assistant/system/developer messages. Image resolution is
model-owned: `detail` accepts `auto`, `low`, `high` and `original`, and all of
them behave as `auto`. File IDs and `input_file` parts remain unsupported.

Responses report `incomplete` with reason `max_output_tokens` when generation
hits its limit. Otherwise they report `completed`. `stream: true` sends typed
SSE events with consecutive `sequence_number` values: lifecycle, output items,
text/reasoning deltas and terminal status. Local reasoning is exposed as
`reasoning` items with `summary_text`; visible answers use `output_text`.
Disconnects cancel generation through the same scheduler as Chat Completions.

The official [OpenAI Python SDK](https://github.com/openai/openai-python) is
included in `nix develop`. Use the model name from `/v1/models`
(for example, `qwen` with `--served-model-name qwen`):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
for event in client.responses.create(
    model="qwen", input="Hello", store=False, stream=True
):
    if event.type == "response.output_text.delta":
        print(event.delta, end="", flush=True)
    elif event.type == "response.failed":
        raise RuntimeError(event.response.error.message)
```

The other compatibility routes are deliberately limited:

| Route | Supported request | Output limit |
| --- | --- | --- |
| `/v1/completions` | One prompt string, buffered or SSE completion | `max_tokens` |
| `/v1/messages` | Text, image, thinking and tool blocks, optional text system instructions and custom tools; buffered or SSE | `max_tokens` |
| `/completion` | One prompt string, non-streaming completion | `n_predict` |

All four routes validate the loaded model, positive integer limits and shared
sampling controls. `/completion` rejects streaming; all reject multiple
candidates. Streamed Messages send Anthropic SSE events: `message_start`,
`content_block_start`/`content_block_delta`/`content_block_stop` for
`thinking` (`thinking_delta`), `text` (`text_delta`) and `tool_use`
(`input_json_delta`) blocks, then `message_delta` with `stop_reason` and the
complete usage, and `message_stop`. `message_start` reports zero usage because
prompt accounting is final only at the end. A failure after the headers sends
an `error` event. Responses and Messages honor the server's thinking defaults.
Messages accepts `thinking.type` (`enabled`, `adaptive` or `disabled`);
`adaptive` keeps the server's thinking default. With `enabled`,
`budget_tokens` caps the reasoning (see Reasoning controls), and the answer
follows. The effort stays the server's unless `output_config.effort`
sets it. Reasoning is returned as a `thinking` block
before the `text` block, with an empty `signature`, for every accepted
`thinking.display` (`summarized`, `omitted` or `updates`). Replay assistant
`thinking` blocks unchanged so later turns reuse the cached prompt.
`output_config.effort` (`low`, `medium`, `high`, `xhigh` or `max`) sets the
reasoning effort used while thinking is on; it never enables thinking. Other
`output_config` members are rejected. Messages maps custom `tools`
(`input_schema`) and `tool_choice` (`auto`, `any`, `tool`, `none`, with
`disable_parallel_tool_use`) onto the Chat tool path, so framing, schema
constraints and cache reuse match Chat Completions. Calls are returned as
`tool_use` blocks with `stop_reason: "tool_use"`; replay them unchanged with
the following `tool_result` blocks. Server tools such as `web_search` are
rejected. Messages accepts `image` blocks in user turns and in `tool_result`
content, with a `base64` source (PNG, JPEG or WebP) or an HTTPS `url` source,
under the same limits and model requirements as Chat Completions images;
images in assistant turns, `file` sources and `document` blocks are rejected.
Completions routes accept `stop`;
Messages accepts `stop_sequences`. Responses has no stop-sequence field.
`POST /v1/messages/count_tokens` accepts the same text, images, system, thinking and
tool history as Messages and returns `{"input_tokens": N}` after rendering the
model's chat template. `max_tokens` is optional; `stream: true` is rejected.
The count includes cached prompt tokens and does not generate, prefill or
change the conversation cache. Prompts may exceed the configured execution
context so clients can size them before trimming; generation still enforces
the context limit. Images use the same resizing and visual token expansion as
generation, without running the vision encoder; the matching projector must
be loaded. Models without image support reject image counts with 400.
Backends without chat counting support return 501. `/infill` still returns 501 because
suffix-conditioned infill is not implemented.

Raw Completions accepts `stream: true` and
`stream_options: {"include_usage": true}`. The final usage event reports prompt,
cached and completion token counts before the `[DONE]` sentinel. Local benchmark
clients can set `ignore_eos: true` to generate exactly `max_tokens`; context
capacity remains the hard limit. Chat Completions, Responses, Messages and
`/completion` reject `ignore_eos`: Raw Completions owns the fixed-length
contract. `GET /v1/models` reports that configured limit as `context_length` on
the loaded text model.

`ignore_eos` measures decode past the model's stop tokens, which speculative
backends do not accelerate: verification ends its accepted run at every EOS it
emits, so each crossing clips the draft window. Expect decode near the
autoregressive rate in that region, not the rate the same model reaches on an
ordinary continuation.

## Chat Completions Adapter

`POST /v1/chat/completions` accepts the common compatibility subset:

- `model`
- `messages`: `system` and `developer` messages may appear at any position.
  Agent clients such as Codex send them mid-conversation after context
  compaction or when session settings change. DeepSeek renders them in place.
  Qwen's template accepts only one leading system turn, so Qwen models hoist
  them into it in their original relative order. That changes the prompt head:
  the request that introduces such a message is prefilled again, and later
  requests that keep it reuse the whole prompt
- `max_tokens` or `max_completion_tokens`
- `temperature`
- `top_p`
- `seed`
- `stop`: null, one string, or an array of up to four strings
- `stream`
- `stream_options.include_usage`
- `return_progress` (see [Prompt progress](#prompt-progress))
- `tools` and `tool_choice` when supported. Function tools accept the nested
  Chat Completions shape and the flat Responses-style `{type,name,parameters}`
  shape. Missing or null `parameters` become `{}`. `parametersJsonSchema` is
  accepted as an alias for `parameters`. Flat definitions retain all function
  fields, including `strict`. A function name holds 1-64 printable ASCII
  characters and may use any of them except a space, `<`, `>`, `"` and `\`,
  which frame a rendered call; dotted and namespaced names such as
  `github.create_issue` are accepted. OpenAI itself documents a narrower set
  for this field, so a name outside `[A-Za-z0-9_-]` is portable to mbufo but not
  to every OpenAI-compatible service. Historical names in assistant
  `tool_calls` and Responses `function_call` items are preserved verbatim,
  including Unicode and names absent from the current tools. This does not
  authorize new calls to them. History still requires a non-empty string name and
  JSON-object arguments; embedded NUL names are unsupported. Malformed history
  and invalid declarations return 400 before generation.
- shared top-k, min-p, repeat, frequency and presence sampling controls

Streaming objects use `chat.completion.chunk` and end with the compatibility
sentinel expected by common clients.

### Prompt progress

Streaming `/v1/chat/completions`, `/v1/completions` and `/v1/responses` requests accept
llama-server's `return_progress: true`. Before the first token, the stream
carries chunks with an empty delta (Chat) or empty text (Completions) and a
top-level `prompt_progress` object:

```json
{"prompt_progress": {"total": 4096, "cache": 1024, "processed": 2048, "time_ms": 850}}
```

`processed` includes cached tokens; a full cache hit reports `processed == total`.
`time_ms` measures prompt-processing wall time. Updates follow prefill chunks;
a slow client receives only the newest pending update. Responses uses
`response.in_progress` events. Omitted, false or null disables progress;
other non-boolean values return 400. Buffered requests ignore the flag.
Disabled progress adds no progress queue updates or consumer wakeups.

The adapter must not implement a second inference path. It converts messages
into the same prompt and sampling structures used by `/v1/responses`.

Frequency and presence penalties count every committed token generated in the
current request, excluding its prompt. Repetition penalties use `repeat_last_n`
and may include prompt tokens. Setting that window to zero disables only the
repetition penalty. Speculative rejection discards tentative counts; seeded
sampling replay retains independent request histories.

API ranges: temperature `[0, 2]`, top-p/min-p `[0, 1]`, frequency/presence
penalties `[-2, 2]`. Top-p zero keeps the highest-probability token (or
`min_keep` tokens). Setting temperature to zero retains configured penalties;
omitted controls keep their model/CLI defaults.

Tool calls are emitted only for declared functions when `tool_choice` allows
calling tools. With `auto`, ordinary text and reasoning remain allowed; once a
call starts, decoding constrains its name and argument format. As in llama.cpp,
a DeepSeek call block ends the output: parallel calls share one block, and no
text follows it. Other DeepSeek output, including client call markup written in
place of a native call, is returned as content. Non-strict tools
keep optional arguments optional. Open nested objects retain native syntax and
declared requirements/types, including nested fields; unsupported schema
keywords remain guidance. Unsupported property-admitting rules, including
conditional branches, leave those objects open without discarding declared
requirements. Union and untyped arguments keep the native syntax, as in
llama.cpp: when the union admits strings the value is raw text, and its typed
alternatives (such as `null` or an object) are tried before the string, so Qwen
cannot return the literal string `"null"` for a string/null union.
A model with a native call syntax (Qwen, DeepSeek) never switches to a JSON
envelope, whatever the schema, strict flag or tool choice: as in llama.cpp
`common/parsers/qwen3-coder.cpp` and `deepseek.cpp`, every call uses the chat
template's syntax and no instruction is added to the prompt. Native tags enforce
what they can carry. A string parameter whose `pattern` cannot be enforced is
raw text; other values follow the supported parts of their schema, or any JSON
value of their types when nothing can be enforced. Qwen tags carry no type, so
Qwen generates declared parameters only; DeepSeek's `string` flag also carries
wildcard fields. A value that must contain the native closing tag cannot be
written natively. Only runners without a native syntax use the JSON envelope.
Historical calls render typed argument values with the chat template's
`tojson` spelling (`", "` and `": "` separators, raw UTF-8), as llama.cpp's
Jinja runtime does. Cache reuse requires identical tokens; normalizing an
assistant's formatting can require replaying that suffix.
Constrained JSON keys follow schema order, with additional
keys last. Impossible strict schemas are rejected before generation.
`tool_choice: "required"` and named choices constrain decoding to a declared
call, with the same argument syntax as `auto`. Where
the backend cannot constrain sampling, an unmet `required` choice still returns
`tool_choice_unsatisfied` (HTTP 502, or an SSE error after streaming starts).
Stops and token limits terminate normally. Responses streams may retain a partial
call with `status: "incomplete"`; clients must execute only completed calls.
With no tools or `tool_choice:"none"`, tool markers are ordinary text and do
not interrupt reasoning or delay streaming.

Stop sequences match accepted output bytes, including reasoning and tool
markup, before streaming or response parsing. Partial prefixes are buffered;
matched sequences and subsequent text are excluded. OpenAI reports
`finish_reason: "stop"`; Messages reports `stop_reason: "stop_sequence"` and
the matched `stop_sequence`. EOS and length limits flush unmatched prefixes.
Interrupted tool calls are omitted; complete preceding calls are retained.
Usage includes the token completing the match. Each request has independent
matching state, including speculative batches; caches retain only correctly
labelled executed model state. Stops must be nonempty, at most 4 KiB each and
16 KiB combined. Messages allows up to 64 sequences.

Nullable Chat Completions defaults retain server settings, including sampling
and token limits. Empty `logit_bias`,
`response_format: {"type":"text"}` and `modalities: ["text"]` are accepted.
Token biases and audio output remain unsupported and return explicit errors.

Generated-token log probabilities are reported when requested. Chat
Completions takes `logprobs: true` with `top_logprobs` (0-20, default 0:
only the selected token); the choice's `logprobs.content` lists each
generated token with its log probability, byte array, and the top
alternatives. Completions and Responses take integer `logprobs` (0-20);
Completions returns `tokens`, `token_logprobs`, `top_logprobs` and
`text_offset`, Responses returns per-token entries in the output text
part. Streaming repeats the same shapes per chunk; the terminal stop
token is not included. Values above 20, non-boolean Chat `logprobs`, or
`top_logprobs` without `logprobs: true` are rejected.

llama.cpp sampler fields that mbufo does not implement (`mirostat`,
`mirostat_tau`, `mirostat_eta`, `typical_p`, `tfs_z`, `dynatemp_range`,
`dynatemp_exponent`, `top_n_sigma`, `xtc_probability`, `xtc_threshold`,
`dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n` and
`dry_sequence_breakers`) are ignored when absent, `null` or set to a value that
leaves llama.cpp's sampler chain unchanged: `mirostat <= 0`,
`typical_p >= 1`, `dynatemp_range <= 0`, `top_n_sigma <= 0`, XTC with a
clamped probability of 0 or a clamped threshold above 0.5, DRY with
`dry_multiplier` or `dry_penalty_last_n` 0. `tfs_z` (llama.cpp no longer
has TFS), the Mirostat rates and `dynatemp_exponent` take any number. A value
that would activate one of these samplers returns `unsupported_sampling`; a
non-numeric value, a `dry_allowed_length` or `dry_penalty_last_n` outside
`[0, 2147483647]` or an empty `dry_sequence_breakers` returns
`invalid_sampling`.

### Structured output

Chat Completions accepts `response_format: {"type":"json_object"}` or
`{"type":"json_schema","json_schema":{"name":"Reply","strict":true,"schema":…}}`.
Responses uses `text: {"format":{"type":"json_schema","name":"Reply","strict":true,"schema":…}}`.
The official SDK supports typed parsing and streaming through
`client.chat.completions.parse/stream(response_format=Model)` and
`client.responses.parse/stream(text_format=Model)`.

Constraints apply before target sampling in AR, DFlash2, MTP and DSpark, including
streaming, images and concurrent requests. Reasoning stays separate from JSON
and counts toward the output budget. Changing the schema changes the cache prefix.

Every schema and tool grammar uses one token vocabulary per loaded model.
MBufo prepares it automatically while the model loads, before readiness, and
every constrained request reuses it. This moves a one-time CPU cost from the
first constrained request to startup (Flash-Next: 248,320 tokens, about 30 ms).
The vocabulary stays resident even if no request is constrained. The startup
line `event=structured_output_prepared` reports `vocabulary_tokens`, `prepare_ms`
and `rss_delta_kib`. Runners without structured output skip preparation and
retain ordinary text serving; vocabulary build errors still fail startup.
Grammars and their masks are unchanged.

`</think>` ends reasoning before constrained JSON. Native tools also accept an
unquoted function header as the boundary when the model omits `</think>`.
Bare marker mentions and quoted examples remain reasoning; markers inside
arguments remain data. Buffered and streamed Chat Completions and Responses
use the same boundaries.

Parse the returned content: leading whitespace is valid JSON, and stops or token
limits can leave it incomplete. `finish_reason: "stop"` includes matched stop
sequences and does not guarantee complete JSON. Token limits return `"length"`
in Chat or `status: "incomplete"` with reason `max_output_tokens` in Responses.

Supported: objects, arrays, nullable types, `enum`/`const`, `anyOf`, recursive local
`$ref`/`$defs`, numeric bounds/`multipleOf`, string patterns/lengths/formats and
array length bounds. Formats include date/time, duration, email, hostname,
IP addresses and UUID.

The root must resolve to an object. As in llama.cpp, an object that declares
`properties` admits no other keys unless `additionalProperties` is `true` or a
schema for their values; extra keys then follow the declared properties. An
object without `properties` admits any keys unless `additionalProperties` is
`false`. Strict schemas require every property (use null for optional values).
Tool parameter schemas keep their separate rules below.
Unsupported keywords, external references and unusable cycles are rejected.
Schemas are limited to 2 MiB, 5,000 properties, 1,000 enum values and 120,000
characters in names and enum/const strings. Patterns use ECMA-262 Unicode
semantics; lookbehind, backreferences, inline flags and unbounded repetition
of assertions are unsupported.

Function `strict:true` constrains tool arguments independently of the response
schema. Chat Completions and Responses preserve the supplied parameter schema
when `strict` is omitted, `null` or `false`, matching llama.cpp's schema
handling. Optional fields stay optional; MBufo does not add them to `required`
or force the model to invent default values. To require every field, list them
in `required` and use `strict:true` with a closed object schema.
With `tool_choice: "auto"`, the model may call a tool or give a final answer;
the response schema constrains the latter. Use `"none"` for JSON answers only,
`"required"` to force a call, or select a named function.
`"required"` and a named function constrain decoding regardless of tool
strictness; `parallel_tool_calls:false` allows at most one call and constrains
it likewise. Interrupted calls are omitted.

References: [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create),
[function calling](https://developers.openai.com/api/docs/guides/function-calling),
[structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs),
[JSON Schema patterns](https://json-schema.org/draft/2020-12/json-schema-validation#name-pattern)
and [llama.cpp grammar sampling](https://github.com/ggml-org/llama.cpp/blob/68d9053afd4f4d0752ced6187585f862355a40be/common/sampling.cpp).
Verify with `tests/functional/openai_sdk.py --suite tools`,
`--suite structured` or `--suite structured-limits`
(add `--vision` for an image-capable server).

## Model Discovery

`GET /v1/models` lists the configured text model and ready audio/video
services. Entries provide `id`, `object`, `created` and `owned_by`; the text
entry also provides `context_length` and `architecture.input_modalities`: `["text"]`
for text-only serving or `["text", "image"]` when a vision encoder is loaded.
Image support reflects the loaded projector, not the model name; launching a
vision-capable model without its projector advertises text only. Audio/video
entries describe their capability. Send the returned model ID in requests.
Repeat `--served-model-name` to list the text model under several IDs; the
first is primary, and responses report the ID the request named. Text
requests naming another model return 404.

## Errors

Return an OpenAI-style error object:

```json
{
  "error": {
    "message": "Unsupported field: audio",
    "type": "invalid_request_error",
    "param": "audio",
    "code": "unsupported_parameter"
  }
}
```

Use appropriate HTTP status codes:

- `400` invalid request or unsupported field
- `401` missing or invalid configured bearer token
- `404` unknown model or endpoint object
- `409` incompatible session state
- `413` request or prompt too large
- `429` admission queue full or rate limit exceeded
- `499` internally recorded client cancellation
- `500` internal failure
- `503` model or backend unavailable, or GPU context lost (`device_lost`)

Generation stops at the request budget or context capacity and reports a
length finish reason when either limit is reached.
