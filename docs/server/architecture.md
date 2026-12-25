# Server Architecture & Request Model

> Back to [Server Overview](../SERVER.md)

## Purpose

The server exposes a focused OpenAI-compatible API while keeping inference,
scheduling, and device execution in the C++ process. Compatibility is a
versioned contract: supported fields behave as documented, and unsupported
fields return explicit errors.

Chat Completions is the main API, including streaming, images and tools.
Responses supports text, images and function tools with optional streaming.
Anthropic Messages supports text, images and custom tools.
The reference protocols are:

- https://developers.openai.com/api/reference/resources/responses/methods/create/
- https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/
- https://developers.openai.com/api/reference/resources/models/methods/list/
- https://platform.claude.com/docs/en/api/handling-stop-reasons
- https://developers.openai.com/api/docs/guides/streaming-responses

The local server does not need to reproduce OpenAI-hosted storage, billing,
organization, or account behavior.

The only supported production platform is Linux x86-64 on Strix Halo.

## Implementation

The C++20 runtime uses bounded HTTP/1.1 requests, one connection worker per
request, and a separate inference scheduler. Connections close after each
response. Chat Completions and Responses support Server-Sent Events; socket closure
propagates cancellation to the scheduler. JSON parsing rejects duplicate keys,
invalid numbers and nesting beyond 128 containers.

Python may be used for development tools and API conformance tests, but it must
not be required to serve requests.

## Single Executable and Model Configuration

The deployed product is one `mbufo` executable. Supported model graphs,
tokenizers and HIP kernels are compiled into it.

The executable provides subcommands rather than separate inference binaries:

```text
mbufo serve
mbufo chat
mbufo prompt
mbufo video
mbufo transcribe
```

`chat` and `prompt` are transport adapters over the same scheduler and may
either load the runtime directly or connect to a running server. `video`
executes the direct MiniMax H3 route used by the asynchronous video worker.
`transcribe` executes the native Qwen3-ASR-1.7B route used by the synchronous
audio transcription endpoint.
Their detailed contracts are defined in [Command-Line Interface](../CLI.md) and
[MiniMax H3 upstream contract](../models/minimax-h3/QUALITY.md).

### HIP execution

Qwen HTTP requests share one immutable `QwenGpuModel` containing the mapped
weights and tokenizer. Each request leases a preallocated `QwenGpuExecutor`
with independent KV, recurrent, graph, activation, and logit state.
`--sessions N` controls the bounded execution session pool, not the number of
remembered conversations. Checkpoints have separate entry and memory limits;
see [KV cache](../kv-cache/architecture.md#limits). The scheduler batches ready
requests when the model runner supports their execution mode.

Text serving defaults match llama.cpp for context and generation length:

| Setting | Default |
| --- | --- |
| `--context` | `0`: native context from model metadata, per session |
| `--enable-yarn` | Off; Flash-Next and Qwen4 require it for `--context` above the model's native context (262144 / 1048576) |
| `--max-tokens` | `-1`: until EOS or remaining context is exhausted |
| `--sessions` | `1` |
| Thinking / reasoning effort | Enabled; Qwen `xhigh`, DeepSeek `high` |

Qwen chat prompts are bounded by the session context, not a fixed size: the
rendered template may use up to 128 bytes per context token (at least 1 MiB).

Clients can set a positive `max_tokens` / `max_completion_tokens` (Chat
Completions) or `max_output_tokens` (Responses). These include reasoning tokens.
Omitting the field uses the server default. A response cannot exceed remaining
context; exhaustion reports `length` or `incomplete`, without discarding earlier
conversation tokens. Reduce `--context` or `--sessions` if their state exceeds
available memory.

Text sampling follows each model's recommended defaults in `serve`, `prompt`
and `chat`. Explicit request values override explicit server options, which
otherwise inherit the effective thinking preset. Null request values inherit
where supported; explicit zero values, including `top_p: 0`, are preserved.
The startup sampling log reports server defaults; requests can override each
setting independently, including when changing thinking mode.

| Model / mode | Temperature | Top-p | Top-k | Presence penalty |
| --- | --- | --- | --- | --- |
| DeepSeek V4 Flash 0731 (agentic) | 1.0 | 0.95 | 0 | 0 |
| Qwen3.8 27B / Flash-Next, thinking | 1.0 | 0.95 | 20 | 0 |
| Muse Glimmer 1.5 | 1.0 | 0.95 | 64 | 0 |
| Inkling-2-Mini | 1.0 | 1.0 | 0 | 0 |
| Mistral 5 Nano (min-p 0.005) | 1.0 | 1.0 | 0 | 0 |
| Qwen3.8 27B / Flash-Next, thinking off | 0.7 | 0.8 | 20 | 1.5 |

Unless noted, min-p and frequency penalty default to zero; repetition penalty is 1.0.
AR and DFlash2/MTP/DSpark use the same target defaults.
Use `--temperature 0` or request `"temperature": 0` for greedy
output; `bench` remains greedy by default. Audio and image generation retain
their own settings.
Use `--think off` or request `"reasoning_effort": "none"` to disable thinking.
Qwen4-35B always thinks: both, and a zero reasoning budget, run it at `low`.
DeepSeek maps `minimal`/`low` to `low`, `medium`/`high`/`xhigh` to `high`,
and `max` to `max`.
The [functional suite](../../tests/functional/README.md) with
`--suite sampling-defaults --sampling-preset qwen38` (or
`deepseek4`) compares omitted and explicit settings, including C2 replay.

Sources: [Qwen27B](https://huggingface.co/Qwen/Qwen3.8-27B#best-practices),
[Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next#best-practices),
[DeepSeek 0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/blob/7872f01b1d1fe23eabc4c98b48bffcef5a386062/README.md),
[Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(Glimmer and Inkling: the `general.sampling.*` values in their GGUFs),
[DeepSeek thinking defaults](https://api-docs.deepseek.com/guides/thinking_mode).
DeepSeek's 0.95 top-p is its agentic recommendation; neutral penalties and
disabled unspecified filters are MBufo defaults. Agent harnesses should
normally omit sampling fields entirely and let these presets apply; see
[Configuring Agent Clients](../AGENT_CLIENTS.md) for client recipes
(OpenCode, DSH, generic OpenAI-compatible agents), thinking controls,
and loop-safe history guidance.

```sh
nix build

./result/bin/mbufo serve \
  --host 127.0.0.1 \
  --port 8080 \
  --sessions 1 \
  llm \
  --model models/qwen.gguf \
  --context 4096
```

Cancellation preserves successfully executed state for continuation; failed
model operations invalidate mutable state. Model replacement is transactional,
so active requests retain their original model until their lease ends.
Generation responses include:

```text
Server-Timing: ttft;dur=<milliseconds>, inter_token;dur=<milliseconds>
```

When `stream_options.include_usage` is enabled, the terminal Chat Completions
usage chunk also includes a namespaced `usage.mbufo` object. It reports
privacy-safe scheduler and stage metrics used by
`tools/serving/mbufo-serving-bench.py`: queue, prefill, decode, TTFT and ITL timing;
actual prefill work; cache use; logical concurrency; physical execution width;
and the executed plan. Prompts, generated text, local paths, request IDs, and
token IDs are excluded.

DeepSeek V4 Flash batches up to eight active requests. Each request owns its
attention caches, compressor state, position, and sampling state. Dense and
expert projections share weight reads across the batch; one request uses the
single-session path.

With `--dspark-model <support.gguf>`, DSpark is selected automatically unless
`--speculative off` is explicit. Greedy and sampled requests keep independent
samplers, cache state and draft policies. C1 uses point-mass proposals and
retains seeded AR token identity; filtered sampled C>1 can use compact
probabilistic proposals with exact p/q acceptance and residual correction.
That route preserves the target distribution with its own seeded trace.
Request decoding leaves EOS and later speculative tokens out of the reusable
checkpoint. Fixed-length benchmarks may continue through EOS.
See the [DS4 benchmark and quality contract](../models/deepseek-v4-flash/BENCHMARKS.md).

Qwen3.8-Flash-Next uses the same scheduler, with independent recurrent, KV,
indexer, sampling and MTP state per session. Prefix snapshots retain complete
state; `--cache-disk` adds restart-safe reuse. MTP draft length adapts within the
configured ceiling. Sampled MTP proposals use p/q acceptance and residual
correction; greedy verification follows target argmax. Draft and verification
work can batch across ready requests. See the
[Flash-Next benchmark and quality contract](../models/qwen3.8-flash-next/BENCHMARKS.md).
The native context is read from the GGUF (Flash-Next 262144, Qwen4-35B-A3B
1048576). `--context` above it requires `--enable-yarn`, which enables static
YaRN with factor context / native; the server refuses to start without the
flag, and the flag is an error at or below the native context. The factor applies to every request, including short ones; see the
[measurements](https://github.com/gufo-org/gufo/pull/350#issuecomment-6323981940),
the
[opt-in proposal](https://github.com/gufo-org/gufo/pull/350#issuecomment-6323982386),
the
[accuracy check](https://github.com/gufo-org/gufo/pull/350#issuecomment-6234093998)
and [Qwen3.8 Flash-Next](../models/qwen3.8-flash-next/README.md) for the memory
cost.

Each model chooses its prefill chunk. `--prefill-chunk` limits prompt work
between active decode rounds without changing a lone request's kernel policy.
A runner that declares `prefill_poll` (Muse Glimmer) takes a lone prompt in one
step and ends that step within about one chunk's time when another request
arrives or the client disconnects.

Qwen image requests reuse decoded and resized RGB pixels using a fast lookup
hash and exact encoded-byte comparison under the preprocessing version. Each
loaded Qwen runner retains up to 128 MiB of encoded bytes and resized pixel
vectors combined, evicting least-recently-used images; entry metadata is also
bounded. `cache_prompt: false` bypasses this reuse as well as continuation reuse.
Requests share immutable buffers, so eviction does not invalidate an in-flight
request. This CPU cache is separate from the snapshot budget below and is not
written to disk. A resized 1920×1080 screenshot takes about 6 MiB of RGB storage,
plus its encoded bytes. The compressible test screenshots fit 21 entries in
this budget; larger encoded files reduce that count. Warm history still pays
for prompt rendering, tokenization and the existing pixel/position identity
hash; a new screenshot still needs vision encoding and prefill. Debug logs
expose `event=image_cache` with whether reuse is enabled, entries, retained
pixel/encoded bytes, hits, misses and evictions.

`--cache-ram-bytes 0` (the default) selects an automatic snapshot budget capped
at 32 GiB and half the available host RAM after model/state allocation, respecting
container limits. Available RAM is `MemAvailable` minus `CmaFree`: free CMA
pages, such as the kernel's KHO scratch area on Ubuntu 26.04, only hold
movable pages, not GPU allocations. 27B also checks HIP free memory. A
positive value sets a byte cap that may exceed the automatic budget, up to the
available host RAM minus 4 GiB; the startup line reports both as
`automatic_bytes` and `max_bytes`.
On Qwen27B and Flash-Next, the pinned disk staging buffer comes out of that ceiling, and
`max_bytes` excludes it. Other models' disk staging and temporary disk-save
buffers are separate from this RAM budget.
The 128 checkpoint records are independent of `--sessions`; more than one can
belong to a conversation.
Qwen27B and Qwen3.8-Flash-Next pin pages for up to about 89% of its budget as captures
need them, about 1 GiB at a time, and keeps them; the rest covers cache metadata as
it grows. The first step runs at startup and later ones on a background thread
ahead of need. Each takes about 200 ms while the host has free pages and longer
when the kernel must reclaim page cache. Segments use ordinary pages that are
registered with HIP: `hipHostMalloc` asks for high-order pages, and compacting
host memory for them stalled decode for seconds when most RAM belonged to the GPU.
Growth stops early while the host would keep less than 4 GiB available. The pages hold checkpoint state and KV rows, partial
tails and idle-session spill; there is no separate spill option.
Other models allocate payloads only when captured. Under pressure, optional
copies give way before another conversation's last useful checkpoint.

Qwen27B uses component-cache slots in both AR and DFlash2 modes. A checkpoint
includes target KV and recurrent state, image-prefix identity, sampled frontier
and pending output tokens. DFlash2 also retains its independently positioned
ring KV, pending target features and draft controller state. Completed prefill
steps can be retained after cancellation. MTP is unsupported on Qwen27B.

Prompt reuse is enabled by default; how the cache finds, retains and
evicts that state is described in [the KV cache](../KV-CACHE.md).
`cache_prompt: false` on
`/v1/chat/completions`, `/v1/responses`, `/v1/completions` or `/completion`
bypasses memory and disk lookup for that request; the result can still
populate the cache. `null` keeps the default, `true`. DeepSeek and Qwen tool
requests retain a checkpoint before the assistant-generation suffix, including
when a client drops the interrupted assistant and appends `"."` after a tool result. DeepSeek
also accounts for tokenization changes where adjacent user/tool turns join.
Qwen requests retain this checkpoint with thinking enabled or disabled.
Warm continuations preserve the reused frontier before prefill and save the
new stable boundary too. A second full-prompt checkpoint enables exact retries
without prefill; all copies share the same snapshot-memory budget.
Exact live continuations reuse generated tokens. The server reports cached
and newly processed tokens separately; resuming from the checkpoint processes
the short suffix. System instructions, tool definitions and image identities
must match the retained prefix.

Qwen image identity is checked only for images consumed before each checkpoint.
Appending an image reuses the preceding text/image state in RAM or on disk;
changing, removing or moving an earlier image invalidates checkpoints after it.
New images get a checkpoint before assistant framing so later turns do not
encode or prefill them again.
With `preserve_thinking=false`, a new user turn removes reasoning from the
preceding tool cycle. MBufo retains the state before that cycle and processes
its changed suffix again.

A loaded Qwen vision sidecar is prepared while the model loads, before the RAM
cache is sized and before readiness: MBufo hashes the complete sidecar for image
cache identities and uploads the encoder weights, so neither happens in the
first image request and admission's free device memory already excludes them.
The weights stay resident even if no image arrives, including a sidecar
auto-discovered as `mmproj-BF16.gguf` in the model's directory or its parent.
The startup line `event=vision_prepared` reports `resident_bytes`,
`identity_ms` and `upload_ms`. Startup fails if the upload does not fit. Image
encoding scratch is still allocated per image.

`SIGINT` and `SIGTERM` cancel active requests and drain accepted disk writes
before exiting. `--cache-disk DIR` defaults to 8 GiB retained on disk.

On Qwen27B and Flash-Next, `--cache-disk-bytes` counts every file the cache manages,
including temporary files of unfinished writes and files a crash left
unreferenced. Restarting with a lower budget removes those first, then the
oldest checkpoints by creation order, until the directory fits; use history does not
survive a restart. One Qwen27B or Flash-Next server owns the directory: a second one fails
at startup, after loading its model but before committing its RAM budget, with
an ownership error naming the directory. The lock does not wait: a restarted
server fails if its predecessor is still draining disk writes when the new one
finishes loading its model. Other models do not take this lock.
The first start on a directory written by an earlier release removes its old
checkpoint files (`*.kvc`), and the cache refills as conversations run. Do not
share a directory with another model server; the component cache removes
their checkpoint and temporary files too, including writes in progress.
Qwen27B and Flash-Next ignore `--cache-disk-staging-bytes` and logs
`event=option_ignored`. Writes and restores stream each checkpoint through an
internal 1 MiB pinned buffer, piece by piece; a larger buffer did not change
restore or write speed and took pinned RAM and device heap from the cache and
the sessions. Remove the option from Qwen27B and Flash-Next command lines.

For DeepSeek, `--cache-disk-staging-bytes 0` (the default) selects the
smaller of one eighth of available host RAM after model/session loading
(including cgroup limits) and the disk budget. This bounds queued
captures/writes and each disk read separately; it allocates nothing upfront.
Live model state and retained RAM snapshots have separate budgets.
Snapshots that exceed either limit are skipped with their required size and
available budget logged; live conversation reuse remains available. Existing
files that exceed the current staging limit are preserved subject to disk LRU
eviction and can be reused after restarting with sufficient staging.
Qwen27B streams large checkpoints through the same fixed 1 MiB staging buffer;
`--cache-disk-bytes` still needs to fit the retained checkpoints.

For a focused cancellation check, run
`python3 tests/functional/continuation.py --output /tmp/cache-check.json`
against a private server named `cache-test` on port 5815.
It checks interruption during reasoning and visible output, with and without
reasoning replay, and greedy/seeded sampling. Use
`--tools --discard-assistant` to exercise interrupted agent tool turns; add
`--prefix-repetitions 5500` for a roughly 50K-token prefix.
For persistence, enable `--cache-disk` before the check, restart the same server,
and add `--restore /tmp/cache-check.json`.
Use `--image /path/to/image.png` for Qwen image conversations.
Add `--append-image` to introduce the image after a cached text turn, and
`--reasoning-effort high` to check a specific thinking effort.
Each case continues for a third turn; repeat `--case NAME` to select only the
cases needed for a change.
The check requires exact snapshot and matched-history replay in memory. After a
restart, sampled output may vary when a disk restore re-prefills a gap; greedy
and zero-prefill restores still require equality. The report separates successful
validation (`status`) from observed assistant-message equality (`exact`) and its
requirement (`exact_required`). The SDK conversation suite checks cache bypass.

### Hardware compute queues

The gfx1151 command processor keeps eight compute queues mapped at once,
counted across every process on the device. Past that total the firmware
scheduler time-slices them even when all of them are empty: the GPU then
reports a busy engine at its top shader clock and draws about 26 W above idle
for as long as the processes live. Queues are claimed on a process's first HIP
dispatch and never released — neither `hipStreamDestroy` nor `hipDeviceReset`
gives one back — so the count is fixed at startup, and the first dispatch costs
two queues whatever the configuration. Four HIP processes is therefore the
ceiling on one device, mbufo or otherwise.

Each server reads the queues already in use from
`/sys/class/kfd/kfd/proc/*/queues/*/type`, which is world-readable and so
includes processes mbufo does not own, then exports `GPU_MAX_HW_QUEUES` before
loading a model and logs a `queue_budget` event. That event is INFO-tier and
follows `--log-level` like the rest of the startup diagnostics; the
`queue_budget_exceeded` warning below is WARN-tier:

| Server | `GPU_MAX_HW_QUEUES` | Resident compute queues |
| --- | ---: | ---: |
| `serve llm` | 2 | 3 |
| `serve tts` | 1 | 2 |
| `serve asr` | 1 | 2 |
| `serve image`, `serve video` | runtime default | up to 5 |

Text and audio caps are measured to cost no throughput: `serve llm` is flat from
the runtime default down to a single queue at one and at four concurrent
requests, and both audio servers are flat within run-to-run noise. Image and
video are unmeasured, so they keep the runtime default unless the device is too
busy to hold it.

The cap is only ever lowered to fit the free slots, never raised to fill them,
so a server's throughput does not depend on the order the servers started. A
`GPU_MAX_HW_QUEUES` set by the operator is always left alone, but it is still
checked: a cap of N resolves to at most N + 1 resident queues, so a value that
will not fit is reported even though it is honoured. When a server cannot fit,
it logs a `queue_budget_exceeded` warning and starts anyway.

### Reasoning controls

`--think auto` uses the model's default. Qwen27B and Flash-Next match the
official Jinja: thinking enabled, `xhigh` effort, prior reasoning preserved.
Use `--think off` or `chat_template_kwargs.enable_thinking=false` for direct
answers. DeepSeek defaults to thinking with `high` effort. Quality comparisons
must use the same reasoning mode and effort.

NPU vision models on `/v1/chat/completions` take the same request controls:
`enable_thinking`, the reasoning budget and the sampling fields. Reasoning is
returned as `reasoning_content`, and `finish_reason` is `length` when the token
limit cuts the answer. Qwen3-VL and LFM3-VL think only on request. `/v1/vision`
and `/v1/ocr` answer directly; `/v1/vision` can enable thinking per request.

`--reasoning-budget N` caps reasoning at N tokens on Chat, Responses and
Messages requests, as in llama.cpp: `-1` (the default) is unlimited and `0`
ends reasoning at once. Chat and Responses override it per request with
`reasoning_budget_tokens` (`-1` keeps the server default), and Messages with
`thinking.budget_tokens` when `thinking.type` is `enabled`. Tokens are counted
from the reasoning start, including the newline after Qwen's `<think>`. Once
the budget is spent and the last token completes its UTF-8 character, the
model's reasoning end is forced: `\n</think>` for Qwen, `</think>` for DeepSeek.
For an ASCII Qwen response that reaches the cap, N generated reasoning tokens
precede `</think>`. A natural end can use fewer tokens, and completing a UTF-8
character can require more. A Qwen `<tool_call>` also ends reasoning. The budget
covers the initial reasoning phase. Later `<think>` spellings remain literal
answer or tool-argument data, consistent with MBufo's response framing.

Chat and Responses also accept llama.cpp's older `thinking_budget_tokens`
spelling for existing clients; a non-null `reasoning_budget_tokens` takes
precedence. Request budgets must fit a signed 32-bit integer; Messages budgets
must also be positive. The server does not automatically reserve part of
`max_tokens` for the answer: clients must set a smaller reasoning budget when
they need that room.

Keep `reasoning_effort` (Chat) or `output_config.effort` (Messages) consistent
across turns while thinking is enabled: Qwen and DeepSeek render the effort
instruction into the prompt, so changing it changes the prompt prefix and can
force a full conversation prefill.

`POST /v1/chat/completions` accepts top-level `reasoning_effort` (`none`,
`minimal`, `low`, `medium`, `high`, `xhigh`, or `max`) and Pi/llama.cpp-style
`chat_template_kwargs`:

```json
{
  "reasoning_effort": "high",
  "chat_template_kwargs": {
    "enable_thinking": true,
    "reasoning_effort": "high",
    "preserve_thinking": false
  }
}
```

Pi's native DeepSeek request shape is also accepted:

```json
{
  "thinking": {"type": "enabled"},
  "reasoning_effort": "high"
}
```

`thinking.type` accepts `enabled` or `disabled`. DeepSeek also accepts
`thinking_mode` (`thinking`, `chat`, or `auto`) in `chat_template_kwargs`.
Conflicting controls return `invalid_reasoning`. In template kwargs,
`enable_thinking=false` suppresses the configured effort, matching Qwen's
Jinja; a non-off top-level `reasoning_effort` explicitly enables reasoning.
Generated reasoning is returned as `reasoning_content` in ordinary and
streaming Chat Completions responses. Per-model effort mappings and history
policies are documented in the model cards under `docs/models/`.

The server uses compiled model-specific formatters and validates recognized
artifact template hashes during model loading. It does not accept custom Jinja
or claim to enforce a reasoning-token budget.

Diagnostic telemetry is limited to status, token counts, timing, and
cancellation state. It must not contain prompt text, model paths, machine
identity, request IDs, or token IDs.

Pass the supported GGUF or safetensors directory through `--model`, with the
matching projector or speculative sidecar where needed. Loaders validate
tensor inventory, dimensions, quantization and tokenizer metadata. Model
artifacts supply weights and metadata; executable kernels and templates are
compiled into MBufo. See [model cards](../models/README.md) for concrete paths
and supported modes.

## Process and State Ownership

HTTP workers submit requests through `TextGenerationBackend`. The text
scheduler owns request state and serializes model execution. Model runners own
weights, tokenization, prefill/decode, speculative verification and complete
cache snapshots. HTTP handlers do not implement model kernels.

## Internal Request Model

Text endpoints use `ChatRequest` and `SamplingConfig` at the
[backend boundary](../../src/cli/serve/text_generation_backend.hpp).
Chat messages retain roles, reasoning, tool calls and image content until the
model's tokenizer and template turn them into model input. The scheduler owns
request limits, cancellation, cache accounting and completion state.
