# Server Metrics, Logs & Checks

> Back to [Server Overview](../SERVER.md)

## Metrics

`/metrics` exposes total prompt/generated tokens and the latest prompt/decode
speeds. The token counters advance as each prefill chunk and generated token
executes, so their rates show live throughput; prompt tokens exclude cache
hits. `llamacpp:requests_processing` counts admitted requests, including cache
preparation and cleanup; `llamacpp:requests_deferred` counts requests waiting
for a session. The speed gauges retain the latest nonzero request rates.
When the scheduler finishes or cancels a request, whether or not the client
reads the result, it adds the request's cached prompt tokens
(`llamacpp:prompt_tokens_cached_total`), prefill and decode seconds
(`llamacpp:prompt_seconds_total`, `llamacpp:tokens_predicted_seconds_total`),
speculative verification rounds (`llamacpp:spec_decode_num_drafts_total`),
proposed and accepted draft tokens
(`llamacpp:spec_decode_num_draft_tokens_total`,
`llamacpp:spec_decode_num_accepted_tokens_total`), proposed and accepted
prompt-lookup copies (`mbufo_spec_lookup_tokens_total`,
`mbufo_spec_lookup_accepted_tokens_total`), and raises
`llamacpp:n_tokens_max` to its prompt plus generated tokens. A request counts
even if the client disconnects before reading it; requests that fail in the
scheduler, such as on a deadline or a runner error, add none of these.
`llamacpp:kv_cache_usage_ratio` is the in-flight prompt and generated tokens
over sessions times context; retained cache entries are not counted.
`Server-Timing`, generation `timings`, and Chat Completions `usage.mbufo`
provide request-level measurements.

`GET /slots` (alias `/v1/slots`) lists one llama-server slot per `--sessions`
entry. A session is processing from admission, including cache preparation,
until the request ends, so the processing slots match
`llamacpp:requests_processing`; queued requests do not appear.
`id_task` is the request id, or -1 when idle. `n_prompt_tokens` is the whole
prompt, `n_prompt_tokens_cache` the tokens restored from cache, and
`n_prompt_tokens_processed` the uncached tokens prefilled so far, as in
`timings.prompt_n`. `next_token[0].n_decoded` counts generated tokens and
`n_remain` the remaining token budget. Idle slots report zero counts and
`n_remain` -1. `task_id` and `state` (0 idle, 1 processing) remain for older
clients; `prompt` is always empty.
Slots and metrics are separate snapshots; requests can advance between polls.

`GET /props` reports what a text server runs, in llama-server's shape, so
llama-server tooling can record which model, build and settings answered it.
`?model=` is accepted and not required. `model_alias` is the served model
name, `model_path` is `--model`, `build_info`
the version and revision `mbufo --version` prints, `total_slots` the
`--sessions` count, `default_generation_settings.n_ctx` the per-session context
and `default_generation_settings.params` the sampling a request without
sampling fields gets, with `n_predict` and `max_tokens` -1 when no default
limit is set. `modalities.vision` is true only when a vision encoder
loaded. Fields the server cannot report are omitted rather than sent as zero.

Streaming terminal chunks always include llama.cpp-compatible `timings`, even
without `stream_options.include_usage`. `prompt_n` counts newly processed
tokens; `cache_n` counts reused tokens. llama-swap uses these fields on every
turn. MBufo-specific details stay in `usage.mbufo`.

TODO: retained-cache KV metrics, a validated administrative reload/drain
interface, and in-process recovery after device reset or suspend/resume.

## Troubleshooting logs

Server lifecycle and request logs go to stderr. Each request gets an
`X-Request-ID` response header matching its `request=rN` log entries. Inference
requests log receipt and completion; streaming completion is logged after the
stream ends. Successful health/metrics and video-status polls are quiet at the
default level.

Set verbosity with `--log-level <error|warn|info|debug>` (default `info`);
`-v`/`--verbose` is shorthand for `--log-level=debug` and cannot combine with
the canonical spelling — passing both is a usage error rather than a precedence
to guess at. Each tier is a threshold, not only an addition:
`--log-level error` shows ERROR lines alone, so a 5xx response or stream
failure still logs while a 4xx refusal, which logs at WARN (a 429 admission
refusal included), is filtered out.

The threshold also covers the lifecycle lines. `event=listening` (the bound
address, auth mode and connection limits) and `event=shutdown_requested` (the
signal that asked for a stop) are INFO-tier, so `--log-level=warn` and
`--log-level=error` start and stop with no output at all. Keep the default
`info` for systemd units and CI that read the startup banner, or confirm boot
with `GET /health` or `GET /ready`.

The `debug` tier adds:

- the resolved server options as `event=options` before the model opens, with
  `api_key=set` rather than the key. This line and the `event=listening` banner
  are separate on purpose: the banner only appears once the model has loaded and
  the listener is accepting, so a load that fails or hangs leaves
  `event=options` as the sole record of what was asked for;
- completion logs for the polls that are quiet by default, and `event=received`
  for GET requests;
- scheduler decisions: `event=admitted` with the pending queue depth and the
  per-client depth the request joined, `event=admission_refused` naming the limit
  that rejected it and the client, and `event=backpressure` once per stream
  naming which output budget refused a token (`request_buffer` or
  `total_buffer`) with the byte counts;
- cache candidate detail behind the summarised lines: `event=candidate_skip`
  gives the entry index, its token length and the first guard that failed
  (`unavailable`, `input_identity`, `stable_prefix_boundary` or
  `token_prefix`), and `event=capture_evicts` names the checkpoint a capture is
  about to overwrite. A request that finds every slot busy emits its skip
  records once, so a long wait does not repeat them on every 10ms poll.

Loader phases stay at INFO: the weight-mapping and session-preallocation work is
HIP-only code, so deeper sub-phases there need a GPU build to verify and are not
part of this tier. The imported DeepSeek V4 Flash runtime logs through the same
threshold rather than writing to stderr directly, so its informational startup
lines (the ROCm model-cache and managed-KV lines, DSpark attachment, the shared
batch workspace) are suppressed by `--log-level=warn`/`error` too.

Prompt text, message bodies and API keys stay unlogged at every level, and debug
lines use the same escaping and redaction as the rest of the log. Only the
opt-in [content trace](#content-trace), a separate file, records content. Client
identity is the exception: scheduler admission lines name a client by the peer
address of its socket (`client_id=127.0.0.1` on the default loopback bind), so a
public `--host` writes client IP addresses into the debug tier.

Pass `--log-progress` to `mbufo serve llm` to log each prefill chunk, each
50-token decode boundary, and the final decode remainder. Each line includes the
request ID, completed and total tokens, percentage, current speed and average
speed. Speculative requests also include accepted and proposed drafts. Progress
lines are INFO-tier: `--log-level=warn` or `--log-level=error` would discard
them, so the server rejects that combination at startup instead of ignoring the
flag.

### Content trace

Some failures only show in the content itself, such as tool-call markup leaking
into `content` or a history that the template renders differently. For those,
start `mbufo serve llm` with `--trace <PATH>`. The server appends one JSON
object per line to `PATH` and logs `event=trace_enabled` at WARN. A new file is
created readable and writable by its owner only; an existing file keeps its
permissions. A path that cannot be opened fails startup before the model loads.

Each request to `/v1/chat/completions`, `/v1/completions`, `/v1/responses`,
`/v1/messages` or `/completion` writes three records. Every record has `time`,
`event` and the `request` id shown in the `X-Request-ID` header and in the
`request=rN` log lines:

- `request`: `method`, `path` and the `body` as received.
- `generation`, written by the scheduler shared by every text model: its
  `generation` number (the `request=` value of scheduler debug and progress
  lines), `max_tokens` after clamping to the context, the effective `sampling`,
  `prompt_tokens`, `cache` (`memory`, `disk` or `miss`), `cached_tokens`, the
  miss detail the completion log also reports, `generated_tokens`, `finish`,
  `error` when generation failed, the `prompt` decoded from its tokens with
  special tokens spelled out, and the raw `output` before reasoning and
  tool-call parsing.
- `response`: `status`, `outcome`, whether the reply was a `stream`, and the
  `body` the client received. For a stream this is the event stream as
  written, `: ping` keepalives included, so a difference between streaming and
  non-streaming parsing shows up in the trace.

A request that fails before generation, for example with invalid JSON, has
no `generation` record. Requests refused before routing (malformed HTTP or an
oversized body), unauthenticated requests and other routes are not traced.
Malformed UTF-8 is replaced with U+FFFD. A record that cannot be written in
full, for example on a full disk, is cut from the file and the first failure is
logged as `event=trace_write_failed`; a file that cannot be cut back, such as a
pipe, stops tracing with `event=trace_disabled`. To read one request:

```sh
jq 'select(.request == "r12")' trace.jsonl
```

The file holds prompts, tool results and generated text in full: treat it
like the conversations themselves and delete it when done. It is never
rotated or truncated.

Text completion logs include stop/length/cancellation, queue and first-token
latency, prefill/decode speed, execution width, memory/disk cache hits and reused
tokens, plus accepted/proposed drafts and acceptance percentage. These metrics
are logged even when a streaming client does not request a usage chunk.
Errors include a stable error code; disconnects and stream failures are marked.
On a cache miss, `cache_miss_reason` distinguishes a missing checkpoint, changed
token prefix, changed image input, and explicit cache bypass. Common-prefix and
nearest-checkpoint token counts report token agreement even when image
identity differs; matching image-placeholder tokens do not imply matching
pixels. Prompt text is not logged. Adding tools or editing system/developer
instructions near the beginning invalidates the later state: keep those inputs
stable during an agent conversation. A disconnected SSE stream may never
deliver its terminal usage chunk; proxy counters can then show zero despite
generated tokens.
The server's cancellation log retains the actual token counts.

Routine cache replacement is quiet; failed captures, disk corruption and cache
capacity refusals produce warnings. Cache capacity is a budget, not allocated
memory.

Loading logs report elapsed time, model, context and session capacity,
speculative mode and memory. `rss_mib` is process resident memory;
`host_available_mib` is available system memory. At load completion,
`gpu_device_used_mib` is device-wide HIP usage. These overlap on unified memory
and must not be added together.
With disk caching enabled, `phase=artifact_identity` identifies full-file
SHA-256 work. Digests are cached against the open file's identity, size and
modification/change timestamps; unchanged artifacts avoid another scan.
Startup qualification measures process launch through first prefill and first
token, including work deferred until the first request.

Audio summaries include model, duration and generation/transcription timings.
Video requests log a job ID linking queue, start, throttled phase progress and
completion/failure events. Video startup validates inventory; weights load
lazily in the worker. Control characters are escaped in log lines.

## Focused checks

- `json_test`: number precision, Unicode escapes, malformed input and depth limits.
- `http_server_test`: transport framing, authentication, compatibility validation,
  sampling forwarding, request logs at the default and debug tiers, and streaming
  failures without loading a model.
- `serve_cli_test`: executable help, argument wiring and rejected configurations,
  including that `--log-level` and `-v` change the emitted log rather than only
  parsing.
- `openai_chat_test`: chat parsing, streaming, images, tools and sampling controls.
- Per-model serving tests: greedy/sampled decoding, batching, cache reuse and
  cancellation. Use the affected model's benchmark README for commands and limits.

For session-boundary changes, also run a six-turn conversation: remember a fact,
force one token-limit stop, recall the fact, update it and recall the update.
Compare greedy AR/speculative token traces and repeat each sampled mode with the
same seed. Mix EOS and token-limit stops rather than testing only fixed-length
generation. This is a session/replay check, not a capability or distribution test.

DSpark's short boundary check is available without the complete serving suite:

```sh
# Set MBUFO_DEEPSEEK_V4_FLASH_MODEL and MBUFO_DEEPSEEK_V4_FLASH_DSPARK_MODEL first.
nix develop -c build/gpu-test/tests/models/deepseek_v4_flash/ds4_serving_test --dspark-eos
```
