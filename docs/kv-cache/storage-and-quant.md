# KV Cache Disk Tier & Quantization

> Back to [KV Cache Overview](../KV-CACHE.md)

## The disk tier

`--cache-disk DIR` adds a second tier that survives restarts. A checkpoint
written before a restart restored a 24,866-token prompt in 1.8 s against about
50 s for a cold prefill **(measured)**.

A Flash-Next checkpoint is thousands of files: 157K tokens are 4.45 GB in
18,672 files, mostly 256 KiB. Four helper threads hint the files ahead of the
restore, which still reads, checks and copies them in order. That restore took
1.3–1.4 s with the files on disk and 0.85 s from the page cache, against
8.7–9.9 s when one thread hinted each file in turn **(measured, NVMe under
dm-crypt)**.

It also **learns shared-prefix boundaries** that survive restarts. RAM learns a
divergence point from the second conversation and restores it from the third
(see above); the disk index needs more conversations, and in one run its
boundary became usable from the fifth **(measured)**. When both tiers choose the
same position, one capture feeds both. See #267.

**Disk checkpoints are spaced at least 2048 tokens apart.** A conversation
advances a few hundred tokens per turn, so writing every turn serialises, fsyncs
and retains a nearly identical snapshot. A checkpoint less than 2048 tokens past
the longest stored entry that is still a prefix of it is skipped and logged as
`min_step`; the RAM tier still retains it. When RAM does not retain it either,
the device state is not copied at all, so a skipped checkpoint costs no capture
time on the request path. Learned shared-prefix boundaries are
exempt, because they sit close to a deeper entry by construction. On a
Qwen3.8-27B functional run this cut disk writes from 31 to 5 and written bytes
from 6.97 GiB to 1.37 GiB **(measured)**.

The trade-off is what a disk-only restore resumes from. After a restart, or
once RAM evicted the conversation, a request restores the nearest stored entry
and re-prefills up to 2048 tokens plus its own turn, instead of resuming
exactly at the previous frontier. Greedy output is unchanged. Sampled output can
differ from the pre-restart response, because the re-prefilled gap follows
different chunk shapes, as with any partial hit. Plain continuation from RAM is
unaffected.

Disk entries are evicted by global LRU on last access, so one active run whose
checkpoints are all recent will displace every other conversation in age order
**(measured)**. See #275.

## What invalidates reuse

Anything that changes the token prefix. In practice:

- **Tool definitions** — adding, removing or reordering changes the prompt head
  and invalidates everything after it.
- **System prompt** — including anything volatile inside it, such as a
  timestamp or a working directory.
- **Response schema** — `response_format` is rendered into the prompt.
- **Images** — changing, removing or moving an earlier image invalidates
  checkpoints after it. Appending a new one does not.
- **Reasoning the client cannot replay** — thinking is on by default for Qwen
  and `reasoning_content` is not part of the OpenAI schema, so an ordinary
  client omits it when sending the conversation back. MBufo retains each turn's
  boundary before the assistant opening, so the next turn can reuse the prior
  history and process the rewritten assistant plus new input. That boundary
  must be saved on warm hits too; retaining only the old resume point caused
  cache reuse to stop advancing for the rest of the session. See #335.

These do **not** invalidate reuse **(measured)**: changing `temperature`,
`top_p`, `seed`, `max_tokens`, penalties or `stop` between turns; streaming
versus not, which reuse identically and interoperate within one conversation.

`cache_prompt: false` on `/v1/chat/completions`, `/v1/responses`,
`/v1/completions` or `/completion` bypasses lookup for a single request. The
result can still populate the cache. `null` keeps the default, `true`.

`cache_capture: false` on the same endpoints makes a request read-only with
respect to the cache: it still restores matching RAM or disk checkpoints when
`cache_prompt` is `true`, but retains nothing new from this request — no
prompt, grid, shared-prefix or frontier checkpoints in RAM or on disk, no
live-frontier indexing on completion or cancellation, and no prefill splits
for intermediate checkpoints. Continuing another session's idle live frontier
in place would discard it on release, so the request takes another slot and
recomputes whatever no checkpoint covers, unless cold selection lands on that
frontier's slot anyway, in which case it continues there. It can still wait
behind a capturing peer's shared-prefix checkpoint. Restoring a checkpoint
still refreshes its recency. `null` keeps the default, `true`; a non-boolean
returns 400 (`invalid_cache_capture` on Chat and Responses,
`'cache_capture' must be a boolean` on the completion endpoints).

## Blocked (quantized) attention cache

The attention cache itself (not the cross-request snapshot above) can be stored
at reduced precision with `--kv-quant`. Two layouts exist:

- `f16`: two bytes per element, written by `PrepareAttention` /
  `StoreKvKernel`.
- `q8`: the blocked layout, written by `PrepareAttentionKv` /
  `QuantizeKvRowsKernel`. Each 32-element key block is 34 bytes: 32 one-byte
  symmetric INT8 codes over `max|block| / 127` followed by one `f16` scale.
  Value blocks are 34 bytes by default and 18 bytes (16 packed nibble bytes
  plus the `f16` scale) with 4-bit values (`k8v4`, `q4`); see below.
  The indexer keys and pooled block keys stay `f32`/`f16` and are not affected.

Decode reads the blocked layout directly in the fused attention kernel. Prefill
does the same. A transient `f16` staging route (`EnsureKvStaging` plus
`WmmaCausalAttention`) exists for the tensor-core path and is gated behind
`MBUFO_KV_WMMA=1`; it is off by default because it produced attention output
that disagreed with `f16` (KL 0.239 against 0.0166 for an exact emulation of the
same quantization) whenever the prefill batch was wider than one token. See the
0.18.1 changelog entry.

`q8` uses the 34-byte blocked layout and decodes with native INT8 instructions.

### Narrow value precision (`k8v4`)

Keys are far more sensitive than values; value errors average out across the
residual stream while a key error moves every score. That asymmetry is what
makes a narrower value grid worth measuring. With `--kv-quant k8v4`, value
blocks store signed 4-bit codes on a `max|block| / 7`
grid: 16 packed bytes, element `2b` in the low nibble and `2b + 1` in the high
nibble of byte `b`, followed by the same `f16` scale at offset 16. A value row
drops from 544 to 288 bytes, so K plus V drops from 1088 to 832 bytes per
position (23.5% less KV). Keys keep the 34-byte INT8 block.

`k8v4` is the CLI default; `q8` is the reference-quality setting. Measured drift
from `f16` for every mode, and which models take which mode, are in
[KV-V4.md](../KV-V4.md).

### Auditing the blocked cache offline

Three env-gated hooks keep this class of regression measurable. They are inert
unless the variable is set, and they append to the named file, so a single run
produces one record per call.

| variable | writes |
| --- | --- |
| `MBUFO_KV_DUMP=<file>` | the blocked K/V rows a `PrepareAttentionKv` call produced: `u32 n_tokens, kv_heads, d, k_row_bytes, v_row_bytes, start_pos`, then `k_row_bytes * n_tokens` of K followed by `v_row_bytes * n_tokens` of V (the two row sizes differ under `MBUFO_KV_V4`) |
| `MBUFO_KV_STAGE=<file>` | the dequantized `f16` staging rows of an `EnsureKvStaging` call: `u32 need, kv_row, base`, then the K and V halves |

The reference side of the comparison comes from the probe binary:

```sh
# per-layer post-RoPE K/V, raw indexer keys and pooled block keys, as float32
# binaries plus meta.json; also covers pre-RoPE vectors
qwen38_flash_next_reference_probe --model FIRST_SHARD.gguf --prompt TEXT \
    --dump-k /tmp/keys/

# the same run with the blocked cache emulated on the CPU
qwen38_flash_next_reference_probe --model FIRST_SHARD.gguf --prompt TEXT \
    --kv-q8 --dump logits.bin
```

`--kv-q8p16` emulates a per-16 block for comparison. It did not change the
outcome of a decision-boundary study (top-1 agreement 90.4% versus 93.0% for
per-32, inside noise), because halving the block only shrinks the block peak by
about 1.18x. Bit width, not block size, is the lever.

Two cautions when comparing dumps: rows are per position, so align on the
position rather than the file offset, and a `--prompt-file` keeps a trailing
newline that `--prompt` does not, which shifts every later position by one.
