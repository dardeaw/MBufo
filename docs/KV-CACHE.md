# KV Cache Reference

Overview of conversation KV cache reuse, retention, disk tiering, and quantized attention layouts in MBufo.

## What "KV cache" means here

Two different things share the name. Keeping them apart avoids most of the
confusion.

**Within one request.** The standard transformer mechanism. Prefill computes
key and value tensors for every prompt token once; decode then appends one K/V
pair per generated token and attends over the stored set. Without it, each new
token would re-run attention across the whole sequence. This is intrinsic to
inference and is not configurable.

**Across requests.** Keeping that state alive after a response finishes, so
the next turn of the same conversation does not recompute the prefix it shares
with the previous one. This is what the rest of this document is about: the
`ContinuationCache`, and the optional on-disk tier behind `--cache-disk`.

The second is where the important subtlety lives. What MBufo retains is **not**
literally K/V tensors. It is an opaque snapshot owned by the model runner. For
Qwen3.8-27B that payload happens to be attention KV. For Qwen3.8-Flash-Next it
also contains GDN recurrent state, the indexer, position and sampling state.
The cache cannot inspect or interpret those bytes.

That choice buys one retention, admission, eviction and persistence mechanism
that is correct for every model, including hybrid-recurrent ones. It costs the
ability to trim a checkpoint: a saved snapshot can only be reused **whole**,
and only when its tokens are an exact prefix of the new prompt.

Qwen3.8-27B (AR and DFlash2) and Qwen3.8-Flash-Next serve through the
component cache of the [cache redesign](cache-redesign/RFC.md). Its backing
and disk options are described under [component-cache budgets](kv-cache/architecture.md#component-cache-budgets).
Qwen27B retains target KV, convolution and recurrent state, image identity,
sampled frontier and pending output tokens. DFlash2 adds private ring KV with
its own injected frontier, pending target features and draft controller state.
Borrowed target KV rows are preserved before mutation or rollback; private
frontiers are captured into committed host backing. Disk transfers use fixed
1 MiB staging regardless of checkpoint size.

The snapshot-cache implementation below remains in use for DeepSeek. Earlier
Qwen examples and measurements describe its former snapshot implementation;
they are historical evidence, rather than qualification of the component path.

## Why it exists

Prefill cost scales with prompt length. Decode cost scales with tokens
generated. Agent conversations have a large prompt and a small output, and
turn *N*'s prompt is nearly all of turn *N−1*'s prompt. Without cross-request
reuse, every turn pays for the whole conversation again and total cost grows
quadratically with conversation length.

What reuse is worth, same conversation, second turn against a cold start
**(measured)**:

| Model | Prompt | Cold | Reused |
| --- | ---: | ---: | ---: |
| Qwen3.8-27B | 101,545 | 280.4 s | 2.4 s |
| Qwen3.8-Flash-Next | 203,047 | 184.4 s | 0.7 s |

A recorded 28-turn `pi` coding session reused 95.9% of its prompt tokens. The
same session replayed with reuse broken reprocessed 9.3x the tokens and took
2.5x the wall time, at only 15k tokens **(measured)**.

## Topic Guides

| Guide | Contents |
| --- | --- |
| [Architecture & Reuse](kv-cache/architecture.md) | System shape, prefix reuse, concurrent sharing, retention, invariants, and limits |
| [Disk Tier & Quantization](kv-cache/storage-and-quant.md) | Disk tier, invalidation rules, and blocked (quantized) attention cache |
| [Observation & Verification](kv-cache/operations.md) | Observability, verifying changes, and known gaps |

See also: [4-bit KV Cache](KV-V4.md) · [Mixed Batching](MIXED_BATCH.md)
