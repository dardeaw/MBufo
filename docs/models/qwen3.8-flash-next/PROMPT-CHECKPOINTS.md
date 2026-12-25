# Prompt checkpoints

How Flash-Next saves and restores the state of a prompt. Checks are in [QUALITY.md](QUALITY.md).

## Implementation

- Flash-Next captures a text prompt's stable boundary inside the final prefill
  pass: GDN recurrent state in both kernel routes, convolution/PLE history,
  kept hidden rows, boundary logits and token/position metadata. The final
  prefill pass takes up to 128 tokens beyond the normal 2,048-token chunk,
  which absorbs a short assistant suffix and any short prompt tail. Attention queries keep the boundary's grouping. Other
  models, image prompts, disk captures and intermediate/shared checkpoints keep
  the split path.
- Snapshots copy mutable recurrent, convolution and PLE state (about 111 MB in
  AR, 119 MB with MTP) into private device storage. Committed K/V and pooled
  rows stay borrowed from the live session while it appends; only rows that a
  rewind, reset or destruction would overwrite are copied, once per set of
  consumers. Byte readers and the disk tier materialize the unchanged
  version-16 payload; RAM admission charges the full logical payload.
- Same-session restore keeps the live prefix without a K/V upload.
  Cross-session restore copies device buffers directly and reuses only rows
  whose lineage proves them identical.
- Cache acquisition prefers an available snapshot's source slot; a busy source
  falls back to LRU. Restore keeps recorded graphs and clears unrecorded warmup
  shapes, so a restored decode never compiles a graph on its first step.
- Snapshot storage comes from one private HIP memory pool per executor.
  Allocation and release never synchronize peer inference streams.
- The scheduler decodes a request as soon as its post-first-token capture
  finishes, before another bounded prefill chunk of a peer.
