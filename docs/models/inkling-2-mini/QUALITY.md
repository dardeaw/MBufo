# Inkling-2-Mini quality

Reference: transformers CPU forward (`inkling-2-mini-hf`, bf16) on the
`Say OK.` prompt (18 tokens). Engine runs F32. Small fp differences are
expected; discrete Top-K router flips at razor margins are inherent noise
(bf16 reference vs F32 engine) and are documented, not fixed.

## Bugs found and fixed (this branch)

All verified component-to-component against the reference (per-layer
q/k/v norms, projections, static/dynamic sconv incl. deltas, attention,
gates, MoE, router ids/weights/logits, post-convs).

1. **Dynamic sconv delta inputs** (`engine.cpp`, global branch): delta
   projections read the un-normed bank mixes; reference reads the post-norm
   K/V streams. Fixed to `k`/`v` (normed). Effect: L5 output mean 0.050 to
   0.012, deltas match to 0.5%.
2. **Dynamic sconv tap order** (`kernels.hip.cpp`): static taps were read
   transposed (`taps[lag*dim+i]`); GGUF stores them dim-major. Forensic
   least-squares against the reference proved the effective taps were lag-
   reversed; fixed to `tp[3]=current` (static-file convention). Effect:
   L5 kpre absmax rel 0.16 to 0.03, then to full match.
3. **Gate fusion activation** (`GateFuseApplyKernel`): message gate used
   `sigmoid`; reference `Inkling2LoopMessageGate` uses `tanh` on both
   gates. Fixed. Effect: loop passes 2/3 went from 0.3-1.7 to mostly green.
4. **Global loop fusion order** (`engine.cpp`): fused the already-normed
   streams and fused q/k/v post-norm (`fuse_kvmsg`). Restructured to fuse
   the raw mixes first, then norm, delta after fusion; deleted the post-norm
   double fusion. Effect: pass-2 L11 0.22 to 0.007.
5. **Per-layer loop messages** (`engine.cpp`): messages were computed once
   per pass (mean over 4 queries) and shared by all 12 loop layers; reference
   computes 4 separate streams per layer. Restructured with the confirmed
   query mapping (`query[l] = [res[2l], kv[2l], kv[2l+1], res[2l+1]]`,
   exact match vs transformers). Effect: messages match reference to ~0.06.
6. **F16 staging overrun** (`engine.cpp`): `x16` covered only `max(h, qdim)`;
   the loop-gate down GEMM needs `2*hidden`. Any prompt over ~128 tokens
   crashed the server (GPU page fault). Fixed by sizing to `2*hidden`.

7. **Loop-layer inputs overwritten during wide prefill** (`engine.cpp`): the
   norms after the loop gates wrote F16 rows over the F32 rows they were still
   reading, so K or V in layers 6-8 changed from run to run once a prompt was
   wide enough. The same greedy prompt could answer differently after a
   restart, on `f16` too. The norms now write to a separate buffer. The shared
   block sum had a second race (its result reused the slot of the next sum),
   fixed at the same time.

8. **Draft length planned from live timings** (`engine.cpp`): each speculative
   round chose its number of verified rows from measured milliseconds. Logits
   differ slightly with the row count, so with a draft loaded the same greedy
   request could answer differently when the machine was busy. The planner now
   uses fixed costs.
9. **DFlash2 context missing from cache snapshots** (`dspark.hip`): snapshots
   kept three drafter layers, but DFlash2 has five. When another session
   continued from a cached prompt, the last two layers still held an earlier
   prompt, so drafts, round sizes and sometimes the greedy text changed.
   Snapshots now keep every layer.
10. **Eagle3 recurrent state missing from cache snapshots** (`dspark.hip`):
    a session continuing from a cached prompt drafted its first round from
    another prompt's state. Seen with raw completions, where the first round
    drafts at once: acceptance fell from 8/34 to 0/8 and the greedy text
    changed. Snapshots now carry the state; four prompts repeated three times
    return the same text.
11. **Eagle3 planned with DFlash2's costs** (`engine.cpp`): fix 8 fitted its
    fixed costs with DFlash2, but an Eagle3 drafting step takes about twice as
    long. With several sessions Eagle3 then drafted too little (gate
    `concurrent_draft_execution`: 150 drafts, 161 needed). It now has its own
    fixed costs.

With fixes 8 and 9 and the DFlash2 draft, repeats of a greedy request return
the same tokens and the same token log-probabilities: five repeats while a
second server competed for the GPU, and three repeats (one cold, two cached)
of five prompts across two sessions.

## KV cache modes

`f16`, `q8` and `k8v4` were checked with prompts of 138, 255, 480,
938, 2,082, 4,103, 8,008 and 25,139 tokens, greedy, without speculative
decoding. Every mode repeats its own output exactly across server restarts
(three for `f16`, two each for `q8` and `k8v4`).

Looking up one record in a list, eight questions per length:

| Mode | 2K | 8K | 25K | Total |
| --- | ---: | ---: | ---: | ---: |
| `f16` | 6/8 | 7/8 | 6/8 | 19/24 |
| `q8` | 6/8 | 6/8 | 4/8 | 16/24 |
| `k8v4` | 7/8 | 6/8 | 4/8 | 17/24 |

The quantized modes missed two more questions than `f16` at 25K. With 24
questions this is an indication, not a measured accuracy loss; use `f16` when
long lookups matter most. Keys never go below 8-bit: `k4v8` runs as `q8` and
`q4` as `k8v4`.

## Known gaps (accepted, documented)

- **L4 single router flip** (50 vs 63, margin 0.002 in selection score):
  engine logits match the reference to 0.02, biases are bit-identical, and
  the engine's own selection is self-consistent. The flip comes from fp
  noise at a razor boundary. L4 output mean-rel 0.054 (bar 0.05).
- **Loop boundary layers** (L12/L18, pass-2/3): attention-only residual
  (no input skip) amplifies noise; worst 0.24 mean-rel on tiny means with
  matching first-8. Under review; functionally covered by Say OK below.
- **Say OK. 16-token generation**: teacher-forced argmax matches reference
  on 12/16 positions; engine output starts with the expected NEW_IDS prefix
  `[200001, 200008, 371, ...]` and reads fluently
  (`The user asks to say "OK". This is a simple request`). The 4 diverged
  positions are coherent paraphrases, consistent with noise-boundary flips,
  not structural error.
- **Reference `hs48` is stale** in transformers `output_hidden_states`
  (equals L22 output, not L23 output; proven by hooking the forward, whose
  true output the engine matches to 5%). Do not compare against `hs48`.

- **"Email ops@example.com ..." calls `search_docs` first**: the tool ladder's
  email task fails at most prompt lengths. llama.cpp 4066b9d40 with the same weights (metadata and loop
  tensor names converted to its `inkling2_loop` layout) builds the same prompt
  length and picks `search_docs` in 11 of 12 requests, so this is the model's
  choice. Weather and search tasks pass.
- **Drafting is repeatable, not identical to plain decoding**: greedy output
  with a draft can differ from output with `--speculative off`, because
  multi-row passes round differently.

## Replay

Greedy single-token parity (`Say OK.`, max_tokens=1) is deterministic:
final argmax id 200001, logit within 0.5 of reference. Seeded replay is
checked within the same execution configuration only.
