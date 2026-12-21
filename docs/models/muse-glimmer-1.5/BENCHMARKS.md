# Muse-Glimmer-1.5-30B benchmarks

AMD Strix Halo `gfx1151`, `.55`, 2026-12-21. Weights `UD-Q4_K_XL`, `-c 8192`,
greedy. Reference: local llama.cpp HIP build `3f4c934`, `-ngl 99 --jinja`.

## Correctness vs llama.cpp

Three short prompts, 160 generated tokens (reasoning included), compared as
text against llama.cpp's greedy output:

| Prompt | Identical prefix |
| --- | --- |
| Capital of France | 502 of 751 chars compared (diverges at a near-tie) |
| First ten primes | 455 of 457 |
| Translate to French | 762 of 764 |

Differences are late, at near-tied logits, as expected between different
kernels. This is not a bit-exact result and not a quality evaluation. The
earlier DFlash2 note (speculative greedy output differing from plain decoding)
still stands.

## Speed

| Case | MBufo | llama.cpp |
| --- | --- | --- |
| 1 client decode | 12.6 tok/s | 13.7 tok/s |
| 4 clients, aggregate | **35.5 tok/s** (was 13.1 before the joint pass) | 47.9 tok/s |
| 3 decode + 4k-token prompt, aggregate | 15.8 tok/s | not measured |

Glimmer is dense, so decode is bound by weight reads (18 GB at about
215 GB/s). Batching only helps if the weights are read once for all sessions.
Before the joint pass the batch shared only attention; QKV, FFN and the output
head ran once per session, so 4 clients gained nothing. `DecodeBatchJoint`
(`src/models/glimmer/engine.cpp`) now runs those GEMMs over all sessions'
rows and keeps RoPE, the KV write and attention per session.

**Still behind llama.cpp** on 4 clients (74%), and the mixed case with a long
prefill is much slower than decode-only. Not yet investigated: whether
`GlimmerGemm` at 2..8 rows picks a skinny kernel or a dequantizing path, and
whether the prefill chunk can ride the joint pass (`DecodeBatchWithChunk`
still uses the per-session loop).

## Prefill

Synthetic text, cold, `-c 16384`, HTTP `usage` (llama.cpp: `llama-server`
`/completion` timings, same prompts):

| Prompt tokens | MBufo | llama.cpp |
| --- | --- | --- |
| about 2.7K | 460-465 tok/s | 439 tok/s |
| about 10K | 462-470 tok/s | 388 tok/s |

Profile of a 10K-token prefill (`rocprofv3 --kernel-trace`): the tiled F16
WMMA GEMM takes 16.0 s of 22 s (73%, about 35 TFLOPS), weight dequantization
2.4 s (11%, repeated for every 2,048-token pass because prefix-cache boundaries
split the prompt), F32-to-F16 activation conversion 1.0 s, flash attention
0.9 s. Routing the same F16 weights through hipBLASLt instead gave 464-469
tok/s (+1%), so the GEMM is near the hardware's F16 rate. The 550 tok/s goal
was not reached.

## Decode with DFlash2

`--speculative dflash2 --dflash-model draft/dflash-Q4_K_M.gguf`, single stream,
300 greedy tokens, three prompts (plain decode: 12.8 tok/s on each):

| Draft | Prompt 1 | Prompt 2 | Prompt 3 |
| --- | --- | --- | --- |
| `dflash-Q4_K_M` | 49.9 tok/s | 29.8 tok/s | **66.5 tok/s** |
| `dflash-Q8_0` | 29.9 tok/s | 17.9 tok/s | 43.8 tok/s |
| `prakhar-Q2_K` | does not load (draft tensors fail to bind) | | |

The earlier 15-18 tok/s measurement (acceptance 17-19%) is superseded by
these runs; the cause of the difference was not isolated. Greedy output matches plain decoding exactly on
prompt 1; on prompts 2 and 3 it diverges after 111 and 559 characters (batched
verification rounds differently from single-row decode at near-tied logits).

### Concurrent decode keeps DFlash2 on (2026-12-21, latest)

With two or more resident requests each lane drafts on its own draft session and
all lanes' verify rows go through the target in ONE layer-synchronous pass
(weights read once, at most 32 rows in total, so 4 lanes draft up to 7 tokens
each). History: 8 tok/s (draft on, serialized) -> 35.5-38.4 (lanes demoted to plain
batched decode) -> **51.7 tok/s** now.

`gb/conc.py`, 4 clients x 200 greedy tokens, thinking on, q8 KV, both sides DFlash2
(`UD-Q4_K_XL` + `dflash-Q4_K_M`, llama.cpp `--parallel 4`):

| Clients | MBufo | llama.cpp |
| --- | --- | --- |
| 1 | 27.8 tok/s | 29.4 tok/s |
| 4 (aggregate) | **51.7 tok/s** | 46.8-47.1 tok/s |

Correctness: 4 prompts, 150 tokens each, run alone vs all four at once: 2 of 4 are
byte-identical, 2 diverge after about 500 characters (different verify row count
rounds differently at near-tied logits; not compared against a pre-change run).
2- and 8-client rates were not measured.

## Verification suite

`tools/bench/verify_suite.py --suites semantic,tools_noop,tool_ladder` passes
plain (ladder 9/9 at 0 / 2048 / 8192 tokens) and with DFlash2 (6/6 at 0 / 2048).
Numeric and bench suites do not apply (`mbufo bench` is Qwen-only).

## Single-stream matrix (the standard card from `docs/BENCHMARKS.md`)

UD-Q4_K_XL, `-j 1`, cold KV, through the HTTP server, reference `llama.cpp 3f4c934`. "—" = not measured yet (to be filled with `tools/bench/model-bench.py` after the GEMM work).

| Prefill (tok/s) | 2K | 8K | 32K | 64K | 128K |
|---|---:|---:|---:|---:|---:|
| MBufo | 460-470 | — | — | — | — |
| llama.cpp | 439 | — | — | — | — |

| Decode (tok/s) | Prose | Fibonacci | JSON | Greedy code /128 | Repetitive |
|---|---:|---:|---:|---:|---:|
| MBufo plain | 12.8 | — | — | — | — |
| MBufo DFlash2 (`dflash-Q4_K_M`) | — | — | — | — | — |
| llama.cpp | 14.1 | — | — | — | — |

Measured on three mixed prompts (not the standard scenarios): plain 12.8 tok/s; DFlash2 49.9 / 29.8 / 66.5 tok/s. Prefill at about 10K tokens: 462-470 tok/s (llama.cpp 388).

Concurrency: 4 clients, DFlash2 on with joint verify across lanes 51.7 tok/s aggregate (llama.cpp 46.8-47.1); plain batched decode was 35.5 (llama.cpp 47.9 in an earlier run).

## Prefill and skinny-row work (2026-12-21, later)

Single-stream cold prefill, same method as above, `.55`:

| Build | 3.7K tokens | 9K tokens |
| --- | --- | --- |
| before | 455-460 tok/s | 460-470 tok/s |
| after (Q4_K dequant kernel, F16 reuse, fused SiluMul/SigmoidMul to F16) | 527-535 tok/s | 504-526 tok/s |

The "after" numbers were taken on a quiet machine. Later runs overlapped with a
large `rsync` of model files from the same NVMe (kswapd active) and read lower
for both builds (before 430-462, after 458-472), so a clean re-measurement is
still advisable. **The 550 tok/s goal was not reached.**

What changed (all bit-identical to the old arithmetic):

- Q4_K tiled dequantization decodes the sub-block scale once per 8 elements:
  157 -> 215 GB/s, i.e. memory bound. Dequantization went from 11% to about 7.5%
  of prefill time and cannot shrink further without writing less F16.
- F32 to F16 conversion is vectorized and skipped when the F16 copy of the same
  activation is already in `x16` (K/V, attention gate, FFN up); SiluMul and
  SigmoidMul write F16 directly for FFN-down and O.

Why the GEMM was not rewritten further: in the server the tiled kernel runs at
34-36 TFLOPS (microbenchmark 36.5) on a 256x128 tile with 250 VGPRs, one block
per CU. Alternatives measured on the Glimmer shapes (2048 tokens): 128x128 and
128x256 tiles 20-30 TFLOPS, K-step 64 with 2 blocks/CU 30, converting F32
activations inside the B load 21-31, storing the next LDS stage between the two
K halves 31. Overlapping the dequantization of the next weight on a second
stream made the layer sequence slower (240 ms vs 222 ms serial). Prefill chunks
of 4096 or 8192 tokens add nothing once the dequantizer is at its memory limit.
With GEMM about 76% of prefill time, 550 tok/s needs roughly 38 TFLOPS or no
per-chunk dequantization.

Decode with 4 clients (profile of the joint pass, 4 rows, all weights Q4_K):
about 80 ms of the 113 ms step is `QuantGemvMulti` (FFN gate/up 386 us per call,
O and FFN down 227 us average, Q/gate 91 us, K/V 37 us for 1 MB because only
4 blocks run), versus 67.7 ms if every matrix ran at the single-row kernel's
bandwidth (`QuantGemvSingle`, 216-224 GB/s; the multi-row kernel reaches
170-203 GB/s). Another 6 ms is per-session split-K attention and 8 ms small
kernels. A simpler multi-row kernel without the staged activation pipeline was
3-4x slower, so that change was not made; closing the gap to llama.cpp's 47.9
tok/s would need a better multi-row kernel (K/V in particular) and fused
launches for Q/K/V/gate and FFN gate/up. Decode is unchanged in this commit.

### Skinny-row decode: int8 dp4a GEMV (2..4 rows)

New kernel src/core/compute/gemm/gemv_q8_multi.hip, ported from the approach of llama.cpp mmvq (MIT): activations quantized once to Q8_1, Q4_K x Q8_1 int8 dot products, one accumulator per column. Q/K/V/gate and FFN gate/up are merged into single launches (QuantGemvQ8Group). Default max rows 4 (env MBUFO_GLIMMER_Q8_MULTI=0 disables, up to 8; n=8 is ALU-bound at 120-137 GB/s).

Microbench n=4 (us, WMMA -> Q8): q/gate 93->83, k/v 45->12, wo 85->77, ffn gate/up 398->358, ffn down 414->379, head 3485->3575.

4 clients plain batched decode, measured while an external rsync was running (machine not quiet; quiet reference before rsync was 35.5 tok/s with the old path): old build 30.0/32.5, Q8 on 32.2-34.0, Q8 off 31.3/32.7 tok/s. About +5% in noisy A/B; 47.9 not reached. Remaining gap is non-GEMV overhead (~25-33 ms/step: per-session rope/KV-quant launches, split-K attention, ~2300 kernels/step, launch gaps).

Numerics: not bit-identical to the WMMA path (relL2 ~3e-3, int8 activations as in llama.cpp). verify_suite passes: plain 9/9, dflash2 6/6.

### What llama.cpp does for 2..8 decode rows (read from source, rocprofv3 trace of build 3f4c934, 4 slots)

Source: ggml/src/ggml-cuda/mmq-few.cu (+ mmvq.cu for 1 column). Trace: llama-server -ngl 99 -np 4 -fa on under rocprofv3, 4 clients, greedy.

- 1 column: mul_mat_vec_q<Q4_K,1> (dp4a, Q8_1 activations), ~206 us for an ffn-size matrix at ~211 GB/s; a fused gate/up variant exists (mul_mat_vec_q<..,1,true>).
- 2..24 columns on RDNA (gfx11/12): mul_mat_q_few_wmma<Q4_K,half>: block = 16 weight rows x 4 warps (128 threads, 216 VGPR, 1 block/CU), each warp takes whole 256-value superblocks (iu = warp, +4), lane%16 = weight row, so each lane streams one row superblock (144 B) with 16-byte loads, no LDS staging; int8 WMMA 16x16x16, per 32-value sub-block two WMMAs, int32 C scaled by d*sc, the min term uses the Q8_1 sum; warps reduce across K through LDS. Activations are pre-quantized by quantize_mmq_few_q8_1 straight into the WMMA fragment layout (~2 us/launch). half=true handles up to 8 columns.
- Measured (4 clients): ffn gate and ffn up each 354 us (m=19968,k=6656, ~211 GB/s), q/gate 81 us, output head 3.4 ms. Our Q8MultiKernel<4> at n=4: ffn gate/up 358 us, head 3.5 ms, k/v 12 us, so per-matrix bandwidth is at parity (~210-215 GB/s on both). The kernel is not where llama.cpp 47 tok/s comes from.
- Launch fusion: llama.cpp does not merge Q/K/V or gate/up for n>1 (separate launches). Per decode step it launches ~1435 kernels (GPU busy 81 ms of 85.7 ms wall; 46.9 tok/s at 4 clients under the same rsync noise as our 33 tok/s run). Our step has ~1750 kernels (mixed n=1/n=4 trace estimate). Its small kernels are fused: rms_norm fused with Q8_1 quantize (rms_norm_f32<..block_q8_1>), rms_norm_mul_rope, k_set_rows for KV write, flash_attn_tile ~10 us per layer.
- Not ported: the WMMA few-row kernel. At n<=4 our dp4a kernel already matches it; it would only help n=5..8 (ours is ALU bound there, 120-137 GB/s) and is ~800 lines of fragment-layout code.
- Remaining gap candidates (not done): fuse rms_norm with the Q8_1 quantize of its output, fuse rms_norm+rope, batch per-session QuantizeKv/Rope across sessions, fuse Silu into the Q8_1 quantize of the ffn_down input.

### Where the 4-client gap to llama.cpp actually is (rocprofv3 timeline of our build, Q8 path on)

- Steady n=4 decode step: 90.6 ms wall, 84.1 ms GPU busy, 1894 kernels (116 steps in the trace, kernel time under rocprofv3). llama.cpp: 85.7 ms wall, 81.4 ms busy, ~1435 kernels. The per-step difference is about 5 ms and ~460 kernels, so the planned launch fusions (rms_norm+quantize, rms_norm+rope, batched rope/KV-quantize, SiLU+quantize) are worth at most ~3-5%.
- Not in the steady state: the start of every conc.py run. The four ~190-token prompts are prefilled one after the other, each as a 12-pass grouped QuantGemvMulti step (624 launches per shape, 750-1030 ms busy per prompt, 3.7 s of a 9.5 s run). The tiled-F16 route has a floor of ~0.85-0.9 s even for 280 tokens (dequantize every weight to F16 and read it back: ~4x the Q4_K bytes both ways), so the grouped route (threshold 192 tokens) is already the better side of the break-even. llama.cpp prefills short prompts with mul_mat_q (int8 MMQ straight on the Q4_K bytes) and batches all four slots in one pass.
- Long runs (4 clients x 512 tokens): 35.5 tok/s with an rsync running; the rocprof trace step time (90 ms) is not reproduced without the profiler on this noisy machine.
- Tried and dropped: an int8-WMMA few-row Q4_K kernel (16 rows x 4 waves, activations quantized into fragment layout, after llama.cpp mmq-few). The microbench was within 5-10% of the existing WMMA kernel for 4..16 tokens (old kernel already 175-200 GB/s there) and no faster at 24-32, so it was not kept.
- Next real levers: (1) prefill all concurrently admitted prompts in one batched pass instead of serially, (2) an MMQ-style int8 prefill GEMM reading Q4_K directly (removes the F16 round trip; would also lift the 460-530 tok/s long-prompt prefill).

### MMQ-style int8 prefill GEMM: not pursued (measured ceiling)

Microbench on gfx1151 (8 independent accumulators, 320 blocks x 256 threads, back-to-back WMMA): v_wmma_i32_16x16x16_iu8 = 54.8 TOPS, v_wmma_f32_16x16x16_f16 = 51.8 TFLOPS. int8 WMMA is NOT faster than f16 WMMA on this part (unlike the 2x on datacenter tensor cores), so an int8 MMQ prefill GEMM has no compute advantage over TiledF16Gemm (which runs at ~35 TFLOPS = 67% of that peak and is 76% of prefill time). What an MMQ kernel could remove is only the weight dequantize + F16 round trip (DequantRowsF16Tiled 7.6% + F32ToF16 3.2% of the 2K-chunk profile, ~11%), and it would add a per-32-value-sub-block scale/min epilogue (about 3 VALU per output element per sub-block, comparable to the WMMA time itself). Best case about +10% long-prompt PP (530 -> ~585) if the kernel matched the F16 GEMM efficiency, which the epilogue makes unlikely; for 190-token prompts the estimate is ~0.5 s against 0.77 s (grouped) / 0.85 s (tiled floor). A first int8-WMMA few-row kernel (16 rows x 4 waves, fragment-layout activations) measured no faster than the existing WMMA kernel for 4..32 tokens (see above). Stopped after this measurement instead of writing a 1000-line kernel with a ~10% ceiling.

Short-prompt TTFT is better attacked by prefilling concurrently admitted prompts in one pass (the engine already supports multi-session multi-token items via StepBatchExact; the scheduler advances one prefilling request per step) - needs a change in the shared serve scheduler, not done here.

### Multi-request prefill (concurrently admitted prompts in ONE pass)

New generic runner entry point TextModelRunner::PrefillChunks (default: refuse -> old path), pool TextRunnerPool::Request::PrefillMany (per-request frontier/checkpoint/snapshot logic copied from PrefillWithCoworkers) and scheduler TextRunnerPool step TryStepMultiPrefill (when >=2 requests are prefilling and no decoder is resident; MBUFO_MULTI_PREFILL=0 disables). Glimmer implements it with Session::PrefillBatch: the rows of all chunks are concatenated so every projection and the FFN read each weight once (per-session attention cores unchanged). Total rows per pass are capped at the engine chunk size.

CORRECTION: the first numbers recorded here (conc.py aggregate, 27-28 -> 33.5 tok/s, rsync running) were end-to-end throughput including decode, not prefill speed. Direct prefill measurement (gb/pf.py: 4 concurrent requests, max_tokens=1, 731 prompt tokens in total, no rsync): multi-prefill off (switch since removed): 3.02 s = 242 tok/s; multi-prefill on: 1.92-2.06 s = 355-380 tok/s (+50-57%). verify_suite after the change: plain 9/9, dflash2 6/6.


### Why llama.cpp prefill looked 2-4x faster: shared prompt-prefix reuse

Same prompts (15-word user messages): our chat template makes ~180 prompt tokens (llama.cpp 177-183), of which ~145 are the identical template/system prefix. llama-server reuses that prefix from its slot cache (timings: prompt_n=32 computed, cache_n=145 reused, 273 ms), so its quoted 575-1035 prompt tok/s are mostly cache hits. Our scheduler already has a shared-prefix checkpoint mechanism, but it only engaged for >=512 shared tokens and a divergence >=64 tokens before the prompt end, so a 145-token template never qualified and every request prefilled all ~184 tokens (0.78 s).

Change: TextRunnerPool::Request::SharedPrefixMinTokens() (default 512 -> 64) and SharedCheckpointSlack() (64 -> 16), overridable with MBUFO_SHARED_PREFIX_MIN / MBUFO_SHARED_CHECKPOINT_SLACK (set 512 / 64 to restore the old behaviour). This is shared serve code, so every engine inherits the new defaults; only Glimmer is verified.

Prefill, 4 concurrent requests, max_tokens=1 (731 tokens), quiet machine (no rsync):
| | wall | tok/s over all prompt tokens |
|---|---|---|
| multi-prefill off, old thresholds | 3.02 s | 242 |
| multi-prefill on, old thresholds | 1.92-2.06 s | 355-380 |
| multi-prefill on + prefix reuse (new defaults) | 0.54 s | 1360 |
| llama.cpp (prompt cache hits, prompt_n=32 of 177) | 0.70 s | 1035 |

Single request (184 tokens): 0.78 s -> 0.21 s (llama.cpp 0.32 s). Tokens actually computed per request drop to ~25-37 of ~184. verify_suite with the new defaults: plain 9/9, dflash2 6/6.

Decode, same session, 4 clients x 256 tokens (conc.py, quiet machine): ours 41.9 / 42.8 tok/s, llama.cpp 48.2 / 49.9 tok/s (-14%). The remaining gap is decode (kernel count and per-step overhead, see the step-timeline section above).
