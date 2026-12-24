# Muse Glimmer 1.5 experiments

Prefill and decode work on `UD-Q4_K_XL`, gfx1151. Speeds are in
[BENCHMARKS](BENCHMARKS.md).

| Change | Result |
|---|---|
| SwiGLU formed inside the prefill GEMM, activations kept F16 | Retained: 466 to 490 tok/s at 8,253 tokens (q8 KV). |
| Cache checkpoints cut from a finished pass; a lone prompt runs in one step | Retained: 471 to 554 tok/s at 8,180 tokens against `e1b27a0d` (all changes so far, two sessions). Each stop used to cost a weight dequantization, a draft prime and a snapshot copy. |
| Draft features kept only for the draft's attention window | Retained: 554 to 583 tok/s on the same prompt, with identical draft acceptance counts (162 / 2,003 and 156 / 2,086). |
| Sampled requests speculate: each verify row is drawn with the request's own sampler and a draft stands while it equals the draw | Retained: temp 0.4 prose 12.6 to 17.2 tok/s and code 10.3 to 47.6 tok/s against `--speculative off`; same draws as the single-token path for one seed. |
| Draft limits of 2, 4, 7 and 10 instead of 15 | Rejected: slower on code and JSON, within noise on prose. A 16-row verify (91 ms) costs less than 5 to 15 rows (102 to 134 ms). |
| 2,560, 4,096 and 8,192-token prefill chunks | Rejected: no faster than 2,048. |
| 128x128 and 128x256 GEMM tiles, K-step 64, at least 2 blocks per compute unit, mid-step LDS stores | Rejected: no faster than the shared GEMM kernel. |
| Activation narrowing fused into the GEMM's load, weight dequantization on a second stream | Rejected: no gain. |
| hipBLASLt GEMM | Rejected: about 1%, not worth the dependency. |
