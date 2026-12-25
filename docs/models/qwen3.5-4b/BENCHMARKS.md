# Qwen3.5-2B / 4B benchmarks

Every request has a new 640 × 480 image; the first token includes the vision tower. Both servers run at their defaults with Qwen's
recommended sampling (temperature 1.0, top-p 0.95, top-k 20).

## Strix Halo

| 4B | MBufo | FLM v1.0.16 | vs FLM |
| --- | ---: | ---: | ---: |
| First token, image and question | **0.86 s** | 1.26 s | **1.5x** |
| First token, 320 more tokens of text | **1.47 s** | 1.57 s | **1.07x** |
| Output | **23.1 tok/s** | 17.2 tok/s | **1.34x** |
| 4 clients, total | **39.5 tok/s** | 15.3 tok/s | **2.6x** |

| 2B | MBufo | FLM v1.0.16 | vs FLM |
| --- | ---: | ---: | ---: |
| First token, image and question | **0.51 s** | 1.06 s | **2.1x** |
| First token, 320 more tokens of text | **0.78 s** | 1.34 s | **1.7x** |
| Output | **51.3 tok/s** | 28.0 tok/s | **1.8x** |
| 4 clients, total | **72 tok/s** | 23 tok/s | **3.1x** |

The Opus-distilled 4B has the same speed as the 4B.

GPU, `Qwen3.5-4B-Q4_K_M.gguf`:

| | MBufo | llama.cpp | vs llama.cpp |
| --- | ---: | ---: | ---: |
| Prefill, 512 tokens | **2,715 tok/s** | 1,832 tok/s | **1.48x** |
| Decode, 128 tokens | 61.5 tok/s | 60.4 tok/s | 1.02x |

## Windows (Krackan)

| | Output |
| --- | ---: |
| 2B | 28.8 tok/s |
| 4B | 14.1 tok/s |

## Correctness

The invoice number in the test images was read correctly in 18 of 18 replies by the 4B and 17 of 18 by the 2B.
Batched replies can differ in wording from single ones.
