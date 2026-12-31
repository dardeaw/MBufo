# Neutrino-2 benchmarks

## Strix Halo

No numbers for this version yet. The engine targets this chip, so it is expected
to work: please try it and [open an issue](https://github.com/dardeaw/MBufo/issues/new)
with your results or any problem (memory size, operating system, command,
prompt length and tok/s).

## Windows (Krackan)

Krackan Point (Ryzen AI 7 350 class): Radeon 860M (`gfx1152`, 8 compute units;
Strix Halo has 40), NPU, 24 GB of shared memory, Windows 11. Packed GGUF,
`--device fusion`, `--kv-quant q8`, `-c 65536`, one session, no draft. Each
prompt is unique text without prefix reuse; one request per length.

| Prompt tokens | Prefill |
| ---: | ---: |
| 4,040 | 634 tok/s |
| 8,011 | 623 tok/s |
| 16,130 | 591 tok/s |
| 33,307 | 527 tok/s |
| 64,845 | 469 tok/s |

With the Eagle3 draft loaded, a prompt of 33,307 tokens prefills at 477 tok/s.

| Decode, 96 to 160 tokens after 1K to 6K prompts | Speed |
| --- | ---: |
| No draft | 12.9-13.8 tok/s |
| Eagle3 draft, free-form reasoning text | 10.2-12.0 tok/s |

| Fusion setting | GPU memory in use |
| --- | ---: |
| 16K context | 10,206 MiB |
| 64K context | 11,025 MiB |
| 64K context, Eagle3 draft | 11,779 MiB |

Prefill falls with the prompt length because the eight attention planes that
keep the whole context run on the GPU alone. The NPU computes the experts of
one chunk while the GPU computes the attention of the next.
