# 4-bit KV cache (`--kv-quant k8v4`, `k4v8`, `q4`)

`k8v4` (8-bit keys, 4-bit values) is the CLI default. `q8` is the
reference-quality setting.

## Why split the two

Keys and values fail differently. A key error moves every attention score, so
it changes *which* positions the model looks at; a value error only perturbs
*what* it reads once the choice is made, and it averages out across the
residual stream. On this model the attention is close to one-hot, which makes
the value route the one place where precision can be spent.

## What changes

| | key block | value block | K + V per position |
| --- | --- | --- | --- |
| `q8` | 34 B | 34 B | 1088 B |
| `k8v4` | 34 B | **18 B** | **832 B** (−23.5%) |
| `k4v8` | **18 B** | 34 B | **832 B** (−23.5%) |
| `q4` | **18 B** | **18 B** | **576 B** (−47.1%) |

The value block is 16 bytes of packed nibbles plus the same `f16` block scale,
which moves from offset 32 to offset 16. Element `2b` is the low nibble and
`2b + 1` the high nibble of byte `b`; codes are signed two's complement on a
`max|block| / 7` grid. Keys, the indexer and the pooled block keys are
unchanged.

At 262144 context over the 12 full-attention layers that is 3.42 GB → 2.62 GB
of KV per session, about 800 MB saved per session.

## Selecting a mode

Pass `--kv-quant` to the server, or set `kv_cache_quant` for one model:

```bash
mbufo serve llm --model <model.gguf> --kv-quant k8v4
```

| Model | Modes |
| --- | --- |
| Flash-Next, Qwen4-35B-A3B, Gemma 4 | all |
| Inkling-2-Mini | `f16`, `q8`, `k8v4`; `k4v8` runs as `q8` and `q4` as `k8v4`, because its keys stay at 8-bit or above |
| Qwen 27B, Muse Glimmer, other GGUF models | `f16`, `q8`; a 4-bit mode runs as `q8` |
| Laguna, DeepSeek V4 | `f16` |

Flash-Next and Qwen4-35B-A3B fix their layout when the model loads, so loading
another model with a different mode does not change it.

## Values are never rotated

Flash-Next and Qwen4-35B used to apply the 4-bit key
rotation (`MBUFO_KV_Q4_ROT`) to outlier value blocks. The matrix-core prefill
reader undid it for keys only, so those values were read wrong: Qwen4-35B
called plain short questions garbled, and Flash-Next called a Chinese one
nonsensical. Values are now stored without rotation and both answer normally.

## What was measured

Qwen3.8-Flash-Next ROCmFP4. Three texts (an English document, C++ code and a
Chinese document), a prompt of about 4K tokens each, then every mode decodes the
same tokens as the `f16` run: 961 steps in total. Two `f16` runs are identical.

| mode | mean KL vs `f16` | median | p99 | max | same top token | KV bytes/pos |
| --- | --- | --- | --- | --- | --- | --- |
| `q8` | 0.0072 | 0.0023 | 0.059 | 0.184 | 95.4% | 1088 |
| `k8v4` | 0.0180 | 0.0065 | 0.130 | 0.768 | 92.1% | 832 |
| `k4v8` | 0.0147 | 0.0050 | 0.138 | 0.274 | 92.6% | 832 |
| `q4` | 0.0223 | 0.0076 | 0.179 | 0.483 | 91.8% | 576 |

Mean KL per text:

| mode | English | C++ | Chinese |
| --- | --- | --- | --- |
| `q8` | 0.0150 | 0.0030 | 0.0063 |
| `k8v4` | 0.0318 | 0.0098 | 0.0172 |
| `k4v8` | 0.0306 | 0.0057 | 0.0133 |
| `q4` | 0.0409 | 0.0115 | 0.0209 |

`k8v4` and `k4v8` use the same memory and are close; `k4v8` has the lower mean
here. KL measures drift from `f16`, not task accuracy. Do not judge a mode from
a short prefill probe: a 33-token prompt could not separate `q4` from `k8v4`.

## Reproducing the numbers

```bash
PROBE=build/gpu-test/tests/models/qwen38_flash_next/qwen38_flash_next_gpu_probe
ARGS="--model <flash-next.gguf> --prompt-file prompt.txt"

$PROBE $ARGS --dump f16.bin
$PROBE $ARGS --kv-q8 --dump q8.bin
$PROBE $ARGS --kv-q8 --kv-value-4bit --dump k8v4.bin
$PROBE $ARGS --kv-q8 --kv-key-4bit --dump k4v8.bin
$PROBE $ARGS --kv-q8 --kv-key-4bit --kv-value-4bit --dump q4.bin
```

Dumps are `rows * 248320` float32 logits. The probe needs the whole
device, so stop any served instance first.

## 4-bit keys

4-bit keys use the same 18-byte block as 4-bit values: 16 packed
nibble bytes (element `2b` in the low nibble, `2b+1` in the high) followed by
an f16 scale at offset 16. One lane owns a whole 32-element block, so both
nibbles of a payload byte are written by the same lane and no read-modify-write
window exists. Keys are range 7 (4-bit signed) in this mode instead of range
127.
