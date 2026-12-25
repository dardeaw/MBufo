# Swift Qwen4-35B-A3B

[Benchmarks](BENCHMARKS.md) · [Qwen4-35B-A3B](../qwen4-35b-a3b/README.md)

A fine-tune of Qwen4-35B-A3B by UkisAI, trained to think for fewer tokens. The
architecture (`qwen4exp`) is unchanged: tensor names, shapes and formats of the
`Q8_0` file match the base model's. MBufo runs it with the same engine and no
model-specific code, and it takes the same KV modes, vision projector and MTP
draft as [Qwen4-35B-A3B](../qwen4-35b-a3b/README.md).

**Official sampling defaults:** temperature 1.0, top-p 0.95, top-k 20, with
thinking at `xhigh`. Requests that leave sampling out get these.

## Model acquisition

| Artifact | Identity |
| --- | --- |
| [`ukisai/Swift-Qwen4-35B-A3B-GGUF`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF), `Q4_K_XL` (recommended) | 2 shards, 33.75 GiB |
| same repository, `Q8_0` | 2 shards, 55.88 GiB |
| same repository, `mmproj-BF16.gguf` | 0.84 GiB, for images |
| MTP sidecar `mtp-Qwen4-35B-A3B-Q8_0.gguf` | from the base model; Swift keeps the base model's MTP head |

The weights are Apache-2.0. The operator obtains them; MBufo does not ship or
download them by itself. The admin catalog card is `swift-qwen4-35b-a3b`.

## Serve

```sh
mbufo serve llm \
  --model <models-dir>/swift-qwen4-35b-a3b/Q4_K_XL/Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf \
  --mmproj <models-dir>/swift-qwen4-35b-a3b/mmproj-BF16.gguf \
  --speculative mtp --mtp-model <models-dir>/qwen4-35b-a3b/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --kv-quant q8 -c 262144 --sessions 1 --served-model-name Swift-Qwen4-35B-A3B
```

Pass `--served-model-name`: the files carry the name `Src`, which the server
would otherwise show as the model id. Like the base model it always thinks;
requests to turn thinking off run at `low`.

## Status

Checked on 2026-12-25 with MTP and `q8` KV:

| Check | `Q4_K_XL` | `Q8_0` |
| --- | --- | --- |
| Six questions (Chinese, English, code, one image) | all correct | all correct |
| `tool_ladder.py`, 0 to 32K tokens | 12/12 | not run |

Long Chinese answers sometimes contain a stray Japanese or simplified character,
or a garbled word. Both quantizations did this; the base model was not checked
for it.
