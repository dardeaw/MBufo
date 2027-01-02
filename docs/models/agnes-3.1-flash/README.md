# Agnes 3.1 Flash

[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md)

A multimodal mixture-of-experts model by Sapiens AI (Agnes-AI): about 42B
parameters plus a 20B n-gram table, text and image input, 1,048,576-token
context. It is the [Qwen4-35B-A3B](../qwen4-35b-a3b/README.md) layer
(`qwen4exp`, hidden 2048, 256 routed experts with top-8) repeated 48 times
instead of 40, with 12 full-attention layers. MBufo runs it with the same
engine, KV modes, MTP drafts and vision path.

Its chat template is the Qwen4 one plus a fixed system turn that tells the model
its name and developer. MBufo adds that turn, so a client's own system prompt is
kept alongside it.

**Official sampling defaults:** temperature 1.0, top-p 0.95, top-k 20.

## Model acquisition

| Artifact | Identity |
| --- | --- |
| [`pinkpink96/Agnes-3.1-Flash-GGUF`](https://huggingface.co/pinkpink96/Agnes-3.1-Flash-GGUF), `Q4_K_M` | revision `c4a6e9ae`, 2 shards, ~36 GiB |
| same repository, `mmproj-Agnes-3.1-Flash-BF16.gguf` | for images |
| same repository, `mtp-Agnes-3.1-Flash-Q8_0.gguf` | MTP draft |

The weights are Apache-2.0; the operator obtains them and accepts their terms
independently. MBufo does not ship or download them by itself. The admin
catalog card is `agnes-3.1-flash`. There is no DFlash2 draft for this model.

## Serve

```sh
mbufo serve llm \
  --model <models-dir>/agnes-3.1-flash/Agnes-3.1-Flash-Q4_K_M-00001-of-00002.gguf \
  --kv-quant q8 -c 262144 --sessions 1
```

The MTP draft and the projector are found beside the model. Use
`--speculative off` to run without drafts.

## Thinking

Efforts are `low`, `medium` and `xhigh` (default). `--think off` or
`reasoning_effort: none` turns thinking off.
