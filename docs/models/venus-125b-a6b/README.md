# Agent-Venus-125BA6B

[Agent-Venus-35BA3B](../venus-35b-a3b/README.md) ·
[Qwen3.8 Flash-Next](../qwen3.8-flash-next/README.md)

A multimodal MoE agent fine-tune of Qwen3.8 Flash-Next by inclusionAI, trained
for tool use, file operations, browser and desktop (computer) use, agentic
search and terminal coding. The architecture (`qwen4exp`: 48 trunk layers plus
one next-token prediction layer, hidden 2560, 24 attention heads with 2 KV
heads, 512 routed experts with top-10, expert width 640, hyper-connection
streams with low rank 320) is identical to [Qwen3.8
Flash-Next](../qwen3.8-flash-next/README.md). MBufo runs it with the same
engine and no model-specific code; it takes the same KV modes, vision
projector and MTP draft as the base model.

**Official sampling defaults:** temperature 1.0, top-p 0.95, top-k 20, with
thinking at `xhigh`. Requests that leave sampling out get these.

## Model acquisition

| Artifact | Identity |
| --- | --- |
| [`bartowski/Agent-Venus-125BA6B-GGUF`](https://huggingface.co/bartowski/Agent-Venus-125BA6B-GGUF), `Q4_K_M` (recommended) | 4 shards, ~110 GiB |
| same repository, `Q8_0` | 6 shards, ~191 GiB |
| same repository, `mmproj-Agent-Venus-125BA6B-bf16.gguf` | for images |
| MTP sidecar `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | from the base model; Venus keeps the base model's MTP head |

The weights carry the qwen-community-1.0 license; the operator obtains them
and accepts their terms independently. MBufo does not ship or download them by
itself. The admin catalog card is `venus-125b-a6b`.

## Serve

```sh
mbufo serve llm \
  --model <models-dir>/venus-125b-a6b/Q4_K_M/Agent-Venus-125BA6B-Q4_K_M-00001-of-00004.gguf \
  --mmproj <models-dir>/venus-125b-a6b/mmproj-Agent-Venus-125BA6B-bf16.gguf \
  --speculative mtp --mtp-model <models-dir>/qwen3.8-flash-next/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  --kv-quant q8 -c 262144 --sessions 1 --served-model-name Agent-Venus-125BA6B
```

Pass `--served-model-name`: the GGUF carries the base model's name, which the
server would otherwise show as the model id. Native context is 262144.

## Status

Architecture-identical to the base model; the engine loads and serves it
through the same `qwen38_flash_next` path with no model-specific code. No
MBufo-side benchmark or quality qualification has been run for this card yet;
see the [base model's benchmarks](../qwen3.8-flash-next/BENCHMARKS.md) for
the architecture's measured behaviour.
