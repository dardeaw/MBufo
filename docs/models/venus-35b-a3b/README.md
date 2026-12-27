# Agent-Venus-35BA3B

[Agent-Venus-125BA6B](../venus-125b-a6b/README.md) ·
[Qwen4-35B-A3B](../qwen4-35b-a3b/README.md)

A multimodal MoE agent fine-tune of Qwen4-35B-A3B by inclusionAI, trained for
tool use, file operations, browser and desktop (computer) use, agentic search
and terminal coding. The architecture (`qwen4exp`: 40 trunk layers plus one
next-token prediction layer, hidden 2048, 16 attention heads with 2 KV heads,
256 routed experts with top-8, expert width 512, hyper-connection streams with
low rank 256) is identical to [Qwen4-35B-A3B](../qwen4-35b-a3b/README.md).
MBufo runs it with the same engine and no model-specific code; it takes the
same KV modes, vision projector and MTP draft as the base model.

**Official sampling defaults:** temperature 1.0, top-p 0.95, top-k 20, with
thinking at `xhigh`. Requests that leave sampling out get these.

## Model acquisition

| Artifact | Identity |
| --- | --- |
| [`bartowski/Agent-Venus-35BA3B-GGUF`](https://huggingface.co/bartowski/Agent-Venus-35BA3B-GGUF), `Q4_K_M` (recommended) | single file, ~36 GiB |
| same repository, `Q8_0` | 2 shards, ~60 GiB |
| same repository, `mmproj-Agent-Venus-35BA3B-bf16.gguf` | for images |
| MTP sidecar `mtp-Qwen4-35B-A3B-Q8_0.gguf` | from the base model; Venus keeps the base model's MTP head |

The weights are Apache-2.0; the operator obtains them and accepts their terms
independently. MBufo does not ship or download them by itself. The admin
catalog card is `venus-35b-a3b`.

## Serve

```sh
mbufo serve llm \
  --model <models-dir>/venus-35b-a3b/Agent-Venus-35BA3B-Q4_K_M.gguf \
  --mmproj <models-dir>/venus-35b-a3b/mmproj-Agent-Venus-35BA3B-bf16.gguf \
  --speculative mtp --mtp-model <models-dir>/qwen4-35b-a3b/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --kv-quant q8 -c 262144 --sessions 1 --served-model-name Agent-Venus-35BA3B
```

Pass `--served-model-name`: the GGUF carries the base model's name, which the
server would otherwise show as the model id. The GGUF's native context is
1048576; serve examples cap it at 262144 like the base model's.

## Status

Architecture-identical to the base model; the engine loads and serves it
through the same `qwen38_flash_next` path with no model-specific code. No
MBufo-side benchmark or quality qualification has been run for this card yet;
see the [base model's benchmarks](../qwen4-35b-a3b/BENCHMARKS.md) for the
architecture's measured behaviour.
