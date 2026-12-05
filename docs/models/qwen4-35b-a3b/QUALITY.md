# Qwen4-35B-A3B quality

There is no independent-implementation parity report for this model yet. What
exists and what is missing:

| Check | Result | Scope |
| --- | --- | --- |
| `tools/bench/tool_ladder.py`, 0 to 32K tokens | 18/18 for `UD-Q4_K_XL` and `UD-Q4_K_M` | MBufo HTTP, tool-call fidelity at growing context |
| Chat template | compact `<think></think>` framing (commit `afc5e098`) | reasoning on/off rendering |
| Logit/KL parity against an independent implementation | **not measured** | needs upstream llama.cpp with `qwen4exp` (now available) or the HF reference |
| MTP vs AR output agreement (greedy) | **not measured** | greedy speculation should reproduce AR |
| Vision (`mmproj-BF16`) parity | **not measured** | |

Replay and numerical-comparison conventions follow
[docs/models/README.md](../README.md): lower KL, total variation and relative
L2 are better; higher cosine is better. Tool-ladder success is a bounded
functional check, not a capability score.

## TODO

- [ ] Greedy token-agreement and KL of MBufo vs upstream llama.cpp (`qwen4exp`) on the benchmark prompts, AR.
- [ ] MTP vs AR completion hashes at 2K, 8K, 32K.
- [ ] Vision projector parity.