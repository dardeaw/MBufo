# MBufo

专为 AMD Strix Halo（`gfx1151`）打造的高并发推理引擎，面向生产环境，在公平调度下同时服务多种模型与多种量化格式，并以 FlashAttention、Split-K 解码注意力和高效的 KV 缓存压缩节省内存。

最初源自 [gufo](https://github.com/gufo-org/gufo)，之后已大幅重写。

> [English Version](README.md) · [繁體中文版](README.zh-Hant.md)

## 主打模型

MBufo 的旗舰模型为 **Qwen4-35B-A3B**、**Qwen3.8 Flash-Next** 与 **Mistral 5 Nano**（95B-A7B Preview）。

| 模型 | Prefill | Decode | 备注 |
| --- | --- | --- | --- |
| **Qwen4-35B-A3B** Q4_K_XL | 3,051 tok/s（2K）/ 2,735（128K） | 散文 87 tok/s，支持 MTP/DFlash2 投机解码 | 单流表见 [§2](#2-高并发架构)。 |
| **Qwen3.8 Flash-Next**（125B-A6B）ROCmFP4 | 1,733 tok/s（2K）/ 1,585（128K） | 散文 54 tok/s，重复文本 78（MTP） | 单流表见 [§2](#2-高并发架构)。 |
| **Mistral 5 Nano**（95B-A7B）MXFP4_MOE / UD-Q4_K_XL | 2,040（2K）/ 2,012（32K）/ 2,079（128K）tok/s | 散文／斐波那契 37 tok/s（temp 0.4，草稿未启用），**JSON 78.5／代码 72.9／重复 67.3 tok/s（temp 0，MTP）**；常规解码 38 tok/s；8 路并发合计 115 tok/s | 预览版。混合批处理解码、分层预填充、Mistral 工具调用；该架构没有 llama.cpp 可对照。[模型卡](docs/models/mistral-5-nano/README.md)、[性能](docs/models/mistral-5-nano/BENCHMARKS.md)。 |

Mistral 5 Nano：MXFP4_MOE 已完整实测；UD-Q4_K_XL 常规解码同为 38 tok/s（预填充与 MTP 未测）。

<img width="1429" alt="MBufo Multi-Model Router & Control Plane (/admin)" src="assets/mbufo-admin.png" />

**核心特点**

- **多模型单端口**（[§1](#1-支持模型)、[§4](#4-启动admin-与-mcp-指南)）：35 笔 `model_mapping.json` 条目与 10 张 in-process NPU 视觉／OCR／生图卡片并行服务，可于 `/admin` 动态热加载与卸载。
- **高并发**（[§2](#2-高并发架构)）：单台 Strix Halo 节点在 16 路以上并发下保持满载，每路最长可达 256K 上下文。
- **公平调度**（[§2](#2-高并发架构)）：预填充与解码统一混合批处理，配合防饥饿调度，高负载下不会有请求被饿死。
- **投机解码**（[§2](#2-高并发架构)）：支持 MTP（Qwen、Mistral 5 Nano）、DFlash2（Qwen、Glimmer 1.5）与 DSpark。
- **FlashAttention 与 Split-K 注意力**（[§3](#3-低精度计算与成本优化)）：WMMA FlashAttention 预填充与 Split-K 解码注意力，让长上下文解码从短提示到 256K 都保持在内存带宽上限附近。
- **高效 KV 缓存**（[§3](#3-低精度计算与成本优化)）：分块 INT8 与 4-bit 紧凑布局，显著降低每个会话占用的内存。
- **低精度计算与量化格式**（[§3](#3-低精度计算与成本优化)）：支持 K 系列、IQ4、MXFP4、ROCmFP4 等降低内存带宽与成本，详见[模型总清单](docs/MODEL_CATALOG.zh-CN.md#3-支持的量化格式)。
- **多模型 MCP Server**（[§4](#4-启动admin-与-mcp-指南)）：单一端点统一整合 MCP 工具，涵盖对话、视觉、OCR、ASR、TTS、决策、向量嵌入、重排与生图等所有已加载模型（[启动与 MCP 配置指南](docs/SETUP_AND_MCP.zh-CN.md)）。
- **双操作系统支持（Linux 与 Windows）**：原生支持 Linux（Strix Halo）与 Windows（Krackan / Strix Halo，含 `mbufo-tray` 系统托盘启动器），共用同一套 `/admin` 控制台、OpenAI 兼容 API 与 XDNA2 NPU kernel（[Windows NPU 移植说明](docs/WINDOWS_NPU_PORT.md)）。
- **NPU 异构优化**：原生 XDNA2 fused decode layer、`d=64`/`d=128` FlashAttention、融合 QKV 与 AVX-512 BF16/VNNI `HostLmHead`（Q8/Q4）＋ `PoolFor` CPU 异构卸载；在 Qwen3.5-2B/4B 与 EmbeddingGemma 2 上领先 `FLM v1.0.16`，Whisper-V3-Turbo warm 打平、cold 快 1.93x（[NPU 异构武功秘笈](docs/NPU_HETEROGENEOUS_PLAYBOOK.md)、[基准测试](docs/BENCHMARKS.md)）。

**目录：** [支持模型](#1-支持模型) · [高并发架构](#2-高并发架构) · [低精度与内存](#3-低精度计算与成本优化) · [启动与 MCP](#4-启动admin-与-mcp-指南) · [性能基准](#性能基准gfx1151-strix-halo) · [构建](#从源码构建) · [文档索引](#文档索引) · [限制](#兼容性与限制)

---

## MBufo 核心特性

| 特性 | 指标 | 说明 |
| --- | --- | --- |
| **极速响应** | **短请求 TTFT 0.7 秒** | 具备防饥饿公平调度机制，短请求即便遭遇 25 万 token 超长 Prefill 并发，首字延迟仍稳定压在 0.7 秒内，保证输出位元精确无失真。 |
| **极致省容** | **KV 缓存显存减半** | Blocked-Q8 缓存架构让单一 262,144 (256K) token 请求的 KV 占用从 6.44 GB 骤降至 3.42 GB（4-bit 模式更可低至 1.81 GB）。 |
| **全能托管** | **35 笔目录条目**（`28` GGUF、`3` GPU safetensors）＋ **10 张 NPU 视觉／OCR／生图卡片** | 单一 HTTP 端口统筹服务，涵盖对话、MoE、视觉、OCR、ASR、TTS、决策、向量嵌入、重排与生图，支持动态热加载与无重启卸载。 |

> §2 与 §3 中除 llama.cpp 对比以外的数据（混合批次、公平性、并发引擎对比、int8 WMMA）来自早期版本，记录于 `docs/MIXED_BATCH.md` 与 `docs/KV-V4.md`。llama.cpp 对比与「基准测试」一节已在本版本重新测量。 Flash-Next Q8 KV prefill 数据（v0.41.2，约 1,611–1,669 tok/s）来自各自版本的 CHANGELOG，并未为本 README 重新测量。

---

## 1. 支持模型

模型按执行后端（**GPU** 与 **NPU**）与类别划分，并按**模型发布顺序由新到旧**排列。完整规格与支持量化格式请见 **[模型总清单](docs/MODEL_CATALOG.zh-CN.md)**。

### GPU（HIP）

| 类别 | 模型（新 → 旧） |
| --- | --- |
| **对话／编程／推理** | Mistral 5 Nano (95B-A7B) · Muse Glimmer 1.5 (30B) · Qwen4-35B-A3B · Inkling-2-Mini (26B-A5.4B) · DeepSeek V4.1 / V4 Flash · Tiel-Coder / Cyber-Tiel-Coder (35B-A3B) · Ornith-1.5-35B-A3B · Qwen3.8 Flash-Next (125B-A6B) · Qwen3.8 27B · Laguna 2.1 (XS / S) · Qwen3.6-35B-A3B · Gemma 4 (26B-A4B / 12B / E4B / E2B) · Qwen3.5 (35B-A3B / 9B / 4B / 2B / 0.8B) · GPT-OSS (120B / 20B) · Llama-3.1-8B |
| **视觉（VLM）** | LFM3-VL-2B *(GGUF + mmproj)* |
| **向量嵌入与重排** | EmbeddingGemma 2 · Qwen3-Embedding 0.6B · Qwen3-Reranker 0.6B · bge-reranker-v2-m3 · bge-m3 |
| **图像／影音／音乐** | Qwen-Image-2.1 · YuE2-3B · MiniMax H3 |

### NPU（+ CPU 异构，XDNA2）

| 类别 | 模型（新 → 旧） |
| --- | --- |
| **多模态 LLM** *（经 `/v1/vision`）* | Qwen3.5-4B Opus-Distilled v2 *（推理蒸馏 + 原厂 ViT）* · Qwen3.5 (4B / 2B) |
| **视觉（VLM）** | LFM3-VL-2B · Qwen3-VL-2B · InternVL2.5-1B |
| **OCR** | PP-OCRv5 · GOT-OCR2 |
| **语音（ASR / TTS）** | Qwen3-ASR 1.7B · Qwen3-TTS 12Hz 1.7B · Whisper-V3-Turbo |
| **决策** | D3-Decide (lite / nano / mini / turbo / ultra) |
| **向量嵌入与重排** | EmbeddingGemma 2 · Qwen3-Embedding 0.6B · Qwen3-Reranker 0.6B · bge-reranker-v2-m3 · bge-m3 · SigLIP (base / so400m) |
| **生图** | MOSS-Image-SFT · FLUX.2-klein-4B · Z-Image-Turbo |

---

## 2. 高并发架构

在高并发服务场景中，吞吐量并非唯一指标。系统能否在满载下保持高可用，关键取决于两大核心要素：

- **ITL（Inter-Token Latency，Token 间延迟）**：请求进入流式生成后的输出间隔。若为批次吞吐而让流在 Prefill 阶段长时间冻结，将严重损害交互体验。
- **调度公平性（Fairness）**：严格保障不同请求、Session 与客户端之间的公平性，避免长 Prompt 独占硬件算力导致短对话饥饿中断。

上游调度具备分块 Prefill（`--prefill-chunk`）与优先 Decode 的基础架构，但在两者切换时，传统做法需要分别对模型权重进行两次扫描，造成调度空隙与延迟损耗。MBufo 通过深度融合解决了这个瓶颈。

### 统一混合批处理（Unified Mixed-Batch）

MBufo 将 Prefill Chunk 与 Decode 步骤合并至同一个 `ForwardBatch` 与注意力内核中执行，每轮计算在推进 Prefill 的同时立即输出到期的 Decode Token。

- **延迟缩短 2 倍**：流式请求在 5 批次下的 Token 间隔由 121 ms 缩短至 **57 ms**（仅需单次权重扫描）。
- **满载稳定**：16 路 sustained 并发下，平均耗时由 17.0 秒缩减至 **15.3 秒**，尾部延迟大幅收敛。
- **硬件高利用率**：16 路满载运行时 GPU 利用率维持在 99%，输出完全位元精确、零错误。
- **批次上限扩展**：支持高达 32 Sessions / 1024 Rows 批次规模。

> 混合批处理仅重排任务执行时机，不变更任何模型运算语义。默认已开启；亦可通过环境变量 `MBUFO_MIXED_BATCH=0` 切换回传统调度模式。设计细节与验证矩阵请参阅 [docs/MIXED_BATCH.md](docs/MIXED_BATCH.md)。

### DecodeBatch 与 Split-K Decode 算子

在服务层将 Decode 步骤以预处理批次推进（`StepDecodeBatch` / `ExecutePreparedDecodeBatch`），底层注意力内核全面接入共用 Split-K 解码读取器（`blocked_splitk`）。在共用 Q8 下，Gemma 4 SWA 层解码性能提升，27B 注意力层直接读取开销极低，且 F16 输出维持全精度位元精确。

### 单流速度：Flash-Next、Qwen4、27B 与 Mistral 5 Nano

单节点 Strix Halo、一次一个请求、冷启动 KV、F16 KV、开启投机解码（tok/s，本版本经 HTTP 服务测量）。完整表格见「性能基准」一节。

| 模型 | Prefill 2K | Prefill 32K | Prefill 128K | Decode（散文） | Decode（重复文本） |
|---|---|---|---|---|---|
| Flash-Next ROCmFP4 | 1733 | 1679 | 1585 | 54.4 | 78.0 |
| Flash-Next Q4_K_XL | 1719 | 1672 | 1587 | 52.1 | 81.7 |
| 27B Q4_K_XL | 533 | 525 | 382 | 24.6 | 55.7 |
| 27B FP4-FAST | 534 | 512 | 392 | 22.5 | 52.5 |
| Qwen4-35B Q4_K_XL | 3051 | 2950 | 2735 | 87.1 | 69.1 |
| Qwen4-35B Q4_K_M | 3074 | 2937 | 2732 | 81.0 | 218.5 |
| Mistral 5 Nano MXFP4_MOE | 2040 | 2012 | 2079 | 37.0* | 67.3 |

Mistral 5 Nano（MXFP4_MOE、MTP 开启、`-c 140000`）：Prefill 为合成文本提示约 2K / 32K / 128K token（2,070 / 32,264 / 127,744），Decode 为 400 token greedy（长文提示 / “banana x200”提示）。常规解码在短提示下为 38 tok/s。

### 负载下三引擎对比（启用 MTP）

在相同测试框架与充分预热环境下（并发 1 / 2 / 3 / 4 之总 TPS 与每 Session TPS）：

| 引擎 | 总 TPS | 每 Session TPS | Fairness A / B |
| --- | --- | --- | --- |
| A (Halogen) | 85 / 82 / 75 / 88 | 85 / 41 / 25 / 22 | 322 / 1140 |
| B (gufo) | 57 / 64 / 108 / 127 | 57 / 32 / 37 / 33 | 15 / 399 |
| **C (MBufo)** | **66 / 83 / 110 / 129** | **66 / 42 / 38 / 33** | **19 / 187** |

MBufo 在多路负载下展现出最优秀的线性扩展能力（总吞吐平稳攀升至 129 TPS，单路速率平缓），且具备最佳的公平性指标。

### 公平调度防饥饿架构

为杜绝超长 Prefill 挤压短请求首字延迟，MBufo 实现三层调度防护机制：

1. **SRTF（Shortest Remaining Time First）Prefill 调度**：剩余分块 ≤1 的短 Prefill 优先排入执行，避免短任务在队尾无谓等待。
2. **饥饿解码优先抢占（Starvation Preemption）**：当有请求等待 Session 槽位时，长 Prefill 会主动让路、优先排空常驻 Decode，以最快速度释放槽位（上限 32 轮，避免 Prefill 自身饥饿）。
3. **Near-Done 闸门机制**：仅在常驻解码器距离结束 ≤64 Tokens 时触发抢占，若常驻均为长篇输出则不盲目延后 Prefill，兼顾整体通畅度。

| 评测指标（gfx1151，FP4 + f16 + MTP + 4 sessions） | 实测表现 |
| --- | --- |
| Fairness-A 退化比 | **160 → 0.7** |
| Fairness-B 退化比 | **856 → 105** |
| 短请求 TTFT（首字延迟） | **3.4 秒 → 0.1 秒** |
| ITL（Token 间延迟） | 稳定不增加 |
| 贪婪输出正确性 | 位元一致（SHA 对比通过） |

### 高效投机解码（Speculative Decoding）

通过统一 Draft Registry 整合多种模型专属的草稿架构：

- **Flash-Next MTP**：并发宽度 2 / 3 / 4 下接受率维持在 **88.7% / 91.6% / 89.5%**，打破随批次衰减的瓶颈，总吞吐达到 97 / 111 / 133 tok/s。
- **27B DFlash2**：原生整合 Blocked-Q8 KV 缓存，验证流程直接写入 Blocked Sidecar，保持精准一致。
- **Gemma 4 MTP**：采用异步 GPU 草稿与单 Forward 验证，长上下文解码速度达 **74–86 tok/s**（`d=3` 深度下每轮平均接受 1.74–1.78 tokens）。
- **Inkling-2-Mini DSpark**：原生推测解码，搭配 DSpark 草稿头。
- **Muse Glimmer DFlash**：端到端投机接受率达 **~89%**。

### Prefix RAM 缓存与生产级 Session 配置

- 重复 Prefix 直接从内存缓存读取（共用边界、可自定义 RAM 上限），避免重复计算。
- 多 Session 调度经全面校准，消除并发时的阶梯式延迟，支持多路并行加速。

| 部署目标 | 建议参数配置 | 资源占用概况 |
| --- | --- | --- |
| 16 路高并发服务 | `--sessions 16 -c 65536 --kv-quant q8` | 约 103 GB（保留约 20 GB 冗余） |
| 8 路超长对话服务 | `--sessions 8 -c 131072 --kv-quant q8` | 约 101 GB（保留约 21 GB 冗余） |
| 4 路极限 256K 对话 | `--sessions 4 -c 262144 --kv-quant q8` | 约 101 GB（保留约 21 GB 冗余） |
| 单路极限 256K 对话 | `--sessions 1 -c 262144 --kv-quant q8` | 轻量占用，极致吞吐 |
| 单路最高精度 Prefill | `--sessions 1 -c 262144 --kv-quant f16` | 全精度 KV，无量化损耗 |

---

## 3. 低精度计算与成本优化

MBufo 主张精度与性能之间的平衡需经严格量测。推荐基准配置为 `--kv-quant q8` 搭配 ROCmFP4 或 Q4_K 权重。

### KV 缓存：Blocked Q8 与 4-bit 紧凑布局

底层将 Blocked Q8 KV 抽象为标准化编解码器，支持 Key 与 Value 独立选择 4-bit（每 32 元素占 18 字节）或 8-bit（每 32 元素占 34 字节）精度。共用核心整合了 Blocked 写入器、直读者、WMMA Prefill 读取器与 Split-K 解码读取器。

| 模式（`--kv-quant`） | 状态 | 每位置字节 | 256K 单 Session | 说明 |
| --- | --- | --- | --- | --- |
| `f16` | 基准 | 2048 B | 6.44 GB | 无 KV 量化的参考缓存。 |
| `q8` | 品质参考 | 1088 B | 3.42 GB | Blocked 8-bit Key 与 Value。 |
| `k8v4` | **CLI 预设** | 832 B | 2.62 GB | 8-bit Key、4-bit Value；同容量下 decode KL/argmax 最佳（docs/KV-V4.md）。 |
| `k4v8` | 选用 | 832 B | 2.62 GB | 4-bit Key、8-bit Value。 |
| `q4`（K4V4） | 选用 | 576 B | 1.81 GB | Key 与 Value 皆为 4-bit。 |

字节数为表格所测 Flash-Next 布局下的每位置数值；其他架构不同，例如 Qwen4-35B-A3B 仅 40 层中的 10 层保有 KV（2 个 KV 头、head_dim 256）。

- **`q8`**：量化模式中的品质参考；split-K 注意力保持精确连续性。
- **适用范围**：依模型目录，4-bit 模式提供给 Flash-Next、Qwen4-35B-A3B 与 Qwen 27B；其他 GGUF 模型使用 `q8` 或 `f16`，Laguna 与 Inkling 仅支持 `f16`。4-bit 网格为进程全局设定，对所有已加载模型生效。
- **4-bit 模式**：以 `--kv-quant` 选择（或在 `/admin/load` 中以 `kv_cache_quant` 逐模型指定）；内部会设定进程全局的 `MBUFO_KV_Q4` / `MBUFO_KV_V4` 网格。详见 [docs/KV-V4.md](docs/KV-V4.md)。
- **K4 旋转（`MBUFO_KV_Q4_ROT=adaptive|1`，实验性）**：Key 为 4-bit 网格时，量化前先对 Key 区块做带符号翻转的 32 点 Hadamard 旋转（`adaptive` 仅旋转峰值／RMS 高于 3.5 的区块；`1` 全部旋转），读取时于 WMMA Prefill 内核内反旋转。已旋转的区块以负的区块缩放值标记，因此缓存布局不变，旋转函数已抽至 `blocked_kv_codec.hpp` 与 NPU 共用。开启旋转后的 Prefill 与纯 K4 持平（Qwen4-35B-A3B UD-Q4_K_M：2K / 8K / 32K / 64K 为 3032 / 2987 / 2773 / 2709 tok/s，未开启为 2970 / 2936 / 2754 / 2695；见 [EXPERIMENTS.md](docs/models/qwen4-35b-a3b/EXPERIMENTS.md)）。GPU 品质增益尚未确立：在仅 K 的 CPU 参考研究（446 个位置）中，旋转并未降低相对未量化 Key 的 KL，而下一 token NLL 在误差范围很大的情况下偏向全旋转。
- **NPU LLM／VLM 支持（`MBUFO_NPU_KV_CACHE_FORMAT`）**：NPU 语言／视觉解码器共用同一份 `blocked_kv_codec.hpp` 布局（默认 `f32` 保跨模型完全一致；选用 `q8`／`q8_rot`／`k8v4`／`k8v4_rot`／`q4`／`q4_rot`，支持峰值／RMS > 3.5 自适应 Hadamard＋符号旋转）。前缀快照（`.mnps`）在所有 NPU LLM／VLM（`Qwen3.5-2B/4B`、`LFM3-VL-2B` 等）皆可压缩；非融合 CPU 注意力模型（如 `LFM3-VL-2B`）更可直接以融合 AVX-512 内核读取压缩缓存（Q 端预旋转＋V 端双累加器，零 per-token 逆 FWHT），融合 `.xclbin` 模型则跳过重复的 runtime 压缩写入以维持设备 KV BO 同步。`.102` Krackan 实测（`LFM3-VL-2B`）：`q4_rot` 将 `.mnps` 体积缩减 **5.36×**、`full_prefix` 耗时降 **28%**（`60.7 s → 43.9 s`）且输出 `IDENTICAL`；`k8v4_rot` 体积缩减 **4.07×**、耗时降 **27%**。详见 [docs/NEW_NPU_ENGINE_GUIDE.md](docs/NEW_NPU_ENGINE_GUIDE.md)。

### 权重精度架构

- **ROCmFP4 / ROCmFP4-FAST**：4.25 bpw 单尺度 FAST 专家解码借助 fp16 WMMA 矩阵核心硬件直驱，使 MoE Prefill 充分享受矩阵核心加速。在 gfx1151 上，FAST 模型在长文本 Prefill 下表现亮眼，解码更较传统方式大幅提升。
- **MXFP4**：支持 GPT-OSS 20B / 120B 原生 MXFP4 路由运算，Decode 端融合 MoE / QKV / 投影路径，120B 支持零拷贝流式上传。
- **Q4_K**：UD-Q4_K_XL 为 27B 与 Flash-Next 的参考优化架构；bge-m3 提供 Q4_K_M 加载器。
- **W8A8**：共用主机端 16-split varlen GEMM 核心，支持 Glimmer 与 Flash-Next Prefill。

### 注意力运算内核优化

- **int8 WMMA Direct Prefill**：单 Session Causal Prefill 直接读取 Blocked int8 缓存，跳过 F16 暂存反量化，14K Prefill 速度提升 **30%**（1085 → 1408 tok/s）。
- **Split-K Flash-Decoding**：结合融合解码 GEMV、融合 Norm / Residual / Epilogue 内核及设备端 Argmax。
- **Wide Prefill 全面覆盖**：针对所有宽于 Vector Batch 的 Prefill 请求启用融合投影与成对矩阵核心处理。

### 性能对比 llama.cpp（gfx1151 实测）

相同权重、贪婪解码、Release 构建，在同一台 Strix Halo 节点上对 llama.cpp `5d9e5ac30` 重新实测（Qwen4-35B-A3B 行为 `4066b9d40`，支持该模型的较新版本）。MBufo 经由 HTTP 服务端测量，数字含分词与请求开销；llama.cpp 使用 `llama-bench` / `llama-server`，并取其最佳批大小。Prefill 为约 2K token 的冷提示；Decode 为约 2K token 上下文下的生成速度；均未开启投机解码。MBufo 使用默认的分块 Q8 KV 缓存，llama.cpp 使用 F16（下文「性能基准」使用 F16）。正值代表 MBufo 更快。

| 模型（权重） | Prefill tok/s：MBufo / llama.cpp | 差距 | Decode tok/s：MBufo / llama.cpp | 差距 |
| --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B** (UD-Q4_K_XL) | 2999 / 1064 | **+182%** | 61.0 / 41.0 | +49% |
| **Qwen4-35B-A3B** (UD-Q4_K_M) | 3054 / 1088 | **+181%** | 61.1 / 40.6 | +51% |
| **Muse Glimmer 1.5 30B**（UD-Q4_K_XL） | 516 / 398 | **+30%** | 12.6 / 13.2 | -5% |
| **Muse Glimmer 1.5 30B**（UD-Q4_K_XL，DFlash2，thinking 開）| 520 / 423 | **+23%** | 148 / 139 | +6% |
| **Laguna-S-2.1**（Q4_K_M） | 652 / 497 | **+31%** | 26.6 / 26.6 | 0% |
| **Laguna-XS-2.1**（Q4_K_M） | 1586 / 930 | **+71%** | 60.4 / 61.8 | -2% |
| **DeepSeek V4 Flash**（IQ2_XXS 混合） | 432 / 63 | **+586%** | 15.8 / 14.2 | +12% |
| **Qwen3.6-35B-A3B**（UD-Q4_K_XL） | 2130 / 1230 | **+73%** | 54.4 / 50.7 | +7% |
| **Gemma 4 26B-A4B**（Q4_0） | 2689 / 1728 | **+56%** | 55.3 / 53.2 | +4% |
| **GPT-OSS 120B**（Q4_K_M） | 1226 / 1089 | **+13%** | 52.3 / 52.4 | 0% |

Embedding 与重排序（经由 HTTP 服务端的单次请求，长度单位为 token）：

| 模型（权重） | MBufo / llama.cpp | 差距 |
| --- | --- | --- |
| **bge-m3**（Q4_K_M），0.9K | 16651 / 5663 tok/s | **+194%** |
| **bge-m3**（Q4_K_M），1.7K | 14101 / 5032 tok/s | **+180%** |
| **bge-m3**（Q4_K_M），5K | 7426 / 3324 tok/s | **+123%** |
| **bge-m3**（FP16），1.7K | 13895 / 4962 tok/s | **+180%** |
| **Qwen3-Embedding-0.6B**（Q8_0），0.9K | 15481 / 7454 tok/s | **+108%** |
| **Qwen3-Embedding-0.6B**（Q8_0），1.7K | 13981 / 5301 tok/s | **+164%** |
| **Qwen3-Embedding-0.6B**（Q8_0），3.4K | 11356 / 4700 tok/s | **+142%** |
| **bge-reranker-v2-m3**（Q4_K_M），64 篇文档 | 76.9 / 38.0 docs/s | **+102%** |
| **bge-reranker-v2-m3**（FP16），64 篇文档 | 73.1 / 34.3 docs/s | **+113%** |
| **Qwen3-Reranker-0.6B**（Q8_0），64 篇文档 | 41.1 / 28.1 docs/s | **+46%** |

说明：
- DeepSeek V4 的对照为该 llama.cpp 构建自带的 `deepseek4` 支持，使用默认批大小 512；本次未使用 ds4 参考项目。
- llama.cpp 批大小：Gemma 4 与 Glimmer 为 2048，Qwen3.6 为 1024（2048 曾使测试机死机，其最佳成绩可能更高），GPT-OSS 经 `llama-server` 为 8192。
- bge-m3 单次输入可达模型原生的 8192 token。输入长度会按约 12% 的间隔分桶并做精确的键遮罩，不同长度的请求因此共用已调优的 GEMM 方案；调优结果缓存在磁盘（`MBUFO_TUNE_CACHE`，默认 `~/.cache/mbufo/bge_tune_v1.txt`），新形状的第一次请求仍需付出一次性调优时间。
- Qwen3-Reranker：MBufo 套用该模型要求的提示模板（每篇文档约多 27% token），并且每次请求只预填一次共用的系统指令与查询前缀，而不是每篇文档各算一次（得分完全相同）。该 llama.cpp 构建的 `/rerank` 未套用，在 8 篇相关与 40 篇无关文档的测试中，它的前 8 名里没有任何一篇相关文档，MBufo 则把 8 篇相关文档全排在最前。

- Inkling-2-Mini（UD-Q4_K_M、h6，关闭推测解码，经 HTTP 服务测得）：2K tokens prefill 1,325 tok/s，23K tokens 1,053 tok/s；2K 上下文 decode 31.6 tok/s。该 llama.cpp 版本无法加载其循环架构，故无 llama.cpp 对照。

- Qwen4-35B-A3B（`UD-Q4_K_M`，F16 KV，经 HTTP，空闲 GPU，贪婪解码，128 tokens，llama.cpp `4066b9d40`）：Prefill 于 2K 为 **3,090 / 1,088 tok/s**、62K 为 **2,900 / 691 tok/s**（MBufo / llama.cpp）。关闭投机解码时 Decode 于 2K 为 **62.0 / 40.6 tok/s**、62K 为 **60.3 / 30.9 tok/s**。开启 DFlash2 投机解码后，`UD-Q4_K_XL` 代码贪婪生成达 **116.8 tok/s**，`UD-Q4_K_M` 重复文本生成达 **218.5 tok/s**（完整 F16 KV 阶梯与接受率见[基准测试专页](docs/models/qwen4-35b-a3b/BENCHMARKS.md)）。

- EmbeddingGemma 2（BF16，文本路径；`tools/convert/embeddinggemma2_to_gguf.py`）尚不受 llama.cpp 支持，因此没有 llama.cpp 对照。MBufo 的向量与独立的 PyTorch 实现一致（6 段 4 到 908 token 的文本，余弦相似度 1.000000）。经 HTTP 服务，15 到 23 token 的请求约 10 ms，908 token 为 76 ms（11.9K tok/s）；同一节点上以 32 个 CPU 线程（FP32）运行的 PyTorch 实现，13 token 需要 24.7 ms，908 token 需要 364 ms（这台机器上的 PyTorch ROCm 无法运行）。

---

## 4. 启动、/admin 与 MCP 指南

完整模型规格与量化格式、`/admin` 操作、MCP Server 接线与 Agent 客户端配置请见下方专章：

| 指南 | 内容 |
| --- | --- |
| **[模型总清单](docs/MODEL_CATALOG.zh-CN.md)** | 完整 GPU 与 NPU 模型矩阵、双路径说明与支持量化格式 |
| **[启动、/admin 与 MCP](docs/SETUP_AND_MCP.zh-CN.md)** | 启动参数、`/admin` 控制台、REST API 与 MCP Server 配置 |
| **[Agent 客户端配置](docs/AGENT_CLIENTS.zh-CN.md)** | OpenCode、DSH、Codex 接线、Thinking 控制与防重复循环规范 |

快速启动预览（完整参数与 API 示例请见[启动、`/admin` 与 MCP 配置指南](docs/SETUP_AND_MCP.zh-CN.md)）：

```sh
MBUFO_MODELS_DIR=/path/to/models ./build/release/mbufo serve llm --multi-model -i 0.0.0.0 -p 8741
# 浏览器打开 http://localhost:8741/admin 即可热加载模型与配置 MCP Server
```

---

## 性能基准（gfx1151 Strix Halo）

性能基准总览与各模型实测：[docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

测试条件（本版本重新测量，经 HTTP 服务）：冷启动 KV（每请求独立 Prompt）、关闭思考模式、F16 KV、单会话 `-j 1`、上下文 262,144。27B 与 Qwen4-35B 采用 DFlash2 投机解码，Flash-Next 采用 MTP 投机解码。Prefill 为服务端回报的提示处理速率；Decode 为 128 至 256 token 生成三次的中位数，会随草稿接受率波动。

### Prefill 吞吐量（tok/s，越高越好）

| Token 规模 | 27B Q4_K_XL | 27B FP4-FAST | Flash-Next ROCmFP4 | Flash-Next Q4_K_XL | Qwen4-35B Q4_K_XL | Qwen4-35B Q4_K_M | Mistral 5 Nano MXFP4_MOE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **2K** | 533 | 534 | 1733 | 1719 | 3050.8 | **3074.0** | 2040 |
| **8K** | 551 | 515 | 1708 | 1678 | **3082.4** | 3066.7 | 1982 |
| **32K** | 525 | 512 | 1679 | 1672 | **2949.8** | 2936.6 | 2012 |
| **64K** | 467 | 479 | 1643 | 1637 | **2848.3** | 2847.3 | 2147 |
| **128K** | 382 | 392 | 1585 | 1587 | **2734.6** | 2732.4 | 2079 |
| **250K** | — | — | 1512 | 1518 | 2598.2 | **2598.9** | 1957 |


### Decode 速度（tok/s，开启投机解码）

| 测试场景 | 27B Q4_K_XL | 27B FP4-FAST | Flash-Next ROCmFP4 | Flash-Next Q4_K_XL | Qwen4-35B Q4_K_XL | Qwen4-35B Q4_K_M | Mistral 5 Nano MXFP4_MOE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 散文生成 (temp 0.4) | 24.6 | 22.5 | 54.4 | 52.1 | **87.1** | 81.0 | 37.0* |
| 斐波那契生成 (temp 0.4) | 41.5 | 41.9 | 59.2 | 56.0 | 102.5 | **105.0** | 37.0* |
| JSON 结构生成 (temp 0) | 43.8 | 44.3 | 63.6 | 64.2 | 105.7 | **110.0** | 78.5 |
| 代码贪婪生成 /128 (temp 0) | 44.2 | 37.9 | 50.6 | 52.7 | **116.8** | 103.8 | 72.9 |
| 重复文本生成 /256 (temp 0) | 55.7 | 52.5 | 78.0 | 81.7 | 69.1 | **218.5** | 67.3 |

Mistral 5 Nano（MXFP4_MOE、MTP 开启、`-c 262144`，2026-12-22 空闲机重新测量）：预填充在 2K–246K 平坦约 2.0K tok/s；解码以 `v2fast_bench.py --phase decode`（256 token）测量。*散文／斐波那契在 temp 0.4 为常规速度（37.0 tok/s，草稿于 temp 0 以上未启用）；temp 0 三行加 MTP 约翻倍（常规解码：38 tok/s）。

注：`Qwen4-35B-A3B` `UD-Q4_K_M`（推荐）与 `UD-Q4_K_XL`在 `tool_ladder.py`（`0..32K`）均为 **18/18 PASS**。

### Agentic 综合评测（agent_bench_v2 沙箱工具组）

_本版本未重新测量：此表来自早期版本。_

| 评测项目 | 27B Q4_K_XL | 27B FP4-FAST | Flash-Next ROCmFP4 | Flash-Next Q4_K_XL |
|---|---:|---:|---:|---:|
| 通过任务数 | **8/8** | 7/8 | 7/8 | 7/8 |
| 严重失误次数 | **0** | **0** | **0** | **0** |
| 生成 TPS 范围 | 9.1–31.1 | 9.3–21.5 | 16.7–56.6 | 16.8–55.1 |

### 各模型推荐配置

- **Qwen 3.8 27B**：推荐采用 **UD-Q4_K_XL** 作为参考版本；在上述测量中，两种构建的解码速度在上述测量中相差约 15% 以内。
- **Qwen 3.8 Flash-Next**：推荐采用 **ROCmFP4**，解码吞吐极高（散文 54 tok/s、斐波那契 59 tok/s），且仅需 ~94 GB 显存（对比 Q4_K_XL 节省约 17 GB）。

---

## 从源码构建

目标环境为 Linux x86-64 上的 AMD Strix Halo（`gfx1151`）。构建流程与上游标准完全一致：

```sh
cmake --preset release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build --preset release --parallel 4
./build/release/mbufo diagnose
```

### 环境依赖需求
- **编译器与工具**：支持 C++20 之编译器（推荐 GCC 15.3）、CMake 3.21+、Ninja、pkg-config。
- **运算库**：ROCm 7.2.3 开发库（HIP、hipBLAS、hipBLASLt、rocBLAS、hipCUB、rocPRIM、rocWMMA）。亦支持 Nix 构建（`nix build`）。
- **系统依赖**：ICU、libcurl、OpenSSL、libpng、libjpeg、libwebp、FFmpeg。
- **权限**：执行账号需具备访问 `/dev/kfd` 与 `/dev/dri` 节点之权限。

完整构建说明可参考 [上游构建文档](https://github.com/gufo-org/gufo#build-from-source)。

---

## 文档索引

| 文档路径 | 说明内容 |
| --- | --- |
| [docs/MODEL_CATALOG.zh-CN.md](docs/MODEL_CATALOG.zh-CN.md) | GPU / GGUF / NPU 完整模型清单与支持量化格式总表 |
| [docs/SETUP_AND_MCP.zh-CN.md](docs/SETUP_AND_MCP.zh-CN.md) | 启动模式、进入与操作 `/admin`、HTTP 端点与 MCP Server 配置指南 |
| [docs/AGENT_CLIENTS.zh-CN.md](docs/AGENT_CLIENTS.zh-CN.md) | Agent 客户端配置（OpenCode、DSH、Codex、通用 OpenAI-compatible 工具）：思考模式、采样预设与防循环设置 |
| [docs/MIXED_BATCH.md](docs/MIXED_BATCH.md) | 混合批处理架构设计、核心不变量与实测矩阵 |
| [docs/KV-CACHE.md](docs/KV-CACHE.md) | 对话缓存与组件生命周期管理 |
| [docs/KV-V4.md](docs/KV-V4.md) | 4-bit KV 块布局规范与数值精确度度量 |
| [docs/SERVER.md](docs/SERVER.md) | HTTP API 接口规范与通讯协议 |
| [docs/CLI.md](docs/CLI.md) | 命令行参数完整指南 |
| [docs/QUANT_FORMATS.md](docs/QUANT_FORMATS.md) | 量化格式兼容性与加载检查规则 |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | 开发者指引、测试配置与构建 Preset |
| [docs/TESTING.md](docs/TESTING.md) | 自动化 CI 测试组与本地验证规范 |
| [docs/models/README.md](docs/models/README.md) | 各模型家族专属调优与配置指南 |
| [CHANGELOG.md](CHANGELOG.md) | 项目历程与详细更新日志 |

---

## 兼容性与限制

- **语义不变性**：混合批处理仅调度排程，绝不改变模型数学语义；若遇到不支持整批运算之算子，自动安全回退。
- **精度选择**：`--kv-quant q8` 以极微小的精度折损换取倍数级显存空间；若应用对数值一致性有绝对严格要求，请使用 `f16`。
- **快照隔离**：KV 状态快照严格按格式版本区隔，避免跨精度误用。
- **模型调度提醒**：Qwen 3.5 超过 64K 上下文时，建议将实际长度控制在 60K 内以确保驱动层级稳定；Gemma 4 之 Full-512 层维持 F16 运行。

---

## 授权与致谢

上游 gufo 采用 MIT 授权条款；第三方依赖库授权声明详见 [NOTICE](NOTICE)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与 `licenses/`。模型权重文件依其各原始发布者之许可协议规范。

MBufo 起步于 [gufo](https://github.com/gufo-org/gufo)。感谢 gufo-org 及其贡献者在 Q8 KV 缓存、int8 WMMA 与投机解码上的工作，为本项目奠定了基础。
