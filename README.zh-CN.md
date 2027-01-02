# MBufo Fusion

面向 Linux 与 Windows 的 AMD Ryzen AI／XDNA2 APU（**Strix Halo**、**Gorgon Halo**、**Strix Point**、**Kraken Point / Krackan**）高并发多模态推理引擎，支持 GPU、NPU 与 CPU 异构后端并兼顾公平调度。

> [English Version](README.md) · [繁體中文版](README.zh-Hant.md)

## 主打模型

MBufo 的旗舰模型为 **Qwen4-35B-A3B**、**Qwen3.8 Flash-Next** 与 **Mistral 5 Nano**（95B-A7B Preview）。

| 模型 | Prefill | Decode | 备注 |
| --- | --- | --- | --- |
| **Qwen4-35B-A3B** Q4_K_M | 2,940 tok/s（2K）/ 2,741（128K） | 散文 83 tok/s，支持 MTP/DFlash2 投机解码 | 单流表见 [§2](#2-效能與高并发架构)。 |
| **Qwen3.8 Flash-Next**（125B-A6B）ROCmFP4 | 1,733 tok/s（2K）/ 1,585（128K） | 散文 54 tok/s，重复文本 78（MTP） | 单流表见 [§2](#2-效能與高并发架构)。 |
| **Hy4.1-Flash / Hy4-Flash**（220B-A12B）Q4_K_M | 886 / 873（2K）、950 / 961（8K）、842 / 835（128K）、762 / 753（250K）tok/s | 21–57 / 19–52 tok/s（DFly2-B6）；8 路并发合计 **64.2** / 59.7 输出（**115.2** / 106.6 含提示） | LatentMoE + 稀疏 MLA + SWA + SSD 流式 Engram N-gram；无 llama.cpp 对照。[Hy4.1-Flash 模型卡](docs/models/hy4.1-flash/README.md)（[性能](docs/models/hy4.1-flash/BENCHMARKS.md)）、[Hy4-Flash 模型卡](docs/models/hy4-flash/README.md)（[性能](docs/models/hy4-flash/BENCHMARKS.md)）。 |
| **Mistral 5 Nano**（95B-A7B）MXFP4_MOE / UD-Q4_K_XL | 1,894（2K）/ 2,189（32K）/ 2,048（128K）tok/s | 散文 54.1／斐波那契 71.1 tok/s（temp 0.4），**JSON 75.9／代码 78.4／重复 69.5 tok/s（temp 0）**，均开启 MTP；读完 128K 长文后 64 tok/s；常规解码 38 tok/s；8 路并发合计 149 tok/s | 预览版。混合批处理解码、分层预填充、Mistral 工具调用；该架构没有 llama.cpp 可对照。[模型卡](docs/models/mistral-5-nano/README.md)、[性能](docs/models/mistral-5-nano/BENCHMARKS.md)。 |

Mistral 5 Nano：MXFP4_MOE 已完整实测；UD-Q4_K_XL 常规解码同为 38 tok/s（预填充与 MTP 未测）。
<img width="1276" height="830" alt="image" src="https://github.com/user-attachments/assets/ef64e236-27fc-438b-91aa-80b2a6fb5a0f" />

**核心特点**

- **Fusion（GPU + NPU 合跑同一个模型）**：加上 `--device fusion`，NPU 计算 MoE 专家层，GPU 同时计算注意力，两边一起读取同一份提示。目前支持 Neutrino-2：在 Krackan Point 笔记本（Radeon 860M）上，4K 预填充 634 tok/s、64K 469 tok/s。需要 XRT 与 NPU kernel 文件，MBufo 不附带（[性能](docs/models/neutrino-2/BENCHMARKS.md)、[要求](docs/models/neutrino-2/README.md)）。
- **多模型单端口**：GPU 与 NPU 模型并行服务，可在 `/admin` 动态热加载与卸载（[模型总清单](docs/MODEL_CATALOG.zh-CN.md)）。
- **高并发与公平调度**：支持 16 路以上并发、每路最长 256K 上下文，采用混合批次与防饥饿调度。
- **投机解码**：支持 MTP、DFlash2 与 DSpark 草稿加速单流与多流解码。
- **高效注意力与 KV 缓存**：WMMA FlashAttention、Split-K 解码与分块 Q8/Q4 KV 压缩，内存约缩减至一半（Q8）或四分之一（Q4）。
- **低精度量化**：支持 K 系列、IQ4、MXFP4 与 ROCmFP4，横跨 GPU 与 NPU 后端。
- **多模型 MCP Server**：单一端点开放对话、视觉、OCR、ASR、TTS、决策、向量嵌入、重排与生图模型（[启动与 MCP 配置指南](docs/RECOMMENDED_CONFIG_AND_SETUP.zh-CN.md)）。
- **跨芯片与双平台**：原生支持 Linux 与 Windows（`mbufo-tray`），涵盖 Strix Halo、Gorgon Halo、Strix Point 与 Kraken Point / Krackan 及 NPU + CPU 异构计算（[基准测试](docs/BENCHMARKS.md)）。

**目录：** [支持模型](#1-支持模型) · [高并发架构](#2-效能與高并发架构) · [低精度与内存](#3-低精度计算与成本优化) · [启动与 MCP](#5-启动admin-与-mcp-指南) · [性能基准](#性能基准gfx1151-strix-halo) · [构建](#从源码构建) · [文档索引](#文档索引) · [限制](#兼容性与限制)

---

## 1. 支持模型

模型按执行后端（**GPU** 与 **NPU**）与类别划分，并按**模型发布顺序由新到旧**排列。完整规格与支持量化格式请见 **[模型总清单](docs/MODEL_CATALOG.zh-CN.md)**。

### GPU（HIP）

| 类别 | 模型（新 → 旧） |
| --- | --- |
| **对话／编程／推理** | Flint v1.1 (39.8B-A2.5B MoE)<br>Neutrino-2 (26B-A5.4B, trellis-packed)<br>Hy4.1-Flash / Hy4-Flash (220B-A12B)<br>Mistral 5 Nano (95B-A7B)<br>Muse Glimmer 1.5 (30B)<br>Qwen4-35B-A3B<br>Swift Qwen4-35B-A3B<br>Agent-Venus (125BA6B / 35BA3B)<br>Agnes 3.1 Flash (42B MoE)<br>Inkling-2-Mini (26B-A5.4B)<br>DeepSeek V4.1 / V4 Flash<br>Tiel-Coder / Cyber-Tiel-Coder (35B-A3B)<br>Ornith-1.5-35B-A3B<br>Qwen3.8 Flash-Next (125B-A6B)<br>Qwen3.8 27B<br>Laguna 2.1 (XS / S)<br>Qwen3.6-35B-A3B<br>Gemma 4 (26B-A4B / 12B / E4B / E2B)<br>Qwen3.5 (35B-A3B / 9B / 4B / 2B / 0.8B)<br>GPT-OSS (120B / 20B)<br>Llama-3.1-8B |
| **视觉（VLM）** | LFM3-VL-2B *(GGUF + mmproj)* |
| **向量嵌入与重排** | EmbeddingGemma 2<br>Qwen3-Embedding 0.6B<br>Qwen3-Reranker 0.6B<br>bge-reranker-v2-m3<br>bge-m3 |
| **图像／影音／音乐** | Qwen-Image-2.1<br>YuE2-3B<br>MiniMax H3 |

> **推荐配置：** 在 **Strix Point** 与 **Gorgon Point** 上进行 GPU LLM 推理时，推荐优先使用 **Neutrino-2** 搭配 **Eagle3** 草稿模型。

### NPU（+ CPU 异构，XDNA2）

| 类别 | 模型（新 → 旧） |
| --- | --- |
| **多模态 LLM** *（经 `/v1/vision`）* | Qwen3.5-4B Opus-Distilled v2 *（推理蒸馏 + 原厂 ViT）*<br>Qwen3.5 (4B / 2B) |
| **视觉（VLM）** | LFM3-VL-2B<br>Qwen3-VL-2B<br>InternVL2.5-1B |
| **OCR** | PP-OCRv5<br>GOT-OCR2 |
| **语音（ASR / TTS）** | Qwen3-ASR 1.7B<br>Qwen3-TTS 12Hz 1.7B<br>Whisper-V3-Turbo |
| **决策** | D3-Decide (lite / nano / mini / turbo / ultra) |
| **向量嵌入与重排** | EmbeddingGemma 2<br>Qwen3-Embedding 0.6B<br>Qwen3-Reranker 0.6B<br>bge-reranker-v2-m3<br>bge-m3<br>SigLIP (base / so400m) |
| **生图** | MOSS-Image-SFT<br>FLUX.2-klein-4B<br>Z-Image-Turbo |

---

## 2. 效能與高并发架构

### 性能基准（gfx1151 Strix Halo）

性能基准总览与各模型实测：[docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

测试条件：经 HTTP 服务、冷启动 KV（每请求独立 Prompt）、关闭思考模式、F16 KV、单会话 `-j 1`、上下文 262,144。27B 与 Qwen4-35B 采用 DFlash2 投机解码，Flash-Next 采用 MTP 投机解码。Decode 会随草稿接受率波动。

### Prefill 吞吐量（tok/s，越高越好）

| Token 规模 | 27B Q4_K_XL | Flash-Next ROCmFP4 | Flash-Next Q4_K_XL | Qwen4-35B Q4_K_M | Flint v1.1 UD-Q4_K_XL | Mistral 5 Nano MXFP4_MOE | Hy4.1-Flash Q4_K_M | Muse Glimmer 1.5 Q4_K_XL | Inkling-2-Mini Q4_K_M |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2K** | 564 | 1733 | 1719 | 2940 | **3393** | 1894 | 886 | 550 | 2091 |
| **8K** | 582 | 1708 | 1678 | 3105 | **3351** | 1871 | 950 | 565 | 1820 |
| **32K** | 529 | 1679 | 1672 | **2898** | 2666 | 2189 | 934 | 551 | 1779 |
| **64K** | 476 | 1643 | 1637 | **2933** | 2026 | 2096 | 898 | 512 | 1630 |
| **128K** | 391 | 1585 | 1587 | **2741** | 1353 | 2048 | 842 | 459 | 1333 |
| **250K** | — | 1512 | 1518 | **2609** | 827 | 1930 | 762 | 361 | 1019 |


### Decode 速度（tok/s，开启投机解码）

| 测试场景 | 27B Q4_K_XL | Flash-Next ROCmFP4 | Flash-Next Q4_K_XL | Qwen4-35B Q4_K_M | Flint v1.1 UD-Q4_K_XL | Mistral 5 Nano MXFP4_MOE | Hy4.1-Flash Q4_K_M | Muse Glimmer 1.5 Q4_K_XL | Inkling-2-Mini Q4_K_M |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 散文生成 (temp 0.4) | 21.5 | 54.4 | 52.1 | **83.2** | 62.9* | 54.1 | 21.1 | 18.6 | 32.6 |
| 斐波那契生成 (temp 0.4) | 50.6 | 59.2 | 56.0 | **153.5** | 110.3 | 71.1 | 48.2 | 68.2 | 45.6 |
| JSON 结构生成 (temp 0) | 42.0 | 63.6 | 64.2 | 119.5 | **124.7** | 75.9 | 26.2 | 54.6 | 51.5 |
| 代码贪婪生成 /128 (temp 0) | 52.6 | 50.6 | 52.7 | **139.0** | 86.7 | 78.4 | 50.1 | 33.3 | 47.6 |
| 重复文本生成 /256 (temp 0) | 54.2 | 78.0 | 81.7 | **203.6** | 70.6 | 69.5 | 57.4 | 42.3 | 63.5 |

*Flint v1.1（`UD-Q4_K_XL` + DFlash2 `k=7`，常规解码 65.9–66.9 tok/s）：`v2fast_bench.py` 以服务器默认 temp 0 运行（已修正 `lane.start_pos = L` 对齐）；详见 [docs/models/flint-v1.1/BENCHMARKS.md](docs/models/flint-v1.1/BENCHMARKS.md)。

27B、Qwen4-35B Q4_K_M 与 Muse Glimmer 1.5 的解码一律用模型官方默认采样（temp 1.0），不是表中左栏标的温度。Inkling-2-Mini 默认使用 Eagle3 草稿；思考模式固定开启，解码速度包含思考 token。

Hy4 家族（`Hy4.1-Flash` / `Hy4-Flash` `Q4_K_M`、`DFly2-B6`、`-c 262144`、默认服务器采样）：以上解码与并发数字均为 DFly2-B6 投机解码实测（`Hy4.1-Flash` 8 路输出 64.2 / 含提示 115.2 tok/s；`Hy4-Flash` 59.7 / 106.6 tok/s）。

Mistral 5 Nano（MXFP4_MOE、MTP 开启、`-c 262144`、8 位 KV）：预填充在 2K–250K 为 1,871–2,191 tok/s；解码每题上限 256 token、跑 3 次取中位数，包含思考 token。常规解码为 38 tok/s。

注：`Qwen4-35B-A3B` `UD-Q4_K_M`（推荐）与 `UD-Q4_K_XL`在 `tool_ladder.py`（`0..32K`）均为 **18/18 PASS**。

### 并发总吞吐（tok/s，草稿开启）

| 同时请求数 | Qwen4-35B Q4_K_M | Flint v1.1 UD-Q4_K_XL | Mistral 5 Nano MXFP4_MOE | Hy4.1-Flash Q4_K_M | Muse Glimmer 1.5 Q4_XL | Qwen3.8 Flash-Next ROCmFP4 | Inkling-2-Mini Q4_K_M | Qwen3.8 27B Q4_K_XL |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 123.1 | 113.5 | 92.0 | 29.3 | 48.1 | 64.0 | 46.3 | 34.6 |
| **2** | 138.7 | 129.4 | 120.2 | 36.7 | 65.3 | 83.3 | 52.2 | 45.1 |
| **4** | 167.4 | 180.1 | 127.1 | 53.4 | 84.8 | 99.5 | 64.1 | 62.6 |
| **8** | 191.9 | 218.0 | 148.8 | 64.2 | 91.1 | 112.5 | 104.8 | 79.0 |

所有请求合计的输出速度，每个回复 256 token，题目为先抄写代码再写文章（`tools/bench/serving_bench.py throughput`）。

### Agentic 综合评测（agent_bench_v2 沙箱工具组）

| 评测项目 | 27B Q4_K_XL | Flash-Next ROCmFP4 | Flash-Next Q4_K_XL |
|---|---:|---:|---:|
| 通过任务数 | **8/8** | 7/8 | 7/8 |
| 严重失误次数 | **0** | **0** | **0** |
| 生成 TPS 范围 | 9.1–31.1 | 16.7–56.6 | 16.8–55.1 |

### 各模型推荐配置

- **Qwen 3.8 27B**：推荐采用 **UD-Q4_K_XL**。
- **Qwen 3.8 Flash-Next**：推荐采用 **ROCmFP4**，解码吞吐极高（散文 54 tok/s、斐波那契 59 tok/s），且仅需 ~94 GB 显存（对比 Q4_K_XL 节省约 17 GB）。



在高并发服务场景中，吞吐量并非唯一指标。系统能否在满载下保持高可用，关键取决于两大核心要素：

- **ITL（Inter-Token Latency，Token 间延迟）**：请求进入流式生成后的输出间隔。若为批次吞吐而让流在 Prefill 阶段长时间冻结，将严重损害交互体验。
- **调度公平性（Fairness）**：严格保障不同请求、Session 与客户端之间的公平性，避免长 Prompt 独占硬件算力导致短对话饥饿中断。

上游调度具备分块 Prefill（`--prefill-chunk`）与优先 Decode 的基础架构，但在两者切换时，传统做法需要分别对模型权重进行两次扫描，造成调度空隙与延迟损耗。MBufo 通过深度融合解决了这个瓶颈。

### 统一混合批处理（Unified Mixed-Batch）

MBufo 将 Prefill Chunk 与 Decode 步骤合并至同一个 `ForwardBatch` 与注意力内核中执行，每轮计算在推进 Prefill 的同时立即输出到期的 Decode Token。

- **延迟低**：流式请求在 5 批次下的 Token 间隔为 **57 ms**，比两次权重扫描短 2.1 倍。
- **满载稳定**：16 路 sustained 并发下，平均耗时 **15.3 秒**。
- **硬件高利用率**：16 路满载运行时 GPU 利用率维持在 99%，输出完全位元精确、零错误。
- **批次上限扩展**：支持高达 32 Sessions / 1024 Rows 批次规模。

> 混合批处理仅重排任务执行时机，不变更任何模型运算语义。默认已开启；亦可通过环境变量 `MBUFO_MIXED_BATCH=0` 切换回传统调度模式。设计细节与验证矩阵请参阅 [docs/MIXED_BATCH.md](docs/MIXED_BATCH.md)。

### DecodeBatch 与 Split-K Decode 算子

在服务层将 Decode 步骤以预处理批次推进（`StepDecodeBatch` / `ExecutePreparedDecodeBatch`），底层注意力内核全面接入共用 Split-K 解码读取器（`blocked_splitk`）。在共用 Q8 下，Gemma 4 SWA 层解码性能提升，27B 注意力层直接读取开销极低，且 F16 输出维持全精度位元精确。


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
| Fairness-A 退化比 | **0.7** |
| Fairness-B 退化比 | **105** |
| 短请求 TTFT（首字延迟） | **0.1 秒** |
| ITL（Token 间延迟） | 稳定 |
| 贪婪输出正确性 | 位元一致（SHA 对比通过） |

### NPU 批处理

NPU 每次派工都有固定成本，因此同时等待的 embedding、reranker 与决策请求会合成一批执行：大矩阵交给 NPU，注意力留在 CPU。NPU 空闲时，单个请求会立刻开始，不会等人凑批。

| 16 个客户端（Krackan） | 每秒请求数 |
|---|---:|
| Qwen3-Embedding 0.6B | **58.9** |
| bge-m3 | **79.0** |
| EmbeddingGemma 2 | **57.8** |
| Qwen3-Reranker 0.6B | **19.7** |
| bge-reranker-v2-m3 | **35.2** |
| D3-Decide lite | **17.1** |

Reranker 每个请求评 3 篇文档。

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

Key 与 Value 以分块 8-bit（34 B／32 元素）或 4-bit（18 B／32 元素）存储，Prefill 与 Split-K 解码共用同一组读取器。

| 模式（`--kv-quant`） | 状态 | 每位置字节 | 256K 单 Session | 对 `f16` 平均 KL | 首选 token 相同 | 说明 |
| --- | --- | --- | --- | --- | --- | --- |
| `f16` | 基准 | 2048 B | 6.44 GB | 0 | 100% | 无 KV 量化的参考缓存。 |
| `q8` | 品质参考 | 1088 B | 3.42 GB | 0.0072 | 95.4% | Blocked 8-bit Key 与 Value。 |
| `k8v4` | **CLI 默认** | 832 B | 2.62 GB | 0.0180 | 92.1% | 8-bit Key、4-bit Value。 |
| `k4v8` | 选用 | 832 B | 2.62 GB | 0.0147 | 92.6% | 4-bit Key、8-bit Value。 |
| `q4`（K4V4） | 选用 | 576 B | 1.81 GB | 0.0223 | 91.8% | Key 与 Value 皆为 4-bit。 |


字节数为 Flash-Next 在 256K 上下文下的数值；其他架构不同（如 Qwen4-35B-A3B 仅 40 层中的 10 层保留 KV）。

- **模型支持**：使用 `--kv-quant`（或单个模型的 `kv_cache_quant`）选择模式；不支持 4-bit 的模型会自动回退到 `q8` 或 `f16`。详见 [docs/KV-V4.md](docs/KV-V4.md)。
- **自适应旋转**（`MBUFO_KV_Q4_ROT=adaptive`，实验性）：仅对含明显离群值的 4-bit Key 块在量化前做旋转，降低失真且不拖慢普通块。
- **NPU**（`MBUFO_NPU_KV_CACHE_FORMAT`）：共用同一 blocked 布局（默认 `f32`；可选 `q8`／`k8v4`／`q4` 并开启旋转）。前缀快照（`.mnps`）在所有 NPU LLM/VLM 皆可压缩；Krackan 实测 `q4_rot` 体积缩减 5.36×、加载耗时降 28% 且输出不变。详见 [docs/NEW_NPU_ENGINE_GUIDE.md](docs/NEW_NPU_ENGINE_GUIDE.md)。

### 权重与注意力运算

量化权重（ROCmFP4 / ROCmFP4-FAST、MXFP4、Q4_K、W8A8）走 WMMA 矩阵核心与融合的 MoE / QKV / 投影内核，让 Prefill 用矩阵硬件而不是标量备用路径。注意力使用融合的 Split-K 解码读取器，并直接读取 blocked KV 缓存做 int8 Prefill。
## 4. 性能对比主流引擎

### GPU 性能对比 llama.cpp（gfx1151 实测）

相同权重、约 2K token 预填／解码，同一台 Strix Halo 节点（MBufo Q8 KV 对比 llama.cpp F16 KV）；正值＝MBufo 较快。DFlash2 列采用各引擎默认值。

| 模型（权重） | Prefill tok/s：MBufo / llama.cpp | 差距 | Decode tok/s：MBufo / llama.cpp | 差距 |
| --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B** (UD-Q4_K_XL) | 2999 / 1064 | **+182%** | 61.0 / 41.0 | +49% |
| **Qwen4-35B-A3B** (UD-Q4_K_M) | 3067 / 1088 | **+182%** | 63.5 / 40.6 | +56% |
| **Agnes 3.1 Flash** (Q4_K_M) | 2525 / 938 | **+169%** | 54.5 / 35.0 | +56% |
| **Muse Glimmer 1.5 30B**（UD-Q4_K_XL，双方皆开 DFlash2） | 540 / 392 | **+38%** | 40.4 / 29.5 | **+37%** |
| **Qwen3.8 27B**（UD-Q4_K_XL，双方皆开 DFlash2） | 536 / 362 | **+48%** | 34.5 / 29.1 | **+19%** |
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

<sub>说明：llama.cpp 数字皆用该构建的最佳批大小（DeepSeek V4 用默认 512）。正确性有验证、不是假设：对照处 greedy 输出一致，EmbeddingGemma 2 向量与独立 PyTorch 实现一致（余弦 1.000000），Qwen3-Reranker 共享前缀预填充不改得分（同一测试集 MBufo 相关文档全排前 8、llama.cpp `/rerank` 为 0）。llama.cpp 载不了的模型（Inkling-2-Mini、EmbeddingGemma 2）只报 MBufo 数字。完整阶梯与方法见[性能基准](docs/BENCHMARKS.md)。</sub>

### NPU 性能对比 FLM v1.0.16

同一台 Strix Halo 节点，双方皆采用默认值经 HTTP 实测。数值为 MBufo 对比 FLM v1.0.16；倍率越高＝MBufo 越快。

| 模型 | 指标 | MBufo / FLM v1.0.16 | vs FLM |
| --- | --- | ---: | ---: |
| **Qwen3.5-4B** | 首 token / 输出 / 4 客户端 | 0.86 s / 23.1 tok/s / 39.5 tok/s vs 1.26 s / 17.2 tok/s / 15.3 tok/s | **1.5× / 1.34× / 2.6×** |
| **Qwen3.5-2B** | 首 token / 输出 / 4 客户端 | 0.51 s / 51.3 tok/s / 72 tok/s vs 1.06 s / 28.0 tok/s / 23 tok/s | **2.1× / 1.8× / 3.1×** |
| **Whisper-V3-Turbo** | 首次请求 / 暖机 | 1,117 ms / 1,114–1,123 ms vs 2,294 ms / 1,169 ms | **2.05× / 1.04×** |
| **D3-Decide** (`d3-lite`) | 单次决策 / 16 客户端 | 66–74 ms / 26 req/s vs 102 ms / 10 req/s | **1.4–1.5× / 2.6×** |
| **EmbeddingGemma 2** | 单笔 / 10 笔 / 16 客户端 | 21 ms / 161 ms / 69–75 req/s vs 168 ms / 1,729 ms / 6 req/s | **8× / 10.7× / 12×** |

<sub>16 客户端下 FLM 拒绝了 64 笔 D3-Decide 请求中的 24 笔。完整 NPU 表（含 FLM 未支持模型）见 [基准测试](docs/BENCHMARKS.md)。</sub>

---

## 5. 启动、/admin 与 MCP 指南

完整模型规格与量化格式、`/admin` 操作、MCP Server 接线与 Agent 客户端配置请见下方专章：

| 指南 | 内容 |
| --- | --- |
| **[模型总清单](docs/MODEL_CATALOG.zh-CN.md)** | 完整 GPU 与 NPU 模型矩阵、双路径说明与支持量化格式 |
| **[启动、/admin 与 MCP](docs/RECOMMENDED_CONFIG_AND_SETUP.zh-CN.md)** | 启动参数、`/admin` 控制台、REST API 与 MCP Server 配置 |
| **[Agent 客户端配置](docs/AGENT_CLIENTS.zh-CN.md)** | OpenCode、DSH、Codex 接线、Thinking 控制与防重复循环规范 |

快速启动预览（完整参数与 API 示例请见[建议配置、双平台启动与 MCP 配置指南](docs/RECOMMENDED_CONFIG_AND_SETUP.zh-CN.md)）：

```sh
MBUFO_MODELS_DIR=/path/to/models ./build/release/mbufo serve llm --multi-model -i 0.0.0.0 -p 8741
# 浏览器打开 http://localhost:8741/admin 即可热加载模型与配置 MCP Server
```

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
| [docs/RECOMMENDED_CONFIG_AND_SETUP.zh-CN.md](docs/RECOMMENDED_CONFIG_AND_SETUP.zh-CN.md) | 启动模式、进入与操作 `/admin`、HTTP 端点与 MCP Server 配置指南 |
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
