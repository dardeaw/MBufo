# MBufo

专为 AMD Strix Halo（`gfx1151`）打造的高并发推理引擎，面向生产环境，在公平调度下同时服务多种模型与多种量化格式，并以 FlashAttention、Split-K 解码注意力和高效的 KV 缓存压缩节省内存。

最初源自 [gufo](https://github.com/gufo-org/gufo)，之后已大幅重写。

> [English Version](README.md) · [繁體中文版](README.zh-Hant.md)

## 主打模型

MBufo 的旗舰模型为 **Qwen4-35B-A3B**、**Qwen3.8 Flash-Next** 与 **Mistral 5 Nano**（95B-A7B Preview）。

| 模型 | Prefill | Decode | 备注 |
| --- | --- | --- | --- |
| **Qwen4-35B-A3B** Q4_K_XL | 3,051 tok/s（2K）/ 2,735（128K） | 散文 87 tok/s，支持 MTP/DFlash2 投机解码 | 单流表见 [§2](#2-效能與高并发架构)。 |
| **Qwen3.8 Flash-Next**（125B-A6B）ROCmFP4 | 1,733 tok/s（2K）/ 1,585（128K） | 散文 54 tok/s，重复文本 78（MTP） | 单流表见 [§2](#2-效能與高并发架构)。 |
| **Mistral 5 Nano**（95B-A7B）MXFP4_MOE / UD-Q4_K_XL | 2,040（2K）/ 2,012（32K）/ 2,079（128K）tok/s | 散文／斐波那契 37 tok/s（temp 0.4，草稿未启用），**JSON 78.5／代码 72.9／重复 67.3 tok/s（temp 0，MTP）**；常规解码 38 tok/s；8 路并发合计 115 tok/s | 预览版。混合批处理解码、分层预填充、Mistral 工具调用；该架构没有 llama.cpp 可对照。[模型卡](docs/models/mistral-5-nano/README.md)、[性能](docs/models/mistral-5-nano/BENCHMARKS.md)。 |

Mistral 5 Nano：MXFP4_MOE 已完整实测；UD-Q4_K_XL 常规解码同为 38 tok/s（预填充与 MTP 未测）。
<img width="1276" height="830" alt="image" src="https://github.com/user-attachments/assets/ef64e236-27fc-438b-91aa-80b2a6fb5a0f" />

**核心特点**

- **多模型单端口**（[§1](#1-支持模型)、[§4](#4-启动admin-与-mcp-指南)）：45 笔 `model_mapping.json` 条目（`29` GPU、`21` NPU 可用，含重叠）并行服务，可于 `/admin` 动态热加载与卸载。
- **高并发**（[§2](#2-效能與高并发架构)）：单台 Strix Halo 节点可同时服务 16 路以上并发、每路最长 256K 上下文，并采用防饥饿公平调度（25 万 token 预填充批次下短请求 TTFT 仍在亚秒级）。
- **公平调度**（[§2](#2-效能與高并发架构)）：预填充与解码统一混合批处理，配合防饥饿调度，高负载下不会有请求被饿死。
- **投机解码**（[§2](#2-效能與高并发架构)）：支持 MTP（Flash-Next、Qwen4、Mistral 5 Nano、Tiel-Coder、Gemma 4 26B）、DFlash2（27B、Glimmer）与 DSpark（DeepSeek V4 Flash、Inkling-2-Mini）；各模型草稿种类见[模型总清单](docs/MODEL_CATALOG.zh-CN.md)的投机草稿栏。
- **FlashAttention 与 Split-K 注意力**（[§3](#3-低精度计算与成本优化)）：WMMA FlashAttention 预填充与 Split-K 解码注意力，让长上下文解码从短提示到 256K 都保持在内存带宽上限附近。
- **高效 KV 缓存**（[§3](#3-低精度计算与成本优化)）：分块 INT8 与 4-bit 紧凑布局，KV 内存约减半（256K 会话：F16 6.44 GB → Q8 3.42 GB → Q4 1.81 GB）。
- **低精度计算与量化格式**（[§3](#3-低精度计算与成本优化)）：支持 K 系列、IQ4、MXFP4、ROCmFP4 等降低内存带宽与成本，详见[模型总清单](docs/MODEL_CATALOG.zh-CN.md)。
- **多模型 MCP Server**（[§4](#4-启动admin-与-mcp-指南)）：单一端点统一整合 MCP 工具，涵盖对话、视觉、OCR、ASR、TTS、决策、向量嵌入、重排与生图等所有已加载模型（[启动与 MCP 配置指南](docs/SETUP_AND_MCP.zh-CN.md)）。
- **双操作系统支持（Linux 与 Windows）**：原生支持 Linux（Strix Halo）与 Windows（Krackan / Strix Halo，含 `mbufo-tray` 系统托盘启动器），共用同一套 `/admin` 控制台、OpenAI 兼容 API 与 XDNA2 NPU kernel（[Windows NPU 移植说明](docs/WINDOWS_NPU_PORT.md)）。
- **NPU 异构优化**：原生 XDNA2 fused decode layer、`d=64`/`d=128` FlashAttention、融合 QKV 与 AVX-512 BF16/VNNI `HostLmHead`（Q8/Q4）＋ `PoolFor` CPU 异构卸载；在 Qwen3.5-2B/4B 与 EmbeddingGemma 2 上领先 `FLM v1.0.16`，Whisper-V3-Turbo warm 打平、cold 快 1.93x（[基准测试](docs/BENCHMARKS.md)）。

**目录：** [支持模型](#1-支持模型) · [高并发架构](#2-效能與高并发架构) · [低精度与内存](#3-低精度计算与成本优化) · [启动与 MCP](#4-启动admin-与-mcp-指南) · [性能基准](#性能基准gfx1151-strix-halo) · [构建](#从源码构建) · [文档索引](#文档索引) · [限制](#兼容性与限制)

---

## 1. 支持模型

模型按执行后端（**GPU** 与 **NPU**）与类别划分，并按**模型发布顺序由新到旧**排列。完整规格与支持量化格式请见 **[模型总清单](docs/MODEL_CATALOG.zh-CN.md)**。

### GPU（HIP）

| 类别 | 模型（新 → 旧） |
| --- | --- |
| **对话／编程／推理** | Mistral 5 Nano (95B-A7B) · Muse Glimmer 1.5 (30B) · Qwen4-35B-A3B · Swift Qwen4-35B-A3B · Inkling-2-Mini (26B-A5.4B) · DeepSeek V4.1 / V4 Flash · Tiel-Coder / Cyber-Tiel-Coder (35B-A3B) · Ornith-1.5-35B-A3B · Qwen3.8 Flash-Next (125B-A6B) · Qwen3.8 27B · Laguna 2.1 (XS / S) · Qwen3.6-35B-A3B · Gemma 4 (26B-A4B / 12B / E4B / E2B) · Qwen3.5 (35B-A3B / 9B / 4B / 2B / 0.8B) · GPT-OSS (120B / 20B) · Llama-3.1-8B |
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

## 2. 效能與高并发架构

### 性能基准（gfx1151 Strix Halo）

性能基准总览与各模型实测：[docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

测试条件（本版本重新测量，经 HTTP 服务）：冷启动 KV（每请求独立 Prompt）、关闭思考模式、F16 KV、单会话 `-j 1`、上下文 262,144。27B 与 Qwen4-35B 采用 DFlash2 投机解码，Flash-Next 采用 MTP 投机解码。Prefill 为服务端回报的提示处理速率；Decode 为 128 至 256 token 生成三次的中位数，会随草稿接受率波动。

### Prefill 吞吐量（tok/s，越高越好）

| Token 规模 | 27B Q4_K_XL | 27B FP4-FAST | Flash-Next ROCmFP4 | Flash-Next Q4_K_XL | Qwen4-35B Q4_K_XL | Qwen4-35B Q4_K_M | Mistral 5 Nano MXFP4_MOE | Muse Glimmer 1.5 Q4_K_XL | Inkling-2-Mini Q4_K_M |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2K** | 564 | 438 | 1733 | 1719 | 3050.8 | **3074.0** | 2040 | 550 | 1974 |
| **8K** | 582 | 542 | 1708 | 1678 | **3082.4** | 3066.7 | 1982 | 565 | 1759 |
| **32K** | 529 | 530 | 1679 | 1672 | **2949.8** | 2936.6 | 2012 | 551 | 1702 |
| **64K** | 476 | 476 | 1643 | 1637 | **2848.3** | 2847.3 | 2147 | 512 | 1547 |
| **128K** | 391 | 383 | 1585 | 1587 | **2734.6** | 2732.4 | 2079 | 459 | 1288 |
| **250K** | — | — | 1512 | 1518 | 2598.2 | **2598.9** | 1957 | 361 | 1001 |


### Decode 速度（tok/s，开启投机解码）

| 测试场景 | 27B Q4_K_XL | 27B FP4-FAST | Flash-Next ROCmFP4 | Flash-Next Q4_K_XL | Qwen4-35B Q4_K_XL | Qwen4-35B Q4_K_M | Mistral 5 Nano MXFP4_MOE | Muse Glimmer 1.5 Q4_K_XL | Inkling-2-Mini Q4_K_M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 散文生成 (temp 0.4) | 21.5 | 20.7 | 54.4 | 52.1 | **87.1** | 81.0 | 37.0* | 18.6 | 33.8 |
| 斐波那契生成 (temp 0.4) | 50.6 | 44.8 | 59.2 | 56.0 | 102.5 | **105.0** | 37.0* | 68.2 | 33.8 |
| JSON 结构生成 (temp 0) | 42.0 | 38.8 | 63.6 | 64.2 | 105.7 | **110.0** | 78.5 | 54.6 | 36.6 |
| 代码贪婪生成 /128 (temp 0) | 52.6 | 47.4 | 50.6 | 52.7 | **116.8** | 103.8 | 72.9 | 33.3 | 33.2 |
| 重复文本生成 /256 (temp 0) | 54.2 | 49.5 | 78.0 | 81.7 | 69.1 | **218.5** | 67.3 | 42.3 | 36.9 |

两个 27B 与 Muse Glimmer 1.5 于 2026-12-25 重新测量（`v2fast_bench.py`、F16 KV、单会话、DFlash2，每项一次；27B FP4-FAST 的 2K 与 Glimmer 的 2K、32K 为多次中位数），解码一律用模型官方默认采样（temp 1.0），不是表中左栏标的温度；Glimmer 64K 以上沿用 2026-12-24 的数字。Inkling-2-Mini 于 2026-12-24 在提交 `8991ae11` 测量，temp 0.4 时草稿未启用；思考模式固定开启，解码速度包含思考 token。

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

### NPU 批处理

NPU 每次派工都有固定成本，因此同时等待的 embedding、reranker 与决策请求会合成一批执行：大矩阵交给 NPU，注意力留在 CPU。NPU 空闲时，单个请求会立刻开始，不会等人凑批。

| 16 个客户端（gfx1152 Krackan，每秒请求数） | 逐个执行 | 合批 |
|---|---:|---:|
| Qwen3-Embedding 0.6B | 16.8 | **58.9** |
| bge-m3 | 22.1 | **79.0** |
| EmbeddingGemma 2 | 29.8 | **57.8** |
| Qwen3-Reranker 0.6B | 11.5 | **19.7** |
| bge-reranker-v2-m3 | 16.9 | **35.2** |
| D3-Decide lite | 5.8 | **17.1** |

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

KL 与首选 token 相同率以 Flash-Next ROCmFP4 测量：沿用 `f16` 那次的 token 逐步解码，共 961 步（英文文档、C++ 代码、中文文档，提示约 4K token）；`f16` 重跑两次完全相同。KL 越低越好。`k8v4` 与 `k4v8` 容量相同、结果接近，先后会随文本与统计方式改变。

字节数为 Flash-Next 在 256K 上下文下的数值；其他架构不同（如 Qwen4-35B-A3B 仅 40 层中的 10 层保留 KV）。

- **各模型支持的模式**：Flash-Next、Qwen4-35B-A3B 与 Gemma 4 支持全部模式。Inkling-2-Mini 支持 `f16`、`q8`、`k8v4`；其 Key 不低于 8-bit，所以 `k4v8` 会以 `q8` 运行、`q4` 会以 `k8v4` 运行。Qwen 27B、Muse Glimmer 与其他 GGUF 模型收到 4-bit 设置时以 `q8` 运行。Laguna 与 DeepSeek V4 仅 `f16`。以 `--kv-quant` 或逐模型 `kv_cache_quant` 选择。详见 [docs/KV-V4.md](docs/KV-V4.md)。
- **K4 旋转**（`MBUFO_KV_Q4_ROT=adaptive|1`，实验性）：量化前对 4-bit Key 块做 Hadamard 旋转（adaptive：仅峰值／RMS > 3.5）。实测品质影响很小（8 个 greedy 128-token 提示，与 F16 的平均共同前缀：adaptive 197／全旋转 194／纯 K4 200 字符），scalar 路径 prefill 与纯 K4 持平（-3..+3%）；in-place WMMA 反旋转使 prefill 慢 20–28%。细节见 [EXPERIMENTS.md](docs/models/qwen4-35b-a3b/EXPERIMENTS.md)。
- **NPU**（`MBUFO_NPU_KV_CACHE_FORMAT`）：共用同一 blocked 布局（默认 `f32`；可选 `q8`／`k8v4`／`q4` 并开启旋转）。前缀快照（`.mnps`）在所有 NPU LLM/VLM 皆可压缩；`.102` Krackan 实测 `q4_rot` 体积缩减 5.36×、加载耗时降 28% 且输出不变。详见 [docs/NEW_NPU_ENGINE_GUIDE.md](docs/NEW_NPU_ENGINE_GUIDE.md)。

### 权重与注意力运算

量化权重（ROCmFP4 / ROCmFP4-FAST、MXFP4、Q4_K、W8A8）走 WMMA 矩阵核心与融合的 MoE / QKV / 投影内核，让 Prefill 用矩阵硬件而不是标量备用路径。注意力使用融合的 Split-K 解码读取器，并直接读取 blocked KV 缓存做 int8 Prefill。
### 性能对比 llama.cpp（gfx1151 实测）

相同权重、贪婪解码、无投机解码，约 2K token 预填充／解码，同一台 Strix Halo 节点；MBufo 经 HTTP 服务端（分块 Q8 KV），llama.cpp 用最佳配置（F16 KV）。正值＝MBufo 较快。“双方皆开 DFlash2”的 27B 与 Glimmer 两行（2026-12-25）则是两边都用各自的默认值，不调草稿长度或批次大小；解码为文章、代码、JSON 三题合计，会随内容好不好猜而变。

| 模型（权重） | Prefill tok/s：MBufo / llama.cpp | 差距 | Decode tok/s：MBufo / llama.cpp | 差距 |
| --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B** (UD-Q4_K_XL) | 2999 / 1064 | **+182%** | 61.0 / 41.0 | +49% |
| **Qwen4-35B-A3B** (UD-Q4_K_M) | 3067 / 1088 | **+182%** | 63.5 / 40.6 | +56% |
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
