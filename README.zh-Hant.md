# MBufo Fusion

面向 Linux 與 Windows 的 AMD Ryzen AI／XDNA2 APU（**Strix Halo**、**Gorgon Halo**、**Strix Point**、**Kraken Point / Krackan**）高併發多模態推論引擎，支援 GPU、NPU 與 CPU 異構後端並兼顧公平排程。

> [English Version](README.md) · [简体中文版](README.zh-CN.md)

## 主打模型

MBufo 的旗艦模型為 **Qwen4-35B-A3B**、**Qwen3.8 Flash-Next** 與 **Mistral 5 Nano**（95B-A7B Preview）。

| 模型 | Prefill | Decode | 備註 |
| --- | --- | --- | --- |
| **Qwen4-35B-A3B** Q4_K_M | 2,940 tok/s（2K）/ 2,741（128K） | 散文 83 tok/s，支援 MTP/DFlash2 投機解碼 | 單流表見 [§2](#2-效能與高併發架構)。 |
| **Qwen3.8 Flash-Next**（125B-A6B）ROCmFP4 | 1,733 tok/s（2K）/ 1,585（128K） | 散文 54 tok/s，重複文本 78（MTP） | 單流表見 [§2](#2-效能與高併發架構)。 |
| **Hy4.1-Flash / Hy4-Flash**（220B-A12B）Q4_K_M | 886 / 873（2K）、950 / 961（8K）、842 / 835（128K）、762 / 753（250K）tok/s | 21–57 / 19–52 tok/s（DFly2-B6）；8 路併發合計 **64.2** / 59.7 輸出（**115.2** / 106.6 含提示） | LatentMoE + 稀疏 MLA + SWA + SSD 串流 Engram N-gram；無 llama.cpp 對照。[Hy4.1-Flash 模型卡](docs/models/hy4.1-flash/README.md)（[效能](docs/models/hy4.1-flash/BENCHMARKS.md)）、[Hy4-Flash 模型卡](docs/models/hy4-flash/README.md)（[效能](docs/models/hy4-flash/BENCHMARKS.md)）。 |
| **Mistral 5 Nano**（95B-A7B）MXFP4_MOE / UD-Q4_K_XL | 1,894（2K）/ 2,189（32K）/ 2,048（128K）tok/s | 散文 54.1／費氏 71.1 tok/s（temp 0.4），**JSON 75.9／程式 78.4／重複 69.5 tok/s（temp 0）**，皆開 MTP；讀完 128K 長文後 64 tok/s；一般解碼 38 tok/s；8 路併發合計 149 tok/s | 預覽版。混合批次解碼、分層預填、Mistral 工具呼叫；此架構沒有 llama.cpp 可對照。[模型卡](docs/models/mistral-5-nano/README.md)、[效能](docs/models/mistral-5-nano/BENCHMARKS.md)。 |

Mistral 5 Nano：MXFP4_MOE 已完整實測；UD-Q4_K_XL 一般解碼同為 38 tok/s（預填與 MTP 未測）。

<img width="1276" height="830" alt="image" src="https://github.com/user-attachments/assets/ef64e236-27fc-438b-91aa-80b2a6fb5a0f" />

**核心特點**

- **Fusion（GPU + NPU 合跑同一個模型）**：加上 `--device fusion`，NPU 算 MoE 專家層，GPU 同時算注意力，兩邊一起讀同一份提示。目前支援 Neutrino-2：在 Krackan Point 筆電（Radeon 860M）上，4K 預填 634 tok/s、64K 469 tok/s。需要 XRT 與 NPU kernel 檔，MBufo 不附帶（[效能](docs/models/neutrino-2/BENCHMARKS.md)、[需求](docs/models/neutrino-2/README.md)）。
- **多模型單端口**：GPU 與 NPU 模型並行服務，可於 `/admin` 動態熱載入與卸載（[模型總清單](docs/MODEL_CATALOG.zh-Hant.md)）。
- **高併發與公平排程**：支援 16 路以上併發、每路最長 256K 上下文，採混合批次與防飢餓排程。
- **投機解碼**：支援 MTP、DFlash2 與 DSpark 草稿加速單流與多流解碼。
- **高效注意力與 KV 快取**：WMMA FlashAttention、Split-K 解碼與分塊 Q8/Q4 KV 壓縮，記憶體約縮減至一半（Q8）或四分之一（Q4）。
- **低精度量化**：支援 K 系列、IQ4、MXFP4 與 ROCmFP4，橫跨 GPU 與 NPU 後端。
- **多模型 MCP Server**：單一端點開放對話、視覺、OCR、ASR、TTS、決策、向量嵌入、重排與生圖模型（[啟動與 MCP 設定指南](docs/RECOMMENDED_CONFIG_AND_SETUP.zh-Hant.md)）。
- **跨晶片與雙平台**：原生支援 Linux 與 Windows（`mbufo-tray`），涵蓋 Strix Halo、Gorgon Halo、Strix Point 與 Kraken Point / Krackan 及 NPU + CPU 異構運算（[基準測試](docs/BENCHMARKS.md)）。

**目錄：** [支援模型](#1-支援模型) · [高併發架構](#2-效能與高併發架構) · [低精度與記憶體](#3-低精度計算與成本優化) · [啟動與 MCP](#5-啟動admin-與-mcp-指南) · [效能基準](#效能基準gfx1151-strix-halo) · [建置](#從原始碼建置) · [文件索引](#文件索引) · [限制](#相容性與限制)

---

## 1. 支援模型

模型依執行後端（**GPU** 與 **NPU**）與類別分類，並依**模型發布順序由新到舊**排列。完整規格與支援量化格式請見 **[模型總清單](docs/MODEL_CATALOG.zh-Hant.md)**。

### GPU（HIP）

| 類別 | 模型（新 → 舊） |
| --- | --- |
| **對話／程式／推理** | Flint v1.1 (39.8B-A2.5B MoE)<br>Neutrino-2 (26B-A5.4B, trellis-packed)<br>Hy4.1-Flash / Hy4-Flash (220B-A12B)<br>Mistral 5 Nano (95B-A7B)<br>Muse Glimmer 1.5 (30B)<br>Qwen4-35B-A3B<br>Swift Qwen4-35B-A3B<br>Agent-Venus (125BA6B / 35BA3B)<br>Agnes 3.1 Flash (42B MoE)<br>Inkling-2-Mini (26B-A5.4B)<br>DeepSeek V4.1 / V4 Flash<br>Tiel-Coder / Cyber-Tiel-Coder (35B-A3B)<br>Ornith-1.5-35B-A3B<br>Qwen3.8 Flash-Next (125B-A6B)<br>Qwen3.8 27B<br>Laguna 2.1 (XS / S)<br>Qwen3.6-35B-A3B<br>Gemma 4 (26B-A4B / 12B / E4B / E2B)<br>Qwen3.5 (35B-A3B / 9B / 4B / 2B / 0.8B)<br>GPT-OSS (120B / 20B)<br>Llama-3.1-8B |
| **視覺（VLM）** | LFM3-VL-2B *(GGUF + mmproj)* |
| **向量嵌入與重排** | EmbeddingGemma 2<br>Qwen3-Embedding 0.6B<br>Qwen3-Reranker 0.6B<br>bge-reranker-v2-m3<br>bge-m3 |
| **圖像／影音／音樂** | Qwen-Image-2.1<br>YuE2-3B<br>MiniMax H3 |

> **推薦配置：** 在 **Strix Point** 與 **Gorgon Point** 上進行 GPU LLM 推論時，推薦優先使用 **Neutrino-2** 搭配 **Eagle3** 草稿模型。

### NPU（+ CPU 異構，XDNA2）

| 類別 | 模型（新 → 舊） |
| --- | --- |
| **多模態 LLM** *（經 `/v1/vision`）* | Qwen3.5-4B Opus-Distilled v2 *（推理蒸餾 + 原廠 ViT）*<br>Qwen3.5 (4B / 2B) |
| **視覺（VLM）** | LFM3-VL-2B<br>Qwen3-VL-2B<br>InternVL2.5-1B |
| **OCR** | PP-OCRv5<br>GOT-OCR2 |
| **語音（ASR / TTS）** | Qwen3-ASR 1.7B<br>Qwen3-TTS 12Hz 1.7B<br>Whisper-V3-Turbo |
| **決策** | D3-Decide (lite / nano / mini / turbo / ultra) |
| **向量嵌入與重排** | EmbeddingGemma 2<br>Qwen3-Embedding 0.6B<br>Qwen3-Reranker 0.6B<br>bge-reranker-v2-m3<br>bge-m3<br>SigLIP (base / so400m) |
| **生圖** | **FLUX.2-klein-4B**（主打推薦）<br>Z-Image-Turbo<br>MOSS-Image-SFT |

---

## 2. 效能與高併發架構

### 效能基準（gfx1151 Strix Halo）

效能基準總覽與各模型實測：[docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

測試條件：經 HTTP 服務、冷啟動 KV（每請求獨立 Prompt）、關閉思考模式、F16 KV、單會話 `-j 1`、上下文 262,144。27B 與 Qwen4-35B 採用 DFlash2 投機解碼，Flash-Next 採用 MTP 投機解碼。Decode 會隨草稿接受率波動。

### Prefill 吞吐量（tok/s，越高越好）

| Token 規模 | 27B Q4_K_XL | Flash-Next ROCmFP4 | Flash-Next Q4_K_XL | Qwen4-35B Q4_K_M | Flint v1.1 UD-Q4_K_XL | Mistral 5 Nano MXFP4_MOE | Hy4.1-Flash Q4_K_M | Muse Glimmer 1.5 Q4_K_XL | Inkling-2-Mini Q4_K_M |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2K** | 564 | 1733 | 1719 | 2940 | **3393** | 1894 | 886 | 550 | 2091 |
| **8K** | 582 | 1708 | 1678 | 3105 | **3351** | 1871 | 950 | 565 | 1820 |
| **32K** | 529 | 1679 | 1672 | **2898** | 2666 | 2189 | 934 | 551 | 1779 |
| **64K** | 476 | 1643 | 1637 | **2933** | 2026 | 2096 | 898 | 512 | 1630 |
| **128K** | 391 | 1585 | 1587 | **2741** | 1353 | 2048 | 842 | 459 | 1333 |
| **250K** | — | 1512 | 1518 | **2609** | 827 | 1930 | 762 | 361 | 1019 |


### Decode 速度（tok/s，開啟投機解碼）

| 測試場景 | 27B Q4_K_XL | Flash-Next ROCmFP4 | Flash-Next Q4_K_XL | Qwen4-35B Q4_K_M | Flint v1.1 UD-Q4_K_XL | Mistral 5 Nano MXFP4_MOE | Hy4.1-Flash Q4_K_M | Muse Glimmer 1.5 Q4_K_XL | Inkling-2-Mini Q4_K_M |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 散文生成 (temp 0.4) | 21.5 | 54.4 | 52.1 | **83.2** | 62.9* | 54.1 | 21.1 | 18.6 | 32.6 |
| 費氏數列生成 (temp 0.4) | 50.6 | 59.2 | 56.0 | **153.5** | 110.3 | 71.1 | 48.2 | 68.2 | 45.6 |
| JSON 結構生成 (temp 0) | 42.0 | 63.6 | 64.2 | 119.5 | **124.7** | 75.9 | 26.2 | 54.6 | 51.5 |
| 程式碼貪婪生成 /128 (temp 0) | 52.6 | 50.6 | 52.7 | **139.0** | 86.7 | 78.4 | 50.1 | 33.3 | 47.6 |
| 重複文本生成 /256 (temp 0) | 54.2 | 78.0 | 81.7 | **203.6** | 70.6 | 69.5 | 57.4 | 42.3 | 63.5 |

*Flint v1.1（`UD-Q4_K_XL` + DFlash2 `k=7`，一般解碼 65.9–66.9 tok/s）：`v2fast_bench.py` 以伺服器預設 temp 0 執行（已修正 `lane.start_pos = L` 對齊）；詳見 [docs/models/flint-v1.1/BENCHMARKS.md](docs/models/flint-v1.1/BENCHMARKS.md)。

27B、Qwen4-35B Q4_K_M 與 Muse Glimmer 1.5 的解碼一律用模型官方預設取樣（temp 1.0），不是表中左欄標的溫度。Inkling-2-Mini 預設使用 Eagle3 草稿；思考模式固定開啟，解碼速度包含思考 token。

Hy4 家族（`Hy4.1-Flash` / `Hy4-Flash` `Q4_K_M`、`DFly2-B6`、`-c 262144`、預設伺服器取樣）：以上解碼與併發數字均為 DFly2-B6 投機解碼實測（`Hy4.1-Flash` 8 路輸出 64.2 / 含提示 115.2 tok/s；`Hy4-Flash` 59.7 / 106.6 tok/s）。

Mistral 5 Nano（MXFP4_MOE、MTP 開啟、`-c 262144`、8 位元 KV）：預填在 2K–250K 為 1,871–2,191 tok/s；解碼每題上限 256 token、跑 3 次取中位數，包含思考 token。一般解碼為 38 tok/s。

註：`Qwen4-35B-A3B` `UD-Q4_K_M`（推薦）與 `UD-Q4_K_XL`於 `tool_ladder.py`（`0..32K`）皆為 **18/18 PASS**。

### 併發總吞吐（tok/s，草稿開啟）

| 同時請求數 | Qwen4-35B Q4_K_M | Flint v1.1 UD-Q4_K_XL | Mistral 5 Nano MXFP4_MOE | Hy4.1-Flash Q4_K_M | Muse Glimmer 1.5 Q4_XL | Qwen3.8 Flash-Next ROCmFP4 | Inkling-2-Mini Q4_K_M | Qwen3.8 27B Q4_K_XL |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 123.1 | 113.5 | 92.0 | 29.3 | 48.1 | 64.0 | 46.3 | 34.6 |
| **2** | 138.7 | 129.4 | 120.2 | 36.7 | 65.3 | 83.3 | 52.2 | 45.1 |
| **4** | 167.4 | 180.1 | 127.1 | 53.4 | 84.8 | 99.5 | 64.1 | 62.6 |
| **8** | 191.9 | 218.0 | 148.8 | 64.2 | 91.1 | 112.5 | 104.8 | 79.0 |

所有請求合計的輸出速度，每個回覆 256 token，題目為先抄寫程式碼再寫文章（`tools/bench/serving_bench.py throughput`）。

### Agentic 綜合評測（agent_bench_v2 沙箱工具組）

| 評測項目 | 27B Q4_K_XL | Flash-Next ROCmFP4 | Flash-Next Q4_K_XL |
|---|---:|---:|---:|
| 通過任務數 | **8/8** | 7/8 | 7/8 |
| 嚴重失誤次數 | **0** | **0** | **0** |
| 生成 TPS 範圍 | 9.1–31.1 | 16.7–56.6 | 16.8–55.1 |

### 各模型推薦配置

- **Qwen 3.8 27B**：推薦採用 **UD-Q4_K_XL**。
- **Qwen 3.8 Flash-Next**：推薦採用 **ROCmFP4**，解碼吞吐極高（散文 54 tok/s、費氏數列 59 tok/s），且僅需 ~94 GB 記憶體（對比 Q4_K_XL 節省約 17 GB）。



在高併發服務場景中，吞吐量並非唯一指標。系統能否在滿載下保持高可用，關鍵取決於兩大核心要素：

- **ITL（Inter-Token Latency，Token 間延遲）**：請求進入串流生成後的生成間隔。若為批次吞吐而讓串流在 Prefill 階段長時間凍結，將嚴重損害互動體驗。
- **排程公平性（Fairness）**：嚴格保障不同請求、Session 與客戶端之間的公平性，避免長 Prompt 獨佔硬體算力導致短對話飢餓中斷。

上游排程具備分塊 Prefill（`--prefill-chunk`）與優先 Decode 的基礎架構，但在兩者切換時，傳統做法需要分別對模型權重進行兩次掃描，造成排程空隙與延遲損耗。MBufo 透過深度融合解決了這個瓶頸。

### 統一混合批次（Unified Mixed-Batch）

MBufo 將 Prefill Chunk 與 Decode 步驟合併至同一個 `ForwardBatch` 與注意力核心中執行，每輪計算在推進 Prefill 的同時立即輸出到期的 Decode Token。

- **延遲低**：串流請求在 5 批次下的 Token 間隔為 **57 ms**，比兩次權重掃描短 2.1 倍。
- **滿載穩定**：16 路 sustained 併發下，平均耗時 **15.3 秒**。
- **硬體高利用率**：16 路滿載運作時 GPU 利用率維持在 99%，輸出完全位元精確、零錯誤。
- **批次上限擴充**：支援高達 32 Sessions / 1024 Rows 批次規模。

> 混合批次僅重排任務執行時機，不變更任何模型運算語意。預設已開啟；亦可透過環境變數 `MBUFO_MIXED_BATCH=0` 切換回傳統排程模式。設計細節與驗證矩陣請參閱 [docs/MIXED_BATCH.md](docs/MIXED_BATCH.md)。

### DecodeBatch 與 Split-K Decode 算子

在服務層將 Decode 步驟以預處理批次推進（`StepDecodeBatch` / `ExecutePreparedDecodeBatch`），底層注意力算子全面接入共用 Split-K 解碼讀取器（`blocked_splitk`）。在共用 Q8 下，Gemma 4 SWA 層解碼效能提升，27B 注意力層直接讀取開銷極低，且 F16 輸出維持全精度位元精確。


### 負載下三引擎對比（開啟用 MTP）

在相同測試框架與充分預熱環境下（併發 1 / 2 / 3 / 4 之總 TPS 與每 Session TPS）：

| 引擎 | 總 TPS | 每 Session TPS | Fairness A / B |
| --- | --- | --- | --- |
| A (Halogen) | 85 / 82 / 75 / 88 | 85 / 41 / 25 / 22 | 322 / 1140 |
| B (gufo) | 57 / 64 / 108 / 127 | 57 / 32 / 37 / 33 | 15 / 399 |
| **C (MBufo)** | **66 / 83 / 110 / 129** | **66 / 42 / 38 / 33** | **19 / 187** |

MBufo 在多路負載下展現出最優異的線性擴展能力（總吞吐平穩攀升至 129 TPS，單路速率平緩），且具備最佳的公平性指標。

### 公平調度防飢餓架構

為杜絕超長 Prefill 擠壓短請求首字延遲，MBufo 實作三層排程防護機制：

1. **SRTF（Shortest Remaining Time First）Prefill 排程**：剩餘區塊 ≤1 的短 Prefill 優先排入執行，避免短任務在隊尾無謂等待。
2. **飢餓解碼優先搶佔（Starvation Preemption）**：當有請求等待 Session 槽位時，長 Prefill 會主動讓路、優先排空常駐 Decode，以最快速度釋放槽位（上限 32 輪，避免 Prefill 自身飢餓）。
3. **Near-Done 閘門機制**：僅在常駐解碼器距離結束 ≤64 Tokens 時觸發搶佔，若常駐均為長篇輸出則不盲目延後 Prefill，兼顧整體通暢度。

| 評測指標（gfx1151，FP4 + f16 + MTP + 4 sessions） | 實測表現 |
| --- | --- |
| Fairness-A 退化比 | **0.7** |
| Fairness-B 退化比 | **105** |
| 短請求 TTFT（首字延遲） | **0.1 秒** |
| ITL（Token 間延遲） | 穩定 |
| 貪婪輸出正確性 | 位元一致（SHA 比對通過） |

### NPU 批次

NPU 每次派工都有固定成本，因此同時等待的 embedding、reranker 與決策請求會合成一批執行：大矩陣交給 NPU，注意力留在 CPU。NPU 閒置時，單一請求會立刻開始，不會等人湊批。

| 16 個客戶端（Krackan） | 每秒請求數 |
|---|---:|
| Qwen3-Embedding 0.6B | **58.9** |
| bge-m3 | **79.0** |
| EmbeddingGemma 2 | **57.8** |
| Qwen3-Reranker 0.6B | **19.7** |
| bge-reranker-v2-m3 | **35.2** |
| D3-Decide lite | **17.1** |

Reranker 每個請求評 3 篇文件。

視覺語言模型在生成時合批：最多 4 個回覆一起前進，只讀一趟權重。請求依到達順序輪流，長回覆不會擋住新的請求。

| 4 個客戶端、看圖回覆 200 token（Krackan） | 合計 tok/s |
|---|---:|
| InternVL2.5-1B | **203** |
| LFM3-VL-2B | **74** |
| Qwen3-VL-2B | **63** |
| Qwen3.5-2B | **61** |

### Prefix RAM 快取與生產級 Session 配置

- 重複 Prefix 直接從記憶體快取讀取（共用邊界、可自訂 RAM 上限），避免重複計算。
- 多 Session 調度經全面校準，消除併發時的階梯式延遲，支援多路並行加速。

| 部署目標 | 建議參數設定 | 資源佔用概況 |
| --- | --- | --- |
| 16 路高併發服務 | `--sessions 16 -c 65536 --kv-quant q8` | 約 103 GB（保留約 20 GB 餘裕） |
| 8 路超長對話服務 | `--sessions 8 -c 131072 --kv-quant q8` | 約 101 GB（保留約 21 GB 餘裕） |
| 4 路極限 256K 對話 | `--sessions 4 -c 262144 --kv-quant q8` | 約 101 GB（保留約 21 GB 餘裕） |
| 單路極限 256K 對話 | `--sessions 1 -c 262144 --kv-quant q8` | 輕量佔用，極致吞吐 |
| 單路最高精度 Prefill | `--sessions 1 -c 262144 --kv-quant f16` | 全精度 KV，無量化損耗 |

---

## 3. 低精度計算與成本優化

MBufo 主張精度與效能之間的平衡需經嚴格量測。推薦基準配置為 `--kv-quant q8` 搭配 ROCmFP4 或 Q4_K 權重。

### KV 快取：Blocked Q8 與 4-bit 緊湊佈局

Key 與 Value 以分塊 8-bit（34 B／32 元素）或 4-bit（18 B／32 元素）儲存，Prefill 與 Split-K 解碼共用同一組讀取器。

| 模式（`--kv-quant`） | 狀態 | 每位置位元組 | 256K 單 Session | 對 `f16` 平均 KL | 首選 token 相同 | 說明 |
| --- | --- | --- | --- | --- | --- | --- |
| `f16` | 基準 | 2048 B | 6.44 GB | 0 | 100% | 無 KV 量化的參考快取。 |
| `q8` | 品質參考 | 1088 B | 3.42 GB | 0.0072 | 95.4% | Blocked 8-bit Key 與 Value。 |
| `k8v4` | **CLI 預設** | 832 B | 2.62 GB | 0.0180 | 92.1% | 8-bit Key、4-bit Value。 |
| `k4v8` | 選用 | 832 B | 2.62 GB | 0.0147 | 92.6% | 4-bit Key、8-bit Value。 |
| `q4`（K4V4） | 選用 | 576 B | 1.81 GB | 0.0223 | 91.8% | Key 與 Value 皆為 4-bit。 |


位元組數為 Flash-Next 在 256K 上下文下的數值；其他架構不同（如 Qwen4-35B-A3B 僅 40 層中的 10 層保留 KV）。

- **模型支援**：以 `--kv-quant`（或個別模型的 `kv_cache_quant`）選擇模式；不支援 4-bit 的模型會自動回退到 `q8` 或 `f16`。詳見 [docs/KV-V4.md](docs/KV-V4.md)。
- **自適應旋轉**（`MBUFO_KV_Q4_ROT=adaptive`，實驗性）：僅對含明顯離群值的 4-bit Key 區塊在量化前做旋轉，降低失真且不拖慢一般區塊。
- **NPU**（`MBUFO_NPU_KV_CACHE_FORMAT`）：共用同一 blocked 佈局（預設 `f32`；可選 `q8`／`k8v4`／`q4` 並開啟旋轉）。前綴快照（`.mnps`）在所有 NPU LLM/VLM 皆可壓縮；Krackan 實測 `q4_rot` 體積縮減 5.36×、載入耗時降 28% 且輸出不變。詳見 [docs/NEW_NPU_ENGINE_GUIDE.md](docs/NEW_NPU_ENGINE_GUIDE.md)。

### 權重與注意力運算

量化權重（ROCmFP4 / ROCmFP4-FAST、MXFP4、Q4_K、W8A8）走 WMMA 矩陣核心與融合的 MoE / QKV / 投影核心，讓 Prefill 用矩陣硬體而不是純量備援路徑。注意力使用融合的 Split-K 解碼讀取器，並直接讀取 blocked KV 快取做 int8 Prefill。
## 4. 效能對比主流引擎

### GPU 效能對比 llama.cpp（gfx1151 實測）

相同權重、約 2K token 預填／解碼，同一台 Strix Halo 節點（MBufo Q8 KV 對比 llama.cpp F16 KV）；正值＝MBufo 較快。DFlash2 列採各引擎預設值。

| 模型（權重） | Prefill tok/s：MBufo / llama.cpp | 差距 | Decode tok/s：MBufo / llama.cpp | 差距 |
| --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B** (UD-Q4_K_XL) | 2999 / 1064 | **+182%** | 61.0 / 41.0 | +49% |
| **Qwen4-35B-A3B** (UD-Q4_K_M) | 3067 / 1088 | **+182%** | 63.5 / 40.6 | +56% |
| **Agnes 3.1 Flash** (Q4_K_M) | 2525 / 938 | **+169%** | 54.5 / 35.0 | +56% |
| **Muse Glimmer 1.5 30B**（UD-Q4_K_XL，雙方皆開 DFlash2） | 540 / 392 | **+38%** | 40.4 / 29.5 | **+37%** |
| **Qwen3.8 27B**（UD-Q4_K_XL，雙方皆開 DFlash2） | 536 / 362 | **+48%** | 34.5 / 29.1 | **+19%** |
| **Muse Glimmer 1.5 30B**（UD-Q4_K_XL，DFlash2，thinking 開）| 520 / 423 | **+23%** | 148 / 139 | +6% |
| **Laguna-S-2.1**（Q4_K_M） | 652 / 497 | **+31%** | 26.6 / 26.6 | 0% |
| **Laguna-XS-2.1**（Q4_K_M） | 1586 / 930 | **+71%** | 60.4 / 61.8 | -2% |
| **DeepSeek V4 Flash**（IQ2_XXS 混合） | 432 / 63 | **+586%** | 15.8 / 14.2 | +12% |
| **Qwen3.6-35B-A3B**（UD-Q4_K_XL） | 2130 / 1230 | **+73%** | 54.4 / 50.7 | +7% |
| **Gemma 4 26B-A4B**（Q4_0） | 2689 / 1728 | **+56%** | 55.3 / 53.2 | +4% |
| **GPT-OSS 120B**（Q4_K_M） | 1226 / 1089 | **+13%** | 52.3 / 52.4 | 0% |

Embedding 與重排序（經由 HTTP 服務端的單次請求，長度單位為 token）：

| 模型（權重） | MBufo / llama.cpp | 差距 |
| --- | --- | --- |
| **bge-m3**（Q4_K_M），0.9K | 16651 / 5663 tok/s | **+194%** |
| **bge-m3**（Q4_K_M），1.7K | 14101 / 5032 tok/s | **+180%** |
| **bge-m3**（Q4_K_M），5K | 7426 / 3324 tok/s | **+123%** |
| **bge-m3**（FP16），1.7K | 13895 / 4962 tok/s | **+180%** |
| **Qwen3-Embedding-0.6B**（Q8_0），0.9K | 15481 / 7454 tok/s | **+108%** |
| **Qwen3-Embedding-0.6B**（Q8_0），1.7K | 13981 / 5301 tok/s | **+164%** |
| **Qwen3-Embedding-0.6B**（Q8_0），3.4K | 11356 / 4700 tok/s | **+142%** |
| **bge-reranker-v2-m3**（Q4_K_M），64 篇文件 | 76.9 / 38.0 docs/s | **+102%** |
| **bge-reranker-v2-m3**（FP16），64 篇文件 | 73.1 / 34.3 docs/s | **+113%** |
| **Qwen3-Reranker-0.6B**（Q8_0），64 篇文件 | 41.1 / 28.1 docs/s | **+46%** |

<sub>說明：llama.cpp 數字皆用該建置的最佳批次大小（DeepSeek V4 用預設 512）。正確性有驗證、不是假設：對照處 greedy 輸出一致，EmbeddingGemma 2 向量與獨立 PyTorch 實作一致（餘弦 1.000000），Qwen3-Reranker 共用前綴預填不改分數（同一測試集 MBufo 相關文件全排前 8、llama.cpp `/rerank` 為 0）。llama.cpp 載不了的模型（Inkling-2-Mini、EmbeddingGemma 2）只報 MBufo 數字。完整階梯與方法見[效能基準](docs/BENCHMARKS.md)。</sub>

### NPU 效能對比 FLM v1.0.16

同一台 Strix Halo 節點，雙方皆採預設值經 HTTP 實測。數值為 MBufo 對比 FLM v1.0.16；倍率越高＝MBufo 越快。

| 模型 | 指標 | MBufo / FLM v1.0.16 | vs FLM |
| --- | --- | ---: | ---: |
| **Qwen3.5-4B** | 首 token / 輸出 / 4 客戶端 | 0.86 s / 23.1 tok/s / 39.5 tok/s vs 1.26 s / 17.2 tok/s / 15.3 tok/s | **1.5× / 1.34× / 2.6×** |
| **Qwen3.5-2B** | 首 token / 輸出 / 4 客戶端 | 0.51 s / 51.3 tok/s / 72 tok/s vs 1.06 s / 28.0 tok/s / 23 tok/s | **2.1× / 1.8× / 3.1×** |
| **Whisper-V3-Turbo** | 首次請求 / 暖機 | 1,117 ms / 1,114–1,123 ms vs 2,294 ms / 1,169 ms | **2.05× / 1.04×** |
| **D3-Decide** (`d3-lite`) | 單次決策 / 16 客戶端 | 66–74 ms / 26 req/s vs 102 ms / 10 req/s | **1.4–1.5× / 2.6×** |
| **EmbeddingGemma 2** | 單筆 / 10 筆 / 16 客戶端 | 21 ms / 161 ms / 69–75 req/s vs 168 ms / 1,729 ms / 6 req/s | **8× / 10.7× / 12×** |

<sub>16 客戶端下 FLM 拒絕了 64 筆 D3-Decide 請求中的 24 筆。完整 NPU 表（含 FLM 未支援模型）見 [基準測試](docs/BENCHMARKS.md)。</sub>

---

## 5. 啟動、/admin 與 MCP 指南

完整模型規格與量化格式、`/admin` 操作、MCP Server 接線與 Agent 用戶端設定請見下方專章：

| 指南 | 內容 |
| --- | --- |
| **[模型總清單](docs/MODEL_CATALOG.zh-Hant.md)** | 完整 GPU 與 NPU 模型矩陣、雙路徑說明與支援量化格式 |
| **[啟動、/admin 與 MCP](docs/RECOMMENDED_CONFIG_AND_SETUP.zh-Hant.md)** | 啟動旗標、`/admin` 控制台、REST API 與 MCP Server 設定 |
| **[Agent 用戶端設定](docs/AGENT_CLIENTS.zh-Hant.md)** | OpenCode、DSH、Codex 接線、Thinking 控制與防重複循環規範 |

快速啟動預覽（完整旗標與 API 範例請見[建議配置、雙平台啟動與 MCP 設定指南](docs/RECOMMENDED_CONFIG_AND_SETUP.zh-Hant.md)）：

```sh
MBUFO_MODELS_DIR=/path/to/models ./build/release/mbufo serve llm --multi-model -i 0.0.0.0 -p 8741
# 瀏覽器開啟 http://localhost:8741/admin 即可熱載入模型與設定 MCP Server
```

---

## 從原始碼建置

主要目標環境為 Linux x86-64 上的 AMD `gfx1150`/`gfx1151`/`gfx1152`/`gfx1153`（Strix Halo `gfx1151` 已實機驗證）；Windows NPU 建置見 [docs/WINDOWS_NPU_PORT.md](docs/WINDOWS_NPU_PORT.md)。編譯流程與上游標準完全一致：

```sh
cmake --preset release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build --preset release --parallel 4
./build/release/mbufo diagnose
```

### 環境相依性需求
- **編譯器與工具**：支援 C++20 之編譯器（推薦 GCC 15.3）、CMake 3.21+、Ninja、pkg-config。
- **運算庫**：ROCm 7.2.3 開發函式庫（HIP、hipBLAS、hipBLASLt、rocBLAS、hipCUB、rocPRIM、rocWMMA）。亦支援 Nix 建置（`nix build`）。
- **系統相依**：ICU、libcurl、OpenSSL、libpng、libjpeg、libwebp、FFmpeg。
- **權限**：執行帳號需具備存取 `/dev/kfd` 與 `/dev/dri` 節點之權限。

完整建置說明可參考 [上游建置文件](https://github.com/gufo-org/gufo#build-from-source)。

---

## 文件索引

| 文件路徑 | 說明內容 |
| --- | --- |
| [docs/MODEL_CATALOG.zh-Hant.md](docs/MODEL_CATALOG.zh-Hant.md) | GPU / GGUF / NPU 完整模型清單與支援量化格式總表 |
| [docs/RECOMMENDED_CONFIG_AND_SETUP.zh-Hant.md](docs/RECOMMENDED_CONFIG_AND_SETUP.zh-Hant.md) | 啟動模式、進入與操作 `/admin`、HTTP 端點與 MCP Server 設定指南 |
| [docs/AGENT_CLIENTS.zh-Hant.md](docs/AGENT_CLIENTS.zh-Hant.md) | Agent 用戶端設定（OpenCode、DSH、Codex、通用 OpenAI-compatible 工具）：思考模式、採樣預設與防循環設定 |
| [docs/MIXED_BATCH.md](docs/MIXED_BATCH.md) | 混合批次架構設計、核心不變量與實測矩陣 |
| [docs/KV-CACHE.md](docs/KV-CACHE.md) | 對話快取與元件生命週期管理 |
| [docs/KV-V4.md](docs/KV-V4.md) | 4-bit KV 區塊佈局規格與數值精確度量測 |
| [docs/SERVER.md](docs/SERVER.md) | HTTP API 介面規格與通訊協議 |
| [docs/CLI.md](docs/CLI.md) | 命令列參數完整指南 |
| [docs/QUANT_FORMATS.md](docs/QUANT_FORMATS.md) | 量化格式相容性與載入檢查規則 |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | 開發者指引、測試配置與編譯 Preset |
| [docs/TESTING.md](docs/TESTING.md) | 自動化 CI 測試組與本機驗證規範 |
| [docs/models/README.md](docs/models/README.md) | 各模型家族專屬調優與配置指南 |
| [CHANGELOG.md](CHANGELOG.md) | 專案歷程與詳細更新日誌 |

---

## 相容性與限制

- **語意不變性**：混合批次僅調度排程，絕不改變模型數學語意；若遇到不支援整批運算之算子，自動安全回退。
- **精度選擇**：`--kv-quant q8` 以極微小的精度折損換取倍數級顯存空間；若應用對數值一致性有絕對嚴格要求，請使用 `f16`。
- **快照隔離**：KV 狀態快照嚴格按格式版本區隔，避免跨精度誤用。
- **模型調度提醒**：Qwen 3.5 超過 64K 上下文時，建議將實際長度控制在 60K 內以確保驅動層級穩定；Gemma 4 之 Full-512 層維持 F16 運行。

---

## 授權與致謝

上游 gufo 採用 MIT 授權條款；第三方函式庫授權聲明詳見 [NOTICE](NOTICE)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 與 `licenses/`。模型權重檔案依其各原始發布者之許可協議規範。

MBufo 起步於 [gufo](https://github.com/gufo-org/gufo)。感謝 gufo-org 及其貢獻者在 Q8 KV 快取、int8 WMMA 與投機解碼上的工作，為本專案奠定了基礎。
