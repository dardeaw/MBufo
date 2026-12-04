# 全模型全 NPU 加速：交接文件

日期：2026-12-03。接手的人讀這一份就能繼續，不需要看對話紀錄。所有「實測」都是在 .55（Strix Halo，XDNA2）上跑出來的；「推算」是拿實測數字做算術，沒有實跑；「未確認」是我沒有查證的。

## 1. 目標與定義

使用者要求：**所有 NPU 模型的所有數值運算都在 NPU 上，不能用到 CPU 或 GPU。**

我採用的定義（使用者沒有反對）：
- NPU 做所有數值運算：矩陣乘、norm、RoPE、激活、softmax、attention、卷積、取樣的 argmax 與 top-k。
- CPU 只做非數值的事：tokenizer 字串處理、檔案與網路 I/O、派發排程、DMA 設定。
- GPU（mbufo 的 HIP 路徑）完全不用。
- 驗收方式：每個模型要有「每個 op 在哪個裝置」的報表，CPU 與 GPU 的運算時間趨近 0。這份報表還沒做（見 P0 的剩餘項目）。

## 2. 目前狀態

### 已經在 main 的東西（都沒有部署到 production）
| commit | 內容 |
|---|---|
| `c3f673be` | GEMM 補零到 1024 倍數、同種 kernel 連續送、`npu_gemm_bench` |
| `3c14fb87` | 256 列 Q8 kernel、host 轉換與累加平行化（上限 16 條執行緒） |
| `1af4b18f` | 128 列 Q8 kernel、64/128/256 列 kernel 的表格化選擇 |
| `fac11442` | 分塊 host attention（`HostAttention`）、`npu_attn_bench` |
| `460c1550`、`e13` | S=512 的融合 attention 原型（已被取代，保留作紀錄） |
| `2654f01b` | 128 維、雙向 flash attention（由 IRON 的 MHA operator 改造） |
| `22706d78` | `NpuFlashAttention` C++ runtime，接進 FLUX 與 Z-Image DiT |
| `a52a8171` | 修好換 kernel 時 60 秒裝置逾時 |
| 本次（待提交） | GEMM 統計（`NpuGemmStats`）與引擎釋放時的摘要輸出，本文件 |

### production
production（8741）仍是舊版 binary，這幾天的改動**全部沒有上線**。資料目錄 `/mnt/nvme-data/mbufo-models/npu-kernels/` 有新增檔案，舊版 binary 會略過：
- `quant_gemm/q8_1024x1024_m128.*`、`q8_1024x1024_m256.*`，以及 `manifest.json` 多了兩筆。
- `flash_mha/flash_d128_h{8,24,30}_p{1024,4608,4608}.*`（8、24、30 個 head；pad 分別 1024、4608、4608）。下次部署帶有 `NpuFlashAttention` 的 build 後，FLUX 與 Z-Image 在 1024 個 token 以上會自動使用 NPU attention。

### 還沒驗證的
- 真實 1024×1024 DiT 生圖從沒跑過（測試只有 96 個 token，走 host）。
- Z-Image 整步 `energy` 檢查碼因為 attention 精度與加速改動，從 1838.9 變成約 1045 到 1050，我判斷是隨機權重下的數值雜訊被放大，但沒有真實權重的整步參考可以證明。

## 3. P0 結果：GEMM 的 CPU 佔比（實測）

量法：`NpuQuantGemmEngine` 現在累計每次 `Gemm` 的總時間與 NPU kernel 鏈的時間，兩者之差是「host 時間」（fp32→bf16 轉換、K 區塊 fp32 累加、權重暫存複製）。引擎釋放時在 stderr 印一行 `[npu-gemm] ...`。各測試的數字：

| 測試（模型） | GEMM 呼叫數 | 總時間 | NPU | host 佔比 | 整體算力 |
|---|---|---|---|---|---|
| Z-Image DiT | 4881 | 24.1 s | 11.9 s | **50%** | 0.73 TFLOPS |
| FLUX DiT | 1373 | 6.7 s | 3.5 s | **48%** | 0.55 |
| Qwen3 TE 解碼 | 1260 | 3.3 s | 1.9 s | 42% | 0.04 |
| ASR thinker 解碼 | 590 | 0.69 s | 0.43 s | 38% | 0.04 |
| TTS talker 解碼 | 592 | 0.67 s | 0.42 s | 37% | 0.04 |
| TTS predictor 解碼 | 1189 | 0.57 s | 0.40 s | 29% | 0.01 |
| TTS 一幀 | 2948 | 1.9 s | 1.3 s | 32% | 0.02 |
| 五模型量化測試（三個引擎） | 720、720、533 | 0.25、0.21、1.77 s | | 44%、32%、49% | |
| e2e 測試（三個引擎） | 720、144、288 | 0.19、0.04、0.08 s | | 36%、25%、23% | |
| Qwen3 embedding | 1568 | 0.37 s | 0.33 s | 10% | 0.51 |
| Qwen3 reranker | 1960 | 0.56 s | 0.47 s | 16% | 1.48 |
| bge-m3 | 1152 | 0.30 s | 0.23 s | 23% | 0.54 |
| EmbeddingGemma 2 | 2400 | 0.95 s | 0.65 s | 32% | 0.21 |

解讀與注意：
- **host 佔 GEMM 時間的 10% 到 50%，DiT 最高（約一半）**。這就是 P1 要消掉的部分。
- 這個數字**只是 GEMM 本身的 host 時間**，不含：norm、RoPE、激活、attention、殘差、embedding、取樣等其他全部在 CPU 上的運算，也不含 `DitNpuLinear::Run` 每次呼叫都從磁碟讀 fp32 權重並重新打包（`PackMatrixNK`，在 `Gemm` 外面，不在統計裡）。這兩塊對 DiT 可能比 GEMM 的 host 時間更大，P0 還沒量。
- 解碼類整體算力只有 0.01 到 0.04 TFLOPS：每次只有一列，受權重頻寬限制（約 20 GB/s，實測，見第 6 節）。
- 呼叫數很大，每次呼叫的固定開銷（kernel 派發、BO 同步）佔比高。

## 4. 各模型放置審計（來自程式碼閱讀，不是量測）

| 模型 | 在 NPU 的 | 確認在 CPU 的 | 未確認 |
|---|---|---|---|
| FLUX、Z-Image DiT（`flux_dit_npu.cpp`、`zimage_dit_npu.cpp`） | Linear | 每個 block 的 QK-norm、RoPE（`JointAttnTables`）、調變、激活、殘差、權重讀取與打包；attention（現在是分塊 host，bundle 在時走 NPU flash） | VAE 解碼器在哪裡算（不在這兩個檔案） |
| Qwen3 解碼器類（ASR thinker、TTS talker 與 predictor、TE，`qwen3_decoder_npu.hpp`） | Linear | RMSNorm、QK-norm 加 RoPE、softmax attention（host 迴圈，KV cache 在 host）、SiLU 與 SwiGLU、取樣 | ASR 的 mel 前端與音訊編碼器在服務上由誰算（`NpuServableHost` 只持有 thinker 解碼器；`qwen3_asr_audio_encoder_hip_test` 的存在暗示音訊編碼器可能走 GPU） |
| Qwen3 embedding / reranker、EmbeddingGemma 2、bge-m3（op graph，`npu_op_graph.cpp`） | Linear | 其他全部（`OpKind` 除 `kLinear` 外都是 host：embedding 查表、norm、RoPE、attention、激活、殘差、pooling、L2） | 無 |
| bge 舊的獨立 runtime（`npu_bge_runtime`、e09 kernel） | 部分，且**不經過引擎**，沒有受到本次 GEMM 改動的好處 | 其餘 | 是否還有人用 |
| D3、Whisper（廠商 flm runtime） | 未知 | 未知 | **完全沒檢查** |

## 5. 任務清單（含難度）

難度：S＝幾天、M＝一到兩週、L＝數週、XL＝一個月以上或有技術風險。都是估計，沒有保證。

**P0 量測基準（S）**
- [x] GEMM 的 NPU 與 host 時間統計（本次完成，表在第 3 節）。
- [ ] 每個模型的「每個 op 在哪個裝置」的完整報表（涵蓋 norm、RoPE、attention、激活、權重打包、取樣、前處理）。
- [x]（2026-12-04，程式碼閱讀，見第 5.5 節）查清楚 ASR 音訊前端與編碼器、TTS codec 與聲碼器、FLUX 與 Z-Image 的 VAE、D3、Whisper 在服務上各自由哪個裝置算。**這是 P0 剩下最重要的一項，答案可能讓 P5 的工作量大幅增加。**
- [ ] 量 DiT 每次呼叫的權重讀取與打包時間（`DitNpuLinear::Run`）。

**P1 GEMM 完全在裝置上（L，技術風險：中）**：詳見第 6 節。

**P2 NPU 算子庫（M 到 L）**
RMSNorm、LayerNorm、RoPE（含部分 RoPE，H3 是 96/128）、GELU、SiLU、SwiGLU、GeGLU、softmax、L2 norm、pooling（CLS、mean、last）、embedding 查表、殘差與縮放、adaLN 調變、QK-norm。IRON 有廠商 kernel 可借（`aie.iron.kernels`：`rms_norm_eps`、`rope`、`softmax`、`add_sized`、`mul_sized` 等；`assets/e07_attn.py` 有用過的範例）。

**P3 激活留在裝置上（XL，技術風險：高，決定成敗）**
一層的 GEMM、norm、attention、激活串成連續派發，中間緩衝留在 NPU 記憶體。要解：BO 池上限（已出現過 `hrx_buffer_allocate failed`）、權重串流（大模型裝不進常駐 BO）、派發圖指令串流的大小。**建議先用 bge-m3 做完整原型再決定其他路線。**

**P4 每種 attention（L 到 XL）**
| 變體 | 用在 | 現況 | 難度 |
|---|---|---|---|
| 128 維、雙向、MHA | DiT、H3 | 已做，待實跑驗證 | S（整合） |
| 128 維、因果、GQA | Qwen3 TE、embedding、reranker、ASR thinker、TTS talker | 沒有；要把對角線遮罩加回去（`mha_d128.cc` 拿掉了） | L |
| 64 維、雙向 | ASR 音訊編碼器、bge | 已做（`flash_dev_d64_h16_p512..2048`，bge-m3 commit 78a20ff2 跑通）；ASR 編碼器尚未接 | S（整合） |
| 256 與 512 維、滑動視窗 | EmbeddingGemma 2 | 沒有；L1 放不下 | XL |
| 解碼加 KV cache | 所有 LLM 類解碼 | 沒有；KV cache 要常駐裝置，受權重頻寬限制 | XL |

**P5 逐個模型整條搬上 NPU（依賴 P1 到 P4）**
Z-Image 與 FLUX DiT（L），VAE 解碼器卷積（XL，IRON 的卷積 kernel 夠不夠用還沒評估）；Qwen3-4B 文字編碼器（L）；Qwen3-ASR 含 mel 與 STFT 前端（XL）；Qwen3-TTS 含 codec 與聲碼器（XL）；Qwen3 embedding 與 reranker（M）；bge-m3 與 reranker（M）；EmbeddingGemma 2（L 到 XL）；D3 與 Whisper（未知）。

**P6 取樣與 H3（最後）**
取樣（argmax、top-k、機率）在裝置上（M）。H3 全 NPU（XL）：Qwen3-VL 文字編碼器（66.7 GB）、24 層 fp32 VAE、約 37 GB 權重串流。repo 已有 H3 的 GPU 實作（`src/models/minimax_h3/`），NPU 版什麼都沒有。

## 6. P1 的設計分析（下一個要做的事）

### 現況
`NpuQuantGemmEngine::Gemm`：host 把 A 的 fp32 轉 bf16 放進 BO，kernel 每次算 64（或 128、256）列乘 1024×1024 的區塊，輸出 bf16 到 BO，host 把 K 方向每個區塊的輸出轉 fp32 累加到 C，再加 bias。在 kernel 內，K=1024 的 16 個 tile 是在 bf16 的 C tile 上累加的。

### 要消掉的 CPU 運算
1. A 的 fp32 → bf16。
2. K 區塊之間的 fp32 累加。
3. bias 加法與輸出轉 fp32。
4. DiT 的權重讀取與打包（在 `Gemm` 外）。

### 候選設計
| 設計 | 做法 | 優點 | 缺點與風險 |
|---|---|---|---|
| A：各種 K 的大 kernel | 為每個 K（1024 的倍數，到 16384）建 kernel，整個 K 在 kernel 內累加 | 沒有額外運算 | 每個 K 一個不同的硬體映像，要很多 hwctx，且**不同映像之間切換有成本**（實測約 2 ms）；bf16 累加 64 個 tile 精度會掉 |
| B：裝置上的加法 kernel | 保留 1024 區塊，partial 輸出各放一個 BO（或同一 BO 的偏移），再用 NPU 的逐元素加法把 K 方向的 partial 加起來 | 不動現有 GEMM kernel | 多一個 xclbin（多一次 context 切換），多幾次派發；bf16 加法精度（只加幾個 partial，應可接受，要驗證） |
| C：累加進 C | kernel 開頭讀入 C 的舊值而不是歸零 | 最省 | 計算核心只有兩條輸入 DMA 通道（A 與 B，實測），沒有第三條給 C；把 C 塞進 A 或 B 串流會破壞廣播結構 |
| D：執行期 K 迴圈次數 | 一個 kernel，K tile 數由 RTP 參數決定 | 一個 kernel 通吃 | **核心是常駐的（`Worker(while_true=True)` 預設），迴圈次數只在核心啟動時讀一次**，需要每次派發重新武裝的屏障，IRON 沒有現成做法 |
| E：fp32 累加 kernel | 查 `K.mm_bfp` 是否有 fp32 C 輸出 | 精度最好 | 還沒查到可用的選項 |

**建議**：先做 B 的最小原型，用 bge-m3 的一個 Linear 當驗證對象：(1) 裝置上的 partial 加法 kernel（IRON 有 `iron.operators.elementwise_add`）；(2) A 以 bf16 駐留裝置（`hrx::bo` 有 `bind_offset_`，可以把大 BO 的子區間綁給 kernel，區塊輸出佈局 `[rows×1024]` 正好等於下一層的 A 的 K 切片，不需要重排）；(3) 量精度（對 host fp32 累加的 cosine）與速度。同時用 E 的調查確認有沒有 fp32 累加選項。

### 驗收
一個 Linear 從 bf16 輸入到 bf16 輸出，CPU 上沒有任何轉換或累加，cosine ≥ 0.999（對 host fp32 參考），統計顯示 host 時間趨近 0。

## 6.5 P1 進度（2026-12-03，原型完成，未接進任何模型）

**已完成：設計 B 的最小原型，驗證通過。**
- `npu_device_gemm.{hpp,cpp}`：`NpuDeviceMatrix`（bf16 駐留裝置，排列為「256 列一組、每組內 1024 欄一個切片、每個切片是連續的 256×1024 區塊」）與 `NpuDeviceGemm::Run`（A 與輸出都在裝置上，K 方向的 partial 各放一個 BO，用 `add_bf16_262144` 在 NPU 上加總）。CPU 只剩模型邊界的 `Upload` 與 `Download`（fp32 與 bf16 轉換加重排）。
- 關鍵的佈局性質：一個 GEMM 區塊的輸出 `[列×1024]` 正好是下一層 A 的 K 切片，不需要重排；64 與 128 列的 kernel 讀 256 列區塊的子範圍（用 `hrx::bo` 的子區間綁定，不複製）。
- `assets/e17_eltwise_add_export.py` 匯出加法 kernel（IRON 的 `ElementwiseAdd`），`add_bf16_262144.*` 已放進 `quant_gemm/`（舊版 binary 會略過）。
- 測試 `npu_device_gemm_test`（已登記 ctest，標籤 npu、hardware、quant）。

實測（Q8，resident 權重）：
| 形狀 | 裝置路徑 | host 路徑（現行） | cos（裝置 / host） |
|---|---|---|---|
| 96×1024×1024（無 K 加總） | 0.15 ms | （暖機污染，略） | 0.99988 / 0.99988 |
| 96×2048×2048 | 2.51 ms | 1.00 ms | 0.99988 / 0.99988 |
| 300×4096×2048 | 4.41 ms | 4.09 ms | 0.99990 / 0.99990 |
| 512×3072×1024 | 3.11 ms | 4.14 ms | 0.99990 / 0.99990 |
| 兩層串接在裝置上（200×1024→2048→1024） | 通過 | | **0.999998**（對 host 串接） |

Upload 與 Download 在邊界各約 0.2 到 1.7 ms（CPU 的 bf16 轉換）。

結論與成本：
- 一次加法約等於一個 GEMM 區塊的時間（兩者都受約 20 GB/s 頻寬限制）。K=4096 的矩陣乘因此多約 75% 的 NPU 時間，換來 CPU 零運算；K=1024 沒有額外成本。大矩陣上裝置路徑與 host 路徑持平或更快。
- **小矩陣有固定約 2 ms 的額外成本**：每次 `Run` 在有 K 加總時要切到加法 kernel 的 context 再切回來（先前實測不同映像間切換約 2 ms）。要消掉它：把加總批次化到整個 layer 或多個 Linear 之後再一起做、用更大的 K 單一 kernel 減少 partial 數、或把加法併進同一個 xclbin。
- 精度：加法在 bf16 做，跟原本核心內 bf16 累加相比沒有可量到的差異（cos 相同）。fp32 累加沒有選項：`K.mm_bfp` 的 C 只有 bf16。

### P1 第二輪（2026-12-03）：bias 與小形狀完成，量出真正的瓶頸

**完成**
- bias 在裝置上：`NpuDeviceGemm::MakeBias` 把 bias 預先擴成每個 1024 欄切片一個 `[256×1024]` bf16 區塊（每列都是同一段 bias），`Run(..., &bias)` 把它當成 K 方向加總的多一個運算元，不增加 kernel 切換。實測 cos 0.99996 到 0.99999（bias 標準差 2）。
- 任意形狀：`PackMatrixKN/NK/Bf16NK` 新增參數 `force_1024_blocks`（預設 false，不影響舊呼叫端），讓權重一律補到 1024 倍數，裝置路徑因此支援 256×256、768×3072、2560×1024 等形狀。實測全部通過（cos ≥ 0.9998）。
- 探針 `tools/bench/npu_switch_probe.cpp`（`npu_switch_probe [lean]`）。

**實測：小矩陣的固定成本是 context 切換，不是加法**
| 情況 | 每次重複 |
|---|---|
| 只有 GEMM 區塊（64 列，1024×1024） | 0.06 到 0.09 ms |
| 只有加法（262144 個元素） | **0.04 ms** |
| GEMM 和加法交替（同一條 chain 或分開派發，結果相同） | **2.5 ms**（每次切換約 1.25 ms） |
| 同上，但卸載了用不到的 Q4 與 256 kernel | 2.5 ms（沒有差別，不是 context 快取容量問題） |

- 兩個不同硬體映像之間的切換約 1.25 ms（與先前旗艦 flash 的發現一致：映像相同的 context 之間不重載核心，映像不同才要重載）。
- 因此**只要一個 Linear 需要在裝置上加總（K>1024 或有 bias），就固定多約 2.5 ms**；沒有 bias 且 K=1024 的 Linear 沒有這個成本（0.15 ms）。
- 這對解碼類與每個 Linear 都有 bias 的模型（BERT 類 bge）影響很大：一層 6 個 Linear 就多約 15 ms。目前這條路徑**不能**直接取代現行路徑，除非消掉切換。

**P1b 完成（2026-12-03）：加總與 GEMM 共用同一個硬體映像，切換成本消失**

做法（沒有改核心程式，只換指令串流）：
- GEMM 核心做的是 `C = Σ_kt A_kt @ B_kt`。把 B 換成常數「選擇矩陣」（kt%4==欄位 c 的位置放單位矩陣的 bfp 區塊，其他放零），A 放**四份 partial 逐列交錯**（`[列][slot][1024]`，間距 4096），輸出每個 (欄 c, tile nt) 就是四個 slot 對應 tile 的和。迴圈次數、fifo、核心程式都和 GEMM 完全一樣，所以只需要不同的 shim 存取圖樣，也就是不同的 `insts.bin`。
- `e10_quant_gemm.py` 的 `build_gemm_q8(..., variant=)`：`gemm`、`pitch4`（輸出列間距 4096，讓四個運算元逐列交錯寫進同一個工作區）、`sum`、`sum_pitch4`（加總且輸出寬間距，用於第二層）。`e18_quant_gemm_variants_export.py` 為 64、128、256 列各匯出三種串流（9 個 `.insts.bin`，已放進 `quant_gemm/`；xclbin 不需要，沿用原檔）。
- **必須用原本 GEMM 的 xclbin 檔載入這些串流**：同一個 xclbin 的位元組 → 同一個 context → 切換 0.108 ms（GEMM 和加總交替）。用變體自己匯出的 xclbin（位元組不同、硬體映像幾乎一樣）反而要 3.68 ms：驅動是依 xclbin 位元組決定要不要換 context。
- 超過 4 個運算元：兩層樹狀，最多 16 個（K 到約 15360 加 bias）。更大的 K 退回舊的加法 kernel 路徑。
- bias 在這條路徑上是第 n 個運算元：由一個 GEMM 區塊產生，A 是「第 0 欄為 1」的常數，權重是 `[1024×Np]` 且第 0 列是 bias。
- 工作區依運算元個數 n 各一份（沒用到的 slot 必須保持零，所以不同 n 不共用）。

實測（Q8，resident 權重，`npu_device_gemm_test`；NPU chain 時間，穩態）：
| 形狀 | sum 路徑 | 舊加法 kernel 路徑 | cos（sum / add） |
|---|---|---|---|
| 64×4096×1024 | 0.36 ms | 2.39 ms | 0.99987 / 0.99989 |
| 64×5120×1024 + bias（6 個運算元，兩層） | 0.59 ms | 2.47 ms | 0.99989 / 0.99994 |
| 96×14336×1024 + bias（15 個運算元，兩層） | 1.51 ms | 3.68 ms | 0.99986 / 0.99991 |
| 300×3072×2048 + bias | 2.15 ms | 4.02 ms | 0.99993 / 0.99996 |
| 1×1024×1024 + bias（解碼） | 0.21 ms | 2.13 ms | 0.99996 / 0.99999 |
| 1×2048×2048（解碼） | 0.40 ms | 2.37 ms | 0.99991 / 0.99993 |
對照現行 host 累加路徑：512×3072×1024 裝置 0.99 ms 對 host 5.7 ms；300×4096×2048 裝置 2.5 ms 對 host 6.4 ms。**裝置路徑現在比現行路徑快，且 CPU 沒有任何轉換或累加。** 兩層 Linear 串接在裝置上 cos 0.99998。

**P1c：接進 bge-m3（2026-12-04）：正確，但目前比現行路徑慢，原因明確**

- `GraphExecutor` 新增後端 `LinearBackend::kNpuDevice`（`UsesEngine(backend)` 判斷是否使用引擎）。每個 Linear：輸入緩衝區上傳一次（q、k、v 共用同一份，依緩衝區的 `gen` 版本號判斷快取是否有效），在裝置上乘權重並加 bias，結果下載回 host 緩衝區；其餘 op 仍在 host。權重用 `force_1024_blocks` 常駐；bias 預先建好（`MakeBias`）。
- 測試：`npu_graph_models_test bge-device <gguf> [--device-only]`，依序跑 host fp32、現行 NPU 路徑、device 路徑（依序是因為這台機器的 NPU 緩衝區配置有限，兩份常駐權重放不下）。
- 結果（4 段文字，9 到 86 個 token）：
  | | cos 對 host | 總時間 | NPU 鏈 | Linear 牆鐘 | 其他 host |
  |---|---|---|---|---|---|
  | 現行 NPU 路徑 | 0.9988 到 0.9994 | 46 到 224 ms | 26 到 33 ms | 28 到 44 ms | 18 到 176 ms |
  | device 路徑 | **0.9984 到 0.9990** | 84 到 275 ms | 54 到 72 ms | 58 到 92 ms | 25 到 178 ms |
  兩者都高於 0.998 的門檻；device 路徑略低是因為中間值（激活與加法）都是 bf16。
- **device 路徑目前慢 1.2 到 2 倍**：帶 bias 的 K=1024 Linear 從 1 次派發變成 3 次（GEMM 區塊、bias 區塊、加總），每次派發有約 40 到 60 µs 的固定成本，144 個 Linear 加起來多約 30 ms。要改善：(1) 把 bias 併進 GEMM（K 補一欄 1 與一列 bias，K 不是 1024 倍數時免費，K 剛好是 1024 倍數就要多一個區塊，沒有淨賺）；(2) 一個 op graph 層內把 q、k、v 三個 Linear 串成同一條 chain 一次派發；(3) 更根本的是 P2/P3，讓激活不回 host，這樣 Upload 與 Download 才會消失。
- **CPU 的大頭不在 Linear**：86 個 token 的「其他 host」要 176 ms（embedding、LayerNorm、GELU、殘差、attention 的 host 運算），佔總時間的 79%。這就是 P2 要做的事；在 P2 完成前，把 Linear 搬到裝置上只能消掉 GEMM 本身的累加與 bias。
- bias 的記憶體：第一版每個 1024 欄切片多一個 1.18 MB 的常駐權重區塊，24 層的 bge-m3 光 device 後端就超過這台機器的 NPU 緩衝區上限（約 750 MiB 時配置失敗）。改成「bias 當 A、權重用全域共用的一個單位矩陣區塊」，每個切片只要 0.5 MB，bge-m3 的 device 後端在預設的 1 GiB 緩衝區上限內即可載入。cos 還略好（0.99996）。
- **NPU 緩衝區（BO）上限**：預設每個行程約 1 GiB（`npu_switch_probe --alloc` 實測 1017 個 1 MB 後失敗）；把環境變數 `HRX_MEM_POOL_BYTES` 設成 16 GiB 後探針能配到 32 GB。大模型（H3、Qwen3-4B 常駐權重）一定要處理這個上限，建議在引擎初始化時程式內設定，而不是靠環境變數。`HrxSession::AllocBo` 的錯誤訊息現在會附上配置大小與累計量。

**P1 還沒做的**
1. 非常駐（串流）權重、Q4 權重仍回傳 false；bias 權重每個 1024 欄切片要多 1.18 MB 的常駐 BO（只有第 0 列有內容），有很多帶 bias 的 Linear 時要改成更省的做法。
2. 列數不是 256 倍數時，超出有效列的資料是未定義的，在 attention、pooling 等跨列運算時要處理。
3. 精度驗證只做了隨機資料；要用真實模型的 Linear（bge-m3 的 FFN）量 cosine 與端到端結果。
4. DiT 的權重讀取與打包（`DitNpuLinear::Run`）還在 CPU。
5. P2：LayerNorm、GELU、殘差、embedding、attention 等 op 搬上 NPU，才能讓激活不回 host。

## 7. 重要的實測事實與經驗（避免重複踩坑）

**GEMM**
- NPU 的「權重進裝置」頻寬約 20 GB/s，與 kernel 寬度、column 數、DMA 通道數都無關（實測：1024×1024 約 127 µs、1024×4096 約 260 µs、1024×8192 約 492 µs；加寬 N、八個 column、第二條權重通道都試過，沒有變快）。解碼的下限是權重位元組數除以 20 GB/s。
- 加寬 N 的 kernel 會讓派發逾時，原因是 A 的重複填入占滿 shim 的 16 個 BD。用 stride-0 的重複維度一次填入可以解決（這個改動後來還原了，因為沒有好處，要用時再套）。
- 計算核心只有兩條輸入 DMA 通道。
- host 端 OpenMP 用預設 32 條（含超執行緒）比 16 條慢約 10 倍，要限制在 16 條內（`npu_host_threads.hpp`）。

**常駐核心與裝置逾時（重要）**
- IRON 的 Worker 預設 `while_true=True`，核心常駐、迴圈次數只在啟動讀一次。
- 兩個 xclbin 的硬體映像如果位元組相同（只差 uuid），驅動切換 context 時**不會重新載入核心**。如果兩個 kernel 的迴圈結構不同，下一次派發會卡滿 60 秒的 deadline，之後那個 context 永久壞掉。
- 修法：在核心程式碼裡埋一個與結構相關的編譯標記（`mha_d128.cc` 的 `MHA_BUILD_TAG`），讓映像不同。以後任何「常駐核心、迴圈次數由資料大小決定」的新 kernel 都要這樣做。
- 探針工具：`npu_flash_attention_test H:n ...`（引擎 session）與 `npu_flash_attention_test --bare H:n ...`（沒有 GEMM kernel 的乾淨 session），逾時會顯示成約 60000 ms。

**IRON 與 aiecc**
- 工具鏈在 `~/venv-npu`；`import aie` 要用那個 venv。編譯一個 kernel 約 3 到 5 分鐘。
- `MLIR_AIE_KERNEL_SOURCES` 要指到「含有 `aie_kernels/` 子目錄的目錄」；每個建置各用一棵 kernel 樹（`e15_flash_mha_d128.py`），不要在建置中途重建。
- `mm_bfp` 要求 M 是 16 的倍數；它的 C 輸出是 8×8 區塊排列，bf16 的 `K.mm` 是 4 列一組，兩者的搬移圖樣不同。
- 計算核心 L1 是 64 KB，mem tile 有緩衝與通道數上限，搬移圖樣的維度大小上限 1023（shim 的 BD 上限是 16 個同時有效）。
- `iron.operators.mha` 只支援 d=64 因果，`assets/flash_mha/` 有改造後的副本；要重匯出所有 bundle：`e16_flash_mha_export.py`。

**環境與流程**
- NPU 一次只能跑一個工作，跑之前確認沒有別人在用。`export LD_LIBRARY_PATH=/opt/rocm/lib`。
- 遠端操作用 `C:\Users\馮\.config\opencode\run_ssh.py`；長任務用 `screen -dmS`，輸出寫檔後輪詢（直接等會被 SSH 逾時切斷）。
- production（8741）不要動；測試一律在隔離的埠或直接跑測試執行檔。
- 提交規則：Conventional Commits 單一 type；`clang-format` 只動你改的行或 NPU 專屬檔（`npu_bge_runtime.cpp`、`npu_embgemma2_runtime.cpp` 不要整檔格式化，會產生很大的雜訊 diff）；改文件後跑 `python3 tools/ci/check-docs.py`。
- 我曾經在 `/home/dardeaw/` 寫了 `ab.sh` 與 `ab.log`，可能覆蓋了別人的同名檔（已刪除我的內容）。暫存腳本請寫在 `$env:TEMP`（本機）或遠端 `/home/dardeaw/`，用完就刪。

## 8. 工具與指令（都在 .55 的 `/home/dardeaw/git/gufo-final2`）

| 用途 | 指令 |
|---|---|
| GEMM 單獨量測 | `build/npu/npu_gemm_bench --shapes 3840x3840 --m 96,512 --check` |
| host attention 量測 | `build/npu/npu_attn_bench --n 1024,4096` |
| NPU flash attention 驗證 | `build/npu/npu_flash_attention_test` |
| 所有 NPU 模型測試 | `npu_zimage_dit_test npu_flux_dit_test npu_te_decode_test npu_thinker_decode_test npu_talker_decode_test npu_predictor_decode_test npu_tts_frame_test npu_quant_models_test npu_e2e_model_test npu_flux_block0_test npu_flux_replay_test npu_zimage_block0_test`，加 `ctest -R "npu_servable_contract\|npu_graph_\|http_server\|npu_sidecar"` |
| 重建 GEMM kernel | `~/venv-npu/bin/python src/core/compute/npu/assets/e10_quant_gemm.py --export-bundle <dir>`（輸出六個 xclbin 加 `manifest.json`，只把需要的檔案加進資料目錄，不要覆蓋舊的） |
| 重建 flash bundle | `~/venv-npu/bin/python src/core/compute/npu/assets/e16_flash_mha_export.py <dir> 24:4608 30:4608 8:1024` |

build 目錄是 `build/npu`（有 NPU 與 HIP 兩個選項，目前 HIP 是 ON，因為 gemma2 與 http 測試需要）。

## 9. 待使用者決定

1. 「全 NPU」的定義是否接受（CPU 只做 tokenizer、I/O、排程、DMA 設定）。
2. P1 的設計是否照第 6 節建議的順序（B 的原型加 E 的調查）。
3. 是否先部署目前已完成的部分到 production（建議：先實跑一次 1024×1024 生圖確認 NPU attention 正常）。
4. 之前留下的：`f0b268ce`（「style/docs」）commit 訊息要不要改寫；Inkling-2-Mini 是否在 production 重新載入；README 的 NPU 表格要不要加 Qwen3-Embedding 與 Reranker 兩列；README 三種語言的效能數字尚未更新。

## 10. 檔案索引

| 路徑 | 說明 |
|---|---|
| `src/core/compute/npu/npu_quant_gemm.{hpp,cpp}` | GEMM 引擎、統計、flash attention 入口 |
| `src/core/compute/npu/npu_flash_attention.{hpp,cpp}` | NPU flash attention runtime |
| `src/core/compute/npu/npu_host_attention.{hpp,cpp}`、`npu_host_threads.hpp` | 分塊 host attention、執行緒上限 |
| `src/core/compute/npu/npu_op_graph.*`、`npu_graph_models.*` | op graph（bge、Qwen3 embedding 與 reranker、gemma2） |
| `src/core/compute/npu/dit_npu_common.hpp`、`flux_dit_npu.cpp`、`zimage_dit_npu.cpp` | DiT 共用 attention 與 Linear |
| `src/core/compute/npu/qwen3_decoder_npu.hpp` | ASR、TTS、TE 共用的解碼器 |
| `src/core/compute/npu/assets/` | IRON kernel 產生器：`e10`（GEMM）、`e07`（舊 attention）、`e11 到 e16`（attention 實驗與 flash）、`flash_mha/`（改造後的 kernel 與設計） |
| `tools/bench/npu_gemm_bench.cpp`、`npu_attn_bench.cpp` | 量測工具 |
| `tests/core/npu_flash_attention_test.cpp` | flash 驗證與探針 |
| `docs/NPU_LANES.md`、`docs/NPU_ATTENTION_AND_H3.md` | 其他相關文件（GEMM 與 attention 的詳細實測） |
## P2 progress (engine base and bge-m3)

* OO base layer in `src/core/compute/npu/engine/`, see `docs/NPU_ENGINE_ARCHITECTURE.md`.
* `HRX_MEM_POOL_BYTES` is set to 16 GiB when the HRX session opens (unless already set).
* `NpuDeviceGemm::Run` takes an optional residual operand (same on-device sum as the bias): `C = A@W + bias + R`.
* `BgeM3Engine` runs end to end on the base (cos >= 0.996 vs host fp32). Linear is on the NPU; GELU, LayerNorm, attention,
  embed and pool are still host ops, listed in the placement report. GELU is the biggest host cost.
* Device GELU and LayerNorm (IRON kernels exported by `e19_nonlinear_export.py` into the kernel directory next to
  `add_bf16_262144`), embed and CLS pool as boundary ops. Only attention is still on the host.
* Device attention (d=64, device-layout DMA) closes the bge-m3 loop: `kNpuOnly` is accepted, 244 ops, none on the host,
  cos >= 0.990, about 310 ms (context switches). A kernel bug for lengths shorter than the padded length was fixed;
  the d=128 bundles must be rebuilt. See `docs/NPU_ENGINE_ARCHITECTURE.md`.
* Next: overlay xclbin or fused LayerNorm to remove the context switches, residual precision, mean pool, other models.

## 2026-12-04 progress (P2 on the engine base)

- bge-m3 and bge-reranker run all-NPU (`PlacementPolicy::kNpuOnly` accepted, 0 host ops): cos 0.995-0.997 / reranker
  score diff <= 0.0013. Details and the latency analysis: `docs/NPU_ENGINE_ARCHITECTURE.md`.
- New device kernels: LayerNorm with gamma and beta (custom, `assets/ln_affine/`), tanh, sigmoid, SiLU.
- Flash attention kernel bug (stale scale on fully padded key blocks) and the "length only read at program load"
  runtime bug are fixed; the d=128 bundles in `flash_mha/` were rebuilt (old ones kept in
  `flash_mha/old_pre_kernelfix_20261204/`). Z-Image and FLUX energy checksums are identical before and after
  (1045.3, 3936.0), so the earlier energy shift was not caused by these bugs.
- Not started: overlay xclbin (needs hand-merged MLIR, see the architecture doc), causal GQA attention, RMSNorm,
  RoPE, SwiGLU, mean pooling, KV-cache decode, conv (VAE), ASR/TTS front ends, device sampling (P3 to P6).
- Production (8741) is unchanged.


* 2026-12-04 (later): `assets/e24_rmsnorm_mul_export.py` builds the vendor weighted RMSNorm (rows of 1024, eps 1e-6; cos 0.999997, 107 us per 256x1024 block) and elementwise mul (SwiGLU gate; 97 us). Both xclbins are in the kernel directory. Not wired into `NpuDeviceGemm` or the op library yet; that is the next step for the Qwen3 decoder family (then RoPE, causal GQA attention).

* Performance problems are collected in `docs/NPU_PERF_BACKLOG.md` and solved together at the end (user decision 2026-12-04). `assets/e25_rope_export.py` builds RoPE (hd 128 and 64) per 256x1024 block, max error 0.029.

* Causal grouped-query attention at d=128 (Qwen3 decoders): `FLASH_CAUSAL=1` builds `mha_d128.cc` with the lower-triangular diagonal (a skipped block also resets the rescale slot); bundles `flash_devc_d128_h<H>_k<KV>_p<pad>` (device layout, H 16 and 32, KV 8, pad 512 to 2048) and `flash_c128_h<H>_p<pad>` (host layout). `NpuDeviceFlash(..., causal, kv_heads)` and the attention op (`causal`, `kv_heads` attrs, head_dim 128) use them; `npu_device_flash_causal_test` cos >= 0.9995 vs host fp32. Fixed on the way: the device-layout K/V tile offsets used the Q matrix width as chunk stride (wrong whenever K/V have fewer heads), and padded Q rows are now zeroed before a run. Not done: decode with a KV cache (query shorter than keys needs a diagonal offset).

* 2026-12-04 (Qwen3 encoders on the engine base): `Qwen3EmbeddingEngine` (engine/qwen3_embedding_engine.*) runs Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B (Q8_0 GGUF) with every op on the NPU: RMSNorm, per-head QK-norm (`rms_norm_bf16_hd128`, rows of 128), RoPE, causal GQA flash attention, SwiGLU, last-row pool. The reranker ends in a head Linear whose row 0 is tok[yes] - tok[no] plus a device sigmoid, so element 0 of the pooled row is P(yes). Accuracy: embedding cos >= 0.9916 vs host fp32 (the vector is L2-normalized by the caller), reranker max |score diff| 0.0027 with the ranking kept; latency about 465 ms per embedding and about 1.6 s per rerank pair (about 90 tokens; the figure includes the host reference run) which is in the perf backlog. Geometry limit: hidden 1024, head_dim 128, kv_heads 8 (the 0.6B models); 4B (hidden 2560) needs RMSNorm for widths other than 1024. The device matrix pool is now keyed by the padded row count (a pool per exact length ran the device out of buffers after a few requests). Tests: `npu_engine_qwen3_embedding_test`, `npu_engine_qwen3_reranker_test`.

* 2026-12-04 (KV-cache decode): `Qwen3EmbeddingEngine::EnableDecoder` + `Step(ids, pos0)` run a Qwen3 decoder with a device-resident KV cache: `NpuCachedAttentionOp` (attention attr `max_context`) stores the new K/V rows in per-layer cache matrices (raw bf16 row copies, `NpuDeviceGemm::CopyRows`), prefill (pos0 = 0) uses the causal kernel and a decode step (one token) uses the bidirectional GQA kernel over the cache with the query padded to the kernel block (Q rows other than row 0 are zero, so a decode step costs a full attention pass: perf backlog). `OpRunContext.pos0` carries the position (RoPE uses it). The LM head is a Linear over the (tied) token table padded to a multiple of 256; logits come back to the host. Test `npu_engine_qwen3_decode_test`: logits cos >= 0.9994 between a cached decode step and a fresh prefill of the same sequence (8 layers). Finding: the device allows about 700 MiB of buffers per process; the 28 layers of the 0.6B model alone take most of it, so the full 0.6B decoder with the LM head does not load and anything above 0.6B needs weight streaming (not built). Also fixed: `NpuEngine::Open` read the program after `Close()` cleared it when an op failed to prepare (segfault).

* 2026-12-04 (device sampling): a custom AIE2P kernel (`assets/argmax/argmax.cc`, design `argmax_design.py`, export `e26_argmax_export.py`) scans row 0 of a device matrix on one core (scalar loop, state in the output buffer) and returns the index of the first maximum; `ARGMAX_LAYOUT=device` makes its shim DMA read the first 1024 elements of every 256x1024 block, so it reads the LM-head output in place (`argmax_dev_bf16_152576`; also `argmax_bf16_152064` for a plain vector). Checked against numpy on random logits, ties, first and last element. `NpuDeviceGemm::ArgMax`, `kArgmax` op, `Qwen3EmbeddingEngine::StepToken` (greedy token chosen on the device; the padded vocabulary entries get a -30000 bias so they never win). About 5 ms per call (scalar scan): backlog item 15.

* 2026-12-04 (mean pooling): custom column-sum kernel (`assets/colsum/colsum.cc`, `colsum_design.py`, `e27_colsum_export.py`) streams 256 to 2048 rows of a 1024-wide device matrix through one core, fp32 accumulation with the 1/n scale applied per row, bf16 result (`colsum_c1|2|4|8_bf16`; cos 0.999998; 0.5 to 1.3 ms). `NpuDeviceGemm::MeanRows` clears the pad rows (the finished activation is no longer needed) and runs it; `kPool` mode 1 now has a device implementation, so mean-pooled encoders (e.g. embeddinggemma) can be NPU-only. Limits: hidden exactly 1024, at most 2048 rows. The 1/n scale is a bf16 value (a 0.4% scale error at worst, irrelevant before an L2 normalization).

### 跨切片 RMSNorm（2026-12-04）
- `assets/rms_xslice/rms_xslice_design.py` + `assets/e28_rms_xslice_export.py`：shim DMA 將一個 256 列 chunk 內每列跨 S 個 1024 切片 gather 成 S*1024 的 tile，沿用 vendor `rms_norm` + `eltwise_mul`，統計量涵蓋全寬。核名 `rms_norm_x{2,3,4}_bf16`（寬度 2048/3072/4096），每 chunk 一次派發。
- `NpuDeviceGemm::RmsNorm(width>1024)` → `RmsNormWide`；`MakeRmsWeight(count<=4096)`。測試 cos 0.999995（2048）/ 0.999994（3072）。
- 限制：寬度須為 1024 整數倍；hidden 2560（Qwen3-4B）需補零寬度或另做 2560 設計。

### 權重串流（2026-12-04）
- `HrxNpuRuntime::SetWeightBudget` / 環境變數 `MBUFO_NPU_WEIGHT_BUDGET_MIB`：Linear 權重只留在主機（`PackMatrixNK(make_bo_resident=false)`），首次使用才 `NpuQuantGemmEngine::UploadBlocks`，超出預算時 LRU 丟棄（`DropBlocks`）。0 = 舊行為（全常駐）。
- 驗證：Qwen3-Embedding-0.6B 全 28 層 + LM head 解碼（預算 300 MiB，`MBUFO_DECODE_LAYERS=0`）全 NPU 通過，logits cos ≥ 0.9938（對全序列 prefill），約 620 ms/token（每步重傳權重，預算遠小於模型）。
- 待辦：Q4 裝置路徑（`NpuDeviceGemm::Run` 目前僅 Q8；Q4 只有 M=64 核，缺 m128/m256/sum 變體）、串流預取（以 DMA 與運算重疊）、更大預算/層級預取以降 620 ms/token。已列入 NPU_PERF_BACKLOG。

## 5.5 P0 裝置歸屬盤點（2026-12-04，來自程式碼閱讀，未做執行期量測）

| 模型／元件 | 現在由誰算 | 證據 | 對 P5 的意義 |
|---|---|---|---|
| Qwen3-ASR 音訊前端（STFT、128 bin Slaney mel、log 縮放） | CPU | `src/models/qwen3_asr/audio.cpp` | 前端要在 NPU 做就得新做 FFT/mel 核（XL 的一部分）；先留 CPU 屬 I/O 前處理，可接受 |
| Qwen3-ASR 音訊編碼器（conv、attention、Linear）與文字解碼器 | GPU（HIP + hipBLAS） | `qwen3_asr/hip/*`；`qwen3_asr/npu/router.hpp` 只有 25 行的接縫 | conv 要新核；64 維雙向 attention 已有（接整合即可）；文字解碼器可走 Qwen3 解碼引擎（已驗證） |
| Qwen3-TTS talker、codec、聲碼器、speaker encoder | GPU（HIP） | `qwen3_tts/hip/*`；`qwen3_tts/npu/router.hpp` 25 行 | talker 與 Qwen3 解碼同型；codec/聲碼器為卷積，缺核 |
| Z-Image / FLUX 文字編碼器與 DiT | NPU（舊路徑：每次呼叫從磁碟讀權重重新打包） | `zimage_dit_npu.cpp`、`flux_dit_npu.cpp`、`npu_quant_models.cpp` | 這是 backlog 的「DiT 權重重複讀取」；Qwen3-4B 文字編碼器要等 Q4 與串流 |
| Z-Image / FLUX VAE | 實質不在 NPU：`npu_quant_models.cpp` 只是試跑（conv_in 取中心 tap 在主機算、mid-block attention 的 Linear 走 NPU），完整 VAE 解碼在 GPU 路徑 | `npu_quant_models.cpp:1505` 附近、`image_npu/router.hpp`（註明 DiT 仍在 GPU，等 P4/P5） | VAE 卷積是真工作量（XL），尚未評估 IRON 卷積核 |
| D3、Whisper | 不在本行程：由 flm（FastFlowLM）sidecar 以 `D3-*-NPU2` 等現成 NPU 權重提供 | `d3_decide/d3_config.hpp`、`cli/serve/npu_sidecar_*`、`npu_lane.hpp` | 已經是 NPU，但不是我們的核；是否要換成自家引擎屬決策，不列入 P5 必做 |
| H3 | GPU（`src/models/minimax_h3/`） | 目錄內容 | 照舊，P6 |

結論：ASR/TTS 的算力都在 GPU，要全 NPU 得補 conv、STFT/mel 與（TTS 的）聲碼器核，這是 P5 最大的工作量；D3/Whisper 已經由 sidecar 在 NPU 上，可不動。

### Q4 裝置路徑與權重單一緩衝（2026-12-04）
- **Q4 核**：`e10_quant_gemm.py::build_gemm_q4` 加上 `m_blocks`（64/128/256 列）與 `pitch4/sum/sum_pitch4` 變體，`e29_q4_variants_export.py` 匯出 `q4_1024x1024[_m128|_m256][_pitch4|_sum|_sum_pitch4]`（12 組）。gemm cos 0.9969（4-bit 量化誤差，對 fp32），sum 0.99998。q4nx 單位矩陣選擇器 0/1 近乎精確（0.9998）。
- `NpuDeviceGemm`：`Family` 加 `mode`（Q8/Q4 各三個列數家族），`Run` 接受 Q4 權重，bias/residual/多層加總走各自模式的 sum 路徑（`selector_q4_`、`eye_w_q4_`）。測試（`npu_device_gemm_test`）六種形狀含 K=14336 兩層加總，cos ≥ 0.9988。
- Linear op：環境變數 `MBUFO_NPU_WEIGHT_Q4=1`（`HrxNpuRuntime::SetQ4Weights`）以 q4nx 打包，Q4 不做 bfp16 預捨入。
- **BO 上限更正**：上限是「緩衝數量約 1017 個」，不是約 700 MiB（`allocated_bytes` 是累計值，不是現值）。權重改為每個矩陣一個 `arena` 緩衝，區塊用 `hrx::bo` 子視圖（`QuantWeightBlock::view`、`device()`）。結果：Qwen3-0.6B 完整 28 層加 LM head 在**無預算、全常駐**下可載入並解碼（Q8 與 Q4 皆 ~500 ms/token，cos ≥ 0.9938 / 0.9950）。串流（LRU）仍保留給放不下的大模型。
- 全部 27 個 `npu` ctest 通過。Q4 只省位元組（主機/裝置記憶體減半），延遲沒變：目前瓶頸是派發/切換（backlog 第 16 項）。

### 裝置端 top-k 取樣（2026-12-04）
- `assets/topk/topk.cc`、`topk_design.py`、`e30_topk_export.py`（`TOPK_LAYOUT=device`）：單核、掃整個詞表一遍，維護 64 個由大到小的 (索引, 值)，同值保留較小索引；核 `topk64_dev_bf16_152576`，約 5.6 ms（與 argmax 同級），對 numpy 逐項一致（含並列、首尾元素）。
- `NpuDeviceGemm::TopK/HasTopK`；argmax op 加屬性 `k`（>0 時輸出 64 索引 + 64 值）；`Qwen3EmbeddingEngine::EnableTopK()` + `StepSample(ids, pos0, SampleParams{temperature, top_k<=64, top_p, uniform})`。O(詞表) 的掃描在 NPU，64 個候選上的溫度/top-p/抽樣由呼叫端做（排程步驟，微秒級）。
- 測試（`qwen-decode`）：溫度 0 的抽樣 = 貪婪 token；高溫抽樣落在主機 top-40 內。
- 限制：只有 K=64 一種、詞表 152576 一種形狀；機率（softmax 值）與重複懲罰仍在呼叫端。

### Z-Image DiT 對 torch fp32 的整模型回歸（2026-12-04）
- 先前「整步 energy 1838.9 → ~1045」沒有任何整模型參考可比。現在有：`assets/z_image_torch_ref.py`（系統 python3 的 diffusers `ZImageTransformer2DModel`，fp32、CPU，約 20 s/前向），輸入與 NPU 完全相同（同一 z0、同一份 TE tap34、同一 sigma），比較 velocity。
- 8×8 閘門（96 token，主機 attention）：σ=1 cos 0.9952（範數 −4%）、σ=0.5 cos 0.9997、σ=0.125 cos 0.9979。**energy 變化是數值雜訊，不是邏輯錯誤**（每一步 cos ≥ 0.995）。
- **1024×1024（Si=4096，`NPU_SI=4096`）：flash attention 路徑 cos 0.961（範數 −11%，逐 token 最差 −0.77）；強制主機 attention（`NPU_DIT_HOST_ATTN=1`）cos 0.977（範數 −9%，中位數 0.991，逐 token 相對誤差中位 16%，邊緣列/欄較高）。** 結論：flash 在 4128 token 額外損失約 0.016 cos；其餘約 0.023 不是 attention（Q8 權重/bf16 激活在長序列的累積、或其他仍在主機的運算），**尚未查清，是下一個要追的點**。1024² 一步約 13 s NPU + 8 s 主機。
- **修了一個真 bug**：`ZImageDitNpu::BuildRopeTables` 把影像位置格寫死寬 8（`t/8`、`t%8`），只有 8×8 正確；1024²（64×64 patch）的 RoPE 位置全錯。改為依 sqrt(Si) 的方形格（非方形仍用 8）。8×8 結果不變（energy 124.2 相同）。
- 還沒做：adaLN 的裝置端調變（目前 modulation 的 Linear 走 `DitNpuLinear`，norm/調變/gate 在主機）、DiT 權重每次呼叫重讀重打包（backlog 第 5 項）、VAE 卷積。

* 2026-12-04 (Z-Image DiT residual error, per-layer): `NPU_DUMP_LAYERS=<prefix>` dumps every block output (`DumpRows` in `zimage_dit_npu.cpp`), compared with diffusers fp32 via `assets/z_image_torch_ref.py`. Root cause of the non-attention error: `EncodeBfp16Block8` floors the 7-bit mantissa (a -0.5 LSB bias on every weight); the engine path hides it by pre-rounding with `RoundBfp16Ebs8NK`, the DiT path (`DitNpuLinear`) did not. `DitNpuLinear` now pre-rounds too (`NPU_DIT_FLOOR=1` restores the old behaviour). Result: 8x8 v cos 0.99936; 1024x1024 cos 0.979 with flash attention, 0.989 with host attention. Remaining: flash attention costs ~0.010 cos at 4096 tokens (online-softmax bf16/rescale suspected, not analysed yet); late-layer amplification is inherent. Do not change the encoder itself: rounding inside it regressed `npu_engine_bge_reranker_test` (score diff 0.0013 -> 0.069) because the old encoder maps -0.0 to -1 LSB, which the engine path has come to depend on (backlog: understand why, then fix both together).

* 2026-12-04 (verification of 8606b767, 1024x1024, sigma 1.0, flash vs host attention): cos 0.9827 with flash, 0.9919 with host attention (before: 0.961 / 0.977), norm ratio 1.020 / 1.032; per-token cos p5 0.972 / 0.988, but the flash run has outlier tokens (min -0.358, host attention min -0.0007). The ~0.009 flash loss is bf16 state in the kernel: `mha_d128.cc` keeps m, l, the rescale factor and the O accumulator in bf16 and rescales O in bf16 on each of the 64 key blocks, plus an approximate exp2. A numpy model of that recurrence (bf16 state, 64-wide key blocks, 4096 keys) loses only ~2e-4 cos per attention op, so the whole-model loss is that rounding amplified over 30+ layers, not a rescale bug. Accepted for now; the outlier tokens are listed in the backlog (fp32 O accumulator would be the fix if they matter).
