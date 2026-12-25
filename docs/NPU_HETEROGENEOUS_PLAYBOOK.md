# NPU 異構優化指南（XDNA2 + CPU）

適用 Strix Halo 與 Krackan。新增或移植引擎的步驟見 [NEW_NPU_ENGINE_GUIDE.md](NEW_NPU_ENGINE_GUIDE.md)。

## 1. 分工

| 工作 | 放哪裡 |
| --- | --- |
| 多列的大矩陣（prefill、encoder、DiT） | NPU |
| 單列 decode，機器超過 16 執行緒 | CPU int8（`HostQ8Rows`），沒有融合層核心的模型一律如此 |
| 單列 decode，機器 16 執行緒以下 | NPU 融合層（`fused_layer/*.xclbin`） |
| 大詞表 LM head | CPU（`HostLmHead`，VNNI） |
| VAE 卷積 | NPU（`WindowConv2d`）；GroupNorm、注意力留 CPU |
| Norm、殘差、RoPE、GELU、BF16 打包 | CPU（`PoolFor` + AVX-512） |
| GGUF 對話模型 | GPU |

## 2. 共用零件

| 零件 | 位置 | 用途 |
| --- | --- | --- |
| BF16 打包 | `npu_host_bf16.hpp` | AVX-512 pack、unpack、accumulate |
| 文字編碼器 | `npu_text_encoder.hpp` | embedding、reranker 的共用批次流程；共同前綴只算一次 |
| 跨請求合批 | `NpuBatchJob`、`NpuTextBatchModel::Submit` | 等待中的請求併成一批；送出工作時不可握鎖 |
| 視覺塔 | `engine/npu_paddle_graph.hpp` | 讀同一份輸入的 Q、K、V 併成一個矩陣 |
| 語言模型 | `qwen3_decoder_npu.hpp` | VLM、ASR、TTS 與生圖文字編碼器共用 |
| 生成合批 | `DecodeStepBatch`、`VlmLanguageModel::Step` | 一趟權重最多算 4 列 |
| CPU int8 矩陣 | `npu_host_q8_rows.hpp` | 少量列走 VNNI，多列走 BF16 |
| 注意力 | `npu_flash_attention.hpp`、`npu_host_attention.cpp` | NPU 長序列、CPU 短序列 |

## 3. 規則

1. 平行迴圈一律用 `PoolFor`，不要在同一條管線混用 `#pragma omp`。
2. `PoolFor` 的 lambda 不繼承外層的 `__attribute__((target(...)))`，SIMD 迴圈要拆成獨立的 `static` 函式。
3. 注意力核心的 `head_dim` 要與模型一致，避免補零。
4. 編譯每種幾何前先清 `build/aie2p` 與 `build/Qwen3_*`，否則會用到舊的核心。
5. `defer_win` 只給整層都有融合核心的模型用。
6. Windows 每次送出最多 6 個 buffer object。
7. 比速度時兩邊交替跑，並同時核對輸出。
