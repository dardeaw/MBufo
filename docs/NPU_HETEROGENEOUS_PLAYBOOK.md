# NPU 異構優化武功秘笈（XDNA2 + Zen 5 / Krackan Playbook）

> 適用於 AMD Strix Halo（Linux Zen 5 + XDNA2 8-col）與 Krackan（Windows + XDNA2）。所有招式皆已在 MBufo 實戰驗證並抽成共用標頭，未來新增模型或移植新硬體請優先照本指南處理。新增／移植 NPU 引擎與對標 GPU 契約清單請見 [NEW_NPU_ENGINE_GUIDE.md](NEW_NPU_ENGINE_GUIDE.md)。

## 1. Phase 5 異構切分黃金法則（實測定案）

| 工作負載 | 歸屬 | 依據 / 實測結論 |
| --- | --- | --- |
| `M > 1` Prefill / Encoder GEMM | **NPU** | 算力密集（Qwen3.5、VL、ASR、Whisper、BGE、EmbGemma2、Reranker） |
| 已有 `fused_layer/*.xclbin` 的 `M=1` Decode | **NPU** | 整層 fuse 單一/少次 dispatch（Qwen3.5-2B/4B、Qwen3-VL-2B） |
| **大詞表 LM Head (`vocab >= 50k`)** | **CPU (`HostLmHead` Q8 / Q4 VNNI)** | Strix Halo `qwen3.5-2b-npu` CPU Q8 **`35.85`** 贏 `NpuLmHeadOp` `29.71` (`+6.1 tok/s`)、Q4 **`39.73 tok/s`**；並消除 `4B` req-2 `ERT_CMD_CHAIN` 失敗 |
| **DiT VAE Decode 卷積** | **NPU（`WindowConv2d`，一列算多個像素）；GroupNorm／注意力留 CPU** | Krackan 實測 `512×512`：`5.70 s` → **`2.10 s`**。Strix Halo 先前量的是舊的一列一像素做法（CPU 快 1.9x），新做法尚未在 Strix Halo 重測 |
| **小形狀 CPU Decoder (e.g. Whisper 4L)** | **CPU (`HostQ8Mat` VNNI)** | 頻寬減半 + `dpbusd`，decode `105 → 80–85 ms` |
| **Norm / Residual / RoPE / GELU / BF16 pack** | **CPU (`PoolFor` + AVX-512)** | `npu_host_bf16.hpp` + `RmsNormRowAvx512`；消除 `HostPool` vs `libgomp` 競爭 |
| **大型 GGUF Chat LLM** | **GPU (HIP)** | 獨立 GPU 引擎軌道 |

## 2. 九大已驗證優化招式

### 招式 1：共用 `npu_host_bf16.hpp`（AVX-512 BF16 pack / unpack / accumulate）
- **位置**：`src/core/compute/npu/npu_host_bf16.hpp`
- **原理**：使用 `_mm512_cvtne2ps_pbh`（一次轉 32 floats）與 `_mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16)`，並以 `tail-only memset` 略過無 padding 區塊的整塊清零。
- **已接入**：`npu_flash_attention.cpp`、`npu_quant_gemm.cpp`、`npu_bge_runtime.cpp`、`npu_embgemma2_runtime.cpp`、`npu_device_gemm.cpp`。
- **實測收益**：Whisper `FlashAttention` `pack 37.7 → 9.6 ms`（**3.93x**）、`unpack 19.0 → 6.5 ms`（**2.92x**）；`qwen3.5-4b` PP `619 → 597 ms`、`2b` `251 → 244 ms`。

### 招式 1.5：文字編碼器共用批次流程（`NpuTextEncoder`）
- **位置**：`npu_text_encoder.hpp/.cpp`；五個 embedding／reranker 都繼承它，模型只填圖與參數。
- **原理**：派工有固定成本。整個請求疊成一批（上限 1,024 列）、共同前綴只算一次、讀同一份輸入的 Linear 併成一次派工（`Gemm(..., outs)`）；CPU 端注意力用打包過的 key（`npu_host_attention.cpp`）。
- **實測收益（Krackan，10 篇短文）**：Qwen3-Reranker `1,273 → 196 ms`、bge-reranker `521 → 155 ms`、bge-m3 `351 → 133 ms`、Qwen3-Embedding `527 → 175 ms`、EmbeddingGemma 2 `624 → 246 ms`。

- **跨請求合批**：`NpuBatchJob`／`NpuTextBatchModel::Submit`，等待中的請求併成一批；送出工作時不可握鎖，否則請求永遠碰不到面。
- **試過、不採用**：兩批交錯（一批用 NPU 時另一批算 CPU 注意力）。bge-m3 與 Qwen3-Embedding 的吞吐量只有 0.91–1.08 倍，兩邊搶的是同一條記憶體頻寬。

- **試過、不採用**：矩陣不滿 256 列的零頭交給 CPU（直接讀 NPU 的 Q8 權重，和 NPU 同步算）。1056 列快 5%，1088 列反而慢 10–15%：NPU 滿載時 CPU 同樣的工作會慢一倍以上。
- **試過、不採用**：DiT 的 Q、K、V 合併成一次矩陣乘法。圖片逐位元相同，但整體只快約 3%，而且每個使用者都要重轉權重快取。
- **DiT 的現況（Z-Image 512×512）**：約 75% 時間是 NPU 矩陣，15% 是 NPU 注意力。256 列的核心每塊約 79 µs，其中約 67 µs 是純運算；換算記憶體流量約 17 GB/s，瓶頸是 NPU 算力，不是帶寬。

### 招式 1.6：視覺塔共用圖執行器（`PaddleGraphRunner`）
- **位置**：`engine/npu_paddle_graph.hpp/.cpp`；InternVL、Qwen3-VL、Qwen3.5、GOT-OCR2、SigLIP 都走這裡。
- **原理**：執行器常駐、權重留在磁碟；讀同一份輸入的 Linear（Q、K、V 與偏置）併成一個 Q8 矩陣並存成快取；注意力一律用 `HostAttention`（含 SAM 的格狀位置偏置）。
- **實測收益（Krackan，單張圖）**：InternVL `2,007 → 552 ms`、Qwen3-VL `1,942 → 416 ms`、Qwen3.5 `1,547 → 373 ms`、GOT-OCR2 `6,884 → 1,213 ms`、SigLIP-base `125 → 32 ms`、so400m `2,229 → 632 ms`。

### 招式 1.7：生成合批（`DecodeStepBatch` + `VlmLanguageModel::Step`）
- **原理**：單 token 的矩陣受記憶體頻寬限制。CPU 讀一趟 int8 權重可同時算 4 列，時間約為一列的 1.2 倍；8 列就變成運算受限，不比 2×4 快，所以上限是 4。
- **融合核心的模型也合批**：NPU 融合層一次只能算一列。兩人以上時改走 CPU int8，2 人約打平，4 人合計快一倍；只剩一人時自動換回融合層。CPU 多一份 int8 權重（約 1.5 GB），記憶體不足就改用 NPU 矩陣。
- **數值**：沒有融合層的模型，合批與單獨執行逐字相同；有融合層的模型，合批用 int8 而不是 bfp16，措辭可能不同，讀出的文字相同。

### 招式 2：`HostLmHeadQ4`（`G=64`, BF16 scale, AVX-512 VNNI `dpbusd`）
- **位置**：`src/core/compute/npu/npu_host_lm_head.hpp`（以 `MBUFO_NPU_Q4_HEAD=1` 啟用）
- **原理**：將每組 64 權重打包成 32 bytes（低 nibble = `w[0..31]+8`，高 nibble = `w[32..63]+8`），以 `_mm256_srli_epi16` + `_mm512_inserti64x4` 一拍展開為 64 個 u8，搭配 int8 啟動值直接跑 `_mm512_dpbusd_epi32`，以 `xsum8[g] * scale[g]` 消除 zero-point。
- **實測收益**：
  - Zen 5 microbench（`248,320 × 2,560`, 16T）：**`2.61 ms`（`129.4 GB/s`, `cos=0.994041`）**（vs Q8 VNNI `5.43 ms`、`fp32cvt_4acc` `6.09 ms`）。
  - `qwen3.5-4b-npu`：head `5.60 → 3.05 ms/tok`（**1.84x**），TRUE decode **`17.39 tok/s`**（**打敗 FLM v1.0.16 `17.24`**）。
  - `qwen3.5-2b-npu`：head `4.48 → 2.42 ms/tok`（**1.85x**），TRUE decode **`39.73 tok/s`**（**贏 FLM `28.36` +40.1%**）。
  - `qwen3.5-4b-opus-distilled-npu`：TRUE decode **`17.42 tok/s`**（PP `595 ms`）。
- **GCC 注意**：內層 `PoolFor` lambda 不繼承外層 `__attribute__((target(...)))`，必須將 SIMD 迴圈拆成獨立 `static` helper 函式。

### 招式 3：共用 `HostQ8Mat` + `HostLmHead::Argmax(x, limit)`
- **位置**：`src/core/compute/npu/npu_host_lm_head.hpp`
- **用法**：將小型 CPU decode 層從 `Bf16Mat`（2B/elem）換成 `HostQ8Mat`（1B/elem + VNNI `dpbusd`），並在只需貪婪解碼且尾端 vocab 需屏蔽時呼叫 `Argmax(x, limit)`（如 Whisper `limit=50258`）。
- **實測收益**：Whisper 4L decode `105 → 80–85 ms`（逐字稿完全一致）。

### 招式 4：原生 `head_dim` FlashAttention（消除 padding）
- **位置**：`src/core/compute/npu/assets/e16_flash_mha_export.py`（已修硬編 `128` 檔名 bug）、`npu_flash_attention.hpp/.cpp`（支援 `head_dim` 參數）、`npu_quant_gemm.hpp/.cpp`（`FlashAttentionD64`）。
- **指令**：`FLASH_D=64 ~/venv-npu/bin/python e16_flash_mha_export.py <out_dir> 20:1536`（匯出前必清 `build/aie2p`！）。
- **實測收益**：Whisper `attention` **`392 ms` (`d=128`) → `217–218 ms` (`d=64` + BF16 SIMD)**（**1.80x**，`prep/post` 歸零）；Windows Krackan 同步 `flash_d64_h20_p1536` 後 `serve whisper` direct warm 由 `3,560 ms` 降至 **`2,498 ms`**（`attn 254 ms`, `prep/post 0`）。

### 招式 5：融合 `Q/K/V` GEMM + 零拷貝 `src_row_stride`
- **位置**：`npu_whisper_encoder.hpp` + `NpuFlashAttention::Run(..., src_row_stride)`。
- **原理**：將 `Q/K/V` 併成單一 `[3*D, D]` `QuantWeightMatrix`，省去 64 次 dispatch 與 `h` 重 pack，並直接以 `src_row_stride = 3 * kD` 餵給 `FlashAttentionD64`，省去 736 MB split memcpy。
- **實測收益**：Whisper `encoder` `1,216 → 982 ms`（`gemm 906 → 717 ms`）。

### 招式 6：融合 `ResidLayerNorm`（float）+ 全域統一 `PoolFor`
- 禁止在同一條管線混用 `#pragma omp`（`libgomp`）與 `PoolFor`（`HostPool`），否則會產生嚴重 spin-wait 競爭；Windows `windows-hip` 更因無 OpenMP 會靜默退化成 **1T**！
- **實測收益**：Windows Whisper `4,519 → 3,560 ms`、Qwen3-ASR `11,092 → 6,575 ms`；Strix Halo Qwen3.5 `in-norm 20–33 → 2–3 ms`、`resid+post-norm 30–42 → 3–5 ms`。

### 招式 7：Windows `fused_layer/*.xclbin` 6-BO 同步
- **關鍵修正**：`npu_decode_layer.hpp` / `npu_lm_head.hpp` 預設路徑統一為 `C:/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm`（與 `npu_quant_gemm.cpp` 一致），並持久化 User 環境變數 `MBUFO_NPU_KERNELS_DIR`。
- **實測收益**（`MBUFO_NPU_REQUIRE_FUSED=1`，64 檔 `9.45 MiB`）：Windows Krackan `qwen3.5-2b-npu` **`9.69 s`**（req1 decode **`18.5 tok/s`**，原 200 tok `90.4 s`）、`qwen3.5-4b-npu` **`21.14 s`**（原 `~91–97 s`）。

### 招式 8：Strix Halo 硬體 Watchdog 持久化正確寫法
- `/etc/systemd/system.conf.d/watchdog.conf` 必須寫 **`RuntimeWatchdogSec=60s`** / **`RebootWatchdogSec=10min`**（**不是** `USec`！`USec` 只是 `systemctl show` 顯示名稱，寫進去會被 systemd 直接忽略！）。
- 搭配 `/etc/sysctl.d/99-mbufo-watchdog.conf`：`kernel.panic=10`、`softlockup_panic=1`、`hardlockup_panic=1`、`hung_task_panic=1`。
- 執行 `sudo systemctl daemon-reexec` 後用 `systemctl show --property=RuntimeWatchdogUSec` 確認為 `1min`、`journalctl` 顯示 `SP5100 TCO timer`。

### 招式 9：踩雷警示（不要重踩！）
1. **IRON kernel cache 污染**：編譯每個 geometry 前必清 `rm -rf build/aie2p ~/build/aie2p build/Qwen3_FusedDecode_* build/Qwen3_Gdn_*`。
2. **Q4NX 在 compute-bound `M=1500` block GEMM 不會變快**：Whisper encoder 實測 `MBUFO_WHISPER_ENC_Q4=1`（`852 ms`）與 Q8（`841 ms`）同速。
3. **`MBUFO_NPU_Q4_HEAD=1` 維持 opt-in 快模式（Q8 預設）**：Windows 256-token 實測 Q8 vs FP32、Q4 vs FP32、Q4 vs Q8 皆在用詞同義處出現分歧（token-for-token greedy parity = `False`），但 2B/4B 圖表讀值皆 100% PASS（2B `22.1 s` vs Q8 `23.6 s`、4B `53.1 s` vs Q8 `55.4 s`）。決策：預設保留 Q8（logit cosine 較高），要贏 FLM v1.0.16 速度開 `MBUFO_NPU_Q4_HEAD=1`。
4. **`gdn_1d` (`1-dispatch`) 真因已查明，維持關閉**：Strix Halo 補上 `wait=True` 重編後（`2b` `txn_append_sync 400→404`, `4b` `576→580`），`MBUFO_1D_DBG=1` 證實 **`L0..L22` 全部 `gdn_1d` 層皆通過**；先前死鎖其實在 **`L3` `qwen35_{2b,4b}_hybrid_attn`**（`TXN OP ID 0x1aa` / `0x2ca` 輪詢 `col=7, row=0, reg=0x1d22c` SHIM DMA MM2S ch1，由 `gdn_1d.xclbin` 切回 `hybrid.xclbin` 觸發）。加 `MBUFO_NPU_NO_HYBRID=1` 後 `2B/4B` 皆 100% PASS，但因失去 `hybrid.xclbin` 零切換優勢，實測反而較慢（`2B` warm `12.67` vs `8.10 s`、慢 56%；`4B` `17.15` vs `12.30 s`、慢 39%）。結論：**維持 `hybrid.xclbin` 2-dispatch 預設，關閉 `MBUFO_NPU_GDN_1DISP`**；未來若要讓 `1DISP` 勝出，需將 `gdn_1d` 合進 `hybrid.xclbin`。
5. **非 fused 模型不可開 `defer_win`（已修）**：`qwen3_decoder_npu.hpp` 已將 `defer_win` 收斂為 `all_fused`（修正 LFM3/InternVL/GOT-OCR2 讀到過期 BO 的非 UTF-8 亂碼），並補上 `attn_min_k == 0` 保護 LFM3 sliding-window 解碼。
6. **`amdxdna` PM resume Oops 風險**：Strix Halo 長時間頻繁 load/eject 後曾出現 `aie2_hwctx_resume_cb` Oops（`-12 ENOMEM`），避免在未重開機的情況下強行接手已卡死的 NPU 行程；且重開機前務必確認背景 `rsync`/任務已結束。
7. **單一 port 測試腳本防殘留**：背景 `env ... mbufo &` 用 `kill -9 $!` 可能殺不到子行程；ABBA 測速一律用獨立 port + `pkill -9 -f <port>`。
