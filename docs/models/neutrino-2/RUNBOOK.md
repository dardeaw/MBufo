# Neutrino-2 驗證 Runbook（等 .55 的 A0–A2 完成後執行）

開發在 staging 進行（不在 .55 動手，避免與 A0–A2 撞樹）。以下步驟
待 `.55` 空出且允許使用時，一次跑完：

1. 同步 staging 變更到 `.55` repo（只動 neutrino 相關檔）：
   - `tools/convert/neutrino2_to_gguf.py`、`tools/convert/LICENSE-neutrino2-vulkan`
   - `src/core/quant/trellis_codec.hpp`、`src/core/compute/gemm/trellis_moe.hip`、`src/core/compute/gemm/gemm.hpp`
   - `src/models/inkling/{config,weights,engine}.{hpp,cpp}`
   - `CMakeLists.txt`（trellis_moe.hip 兩行）、`model_mapping.json`（neutrino-2 一筆）
   - `docs/models/neutrino-2/`
2. 建置：`cmake --build build/linux-npu --target mbufo -j16`（需先確認
   與 A0–A2 的增量不衝突，特別是 `gemm.hpp` 與 inkling loader）。
3. 轉換（footer 已在本機驗證過 decoder，.55 上重跑確認）：
   - `--verify` 全過
   - `--mode packed` → `~/.fermion/models/neutrino-2-packed.gguf`
   - `--mode dense` → `~/.fermion/models/neutrino-2-dense.gguf`（對拍基準）
   - `--draft` → `~/.fermion/models/neutrino-2-draft.gguf`（宣告用，runtime 未接）
4. 運行測試（prompt CLI 不含 inkling2 dispatch，必須走 serve）：
   - `mbufo serve -m neutrino-2-packed.gguf --port <測試埠>` 背景啟動
   - `curl /v1/chat/completions` greedy 小題，確認輸出合理、無 NaN
5. 對拍：packed vs dense 同一 prompt 的 greedy token 序列（容許浮點
   非結合差異，以 token 一致率 + logits 誤差上界判定，不用嚴格 SHA）。
6. 量測：`mbufo bench` 或 serve 側 tok/s、prefill tok/s、最大常駐記憶體
   （16K/32K context），目標：16GB APU 可跑（packed 權重 ~5.6GB GGUF）。

## 已在本機先行驗證

- converter `--verify`（decoder 對 Fermion 原廠）：.55 上跑過全過；
  本機重跑結果待下載完成後補。
- trellis state 抽取/scramble 鏡像測試：rates 4–8 × 3 rows 全對拍。
- HIP 目標建置：`mbufo_core_gemm` + `mbufo_inkling` + `mbufo` 全過
  （.55 上驗證後已還原樹面，程式碼保留在本機 staging）。
