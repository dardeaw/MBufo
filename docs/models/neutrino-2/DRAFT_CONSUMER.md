# Eagle3 draft consumer 接線規格（Phase 3b）

進度：`DsparkModel::Kind::kEagle3` 已在 staging 實作 Load 辨識與
57 tensors 綁定（含 rec_norm/draft_embd/output/d2t）；engine 已接
4 個 tap buffers 與擷取點（pass1/pass2/pass3/final-norm）；單 session
`CaptureContext` eagle 分支已實作 (per-channel mix → ctx_norm →
K/V ctx 投影 → F16 cache，含 markov first-state)；`DraftBlock`
recurrent forward 已實作（逐 step：embd norm + bias + rec → 3 層 →
restricted argmax → d2t 映射）。Joint（多 lane）路徑：`FinishJoint`
與 speculative joint round settle 以 per-lane capture 從 lead 的 tap
buffers 依 `seg.row` 偏移取特徵；且 `DsparkBatch` 已擴充 eagle3 版
合併機制（batch capture：跨 lane 合併 fuse+K/V 投影、per-lane store
與 markov slab；batch DraftBlocks：recurrent step 跨 lane 合併驅動、
per-lane RoPE/self-KV/ctx attention），`joint_.drafter` 對 eagle3
非空、走合併路徑（confidence 固定 1.0，長度由既有 plan 決定）。
`.55` 實測：UD 與 h6 併發輸出正常（arith 42、JSON 完整），與單 lane
結果一致。

宣告已就位（`neutrino2.draft_kind=eagle3_v2_nf4_g128_v2`，見 IDENTITY.md），
draft GGUF 已驗證（57 tensors、F32 tensors 與原始權重解碼誤差 0）。

## Target taps（engine.cpp ForwardChunk 內）

Eagle 需要每 token 4 個 states，與 DSpark 的 h5/h23/h41/h48 不同：

| tap | 位置 | 現況 |
|---|---|---|
| pass1 out | pass1 loop 結束（`pass1-out-hidden`） | 已存入 `d_hsave_`，需另拷一份給 draft |
| pass2 out | pass2 loop 結束（`pass2-out-hidden`） | 已存入 `d_hsave_`（pass==2 分支），需另拷 |
| pass3 out | pass3 loop 結束、進 layer 18 前 | `d_hidden_` 尚在，需拷貝 |
| final norm | output res-attention mix + final norm 之後、lm head 之前 | 需在 norm 輸出處拷貝 |

注意：`d_hsave_` 會被 pass2 覆寫，不能直接當 tap 來源；draft 需要獨立
staging buffers（`[chunk, h]` × 4），與 DSpark buffers 並存、生命週期
隨 session。

## Draft forward（對應 draft GGUF tensors，57 個全數已盤點）

- 每層（3 層）：norm 四個 states → 以 `ctx_mix`（per-state per-channel
  weight）加總 → 再 norm（`ctx_norm`）→ `attn_k_ctx`/`attn_v_ctx`
  投影為 context K/V。Window：layer0/2 = 1024、layer1 = 8192。
- Step 輸入：`token_embd_norm`（含 bias 即 step_bias）作用於 last token
  embedding，加上 state × gate：
  - 第一步狀態 = `markov_ctx_mix` 混合四 states（`markov_ctx_norm` 歸一）
  - 後續步狀態 = `rec_norm`（上一步輸出歸一 × gate）
- Q 投影 `attn_q`（含 `attn_q_norm`/`attn_k_norm`），attention 用
  RoPE（`dflash.rope.freq_base`），輸出 `attn_output`。
- FFN：`ffn_gate`/`ffn_up`/`ffn_down`（+ `ffn_norm`）。
- 輸出：restricted vocab（`d2t` 32,826 tokens）上的 `output.weight`
  logits → argmax 映射回全域 token id；`draft_embd.weight` 供 draft
  內部 embedding lookup。

## Registry 接線（避開契約地雷）

- Kind 由 GGUF metadata `neutrino2.draft_kind` 宣告；loader 對未知
  kind 已 loud fail（`config.cpp`）。
- Consumer 經既有 draft registry 依 kind 建立（session-bound），
  target verify 仍走既有 NVI `DecodeStep`（sampler 唯一接受權不變）。
- Draft 缺席（無 draft 檔）= 走無草稿路徑，並在 audit 呈現
  「無 + 原因」；不得以 DSpark 路徑冒充（tensor 形狀不合即 loud fail）。
- 不新增 env 行為開關：draft 啟用與否走 ModelOptions/載入參數，
  與 DSpark 的 `dspark_model_path` 同級，但欄位名須明寫 eagle3。

## 驗收

1. Draft top-1 與 Fermion native（`fv51_eagle3_*`）在固定測資上
   一致率 ≥ 95%（對照 danslo 報告：first token 94%、四連 84% 為其
   llama.cpp port 的參考值，我們的目標為同數量級）。
2. 有/無 draft 的 greedy 輸出逐 token 一致（speculative 不改變結果）。
3. tok/s 提升與接受率寫入 bench 紀錄；無 draft 時不退化。
