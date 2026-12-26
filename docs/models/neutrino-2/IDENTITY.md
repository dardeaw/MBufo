# Neutrino-2 身分證（canonical identity）

> 一個模型身分 → 所有舊分類的唯一對映。Neutrino-2 與 Inkling-2-Mini
> 是同一個網路（Fermion 壓縮 derivative），共用同一台 engine；差別只在
> 權重格式與模態。新增引擎時先補這一頁與 `model_mapping.json`，再談功能。

## 主身分

| 欄位 | 值 |
|---|---|
| canonical id | `neutrino-2` |
| name | Neutrino-2 |
| engine | `inkling`（與 Inkling-2-Mini 共用 `src/models/inkling`） |
| GGUF architecture | `inkling2`（dense 與 packed 皆同，loader 單一入口） |
| 來源 | `FermionResearch/Neutrino-2`（`neutrino-2-server.weights`，4,795,427,584 bytes） |
| 上游 | `thinkingmachines/Inkling-2-Mini`（Apache-2.0） |
| 授權 | Fermion Community License 1.1（weights + converted GGUF；需含 license 與 `Powered by Neutrino, Fermion Research` 標示） |
| 模態 | text-only（**不含 vision/audio**；需要 vision 時用 Inkling-2-Mini 本體） |
| context（runtime） | 131,072（base 架構 max positions 1,048,576） |

## 特殊化分類（推導自上游 Inkling，逐項明寫，不借用他族）

| 分類 | 值 | 來源 |
|---|---|---|
| ReasoningFamily | `kInkling` | `CapabilityForFamily(kInkling)`（`src/core/reasoning.hpp`） |
| ToolFormat | `kInkling` | `InklingRunner::ToolFormat()` |
| Sampling preset | Inkling preset（與 base 相同） | `text_model_runner` inkling 路徑 |
| Draft（草稿頭） | `eagle3_v2_nf4_g128_v2`（見下） | `FermionResearch/Neutrino-2-Draft` |
| KV cache | `f16` / `q8` / `k8v4`（honored 模式見下） | inkling KvMode 映射 |

借用明示：**無跨家族借用**。Neutrino-2 與 Inkling-2-Mini 同屬
`inkling2` 家族，reasoning/tool/preset 全部直承，不經 kQwen/kJson 等
fallback。差異只有權重格式（packed trellis vs dense）與模態裁剪
（去掉 vision/audio parts）。

## 權重格式宣告（A 資料宣告，非行為開關）

| 模式 | 宣告 | experts | attention/output |
|---|---|---|---|
| dense | `neutrino2.packed_experts=false` | Q4_0（預設）/ Q8_0 | Q8_0 |
| packed | `neutrino2.packed_experts=true`，且每層有 `ffn_*_exps.tb_*` 與全域 `trellis_codebook` | trellis（1.34 bits/weight 平均，rates 4–8） | Q8_0（MVP；native NF 為後續階段） |

Loader 規則（`src/models/inkling/weights.cpp`）：tensor presence 決定
格式，metadata 宣告必須與 presence 一致，不一致拒載。dense 與 packed
不可混層。

KV honored 對映（沿用 inkling KvMode，既有行為不變，需在 diagnose 可見）：

| 請求 `kv_cache_quant` | honored |
|---|---|
| `f16` | f16 |
| `q8` | blocked-q8 |
| `k8v4` / `q4` | k8v4（keys q8、values q4） |
| `k4v8` / `fp8` | f16（keys 不下 8-bit 的既有原則映射） |

## 草稿頭身分（131MB）

| 欄位 | 值 |
|---|---|
| 檔案 | `neutrino-2-draft-server.weights`（136,455,910 bytes，SHA-256 `944a3108b1f71405c511f8b38433926332d243b5d76780ad9b2b55e0db810718`） |
| draft_kind | `eagle3_v2_nf4_g128_v2`（FERMSPC1 container，非 DSpark/DFlash） |
| 結構 | 3 層 transformer，輸入為 target 的 4 個 states（loop 三 pass 輸出 + final norm）與 token embedding |
| 詞彙 | target 的 4-bit tier（32,826 tokens）+ specials；其餘 token 不猜 |
| MBufo 狀態 | **已宣告且已接 runtime**：converter 產出 `neutrino-2-draft.gguf`（arch `dflash` + `neutrino2.draft_kind` metadata）；`DsparkModel::Kind::kEagle3` 經既有 draft registry 依 kind 建立（57 tensors 綁定、4 taps 擷取、`CaptureContext` 與 recurrent `DraftBlock` forward 見 [DRAFT_CONSUMER.md](DRAFT_CONSUMER.md)），target verify 不變，本機 Windows HIP 實跑已驗證接受/加速（數字見 [README.md](README.md)）。未知 kind 仍 loud fail，不可私藏 fallback。 |

無草稿時行為：target 本體照常生成（draft 為純加速，缺席 = 走無草稿
路徑），此缺席須在 audit 呈現為「無 + 原因」，不是靜默。

## 稽核對應（契約文件 §9.1 / §10.3 調查第 1、5 項）

- 身分調查：`model_mapping.json` id `neutrino-2` 的 `engine`、
  `match.gguf_arch`、`kv_cache` 須與上表一致；漂移記名。
- 宣告調查：`neutrino2.packed_experts` 與 tb_* presence 一致（loader 已強制）。
- 後門調查：packed codec 定義只在 `src/core/quant/trellis_codec.hpp`；
  kernel 只在 `src/core/compute/gemm/trellis_moe.hip`；無 env 行為開關、
  無巨集生成方法、無未登錄的 arch 分支（沿用既有 inkling2 dispatch）。
