# MBufo 啟動、`/admin` 控制台、MCP Server 與 Agent 設定指南

> [English Version](SETUP_AND_MCP.md) · **繁體中文版** · [简体中文版](SETUP_AND_MCP.zh-CN.md)  
> 返回 [README](../README.zh-Hant.md) · 延伸閱讀：[模型清單與量化格式](MODEL_CATALOG.zh-Hant.md) · [Agent 用戶端設定指南](AGENT_CLIENTS.zh-Hant.md) · [HTTP API 規格](SERVER.md) · [CLI 命令列指南](CLI.md)

本文件整合啟動 MBufo 服務、進入與操作 `/admin` 控制台、啟用 MCP Server（含動態器官綁定與每張模型卡預設參數調優），以及 Agent 用戶端接入的完整步驟。

---

## 1. 啟動推論服務

### 方式 A：啟動單一主力模型（以 Qwen3.8 Flash-Next 為例）

```sh
./build/release/mbufo serve llm \
  --model models/qwen3.8-rocmfp4/v2q8k/Qwen3.8-Flash-Next-ROCmFP4-FAST-v2q8k.gguf \
  --mmproj models/qwen3.8-flash-next/mmproj-BF16.gguf \
  --mtp-model models/qwen3.8-flash-next/MTP/agentionai-MTP-Q8_0.gguf \
  --speculative mtp --think off \
  --served-model-name mbufo-qwen3.8-flash-next \
  --sessions 2 -c 262144 --kv-quant q8 -p 8741
```

### 方式 B：多模型並駐模式（`--multi-model` ＋ `/admin` Web UI）

```sh
# 1. 帶預設主力模型啟動，並開啟多模型並駐與 /admin 控制台
./build/release/mbufo serve llm --multi-model \
  --model models/qwen3.8-rocmfp4/v2q8k/Qwen3.8-Flash-Next-ROCmFP4-FAST-v2q8k.gguf \
  --mmproj models/qwen3.8-flash-next/mmproj-BF16.gguf \
  --mtp-model models/qwen3.8-flash-next/MTP/agentionai-MTP-Q8_0.gguf \
  --speculative mtp --think off \
  --served-model-name mbufo-qwen3.8-flash-next \
  --sessions 2 -c 262144 --kv-quant q8 -i 0.0.0.0 -p 8741

# 2. 零模型待機啟動（不預載模型，直接由 http://<host>:8741/admin 網頁載入）
MBUFO_MODELS_DIR=/path/to/models ./build/release/mbufo serve llm --multi-model -i 0.0.0.0 -p 8741
```

常用旗標與環境變數：
- `--multi-model`：啟用 GPU／NPU／Sidecar 異質多模型並駐與 `/admin` 控制面。
- `-c 262144 --kv-quant q8`：預設上下文與 KV 快取量化格式（`/admin` 與 `server_config.json` 亦支援 `k8v4`、`k4v8`、`q4`）。
- `--cache-disk <dir> --cache-disk-bytes <bytes>`：啟用磁碟 Prompt KV 快取。
- `MBUFO_MODELS_DIR`：`/admin/catalog` 掃描的本地模型根目錄。
- `MBUFO_CONFIG_FILE`：`server_config.json` 持久化路徑（預設 `~/.config/mbufo/server_config.json`）。
- `MBUFO_MULTI_SAFETY_MIB`：LRU 自動置換前保留之 UMA 安全餘裕（預設 `2048` MiB）。

正式環境建議以 systemd（`mbufo.service`）設定開機自啟（`systemctl enable --now mbufo`）。在 `/admin` 勾選 **Auto-Load on Startup** 的模型會持久化寫入 `server_config.json`（`startup_models`），重開機或重啟服務後自動恢復載入。

---

## 2. 進入與使用 `/admin` 控制台

於瀏覽器開啟 **`http://<host>:8741/admin`**（本機為 `http://localhost:8741/admin`）。

### `/admin` 主要功能
- **置頂 UMA 記憶體閘門**：即時顯示 Strix Halo 統一記憶體分佈（各模型佔用、KV／系統池、安全保留區），並於懸停／選擇模型時預覽是否足夠並駐或將觸發 LRU 卸載。
- **模型設定與熱載入（`⚡ Load` / `⚙ Configure`）**：調整 `context`、`sessions`、`kv_cache_quant`、裝置（`NPU` / `GPU`）、`Thinking / Reasoning` 覆寫、開機自動載入與設為預設主模型。
- **即時 Slot 遙測**：監看各模型 Slot（`BUSY` / `IDLE`、快取 token 數、閒置時間），一鍵切換主模型或平滑排空卸載。
- **本地目錄與 HuggingFace 下載管理**：自動掃描 GGUF、NPU 引擎與配對 `mmproj`／`MTP`/`DFlash2` sidecar；可直接於 **Downloading** 瀏覽並下載 HuggingFace 檔案。
- **系統設定（`⚙ Settings`）**：
  - **Default Model**：管理開機自動載入模型（`startup_models`）與預設主模型。
  - **Router Port**：修改持久化監聽端口。
  - **Passwords & Auth**：設定 `/admin/*` Web UI 登入密碼與 `/v1/*` API Bearer Key。
  - **Disk Cache**：檢視與清理磁碟 KV 快取。
  - **🧩 MCP Server**：設定 MCP HTTP 連線、即時器官對應與每張模型卡預設參數（見下節）。

### 端點一覽與多模型 `curl` 操作示範

| 端點 | 方法 | 用途說明 |
| --- | --- | --- |
| `/admin` | GET | 內建多模型並駐管理 Web UI 儀表板與即時測試 Playground |
| `/v1/chat/completions` | POST | OpenAI 聊天介面（依 `"model"` ID/別名路由，未填回退預設模型） |
| `/v1/messages` | POST | Anthropic Messages 介面（依 `"model"` ID/別名路由） |
| `/v1/embeddings` | POST | 文字與影像向量嵌入（`bge-m3`、`EmbeddingGemma 2`、`SigLIP`） |
| `/v1/reranking` | POST | 文本重排序（`bge-reranker-v2-m3`、`Qwen3-Reranker`） |
| `/v1/images/generations`、`/edits` | POST | 生圖與改圖（`flux2-klein-4b-npu`、`z-image-turbo-npu`、`qwen-image`） |
| `/v1/audio/transcriptions` | POST | 語音轉文字 ASR（`whisper-turbo-npu`、`qwen3-asr-1.7b-npu`） |
| `/v1/audio/speech` | POST | 文字轉語音 TTS（`qwen3-tts-1.7b-npu`） |
| `/v1/ocr`、`/v1/vision` | POST | NPU OCR（`ppocrv5-npu`、`got-ocr2-npu`）與視覺問答（`qwen3-vl-2b-npu`、`internvl2.5-1b-npu`） |
| `/v1/systemone` | POST | 輕量 D3 決策分類（`d3-lite-npu`..`ultra`） |
| `/admin/models` | GET | 查詢並駐模型清單、Slot 狀態與 UMA 記憶體遙測 |
| `/admin/catalog` | GET | 掃描本地模型庫並自動配對 `mmproj` / draft sidecar |
| `/admin/load` / `/admin/eject` | POST | 線上熱載入或平滑排空卸載模型 |
| `/admin/default` | POST | 動態切換預設主模型（`{"id": "<model-id>"}`） |
| `/admin/settings`、`/admin/mcp/schema` | GET / POST | 讀寫 `server_config.json` 與取得 MCP 層 2 參數結構表 |

```sh
# 動態熱載入第二顆模型（設定 allow_evict: false 確保不踢除現有模型）
curl http://localhost:8741/admin/load \
  -H "Content-Type: application/json" \
  -d '{
    "id": "qwen3.8-27b",
    "aliases": ["27b", "fast-dense"],
    "path": "models/qwen3.8-27b/Qwen3.8-27B-Q4_0_ROCMFP4_FAST.gguf",
    "max_context": 32768,
    "session_count": 1,
    "kv_cache_quant": "q8",
    "speculative": "off",
    "allow_evict": false
  }'

# 同一端口 (:8741) 呼叫已載入的模型
curl http://localhost:8741/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "mbufo-qwen3.8-flash-next", "messages": [{"role": "user", "content": "請用一句話自我介紹。"}]}'

curl http://localhost:8741/admin/default -H "Content-Type: application/json" -d '{"id": "qwen3.8-27b"}'
curl http://localhost:8741/admin/models
curl http://localhost:8741/admin/eject -H "Content-Type: application/json" -d '{"id": "qwen3.8-27b"}'
```

---

## 3. 設定 MCP Server（`mbufo-mcp` ＋ `Settings > 🧩 MCP Server`）

MBufo 透過 `mbufo-mcp` 將非大腦的「器官模型」（生圖、TTS、ASR、Vision、OCR、Embedding、Rerank、Decision）包裝為 MCP Tools。大腦（Chat LLM）**刻意不開放成 tool**，避免大腦反過來呼叫自己。

### 3.1 在 `/admin` 開啟與調整設定

1. 開啟 `http://<host>:8741/admin` → 點右上 **⚙ Settings** → 切換至 **🧩 MCP Server** 分頁。
2. 勾選 **Enable MCP Server**（預設關閉；狀態持久化在 `server_config.json` 的 `mcp.enabled`）。
3. 設定頂端 **Streamable HTTP** 連線列：
   - **MCP Server URL**（唯讀）：顯示 `http://<host>:8742/mcp`（可點 **📋 Copy** 複製）。
   - **Auth Header**（選填）：例如 `Authorization: Bearer <token>` 或純 `<token>`，留空代表區網內免驗證。
   - **Timeout (s)**：`10–3600` 秒（預設 `660`，生圖需長逾時）。修改後點 **💾 Save** 儲存。
4. **即時器官對應（Non-Persistent）**：
   - `Vision / OCR`、`Image Generation`、`TTS`、`ASR`、`Embedding (Text)`、`Image Embedding`、`Rerank`、`Decision` 會即時反映當前已載入模型。
   - 於下拉選單挑選尚未載入的模型時，會先檢查剩餘安全 RAM/VRAM，足夠即觸發即時載入、不足則紅字警示；MCP tool 呼叫本身永遠不會強制偷載模型。
5. **每張模型卡預設參數調優（`⚙ Params` / `mcp.organs`）**：
   - 在有層 2 參數的器官列（`Image Generation`、`TTS`、`ASR`、`Vision / OCR`）點擊 **⚙ Params**，可針對該能力下**每一張模型卡**獨立設定呼叫預設值（例如 FLUX 的 `steps=4, guidance_scale=2.5`、Z-Image 的 `steps=9`、TTS 的 `language`／`seed`／`greedy`、ASR 的 `language`／`response_format`、Vision 的 `max_tokens`）。
   - 表單控制項完全由 `/admin/mcp/schema`（單一真源 `mbufo_mcp/organs/params.py` → `params.schema.json`）動態生成；儲存時 C++ 後端同步做型別與上下限驗證並寫入 `server_config.json["mcp"]["organs"]`。
   - 大腦（LLM）呼叫時看不到也無法覆蓋這些層 2 參數；Admin 修改後不需重啟 MCP，下一次呼叫立即生效。

### 3.2 啟動 MCP Server 行程

Server 原始碼在 [`tools/mbufo-mcp`](../tools/mbufo-mcp/README.md)。首次使用先執行 `python -m venv .venv`，再用該環境的直譯器安裝 `requirements.txt`（Linux 為 `.venv/bin/python`，Windows 為 `.venv\Scripts\python.exe`）。

- **Streamable HTTP 模式（`:8742/mcp`，推薦遠端與多用戶端共用）**：
  ```sh
  /path/to/mbufo-mcp/.venv/bin/python /path/to/mbufo-mcp/run_server.py --http --host 0.0.0.0 --port 8742
  ```
  健康檢查：`curl http://127.0.0.1:8742/health`。正式環境建議透過 `mbufo-mcp.service` 開機常駐。
- **Stdio 模式（本地子行程拉起）**：
  ```sh
  /path/to/mbufo-mcp/.venv/bin/python /path/to/mbufo-mcp/run_server.py
  ```

### 3.3 接入 MCP 用戶端

**Streamable HTTP（DSH / OpenCode / 支援 Streamable HTTP 之 MCP 用戶端）**：
- URL：`http://<host>:8742/mcp`
- 若 `/admin` 有設 `Auth Header`，在用戶端帶對應 Header（例：`Authorization: Bearer <token>`）
- 建議呼叫逾時：`660000` ms（`660` 秒）

**本地 Stdio（DSH `cordis.patch.yml`）**：
```yaml
- id: mcp-mbufo
  name: '@deepseek-ai/dsh-mcp-client'
  config:
    serverName: mbufo
    transport: stdio
    command: /absolute/path/to/mbufo-mcp/.venv/bin/python
    args: ['/absolute/path/to/mbufo-mcp/run_server.py']
    toolCallTimeoutMs: 660000
```

**本地 Stdio（OpenCode `opencode.jsonc`）**：
```jsonc
{
  "mcp": {
    "servers": {
      "mbufo": {
        "type": "local",
        "command": ["/absolute/path/to/mbufo-mcp/.venv/bin/python", "/absolute/path/to/mbufo-mcp/run_server.py"],
        "codemode": false,
        "timeout": { "execution": 600000 }
      }
    }
  }
}
```

---

## 4. Agent 用戶端設定（大腦連線與防重複循環規範）

把 OpenCode、DSH、Codex、Cline 等 Agent 接到 MBufo LLM 端點（`http://<host>:8741/v1`）時，**切勿在用戶端寫死 `presence_penalty: 0` 或 `top_p: 0.95`**，否則會把引擎在關閉思考時的防循環採樣預設覆蓋掉。

完整設定教學、Thinking 欄位對照與各用戶端範本請見：**[Agent 用戶端設定指南](AGENT_CLIENTS.zh-Hant.md)**。
