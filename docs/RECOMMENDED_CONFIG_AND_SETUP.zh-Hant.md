# MBufo 建議配置、雙平台啟動（Linux／Windows）、`/admin` 控制台、MCP Server 與 Agent 設定指南

> [English Version](RECOMMENDED_CONFIG_AND_SETUP.md) · **繁體中文版** · [简体中文版](RECOMMENDED_CONFIG_AND_SETUP.zh-CN.md)  
> 返回 [README](../README.zh-Hant.md) · 延伸閱讀：[模型清單與量化格式](MODEL_CATALOG.zh-Hant.md) · [Agent 用戶端設定指南](AGENT_CLIENTS.zh-Hant.md) · [HTTP API 規格](SERVER.md) · [CLI 命令列指南](CLI.md)

本文件整合啟動 MBufo 服務、進入與操作 `/admin` 控制台、啟用 MCP Server（含動態器官綁定與每張模型卡預設參數調優），以及 Agent 用戶端接入的完整步驟。

---

## 0. 依晶片與記憶體分級的建議配置（請先讀）

**24 GB／32 GB 是下限，不是保證。** 24 GB 或 32 GB 的 UMA 機器並非自動就能跑本指南每一種模型：真正的瓶頸是 Windows／Linux、桌面、模型權重、KV 快取與並駐的 NPU／GPU 器官共享的總統一記憶體。第 1 節的 262144 context、多 session 範例是 Strix Halo（128 GB 級）數字，在 24／32 GB 系統上會直接 OOM。請先對照下表選列，再用該級別的啟動指令。

| 晶片 | GPU | Windows NPU 版（支援） | Windows HIP 版（LLM，實驗） | UMA RAM |
|---|---|---|---|---|
| Strix Halo (Ryzen AI Max) | gfx1151 | 支援 | 實驗（TheRock gfx1151） | 64 GB 起，建議 128 GB |
| Strix Point (Ryzen AI 9 HX 3xx) | gfx1150 | 支援 | 實驗（TheRock gfx1150） | **24 GB 起，建議 32 GB** |
| Gorgon Point (2026 refresh) | gfx115x (RDNA 3.5) | 預期支援（與 Strix Point 同路徑，待驗證） | 實驗（待驗證） | **24 GB 起，建議 32 GB** |
| Kraken Point (Ryzen AI 7 350 class) | gfx1152 | 支援 | 實驗（TheRock gfx1152） | **24 GB 起，建議 32 GB** |
| Medusa Point (Zen 6, Ryzen AI 500) | 預期 gfx1153 | 待驗證 | 待驗證 | 待驗證（預期以 24 GB 起規劃） |

CMake 的晶片自動偵測目前只涵蓋 Strix Halo／Strix Point／Kraken Point；Medusa Point 等未知 CPU 會 fallback 成 Strix Halo 預設值，自行建置時需明確指定 `-DMBUFO_TARGET_CHIP=`／`-DCMAKE_HIP_ARCHITECTURES=`。Windows 的支援配置仍是 **NPU-only**（`windows-npu`）;Windows HIP 建置（`windows-hip`，TheRock）屬實驗性，見 [WINDOWS_NPU_PORT.md](WINDOWS_NPU_PORT.md)。

**有限記憶體 LLM 推薦（24／32 GB）：用 Neutrino-2 packed + Eagle3。** Neutrino-2（26.4B looped MoE、trellis-packed experts）約 6.0 GB + 約 245 MB 的 Eagle3 draft，且在 `src/models/inkling` 上不需重寫引擎即可服務——dense 與 packed 共用同一個 `inkling2` loader，packed 只新增 trellis codec／kernels。在有限記憶體下得到最佳 agent 體驗的起手式是 packed GGUF + `-c 32768 -j 1 --kv-quant q8`（見第 1.2 節 Windows 範例）;32 GB 則能換來更長 context（64K+）與和 NPU 器官並駐的空間。24 GB 機器不要從 dense 的 27B 級 GGUF 起步。但書兩點：Neutrino-2 為 **text-only**（vision／audio 由 NPU 器官負責——Inkling-2-Mini 本體在載入時會把 NVFP4 experts 展開成約 30 GB VRAM，同樣放不進 24／32 GB）;權重需依 Fermion Community License 1.1 自行向 Fermion Research 取得，MBufo 只分發引擎、不含權重。

**Windows 白紙系統前置：**安裝 AMD Chipset 驅動（含 NPU 的 `kipudrv` 驅動）與 AMD Software: Adrenalin，重開機後確認 Device Manager 的 `NPU Compute Accelerator Device` 正常。**HRX 不用安裝**——`hrx.dll`（FastFlow SDK 在 MCDM 驅動之上提供的使用者態 runtime）已隨 Windows release zip 放在 `mbufo.exe` 同目錄（CMake 建置時即如此 stage）;不要為 MBufo 另裝 XRT 或 Windows ML／VitisAI EP，也不要把 `hrx.dll` 複製到 System32。自建 exe 若抱怨缺 `MSVCP140.dll`，請安裝 `Microsoft.VCRedist.2015+.x64`（`winget install Microsoft.VCRedist.2015+.x64`）。Python 只在 MCP 橋用得到（見第 3 節），核心 exe 不需要；release 使用者不需 CMake／Ninja／vcpkg／MinGW／MSVC。

---


## 1. 啟動推論服務

### Linux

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

### Windows（release zip——免編譯）

一般安裝**不要**從原始碼編譯。從專案的 GitHub Releases 下載 Windows release zip，解壓到純 ASCII 路徑（如 `C:\mbufo`，避開非 ASCII 的使用者路徑），直接在該目錄執行 exe。zip 已把 exe 所需全部附在同目錄：`hrx.dll`（NPU runtime，見第 0 節）、`libopenblas.dll`（CPU fallback GEMM）、MinGW 或 MSVC runtime DLL，以及 `mbufo-tray.exe`。`windows-npu` zip 服務的是 NPU 器官（ASR／TTS／vision／OCR／image／D3）加 CPU host ops；在 Windows 上以 GPU 提供 chat LLM 需另用實驗性 `windows-hip` 建置，NPU 版的 `--backend gpu` 會依設計直接 fail。原始碼建置（CMake／vcpkg／MinGW 或 TheRock）見 [WINDOWS_NPU_PORT.md](WINDOWS_NPU_PORT.md)，僅供開發者。

```powershell
# 永久化到使用者環境變數（重開機仍有效），再開一個新終端：
[Environment]::SetEnvironmentVariable('MBUFO_MODELS_DIR', 'C:\mbufo\models', 'User')
$env:MBUFO_MODELS_DIR = 'C:\mbufo\models'

# B1. 零模型待機：用瀏覽器開 /admin 熱載入模型。
#     雙擊 mbufo-tray.exe 效果相同並留下系統匣圖示；
#     同目錄的 mbufo-tray.ini 可改 port= / serve_args=。
.\mbufo.exe serve llm --multi-model -i 127.0.0.1 -p 8741

# B2. 有限記憶體 LLM（24／32 GB）：Neutrino-2 packed + Eagle3（windows-hip 建置）。
.\mbufo.exe serve llm --model C:\mbufo\models\neutrino-2\neutrino-2-packed.gguf `
  --speculative dspark --dspark-model C:\mbufo\models\neutrino-2\neutrino-2-draft.gguf `
  -d 4 -c 32768 --kv-quant q8 -j 1 -p 8741
```

Windows 上請明確釘住 config 路徑（如 `$env:MBUFO_CONFIG_FILE = "$env:APPDATA\mbufo\server_config.json"`），讓 `startup_models` 的 auto-load 釘選在重啟後仍生效。若首次執行被防火牆提示攔截，請放行連接埠 8741（MCP 另需 8742，見第 3 節）;靜默機器可執行 `New-NetFirewallRule -DisplayName mbufo -Direction Inbound -LocalPort 8741,8742 -Protocol TCP -Action Allow`。開機自啟請用 tray 啟動器或排程任務的「登入時」觸發指向 `mbufo-tray.exe`，並在實際重開機後驗證 `http://localhost:8741/admin` 有回應——手動啟動、登出就死掉的行程不算持久化。啟動前檢查：`fastflow probe`（隨附診斷用）必須回報 NPU healthy，服務起來後 `curl http://localhost:8741/admin/models` 必須有回應。

MCP 的 Windows 作法（第 3 節）：用 `py -m venv .venv` 建橋接 venv，以 `.\.venv\Scripts\python -m pip install -r requirements.txt` 安裝，並用 `.\.venv\Scripts\python run_server.py --http --host 127.0.0.1 --port 8742` 執行（或 stdio 模式，client 的 MCP 設定填同一個 `.venv\Scripts\python.exe` 路徑）。

---

### Fusion 模式（GPU + NPU，實驗功能）

Fusion 讓 GPU 與 NPU 合跑同一個模型，目前只支援 Windows。在 `/admin` 載入視窗選 **GPU + NPU (Fusion)**（有支援的模型才會出現），或啟動時加 `--device fusion`。需要：

1. NPU 驅動正常（見第 0 節）。
2. 同時啟用 GPU 與 NPU 後端的版本，編譯時需有 XRT SDK（`-DMBUFO_XRT_DIR=...`；不能用 MinGW）。
3. NPU 執行檔 `flm_i8_bf16.xclbin` 與 `flm_i8_bf16_*.bin`，MBufo 不附帶。放進名為 `fusion_i8_bf16` 的資料夾，再把 `MBUFO_NPU_KERNELS_DIR` 指到它的上一層：

```powershell
# 寫入使用者環境變數（重開機仍有效），再開一個新終端。
[Environment]::SetEnvironmentVariable("MBUFO_NPU_KERNELS_DIR", "C:\mbufo\npu-kernels", "User")
```

缺少任何一項時，載入會失敗並指出缺什麼，不會改成只用 GPU 跑。

---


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
| `/v1/audio/transcriptions` | POST | 語音轉文字 ASR（`whisper-turbo-npu`、`cohere-transcribe-2-nano-npu`、`qwen3-asr-1.7b-npu`） |
| `/v1/audio/speech` | POST | 文字轉語音 TTS（`qwen3-tts-1.7b-npu`） |
| `/v1/ocr`、`/v1/vision` | POST | NPU OCR（`ppocrv5-npu`、`got-ocr2-npu`）與視覺問答（`qwen3-vl-2b-npu`、`internvl2.5-1b-npu`） |
| `/v1/systemone` | POST | 輕量 D3 決策分類（`d3-lite-npu`..`ultra`） |
| `/admin/models` | GET | 查詢並駐模型清單、Slot 狀態與 UMA 記憶體遙測 |
| `/admin/catalog` | GET | 掃描本地模型庫並自動配對 `mmproj` / draft sidecar |
| `/admin/load` / `/admin/eject` | POST | 線上熱載入或平滑排空卸載模型 |
| `/admin/estimate` | POST | 試算載入所需記憶體（逐項列出）與會被卸載的模型；請求內容同 `/admin/load`。`device` 可為 `gpu`、`npu` 或 `fusion`（GPU 與 NPU 一起跑，需模型支援） |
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
2. **Enable MCP Server** 預設開啟（狀態持久化在 `server_config.json` 的 `mcp.enabled`）。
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
