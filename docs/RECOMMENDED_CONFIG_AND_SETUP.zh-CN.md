# MBufo 建议配置、双平台启动（Linux／Windows）、`/admin` 控制台、MCP Server 与 Agent 配置指南

> [English Version](RECOMMENDED_CONFIG_AND_SETUP.md) · [繁體中文版](RECOMMENDED_CONFIG_AND_SETUP.zh-Hant.md) · **简体中文版**  
> 返回 [README](../README.zh-CN.md) · 延伸阅读：[模型清单与量化格式](MODEL_CATALOG.zh-CN.md) · [Agent 客户端配置指南](AGENT_CLIENTS.zh-CN.md) · [HTTP API 规范](SERVER.md) · [CLI 命令行指南](CLI.md)

本文件整合启动 MBufo 服务、进入与操作 `/admin` 控制台、启用 MCP Server（含动态器官绑定与每张模型卡默认参数调优），以及 Agent 客户端接入的完整步骤。

---

## 0. 按芯片与内存分级的建议配置（请先读）

**24 GB／32 GB 是下限，不是保证。** 24 GB 或 32 GB 的 UMA 機器并非自动就能跑本指南每一种模型：真正的瓶颈是 Windows／Linux、桌面、模型权重、KV 缓存与并驻的 NPU／GPU 器官共享的总统一内存。第 1 節的 262144 context、多 session 範例是 Strix Halo（128 GB 级）数字，在 24／32 GB 系統上会直接 OOM。请先对照下表选列，再用该级别的啟動指令。

| 晶片 | GPU | Windows NPU 版（支援） | Windows HIP 版（LLM，實驗） | UMA RAM |
|---|---|---|---|---|
| Strix Halo (Ryzen AI Max) | gfx1151 | 支援 | 實驗（TheRock gfx1151） | 64 GB 起，建議 128 GB |
| Strix Point (Ryzen AI 9 HX 3xx) | gfx1150 | 支援 | 實驗（TheRock gfx1150） | **24 GB 起，建議 32 GB** |
| Gorgon Point (2026 refresh) | gfx115x (RDNA 3.5) | 預期支援（與 Strix Point 同路徑，待验证） | 實驗（待验证） | **24 GB 起，建議 32 GB** |
| Kraken Point (Ryzen AI 7 350 class) | gfx1152 | 支援 | 實驗（TheRock gfx1152） | **24 GB 起，建議 32 GB** |
| Medusa Point (Zen 6, Ryzen AI 500) | 預期 gfx1153 | 待验证 | 待验证 | 待验证（预期以 24 GB 起规划） |

CMake 的晶片自動偵測目前只涵蓋 Strix Halo／Strix Point／Kraken Point；Medusa Point 等未知 CPU 会 fallback 成 Strix Halo 預設值，自行建置時需明确指定 `-DMBUFO_TARGET_CHIP=`／`-DCMAKE_HIP_ARCHITECTURES=`。Windows 的支持配置仍是 **NPU-only**（`windows-npu`）;Windows HIP 建置（`windows-hip`，TheRock）属实验性，見 [WINDOWS_NPU_PORT.md](WINDOWS_NPU_PORT.md)。

**有限内存 LLM 推薦（24／32 GB）：用 Neutrino-2 packed + Eagle3。** Neutrino-2（26.4B looped MoE、trellis-packed experts）約 6.0 GB + 約 245 MB 的 Eagle3 draft，且在 `src/models/inkling` 上不需重写引擎即可服务——dense 與 packed 共用同一个 `inkling2` loader，packed 只新增 trellis codec／kernels。在有限内存下得到最佳 agent 體驗的起手式是 packed GGUF + `-c 32768 -j 1 --kv-quant q8`（見第 1.2 節 Windows 範例）;32 GB 则能换来更长 context（64K+）与和 NPU 器官并驻的空间。24 GB 機器不要从 dense 的 27B 级 GGUF 起步。但书两点：Neutrino-2 為 **text-only**（vision／audio 由 NPU 器官负责——Inkling-2-Mini 本體在载入时会把 NVFP4 experts 展開成約 30 GB VRAM，同样放不进 24／32 GB）;权重需依 Fermion Community License 1.1 自行向 Fermion Research 取得，MBufo 只分发引擎、不含权重。

**Windows 白纸系统前置：**安装 AMD Chipset 驱动（含 NPU 的 `kipudrv` 驅動）與 AMD Software: Adrenalin，重启后确认 Device Manager 的 `NPU Compute Accelerator Device` 正常。**HRX 不用安装**——`hrx.dll`（FastFlow SDK 在 MCDM 驱动之上提供的使用者態 runtime）已随 Windows release zip 放在 `mbufo.exe` 同目錄（CMake 建置時即如此 stage）;不要为 MBufo 另装 XRT 或 Windows ML／VitisAI EP，也不要把 `hrx.dll` 复制到 System32。自建 exe 若抱怨缺 `MSVCP140.dll`，请安装 `Microsoft.VCRedist.2015+.x64`（`winget install Microsoft.VCRedist.2015+.x64`）。Python 只在 MCP 桥用得到（见第 3 节），核心 exe 不需要；release 用户不需 CMake／Ninja／vcpkg／MinGW／MSVC。

---


## 1. 启动推理服务

### Linux

### 方式 A：启动单一主力模型（以 Qwen3.8 Flash-Next 为例）

```sh
./build/release/mbufo serve llm \
  --model models/qwen3.8-rocmfp4/v2q8k/Qwen3.8-Flash-Next-ROCmFP4-FAST-v2q8k.gguf \
  --mmproj models/qwen3.8-flash-next/mmproj-BF16.gguf \
  --mtp-model models/qwen3.8-flash-next/MTP/agentionai-MTP-Q8_0.gguf \
  --speculative mtp --think off \
  --served-model-name mbufo-qwen3.8-flash-next \
  --sessions 2 -c 262144 --kv-quant q8 -p 8741
```

### 方式 B：多模型并驻模式（`--multi-model` ＋ `/admin` Web UI）

```sh
# 1. 带默认主力模型启动，并开启多模型并驻与 /admin 控制台
./build/release/mbufo serve llm --multi-model \
  --model models/qwen3.8-rocmfp4/v2q8k/Qwen3.8-Flash-Next-ROCmFP4-FAST-v2q8k.gguf \
  --mmproj models/qwen3.8-flash-next/mmproj-BF16.gguf \
  --mtp-model models/qwen3.8-flash-next/MTP/agentionai-MTP-Q8_0.gguf \
  --speculative mtp --think off \
  --served-model-name mbufo-qwen3.8-flash-next \
  --sessions 2 -c 262144 --kv-quant q8 -i 0.0.0.0 -p 8741

# 2. 零模型待机启动（不预载模型，直接由 http://<host>:8741/admin 网页加载）
MBUFO_MODELS_DIR=/path/to/models ./build/release/mbufo serve llm --multi-model -i 0.0.0.0 -p 8741
```

常用参数与环境变量：
- `--multi-model`：启用 GPU／NPU／Sidecar 异构多模型并驻与 `/admin` 控制面。
- `-c 262144 --kv-quant q8`：默认上下文与 KV 缓存量化格式（`/admin` 与 `server_config.json` 亦支持 `k8v4`、`k4v8`、`q4`）。
- `--cache-disk <dir> --cache-disk-bytes <bytes>`：启用磁盘 Prompt KV 缓存。
- `MBUFO_MODELS_DIR`：`/admin/catalog` 扫描的本地模型根目录。
- `MBUFO_CONFIG_FILE`：`server_config.json` 持久化路径（默认 `~/.config/mbufo/server_config.json`）。
- `MBUFO_MULTI_SAFETY_MIB`：LRU 自动置换前保留的 UMA 安全余量（默认 `2048` MiB）。

生产环境建议通过 systemd（`mbufo.service`）配置开机自启（`systemctl enable --now mbufo`）。在 `/admin` 勾选 **Auto-Load on Startup** 的模型会持久化写入 `server_config.json`（`startup_models`），重启或开机后自动恢复加载。

### Windows（release zip——免编译）

一般安装**不要**从源码编译。從專案的 GitHub Releases 下载 Windows release zip，解压到纯 ASCII 路徑（如 `C:\mbufo`，避开非 ASCII 的用户路径），直接在該目錄執行 exe。zip 已把 exe 所需全部附在同目录：`hrx.dll`（NPU runtime，見第 0 節）、`libopenblas.dll`（CPU fallback GEMM）、MinGW 或 MSVC runtime DLL，以及 `mbufo-tray.exe`。`windows-npu` zip 服务的是 NPU 器官（ASR／TTS／vision／OCR／image／D3）加 CPU host ops；在 Windows 上以 GPU 提供 chat LLM 需另用实验性 `windows-hip` 构建，NPU 版的 `--backend gpu` 会依设计直接 fail。源码构建（CMake／vcpkg／MinGW 或 TheRock）見 [WINDOWS_NPU_PORT.md](WINDOWS_NPU_PORT.md)，仅供开发者。

```powershell
# 永久化到用户环境变量（重启仍有效），再开一个新终端：
[Environment]::SetEnvironmentVariable('MBUFO_MODELS_DIR', 'C:\mbufo\models', 'User')
$env:MBUFO_MODELS_DIR = 'C:\mbufo\models'

# B1. 零模型待机：用浏览器开 /admin 熱載入模型。
#     雙擊 mbufo-tray.exe 效果相同并留下系统托盘图标；
#     同目錄的 mbufo-tray.ini 可改 port= / serve_args=。
.\mbufo.exe serve llm --multi-model -i 127.0.0.1 -p 8741

# B2. 有限内存 LLM（24／32 GB）：Neutrino-2 packed + Eagle3（windows-hip 构建）。
.\mbufo.exe serve llm --model C:\mbufo\models\neutrino-2\neutrino-2-packed.gguf `
  --speculative dspark --dspark-model C:\mbufo\models\neutrino-2\neutrino-2-draft.gguf `
  -d 4 -c 32768 --kv-quant q8 -j 1 -p 8741
```

Windows 上请明确钉住 config 路径（如 `$env:MBUFO_CONFIG_FILE = "$env:APPDATA\mbufo\server_config.json"`），让 `startup_models` 的 auto-load 釘選在重啟後仍生效。若首次执行被防火墙提示拦截，请放行端口 8741（MCP 另需 8742，見第 3 節）;静默机器可执行 `New-NetFirewallRule -DisplayName mbufo -Direction Inbound -LocalPort 8741,8742 -Protocol TCP -Action Allow`。开机自启请用 tray 启动器或计划任务的「登录时」触发指向 `mbufo-tray.exe`，並在实际重启后验证 `http://localhost:8741/admin` 有回应——手動啟動、注销就死掉的进程不算持久化。启动前检查：`fastflow probe`（隨附診斷用）必须回报 NPU healthy，服务起来后 `curl http://localhost:8741/admin/models` 必須有回应。

MCP 的 Windows 作法（第 3 節）：用 `py -m venv .venv` 建桥接 venv，以 `.\.venv\Scripts\python -m pip install -r requirements.txt` 安装，并用 `.\.venv\Scripts\python run_server.py --http --host 127.0.0.1 --port 8742` 执行（或 stdio 模式，client 的 MCP 配置填同一个 `.venv\Scripts\python.exe` 路徑）。

---

### Fusion 模式（GPU + NPU，实验功能）

Fusion 让 GPU 与 NPU 合跑同一个模型，目前只支持 Windows。在 `/admin` 加载窗口选择 **GPU + NPU (Fusion)**（有支持的模型才会出现），或启动时加 `--device fusion`。需要：

1. NPU 驱动正常（见第 0 节）。
2. 同时启用 GPU 与 NPU 后端的版本，编译时需有 XRT SDK（`-DMBUFO_XRT_DIR=...`；不能用 MinGW）。
3. NPU 执行文件 `flm_i8_bf16.xclbin` 与 `flm_i8_bf16_*.bin`，MBufo 不附带。放进名为 `fusion_i8_bf16` 的文件夹，再把 `MBUFO_NPU_KERNELS_DIR` 指到它的上一层：

```powershell
# 写入用户环境变量（重启仍有效），再开一个新终端。
[Environment]::SetEnvironmentVariable("MBUFO_NPU_KERNELS_DIR", "C:\mbufo\npu-kernels", "User")
```

缺少任何一项时，加载会失败并指出缺什么，不会改成只用 GPU 运行。

---


---

## 2. 进入与使用 `/admin` 控制台

在浏览器打开 **`http://<host>:8741/admin`**（本机为 `http://localhost:8741/admin`）。

### `/admin` 主要功能
- **置顶 UMA 内存闸门**：实时显示 Strix Halo 统一内存分布（各模型占用、KV／系统池、安全保留区），并在悬停／选择模型时预览是否足够并驻或将触发 LRU 卸载。
- **模型配置与热加载（`⚡ Load` / `⚙ Configure`）**：调整 `context`、`sessions`、`kv_cache_quant`、设备（`NPU` / `GPU`）、`Thinking / Reasoning` 覆盖、开机自动加载与设为默认主模型。
- **实时 Slot 遥测**：监控各模型 Slot（`BUSY` / `IDLE`、缓存 token 数、空闲时长），一键切换主模型或平滑排空卸载。
- **本地目录与 HuggingFace 下载管理**：自动扫描 GGUF、NPU 引擎与配对 `mmproj`／`MTP`/`DFlash2` sidecar；可直接于 **Downloading** 浏览并下载 HuggingFace 文件。
- **系统设置（`⚙ Settings`）**：
  - **Default Model**：管理开机自动加载模型（`startup_models`）与默认主模型。
  - **Router Port**：修改持久化监听端口。
  - **Passwords & Auth**：配置 `/admin/*` Web UI 登录密码与 `/v1/*` API Bearer Key。
  - **Disk Cache**：查看与清理磁盘 KV 缓存。
  - **🧩 MCP Server**：配置 MCP HTTP 连接、实时器官绑定与每张模型卡默认参数（见下节）。

### 端点一览与多模型 `curl` 操作示例

| 端点 | 方法 | 用途说明 |
| --- | --- | --- |
| `/admin` | GET | 内置多模型并驻管理 Web UI 仪表板与实时测试 Playground |
| `/v1/chat/completions` | POST | OpenAI 聊天接口（按 `"model"` ID/别名路由，未填回退默认模型） |
| `/v1/messages` | POST | Anthropic Messages 接口（按 `"model"` ID/别名路由） |
| `/v1/embeddings` | POST | 文本与图像向量嵌入（`bge-m3`、`EmbeddingGemma 2`、`SigLIP`） |
| `/v1/reranking` | POST | 文本重排序（`bge-reranker-v2-m3`、`Qwen3-Reranker`） |
| `/v1/images/generations`、`/edits` | POST | 生图与改图（`flux2-klein-4b-npu`、`z-image-turbo-npu`、`qwen-image`） |
| `/v1/audio/transcriptions` | POST | 语音转文字 ASR（`whisper-turbo-npu`、`cohere-transcribe-2-nano-npu`、`qwen3-asr-1.7b-npu`） |
| `/v1/audio/speech` | POST | 文字转语音 TTS（`qwen3-tts-1.7b-npu`） |
| `/v1/ocr`、`/v1/vision` | POST | NPU OCR（`ppocrv5-npu`、`got-ocr2-npu`）与视觉问答（`qwen3-vl-2b-npu`、`internvl2.5-1b-npu`） |
| `/v1/systemone` | POST | 轻量 D3 决策分类（`d3-lite-npu`..`ultra`） |
| `/admin/models` | GET | 查询并驻模型清单、Slot 状态与 UMA 内存遥测 |
| `/admin/catalog` | GET | 扫描本地模型库并自动配对 `mmproj` / draft sidecar |
| `/admin/load` / `/admin/eject` | POST | 在线热加载或平滑排空卸载模型 |
| `/admin/estimate` | POST | 试算加载所需内存（逐项列出）与会被卸载的模型；请求内容同 `/admin/load`。`device` 可为 `gpu`、`npu` 或 `fusion`（GPU 与 NPU 共同运行，需模型支持） |
| `/admin/default` | POST | 动态切换默认主模型（`{"id": "<model-id>"}`） |
| `/admin/settings`、`/admin/mcp/schema` | GET / POST | 读写 `server_config.json` 与获取 MCP 第 2 层参数结构表 |

```sh
# 动态热加载第二颗模型（设置 allow_evict: false 确保不踢除现有模型）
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

# 同一端口 (:8741) 调用已加载的模型
curl http://localhost:8741/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "mbufo-qwen3.8-flash-next", "messages": [{"role": "user", "content": "请用一句话自我介绍。"}]}'

curl http://localhost:8741/admin/default -H "Content-Type: application/json" -d '{"id": "qwen3.8-27b"}'
curl http://localhost:8741/admin/models
curl http://localhost:8741/admin/eject -H "Content-Type: application/json" -d '{"id": "qwen3.8-27b"}'
```

---

## 3. 配置 MCP Server（`mbufo-mcp` ＋ `Settings > 🧩 MCP Server`）

MBufo 通过 `mbufo-mcp` 将非大脑的“器官模型”（生图、TTS、ASR、Vision、OCR、Embedding、Rerank、Decision）包装为 MCP Tools。大脑（Chat LLM）**刻意不开放为 tool**，避免大脑反过来调用自己。

### 3.1 在 `/admin` 开启与调整配置

1. 打开 `http://<host>:8741/admin` → 点击右上 **⚙ Settings** → 切换至 **🧩 MCP Server** 标签页。
2. **Enable MCP Server** 默认开启（状态持久化在 `server_config.json` 的 `mcp.enabled`）。
3. 配置顶端 **Streamable HTTP** 连接栏：
   - **MCP Server URL**（只读）：显示 `http://<host>:8742/mcp`（可点击 **📋 Copy** 复制）。
   - **Auth Header**（选填）：例如 `Authorization: Bearer <token>` 或纯 `<token>`，留空表示局域网内免鉴权。
   - **Timeout (s)**：`10–3600` 秒（默认 `660`，生图需要较长超时）。修改后点击 **💾 Save** 保存。
4. **实时器官绑定（Non-Persistent）**：
   - `Vision / OCR`、`Image Generation`、`TTS`、`ASR`、`Embedding (Text)`、`Image Embedding`、`Rerank`、`Decision` 会实时反映当前已加载模型。
   - 在下拉菜单选择尚未加载的模型时，会先检查剩余安全 RAM/VRAM，足够即触发实时加载、不足则红字警示；MCP tool 调用本身永远不会强制偷载模型。
5. **每张模型卡默认参数调优（`⚙ Params` / `mcp.organs`）**：
   - 在有第 2 层参数的器官行（`Image Generation`、`TTS`、`ASR`、`Vision / OCR`）点击 **⚙ Params**，可针对该能力下**每一张模型卡**独立配置调用默认值（例如 FLUX 的 `steps=4, guidance_scale=2.5`、Z-Image 的 `steps=9`、TTS 的 `language`／`seed`／`greedy`、ASR 的 `language`／`response_format`、Vision 的 `max_tokens`）。
   - 表单控件完全由 `/admin/mcp/schema`（单一真源 `mbufo_mcp/organs/params.py` → `params.schema.json`）动态生成；保存时 C++ 后端同步校验类型与范围并写入 `server_config.json["mcp"]["organs"]`。
   - 大脑（LLM）调用时看不到也无法覆盖这些第 2 层参数；Admin 修改后无需重启 MCP，下一次调用立即生效。

### 3.2 启动 MCP Server 进程

Server 源码在 [`tools/mbufo-mcp`](../tools/mbufo-mcp/README.md)。首次使用先执行 `python -m venv .venv`，再用该环境的解释器安装 `requirements.txt`（Linux 为 `.venv/bin/python`，Windows 为 `.venv\Scripts\python.exe`）。

- **Streamable HTTP 模式（`:8742/mcp`，推荐远程与多客户端共享）**：
  ```sh
  /path/to/mbufo-mcp/.venv/bin/python /path/to/mbufo-mcp/run_server.py --http --host 0.0.0.0 --port 8742
  ```
  健康检查：`curl http://127.0.0.1:8742/health`。生产环境建议通过 `mbufo-mcp.service` 开机常驻。
- **Stdio 模式（本地子进程拉起）**：
  ```sh
  /path/to/mbufo-mcp/.venv/bin/python /path/to/mbufo-mcp/run_server.py
  ```

### 3.3 接入 MCP 客户端

**Streamable HTTP（DSH / OpenCode / 支持 Streamable HTTP 的 MCP 客户端）**：
- URL：`http://<host>:8742/mcp`
- 若 `/admin` 配置了 `Auth Header`，请在客户端带上对应 Header（例：`Authorization: Bearer <token>`）
- 建议调用超时：`660000` ms（`660` 秒）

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

## 4. Agent 客户端配置（大脑连接与防重复循环规范）

将 OpenCode、DSH、Codex、Cline 等 Agent 接入 MBufo LLM 端点（`http://<host>:8741/v1`）时，**切勿在客户端写死 `presence_penalty: 0` 或 `top_p: 0.95`**，否则会覆盖引擎在关闭思考模式下的防循环采样预设。

完整配置教程、Thinking 字段对照与各客户端范例请见：**[Agent 客户端配置指南](AGENT_CLIENTS.zh-CN.md)**。
