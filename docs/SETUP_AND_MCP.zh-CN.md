# MBufo 启动、`/admin` 控制台、MCP Server 与 Agent 配置指南

> [English Version](SETUP_AND_MCP.md) · [繁體中文版](SETUP_AND_MCP.zh-Hant.md) · **简体中文版**  
> 返回 [README](../README.zh-CN.md) · 延伸阅读：[模型清单与量化格式](MODEL_CATALOG.zh-CN.md) · [Agent 客户端配置指南](AGENT_CLIENTS.zh-CN.md) · [HTTP API 规范](SERVER.md) · [CLI 命令行指南](CLI.md)

本文件整合启动 MBufo 服务、进入与操作 `/admin` 控制台、启用 MCP Server（含动态器官绑定与每张模型卡默认参数调优），以及 Agent 客户端接入的完整步骤。

---

## 1. 启动推理服务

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
| `/v1/audio/transcriptions` | POST | 语音转文字 ASR（`whisper-turbo-npu`、`qwen3-asr-1.7b-npu`） |
| `/v1/audio/speech` | POST | 文字转语音 TTS（`qwen3-tts-1.7b-npu`） |
| `/v1/ocr`、`/v1/vision` | POST | NPU OCR（`ppocrv5-npu`、`got-ocr2-npu`）与视觉问答（`qwen3-vl-2b-npu`、`internvl2.5-1b-npu`） |
| `/v1/systemone` | POST | 轻量 D3 决策分类（`d3-lite-npu`..`ultra`） |
| `/admin/models` | GET | 查询并驻模型清单、Slot 状态与 UMA 内存遥测 |
| `/admin/catalog` | GET | 扫描本地模型库并自动配对 `mmproj` / draft sidecar |
| `/admin/load` / `/admin/eject` | POST | 在线热加载或平滑排空卸载模型 |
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
2. 勾选 **Enable MCP Server**（默认关闭；状态持久化在 `server_config.json` 的 `mcp.enabled`）。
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
