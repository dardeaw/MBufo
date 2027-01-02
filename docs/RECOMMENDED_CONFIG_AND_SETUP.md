# MBufo Recommended Configuration, Startup Modes (Linux & Windows), `/admin` Control Plane, MCP Server & Agent Setup Guide

> **English** · [繁體中文版](RECOMMENDED_CONFIG_AND_SETUP.zh-Hant.md) · [简体中文版](RECOMMENDED_CONFIG_AND_SETUP.zh-CN.md)  
> Back to [README](../README.md) · See also: [Model Catalog](MODEL_CATALOG.md) · [Agent Clients](AGENT_CLIENTS.md) · [HTTP API Contract](SERVER.md) · [CLI Reference](CLI.md)

This guide covers everything needed to start MBufo, enter and manage the `/admin` Web UI, expose organ capabilities via MCP Server, and connect coding agents cleanly.

---

## 0. Recommended Configuration by Chip & Memory (Read This First)

**24 GB / 32 GB is a floor, not a guarantee.** A 24 GB or 32 GB UMA machine
is *not* automatically able to run every model in this guide: the binding
constraint is total unified memory shared by Windows/Linux, the desktop,
the model weights, KV cache, and any co-resident NPU/GPU organs. The
262144-context, multi-session examples in §1 are Strix Halo (128 GB class)
figures — on 24/32 GB systems they will OOM. Pick a row below first, then
use the startup command for that tier.

| Chip | GPU | Windows NPU build (supported) | Windows HIP build (LLM, experimental) | UMA RAM |
|---|---|---|---|---|
| Strix Halo (Ryzen AI Max) | gfx1151 | Supported | Experimental (TheRock gfx1151) | 64 GB min, 128 GB recommended |
| Strix Point (Ryzen AI 9 HX 3xx) | gfx1150 | Supported | Experimental (TheRock gfx1150) | **24 GB min, 32 GB recommended** |
| Gorgon Point (2026 refresh) | gfx115x (RDNA 3.5) | Expected (same path as Strix Point, unverified) | Experimental (unverified) | **24 GB min, 32 GB recommended** |
| Kraken Point (Ryzen AI 7 350 class) | gfx1152 | Supported | Experimental (TheRock gfx1152) | **24 GB min, 32 GB recommended** |
| Medusa Point (Zen 6, Ryzen AI 500) | Expected gfx1153 | Unverified | Unverified | Unverified (plan on 24 GB min) |

Chip auto-detection in CMake currently covers Strix Halo / Strix Point /
Kraken Point only; Medusa Point (and other unknown CPUs) fall back to the
Strix Halo default, so a self-built binary for those chips needs explicit
`-DMBUFO_TARGET_CHIP=` / `-DCMAKE_HIP_ARCHITECTURES=` overrides. The
supported Windows configuration remains **NPU-only** (`windows-npu`); the
Windows HIP build (`windows-hip`, TheRock) is experimental — see
[WINDOWS_NPU_PORT.md](WINDOWS_NPU_PORT.md).

**Limited-memory LLM recommendation (24/32 GB): use Neutrino-2 packed +
Eagle3.** Neutrino-2 (26.4B looped MoE, trellis-packed experts) is ~6.0 GB
plus a ~245 MB Eagle3 draft, and on `src/models/inkling` it needs no engine
rewrite to serve — dense and packed share the `inkling2` loader, the packed
path only adds the trellis codec/kernels. For the best agent experience in
limited memory start with the packed GGUF at `-c 32768 -j 1 --kv-quant q8`
(§1.2 Windows example); 32 GB buys longer contexts (64K+) and co-residency
with NPU organs. Do not start a 24 GB machine on a dense 27B-class GGUF.
Caveats: Neutrino-2 is **text-only** (vision/audio stay on the NPU organs —
the original Inkling-2-Mini backbone expands NVFP4 experts to ~30 GB VRAM
at load and does not fit 24/32 GB either), and its weights are obtained
from Fermion Research under the Fermion Community License 1.1; MBufo
distributes the engine only, no weights.

**Windows prerequisites for a blank system:** install the AMD Chipset
driver (provides the NPU `kipudrv` driver) and AMD Software: Adrenalin,
reboot, and confirm `NPU Compute Accelerator Device` is healthy in Device
Manager. **HRX needs no installer** — `hrx.dll` (the FastFlow SDK user-mode
runtime over the MCDM driver) ships beside `mbufo.exe` in the Windows
release zip (CMake stages it next to the exe); do not install XRT or the
Windows ML / VitisAI execution provider for MBufo, and do not copy
`hrx.dll` into `System32`. If a self-built exe complains about
`MSVCP140.dll`, install `Microsoft.VCRedist.2015+.x64`
(`winget install Microsoft.VCRedist.2015+.x64`). Python is needed only for
the MCP bridge (§3), never for the core executable; a release user needs
no CMake/Ninja/vcpkg/MinGW/MSVC.

---


## 1. Startup Modes

### Linux

### Option A: Single Primary Model

```sh
./build/release/mbufo serve llm \
  --model models/qwen3.8-rocmfp4/v2q8k/Qwen3.8-Flash-Next-ROCmFP4-FAST-v2q8k.gguf \
  --mmproj models/qwen3.8-flash-next/mmproj-BF16.gguf \
  --mtp-model models/qwen3.8-flash-next/MTP/agentionai-MTP-Q8_0.gguf \
  --speculative mtp --think off \
  --served-model-name mbufo-qwen3.8-flash-next \
  --sessions 2 -c 262144 --kv-quant q8 -p 8741
```

### Option B: Multi-Model Co-Residency (`--multi-model` + `/admin`)

```sh
# 1. Start with a primary model + enable multi-model router & /admin UI on :8741
./build/release/mbufo serve llm --multi-model \
  --model models/qwen3.8-rocmfp4/v2q8k/Qwen3.8-Flash-Next-ROCmFP4-FAST-v2q8k.gguf \
  --mmproj models/qwen3.8-flash-next/mmproj-BF16.gguf \
  --mtp-model models/qwen3.8-flash-next/MTP/agentionai-MTP-Q8_0.gguf \
  --speculative mtp --think off \
  --served-model-name mbufo-qwen3.8-flash-next \
  --sessions 2 -c 262144 --kv-quant q8 -i 0.0.0.0 -p 8741

# 2. Zero-VRAM standby mode (no initial model; load everything from http://<host>:8741/admin)
MBUFO_MODELS_DIR=/path/to/models ./build/release/mbufo serve llm --multi-model -i 0.0.0.0 -p 8741
```

Key flags & environment variables:
- `--multi-model`: enables co-resident GPU/NPU/sidecar model hosting and `/admin` control plane.
- `-c 262144 --kv-quant q8`: default context & KV cache quantization (`k8v4`, `k4v8`, `q4` are also selectable in `/admin` / `server_config.json`).
- `--cache-disk <dir> --cache-disk-bytes <bytes>`: persistent prompt KV disk cache.
- `MBUFO_MODELS_DIR`: root folder scanned by `/admin/catalog`.
- `MBUFO_CONFIG_FILE`: path to persistent `server_config.json` (default `~/.config/mbufo/server_config.json`).
- `MBUFO_MULTI_SAFETY_MIB`: UMA safety reserve before LRU eviction (default `2048` MiB).

For production persistence across reboots, run MBufo via systemd (`mbufo.service`) and enable it (`systemctl enable --now mbufo`). Models pinned with **Auto-Load on Startup** in `/admin` are saved to `server_config.json` (`startup_models`) and restored automatically on restart.

### Windows (release zip — no compiler needed)

Do **not** build from source for a normal install. Download the Windows
release zip from the project's GitHub Releases, extract it to a plain
ASCII path (e.g. `C:\mbufo` — avoid non-ASCII profile paths), and run the
exe from there. The zip bundles everything the exe needs beside it:
`hrx.dll` (NPU runtime, see §0), `libopenblas.dll` (CPU fallback GEMM),
the MinGW or MSVC runtime DLLs, and `mbufo-tray.exe`. The `windows-npu`
zip serves the NPU organs (ASR/TTS/vision/OCR/image/D3) plus CPU host ops;
serving a GPU chat LLM on Windows additionally needs the experimental
`windows-hip` build, where `--backend gpu` fails fast on the NPU build by
design. Building from source (CMake/vcpkg/MinGW or TheRock) is documented
in [WINDOWS_NPU_PORT.md](WINDOWS_NPU_PORT.md) for developers only.

```powershell
# Permanent per-user environment (survives reboot), then a fresh terminal:
[Environment]::SetEnvironmentVariable('MBUFO_MODELS_DIR', 'C:\mbufo\models', 'User')
$env:MBUFO_MODELS_DIR = 'C:\mbufo\models'

# B1. Zero-model standby: browse /admin to hot-load models.
#     Double-clicking mbufo-tray.exe does the same and leaves a tray icon;
#     mbufo-tray.ini beside it can override port= / serve_args=.
.\mbufo.exe serve llm --multi-model -i 127.0.0.1 -p 8741

# B2. Limited-memory LLM (24/32 GB): Neutrino-2 packed + Eagle3 (windows-hip build).
.\mbufo.exe serve llm --model C:\mbufo\models\neutrino-2\neutrino-2-packed.gguf `
  --speculative dspark --dspark-model C:\mbufo\models\neutrino-2\neutrino-2-draft.gguf `
  -d 4 -c 32768 --kv-quant q8 -j 1 -p 8741
```

Pin the config file explicitly on Windows (e.g.
`$env:MBUFO_CONFIG_FILE = "$env:APPDATA\mbufo\server_config.json"`) so
`startup_models` auto-load pins survive across restarts. If the first run
is blocked by the firewall prompt, allow port 8741 (and 8742 for MCP, §3);
on a silent machine run
`New-NetFirewallRule -DisplayName mbufo -Direction Inbound -LocalPort 8741,8742 -Protocol TCP -Action Allow`.
For reboot persistence use the tray launcher or a Task Scheduler
*At logon* task pointing at `mbufo-tray.exe` — then verify after an actual
reboot that `http://localhost:8741/admin` answers; a manually started
process that dies at logoff is not a persistent setup. Preflight checks:
`fastflow probe` (bundled for diagnosis) must report the NPU healthy, and
`curl http://localhost:8741/admin/models` must answer once the server is up.

MCP on Windows (§3): create the bridge venv with
`py -m venv .venv`, install with `.\.venv\Scripts\python -m pip install -r requirements.txt`,
and run `.\.venv\Scripts\python run_server.py --http --host 127.0.0.1 --port 8742`
(or the stdio form with the same `.venv\Scripts\python.exe` path in your
agent client's MCP config).

### Fusion mode (GPU + NPU, experimental)

Fusion runs one model on the GPU and NPU together. It currently works on
Windows only. Pick **GPU + NPU (Fusion)** in the `/admin` load dialog, which
offers it for models that support it, or start with `--device fusion`. It needs:

1. A healthy NPU driver (§0).
2. A build with the GPU and NPU backends, compiled with the XRT SDK present
   (`-DMBUFO_XRT_DIR=...`; not MinGW).
3. The NPU kernel files `flm_i8_bf16.xclbin` and `flm_i8_bf16_*.bin`. MBufo does
   not distribute them. Put them in a `fusion_i8_bf16` folder and point
   `MBUFO_NPU_KERNELS_DIR` at its parent:

```powershell
# Permanent for this user (survives reboot); then open a new terminal.
[Environment]::SetEnvironmentVariable("MBUFO_NPU_KERNELS_DIR", "C:\mbufo\npu-kernels", "User")
```

If something is missing, the load fails and names it; it never falls back to
the GPU alone.

---


---

## 2. Entering & Using `/admin` Control Plane

Open **`http://<host>:8741/admin`** in your browser (local: `http://localhost:8741/admin`).

### Built-in `/admin` Features
- **Sticky Unified Memory & VRAM Gate**: Live Strix Halo UMA breakdown (per-model footprint, KV/system pools, safety reserve) and hover preview showing whether a catalog model fits alongside loaded models or requires LRU eviction.
- **Configure & Hot-Load (`⚡ Load` / `⚙ Configure`)**: Set `context`, `sessions`, `kv_cache_quant`, `device` (`NPU` / `GPU`), `Thinking / Reasoning` overrides, `Auto-Load on Startup`, or `Primary Default`.
- **Live Session Slot Telemetry**: Inspect active slots (`BUSY` / `IDLE`, cached tokens, idle time), switch Primary Default, or gracefully eject models (in-flight requests drain before freeing memory).
- **Local Catalog & HuggingFace Browser**: Auto-discovers GGUFs, NPU engines, Vision `mmproj`, and `MTP`/`DFlash2` sidecars; browse/download HuggingFace files from **Downloading**.
- **Settings & Storage (`⚙ Settings`)**:
  - **Default Model**: manage `startup_models` auto-load pins & primary default across reboots.
  - **Router Port**: persistent listening port.
  - **Passwords & Auth**: enable Web UI login gate (`/admin/*`) and/or `/v1/*` API Bearer auth.
  - **Disk Cache**: inspect & prune cached KV states.
  - **🧩 MCP Server**: configure the MCP HTTP bridge, live organ bindings, and per-card Layer-2 parameters (§3 below).

### API Endpoints & Multi-Model `curl` Examples

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/admin` | GET | Embedded Multi-Model Web UI Dashboard & Live Playground |
| `/v1/chat/completions` | POST | OpenAI Chat completions (routes by `"model"` ID/alias or falls back to Primary) |
| `/v1/messages` | POST | Anthropic Messages API (routes by `"model"` ID/alias or falls back to Primary) |
| `/v1/embeddings` | POST | Text & image embeddings (`bge-m3`, `EmbeddingGemma 2`, `SigLIP`) |
| `/v1/reranking` | POST | Cross-encoder reranking (`bge-reranker-v2-m3`, `Qwen3-Reranker`) |
| `/v1/images/generations`, `/edits` | POST | Image generation & editing (`flux2-klein-4b-npu`, `z-image-turbo-npu`, `qwen-image`) |
| `/v1/audio/transcriptions` | POST | ASR speech-to-text (`whisper-turbo-npu`, `cohere-transcribe-2-nano-npu`, `qwen3-asr-1.7b-npu`) |
| `/v1/audio/speech` | POST | TTS speech synthesis (`qwen3-tts-1.7b-npu`) |
| `/v1/ocr`, `/v1/vision` | POST | NPU OCR (`ppocrv5-npu`, `got-ocr2-npu`) & Vision QA (`qwen3-vl-2b-npu`, `internvl2.5-1b-npu`) |
| `/v1/systemone` | POST | Lightweight D3 decision classification (`d3-lite-npu`..`ultra`) |
| `/admin/models` | GET | Co-resident models, session slots, and UMA memory telemetry |
| `/admin/catalog` | GET | Local model catalog with paired `mmproj` / draft sidecars |
| `/admin/load` / `/admin/eject` | POST | Hot-load or gracefully drain & unload a model |
| `/admin/estimate` | POST | Expected memory of a load, itemised, and the models it would eject; takes the `/admin/load` body. `device` is `gpu`, `npu` or `fusion` (GPU and NPU together, where the model supports it) |
| `/admin/default` | POST | Switch primary default model (`{"id": "<model-id>"}`) |
| `/admin/settings`, `/admin/mcp/schema` | GET / POST | Persistent `server_config.json` settings & MCP Layer-2 parameter schema |

```sh
# Hot-load a secondary model without evicting existing ones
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

# Query co-resident models on the same port (:8741)
curl http://localhost:8741/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "mbufo-qwen3.8-flash-next", "messages": [{"role": "user", "content": "Hello!"}]}'

curl http://localhost:8741/admin/default -H "Content-Type: application/json" -d '{"id": "qwen3.8-27b"}'
curl http://localhost:8741/admin/models
curl http://localhost:8741/admin/eject -H "Content-Type: application/json" -d '{"id": "qwen3.8-27b"}'
```

---

## 3. MCP Server Setup (`mbufo-mcp` + `Settings > 🧩 MCP Server`)

MBufo exposes its non-chat "organ" models (Image Generation, TTS, ASR, Vision, OCR, Embedding, Rerank, Decision) as MCP tools via `mbufo-mcp`. Chat LLMs are **intentionally excluded** as tools (the calling LLM is already the brain).

### 3.1 Enable & Configure in `/admin`

1. Open `http://<host>:8741/admin` → **⚙ Settings** → **🧩 MCP Server**.
2. **Enable MCP Server** is on by default (persisted as `mcp.enabled` in `server_config.json`).
3. Configure the top **Streamable HTTP** bar:
   - **MCP Server URL** (read-only): `http://<host>:8742/mcp` (click **📋 Copy**).
   - **Auth Header** (optional): e.g. `Authorization: Bearer <token>` or bare `<token>`. Leave blank for open LAN access.
   - **Timeout (s)**: `10–3600` seconds (default `660`; image generation needs >60s). Click **💾 Save**.
4. **Live Organ Binding** (non-persistent):
   - Organ slots dynamically reflect currently loaded models across `Vision / OCR`, `Image Generation`, `TTS`, `ASR`, `Embedding (Text)`, `Image Embedding`, `Rerank`, and `Decision`.
   - Selecting an unloaded model checks Safe RAM/VRAM first and hot-loads it if memory suffices (or warns if insufficient). MCP never auto-loads models on tool calls.
5. **Per-Card Parameter Defaults (`⚙ Params` / `mcp.organs`)**:
   - Click **⚙ Params** on supported organ rows (`Image Generation`, `TTS`, `ASR`, `Vision / OCR`) to tune card-specific call defaults (e.g., FLUX `steps=4, guidance_scale=2.5` vs Z-Image `steps=9`, TTS `language` / `seed` / `greedy`, ASR `language` / `response_format`, Vision `max_tokens`).
   - Controls are dynamically rendered from `/admin/mcp/schema` (backed by `mbufo_mcp/organs/params.py` → `params.schema.json`), validated on save, and persisted under `server_config.json["mcp"]["organs"][capability][model_id]`.
   - The LLM never sees or overrides these Layer-2 parameters; edits take effect on the very next tool call without restarting MCP.

### 3.2 Running the MCP Server Process

The server lives in [`tools/mbufo-mcp`](../tools/mbufo-mcp/README.md). Create its environment once: `python -m venv .venv`, then install `requirements.txt` with that interpreter (`.venv/bin/python`, or `.venv\Scripts\python.exe` on Windows).

- **Streamable HTTP service (`:8742/mcp`, recommended for remote/local agents)**:
  ```sh
  /path/to/mbufo-mcp/.venv/bin/python /path/to/mbufo-mcp/run_server.py --http --host 0.0.0.0 --port 8742
  ```
  Verify health with `curl http://127.0.0.1:8742/health`. In production, keep it enabled via `mbufo-mcp.service`.
- **Stdio mode (local subprocess)**:
  ```sh
  /path/to/mbufo-mcp/.venv/bin/python /path/to/mbufo-mcp/run_server.py
  ```

### 3.3 Connecting MCP Clients

**Streamable HTTP (DSH / OpenCode / any MCP HTTP client)**:
- URL: `http://<host>:8742/mcp`
- Optional header (if `Auth Header` is set in `/admin`): `Authorization: Bearer <token>`
- Recommended tool timeout: `660000` ms (`660` s)

**Local Stdio (DSH `cordis.patch.yml`)**:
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

**Local Stdio (OpenCode `opencode.jsonc`)**:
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

## 4. Agent Client Configuration (LLM Endpoint & Anti-Loop Rules)

When connecting coding agents (OpenCode, DSH, Codex, Cline, etc.) to MBufo's LLM API (`http://<host>:8741/v1`), **do not pin sampling defaults like `presence_penalty: 0` or `top_p: 0.95`**, or you will disable the engine's non-thinking anti-repetition presets.

See the complete guide: **[Configuring Agent Clients](AGENT_CLIENTS.md)**.
