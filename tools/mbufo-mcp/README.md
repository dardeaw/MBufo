# mbufo-mcp

MCP thin layer over MBufo's organ endpoints (`image`, `ocr`, `vision`, `tts`, `asr`, `embed`, `rerank`, `decide`, `status`). LLM is the brain; small models are organs; this server is the nervous system. Chat models are **not** exposed as tools — they appear only in `mbufo_status`.

See also:
- [MBufo Setup, `/admin` & MCP Guide (EN)](../../docs/RECOMMENDED_CONFIG_AND_SETUP.md) · [繁體中文](../../docs/RECOMMENDED_CONFIG_AND_SETUP.zh-Hant.md) · [简体中文](../../docs/RECOMMENDED_CONFIG_AND_SETUP.zh-CN.md)
- [Model Catalog](../../docs/MODEL_CATALOG.md) · [Agent Clients](../../docs/AGENT_CLIENTS.md)

## Layout (decoupled by design)

```
mbufo_mcp/
  config.py      settings resolution (server_config.json mcp block > env > defaults)
  backend.py     ONLY module that talks HTTP to mbufo
  registry.py    loaded-model merge (/v1/models + /admin/models) + selection policy
  media.py       temp-file store (tmp only, never workspace)
  context.py     per-call dependency bundle (settings/backend/index/chosen/temp/card_params)
  validate.py    argument validation helpers
  errors.py      ToolError taxonomy (expected failures -> is_error results)
  server.py      MCP wire + dispatch (stdio + Streamable HTTP /mcp)
  organs/
    params.py    SINGLE source of truth for layer-2 per-card parameter defaults
    *.py         one module per organ: status/image/ocr/vision/transcribe/speak/embed/rerank/decide/video(reserved)
params.schema.json  exported from organs/params.py for Admin UI & /admin/settings validation
run_server.py       entry point (stdio default, or --http --host 0.0.0.0 --port 8742)
```

## Run

```bash
# Streamable HTTP (recommended; exposes /mcp and /health)
.venv/bin/python run_server.py --http --host 0.0.0.0 --port 8742

# Stdio subprocess
.venv/bin/python run_server.py
```

On Windows the interpreter is `.venv\Scripts\python.exe`; set `PYTHONUTF8=1`.

Requires Python 3.11+ with `mcp`, `httpx`, `starlette`, and `uvicorn` installed inside `.venv`.

Env (optional): `MBUFO_BASE_URL` (default `http://127.0.0.1:8741`), `MBUFO_API_KEY`, `MBUFO_CONFIG_FILE`, `MBUFO_MCP_TMPDIR`, `MBUFO_MCP_ENABLE_VIDEO` (default false).

## Admin Settings & Layer-2 Card Params

`server_config.json` stores `mcp` settings editable via **Settings > 🧩 MCP Server** in `/admin`:

```json
{
  "mcp": {
    "enabled": true,
    "auth_header": "",
    "timeout_sec": 660,
    "http_port": 8742,
    "organs": {
      "image_generation": {
        "flux2-klein-4b-npu": { "steps": 4, "guidance_scale": 2.5 }
      }
    }
  }
}
```

- Organ model assignment in `/admin` is **live & non-persistent** (never force-loads on tool calls).
- Per-card `organs[capability][model_id]` defaults are driven dynamically by `params.schema.json` (`GET /admin/mcp/schema` + `POST /admin/settings` validation) and applied immediately without restarting `mbufo-mcp`.
- To regenerate `params.schema.json` after editing `mbufo_mcp/organs/params.py`:
  ```bash
  .venv/bin/python -m mbufo_mcp.organs.params params.schema.json
  ```
