# GPU Mode Panel (NOBARA-PC / RX 9070)

Web control panel (`:8899`) that switches one GPU between three mutually
exclusive modes: **Game** (gamescope + Sunshine), **strata LLM** (`:8081`),
and **ComfyUI** (`:8188`).

## Strata model switching

The strata card has a **model selector**. Switching models **ejects the old
model first** — all strata services are stopped, leftover `serve.server` /
engine processes are killed and waited on until gone (VRAM/RAM released) —
then the selected model's service is started and the panel waits for
`/health` `loaded:true` before reporting ready.

Models are registered in `MODELS` in `server.py`. Each entry has a systemd
user service and a list of files that must exist; models with missing files
are shown **disabled** in the UI and rejected by `POST /switch`.

| id | Model | Service | Notes |
| --- | --- | --- | --- |
| `qwen4-35b-mxfp4` | Qwen4-35B-A3B MXFP4 | `strata-qwen4-35b.service` | prod v0.8.0, MTP + vision, 262k |
| `jamesrogers-mxfp4` | Qwen3.8 Flash Next MXFP4 (jamesrogers) | `strata-jamesrogers.service` | ngramQ8-NextN gguf, no-MTP |
| `nemochonk-nano-95b` | NemoChonk-Nano-95B-A7B (Mistral 5) | `strata-nemochonk.service` | Ultra `.strata` pack, DMTP5 + vision, 262k; first prefill is slow while experts stream in |
| `tsaipifong-mxfp4` | Qwen3.8 Flash Next MXFP4 (tsaipifong) | `strata-mxfp4.service` | currently unavailable: `packs/tsaipifong-mxfp4` missing on .67 |

## Files

- `server.py` — the panel (HTTP API: `GET /`, `GET /status`, `POST /switch`
  with `{mode, model}`).
- `strata-on.sh` — installed as `~/.local/bin/strata-on.sh`; takes an
  optional model id argument, ejects all strata services, starts the target
  service and waits for it to load.

## Deployment (.67)

```sh
# panel
systemctl --user enable --now gpu-mode-panel.service   # serves :8899
# strata model services are started on demand by strata-on.sh (not enabled)
systemctl --user daemon-reload
```

Paths in `MODELS` checks and the systemd units are absolute
(`/home/nobara-user/...`); adjust them when deploying to another host.
