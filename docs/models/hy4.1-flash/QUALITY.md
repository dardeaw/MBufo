# Hy4.1-Flash Quality & Verification

## Retained MBufo verification

- Model: `Hy4.1-Flash`
- Engine: `hy4_flash`
- Entry: `0078e9d2b70ff2d3f8bb8325d3e5ebfac9b1eb2dccf8a2a6fd21856a69a48ba3`
- Recorded: 2026-12-28T11:25:36.310579+00:00
- Build: a843745ec9083b55e9e6dc59f8f2f893abaf3f6a+isolated-0404beff241c821f235ad3421eeb00d4e38510f34f5218a72d23119702fc056f
- Environment: `{"binary_sha256": "0404beff241c821f235ad3421eeb00d4e38510f34f5218a72d23119702fc056f", "device": "AMD Strix Halo gfx1151", "disk_cache": "enabled", "kv_quant": "f16", "port": 51553, "rocm": "7.2.4", "sessions": 1, "speculative": "dspark"}`
- Evidence: `/home/dardeaw/hy4-f16-a843745-20261228T191955+0800/hy4_flash.json` (sha256 `b28bcc5a6bb455b8b708ca4f8acb209cee1a08084f3b9427db5d84219e756128`)
- Conclusion: **passed**; this entry is append-only and does not replace earlier observations.
- Required suites: discovery, text, tools, cache, vision, draft, admin — all `PASS`.
- Source card: [`../hy4-flash/QUALITY.md`](../hy4-flash/QUALITY.md)
- JSONL ledger: [`../hy4-flash/quality.jsonl`](../hy4-flash/quality.jsonl)

This model-card entry point references the retained evidence above; it does not replace
the append-only card or ledger.
