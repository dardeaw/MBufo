# HTTP Server Reference

MBufo serves an OpenAI-compatible HTTP server, `/admin` console, and MCP endpoint from a single executable. This documentation is organized by topic for easier browsing.

| Guide | Contents |
| --- | --- |
| [Architecture & Request Model](server/architecture.md) | Purpose, implementation, single-executable config, process/state ownership, internal request model |
| [Endpoints & API Adapters](server/endpoints.md) | Endpoint set, Responses API subset, Chat Completions adapter, model discovery, errors |
| [Security & Lifecycle](server/security-and-lifecycle.md) | Authentication, network exposure, lifecycle, and limits |
| [Metrics, Logs & Checks](server/operations.md) | Metrics, troubleshooting logs, and focused verification checks |

See also: [Setup, /admin & MCP](RECOMMENDED_CONFIG_AND_SETUP.md) · [CLI Reference](CLI.md)
