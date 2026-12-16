#include "src/cli/serve/model_admin_ui.hpp"

namespace mbufo::server {

// Materialized from ui/model_admin.html.
const std::string_view kModelAdminUiHtml = R"MBUFO_UI(<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MBufo Router & Multi-Model Control Plane (:8741)</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0b0e14;
      --panel: #131822;
      --panel-alt: #1a2130;
      --border: #263044;
      --text: #e6edf3;
      --muted: #8b949e;
      --accent: #3b82f6;
      --accent-hover: #2563eb;
      --green: #10b981;
      --amber: #f59e0b;
      --red: #ef4444;
      --purple: #8b5cf6;
      --cyan: #06b6d4;
      --font: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans TC", sans-serif;
      --mono: "JetBrains Mono", "Fira Code", Consolas, monospace;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    html {
      height: 100%;
      overflow: hidden;
    }
    body {
      background: var(--bg);
      color: var(--text);
      font-family: var(--font);
      font-size: 14px;
      line-height: 1.5;
      height: 100vh;
      height: 100dvh;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }
    header {
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      padding: 10px 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-shrink: 0;
      z-index: 20;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .brand-logo {
      width: 34px;
      height: 34px;
      border-radius: 8px;
      background: linear-gradient(135deg, var(--accent), var(--purple));
      display: flex;
      align-items: center;
      justify-content: center;
      font-weight: 800;
      font-size: 16px;
      color: #fff;
      box-shadow: 0 2px 10px rgba(59,130,246,0.35);
    }
    .brand h1 {
      font-size: 16px;
      font-weight: 700;
      letter-spacing: 0.2px;
    }
    .brand-sub {
      font-size: 12px;
      color: var(--muted);
    }
    .header-actions {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      background: rgba(16, 185, 129, 0.12);
      color: var(--green);
      border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .status-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: currentColor;
      box-shadow: 0 0 8px currentColor;
    }
    .container {
      width: 100%;
      max-width: 1480px;
      margin: 0 auto;
      padding: 12px 24px 0;
      display: flex;
      flex-direction: column;
      gap: 12px;
      flex: 1 1 0%;
      min-height: 0;
      overflow: hidden;
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
    }
    .card-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 14px;
      gap: 12px;
      flex-wrap: wrap;
      flex-shrink: 0;
    }
    .card-title {
      font-size: 15px;
      font-weight: 700;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      padding: 2px 8px;
      border-radius: 6px;
      font-size: 11px;
      font-weight: 600;
      font-family: var(--mono);
      background: var(--panel-alt);
      color: var(--muted);
      border: 1px solid var(--border);
    }
    .badge-primary { background: rgba(59,130,246,0.15); color: #60a5fa; border-color: rgba(59,130,246,0.35); }
    .badge-green { background: rgba(16,185,129,0.15); color: #34d399; border-color: rgba(16,185,129,0.35); }
    .badge-amber { background: rgba(245,158,11,0.15); color: #fbbf24; border-color: rgba(245,158,11,0.35); }
    .badge-purple { background: rgba(139,92,246,0.15); color: #a78bfa; border-color: rgba(139,92,246,0.35); }
    .badge-cyan { background: rgba(6,182,212,0.15); color: #22d3ee; border-color: rgba(6,182,212,0.35); }
    .badge-red { background: rgba(239,68,68,0.15); color: #f87171; border-color: rgba(239,68,68,0.35); }
    .cap-pill {
      display: inline-flex;
      align-items: center;
      gap: 3px;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 10px;
      font-weight: 700;
      font-family: var(--mono);
      letter-spacing: 0.2px;
      flex-shrink: 0;
      border: 1px solid transparent;
    }
    .cap-chat   { background: rgba(59,130,246,0.18); color: #93c5fd; border-color: rgba(59,130,246,0.45); }
    .cap-decide { background: rgba(99,102,241,0.18); color: #a5b4fc; border-color: rgba(99,102,241,0.45); }
    .cap-embed  { background: rgba(16,185,129,0.18); color: #34d399; border-color: rgba(16,185,129,0.45); }
    .cap-rerank { background: rgba(245,158,11,0.18); color: #fbbf24; border-color: rgba(245,158,11,0.45); }
    .cap-vision { background: rgba(168,85,247,0.20); color: #d8b4fe; border-color: rgba(168,85,247,0.48); }
    .cap-audio  { background: rgba(236,72,153,0.20); color: #f472b6; border-color: rgba(236,72,153,0.48); }
    .cap-tools  { background: rgba(14,165,233,0.15); color: #7dd3fc; border-color: rgba(14,165,233,0.38); }
    .cap-spec   { background: rgba(6,182,212,0.18); color: #22d3ee; border-color: rgba(6,182,212,0.42); }

    /* LM Studio style Segmented Memory Bar */
    .mem-summary {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      margin-bottom: 8px;
      font-size: 13px;
      flex-wrap: wrap;
      gap: 8px;
    }
    .mem-bar-outer {
      width: 100%;
      height: 24px;
      background: #090c10;
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
      display: flex;
      position: relative;
    }
    .mem-seg {
      height: 100%;
      transition: width 0.3s ease;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 11px;
      font-family: var(--mono);
      font-weight: 600;
      color: #fff;
      overflow: hidden;
      white-space: nowrap;
      border-right: 1px solid rgba(0,0,0,0.4);
    }
    .mem-seg-preview {
      background: repeating-linear-gradient(
        45deg,
        rgba(245, 158, 11, 0.45),
        rgba(245, 158, 11, 0.45) 8px,
        rgba(245, 158, 11, 0.2) 8px,
        rgba(245, 158, 11, 0.2) 16px
      );
      border: 1px dashed var(--amber);
      color: #fde68a;
    }
    .mem-legend {
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      margin-top: 8px;
      font-size: 12px;
      color: var(--muted);
    }
    .mem-legend-item {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .mem-swatch {
      width: 10px;
      height: 10px;
      border-radius: 3px;
    }
    .gate-banner {
      margin-top: 8px;
      padding: 0 12px;
      border-radius: 8px;
      font-size: 12px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      height: 32px;
      min-height: 32px;
      max-height: 32px;
      white-space: nowrap;
      overflow: hidden;
      background: rgba(148, 163, 184, 0.06);
      border: 1px solid var(--border);
      color: var(--muted);
    }
    .gate-banner > span:first-child {
      flex: 1;
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .gate-banner > span:last-child {
      flex-shrink: 0;
      white-space: nowrap;
      font-family: var(--mono);
    }
    .mem-card-sticky {
      flex-shrink: 0;
      padding: 12px 18px;
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
    }

    /* Main Grid — viewport-docked 2-column layout (no outer double scrollbar) */
    .main-grid {
      display: grid;
      grid-template-columns: minmax(0, 46%) minmax(0, 54%);
      grid-template-rows: minmax(0, 1fr);
      gap: 16px;
      align-items: stretch;
      width: 100%;
      flex: 1 1 0%;
      min-height: 0;
    }
    .main-grid > .card {
      display: flex;
      flex-direction: column;
      min-width: 0;
      min-height: 0;
      max-width: 100%;
      width: 100%;
      height: 100%;
      overflow: hidden;
      padding: 14px 18px 0;
      border-bottom: none;
      border-bottom-left-radius: 0;
      border-bottom-right-radius: 0;
    }
    .main-grid > .card > .card-header {
      margin-bottom: 10px;
    }

    /* Active Models */
    .loaded-list {
      display: flex;
      flex-direction: column;
      gap: 12px;
      flex: 1 1 0%;
      min-height: 0;
      overflow-y: auto;
      overflow-x: hidden;
      scrollbar-gutter: stable;
      padding-right: 4px;
      padding-bottom: 16px;
    }
    .model-card {
      flex-shrink: 0;
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
      display: flex;
      flex-direction: column;
      gap: 10px;
      transition: border-color 0.2s;
    }
    .model-card.is-default {
      border-color: rgba(59, 130, 246, 0.55);
      box-shadow: inset 0 0 0 1px rgba(59, 130, 246, 0.2);
    }
    .model-top {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
    }
    .model-id {
      font-size: 15px;
      font-weight: 700;
      font-family: var(--mono);
      color: #fff;
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    .model-path {
      font-size: 11px;
      font-family: var(--mono);
      color: var(--muted);
      word-break: break-all;
      margin-top: 2px;
    }
    .model-meta {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      font-size: 12px;
      color: var(--muted);
    }
    .slots-bar {
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: nowrap;
      white-space: nowrap;
      overflow: hidden;
      background: rgba(0,0,0,0.25);
      padding: 6px 10px;
      border-radius: 6px;
      border: 1px solid rgba(255,255,255,0.05);
    }
    .slot-pill {
      font-family: var(--mono);
      font-size: 11px;
      padding: 2px 7px;
      flex: 0 0 auto;
      min-width: 96px;
      text-align: center;
      border-radius: 4px;
      background: #1f2937;
      color: #9ca3af;
      border: 1px solid #374151;
    }
    .slot-pill.busy {
      background: rgba(16, 185, 129, 0.2);
      color: #34d399;
      border-color: rgba(16, 185, 129, 0.5);
      animation: pulse 1.6s infinite;
    }
    @keyframes pulse {
      0%, 100% { opacity: 1; }
      50% { opacity: 0.6; }
    }
    .model-actions {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }

    /* Buttons & Inputs */
    button, .btn {
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      padding: 6px 12px;
      border-radius: 7px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: all 0.15s;
    }
    button:hover { background: #242f44; border-color: #3b4b6b; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-primary { background: var(--accent); border-color: var(--accent); color: #fff; }
    .btn-primary:hover { background: var(--accent-hover); border-color: var(--accent-hover); }
    .btn-danger { background: rgba(239,68,68,0.12); border-color: rgba(239,68,68,0.35); color: #f87171; }
    .btn-danger:hover { background: rgba(239,68,68,0.24); }
    .btn-sm { padding: 4px 9px; font-size: 11px; }

    input[type="text"], input[type="number"], select, textarea {
      background: #0d1117;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 7px 10px;
      font-size: 13px;
      font-family: var(--font);
      outline: none;
    }
    input:focus, select:focus, textarea:focus {
      border-color: var(--accent);
    }

    /* Catalog */
    .catalog-controls {
      display: flex;
      gap: 8px;
      margin-bottom: 8px;
      flex-wrap: wrap;
      flex-shrink: 0;
    }
    .catalog-controls input { flex: 1; min-width: 180px; }
    .filter-panel {
      background: #0c1017;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 8px 12px;
      margin-bottom: 10px;
      display: flex;
      flex-direction: column;
      gap: 8px;
      flex-shrink: 0;
    }
    .filter-row {
      display: flex;
      align-items: flex-start;
      gap: 10px;
    }
    .filter-row + .filter-row {
      padding-top: 9px;
      border-top: 1px dashed rgba(255, 255, 255, 0.08);
    }
    .filter-dim-label {
      font-size: 10px;
      font-weight: 700;
      font-family: var(--mono);
      text-transform: uppercase;
      letter-spacing: 0.6px;
      color: #64748b;
      min-width: 78px;
      padding-top: 5px;
      flex-shrink: 0;
      user-select: none;
    }
    /* Dimension 1: Capability & Modality Segmented Tabs */
    .cap-tabs {
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
      flex: 1;
    }
    .cap-tab {
      padding: 5px 11px;
      border-radius: 7px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      background: #151c28;
      border: 1px solid #263248;
      color: #cbd5e1;
      display: inline-flex;
      align-items: center;
      gap: 5px;
      transition: all 0.15s ease;
    }
    .cap-tab:hover {
      border-color: #475569;
      background: #1e293b;
      color: #fff;
    }
    .cap-tab .cap-cnt {
      font-family: var(--mono);
      font-size: 10px;
      padding: 1px 5px;
      border-radius: 4px;
      background: rgba(0, 0, 0, 0.35);
      color: #94a3b8;
    }
    .cap-tab.active[data-cap="ALL"]       { background: rgba(59,130,246,0.22); border-color: #3b82f6; color: #93c5fd; box-shadow: 0 0 12px rgba(59,130,246,0.2); }
    .cap-tab.active[data-cap="CHAT"]      { background: rgba(59,130,246,0.25); border-color: #3b82f6; color: #bfdbfe; box-shadow: 0 0 12px rgba(59,130,246,0.22); }
    .cap-tab.active[data-cap="DECIDE"]    { background: rgba(99,102,241,0.25); border-color: #6366f1; color: #c7d2fe; box-shadow: 0 0 12px rgba(99,102,241,0.22); }
    .cap-tab.active[data-cap="EMBEDDING"] { background: rgba(16,185,129,0.22); border-color: #10b981; color: #6ee7b7; box-shadow: 0 0 12px rgba(16,185,129,0.2); }
    .cap-tab.active[data-cap="RERANKER"]  { background: rgba(245,158,11,0.22); border-color: #f59e0b; color: #fde68a; box-shadow: 0 0 12px rgba(245,158,11,0.2); }
    .cap-tab.active[data-cap="VISION"]    { background: rgba(168,85,247,0.25); border-color: #a855f7; color: #e9d5ff; box-shadow: 0 0 12px rgba(168,85,247,0.22); }
    .cap-tab.active[data-cap="AUDIO"]     { background: rgba(236,72,153,0.25); border-color: #ec4899; color: #fbcfe8; box-shadow: 0 0 12px rgba(236,72,153,0.22); }
    .cap-tab.active[data-cap="TOOLS"]     { background: rgba(14,165,233,0.22); border-color: #0ea5e9; color: #bae6fd; box-shadow: 0 0 12px rgba(14,165,233,0.2); }
    /* Device (NPU/GPU) switch pills — same row language as capability pills. */
    .cap-tab.active[data-dev="ALL"] { background: rgba(59,130,246,0.22); border-color: #3b82f6; color: #93c5fd; box-shadow: 0 0 12px rgba(59,130,246,0.2); }
    .cap-tab.active[data-dev="GPU"] { background: rgba(59,130,246,0.25); border-color: #3b82f6; color: #bfdbfe; box-shadow: 0 0 12px rgba(59,130,246,0.25); }
    .cap-tab.active[data-dev="NPU"] { background: rgba(245,158,11,0.25); border-color: #f59e0b; color: #fde68a; box-shadow: 0 0 12px rgba(245,158,11,0.25); }
    .cap-tab.active .cap-cnt {
      background: rgba(255, 255, 255, 0.16);
      color: #fff;
    }

    /* Dimension 2: Model Family / Directory Compact Monospace Chips */
    .family-pills {
      display: flex;
      gap: 5px;
      flex-wrap: wrap;
      flex: 1;
    }
    .family-pill {
      padding: 2px 8px;
      border-radius: 4px;
      font-size: 11px;
      font-family: var(--mono);
      cursor: pointer;
      background: transparent;
      border: 1px solid #222c3c;
      color: #64748b;
      transition: all 0.12s ease;
    }
    .family-pill:hover {
      border-color: #3b4b6b;
      color: #cbd5e1;
      background: rgba(255, 255, 255, 0.03);
    }
    .family-pill.active {
      background: #1e293b;
      border-color: #64748b;
      color: #f8fafc;
      font-weight: 600;
    }
    .catalog-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
      flex: 1 1 0%;
      min-height: 0;
      overflow-y: auto;
      overflow-x: hidden;
      scrollbar-gutter: stable;
      padding-right: 4px;
      padding-bottom: 16px;
      width: 100%;
      min-width: 0;
    }
    .cat-item {
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 14px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      width: 100%;
      min-width: 0;
      flex-shrink: 0;
      transition: border-color 0.15s;
    }
    .cat-item:hover { border-color: #3b4b6b; }
    .cat-info { min-width: 0; flex: 1; }
    .cat-name {
      font-weight: 600;
      font-size: 13px;
      color: #fff;
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: nowrap;
      overflow: hidden;
      white-space: nowrap;
    }
    .cat-name > span:first-child {
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      min-width: 0;
    }
    .cat-name > .badge {
      flex-shrink: 0;
    }
    .cat-rel {
      font-family: var(--mono);
      font-size: 11px;
      color: var(--muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    /* Playground */
    .playground-grid {
      display: grid;
      grid-template-columns: 300px 1fr;
      gap: 16px;
    }
    @media (max-width: 900px) {
      .playground-grid { grid-template-columns: 1fr; }
    }
    .pg-sidebar {
      display: flex;
      flex-direction: column;
      gap: 10px;
      background: var(--panel-alt);
      padding: 14px;
      border-radius: 10px;
      border: 1px solid var(--border);
    }
    .field-label {
      font-size: 11px;
      font-weight: 600;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.4px;
      margin-bottom: 4px;
      display: block;
    }
    .pg-chat {
      display: flex;
      flex-direction: column;
      background: #0d1117;
      border: 1px solid var(--border);
      border-radius: 10px;
      height: 360px;
      overflow: hidden;
    }
    .pg-messages {
      flex: 1;
      padding: 14px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 10px;
      font-size: 13px;
    }
    .msg {
      padding: 10px 12px;
      border-radius: 8px;
      max-width: 88%;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .msg-user {
      align-self: flex-end;
      background: rgba(59,130,246,0.2);
      border: 1px solid rgba(59,130,246,0.4);
    }
    .msg-assistant {
      align-self: flex-start;
      background: var(--panel-alt);
      border: 1px solid var(--border);
      font-family: var(--mono);
      font-size: 12px;
    }
    .pg-input-bar {
      display: flex;
      gap: 8px;
      padding: 10px;
      background: var(--panel);
      border-top: 1px solid var(--border);
    }
    .pg-input-bar input { flex: 1; }
    .pg-metrics {
      display: flex;
      gap: 14px;
      font-family: var(--mono);
      font-size: 11px;
      color: var(--muted);
      margin-top: 8px;
      flex-wrap: wrap;
    }

    /* Modal */
    .modal-backdrop {
      position: fixed;
      inset: 0;
      background: rgba(0,0,0,0.7);
      backdrop-filter: blur(3px);
      display: none;
      align-items: center;
      justify-content: center;
      z-index: 50;
      padding: 16px;
    }
    .modal-backdrop.open { display: flex; }
    .modal {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      width: 100%;
      max-width: 620px;
      max-height: 92vh;
      overflow-y: auto;
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 14px;
      box-shadow: 0 20px 50px rgba(0,0,0,0.6);
    }
    .form-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
    }
    .form-full { grid-column: 1 / -1; }
    .checkbox-row {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 13px;
      cursor: pointer;
    }

    /* Update & Loading Banners */
    #update-banner { flex-shrink: 0; }
    .loading-banner {
      background: rgba(59, 130, 246, 0.14);
      border: 1px solid rgba(59, 130, 246, 0.45);
      border-radius: 10px;
      padding: 12px 16px;
      display: none;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-shrink: 0;
    }
    .spinner {
      width: 16px;
      height: 16px;
      border: 2px solid rgba(96,165,250,0.3);
      border-top-color: #60a5fa;
      border-radius: 50%;
      animation: spin 0.8s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    .settings-modal {
      max-width: 1080px;
      width: min(1080px, 96vw);
    }
    .mcp-http-bar {
      display: flex;
      align-items: flex-end;
      gap: 10px;
      flex-wrap: wrap;
      padding: 8px 10px;
      border: 1px solid var(--border);
      border-radius: 7px;
      background: #090c10;
    }
    .mcp-http-field {
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .mcp-http-field label {
      font-size: 11px;
      font-weight: 600;
      color: var(--muted);
    }
    .tab-bar {
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
      border-bottom: 1px solid var(--border);
      padding-bottom: 10px;
    }
    .tab-btn {
      padding: 7px 12px;
      font-size: 12px;
      font-weight: 600;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: #0d1117;
      color: var(--muted);
      cursor: pointer;
    }
    .tab-btn.active {
      background: rgba(59,130,246,0.18);
      border-color: rgba(59,130,246,0.55);
      color: #93c5fd;
    }
    .tab-pane { display: none; flex-direction: column; gap: 12px; }
    .tab-pane.active { display: flex; }
    .settings-section {
      background: #0d1117;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .mcp-row {
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 6px 10px;
      background: #090c10;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .mcp-row-main {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .mcp-organ-label {
      width: 148px;
      flex-shrink: 0;
      font-size: 12px;
      font-weight: 600;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .mcp-organ-select {
      flex: 1;
      min-width: 180px;
      font-family: var(--mono);
      font-size: 12px;
      padding: 5px 8px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: #0d1117;
      color: var(--fg);
    }
    .mcp-organ-status {
      flex-shrink: 0;
      min-width: 126px;
      display: flex;
      justify-content: flex-end;
      align-items: center;
    }
    .mcp-spinner {
      display: inline-block;
      width: 11px;
      height: 11px;
      border: 2px solid rgba(96,165,250,0.3);
      border-top-color: #60a5fa;
      border-radius: 50%;
      animation: spin 0.8s linear infinite;
      margin-right: 5px;
      vertical-align: -1px;
    }
    .mcp-warn {
      font-size: 11px;
      padding-left: 158px;
      line-height: 1.35;
    }
    .mcp-param-btn {
      padding: 3px 8px;
      font-size: 11px;
      border-radius: 5px;
      border: 1px solid var(--border);
      background: #131822;
      color: var(--text);
      cursor: pointer;
      white-space: nowrap;
    }
    .mcp-param-btn:hover { border-color: #60a5fa; }
    .mcp-param-btn.has-custom {
      border-color: rgba(59,130,246,0.55);
      background: rgba(59,130,246,0.12);
      color: #93c5fd;
    }
    .mcp-params-panel {
      margin-top: 4px;
      padding: 8px 10px;
      border-top: 1px dashed var(--border);
      background: #0d1117;
      border-radius: 6px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .mcp-params-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      flex-wrap: wrap;
      font-size: 11px;
    }
    .mcp-params-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(190px, 1fr));
      gap: 8px 10px;
    }
    .mcp-param-field {
      display: flex;
      flex-direction: column;
      gap: 3px;
    }
    .mcp-param-field label {
      font-size: 11px;
      color: var(--muted);
      font-weight: 600;
      display: flex;
      justify-content: space-between;
      gap: 6px;
    }
    .mcp-param-field input[type="text"],
    .mcp-param-field input[type="number"],
    .mcp-param-field select {
      font-family: var(--mono);
      font-size: 12px;
      padding: 4px 7px;
      border-radius: 5px;
      border: 1px solid var(--border);
      background: #090c10;
      color: var(--text);
      width: 100%;
    }
    .mcp-param-help {
      font-size: 10px;
      color: var(--muted);
      line-height: 1.25;
    }
    body.auth-pending header,
    body.auth-pending .container {
      visibility: hidden;
    }
    .cache-table-wrap {
      max-height: 300px;
      overflow: auto;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #090c10;
    }
    .cache-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 11px;
      font-family: var(--mono);
    }
    .cache-table th, .cache-table td {
      padding: 7px 8px;
      border-bottom: 1px solid rgba(255,255,255,0.06);
      text-align: left;
      white-space: nowrap;
    }
    .cache-table th {
      position: sticky;
      top: 0;
      background: #111827;
      color: var(--muted);
      z-index: 2;
    }
    .auth-overlay {
      position: fixed;
      inset: 0;
      background: rgba(6, 9, 14, 0.94);
      backdrop-filter: blur(8px);
      display: none;
      align-items: center;
      justify-content: center;
      z-index: 200;
      padding: 16px;
    }
    .auth-overlay.open { display: flex; }
    .auth-card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      width: min(420px, 95vw);
      padding: 24px;
      display: flex;
      flex-direction: column;
      gap: 14px;
      box-shadow: 0 24px 60px rgba(0,0,0,0.75);
    }

    .toast {
      position: fixed;
      bottom: 20px;
      right: 20px;
      background: #1e293b;
      border: 1px solid #475569;
      color: #fff;
      padding: 10px 16px;
      border-radius: 8px;
      font-size: 13px;
      z-index: 100;
      display: none;
      box-shadow: 0 10px 25px rgba(0,0,0,0.5);
    }

    /* Subtle dark scrollbars for internal containers */
    .loaded-list, .catalog-list, .modal, #dl-list, #dl-browse-files, #dl-jobs-box, #update-log-tail {
      scrollbar-width: thin;
      scrollbar-color: #2d3a52 transparent;
    }
    .loaded-list::-webkit-scrollbar, .catalog-list::-webkit-scrollbar, .modal::-webkit-scrollbar,
    #dl-list::-webkit-scrollbar, #dl-browse-files::-webkit-scrollbar, #dl-jobs-box::-webkit-scrollbar, #update-log-tail::-webkit-scrollbar {
      width: 7px;
      height: 7px;
    }
    .loaded-list::-webkit-scrollbar-track, .catalog-list::-webkit-scrollbar-track, .modal::-webkit-scrollbar-track,
    #dl-list::-webkit-scrollbar-track, #dl-browse-files::-webkit-scrollbar-track, #dl-jobs-box::-webkit-scrollbar-track, #update-log-tail::-webkit-scrollbar-track {
      background: transparent;
    }
    .loaded-list::-webkit-scrollbar-thumb, .catalog-list::-webkit-scrollbar-thumb, .modal::-webkit-scrollbar-thumb,
    #dl-list::-webkit-scrollbar-thumb, #dl-browse-files::-webkit-scrollbar-thumb, #dl-jobs-box::-webkit-scrollbar-thumb, #update-log-tail::-webkit-scrollbar-thumb {
      background: #2d3a52;
      border-radius: 999px;
    }
    .loaded-list::-webkit-scrollbar-thumb:hover, .catalog-list::-webkit-scrollbar-thumb:hover, .modal::-webkit-scrollbar-thumb:hover,
    #dl-list::-webkit-scrollbar-thumb:hover, #dl-browse-files::-webkit-scrollbar-thumb:hover, #dl-jobs-box::-webkit-scrollbar-thumb:hover, #update-log-tail::-webkit-scrollbar-thumb:hover {
      background: #475569;
    }

    /* Responsive fallback for narrow or ultra-short viewports */
    @media (max-width: 1120px), (max-height: 460px) {
      html, body {
        height: auto;
        min-height: 100vh;
        overflow-y: auto;
      }
      header {
        position: sticky;
        top: 0;
      }
      .container {
        flex: none;
        overflow: visible;
        padding: 16px 20px 24px;
      }
      .main-grid {
        grid-template-columns: minmax(0, 1fr);
        grid-template-rows: auto;
        flex: none;
      }
      .main-grid > .card {
        height: auto;
        border-bottom: 1px solid var(--border);
        border-bottom-left-radius: 12px;
        border-bottom-right-radius: 12px;
        padding-bottom: 16px;
      }
      .loaded-list, .catalog-list {
        flex: none;
        max-height: 60vh;
        padding-bottom: 4px;
      }
    }
      .dl-sug-row:hover { background: rgba(59,130,246,0.14); }
  </style>
</head>
<body class="auth-pending">
  <header>
    <div class="brand">
      <div class="brand-logo">G</div>
      <div>
        <h1>MBufo Multi-Model Router & Control Plane</h1>
        <div class="brand-sub">Unified Port :<span id="brand-port">8741</span> · OpenAI /v1/chat/completions · Anthropic /v1/messages · Dynamic Hot-Load & LRU Eviction</div>
      </div>
    </div>
    <div class="header-actions">
      <span id="version-pill" class="badge" style="font-family:var(--mono);cursor:pointer;padding:5px 9px;" onclick="checkServerUpdate(true)" title="Click to check GitHub (dardeaw/MBufo) release tags for updates">checking version...</span>
      <span id="conn-pill" class="status-pill"><span class="status-dot"></span> Online (:8741)</span>
      <button onclick="openDownloadModal()" title="Browse a HuggingFace repo and download model files into MBUFO_MODELS_DIR (background hf download jobs)">⬇ Download</button>
      <button id="btn-settings" onclick="openSettingsModal()" title="Settings: Startup Auto-Load Cards, Router Port, Password Auth, Disk Cache">⚙ Settings</button>
      <button onclick="refreshAll(true)">↻ Refresh</button>
    </div>
  </header>

  <div class="container">
    <!-- GitHub Self-Update Banner -->
    <div id="update-banner" style="display:none;background:rgba(59,130,246,0.12);border:1px solid rgba(59,130,246,0.45);border-radius:10px;padding:12px 16px;flex-direction:column;gap:8px;">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
          <span id="update-phase-badge" class="badge badge-amber">UPDATE AVAILABLE</span>
          <strong id="update-title" style="font-size:13px;">New release tag available on GitHub (dardeaw/MBufo)</strong>
          <span id="update-detail" style="font-size:12px;color:var(--muted);font-family:var(--mono);"></span>
        </div>
        <div style="display:flex;gap:8px;align-items:center;">
          <button class="btn-sm" onclick="checkServerUpdate(true)">↻ Re-check</button>
          <button class="btn-sm btn-primary" id="btn-apply-update" onclick="applyServerUpdate()">🚀 Update & Restart Server</button>
        </div>
      </div>
      <pre id="update-log-tail" style="display:none;margin:0;background:#090c10;border:1px solid var(--border);border-radius:6px;padding:8px 10px;font-family:var(--mono);font-size:11px;color:#cbd5e1;max-height:130px;overflow-y:auto;white-space:pre-wrap;"></pre>
    </div>

    <!-- Loading In-Progress Banner -->
    <div id="loading-banner" class="loading-banner">
      <div style="display:flex;align-items:center;gap:10px;">
        <div class="spinner"></div>
        <div>
          <strong id="loading-title">Loading model...</strong>
          <div id="loading-sub" style="font-size:12px;color:var(--muted);font-family:var(--mono);"></div>
        </div>
      </div>
      <span id="loading-elapsed" class="badge badge-primary">0.0s</span>
      <button class="btn-sm btn-danger" id="loading-cancel" onclick="cancelCurrentLoad()" style="display:none;">Cancel Load</button>
    </div>

    <!-- LM Studio Style Unified Memory / VRAM Gate Bar -->
    <div class="card mem-card-sticky">
      <div class="card-header" style="margin-bottom:8px;">
        <div class="card-title">
          <span>Unified Memory & VRAM Gate (Strix Halo UMA / HIP)</span>
          <span id="mem-rss-badge" class="badge">mbufo RSS: -- GiB</span>
        </div>
        <div id="mem-numbers" style="font-family:var(--mono);font-size:12px;color:var(--muted);">
          Loading memory telemetry...
        </div>
      </div>
      <div class="mem-bar-outer" id="mem-bar"></div>
      <div class="mem-legend" id="mem-legend"></div>
      <div class="gate-banner" id="gate-banner">
        <span>Hover over any model in the Catalog to preview memory fit & LRU eviction impact</span>
        <span>Safe Free Pool: -- GiB</span>
      </div>
    </div>

    <!-- Active Loaded Models + Model Catalog -->
    <div class="main-grid">
      <!-- Left: Loaded Models & Live Session Slots -->
      <div class="card">
        <div class="card-header">
          <div class="card-title">
            <span>Loaded Models & Live Slots</span>
            <span id="loaded-count" class="badge badge-green">0 loaded</span>
          </div>
          <div style="font-size:12px;color:var(--muted);">
            Requests route by <code style="color:#93c5fd;">"model"</code> field or fallback to Primary
          </div>
        </div>
        <div id="loaded-list" class="loaded-list"></div>
      </div>

      <!-- Right: Local GGUF Catalog -->
      <div class="card">
        <div class="card-header">
          <div class="card-title">
            <span>Model Catalog</span>
            <span id="catalog-count" class="badge">0 GGUFs</span>
          </div>
          <span id="catalog-roots" style="font-size:11px;font-family:var(--mono);color:var(--muted);"></span>
        </div>
        <div class="catalog-controls">
          <input type="text" id="cat-search" placeholder="Search model name, quant, capability (e.g. bge, rerank, vision, 27B)..." oninput="renderCatalog()" />
        </div>
        <div class="filter-panel">
          <div class="filter-row">
            <div class="filter-dim-label">CAPABILITY</div>
            <div class="cap-tabs" id="cap-pills"></div>
          </div>
          <div class="filter-row">
            <div class="filter-dim-label">DEVICE</div>
            <div class="cap-tabs" id="dev-pills"></div>
          </div>

        </div>
        <div class="catalog-list" id="catalog-list"></div>
      </div>
    </div>

  </div>

  <!-- Configure & Load Modal -->
  <div class="modal-backdrop" id="load-modal">
    <div class="modal">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <h3 id="lm-title" style="font-size:16px;">Configure & Hot-Load Model into :8741</h3>
        <button class="btn-sm" onclick="closeLoadModal()">✕</button>
      </div>
      <div class="form-grid">
        <div id="lm-id-wrap">
          <label class="field-label">Model ID (Router Key)</label>
          <input type="text" id="lm-id" style="width:100%;" />
        </div>
        <div id="lm-aliases-wrap">
          <label class="field-label">Aliases (comma-separated)</label>
          <input type="text" id="lm-aliases" placeholder="e.g. coder, fast" style="width:100%;" />
        </div>
        <div class="form-full" id="lm-path-wrap">
          <label class="field-label">GGUF Path</label>
          <input type="text" id="lm-path" style="width:100%;font-family:var(--mono);font-size:12px;" />
        </div>
        <div class="form-full" id="lm-sidecar-info" style="display:none;background:#090c10;border:1px solid var(--border);padding:8px 10px;border-radius:8px;font-size:12px;font-family:var(--mono);color:var(--muted);"></div>
        <div id="lm-ctx-wrap">
          <label class="field-label">Context Length (-c)</label>
          <select id="lm-ctx" style="width:100%;" onchange="onModalCtxChange()">
            <option value="8192">8,192 (8K - Low RAM)</option>
            <option value="16384">16,384 (16K)</option>
            <option value="32768" selected>32,768 (32K - Balanced)</option>
            <option value="65536">65,536 (64K)</option>
            <option value="131072">131,072 (128K)</option>
            <option value="262144">262,144 (256K - Full)</option>
          </select>
        </div>
        <div id="lm-sessions-wrap">
          <label class="field-label">Parallel Sessions (--sessions)</label>
          <select id="lm-sessions" style="width:100%;" onchange="updateModalEstimate()">
            <option value="1" selected>1 Session</option>
            <option value="2">2 Sessions</option>
            <option value="4">4 Sessions</option>
          </select>
        </div>
        <div id="lm-kv-wrap">
          <label class="field-label">KV Cache Quantization</label>
          <select id="lm-kv" style="width:100%;" title="q4/k8v4/k4v8 use packed 4-bit key/value grids and apply server-wide (process-global)">
            <option value="q4">q4 (K4V4)</option>
            <option value="q8">q8</option>
            <option value="k8v4" selected>k8v4 K8V4 (Recommended)</option>
            <option value="k4v8">k4v8 (K4V8)</option>
            <option value="fp16">fp16</option>
          </select>
        </div>
        <div id="lm-device-wrap">
          <label class="field-label">Compute Device</label>
          <select id="lm-device" style="width:100%;" onchange="onModalDeviceChange()" title="Dual-capable models default to NPU; switch between NPU and GPU here.">
            <option value="npu">&#x26A1; NPU (XDNA2)</option>
            <option value="gpu" selected>&#x1F3AE; GPU (HIP)</option>
          </select>
        </div>
        <div id="lm-npu-quant-wrap" style="display:none;">
          <label class="field-label">NPU Quantization</label>
          <select id="lm-npu-quant" style="width:100%;">
            <option value="q8" selected>Q8 (bfp16ebs8 - High Accuracy)</option>
            <option value="q4">Q4 (q4nx - Low Memory)</option>
            <option value="bf16">BF16 (Native)</option>
          </select>
        </div>
        <div class="form-full" id="lm-npu-note" style="display:none;background:rgba(245,158,11,0.08);border:1px solid rgba(245,158,11,0.35);color:#fbbf24;padding:8px 10px;border-radius:8px;font-size:12px;">
          &#x26A1; NPU (XDNA2) executes requests serially via NpuDeviceLock + AdmissionQueue (1 active execution at a time — no GPU Parallel Sessions or KV Cache Quantization).
        </div>
        <div id="lm-spec-wrap" style="display:none;">
          <label class="field-label">Speculative / MTP Mode</label>
          <select id="lm-spec" style="width:100%;" onchange="onModalSpecChange()">
            <option value="off" selected>off (Disabled)</option>
          </select>
        </div>
        <div class="form-full" id="lm-draft-wrap" style="display:none;">
          <label class="field-label">Draft / MTP Sidecar Path (Auto-Selected)</label>
          <select id="lm-draft" style="width:100%;font-family:var(--mono);font-size:12px;" onchange="updateModalEstimate()"></select>
        </div>
        <div class="form-full" id="lm-mmproj-wrap" style="display:none;">
          <label class="field-label">Vision mmproj Sidecar Path (Auto-Selected)</label>
          <select id="lm-mmproj" style="width:100%;font-family:var(--mono);font-size:12px;" onchange="updateModalEstimate()"></select>
        </div>
        <div class="form-full" id="lm-image-wrap" style="display:none;background:#0d1117;border:1px solid var(--border);border-radius:8px;padding:10px 12px;">
          <div style="font-size:12px;font-weight:600;color:#93c5fd;margin-bottom:8px;">🎨 Image Generation Sidecar Parameters (ROCm HIP / diffusers)</div>
          <div class="form-grid">
            <div>
              <label class="field-label">Precision (dtype)</label>
              <select id="lm-img-dtype" style="width:100%;" onchange="updateModalEstimate()">
                <option value="bf16" selected>bf16 (Recommended)</option>
                <option value="fp16">fp16</option>
              </select>
            </div>
            <div>
              <label class="field-label">Default Inference Steps</label>
              <input type="number" id="lm-img-steps" min="1" max="50" value="4" style="width:100%;" />
            </div>
            <div>
              <label class="field-label">Default Image Size</label>
              <select id="lm-img-size" style="width:100%;">
                <option value="512x512">512x512 (Fast)</option>
                <option value="768x768">768x768 (Balanced)</option>
                <option value="1024x1024" selected>1024x1024 (Full Quality)</option>
                <option value="1024x768">1024x768 (Landscape)</option>
                <option value="768x1024">768x1024 (Portrait)</option>
              </select>
            </div>
            <div>
              <label class="field-label">CPU Offload Strategy</label>
              <select id="lm-img-offload" style="width:100%;" onchange="updateModalEstimate()">
                <option value="none" selected>none (Keep full pipeline in UMA/GPU VRAM)</option>
                <option value="model">model (Offload idle components between stages)</option>
                <option value="sequential">sequential (Lowest VRAM / slowest)</option>
              </select>
            </div>
          </div>
        </div>
        <div class="form-full" id="lm-checks-wrap" style="display:flex;gap:18px;flex-wrap:wrap;padding-top:4px;">
          <label class="checkbox-row" id="lm-default-wrap">
            <input type="checkbox" id="lm-default" /> Set as Primary Default Model
          </label>
          <label class="checkbox-row" id="lm-evict-wrap">
            <input type="checkbox" id="lm-evict" checked /> Allow LRU Auto-Eviction if RAM Full
          </label>
          <label class="checkbox-row" id="lm-yarn-wrap" style="display:none;">
            <input type="checkbox" id="lm-yarn" onchange="onModalYarnChange()" /> Enable YaRN Scaling (&gt;256K)
          </label>
          <label class="checkbox-row" id="lm-disk-cache-wrap" style="display:none;">
            <input type="checkbox" id="lm-disk-cache" checked /> Enable Prompt KV Disk Cache
          </label>
          <label class="checkbox-row" id="lm-autoload-wrap">
            <input type="checkbox" id="lm-autoload" /> Auto-Load on Startup (persist across reboot)
          </label>
        </div>
      </div>
      <div id="lm-reasoning" style="background:#090c10;border:1px solid var(--border);padding:10px 12px;border-radius:8px;font-size:12px;margin-bottom:10px;">
        <div style="font-weight:700;margin-bottom:6px;">&#129504; Thinking / Reasoning <span id="lm-reason-cap" style="color:var(--muted);font-weight:400;"></span></div>
        <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;align-items:end;">
          <label style="display:block;">Enabled
            <select id="lm-reason-enabled" style="width:100%;">
              <option value="">Server default</option>
              <option value="on">On</option>
              <option value="off">Off</option>
            </select>
          </label>
          <label style="display:block;">Effort
            <select id="lm-reason-effort" style="width:100%;">
              <option value="">Server default</option>
              <option value="minimal">minimal</option>
              <option value="low">low</option>
              <option value="medium">medium</option>
              <option value="high">high</option>
              <option value="xhigh">xhigh</option>
              <option value="max">max</option>
            </select>
          </label>
          <label style="display:block;">Budget tokens
            <input id="lm-reason-budget" type="number" min="-1" placeholder="server default" style="width:100%;" />
          </label>
        </div>
        <div style="display:flex;justify-content:flex-end;gap:10px;margin-top:8px;align-items:center;">
          <span id="lm-reason-status" style="color:var(--muted);font-size:11px;"></span>
          <button class="btn-sm btn-primary" onclick="applyReasoning()">Apply (no reload)</button>
        </div>
        <div style="color:var(--muted);font-size:11px;margin-top:4px;">Reloading the model resets these to the server default. Switching off is refused on always-think families (e.g. inkling).</div>
      </div>
      <div id="lm-estimate" style="background:#090c10;border:1px solid var(--border);padding:10px 12px;border-radius:8px;font-size:12px;font-family:var(--mono);"></div>
      <div style="display:flex;justify-content:flex-end;gap:10px;">
        <button onclick="closeLoadModal()">Cancel</button>
        <button class="btn-primary" id="lm-submit" onclick="submitLoadModal()">Load Model Now</button>
      </div>
    </div>
  </div>

  <!-- HuggingFace Download Modal -->
  <div class="modal-backdrop" id="dl-modal">
    <div class="modal" style="max-width:920px;">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;">
        <div>
          <h3 style="font-size:16px;">⬇ Download Models from HuggingFace</h3>
          <div style="font-size:11px;color:var(--muted);margin-top:2px;">Background <code>hf download</code> jobs into MBUFO_MODELS_DIR · disk-space gated · cancelable</div>
        </div>
        <button class="btn-sm" onclick="closeDownloadModal()">✕</button>
      </div>

      <div style="display:flex;gap:8px;align-items:end;flex-wrap:wrap;margin-top:10px;">
        <div style="flex:1;min-width:280px;position:relative;">
          <label class="field-label">HuggingFace Repo (org/model)</label>
          <input id="dl-repo" autocomplete="off" placeholder="paste HF repo link or org/model, e.g. https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF" style="width:100%;font-family:var(--mono);font-size:12px;" oninput="onDlRepoInput()" onfocus="onDlRepoInput()" onchange="onDlRepoChange()" onblur="setTimeout(function(){var b=document.getElementById('dl-repo-suggest'); if(b) b.style.display='none';},150)" />
          <div id="dl-repo-suggest" style="display:none;position:absolute;left:0;right:0;top:100%;z-index:60;background:#0d1117;border:1px solid var(--border);border-radius:8px;max-height:280px;overflow-y:auto;box-shadow:0 10px 28px rgba(0,0,0,0.55);margin-top:4px;"></div>
        </div>
        <div>
          <label class="field-label">Target Subdir</label>
          <input id="dl-subdir" placeholder="auto from repo name" style="width:210px;font-family:var(--mono);font-size:12px;" oninput="document.getElementById('dl-subdir').dataset.auto=''" />
        </div>
        <button class="btn-sm btn-primary" id="dl-browse-btn" onclick="browseHfFiles()">🔎 Browse Files</button>
      </div>

      <div style="margin-top:10px;">
        <label class="field-label">Model Card (bundle list from model_mapping.json)</label>
        <select id="dl-card-select" style="width:100%;font-family:var(--mono);font-size:12px;" onchange="onDlCardPick(this)">
          <option value="">— pick a model card —</option>
        </select>
        <div id="dl-card-link" style="font-size:11px;font-family:var(--mono);color:var(--muted);margin-top:2px;"></div>
      </div>

      <div id="dl-browse-files" style="display:none;margin-top:10px;border:1px solid var(--border);border-radius:8px;max-height:300px;overflow-y:auto;"></div>
      <div id="dl-selection-summary" style="display:none;margin-top:8px;font-size:12px;font-family:var(--mono);color:var(--muted);"></div>

      <div style="display:flex;gap:12px;align-items:center;margin-top:10px;flex-wrap:wrap;">
        <button class="btn-primary" id="dl-start-btn" onclick="startDownload()">⬇ Start Download</button>
        <span id="dl-disk-info" style="font-size:12px;font-family:var(--mono);color:var(--muted);"></span>
      </div>

      <div style="margin-top:14px;">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <strong style="font-size:13px;">Download Jobs</strong>
          <button class="btn-sm" onclick="renderDownloadList()">↻ Refresh</button>
        </div>
        <div id="dl-jobs-box" style="margin-top:8px;display:flex;flex-direction:column;gap:8px;max-height:300px;overflow-y:auto;"></div>
      </div>
    </div>
  </div>

  <!-- Settings Modal -->
  <div class="modal-backdrop" id="routes-modal">
    <div class="modal" style="max-width:860px;">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;">
        <div>
          <h3 style="font-size:16px;" id="routes-title">Routes</h3>
          <div style="font-size:11px;color:var(--muted);margin-top:2px;" id="routes-sub"></div>
        </div>
        <button class="btn-sm" onclick="closeRoutesModal()">✕</button>
      </div>
      <div style="display:flex;gap:8px;align-items:center;font-size:12px;">
        <span style="color:var(--muted);white-space:nowrap;">Base URL</span>
        <input id="routes-base" type="text" style="flex:1;" oninput="renderRoutesList()" />
        <button class="btn-sm" onclick="copyText(document.getElementById('routes-base').value)">📋 Copy</button>
      </div>
      <div id="routes-list" style="display:flex;flex-direction:column;gap:8px;"></div>
      <div style="font-size:11px;color:var(--muted);">Send the model id shown above in the request's <code>model</code> field. If an API key is configured, add <code>Authorization: Bearer &lt;key&gt;</code>. Edit the Base URL if clients reach this server by another host name or IP.</div>
    </div>
  </div>

  <div class="modal-backdrop" id="settings-modal">
    <div class="modal settings-modal">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;">
        <div>
          <h3 style="font-size:16px;">Server Settings & Storage Management</h3>
          <div style="font-size:11px;color:var(--muted);margin-top:2px;">Persistent across reboots via server_config.json · Live Auth & Disk Cache Controls</div>
        </div>
        <button class="btn-sm" onclick="closeSettingsModal()">✕</button>
      </div>

      <div class="tab-bar">
        <button class="tab-btn active" id="set-btn-default" onclick="switchSettingsTab('default')">★ Default Model</button>
        <button class="tab-btn" id="set-btn-port" onclick="switchSettingsTab('port')">🔌 Router Port</button>
        <button class="tab-btn" id="set-btn-auth" onclick="switchSettingsTab('auth')">🔐 Passwords & Auth</button>
        <button class="tab-btn" id="set-btn-cache" onclick="switchSettingsTab('cache')">💾 Disk Cache</button>
        <button class="tab-btn" id="set-btn-mcp" onclick="switchSettingsTab('mcp')">🧩 MCP Server</button>
      </div>

      <!-- Tab 1: Startup Auto-Load Model Cards -->
      <div class="tab-pane active" id="set-tab-default">
        <div class="settings-section">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
            <div>
              <strong id="set-startup-count" style="font-size:13px;">Startup Auto-Load Models (0)</strong>
              <div style="font-size:11px;color:var(--muted);margin-top:2px;">Models configured to load automatically on server boot or restart. Pin models using "📌 Auto-Load" on loaded cards or check the option during load.</div>
            </div>
            <button class="btn-sm" onclick="confirmAndRestartServer()">↻ Restart Server</button>
          </div>
          <div id="set-startup-cards" style="display:flex;flex-direction:column;gap:8px;"></div>
        </div>
      </div>

      <!-- Tab 2: Router Port -->
      <div class="tab-pane" id="set-tab-port">
        <div class="settings-section">
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;font-size:12px;font-family:var(--mono);">
            <div>Running Port: <strong id="set-port-running" style="color:var(--green);">:8741</strong></div>
            <div>Configured Boot Port: <strong id="set-port-configured" style="color:#60a5fa;">:8741</strong></div>
            <div style="grid-column:1 / -1;color:var(--muted);">Config File: <span id="set-port-config-path">--</span></div>
          </div>
          <div id="set-port-restart-note" style="display:none;background:rgba(245,158,11,0.12);border:1px solid rgba(245,158,11,0.35);color:#fbbf24;padding:8px 10px;border-radius:8px;font-size:12px;">
            Configured port differs from running port — click Restart Server to bind the new port.
          </div>
          <div style="display:flex;gap:10px;align-items:flex-end;flex-wrap:wrap;">
            <div>
              <label class="field-label">New Router Port (1-65535)</label>
              <input type="number" id="set-port" min="1" max="65535" value="8741" style="width:160px;font-family:var(--mono);" />
            </div>
            <button onclick="savePortSetting(false)">💾 Save Port Only</button>
            <button class="btn-primary" onclick="savePortSetting(true)">🚀 Save Port & Restart Server</button>
          </div>
          <div id="set-restart-status" style="display:none;background:#090c10;border:1px solid var(--border);padding:10px 12px;border-radius:8px;font-size:12px;font-family:var(--mono);"></div>
        </div>
      </div>

      <!-- Tab 3: Passwords & Auth -->
      <div class="tab-pane" id="set-tab-auth">
        <div class="settings-section">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <strong style="font-size:13px;">Layer 1 · Web UI & Control Plane (/admin/*)</strong>
            <span id="set-web-pwd-badge" class="badge">Not Set</span>
          </div>
          <label class="checkbox-row">
            <input type="checkbox" id="set-web-auth-enabled" /> Require password login to access Web UI & /admin/* APIs
          </label>
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
            <input type="password" id="set-web-password" placeholder="Enter new Web UI password (blank = keep existing)" style="flex:1;min-width:220px;" />
            <button class="btn-sm btn-danger" onclick="clearWebPassword()">Clear Password</button>
          </div>
        </div>

        <div class="settings-section">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <strong style="font-size:13px;">Layer 2 · Inference API Endpoints (/v1/*)</strong>
            <span id="set-api-key-badge" class="badge">Not Set</span>
          </div>
          <label class="checkbox-row">
            <input type="checkbox" id="set-api-auth-enabled" /> Require Authorization: Bearer &lt;key&gt; or x-api-key on /v1/*
          </label>
          <label class="checkbox-row">
            <input type="checkbox" id="set-api-share-web" onchange="syncAuthFieldState()" /> Share Web UI password as the API key
          </label>
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
            <input type="text" id="set-api-key" placeholder="Enter or generate dedicated API key (blank = keep existing)" style="flex:1;min-width:220px;font-family:var(--mono);font-size:12px;" />
            <button class="btn-sm" onclick="generateRandomApiKey()">🎲 Generate</button>
            <button class="btn-sm" onclick="copyApiKeyInput()">📋 Copy</button>
            <button class="btn-sm btn-danger" onclick="clearApiKeySetting()">Clear Key</button>
          </div>
          <div id="set-cli-key-note" style="display:none;font-size:11px;color:#fbbf24;">Note: Server was launched with CLI --api-key (also accepted on /v1/*).</div>
        </div>

        <div style="display:flex;justify-content:flex-end;gap:8px;">
          <button class="btn-primary" onclick="saveAuthSettings()">💾 Save Security Settings (Immediate)</button>
        </div>
      </div>

      <!-- Tab 4: Disk Cache -->
      <div class="tab-pane" id="set-tab-cache">
        <div class="settings-section">
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;font-size:12px;font-family:var(--mono);">
            <div>Dir: <strong id="cache-summary-dir" style="color:#93c5fd;">--</strong></div>
            <div>Store Mode: <strong id="cache-summary-mode">--</strong></div>
            <div>Entries: <strong id="cache-summary-counts">--</strong></div>
            <div>Managed Usage: <strong id="cache-summary-usage">--</strong></div>
            <div style="grid-column:1 / -1;color:var(--muted);">Active Compatibility: <span id="cache-summary-compat">--</span></div>
          </div>
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
            <input type="text" id="cache-search" placeholder="Filter by checkpoint ID, compat, purpose..." oninput="renderDiskCacheTable()" style="flex:1;min-width:180px;" />
            <label class="checkbox-row" style="font-size:12px;">
              <input type="checkbox" id="cache-select-all" onchange="toggleSelectAllCache()" /> Select Visible
            </label>
            <button class="btn-sm btn-danger" id="btn-cache-del-sel" onclick="deleteSelectedCache()">🗑 Delete Selected</button>
            <button class="btn-sm" id="btn-cache-del-incompat" onclick="deleteIncompatibleCache()">🧹 Clean Incompatible</button>
            <button class="btn-sm btn-danger" id="btn-cache-del-all" onclick="deleteAllCache()">🔥 Delete All</button>
            <button class="btn-sm" onclick="loadDiskCache(true)">↻ Refresh</button>
          </div>
          <div class="cache-table-wrap">
            <table class="cache-table">
              <thead>
                <tr>
                  <th></th>
                  <th>Checkpoint ID</th>
                  <th>Purpose / Compat</th>
                  <th>Tokens</th>
                  <th>Chunks</th>
                  <th>Private / Manifest / Refs</th>
                  <th>Last Modified</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody id="cache-tbody">
                <tr><td colspan="8" style="text-align:center;color:var(--muted);padding:16px;">Open Disk Cache tab to inspect checkpoints...</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <!-- Tab 5: MCP Server (Live Organ Binding, Non-Persistent) -->
      <div class="tab-pane" id="set-tab-mcp">
        <div class="settings-section" style="gap:8px;padding:10px 12px;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
            <div>
              <strong style="font-size:13px;">MCP Server & Organ Binding (Live)</strong>
              <span style="font-size:11px;color:var(--muted);margin-left:8px;">Organ slots are non-persistent · Enable toggle persists in server_config.json</span>
            </div>
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
              <label class="checkbox-row" style="margin:0;padding:4px 10px;border:1px solid var(--border);border-radius:6px;background:#0d1117;cursor:pointer;">
                <input type="checkbox" id="set-mcp-enabled" onchange="toggleMcpEnabled(this.checked)" />
                <span style="font-size:12px;font-weight:600;">Enable MCP Server</span>
              </label>
              <span id="set-mcp-enabled-badge" class="badge">DISABLED</span>
              <span id="set-mcp-mem-badge" class="badge badge-primary" style="font-family:var(--mono);">Safe RAM/VRAM: --</span>
            </div>
          </div>
          <div class="mcp-http-bar">
            <div class="mcp-http-field" style="flex:1.4;min-width:260px;">
              <label for="set-mcp-url">MCP Server URL <span style="font-weight:400;">(Read-only · Streamable HTTP)</span></label>
              <div style="display:flex;gap:6px;">
                <input type="text" id="set-mcp-url" readonly style="flex:1;font-family:var(--mono);font-size:12px;color:#93c5fd;background:#0d1117;cursor:default;" />
                <button type="button" class="btn-sm" onclick="copyMcpUrl()" title="Copy MCP URL">📋 Copy</button>
              </div>
            </div>
            <div class="mcp-http-field" style="flex:1.3;min-width:220px;">
              <label for="set-mcp-auth-header">Auth Header <span style="font-weight:400;">(Optional)</span></label>
              <input type="text" id="set-mcp-auth-header" placeholder="None (or e.g. Authorization: Bearer ...)" style="width:100%;font-family:var(--mono);font-size:12px;" />
            </div>
            <div class="mcp-http-field" style="width:110px;flex-shrink:0;">
              <label for="set-mcp-timeout">Timeout (s)</label>
              <input type="number" id="set-mcp-timeout" min="10" max="3600" value="660" style="width:100%;font-family:var(--mono);font-size:12px;" />
            </div>
            <div style="display:flex;align-items:flex-end;">
              <button type="button" class="btn-sm btn-primary" id="btn-save-mcp-http" onclick="saveMcpHttpSettings()">💾 Save</button>
            </div>
          </div>
          <div id="set-mcp-organs" style="display:flex;flex-direction:column;gap:6px;"></div>
        </div>
      </div>

      <div style="display:flex;justify-content:flex-end;">
        <button onclick="closeSettingsModal()">Close</button>
      </div>
    </div>
  </div>

  <!-- Web UI Auth Overlay -->
  <div class="auth-overlay" id="auth-overlay">
    <div class="auth-card">
      <div>
        <h3 style="font-size:18px;margin-bottom:4px;">🔐 MBufo Control Plane</h3>
        <div id="auth-lock-subtitle" style="font-size:12px;color:var(--muted);">Password authentication is enabled for /admin/*. Enter Web UI password to unlock.</div>
      </div>
      <input type="password" id="auth-login-password" placeholder="Web UI password..." style="width:100%;" onkeydown="if(event.key==='Enter')submitLogin()" />
      <div id="auth-login-error" style="display:none;font-size:12px;color:var(--red);"></div>
      <button class="btn-primary" id="auth-login-btn" style="width:100%;padding:9px;" onclick="submitLogin()">Unlock Dashboard</button>
    </div>
  </div>

  <div class="toast" id="toast"></div>

  <script>
    const MODEL_COLORS = ['#3b82f6', '#8b5cf6', '#10b981', '#06b6d4', '#ec4899', '#eab308'];
    let stateModels = { models: [], memory: {}, loading: { active: false } };
    let uiBootSha = null;
    let stateCatalog = { models: [], mmproj_files: [], draft_files: [] };
    let stateMapping = { models: [] };
    let stateUpdate = null;
    let stateSettings = null;
    let stateDiskCache = null;
    let authLocked = false;
    let restartingServer = false;
    let statusPollTimer = null;
    window._modalMode = 'load';
    window._reloadTargetId = '';
    window._settingsTab = 'default';
    window._selectedCacheIds = new Set();
    let updPollTimer = null;
    let mappingSource = 'none';
    let selectedCap = 'ALL';
    let selectedDevice = 'ALL';
    let previewModel = null;
    window._catalogFiltered = [];

    function livePort() {
      return (stateSettings && stateSettings.running_port) || window.location.port || '8741';
    }

    function updatePortDisplays() {
      const p = livePort();
      const bp = document.getElementById('brand-port');
      if (bp) bp.textContent = p;
    }

    function stopBackgroundPollers() {
      if (statusPollTimer) { clearInterval(statusPollTimer); statusPollTimer = null; }
    }

    function handleWebAuthRequired(msg) {
      if (restartingServer) return;
      document.body.classList.add('auth-pending');
      if (!authLocked) {
        authLocked = true;
        stopBackgroundPollers();
        const ov = document.getElementById('auth-overlay');
        if (ov) ov.classList.add('open');
        const sub = document.getElementById('auth-lock-subtitle');
        if (sub && msg) sub.textContent = msg;
        const errEl = document.getElementById('auth-login-error');
        if (errEl) errEl.style.display = 'none';
        const inp = document.getElementById('auth-login-password');
        if (inp) { inp.value = ''; setTimeout(() => inp.focus(), 50); }
      }
    }

    (function installAdminAuthFetchHook() {
      const rawFetch = window.fetch.bind(window);
      window.fetch = async function(input, init) {
        const opts = Object.assign({ credentials: 'same-origin' }, init || {});
        const res = await rawFetch(input, opts);
        const url = (typeof input === 'string') ? input : (input && input.url ? input.url : '');
        if (res.status === 401 && url.startsWith('/admin') && !url.startsWith('/admin/auth/')) {
          handleWebAuthRequired('Authentication required or session expired. Enter Web UI password to continue.');
        }
        return res;
      };
    })();

    function globToRegex(pat) {
      const esc = pat.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*').replace(/\?/g, '.');
      return new RegExp('^' + esc + '$', 'i');
    }

    function findMappingForCatalog(m) {
      const list = (stateMapping && stateMapping.models) || [];
      const id = (m.id_suggestion || m.id || '').toLowerCase();
      const rel = (m.relative_path || m.path || '').toLowerCase();
      for (const entry of list) {
        if (entry.id && (id === entry.id.toLowerCase() || id.startsWith(entry.id.toLowerCase()))) return entry;
        const pats = (entry.match && entry.match.filename_patterns) || [];
        for (const pat of pats) {
          const rx = globToRegex(pat);
          if (rx.test(m.name || '') || rx.test(rel) || rx.test(id)) return entry;
        }
      }
      return null;
    }

    function mappingSupportsGpu(entry) {
      return !!(entry && (entry.supported_backends || []).some(b => b.startsWith('gpu')));
    }

    function mappingSupportsNpu(entry) {
      return !!(entry && (entry.supported_backends || []).some(b => b.startsWith('npu')));
    }

    function isDualCapable(m) {
      const entry = m._mapping || findMappingForCatalog(m);
      if (entry) return mappingSupportsGpu(entry) && mappingSupportsNpu(entry);
      return !!m.npu_capable && !m.sidecar;
    }

    function defaultDeviceFor(m) {
      const entry = m._mapping || findMappingForCatalog(m);
      if (m.sidecar) return backendOf(m) === 'NPU' ? 'npu' : 'gpu';
      if ((m.backend || '').toLowerCase() === 'npu') return 'npu';
      if (entry) {
        const hasGpu = mappingSupportsGpu(entry);
        const hasNpu = mappingSupportsNpu(entry);
        if (hasGpu && hasNpu) return 'npu';  // dual-capable defaults to NPU
        if (hasNpu && !hasGpu) return 'npu';
      }
      if (m.npu_capable) return 'npu';
      return 'gpu';
    }

    // Effective catalog default: the static default above, except that an
    // explicit GPU device filter temporarily flips an UNLOADED dual-capable
    // (GPU+NPU) model to GPU. A loaded model always reports its actual
    // backend and never a "(Default)" badge. Pure-NPU models stay 'npu'
    // (filtered out under GPU anyway); NPU/ALL filters keep the static
    // default. Nothing is persisted.
    function catalogDefaultDeviceFor(m, isLoaded) {
      const base = defaultDeviceFor(m);
      if (base !== 'npu' || m.sidecar || isLoaded) return base;
      if (m.loaded || m.running) return (m.backend || '').toLowerCase() === 'npu' ? 'npu' : 'gpu';
      if (selectedDevice !== 'GPU') return base;
      if (!isDualCapable(m)) return base;
      return 'gpu';
    }

    function isCatalogModelLoaded(m) {
      const loaded = (stateModels && stateModels.models) || [];
      return loaded.some(x => x.model_path === m.path || x.path === m.path ||
                               x.id === m.id_suggestion || x.id === m.id);
    }

    async function fetchModelMapping() {
      try {
        const res = await fetch('/admin/model-mapping', { cache: 'no-store' });
        if (res.ok) {
          stateMapping = await res.json();
          mappingSource = 'Local Cache (/admin/model-mapping)';
          populateDlCardPicker();
          return true;
        }
      } catch (_) {}
      return false;
    }

    async function syncModelMapping() {
      await fetchModelMapping();
      renderDownloadList();
      showToast(`Loaded local model_mapping.json (${(stateMapping.models || []).length} models)`);
    }

    // --- HuggingFace download UI (/admin/hf/files + /admin/download*) ---
    let dlPollTimer = null;
    window._dlBrowse = null;
    window._dlSelectedBytes = 0;

    function fmtBytes(b) {
      if (!b || b <= 0) return '0 B';
      const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
      let i = 0, v = b;
      while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
      return (i === 0 ? v.toFixed(0) : v.toFixed(1)) + ' ' + units[i];
    }

    function dlRepoEntries() {
      const seen = new Map();
      for (const m of (stateMapping && stateMapping.models) || []) {
        const hf = m.huggingface || {};
        const names = [hf.repo].concat(hf.repos || []).filter(Boolean);
        for (const r of names) if (!seen.has(r)) seen.set(r, m.name || '');
      }
      return [...seen.entries()].map(([repo, name]) => ({ repo, name }));
    }

    function hlMatch(text, q) {
      if (!q) return text;
      const i = text.toLowerCase().indexOf(q);
      if (i < 0) return text;
      return text.slice(0, i) +
        '<span style="background:rgba(59,130,246,0.35);border-radius:2px;">' +
        text.slice(i, i + q.length) + '</span>' + text.slice(i + q.length);
    }

    // Accept a pasted HF hyperlink (https://huggingface.co/org/model/...)
    // as readily as a bare org/model slug when filtering and deriving subdir.
    function normalizeRepoInput(v) {
      let s = (v || '').trim();
      s = s.replace(/^https?:\/\/(www\.)?huggingface\.co\//i, '')
           .replace(/^huggingface\.co\//i, '');
      s = s.split(/[?#]/)[0].replace(/\/+$/, '');
      const parts = s.split('/').filter(Boolean);
      return parts.length >= 2 ? parts[0] + '/' + parts[1] : s;
    }

    function onDlRepoInput() {
      const box = document.getElementById('dl-repo-suggest');
      if (!box) return;
      const q = normalizeRepoInput(document.getElementById('dl-repo').value).toLowerCase();
      const entries = dlRepoEntries().filter(e =>
        !q || e.repo.toLowerCase().includes(q) || e.name.toLowerCase().includes(q));
      box.innerHTML = entries.length
        ? entries.map(e => `<div class="dl-sug-row" onmousedown="pickDlRepo('${String(e.repo).replace(/'/g, '')}')" style="padding:6px 10px;cursor:pointer;border-bottom:1px solid var(--border);font-size:12px;">
            <span style="font-family:var(--mono);color:#93c5fd;">${hlMatch(escHtml(e.repo), q)}</span>
            ${e.name ? `<span style="float:right;color:var(--muted);font-size:11px;max-width:45%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escHtml(e.name)}</span>` : ''}
          </div>`).join('')
        : '<div style="padding:8px 10px;color:var(--muted);font-size:12px;">No matching repo — type the slug (org/model) directly.</div>';
      box.style.display = 'block';
    }

    function pickDlRepo(repo) {
      document.getElementById('dl-repo').value = repo;
      document.getElementById('dl-repo-suggest').style.display = 'none';
      onDlRepoChange();
    }

    function openDownloadModal(presetRepo) {
      const inp = document.getElementById('dl-repo');
      if (inp && presetRepo) { inp.value = presetRepo; onDlRepoChange(); }
      window._dlBrowse = null;
      document.getElementById('dl-browse-files').style.display = 'none';
      document.getElementById('dl-selection-summary').style.display = 'none';
      document.getElementById('dl-modal').classList.add('open');
      populateDlCardPicker();
      renderDownloadList();
      if (dlPollTimer) clearInterval(dlPollTimer);
      dlPollTimer = setInterval(renderDownloadList, 3000);
    }

    function closeDownloadModal() {
      const m = document.getElementById('dl-modal');
      if (m) m.classList.remove('open');
      if (dlPollTimer) { clearInterval(dlPollTimer); dlPollTimer = null; }
    }

    function onDlRepoChange() {
      const repo = normalizeRepoInput(document.getElementById('dl-repo').value);
      const sub = document.getElementById('dl-subdir');
      if (repo.includes('/') && (!sub.value || sub.dataset.auto === '1')) {
        sub.value = repo.split('/')[1].toLowerCase();
        sub.dataset.auto = '1';
      }
      window._dlBrowse = null;
      document.getElementById('dl-browse-files').style.display = 'none';
      document.getElementById('dl-selection-summary').style.display = 'none';
    }

    async function browseHfFiles() {
      const repo = normalizeRepoInput(document.getElementById('dl-repo').value);
      if (!repo.includes('/')) { showToast('Enter a valid HF repo slug (org/model)', true); return; }
      const btn = document.getElementById('dl-browse-btn');
      btn.disabled = true; btn.textContent = '⏳ Browsing...';
      try {
        const res = await fetch('/admin/hf/files?repo=' + encodeURIComponent(repo), { cache: 'no-store' });
        const data = await res.json();
        if (!res.ok) throw new Error((data.error && data.error.message) || ('HTTP ' + res.status));
        window._dlBrowse = data;
        const sub = document.getElementById('dl-subdir');
        if (data.suggested_subdir && (!sub.value || sub.dataset.auto === '1')) {
          sub.value = data.suggested_subdir; sub.dataset.auto = '1';
        }
        renderDlBrowseFiles();
        showToast(`Browsed ${repo}: ${dlVisibleFiles(data).length} groups`);
      } catch (e) {
        showToast('Browse failed: ' + e.message, true);
      } finally {
        btn.disabled = false; btn.textContent = '🔎 Browse Files';
      }
    }

    // The download list is card-driven: only groups the matched model
    // card certifies (certified/supported mains and acceptable
    // mmproj/draft companions) are ever shown. Anything not on the
    // card -- undeclared quants, wrong draft kinds, imatrix, repos
    // with no matching card -- does not appear in the list at all.
    // Nothing is preselected; checking a main group auto-checks its
    // bundle companions (see onDlFileToggle).
    function dlVisibleFiles(data) {
      const all = (data && data.files) || [];
      return all.filter(f => f.support === 'certified' || f.support === 'supported' || f.support === 'companion');
    }

    // Card picker: the list of downloadable models comes from the
    // model cards (model_mapping.json), each carrying its HF repo link.
    function populateDlCardPicker() {
      const sel = document.getElementById('dl-card-select');
      if (!sel) return;
      const models = ((stateMapping && stateMapping.models) || []).filter(m => {
        const hf = m.huggingface || {};
        return !!(hf.repo || (hf.repos && hf.repos.length));
      });
      window._dlCards = models;
      sel.innerHTML = '<option value="">— pick a model card —</option>' + models.map((m, i) => {
        const hf = m.huggingface || {};
        const repo = hf.repo || (hf.repos || [])[0] || '';
        return `<option value="" data-i="${i}">${escHtml(m.name || m.id)} · ${escHtml(repo)}</option>`;
      }).join('');
    }

    function onDlCardPick(sel) {
      const opt = sel.selectedOptions && sel.selectedOptions[0];
      const link = document.getElementById('dl-card-link');
      if (!opt || opt.dataset.i === undefined) { if (link) link.innerHTML = ''; return; }
      const m = (window._dlCards || [])[parseInt(opt.dataset.i, 10)];
      if (!m) return;
      const hf = m.huggingface || {};
      const repo = hf.repo || (hf.repos || [])[0] || '';
      document.getElementById('dl-repo').value = repo;
      const sub = document.getElementById('dl-subdir');
      if (m.default_subdir) { sub.value = m.default_subdir; sub.dataset.auto = '1'; }
      window._dlBrowse = null;
      document.getElementById('dl-browse-files').style.display = 'none';
      document.getElementById('dl-selection-summary').style.display = 'none';
      if (link) link.innerHTML = repo ? `<a href="https://huggingface.co/${escHtml(repo)}" target="_blank" rel="noopener">${escHtml(repo)}</a>` : '';
      browseHfFiles();
    }

    function renderDlBrowseFiles() {
      const box = document.getElementById('dl-browse-files');
      const data = window._dlBrowse;
      if (!data) { box.style.display = 'none'; return; }
      const files = dlVisibleFiles(data);
      if (!files.length) {
        const msg = data.card_id
          ? 'No card-certified files found in this repo for this model card.'
          : 'This repo does not match any model card (model_mapping.json), so it is not in the download list. Pick a model card above.';
        box.innerHTML = `<div style="padding:10px;color:var(--muted);font-size:12px;">${msg}</div>`;
        box.style.display = 'block';
        updateDlSelection();
        return;
      }
      const cardHead = data.card_id ? `<div style="padding:6px 10px;border-bottom:1px solid var(--border);font-size:12px;color:var(--muted);">Card: <span style="color:#93c5fd;font-family:var(--mono);">${escHtml(data.card_name || data.card_id)}</span> · certified bundle below — pick a main quant, companions follow.</div>` : '';
      box.innerHTML = cardHead + files.map((f, i) => {
        const onDisk = f.on_disk ? '<span class="badge badge-green">on disk</span>' : '';
        const full = f.full_repo ? '<span class="badge badge-amber">full repo</span>' : '';
        const sup = f.support === 'certified' ? '<span class="badge badge-green">✓ certified</span>'
          : f.support === 'companion' ? `<span class="badge badge-primary">bundle ${escHtml(f.role === 'mmproj' ? 'mmproj' : (f.kind || 'draft'))}</span>`
          : '<span class="badge badge-green">card-supported</span>';
        return `<label style="display:flex;gap:8px;align-items:center;padding:6px 10px;border-bottom:1px solid var(--border);cursor:pointer;">
          <input type="checkbox" class="dl-file-cb" data-idx="${i}" onchange="onDlFileToggle(this)" />
          <span style="flex:1;font-size:12px;font-family:var(--mono);">${escHtml(f.name || f.id)}</span>
          <span class="badge">${escHtml(f.quant || '?')}</span>
          ${f.shards > 1 ? `<span class="badge">${f.shards} shards</span>` : ''}
          <span class="badge badge-primary">${fmtBytes(f.size_bytes)}</span>
          ${sup}${full}${onDisk}
        </label>`;
      }).join('');
      box.style.display = 'block';
      updateDlSelection();
    }

    function dlSelectedGroups() {
      const data = window._dlBrowse;
      if (!data) return [];
      const files = dlVisibleFiles(data);
      const out = [];
      const seen = new Set();
      for (const cb of document.querySelectorAll('.dl-file-cb:checked')) {
        const f = files[parseInt(cb.dataset.idx, 10)];
        if (f && !seen.has(f.id)) { seen.add(f.id); out.push(f); }
      }
      // A full-repo group already contains every other file; never
      // combine it with individual groups (would double-count bytes
      // and re-download the same files).
      const full = out.find(f => f.full_repo);
      return full ? [full] : out;
    }

    function dlSizeToken(s) {
      const m = String(s || '').match(/(\d+(?:\.\d+)?)b/i);
      return m ? m[1] : '';
    }

    // Bundle companions for a main group: the card-acceptable mmproj
    // (single one, else size-token match, else BF16/F16/Q8_0) and the
    // single recommended draft (prefer Q8_0, then BF16/F16).
    function dlCompanionIdx(files, mainIdx) {
      const main = files[mainIdx];
      const out = [];
      const indexed = files.map((f, i) => [f, i]);
      const mm = indexed.filter(([f]) => f.role === 'mmproj' && f.support === 'companion');
      if (mm.length === 1) {
        out.push(mm[0][1]);
      } else if (mm.length > 1) {
        const sz = dlSizeToken(main.name || main.id);
        const pref = ['BF16', 'F16', 'Q8_0'];
        const pick = mm.find(([f]) => sz && dlSizeToken(f.name || f.id) === sz)
          || mm.find(([f]) => pref.includes(String(f.quant || '').toUpperCase()))
          || mm[0];
        out.push(pick[1]);
      }
      const drafts = indexed.filter(([f]) => f.role === 'draft' && f.support === 'companion');
      if (drafts.length) {
        const pref = ['Q8_0', 'BF16', 'F16', 'Q6_K', 'Q5_K', 'Q4_K', 'Q4_K_M'];
        const rank = q => { const i = pref.indexOf(String(q || '').toUpperCase()); return i < 0 ? pref.length : i; };
        drafts.sort((a, b) => (rank(a[0].quant) - rank(b[0].quant)) || ((/shared/i.test(a[0].name || '') ? 1 : 0) - (/shared/i.test(b[0].name || '') ? 1 : 0)));
        out.push(drafts[0][1]);
      }
      return out;
    }

    function onDlFileToggle(el) {
      const data = window._dlBrowse;
      if (data) {
        const files = dlVisibleFiles(data);
        const me = files[parseInt(el.dataset.idx, 10)];
        if (me && el.checked) {
          document.querySelectorAll('.dl-file-cb').forEach(cb => {
            if (cb === el) return;
            const f = files[parseInt(cb.dataset.idx, 10)];
            if (!f) return;
            if (me.full_repo || f.full_repo) cb.checked = false;
          });
        }
        // Bundle sync: companions follow checked mains. Manual
        // companion toggles are respected (sync only runs on mains).
        if (me && me.role === 'main') {
          const byIdx = {};
          document.querySelectorAll('.dl-file-cb').forEach(cb => { byIdx[parseInt(cb.dataset.idx, 10)] = cb; });
          files.forEach((f, i) => { if ((f.role === 'mmproj' || f.role === 'draft') && byIdx[i]) byIdx[i].checked = false; });
          files.forEach((f, i) => {
            if (f.role === 'main' && byIdx[i] && byIdx[i].checked) {
              dlCompanionIdx(files, i).forEach(ci => { if (byIdx[ci]) byIdx[ci].checked = true; });
            }
          });
        }
      }
      updateDlSelection();
    }

    function updateDlSelection() {
      const sel = dlSelectedGroups();
      const bytes = sel.reduce((s, f) => s + (f.size_bytes || 0), 0);
      window._dlSelectedBytes = bytes;
      const el = document.getElementById('dl-selection-summary');
      el.textContent = sel.length
        ? `Selected ${sel.length} group(s): ${fmtBytes(bytes)}${sel.some(f => f.full_repo) ? ' (full repo)' : ''}`
        : '';
      el.style.display = sel.length ? 'block' : 'none';
    }

    async function startDownload() {
      const repo = normalizeRepoInput(document.getElementById('dl-repo').value);
      if (!repo.includes('/')) { showToast('Enter a valid HF repo slug (org/model)', true); return; }
      const sel = dlSelectedGroups();
      // Full-repo downloads come from the Browse bundle group ("Full Safetensors
      // Model ..."); there is no separate checkbox — selecting it sends full_repo.
      const full = sel.some(f => f.full_repo);
      if (!full && !sel.length) { showToast('Select at least one file group in Browse', true); return; }
      const body = {
        repo,
        target_subdir: (document.getElementById('dl-subdir').value || '').trim() || undefined,
        full_repo: full
      };
      if (!full) {
        body.files = [...new Set(sel.flatMap(f => f.files || []))];
        body.total_bytes = window._dlSelectedBytes;
      }
      const btn = document.getElementById('dl-start-btn');
      btn.disabled = true;
      try {
        const res = await fetch('/admin/download', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body)
        });
        const data = await res.json();
        if (!res.ok) throw new Error((data.error && data.error.message) || ('HTTP ' + res.status));
        showToast(`Download started: ${data.id} → ${data.target_dir}`);
        window._dlBrowse = null;
        document.getElementById('dl-browse-files').style.display = 'none';
        document.getElementById('dl-selection-summary').style.display = 'none';
        renderDownloadList();
      } catch (e) {
        showToast('Download failed: ' + e.message, true);
      } finally {
        btn.disabled = false;
      }
    }

    async function cancelDownload(id) {
      if (!confirm('Cancel download job ' + id + '?')) return;
      try {
        const res = await fetch('/admin/download/cancel', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ id })
        });
        const data = await res.json();
        if (!res.ok) throw new Error((data.error && data.error.message) || ('HTTP ' + res.status));
        showToast('Cancelled ' + id);
        renderDownloadList();
      } catch (e) {
        showToast('Cancel failed: ' + e.message, true);
      }
    }

    async function renderDownloadList() {
      const box = document.getElementById('dl-jobs-box');
      if (!box) return;
      let data;
      try {
        const res = await fetch('/admin/downloads', { cache: 'no-store' });
        if (res.status === 401) return;
        data = await res.json();
        if (!res.ok) throw new Error((data.error && data.error.message) || ('HTTP ' + res.status));
      } catch (_) {
        return;
      }
      const diskEl = document.getElementById('dl-disk-info');
      if (diskEl) diskEl.textContent = `Models dir: ${data.models_dir || '?'} · free ${fmtBytes(data.disk_free_bytes)} / ${fmtBytes(data.disk_total_bytes)}`;
      const jobs = data.jobs || [];
      if (!jobs.length) {
        box.innerHTML = '<div style="padding:10px;color:var(--muted);font-size:12px;">No download jobs yet.</div>';
        return;
      }
      box.innerHTML = jobs.map(j => {
        const pct = j.expected_bytes > 0 ? Math.min(100, (j.downloaded_bytes / j.expected_bytes) * 100) : 0;
        const statusBadge = j.status === 'running'
          ? '<span class="badge badge-primary">RUNNING</span>'
          : j.status === 'completed'
            ? '<span class="badge badge-green">DONE</span>'
            : `<span class="badge">${escHtml(j.status || '?')}</span>`;
        const bar = j.expected_bytes > 0
          ? `<div style="height:6px;background:#1e293b;border-radius:3px;margin-top:4px;"><div style="height:6px;width:${pct.toFixed(1)}%;background:${j.status === 'running' ? 'var(--accent)' : 'var(--green)'};border-radius:3px;"></div></div>`
          : '';
        const cancelBtn = j.status === 'running'
          ? `<button class="btn-sm btn-danger" onclick="cancelDownload('${escHtml(j.id)}')">⏹ Cancel</button>`
          : '';
        const log = j.log_tail
          ? `<pre style="margin:6px 0 0;background:#090c10;border:1px solid var(--border);border-radius:6px;padding:6px 8px;font-size:11px;color:#94a3b8;max-height:90px;overflow-y:auto;white-space:pre-wrap;">${escHtml(j.log_tail)}</pre>`
          : '';
        return `<div style="border:1px solid var(--border);border-radius:8px;padding:8px 10px;">
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;font-size:12px;">
            <span style="font-family:var(--mono);color:#93c5fd;">${escHtml(j.repo)}</span>
            <span class="badge">→ ${escHtml(j.target_subdir || '')}</span>
            ${statusBadge}
            <span style="font-family:var(--mono);color:var(--muted);">${fmtBytes(j.downloaded_bytes)}${j.expected_bytes > 0 ? ' / ' + fmtBytes(j.expected_bytes) : ''}</span>
            ${j.status !== 'running' && j.exit_code !== undefined && j.exit_code !== null ? `<span class="badge">exit ${j.exit_code}</span>` : ''}
            <span style="flex:1;"></span>
            ${cancelBtn}
          </div>
          ${bar}
          ${j.error ? `<div style="margin-top:4px;font-size:11px;color:var(--red);">${escHtml(j.error)}</div>` : ''}
          ${log}
        </div>`;
      }).join('');
    }

    const GPU_COLOR = '#3b82f6';
    const NPU_COLOR = '#f59e0b';

    function backendOf(m) {
      const b = (m && m.backend ? String(m.backend) : 'gpu').toLowerCase();
      return b === 'npu' ? 'NPU' : 'GPU';
    }

    function renderBackendBadge(m) {
      const be = backendOf(m);
      if (be === 'NPU') return `<span class="badge badge-amber" title="Runs on the XDNA2 NPU (own engine process, or flm for D3)">⚡ NPU</span>`;
      return `<span class="badge badge-primary" title="Runs on GPU (HIP in-process)">🎮 GPU</span>`;
    }

    function supportsDevice(m, dev) {
      if (m.sidecar) return backendOf(m) === dev;
      const entry = m._mapping || findMappingForCatalog(m);
      if (dev === 'NPU') {
        if (backendOf(m) === 'NPU' || m.npu_capable) return true;
        return mappingSupportsNpu(entry);
      }
      if (dev === 'GPU') {
        if (backendOf(m) === 'GPU') return true;
        return mappingSupportsGpu(entry);
      }
      return true;
    }

    function renderDevicePills() {
      const devContainer = document.getElementById('dev-pills');
      if (!devContainer) return;
      const models = stateCatalog.models || [];
      const counts = { ALL: models.length, GPU: 0, NPU: 0 };
      models.forEach(m => {
        if (supportsDevice(m, 'GPU')) counts.GPU += 1;
        if (supportsDevice(m, 'NPU')) counts.NPU += 1;
      });
      const defs = [
        { key: 'ALL', label: 'All Devices' },
        { key: 'GPU', label: '🎮 GPU' },
        { key: 'NPU', label: '⚡ NPU' }
      ];
      devContainer.innerHTML = '';
      defs.forEach(dd => {
        if (dd.key !== 'ALL' && !counts[dd.key]) return;
        const el = document.createElement('span');
        el.className = 'cap-tab' + (selectedDevice === dd.key ? ' active' : '');
        el.setAttribute('data-dev', dd.key);
        el.innerHTML = `<span>${dd.label}</span><span class="cap-cnt">${counts[dd.key]}</span>`;
        el.onclick = () => {
          selectedDevice = dd.key;
          renderDevicePills();
          renderCapPills();
          renderCatalog();
        };
        devContainer.appendChild(el);
      });
    }

    function renderCapabilityBadges(caps) {
      const list = Array.isArray(caps) ? caps : [];
      return list.map(c => {
        if (c === 'CHAT')      return `<span class="cap-pill cap-chat" title="Chat / Reasoning LLM (/v1/chat/completions)">💬 CHAT</span>`;
        if (c === 'DECIDE')    return `<span class="cap-pill cap-decide" title="D3 Fast Decision Engine (/v1/systemone)">⚡ DECIDE</span>`;
        if (c === 'EMBEDDING') return `<span class="cap-pill cap-embed" title="Vector Embeddings (/v1/embeddings)">🧬 EMBEDDING</span>`;
        if (c === 'RERANKER')  return `<span class="cap-pill cap-rerank" title="Cross-Encoder / Relevance Reranker (/v1/reranking)">🎯 RERANKER</span>`;
        if (c === 'VISION')    return `<span class="cap-pill cap-vision" title="Multimodal Vision (Image Input)">👁 VISION</span>`;
        if (c === 'IMAGE')     return `<span class="cap-pill cap-vision" title="Image Generation">🎨 IMAGE</span>`;
        if (c === 'AUDIO' || c === 'SPEECH') return `<span class="cap-pill cap-audio" title="Multimodal Audio">🎧 AUDIO</span>`;
        if (c === 'TOOLS')     return `<span class="cap-pill cap-tools" title="Function & Tool Calling">🛠 TOOLS</span>`;
        if (c === 'MTP' || c === 'DFLASH2' || c === 'DSPARK')
          return `<span class="cap-pill cap-spec" title="Speculative Decoding (${c})">⚡ ${c}</span>`;
        return `<span class="cap-pill">${c}</span>`;
      }).join('');
    }

    function showToast(msg, isError = false) {
      const t = document.getElementById('toast');
      t.textContent = msg;
      t.style.borderColor = isError ? 'var(--red)' : '#475569';
      t.style.display = 'block';
      clearTimeout(window._toastTimer);
      window._toastTimer = setTimeout(() => { t.style.display = 'none'; }, 4200);
    }

    function fmtGiB(mib) {
      if (!mib && mib !== 0) return '0.0 GiB';
      return (mib / 1024).toFixed(1) + ' GiB';
    }

    function fmtDuration(ms) {
      if (ms < 1000) return ms + 'ms';
      const s = Math.floor(ms / 1000);
      if (s < 60) return s + 's';
      const m = Math.floor(s / 60);
      if (m < 60) return m + 'm ' + (s % 60) + 's';
      const h = Math.floor(m / 60);
      return h + 'h ' + (m % 60) + 'm';
    }

    let isServerOnline = true;

    function setConnStatus(mode, text) {
      const pill = document.getElementById('conn-pill');
      if (mode === 'online') {
        pill.style.color = 'var(--green)';
        pill.style.background = 'rgba(16, 185, 129, 0.12)';
        pill.style.borderColor = 'rgba(16, 185, 129, 0.3)';
      } else if (mode === 'starting') {
        pill.style.color = 'var(--amber)';
        pill.style.background = 'rgba(245, 158, 11, 0.14)';
        pill.style.borderColor = 'rgba(245, 158, 11, 0.38)';
      } else {
        pill.style.color = 'var(--red)';
        pill.style.background = 'rgba(239, 68, 68, 0.15)';
        pill.style.borderColor = 'rgba(239, 68, 68, 0.42)';
      }
      pill.innerHTML = `<span class="status-dot"></span> ${text}`;
    }

    async function fetchStatus() {
      if (authLocked || restartingServer) return false;
      try {
        const res = await fetch('/admin/models', { cache: 'no-store' });
        if (res.status === 401) return false;
        if (res.status === 503) {
          isServerOnline = false;
          setConnStatus('starting', `Starting (:${livePort()})`);
          const b = document.getElementById('loading-banner');
          b.style.display = 'flex';
          document.getElementById('loading-title').textContent = 'Starting mbufo service & loading primary model into GPU/UMA...';
          document.getElementById('loading-sub').textContent = 'Admin API will activate automatically once startup model finishes loading';
          document.getElementById('loading-elapsed').textContent = 'BOOTING';
          return false;
        }
        if (!res.ok) throw new Error('HTTP ' + res.status);
        stateModels = await res.json();
        if (stateModels.build_sha) {
          if (uiBootSha === null) {
            uiBootSha = stateModels.build_sha;
          } else if (stateModels.build_sha !== uiBootSha) {
            showToast('Server updated — reloading Admin UI...');
            setTimeout(() => window.location.reload(), 600);
            return true;
          }
        }
        isServerOnline = true;
        setConnStatus('online', `Online (:${livePort()})`);
        const nextLoadedSig = (stateModels.models || []).map(m => m.id || '').sort().join(',');
        const loadedChanged = (window._lastLoadedSig !== undefined && window._lastLoadedSig !== nextLoadedSig);
        window._lastLoadedSig = nextLoadedSig;
        renderLoadingBanner();
        renderMemoryBar();
        renderLoadedModels();
        if (loadedChanged) {
          fetchCatalog();
        }
        if (document.getElementById('settings-modal')?.classList.contains('open') && window._settingsTab === 'mcp') {
          renderMcpTab();
        }
        return true;
      } catch (e) {
        if (authLocked || restartingServer) return false;
        isServerOnline = false;
        setConnStatus('offline', `Offline (:${livePort()} Stopped)`);
        stateModels = { models: [], memory: {}, loading: { active: false } };
        const b = document.getElementById('loading-banner');
        b.style.display = 'flex';
        document.getElementById('loading-title').textContent = 'mbufo.service (:8741) is currently stopped or unreachable';
        document.getElementById('loading-sub').textContent = 'Another benchmark/process may have stopped mbufo.service. Dashboard will reconnect automatically when :8741 restarts.';
        document.getElementById('loading-elapsed').textContent = 'OFFLINE';
        document.getElementById('mem-rss-badge').textContent = 'mbufo RSS: OFFLINE';
        document.getElementById('mem-numbers').textContent = 'Service :8741 unreachable — cached telemetry cleared';
        document.getElementById('mem-bar').innerHTML = '';
        document.getElementById('mem-legend').innerHTML = '';
        document.getElementById('loaded-count').textContent = '0 loaded (offline)';
        document.getElementById('loaded-list').innerHTML =
          `<div style="padding:24px;text-align:center;color:var(--red);border:1px dashed rgba(239,68,68,0.4);border-radius:8px;">mbufo.service (:8741) is offline. Stale model cards cleared.</div>`;
        return false;
      }
    }

    async function fetchCatalog() {
      try {
        const res = await fetch('/admin/catalog', { cache: 'no-store' });
        if (!res.ok) return false;
        stateCatalog = await res.json();
        renderDevicePills();
        renderCapPills();
        renderCatalog();
        if (document.getElementById('settings-modal')?.classList.contains('open') && window._settingsTab === 'mcp') {
          renderMcpTab();
        }
        const rootsEl = document.getElementById('catalog-roots');
        if (rootsEl) {
          const roots = stateCatalog.scan_roots || [];
          rootsEl.textContent = roots.length ? roots.join(' · ') : '(default scan roots)';
          rootsEl.title = 'Directories scanned for the catalog (server $MBUFO_MODELS_DIR plus loaded-model ancestors)';
        }
        return true;
      } catch (e) {
        return false;
      }
    }

    async function refreshAll(manual = false) {
      const mappingPromise = fetchModelMapping().then(ok => {
        if (ok && stateCatalog && stateCatalog.models) {
          renderDevicePills();
          renderCapPills();
          renderCatalog();
        }
        return ok;
      });
      const [okStatus] = await Promise.all([
        fetchStatus(),
        fetchCatalog(),
        checkServerUpdate(manual),
        loadSettingsSummary()
      ]);
      if (manual && !authLocked) {
        await mappingPromise;
        if (okStatus) showToast(`Refreshed (mapping: ${mappingSource})`);
        else showToast(`Cannot reach :${livePort()} — mbufo.service is currently stopped`, true);
      }
    }

    function renderLoadingBanner() {
      const b = document.getElementById('loading-banner');
      const ld = stateModels.loading;
      const cancelBtn = document.getElementById('loading-cancel');
      if (ld && ld.active) {
        b.style.display = 'flex';
        document.getElementById('loading-title').textContent = 'Loading model "' + ld.id + '" into GPU/UMA memory...';
        document.getElementById('loading-sub').textContent = ld.cancel_requested
          ? (ld.path + ' — cancellation requested, aborting at next checkpoint…')
          : ld.path;
        document.getElementById('loading-elapsed').textContent = (ld.elapsed_ms / 1000).toFixed(1) + 's';
        if (cancelBtn) {
          cancelBtn.style.display = ld.cancel_requested ? 'none' : '';
          cancelBtn.disabled = !!ld.cancel_requested;
        }
      } else {
        b.style.display = 'none';
        if (cancelBtn) cancelBtn.style.display = 'none';
      }
    }

    async function cancelCurrentLoad() {
      const ld = stateModels.loading || {};
      const id = ld.id || '';
      try {
        const res = await fetch('/admin/load/cancel', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ id })
        });
        const data = await res.json();
        if (data.cancelled) {
          showToast(`Cancelling load of "${id}"…`);
        } else {
          showToast(data.note || 'No cancellable load in progress', true);
        }
        await fetchStatus();
      } catch (e) {
        showToast('Cancel failed: ' + e.message, true);
      }
    }

    function renderMemoryBar() {
      const mem = stateModels.memory || {};
      const totalMib = mem.host_total_mib || mem.device_total_mib || 0;
      const availMib = mem.host_available_mib || mem.device_free_mib || 0;
      const rssMib = mem.process_rss_mib || 0;

      document.getElementById('mem-rss-badge').textContent = 'mbufo RSS: ' + fmtGiB(rssMib);
      document.getElementById('mem-numbers').textContent =
        'Available: ' + fmtGiB(availMib) + ' / Total Unified RAM: ' + fmtGiB(totalMib) +
        ' (Safety Reserve: ' + fmtGiB(mem.safety_margin_mib || 2048) + ')';

      const bar = document.getElementById('mem-bar');
      const legend = document.getElementById('mem-legend');
      bar.innerHTML = '';
      legend.innerHTML = '';

      let modelsSumMib = 0;
      const models = stateModels.models || [];
      models.forEach(m => {
        modelsSumMib += (m.estimated_resident_mib || m.file_size_mib || 2048);
      });

      const usedTotalMib = Math.max(0, totalMib - availMib);
      const scaleDenom = Math.max(totalMib, modelsSumMib + availMib);

      models.forEach((m, idx) => {
        const est = m.estimated_resident_mib || m.file_size_mib || 2048;
        const pct = Math.max(1.5, Math.min(100, (est / scaleDenom) * 100));
        const be = backendOf(m);
        const color = be === 'NPU' ? NPU_COLOR : GPU_COLOR;

        const seg = document.createElement('div');
        seg.className = 'mem-seg';
        seg.style.width = pct + '%';
        seg.style.background = color;
        seg.title = be + ' · ' + m.id + ': ~' + fmtGiB(est);
        if (pct > 6) seg.textContent = be + ' · ' + m.id + ' (' + fmtGiB(est) + ')';
        bar.appendChild(seg);

        const item = document.createElement('div');
        item.className = 'mem-legend-item';
        item.innerHTML = `<span class="mem-swatch" style="background:${color}"></span><strong>${be} · ${m.id}</strong> (~${fmtGiB(est)})`;
        legend.appendChild(item);
      });

      const otherSystemMib = Math.max(0, usedTotalMib - modelsSumMib);
      if (otherSystemMib > 512) {
        const pct = Math.max(1, (otherSystemMib / scaleDenom) * 100);
        const seg = document.createElement('div');
        seg.className = 'mem-seg';
        seg.style.width = pct + '%';
        seg.style.background = '#334155';
        seg.title = 'OS / KV Buffers / Other: ' + fmtGiB(otherSystemMib);
        if (pct > 7) seg.textContent = 'System & KV (' + fmtGiB(otherSystemMib) + ')';
        bar.appendChild(seg);

        const item = document.createElement('div');
        item.className = 'mem-legend-item';
        item.innerHTML = `<span class="mem-swatch" style="background:#334155"></span><span>System & KV Pools (${fmtGiB(otherSystemMib)})</span>`;
        legend.appendChild(item);
      }

      const gateBanner = document.getElementById('gate-banner');
      const safeAvail = Math.max(0, availMib - (mem.safety_margin_mib || 2048));
      if (previewModel) {
        const needMib = previewModel.estMib;
        const pct = Math.min((availMib / scaleDenom) * 100, (needMib / scaleDenom) * 100);
        if (pct > 0.5) {
          const seg = document.createElement('div');
          seg.className = 'mem-seg mem-seg-preview';
          seg.style.width = pct + '%';
          seg.textContent = '+' + fmtGiB(needMib);
          bar.appendChild(seg);
        }
        if (needMib <= safeAvail) {
          const msg = `✓ ${previewModel.name} (~${fmtGiB(needMib)}) fits alongside currently loaded models without eviction!`;
          gateBanner.title = msg;
          gateBanner.style.borderColor = 'rgba(16,185,129,0.4)';
          gateBanner.style.background = 'rgba(16,185,129,0.1)';
          gateBanner.style.color = '#6ee7b7';
          gateBanner.innerHTML = `<span>✓ <strong>${previewModel.name}</strong> (~${fmtGiB(needMib)}) fits alongside currently loaded models without eviction!</span><span>Free after load: ~${fmtGiB(safeAvail - needMib)}</span>`;
        } else {
          const msg = `⚠ ${previewModel.name} needs ~${fmtGiB(needMib)} (Safe free: ${fmtGiB(safeAvail)}). Loading will trigger LRU eviction of idle models if allow_evict=true.`;
          gateBanner.title = msg;
          gateBanner.style.borderColor = 'rgba(245,158,11,0.45)';
          gateBanner.style.background = 'rgba(245,158,11,0.12)';
          gateBanner.style.color = '#fcd34d';
          gateBanner.innerHTML = `<span>⚠ <strong>${previewModel.name}</strong> needs ~${fmtGiB(needMib)} (Safe free: ${fmtGiB(safeAvail)}). Loading will trigger LRU eviction of idle models if allow_evict=true.</span><span>Shortfall: ~${fmtGiB(needMib - safeAvail)}</span>`;
        }
      } else {
        gateBanner.title = '';
        gateBanner.style.borderColor = 'var(--border)';
        gateBanner.style.background = 'rgba(148, 163, 184, 0.06)';
        gateBanner.style.color = 'var(--muted)';
        gateBanner.innerHTML = `<span>Hover over any model in the Catalog to preview memory fit & LRU eviction impact</span><span>Safe Free Pool: ${fmtGiB(safeAvail)}</span>`;
      }

      const freeItem = document.createElement('div');
      freeItem.className = 'mem-legend-item';
      freeItem.innerHTML = `<span class="mem-swatch" style="background:#090c10;border:1px solid #475569"></span><span>Free Available (${fmtGiB(availMib)})</span>`;
      legend.appendChild(freeItem);
    }

    function findStartupEntry(m) {
      const list = (stateSettings && stateSettings.startup_models) || [];
      if (!m) return null;
      const mp = m.model_path || m.path || '';
      const mid = m.id || m.id_suggestion || '';
      return list.find(x => (mid && x.id === mid) || (!m.sidecar && mp && x.path === mp)) || null;
    }

    function buildStartupRecordFromLoaded(loaded) {
      return {
        configured: true,
        primary: !!loaded.is_default,
        sidecar: !!loaded.sidecar,
        task: loaded.task || '',
        id: loaded.id,
        aliases: Array.isArray(loaded.aliases) ? loaded.aliases : [],
        path: loaded.model_path || loaded.path || '',
        device: (loaded.backend || '').toLowerCase() === 'npu' ? 'npu' : 'gpu',
        max_context: loaded.context_length || 0,
        session_count: loaded.total_sessions || 1,
        kv_cache_quant: loaded.kv_cache_quant || 'q8',
        npu_quant: loaded.npu_quant || '',
        speculative: loaded.speculative_mode || 'off',
        draft_model_path: loaded.draft_model_path || '',
        vision_model_path: loaded.vision_model_path || '',
        enable_yarn: !!loaded.enable_yarn,
        enable_disk_cache: loaded.enable_disk_cache !== false,
        image_dtype: loaded.image_dtype || '',
        image_steps: loaded.image_steps || 0,
        image_size: loaded.image_size || '',
        image_cpu_offload: loaded.image_cpu_offload || ''
      };
    }

    async function toggleLoadedAutoLoad(id, add) {
      const loaded = (stateModels.models || []).find(x => x.id === id);
      if (!loaded) {
        showToast('Loaded model "' + id + '" not found', true);
        return;
      }
      const existing = findStartupEntry(loaded);
      const body = add
        ? { upsert_startup_model: buildStartupRecordFromLoaded(loaded) }
        : { remove_startup_model: existing ? existing.id : loaded.id };
      try {
        const res = await fetch('/admin/settings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body)
        });
        const data = await res.json();
        if (!res.ok || data.error) {
          showToast('Failed to update startup auto-load: ' + (data.error ? data.error.message : res.statusText), true);
          return;
        }
        stateSettings = Object.assign({}, stateSettings || {}, data);
        renderLoadedModels();
        if (document.getElementById('settings-modal').classList.contains('open')) {
          renderStartupModelCards();
          syncMcpToggleUi();
        }
        showToast(add ? `Added "${id}" to startup auto-load list` : `Removed "${id}" from startup auto-load list`);
      } catch (e) {
        showToast('Error: ' + e.message, true);
      }
    }

    function renderLoadedModels() {
      const container = document.getElementById('loaded-list');
      const allModels = stateModels.models || [];
      const models = allModels;
      const nGpu = allModels.filter(m => backendOf(m) === 'GPU').length;
      const nNpu = allModels.filter(m => backendOf(m) === 'NPU').length;
      document.getElementById('loaded-count').textContent =
        allModels.length + ' loaded (🎮 ' + nGpu + ' GPU · ⚡ ' + nNpu + ' NPU)';

      if (models.length === 0) {
        container.innerHTML = `<div style="padding:24px;text-align:center;color:var(--muted);">No models currently loaded. Choose one from the Catalog to load.</div>`;
        return;
      }

      container.innerHTML = '';
      models.forEach((m, idx) => {
        const card = document.createElement('div');
        const be = backendOf(m);
        const isPinned = !!findStartupEntry(m);
        card.className = 'model-card' + (m.is_default ? ' is-default' : '');
        card.style.borderLeft = '3px solid ' + (be === 'NPU' ? NPU_COLOR : GPU_COLOR);

        const badges = [];
        badges.push(renderBackendBadge(m));
        if (m.sidecar) badges.push(`<span class="badge badge-green">RUNNING</span>`);
        if (m.is_default) badges.push(`<span class="badge badge-primary">★ PRIMARY DEFAULT</span>`);
        else if (m.lru_rank > 0 && !m.sidecar) badges.push(`<span class="badge">LRU #${m.lru_rank}</span>`);
        if (isPinned) badges.push(`<span class="badge badge-amber" title="Loads automatically on server boot or restart">📌 AUTO-LOAD</span>`);
        if (m.ready && !m.sidecar) badges.push(`<span class="badge badge-green">READY</span>`);
        badges.push(renderCapabilityBadges(m.capabilities || []));
        if (!m.sidecar) badges.push(`<span class="badge">CTX: ${(m.context_length / 1024).toFixed(0)}K</span>`);
        badges.push(`<span class="badge">~${fmtGiB(m.estimated_resident_mib || m.file_size_mib)}</span>`);

        const slotsHtml = (m.sessions || []).map(s => {
          const cls = s.busy ? 'slot-pill busy' : 'slot-pill';
          const tok = s.cached_tokens ? ` · ${s.cached_tokens} tok` : '';
          return `<span class="${cls}">Slot #${s.index}: ${s.busy ? 'BUSY' : 'IDLE'}${tok}</span>`;
        }).join('');

        card.innerHTML = `
          <div class="model-top">
            <div>
              <div class="model-id">
                <span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${be === 'NPU' ? NPU_COLOR : GPU_COLOR}"></span>
                <span>${m.id}</span>
                ${badges.join('')}
              </div>
              <div class="model-path">${m.model_path}</div>
            </div>
          <div class="model-actions">
            <button class="btn-sm ${isPinned ? 'badge-amber' : ''}" onclick="toggleLoadedAutoLoad(decodeURIComponent('${encodeURIComponent(m.id)}'), ${isPinned ? 'false' : 'true'})" title="${isPinned ? 'Remove from startup auto-load list' : 'Add to startup auto-load list'}">${isPinned ? '📌 Unpin' : '📌 Auto-Load'}</button>
            <button class="btn-sm" onclick="openRoutesModal(decodeURIComponent('${encodeURIComponent(m.id)}'), ${m.sidecar ? 'true' : 'false'})" title="List the API routes of this model, with copyable URLs">🔗 Routes</button>
            <button class="btn-sm" onclick="openReloadModal(decodeURIComponent('${encodeURIComponent(m.id)}'))" title="Reconfigure parameters & reload this model">⚙ Configure</button>
            ${m.sidecar
              ? `<button class="btn-sm btn-danger" onclick="ejectModel(decodeURIComponent('${encodeURIComponent(m.id)}'), false)">⏏ Eject</button>`
              : `${(!m.is_default && m.task !== 'embedding' && m.task !== 'reranker') ? `<button class="btn-sm" onclick="setPrimaryModel(decodeURIComponent('${encodeURIComponent(m.id)}'))">★ Set Primary</button>` : ''}
                  <button class="btn-sm btn-danger" onclick="ejectModel(decodeURIComponent('${encodeURIComponent(m.id)}'), ${m.busy})">⏏ Eject</button>`}
          </div>
        </div>
        ${m.sidecar
          ? `<div class="slots-bar">
               <span style="font-size:11px;color:var(--muted);">${m.task === 'image_generation' && be === 'NPU'
                 ? `XDNA2 NPU in-process image pipeline (text encoder → DiT → VAE)`
                 : m.task === 'image_generation'
                 ? `ROCm diffusers sidecar · dtype: ${escHtml(m.image_dtype || 'bf16')} · steps: ${m.image_steps || 4} · size: ${escHtml(m.image_size || '1024x1024')} · offload: ${escHtml(m.image_cpu_offload || 'none')}`
                 : (be === 'NPU' ? 'XDNA2 NPU in-process server (own process)' : 'Sidecar process')}${m.pid > 0 ? ' · pid ' + m.pid : ''}${m.external ? ' (externally started, adopted)' : ''} · POST ${escHtml(m.endpoint || '')}</span>
             </div>`
          : be === 'NPU'
            ? `<div class="slots-bar">
                 <span style="font-size:11px;color:#fbbf24;">⚡ XDNA2 NPU2 · Serialized queue (NpuScheduler)</span>
                 <span style="margin-left:auto;font-size:11px;color:var(--muted);">Idle: ${fmtDuration(m.idle_ms || 0)}</span>
               </div>`
            : `<div class="slots-bar">${slotsHtml}</div>`}
        `;
        container.appendChild(card);
      });
    }

    function renderCapPills() {
      const capContainer = document.getElementById('cap-pills');
      const models = stateCatalog.models || [];
      const capDefs = [
        { key: 'ALL',       label: 'All Capabilities', match: () => true },
        { key: 'CHAT',      label: '💬 Chat LLM',     match: m => (m.capabilities || []).includes('CHAT') },
        { key: 'DECIDE',    label: '⚡ Decide (D3)',  match: m => (m.capabilities || []).includes('DECIDE') },
        { key: 'EMBEDDING', label: '🧬 Embedding',     match: m => (m.capabilities || []).includes('EMBEDDING') },
        { key: 'RERANKER',  label: '🎯 Reranker',      match: m => (m.capabilities || []).includes('RERANKER') },
        { key: 'VISION',    label: '👁 Vision',        match: m => (m.capabilities || []).includes('VISION') },
        { key: 'IMAGE',     label: '🎨 Image',         match: m => (m.capabilities || []).includes('IMAGE') },
        { key: 'AUDIO',     label: '🎧 Audio',         match: m => (m.capabilities || []).includes('AUDIO') },
        { key: 'TOOLS',     label: '🛠 Tools',         match: m => (m.capabilities || []).includes('TOOLS') }
      ];
      if (capContainer) {
        capContainer.innerHTML = '';
        capDefs.forEach(cd => {
          const cnt = models.filter(cd.match).length;
          if (cd.key !== 'ALL' && cnt === 0) return;
          const el = document.createElement('span');
          el.className = 'cap-tab' + (selectedCap === cd.key ? ' active' : '');
          el.setAttribute('data-cap', cd.key);
          el.innerHTML = `<span>${cd.label}</span><span class="cap-cnt">${cnt}</span>`;
          el.onclick = () => {
            selectedCap = cd.key;
            renderCapPills();
            renderCatalog();
          };
          capContainer.appendChild(el);
        });
      }
    }

    function renderCatalog() {
      const list = document.getElementById('catalog-list');
      const q = (document.getElementById('cat-search').value || '').toLowerCase().trim();
      const loadedPaths = new Set((stateModels.models || []).map(m => m.model_path));
      const loadedIds = new Set((stateModels.models || []).map(m => m.id));

      const enriched = (stateCatalog.models || []).map(m => {
        const entry = findMappingForCatalog(m);
        return Object.assign({}, m, { _mapping: entry });
      });

      const filtered = enriched.filter(m => {
        if (selectedCap !== 'ALL' && !(m.capabilities || []).includes(selectedCap)) return false;
        if (selectedDevice !== 'ALL' && !supportsDevice(m, selectedDevice)) return false;
        if (!q) return true;
        const capsStr = (m.capabilities || []).join(' ').toLowerCase();
        return (m.id_suggestion || '').toLowerCase().includes(q) ||
               (m.relative_path || '').toLowerCase().includes(q) ||
               capsStr.includes(q);
      });

      window._catalogFiltered = filtered;
      document.getElementById('catalog-count').textContent = filtered.length + ' models';
      list.innerHTML = '';

      filtered.forEach((m, idx) => {
        const isLoaded = m.sidecar ? loadedIds.has(m.id_suggestion) : (loadedPaths.has(m.path) || loadedIds.has(m.id_suggestion));
        const loadingId = (stateModels.loading && stateModels.loading.active) ? stateModels.loading.id : '';
        const isLoadingThis = loadingId !== '' && (loadingId === m.id_suggestion || loadingId === m.id);
        const dual = isDualCapable(m);
        const item = document.createElement('div');
        item.className = 'cat-item';
        item.onmouseenter = () => {
          previewModel = { name: m.id_suggestion, estMib: (m.estimated_resident_mib || m.size_mib || 0) };
          renderMemoryBar();
        };
        item.onmouseleave = () => {
          previewModel = null;
          renderMemoryBar();
        };

        const badges = [];
        if (m.sidecar) {
          badges.push(renderBackendBadge(m));
        } else if (dual) {
          if (isLoaded) {
            // Loaded dual-capable models show only their actual backend.
            badges.push(renderBackendBadge(m));
          } else if (catalogDefaultDeviceFor(m, isLoaded) === 'gpu') {
            badges.push(`<span class="badge badge-primary" title="Default: GPU (GPU filter active; switchable to NPU in Configure)">🎮 GPU (Default)</span>`);
            badges.push(`<span class="badge badge-amber" title="Also supports NPU (XDNA2)">⚡ NPU</span>`);
          } else {
            badges.push(`<span class="badge badge-amber" title="Default: NPU (switchable to GPU in Configure)">⚡ NPU (Default)</span>`);
            badges.push(`<span class="badge badge-primary" title="Also supports GPU HIP">🎮 GPU</span>`);
          }
        } else {
          badges.push(renderBackendBadge(m));
        }
        badges.push(renderCapabilityBadges(m.capabilities || []));
        badges.push(`<span class="badge">~${fmtGiB(m.estimated_resident_mib || m.size_mib)} VRAM</span>`);
        if (m.shards > 1) badges.push(`<span class="badge">${m.shards} shards</span>`);
        if (isLoaded) badges.push(`<span class="badge badge-green">LOADED</span>`);
        if (isLoadingThis) badges.push(`<span class="badge badge-amber">LOADING</span>`);
        if (m.sidecar) {
          badges.push(`<span class="badge">sidecar :${m.default_port}</span>`);
          if (m.running) badges.push(`<span class="badge badge-green">RUNNING</span>`);
        }

        const isActionable = m.actionable !== false;
        const actionsHtml = !isActionable
          ? `<span class="badge" style="color:var(--muted);" title="Verified on C++ runtime; HTTP serving endpoint not wired yet">🧪 Runtime Only (No HTTP)</span>`
          : isLoadingThis
            ? `<button class="btn-sm btn-primary" disabled>⏳ Loading…</button>`
            : m.sidecar
            ? (m.running
              ? `<button class="btn-sm" onclick="openLoadModal(${idx})">⚙ Configure</button>
                 <button class="btn-sm btn-danger" onclick="ejectModel(decodeURIComponent('${encodeURIComponent(m.id_suggestion)}'), false)">⏏ Eject</button>`
              : `<button class="btn-sm btn-primary" onclick="openLoadModal(${idx})">⚡ Load</button>`)
            : (isLoaded
              ? ''
              : `<button class="btn-sm btn-primary" onclick="openLoadModal(${idx})">⚡ Load</button>`);

        item.innerHTML = `
          <div class="cat-info">
            <div class="cat-name">
              <span>${m.id_suggestion}</span>
              ${badges.join('')}
            </div>
            <div class="cat-rel" title="${m.path}">${m.relative_path}</div>
            ${(!m.actionable && m.note) ? `<div class="cat-rel" style="color:var(--muted);font-style:italic;">${m.note}</div>` : ''}
            ${m.sidecar ? `<div class="cat-rel" style="color:var(--muted);">POST ${m.endpoint} · ${backendOf(m)} sidecar</div>` : ''}
          </div>
          <div style="display:flex;gap:6px;flex-shrink:0;">
            ${actionsHtml}
          </div>
        `;
        list.appendChild(item);
      });
    }

    const SPEC_LABELS = {
      off: 'off (Disabled)',
      mtp: 'mtp (Multi-Token Prediction)',
      dflash2: 'dflash2 (Block Diffusion Draft)',
      dspark: 'dspark (Draft Spark)'
    };

    function nativeCtxOf(m) {
      const n = m && Number(m.native_context);
      return Number.isFinite(n) && n > 0 ? n : 0;
    }

    function modelCanYarn(m) {
      // Backend sets supports_yarn only when the runtime can extend past
      // native (qwen4exp below 1M, i.e. Flash-Next 262144). Qwen4 native is
      // 1M, so 512K/1M are native there and no checkbox is offered.
      return !!(m && m.supports_yarn);
    }

    function ctxShort(v) {
      if (v >= 1048576) return (v / 1048576) + 'M';
      if (v >= 1024) return Math.round(v / 1024) + 'K';
      return String(v);
    }

    function defaultCtxFor(m) {
      const nat = nativeCtxOf(m);
      const isEnc = m && (m.task === 'embedding' || m.task === 'reranker');
      let want = isEnc ? 8192 : 32768;
      if (nat > 0) want = Math.min(want, nat);
      return want;
    }

    function kvOptionsFor(m) {
      const catalogOpts = m && Array.isArray(m.kv_cache_options) ? m.kv_cache_options : null;
      if (catalogOpts && catalogOpts.length) return catalogOpts.slice();
      const arch = (m && m.architecture) || '';
      const isChat = m && (!m.task || m.task === 'chat') && !m.sidecar;
      if (!isChat) return [];
      if (arch === 'laguna' || arch === 'deepseek4' || arch === 'deepseek4-dspark') return ['f16'];
      if (arch === 'inkling2') return ['q8', 'k8v4', 'k4v8', 'f16'];
      return ['q4', 'q8', 'k8v4', 'k4v8', 'f16'];
    }

    const KV_LABELS = {
      q4: 'q4 (K4V4)',
      q8: 'q8 (0.5-bit grid)',
      k8v4: 'k8v4 K8V4 (Recommended)',
      k4v8: 'k4v8 (K4V8)',
      f16: 'fp16 (Full precision)'
    };

    function populateKvOptions(m, preferred) {
      const sel = document.getElementById('lm-kv');
      if (!sel) return;
      const opts = kvOptionsFor(m);
      sel.innerHTML = '';
      opts.forEach(v => {
        const o = document.createElement('option');
        o.value = v;
        o.textContent = KV_LABELS[v] || v;
        sel.appendChild(o);
      });
      const want = (preferred && opts.includes(preferred)) ? preferred : (opts[0] || 'f16');
      sel.value = want;
      const arch = (m && m.architecture) || '';
      sel.title = (arch === 'laguna')
        ? 'Laguna stores KV in F16 regardless of this setting'
        : (arch === 'deepseek4' || arch === 'deepseek4-dspark')
          ? 'DeepSeek compressed KV is model-defined; only f16 is honored'
          : 'q4/k8v4/k4v8 use packed 4-bit key/value grids and apply server-wide (process-global)';
    }

    function populateCtxOptions(m, defaultVal) {
      const ctxSel = document.getElementById('lm-ctx');
      const nat = nativeCtxOf(m);
      const canYarn = modelCanYarn(m);
      const ladder = [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];
      const values = new Set(ladder);
      if (nat > 0) values.add(nat);
      const sorted = [...values].sort((a, b) => a - b).filter(v => {
        if (nat > 0 && v > nat && !canYarn) return false;
        if (nat > 0 && v > nat && canYarn && v > nat * 4) return false;
        return true;
      });
      ctxSel.innerHTML = '';
      sorted.forEach(v => {
        const o = document.createElement('option');
        o.value = String(v);
        let label = v.toLocaleString('en-US') + ' (' + ctxShort(v);
        if (nat > 0 && v === nat) label += ' - Native max';
        else if (nat > 0 && v > nat) label += ' - YaRN x' + (v / nat);
        else if (v === 32768) label += ' - Balanced';
        label += ')';
        o.textContent = label;
        ctxSel.appendChild(o);
      });
      let want = Number(defaultVal) || defaultCtxFor(m);
      if (nat > 0 && want > nat && !canYarn) want = nat;
      if (!sorted.includes(want)) {
        const below = sorted.filter(v => v <= want);
        want = below.length ? below[below.length - 1] : sorted[0];
      }
      ctxSel.value = String(want);
    }

    function onModalCtxChange() {
      const m = window._modalModel || {};
      const nat = nativeCtxOf(m);
      const ctx = parseInt(document.getElementById('lm-ctx').value, 10) || 32768;
      const yarnEl = document.getElementById('lm-yarn');
      if (document.getElementById('lm-yarn-wrap').style.display !== 'none') {
        if (nat > 0 && ctx > nat) yarnEl.checked = true;
        else if (nat > 0 && ctx <= nat) yarnEl.checked = false;
      }
      updateModalEstimate();
    }

    function onModalYarnChange() {
      const m = window._modalModel || {};
      const nat = nativeCtxOf(m);
      const yarnChecked = document.getElementById('lm-yarn').checked;
      const ctxSel = document.getElementById('lm-ctx');
      if (!yarnChecked && nat > 0 && (parseInt(ctxSel.value, 10) || 0) > nat) {
        ctxSel.value = String(nat);
      }
      updateModalEstimate();
    }

    function onModalSpecChange() {
      const m = window._modalModel || {};
      const specWrap = document.getElementById('lm-spec-wrap');
      const draftWrap = document.getElementById('lm-draft-wrap');
      const specSel = document.getElementById('lm-spec');
      const draftSel = document.getElementById('lm-draft');
      if (specWrap.style.display === 'none' || specSel.value === 'off') {
        draftWrap.style.display = 'none';
      } else {
        draftWrap.style.display = 'block';
        if (!draftSel.value) {
          const compatDrafts = Array.isArray(m.compatible_drafts) ? m.compatible_drafts : [];
          draftSel.value = m.suggested_draft || compatDrafts[0] || '';
        }
      }
      updateModalEstimate();
    }

    function syncModalVisibility(resetSelections) {
      const m = window._modalModel;
      if (!m) return;
      const dev = document.getElementById('lm-device').value;
      const isSidecar = !!m.sidecar;
      const isImage = (m.task === 'image_generation');
      const isEnc = (m.task === 'embedding' || m.task === 'reranker');
      const isChatTask = (!m.task || m.task === 'chat');
      const isGpuChat = (!isSidecar && dev === 'gpu' && isChatTask);

      const imgWrap = document.getElementById('lm-image-wrap');
      // Sidecar (ROCm HIP diffusers) params only: in-process NPU models
      // use the NPU quant selector below, not the sidecar torch dtype.
      const isNpuInProcess =
        typeof backendOf === 'function' && backendOf(m) === 'NPU';
      if (imgWrap)
        imgWrap.style.display = isImage && !isNpuInProcess ? 'block' : 'none';

      document.getElementById('lm-id').readOnly = isSidecar;
      document.getElementById('lm-aliases-wrap').style.display = isSidecar ? 'none' : 'block';
      document.getElementById('lm-path-wrap').style.display = isSidecar ? 'none' : 'block';

      const scInfo = document.getElementById('lm-sidecar-info');
      if (isSidecar) {
        scInfo.style.display = 'block';
        scInfo.textContent = `Sidecar Endpoint: POST ${m.endpoint || ''} · Port :${m.default_port || ''}${m.launch_cmd ? ' · ' + m.launch_cmd : ''}`;
      } else {
        scInfo.style.display = 'none';
      }

      document.getElementById('lm-ctx-wrap').style.display = (dev === 'gpu' && !isSidecar) ? 'block' : 'none';

      const canParallel = isGpuChat && (m.supports_parallel_sessions !== false);
      document.getElementById('lm-sessions-wrap').style.display = canParallel ? 'block' : 'none';
      if (!canParallel) document.getElementById('lm-sessions').value = '1';

      const kvOpts = kvOptionsFor(m);
      document.getElementById('lm-kv-wrap').style.display = (isGpuChat && kvOpts.length) ? 'block' : 'none';
      if (!isGpuChat) document.getElementById('lm-kv').value = 'fp16';
      else if (resetSelections) populateKvOptions(m, document.getElementById('lm-kv').value);

      const isEmbGemma = (m.id_suggestion || '').toLowerCase().includes('embeddinggemma');
      const npuInProcess =
        !isSidecar && typeof backendOf === 'function' &&
        backendOf(m) === 'NPU';
      document.getElementById('lm-npu-quant-wrap').style.display =
        (dev === 'npu' && !isSidecar && (isEmbGemma || npuInProcess)) ? 'block' : 'none';
      document.getElementById('lm-npu-note').style.display = (dev === 'npu') ? 'block' : 'none';

      // Speculative & Draft Path: auto-select default when supported; hide when unsupported.
      const compatDrafts = Array.isArray(m.compatible_drafts) ? m.compatible_drafts : [];
      const supportedSpecs = Array.isArray(m.supported_speculative) ? m.supported_speculative : [];
      const canSpec = isGpuChat && !!m.supports_speculative && supportedSpecs.length > 0 && compatDrafts.length > 0;
      const specWrap = document.getElementById('lm-spec-wrap');
      const draftWrap = document.getElementById('lm-draft-wrap');
      const specSel = document.getElementById('lm-spec');
      const draftSel = document.getElementById('lm-draft');
      if (!canSpec) {
        specWrap.style.display = 'none';
        draftWrap.style.display = 'none';
        specSel.innerHTML = '<option value="off" selected>off (Disabled)</option>';
        specSel.value = 'off';
        draftSel.innerHTML = '<option value="">(None)</option>';
        draftSel.value = '';
      } else {
        specWrap.style.display = 'block';
        if (resetSelections || specSel.options.length <= 1) {
          specSel.innerHTML = '<option value="off">off (Disabled)</option>';
          supportedSpecs.forEach(sp => {
            const opt = document.createElement('option');
            opt.value = sp;
            opt.textContent = SPEC_LABELS[sp] || sp;
            specSel.appendChild(opt);
          });
          draftSel.innerHTML = '<option value="">(None)</option>';
          compatDrafts.forEach(p => {
            const opt = document.createElement('option');
            opt.value = p;
            opt.textContent = p.replace(/^.*\/mbufo-models\//, '');
            draftSel.appendChild(opt);
          });
          const defSpec = m.suggested_speculative || supportedSpecs[0] || 'off';
          specSel.value = defSpec;
          draftSel.value = (defSpec !== 'off') ? (m.suggested_draft || compatDrafts[0] || '') : '';
        }
        draftWrap.style.display = (specSel.value !== 'off') ? 'block' : 'none';
      }

      // Vision mmproj: auto-select default when supported; hide when unsupported.
      const compatMm = Array.isArray(m.compatible_mmprojs) ? m.compatible_mmprojs : [];
      const canMm = isGpuChat && !!m.supports_mmproj && compatMm.length > 0;
      const mmWrap = document.getElementById('lm-mmproj-wrap');
      const mmSel = document.getElementById('lm-mmproj');
      if (!canMm) {
        mmWrap.style.display = 'none';
        mmSel.innerHTML = '<option value="">(None - Text Only)</option>';
        mmSel.value = '';
      } else {
        mmWrap.style.display = 'block';
        if (resetSelections || mmSel.options.length <= 1) {
          mmSel.innerHTML = '<option value="">(None - Text Only)</option>';
          compatMm.forEach(p => {
            const opt = document.createElement('option');
            opt.value = p;
            opt.textContent = p.replace(/^.*\/mbufo-models\//, '');
            mmSel.appendChild(opt);
          });
          mmSel.value = m.suggested_mmproj || compatMm[0] || '';
        }
      }

      // Checkboxes: Primary Default (GPU Chat only), LRU Eviction (non-sidecar), YaRN (Flash-Next past native only).
      const isStartupEdit = (window._modalMode === 'startup_edit');
      const canDefault = isGpuChat;
      const canEvict = !isSidecar && !isStartupEdit;
      const canYarn = isGpuChat && modelCanYarn(m);
      const canAutoLoad = !isStartupEdit;
      document.getElementById('lm-default-wrap').style.display = canDefault ? 'flex' : 'none';
      if (!canDefault) document.getElementById('lm-default').checked = false;
      document.getElementById('lm-evict-wrap').style.display = canEvict ? 'flex' : 'none';
      document.getElementById('lm-yarn-wrap').style.display = canYarn ? 'flex' : 'none';
      if (!canYarn) document.getElementById('lm-yarn').checked = false;
      const diskWrap = document.getElementById('lm-disk-cache-wrap');
      if (diskWrap) diskWrap.style.display = isGpuChat ? 'flex' : 'none';
      const autoWrap = document.getElementById('lm-autoload-wrap');
      if (autoWrap) autoWrap.style.display = canAutoLoad ? 'flex' : 'none';
      document.getElementById('lm-checks-wrap').style.display = (canDefault || canEvict || canYarn || isGpuChat || canAutoLoad) ? 'flex' : 'none';

      updateModalEstimate();
    }

    function onModalDeviceChange() {
      syncModalVisibility(true);
    }

    function ensureSelectValue(selId, val, labelTransform) {
      const sel = document.getElementById(selId);
      if (!sel || val === undefined || val === null || val === '') return;
      const sval = String(val);
      const exists = Array.from(sel.options).some(o => o.value === sval);
      if (!exists) {
        const opt = document.createElement('option');
        opt.value = sval;
        opt.textContent = labelTransform ? labelTransform(sval) : sval;
        sel.appendChild(opt);
      }
      sel.value = sval;
    }

    function openLoadModal(idx) {
      const m = (window._catalogFiltered && window._catalogFiltered[idx]) || null;
      if (!m) return;
      window._modalMode = 'load';
      window._reloadTargetId = '';
      window._modalModel = m;
      document.getElementById('lm-title').textContent = `Configure & Hot-Load Model into :${livePort()}`;
      document.getElementById('lm-submit').textContent = 'Load Model Now';
      document.getElementById('lm-id').value = m.id_suggestion;
      document.getElementById('lm-aliases').value = '';
      document.getElementById('lm-path').value = m.path || '';
      populateCtxOptions(m, defaultCtxFor(m));
      document.getElementById('lm-sessions').value = '1';
      populateKvOptions(m, (m.task === 'embedding' || m.task === 'reranker') ? 'f16' : 'k8v4');

      const devSel = document.getElementById('lm-device');
      if (m.sidecar) {
        const scDual = isDualCapable(m);
        devSel.value = defaultDeviceFor(m);
        devSel.disabled = !scDual;
        devSel.title = scDual
          ? 'Sidecar launch path runs on GPU (HIP); NPU runtime verified in model mapping but no NPU sidecar launcher is wired yet'
          : (backendOf(m) === 'NPU' ? 'NPU sidecar' : 'GPU sidecar');
      } else {
        const dual = isDualCapable(m);
        const npuOk = !!(m.npu_capable || (m._mapping && mappingSupportsNpu(m._mapping)) || backendOf(m) === 'NPU');
        const gpuOk = !m._mapping || mappingSupportsGpu(m._mapping) || backendOf(m) === 'GPU';
        const effDev = catalogDefaultDeviceFor(m, isCatalogModelLoaded(m));
        devSel.value = effDev;
        devSel.disabled = !(dual || (npuOk && gpuOk));
        devSel.title = (dual || (npuOk && gpuOk))
          ? (effDev === 'gpu' && selectedDevice === 'GPU'
             ? 'GPU filter active: dual-capable model defaults to GPU, switchable to NPU'
             : 'Dual-capable: defaults to NPU, switchable between NPU and GPU')
          : (npuOk ? 'NPU model' : 'GPU model');
      }

      document.getElementById('lm-img-dtype').value = m.image_dtype || 'bf16';
      document.getElementById('lm-img-steps').value = m.image_steps || (m.id_suggestion && m.id_suggestion.includes('z-image') ? 9 : 4);
      document.getElementById('lm-img-size').value = m.image_size || '1024x1024';
      document.getElementById('lm-img-offload').value = m.image_cpu_offload || 'none';

      document.getElementById('lm-default').checked = false;
      document.getElementById('lm-evict').checked = true;
      document.getElementById('lm-yarn').checked = false;
      document.getElementById('lm-disk-cache').checked = true;
      document.getElementById('lm-autoload').checked = !!findStartupEntry(m);

      syncModalVisibility(true);
      document.getElementById('load-modal').classList.add('open');
      document.getElementById('lm-reasoning').style.display = 'none';
    }

    async function refreshReasoningSection(modelId) {
      const box = document.getElementById('lm-reasoning');
      if (box) box.style.display = '';
      const loaded = (stateModels.models || []).find(x => x.id === modelId);
      const cap = loaded && loaded.reasoning;
      const capEl = document.getElementById('lm-reason-cap');
      if (capEl) capEl.textContent = cap
        ? `(${cap.support}${cap.can_disable ? '' : ', always-on'} · efforts: ${((cap.efforts || []).join('/')) || 'pass-through'})`
        : '(capability unknown)';
      const setVals = (d) => {
        document.getElementById('lm-reason-enabled').value =
          d.enabled === true ? 'on' : (d.enabled === false ? 'off' : '');
        document.getElementById('lm-reason-effort').value = d.effort || '';
        const b = document.getElementById('lm-reason-budget');
        b.value = (d.budget_tokens === null || d.budget_tokens === undefined) ? '' : d.budget_tokens;
      };
      const statusEl = document.getElementById('lm-reason-status');
      try {
        const res = await fetch('/admin/reasoning', { cache: 'no-store' });
        const data = await res.json();
        const row = ((data && data.data) || []).find(r => r.id === modelId);
        setVals((row && row.defaults) || {});
        if (statusEl) statusEl.textContent = '';
      } catch (e) {
        setVals({});
        if (statusEl) statusEl.textContent = 'defaults unavailable';
      }
    }
    async function applyReasoning() {
      const id = window._reloadTargetId || document.getElementById('lm-id').value;
      if (!id) { showToast('No model selected', true); return; }
      const body = { model: id };
      const en = document.getElementById('lm-reason-enabled').value;
      if (en === 'on') body.enabled = true;
      else if (en === 'off') body.enabled = false;
      const ef = document.getElementById('lm-reason-effort').value;
      if (ef) body.effort = ef;
      const bgt = document.getElementById('lm-reason-budget').value;
      if (bgt !== '') {
        const n = Number(bgt);
        if (!Number.isInteger(n) || n < -1) { showToast('Budget must be -1 or a nonnegative integer', true); return; }
        body.budget_tokens = n < 0 ? null : n;
      }
      const statusEl = document.getElementById('lm-reason-status');
      try {
        const res = await fetch('/admin/reasoning', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body)
        });
        const data = await res.json();
        if (!res.ok) throw new Error((data && data.message) || ('HTTP ' + res.status));
        if (statusEl) statusEl.textContent = 'applied';
        showToast('Reasoning defaults updated for ' + id);
        refreshReasoningSection(id);
      } catch (e) {
        if (statusEl) statusEl.textContent = String((e && e.message) || e);
        showToast('Reasoning update failed: ' + ((e && e.message) || e), true);
      }
    }
    function openReloadModal(id) {
      const loaded = (stateModels.models || []).find(x => x.id === id);
      if (!loaded) {
        showToast('Loaded model "' + id + '" not found', true);
        return;
      }
      const catList = (stateCatalog && stateCatalog.models) || [];
      const loadedPath = loaded.model_path || loaded.path || '';
      const cat = catList.find(c =>
        (loadedPath && c.path && c.path === loadedPath) ||
        c.id === loaded.id ||
        c.id_suggestion === loaded.id
      ) || null;

      const merged = Object.assign({}, cat || {}, {
        id_suggestion: loaded.id,
        path: loadedPath || (cat && cat.path) || '',
        backend: loaded.backend || (cat && cat.backend) || 'gpu',
        sidecar: !!loaded.sidecar,
        task: loaded.task || (cat && cat.task) || 'chat',
        size_mib: loaded.estimated_resident_mib || loaded.file_size_mib || (cat && (cat.estimated_resident_mib || cat.size_mib)) || 4096,
        default_port: loaded.sidecar_port || (cat && cat.default_port) || 0,
        endpoint: loaded.endpoint || (cat && cat.endpoint) || '',
        supports_yarn: !!(cat && cat.supports_yarn),
        native_context: (cat && cat.native_context) || loaded.native_context || 0,
        architecture: (cat && cat.architecture) || loaded.architecture || '',
        kv_cache_options: (cat && cat.kv_cache_options) || loaded.kv_cache_options || [],
        supports_speculative: (cat && cat.supports_speculative) || !!(loaded.speculative_mode && loaded.speculative_mode !== 'off'),
        supported_speculative: (cat && Array.isArray(cat.supported_speculative) && cat.supported_speculative.length)
          ? cat.supported_speculative
          : ((loaded.speculative_mode && loaded.speculative_mode !== 'off') ? [loaded.speculative_mode] : []),
        compatible_drafts: (cat && Array.isArray(cat.compatible_drafts) && cat.compatible_drafts.length)
          ? cat.compatible_drafts
          : (loaded.draft_model_path ? [loaded.draft_model_path] : []),
        supports_mmproj: (cat && cat.supports_mmproj) || !!loaded.vision_model_path,
        compatible_mmprojs: (cat && Array.isArray(cat.compatible_mmprojs) && cat.compatible_mmprojs.length)
          ? cat.compatible_mmprojs
          : (loaded.vision_model_path ? [loaded.vision_model_path] : []),
        npu_capable: (cat && cat.npu_capable) || (loaded.backend === 'npu')
      });
      if (!merged._mapping) merged._mapping = findMappingForCatalog(merged);

      window._modalMode = 'reload';
      window._reloadTargetId = loaded.id;
      window._modalModel = merged;
      document.getElementById('lm-title').textContent = `Reconfigure & Reload "${loaded.id}" on :${livePort()}`;
      document.getElementById('lm-submit').textContent = 'Confirm & Reload Model';

      document.getElementById('lm-id').value = loaded.id;
      document.getElementById('lm-aliases').value = Array.isArray(loaded.aliases) ? loaded.aliases.join(', ') : '';
      document.getElementById('lm-path').value = merged.path;

      const devSel = document.getElementById('lm-device');
      const curDev = (loaded.backend || '').toLowerCase() === 'npu' ? 'npu' : 'gpu';
      if (merged.sidecar) {
        devSel.value = curDev;
        devSel.disabled = true;
      } else {
        const dual = isDualCapable(merged);
        const npuOk = !!(merged.npu_capable || (merged._mapping && mappingSupportsNpu(merged._mapping)) || curDev === 'npu');
        const gpuOk = !merged._mapping || mappingSupportsGpu(merged._mapping) || curDev === 'gpu';
        devSel.value = curDev;
        devSel.disabled = !(dual || (npuOk && gpuOk));
      }

      populateCtxOptions(merged, loaded.context_length || defaultCtxFor(merged));

      document.getElementById('lm-img-dtype').value = loaded.image_dtype || 'bf16';
      document.getElementById('lm-img-steps').value = loaded.image_steps || (loaded.id.includes('z-image') ? 9 : 4);
      document.getElementById('lm-img-size').value = loaded.image_size || '1024x1024';
      document.getElementById('lm-img-offload').value = loaded.image_cpu_offload || 'none';

      // Build option lists first, then apply exact live values.
      syncModalVisibility(true);

      ensureSelectValue('lm-ctx', loaded.context_length || 32768, v => Number(v).toLocaleString());
      ensureSelectValue('lm-sessions', loaded.total_sessions || 1, v => v + ' Sessions');
      ensureSelectValue('lm-kv', loaded.kv_cache_quant || 'q8');
      if (loaded.npu_quant) ensureSelectValue('lm-npu-quant', loaded.npu_quant);
      if (loaded.speculative_mode && document.getElementById('lm-spec-wrap').style.display !== 'none') {
        ensureSelectValue('lm-spec', loaded.speculative_mode);
      }
      if (loaded.draft_model_path && document.getElementById('lm-draft').options.length > 0) {
        ensureSelectValue('lm-draft', loaded.draft_model_path, p => p.replace(/^.*\/mbufo-models\//, ''));
      }
      if (loaded.vision_model_path && document.getElementById('lm-mmproj-wrap').style.display !== 'none') {
        ensureSelectValue('lm-mmproj', loaded.vision_model_path, p => p.replace(/^.*\/mbufo-models\//, ''));
      }

      document.getElementById('lm-default').checked = !!loaded.is_default;
      document.getElementById('lm-evict').checked = loaded.allow_evict !== false;
      document.getElementById('lm-yarn').checked = !!loaded.enable_yarn;
      document.getElementById('lm-disk-cache').checked = loaded.enable_disk_cache !== false;
      document.getElementById('lm-autoload').checked = !!findStartupEntry(loaded);

      syncModalVisibility(false);
      document.getElementById('load-modal').classList.add('open');
      if ((!merged.task || merged.task === 'chat') && !merged.sidecar) {
        refreshReasoningSection(loaded.id);
      } else {
        document.getElementById('lm-reasoning').style.display = 'none';
      }
    }

    function openStartupEditModal(id) {
      const items = (stateSettings && stateSettings.startup_models) || [];
      const item = items.find(x => x.id === id);
      if (!item) {
        showToast('Startup model "' + id + '" not found', true);
        return;
      }
      const catList = (stateCatalog && stateCatalog.models) || [];
      const cat = catList.find(c =>
        (!item.sidecar && item.path && c.path && c.path === item.path) ||
        c.id === item.id ||
        c.id_suggestion === item.id
      ) || null;

      const merged = Object.assign({}, cat || {}, {
        id_suggestion: item.id,
        path: item.path || (cat && cat.path) || '',
        backend: item.device || (cat && cat.backend) || 'gpu',
        sidecar: !!(item.sidecar || (cat && cat.sidecar)),
        task: item.task || (cat && cat.task) || 'chat',
        size_mib: (cat && (cat.estimated_resident_mib || cat.size_mib)) || 4096,
        default_port: (cat && cat.default_port) || 0,
        endpoint: (cat && cat.endpoint) || '',
        supports_yarn: !!(cat && cat.supports_yarn),
        native_context: (cat && cat.native_context) || 0,
        architecture: (cat && cat.architecture) || '',
        kv_cache_options: (cat && cat.kv_cache_options) || [],
        supports_speculative: (cat && cat.supports_speculative) || !!(item.speculative && item.speculative !== 'off'),
        supported_speculative: (cat && Array.isArray(cat.supported_speculative) && cat.supported_speculative.length)
          ? cat.supported_speculative
          : ((item.speculative && item.speculative !== 'off') ? [item.speculative] : []),
        compatible_drafts: (cat && Array.isArray(cat.compatible_drafts) && cat.compatible_drafts.length)
          ? cat.compatible_drafts
          : (item.draft_model_path ? [item.draft_model_path] : []),
        supports_mmproj: (cat && cat.supports_mmproj) || !!item.vision_model_path,
        compatible_mmprojs: (cat && Array.isArray(cat.compatible_mmprojs) && cat.compatible_mmprojs.length)
          ? cat.compatible_mmprojs
          : (item.vision_model_path ? [item.vision_model_path] : []),
        npu_capable: (cat && cat.npu_capable) || (item.device === 'npu'),
        _startup_primary: !!item.primary
      });
      if (!merged._mapping) merged._mapping = findMappingForCatalog(merged);

      window._modalMode = 'startup_edit';
      window._reloadTargetId = item.id;
      window._modalModel = merged;
      document.getElementById('lm-title').textContent = `Configure Startup Auto-Load "${item.id}"`;
      document.getElementById('lm-submit').textContent = '💾 Save Startup Config';

      document.getElementById('lm-id').value = item.id;
      document.getElementById('lm-aliases').value = Array.isArray(item.aliases) ? item.aliases.join(', ') : '';
      document.getElementById('lm-path').value = merged.path;

      const devSel = document.getElementById('lm-device');
      const curDev = (item.device || '').toLowerCase() === 'npu' ? 'npu' : 'gpu';
      if (merged.sidecar) {
        devSel.value = curDev;
        devSel.disabled = true;
      } else {
        const dual = isDualCapable(merged);
        const npuOk = !!(merged.npu_capable || (merged._mapping && mappingSupportsNpu(merged._mapping)) || curDev === 'npu');
        const gpuOk = !merged._mapping || mappingSupportsGpu(merged._mapping) || curDev === 'gpu';
        devSel.value = curDev;
        devSel.disabled = !(dual || (npuOk && gpuOk));
      }

      populateCtxOptions(merged, item.max_context || defaultCtxFor(merged));

      document.getElementById('lm-img-dtype').value = item.image_dtype || 'bf16';
      document.getElementById('lm-img-steps').value = item.image_steps || (item.id.includes('z-image') ? 9 : 4);
      document.getElementById('lm-img-size').value = item.image_size || '1024x1024';
      document.getElementById('lm-img-offload').value = item.image_cpu_offload || 'none';

      syncModalVisibility(true);

      ensureSelectValue('lm-ctx', item.max_context || 32768, v => Number(v).toLocaleString());
      ensureSelectValue('lm-sessions', item.session_count || 1, v => v + ' Sessions');
      ensureSelectValue('lm-kv', item.kv_cache_quant || 'q8');
      if (item.npu_quant) ensureSelectValue('lm-npu-quant', item.npu_quant);
      if (item.speculative && document.getElementById('lm-spec-wrap').style.display !== 'none') {
        ensureSelectValue('lm-spec', item.speculative);
      }
      if (item.draft_model_path && document.getElementById('lm-draft').options.length > 0) {
        ensureSelectValue('lm-draft', item.draft_model_path, p => p.replace(/^.*\/mbufo-models\//, ''));
      }
      if (item.vision_model_path && document.getElementById('lm-mmproj-wrap').style.display !== 'none') {
        ensureSelectValue('lm-mmproj', item.vision_model_path, p => p.replace(/^.*\/mbufo-models\//, ''));
      }

      document.getElementById('lm-default').checked = !!item.primary;
      document.getElementById('lm-yarn').checked = !!item.enable_yarn;
      document.getElementById('lm-disk-cache').checked = item.enable_disk_cache !== false;

      syncModalVisibility(false);
      document.getElementById('load-modal').classList.add('open');
      document.getElementById('lm-reasoning').style.display = 'none';
    }

    function closeLoadModal() {
      document.getElementById('load-modal').classList.remove('open');
    }

    function updateModalEstimate() {
      const m = window._modalModel || { size_mib: 4096 };
      const dev = document.getElementById('lm-device').value;
      const isSidecar = !!m.sidecar;
      const isEnc = (m.task === 'embedding' || m.task === 'reranker');
      const avail = (stateModels.memory && stateModels.memory.host_available_mib) || 0;
      const el = document.getElementById('lm-estimate');
      if (isSidecar) {
        if (m.task === 'image_generation') {
          const offload = document.getElementById('lm-img-offload') ? document.getElementById('lm-img-offload').value : 'none';
          const dtype = document.getElementById('lm-img-dtype') ? document.getElementById('lm-img-dtype').value : 'bf16';
          el.innerHTML =
            `ROCm Image Sidecar (diffusers): <strong>~${fmtGiB(m.size_mib)}</strong> on disk · dtype: ${dtype} · offload: ${offload} · port :${m.default_port || '?'} · Available: ${fmtGiB(avail)}`;
        } else {
          el.innerHTML =
            `Sidecar Process: <strong>~${fmtGiB(m.size_mib)}</strong> (managed on port :${m.default_port || '?'} · Serialized execution · Current Available: ${fmtGiB(avail)})`;
        }
        return;
      }
      if (dev === 'npu') {
        el.innerHTML =
          `NPU (XDNA2) Weights: <strong>~${fmtGiB(m.size_mib)}</strong> · Serialized 1-at-a-time queue (Current Available: ${fmtGiB(avail)})`;
        return;
      }
      if (isEnc) {
        el.innerHTML =
          `GPU Encoder Weights: <strong>${fmtGiB(m.size_mib)}</strong> + Buffers: <strong>~0.2 GiB</strong> → Total: <strong>~${fmtGiB(m.size_mib + 256)}</strong> (Current Available: ${fmtGiB(avail)})`;
        return;
      }
      const ctx = parseInt(document.getElementById('lm-ctx').value, 10) || 32768;
      const sess = parseInt(document.getElementById('lm-sessions').value, 10) || 1;
      const kvMib = Math.round((ctx / 32768) * sess * 768);
      const totalEst = m.size_mib + kvMib + 512;
      const extras = [];
      const specVal = document.getElementById('lm-spec').value;
      if (document.getElementById('lm-spec-wrap').style.display !== 'none' && specVal !== 'off' && document.getElementById('lm-draft').value) {
        extras.push(`+${specVal}`);
      }
      if (document.getElementById('lm-mmproj-wrap').style.display !== 'none' && document.getElementById('lm-mmproj').value) {
        extras.push('+mmproj');
      }
      const extraTxt = extras.length ? ` [${extras.join(', ')}]` : '';
      el.innerHTML =
        `Weights: <strong>${fmtGiB(m.size_mib)}</strong> + Est. KV/Buffers (${sess}×${(ctx/1024).toFixed(0)}K): <strong>~${fmtGiB(kvMib + 512)}</strong>${extraTxt} → Total: <strong>~${fmtGiB(totalEst)}</strong> (Current Available: ${fmtGiB(avail)})`;
    }

    function buildQuickLoadPayload(m) {
      const dev = catalogDefaultDeviceFor(m, isCatalogModelLoaded(m));
      if (m.sidecar) {
        const scPayload = { id: m.id_suggestion, device: dev };
        if (m.task === 'image_generation') {
          scPayload.image_dtype = m.image_dtype || 'bf16';
          scPayload.image_steps = m.image_steps || (m.id_suggestion && m.id_suggestion.includes('z-image') ? 9 : 4);
          scPayload.image_size = m.image_size || '1024x1024';
          scPayload.image_cpu_offload = m.image_cpu_offload || 'none';
        }
        return scPayload;
      }
      const isEnc = (m.task === 'embedding' || m.task === 'reranker');
      const isGpuChat = (dev === 'gpu' && !isEnc && (!m.task || m.task === 'chat'));
      const useSpec = (isGpuChat && m.supports_speculative && m.suggested_speculative && m.suggested_draft);
      const kvOpts = kvOptionsFor(m);
      return {
        id: m.id_suggestion,
        path: m.path,
        context_length: (dev === 'npu' || isEnc) ? 0 : defaultCtxFor(m),
        sessions: 1,
        kv_quant: isGpuChat ? (kvOpts.includes('k8v4') ? 'k8v4' : (kvOpts[0] || 'f16')) : 'f16',
        device: dev,
        npu_quant: dev === 'npu' ? 'q8' : '',
        speculative: useSpec ? m.suggested_speculative : 'off',
        draft_model_path: useSpec ? m.suggested_draft : '',
        mmproj_path: (isGpuChat && m.supports_mmproj && m.suggested_mmproj) ? m.suggested_mmproj : '',
        enable_yarn: false,
        allow_evict: true,
        set_default: false
      };
    }

    async function quickLoadModel(idx) {
      const m = (window._catalogFiltered && window._catalogFiltered[idx]) || null;
      if (!m) return;
      await doLoadRequest(buildQuickLoadPayload(m));
    }

    async function syncModalAutoLoad(rec, wantAutoLoad, prevTargetId) {
      const existing = findStartupEntry({ id: prevTargetId || rec.id, path: rec.path, sidecar: rec.sidecar });
      if (wantAutoLoad) {
        const res = await fetch('/admin/settings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ upsert_startup_model: rec })
        });
        if (res.ok) {
          stateSettings = Object.assign({}, stateSettings || {}, await res.json());
          renderLoadedModels();
          if (document.getElementById('settings-modal').classList.contains('open')) renderStartupModelCards();
        }
      } else if (existing) {
        const res = await fetch('/admin/settings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ remove_startup_model: existing.id })
        });
        if (res.ok) {
          stateSettings = Object.assign({}, stateSettings || {}, await res.json());
          renderLoadedModels();
          if (document.getElementById('settings-modal').classList.contains('open')) renderStartupModelCards();
        }
      }
    }

    async function submitLoadModal() {
      const m = window._modalModel || {};
      const dev = document.getElementById('lm-device').value;
      const mode = window._modalMode || 'load';
      const isReload = (mode === 'reload');
      const isStartupEdit = (mode === 'startup_edit');
      const wantAutoLoad = document.getElementById('lm-autoload').checked;

      if (m.sidecar) {
        const id = document.getElementById('lm-id').value.trim();
        const scPayload = { id, device: dev };
        const scRecord = {
          configured: true,
          primary: false,
          sidecar: true,
          task: m.task || '',
          id,
          aliases: [],
          path: m.path || '',
          device: dev
        };
        if (m.task === 'image_generation') {
          scPayload.image_dtype = document.getElementById('lm-img-dtype').value;
          scPayload.image_steps = Math.max(1, parseInt(document.getElementById('lm-img-steps').value, 10) || 4);
          scPayload.image_size = document.getElementById('lm-img-size').value;
          scPayload.image_cpu_offload = document.getElementById('lm-img-offload').value;
          scRecord.image_dtype = scPayload.image_dtype;
          scRecord.image_steps = scPayload.image_steps;
          scRecord.image_size = scPayload.image_size;
          scRecord.image_cpu_offload = scPayload.image_cpu_offload;
        }
        if (isStartupEdit) {
          scRecord.target_id = window._reloadTargetId;
          closeLoadModal();
          await syncModalAutoLoad(scRecord, true, window._reloadTargetId);
          showToast(`Updated startup auto-load configuration for "${id}"`);
        } else if (isReload) {
          if (!confirm(`Confirm reload of sidecar "${window._reloadTargetId}" with updated settings?`)) return;
          scPayload.target_id = window._reloadTargetId;
          closeLoadModal();
          if (await doReloadRequest(scPayload)) {
            await syncModalAutoLoad(scRecord, wantAutoLoad, window._reloadTargetId);
          }
        } else {
          closeLoadModal();
          if (await doLoadRequest(scPayload)) {
            if (wantAutoLoad) await syncModalAutoLoad(scRecord, true, id);
          }
        }
        return;
      }

      const isEnc = (m.task === 'embedding' || m.task === 'reranker');
      const isGpuChat = (dev === 'gpu' && !isEnc && (!m.task || m.task === 'chat'));
      const aliasesRaw = document.getElementById('lm-aliases').value.trim();
      const aliases = aliasesRaw ? aliasesRaw.split(',').map(s => s.trim()).filter(Boolean) : [];
      const specVisible = document.getElementById('lm-spec-wrap').style.display !== 'none';
      const specVal = (isGpuChat && specVisible) ? document.getElementById('lm-spec').value : 'off';
      const draftVal = (specVal !== 'off' && document.getElementById('lm-draft-wrap').style.display !== 'none')
        ? document.getElementById('lm-draft').value
        : '';
      const mmVisible = document.getElementById('lm-mmproj-wrap').style.display !== 'none';
      const mmVal = (isGpuChat && mmVisible) ? document.getElementById('lm-mmproj').value : '';
      const yarnVisible = document.getElementById('lm-yarn-wrap').style.display !== 'none';
      const isDefChecked = (isGpuChat && document.getElementById('lm-default-wrap').style.display !== 'none')
        ? document.getElementById('lm-default').checked
        : false;
      const payload = {
        id: document.getElementById('lm-id').value.trim(),
        aliases: aliases,
        path: document.getElementById('lm-path').value.trim(),
        context_length: (dev === 'gpu') ? parseInt(document.getElementById('lm-ctx').value, 10) : 0,
        sessions: (isGpuChat && document.getElementById('lm-sessions-wrap').style.display !== 'none')
          ? parseInt(document.getElementById('lm-sessions').value, 10)
          : 1,
        kv_quant: (isGpuChat && document.getElementById('lm-kv-wrap').style.display !== 'none')
          ? document.getElementById('lm-kv').value
          : 'fp16',
        device: dev,
        npu_quant: (dev === 'npu' && document.getElementById('lm-npu-quant-wrap').style.display !== 'none') ? document.getElementById('lm-npu-quant').value : '',
        speculative: specVal,
        draft_model_path: draftVal,
        mmproj_path: mmVal,
        vision_model_path: mmVal,
        enable_yarn: (isGpuChat && yarnVisible && document.getElementById('lm-yarn').checked &&
          nativeCtxOf(m) > 0 && payload.context_length > nativeCtxOf(m)),
        enable_disk_cache: isGpuChat ? document.getElementById('lm-disk-cache').checked : false,
        allow_evict: document.getElementById('lm-evict').checked,
        set_default: isDefChecked
      };
      const startupRec = {
        configured: true,
        primary: isStartupEdit ? (isGpuChat ? isDefChecked : !!m._startup_primary) : isDefChecked,
        sidecar: false,
        task: m.task || '',
        id: payload.id,
        aliases: payload.aliases,
        path: payload.path,
        max_context: payload.context_length,
        session_count: payload.sessions,
        kv_cache_quant: payload.kv_quant,
        device: payload.device,
        npu_quant: payload.npu_quant,
        speculative: payload.speculative,
        draft_model_path: payload.draft_model_path,
        vision_model_path: payload.vision_model_path,
        enable_yarn: payload.enable_yarn,
        enable_disk_cache: payload.enable_disk_cache
      };
      if (isStartupEdit) {
        startupRec.target_id = window._reloadTargetId;
        closeLoadModal();
        await syncModalAutoLoad(startupRec, true, window._reloadTargetId);
        showToast(`Updated startup auto-load configuration for "${payload.id}"`);
      } else if (isReload) {
        if (!confirm(`Confirm reload of "${window._reloadTargetId}" with new settings? Previous Primary status is preserved.`)) return;
        payload.target_id = window._reloadTargetId;
        closeLoadModal();
        if (await doReloadRequest(payload)) {
          await syncModalAutoLoad(startupRec, wantAutoLoad, window._reloadTargetId);
        }
      } else {
        closeLoadModal();
        if (await doLoadRequest(payload)) {
          if (wantAutoLoad) await syncModalAutoLoad(startupRec, true, payload.id);
        }
      }
    }

    function fmtBytes(bytes) {
      if (!bytes || bytes <= 0) return '0 B';
      const gib = bytes / (1024 * 1024 * 1024);
      if (gib >= 1) return gib.toFixed(2) + ' GiB';
      const mib = bytes / (1024 * 1024);
      if (mib >= 1) return mib.toFixed(1) + ' MiB';
      return (bytes / 1024).toFixed(0) + ' KiB';
    }

    function escHtml(s) {
      return String(s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
    }

    // ---- Real-Time GitHub Version Check & Self-Update ----
    async function checkServerUpdate(manual = false) {
      try {
        const res = await fetch('/admin/update/check' + (manual ? '?force=1' : ''), { cache: 'no-store' });
        if (!res.ok) return;
        const data = await res.json();
        stateUpdate = data;
        const pill = document.getElementById('version-pill');
        if (pill) {
          const shortSha = data.running_short || 'unknown';
          const tag = data.running_tag || 'dev';
          const rtag = data.remote_tag || '';
          if (data.update_available) {
            pill.className = 'badge badge-amber';
            pill.textContent = `${tag} → ${rtag || data.remote_short || 'new'} (Update!)`;
          } else {
            pill.className = 'badge badge-green';
            pill.textContent = `${tag} · ${shortSha}`;
          }
          pill.title = `Running: ${tag} (${shortSha}) | GitHub Latest Tag: ${rtag || 'none'} (${data.build_time_utc || ''})`;
        }
        renderUpdateBanner(data, data.status || {});
        if (manual) {
          if (data.check_error) showToast('Update check warning: ' + data.check_error, true);
          else if (data.update_available) showToast(`New release tag available: ${data.remote_tag || data.remote_short}`);
          else showToast(`Server is up to date (${data.running_tag || data.running_short})`);
        }
      } catch (_) {}
    }

    function renderUpdateBanner(checkData, st) {
      const banner = document.getElementById('update-banner');
      if (!banner) return;
      const phase = (st && st.phase) ? st.phase : 'idle';
      const active = !!(st && st.active);
      const show = active || phase === 'failed' || (checkData && checkData.update_available);
      banner.style.display = show ? 'flex' : 'none';
      if (!show) return;

      const badge = document.getElementById('update-phase-badge');
      const title = document.getElementById('update-title');
      const detail = document.getElementById('update-detail');
      const btn = document.getElementById('btn-apply-update');
      const logEl = document.getElementById('update-log-tail');

      if (active) {
        badge.className = 'badge badge-primary';
        badge.textContent = phase.toUpperCase();
        title.textContent = st.message || ('Updating server: ' + phase);
        detail.textContent = `target=${(st.target_sha || '').slice(0, 8)}`;
        btn.disabled = true;
        btn.textContent = 'Updating...';
      } else if (phase === 'failed') {
        badge.className = 'badge badge-red';
        badge.textContent = 'UPDATE FAILED';
        title.textContent = st.error || st.message || 'Self-update failed';
        detail.textContent = 'Running server remained online.';
        btn.disabled = false;
        btn.textContent = '🚀 Retry Update & Restart';
      } else if (checkData && checkData.update_available) {
        badge.className = 'badge badge-amber';
        badge.textContent = 'RELEASE UPDATE';
        const rTag = checkData.remote_tag || checkData.remote_short || 'latest';
        const lTag = checkData.running_tag || checkData.running_short || 'current';
        title.textContent = `New GitHub release tag ${rTag} is available (includes latest code & model_mapping.json)`;
        detail.textContent = `running ${lTag} (${checkData.running_short || ''}) → latest tag ${rTag}${checkData.remote_short ? ' (' + checkData.remote_short + ')' : ''}`;
        btn.disabled = false;
        btn.textContent = '🚀 Update & Restart Server';
      }
      if (st && st.log_tail) {
        logEl.style.display = 'block';
        logEl.textContent = st.log_tail;
      } else {
        logEl.style.display = 'none';
      }
    }

    async function applyServerUpdate() {
      if (!confirm('Pull latest main from GitHub, rebuild mbufo, and restart :8741? Active inference requests will briefly reconnect (~30s).')) {
        return;
      }
      try {
        const res = await fetch('/admin/update/apply', { method: 'POST' });
        const data = await res.json();
        if (!res.ok || data.error) {
          showToast('Update failed to start: ' + (data.error ? data.error.message : res.statusText), true);
          return;
        }
        const beforeSha = data.running_sha;
        showToast('Self-update started (fetching & building)...');
        if (updPollTimer) clearInterval(updPollTimer);
        updPollTimer = setInterval(async () => {
          try {
            const sr = await fetch('/admin/update/status', { cache: 'no-store' });
            if (sr.ok) {
              const st = await sr.json();
              renderUpdateBanner(stateUpdate, st);
              if (st.phase === 'completed' || (st.running_sha && beforeSha && st.running_sha !== beforeSha)) {
                clearInterval(updPollTimer);
                updPollTimer = null;
                showToast('Server updated & restarted! Reloading dashboard...');
                setTimeout(() => window.location.reload(), 1000);
              } else if (st.phase === 'failed') {
                clearInterval(updPollTimer);
                updPollTimer = null;
                showToast('Self-update failed (previous binary preserved)', true);
              }
            }
          } catch (_) {
            // Server is restarting; keep polling until :8741 is back
          }
        }, 2000);
      } catch (e) {
        showToast('Error starting update: ' + e.message, true);
      }
    }

    async function doReloadRequest(payload) {
      showToast(`Reloading "${payload.target_id}" on :${livePort()}...`);
      const pollTimer = setInterval(fetchStatus, 1000);
      try {
        const res = await fetch('/admin/reload', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        clearInterval(pollTimer);
        await fetchStatus();
        renderCatalog();
        if (!res.ok || data.error) {
          const msg = data.error ? data.error.message : res.statusText;
          showToast('Reload failed' + (data.rolled_back ? ' (rolled back)' : '') + ': ' + msg, true);
          return false;
        } else {
          showToast(`Reloaded "${data.id || payload.id}" cleanly!`);
          return true;
        }
      } catch (e) {
        clearInterval(pollTimer);
        showToast('Reload request error: ' + e.message, true);
        return false;
      }
    }

    async function doLoadRequest(payload) {
      showToast(`Loading "${payload.id}" into :${livePort()}...`);
      const pollTimer = setInterval(fetchStatus, 1000);
      try {
        const res = await fetch('/admin/load', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        clearInterval(pollTimer);
        await fetchStatus();
        renderCatalog();
        if (!res.ok || data.error) {
          showToast('Load failed: ' + (data.error ? data.error.message : res.statusText), true);
          return false;
        } else {
          const ev = (data.evicted && data.evicted.length) ? ` (Evicted: ${data.evicted.join(', ')})` : '';
          showToast(`Loaded "${payload.id}" in ${(data.load_ms / 1000).toFixed(1)}s!${ev}`);
          return true;
        }
      } catch (e) {
        clearInterval(pollTimer);
        showToast('Network error loading model: ' + e.message, true);
        return false;
      }
    }


    // ---- Routes modal: copyable API routes for any loaded model (GPU, NPU, LLM, sidecar) ----
    let routesCtx = null;
    async function copyText(text) {
      try {
        if (navigator.clipboard && window.isSecureContext) {
          await navigator.clipboard.writeText(text);
        } else {
          const ta = document.createElement('textarea');
          ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
          document.body.appendChild(ta); ta.select();
          const ok = document.execCommand('copy');
          document.body.removeChild(ta);
          if (!ok) throw new Error('copy command rejected');
        }
        showToast('Copied');
      } catch (e) { showToast('Copy failed: ' + e.message, true); }
    }

    function routeSpecsFor(m) {
      const id = m.id;
      const task = String(m.task || '').toLowerCase();
      const r = [];
      const chatBody = (extra) => JSON.stringify(Object.assign({ model: id, messages: [{ role: 'user', content: 'Hello' }] }, extra || {}));
      if (m.sidecar) {
        if (task === 'image_generation') {
          r.push({ method: 'POST', path: '/v1/images/generations', json: { model: id, prompt: 'a red fox in the snow', size: '512x512' }, note: 'returns data[0].b64_json (PNG)' });
          if (backendOf(m) !== 'NPU') r.push({ method: 'POST', path: '/v1/images/edits', note: 'multipart/form-data (image, prompt, model)' });
        } else if (task === 'asr') {
          r.push({ method: 'POST', path: '/v1/audio/transcriptions', form: `-F model=${id} -F file=@audio.wav`, note: 'multipart/form-data' });
        } else if (task === 'tts') {
          r.push({ method: 'POST', path: '/v1/audio/speech', json: { model: id, input: 'Hello.', response_format: 'wav' }, out: '-o out.wav' });
          r.push({ method: 'GET', path: '/v1/audio/voices' });
        } else if (task === 'decide') {
          r.push({ method: 'POST', path: '/v1/systemone', note: 'D3 decide JSON (questions, state)' });
        }
        r.push({ method: 'GET', path: '/v1/models' });
        return r;
      }
      if (task === 'embedding') {
        r.push({ method: 'POST', path: '/v1/embeddings', json: { model: id, input: 'hello' } });
      } else if (task === 'reranker') {
        r.push({ method: 'POST', path: '/v1/reranking', json: { model: id, query: 'q', documents: ['a', 'b'] } });
      } else {
        r.push({ method: 'POST', path: '/v1/chat/completions', json: { model: id, messages: [{ role: 'user', content: 'Hello' }] }, note: 'OpenAI chat, supports stream:true' });
        r.push({ method: 'POST', path: '/v1/completions', json: { model: id, prompt: 'Hello', max_tokens: 64 } });
        r.push({ method: 'POST', path: '/v1/responses', json: { model: id, input: 'Hello' }, note: 'OpenAI Responses API' });
        r.push({ method: 'POST', path: '/v1/messages', json: { model: id, max_tokens: 64, messages: [{ role: 'user', content: 'Hello' }] }, note: 'Anthropic Messages API' });
        r.push({ method: 'POST', path: '/completion', json: { prompt: 'Hello', n_predict: 64 }, note: 'llama.cpp-compatible' });
      }
      r.push({ method: 'GET', path: '/v1/models' });
      r.push({ method: 'GET', path: '/health' });
      return r;
    }

    function curlFor(base, spec) {
      const url = base + spec.path;
      if (spec.method === 'GET') return `curl ${url}`;
      if (spec.json) return `curl ${url} -H 'Content-Type: application/json' -d '${JSON.stringify(spec.json)}'${spec.out ? ' ' + spec.out : ''}`;
      if (spec.form) return `curl ${url} ${spec.form}`;
      return `curl -X POST ${url}`;
    }

    function openRoutesModal(id, isSidecar) {
      const m = (stateModels.models || []).find(x => x.id === id && (!!x.sidecar) === !!isSidecar) || (stateModels.models || []).find(x => x.id === id);
      if (!m) { showToast('Model not found: ' + id, true); return; }
      routesCtx = m;
      document.getElementById('routes-title').textContent = 'Routes · ' + m.id;
      const names = (m.names && m.names.length) ? m.names.join(', ') : m.id;
      document.getElementById('routes-sub').textContent = 'model: ' + names + ' · ' + backendOf(m) + (m.sidecar ? ' · own process on ' + (m.path || '') : ' · in this server');
      document.getElementById('routes-base').value = window.location.origin;
      renderRoutesList();
      document.getElementById('routes-modal').classList.add('open');
    }

    function renderRoutesList() {
      if (!routesCtx) return;
      const base = document.getElementById('routes-base').value.replace(/\/+$/, '');
      const list = document.getElementById('routes-list');
      list.innerHTML = '';
      const rows = routeSpecsFor(routesCtx);
      rows.forEach((spec, i) => {
        const url = base + spec.path;
        const row = document.createElement('div');
        row.style.cssText = 'border:1px solid var(--border);border-radius:8px;padding:8px 10px;display:flex;flex-direction:column;gap:6px;';
        row.innerHTML = `<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
            <span class="badge ${spec.method === 'GET' ? 'badge-green' : 'badge-primary'}">${spec.method}</span>
            <code style="flex:1;word-break:break-all;font-size:12px;">${escHtml(url)}</code>
            <button class="btn-sm" data-act="url">📋 URL</button>
            <button class="btn-sm" data-act="curl">📋 curl</button>
          </div>${spec.note ? `<div style="font-size:11px;color:var(--muted);">${escHtml(spec.note)}</div>` : ''}`;
        row.querySelector('[data-act="url"]').onclick = () => copyText(url);
        row.querySelector('[data-act="curl"]').onclick = () => copyText(curlFor(base, spec));
        list.appendChild(row);
      });
      if (routesCtx.sidecar && routesCtx.path) {
        const direct = document.createElement('div');
        direct.style.cssText = 'font-size:11px;color:var(--muted);';
        direct.textContent = 'Direct upstream (same machine only): ' + routesCtx.path + (routesCtx.endpoint || '');
        list.appendChild(direct);
      }
    }

    function closeRoutesModal() { document.getElementById('routes-modal').classList.remove('open'); routesCtx = null; }

    async function ejectModel(id, isBusy) {
      const force = isBusy ? confirm(`Model "${id}" is currently BUSY. Force eject anyway?`) : false;
      if (isBusy && !force) return;
      try {
        const res = await fetch('/admin/eject', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ id, force })
        });
        const data = await res.json();
        if (!res.ok || data.error) {
          showToast('Eject failed: ' + (data.error ? data.error.message : res.statusText), true);
        } else {
          showToast(`Ejected "${id}" and freed GPU/UMA memory`);
          await Promise.all([fetchStatus(), fetchCatalog()]);
        }
      } catch (e) {
        showToast('Error ejecting model: ' + e.message, true);
      }
    }

    async function setPrimaryModel(id) {
      try {
        const res = await fetch('/admin/default', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ id })
        });
        const data = await res.json();
        if (!res.ok || data.error) {
          showToast('Failed to set default: ' + (data.error ? data.error.message : res.statusText), true);
        } else {
          showToast(`"${id}" is now the Primary Default model on :8741`);
          await fetchStatus();
        }
      } catch (e) {
        showToast('Error: ' + e.message, true);
      }
    }


    // ---------------- Settings, Auth & Disk Cache Management ----------------
    async function loadSettingsSummary() {
      if (authLocked || restartingServer) return null;
      try {
        const res = await fetch('/admin/settings', { cache: 'no-store' });
        if (!res.ok) return null;
        stateSettings = await res.json();
        updatePortDisplays();
        renderLoadedModels();
        if (document.getElementById('settings-modal').classList.contains('open')) {
          renderStartupModelCards();
        }
        return stateSettings;
      } catch (_) {
        return null;
      }
    }

    window._mcpPreviewSelection = window._mcpPreviewSelection || {};
    window._mcpLoading = window._mcpLoading || {};
    window._mcpError = window._mcpError || {};
    window.stateMcpSchema = window.stateMcpSchema || null;
    window._mcpParamsOpen = window._mcpParamsOpen || {};
    window._mcpParamTarget = window._mcpParamTarget || {};

    async function fetchMcpSchema() {
      try {
        const res = await fetch('/admin/mcp/schema', { cache: 'no-store' });
        if (res.ok) {
          window.stateMcpSchema = await res.json();
          if (document.getElementById('settings-modal')?.classList.contains('open') && window._settingsTab === 'mcp') {
            renderMcpTab();
          }
        }
      } catch (e) { /* optional */ }
    }

    function resolveOrganMcpCap(orgKey, candidate, loadedModels) {
      if (orgKey === 'image_embedding') return 'embedding';
      if (orgKey !== 'vision_ocr') return orgKey;
      const cid = candidate ? candidate.id : '';
      const rawTask = candidate?.raw?.task || (loadedModels || []).find(m => m.id === cid)?.task || '';
      if (rawTask === 'ocr' || /ppocr|got-ocr/i.test(cid)) return 'ocr';
      return 'vision';
    }

    function getSchemaForCap(cap) {
      const caps = window.stateMcpSchema && window.stateMcpSchema.capabilities;
      return (caps && Array.isArray(caps[cap])) ? caps[cap] : [];
    }

    function getMcpCardDefaults(cap, modelId) {
      const defs = getSchemaForCap(cap);
      const out = {};
      for (const p of defs) {
        out[p.key] = p.default;
      }
      const rulesMap = window.stateMcpSchema && window.stateMcpSchema.card_default_rules;
      const capRules = rulesMap && rulesMap[cap];
      if (capRules && modelId) {
        const low = String(modelId).toLowerCase();
        let matched = false;
        if (Array.isArray(capRules.rules)) {
          for (const r of capRules.rules) {
            if (r && r.match && low.includes(String(r.match).toLowerCase()) && r.defaults) {
              Object.assign(out, r.defaults);
              matched = true;
              break;
            }
          }
        }
        if (!matched && capRules.fallback) {
          Object.assign(out, capRules.fallback);
        }
      }
      return out;
    }

    function getConfiguredCardParams(cap, modelId) {
      const orgs = (stateSettings && (stateSettings.mcp?.organs || stateSettings.mcp_organs)) || {};
      const capMap = orgs[cap];
      if (!capMap || typeof capMap !== 'object') return null;
      const card = capMap[modelId];
      return (card && typeof card === 'object') ? card : null;
    }

    async function saveMcpCardParams(orgKey, cap, modelId, panelEl) {
      const defs = getSchemaForCap(cap);
      if (!modelId || !defs.length || !panelEl) return;
      const cardDefaults = getMcpCardDefaults(cap, modelId);
      const params = {};
      for (const p of defs) {
        const el = panelEl.querySelector(`[data-param-key="${p.key}"]`);
        if (!el) continue;
        const effDefault = (p.key in cardDefaults) ? cardDefaults[p.key] : p.default;
        if (p.kind === 'bool') {
          const val = !!el.checked;
          if (val !== !!effDefault) params[p.key] = val;
        } else if (p.kind === 'int') {
          const raw = el.value.trim();
          if (raw === '') continue;
          const n = Number(raw);
          if (!Number.isInteger(n)) {
            showToast(`${p.label || p.key} must be an integer`, true);
            return;
          }
          if (p.min !== undefined && n < p.min) {
            showToast(`${p.label || p.key} must be >= ${p.min}`, true);
            return;
          }
          if (p.max !== undefined && n > p.max) {
            showToast(`${p.label || p.key} must be <= ${p.max}`, true);
            return;
          }
          if (effDefault === null || effDefault === undefined || n !== Number(effDefault)) {
            params[p.key] = n;
          }
        } else if (p.kind === 'float') {
          const raw = el.value.trim();
          if (raw === '') continue;
          const n = Number(raw);
          if (!Number.isFinite(n)) {
            showToast(`${p.label || p.key} must be a number`, true);
            return;
          }
          if (p.min !== undefined && n < p.min) {
            showToast(`${p.label || p.key} must be >= ${p.min}`, true);
            return;
          }
          if (p.max !== undefined && n > p.max) {
            showToast(`${p.label || p.key} must be <= ${p.max}`, true);
            return;
          }
          if (effDefault === null || effDefault === undefined || Math.abs(n - Number(effDefault)) > 1e-9) {
            params[p.key] = n;
          }
        } else if (p.kind === 'enum') {
          const val = el.value;
          if (val !== '' && val !== effDefault) params[p.key] = val;
        } else {
          const val = el.value;
          if (val !== (effDefault ?? '')) params[p.key] = val;
        }
      }
      try {
        const res = await fetch('/admin/settings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            mcp_organ_card: { capability: cap, model_id: modelId, params }
          })
        });
        const data = await res.json();
        if (!res.ok || data.error) {
          showToast('Failed saving MCP params: ' + (data.error ? data.error.message : res.statusText), true);
          return;
        }
        stateSettings = Object.assign({}, stateSettings || {}, data);
        delete panelEl.dataset.renderedKey;
        renderMcpTab();
        showToast(`Saved MCP params for ${modelId}`);
      } catch (e) {
        showToast('Save error: ' + e.message, true);
      }
    }

    async function resetMcpCardParams(orgKey, cap, modelId, panelEl) {
      if (!modelId || !panelEl) return;
      try {
        const res = await fetch('/admin/settings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            mcp_organ_card: { capability: cap, model_id: modelId, reset: true }
          })
        });
        const data = await res.json();
        if (!res.ok || data.error) {
          showToast('Failed resetting MCP params: ' + (data.error ? data.error.message : res.statusText), true);
          return;
        }
        stateSettings = Object.assign({}, stateSettings || {}, data);
        delete panelEl.dataset.renderedKey;
        renderMcpTab();
        showToast(`Reset MCP params for ${modelId} to defaults`);
      } catch (e) {
        showToast('Reset error: ' + e.message, true);
      }
    }
    const MCP_ORGANS = [
      {
        key: 'vision_ocr',
        label: 'Vision / OCR',
        desc: 'Dedicated small vision or OCR models (chat LLMs excluded)',
        match: m => m.task !== 'chat' && (m.task === 'vision' || m.task === 'ocr' || (m.capabilities || []).some(c => c === 'VISION' || c === 'OCR'))
      },
      {
        key: 'image_generation',
        label: 'Image Generation',
        desc: 'DiT image synthesis models (GPU / NPU)',
        match: m => m.task === 'image_generation' || (m.task !== 'chat' && (m.capabilities || []).includes('IMAGE'))
      },
      {
        key: 'tts',
        label: 'TTS',
        desc: 'Text-to-Speech synthesis models',
        match: m => m.task === 'tts'
      },
      {
        key: 'asr',
        label: 'ASR',
        desc: 'Speech-to-Text transcription models',
        match: m => m.task === 'asr'
      },
      {
        key: 'embedding',
        label: 'Embedding (Text)',
        desc: 'Text vector embedding models (bge-m3, etc.)',
        match: m => (m.task === 'embedding' || (m.task !== 'chat' && (m.capabilities || []).includes('EMBEDDING'))) && !/siglip/i.test(m.id || '')
      },
      {
        key: 'image_embedding',
        label: 'Image Embedding',
        desc: 'Image vector embedding models (SigLIP /v1/embeddings)',
        match: m => /siglip/i.test(m.id || '') && (m.task === 'embedding' || (m.capabilities || []).includes('EMBEDDING'))
      },
      {
        key: 'reranker',
        label: 'Rerank',
        desc: 'Cross-encoder reranking models',
        match: m => m.task === 'reranker' || (m.task !== 'chat' && (m.capabilities || []).includes('RERANKER'))
      },
      {
        key: 'decide',
        label: 'Decision',
        desc: 'Lightweight D3 decision models',
        match: m => m.task === 'decide' || (m.task !== 'chat' && (m.capabilities || []).includes('DECIDE'))
      }
    ];

    async function mcpLoadOrganModel(organKey, catalogModel, prevSelectedId) {
      const id = catalogModel.id_suggestion || catalogModel.id;
      window._mcpError[organKey] = '';
      window._mcpLoading[organKey] = id;
      window._mcpPreviewSelection[organKey] = id;
      renderMcpTab();
      try {
        const payload = buildQuickLoadPayload(catalogModel);
        const ok = await doLoadRequest(payload);
        if (!ok) {
          window._mcpError[organKey] = `Failed to load "${id}"`;
          window._mcpPreviewSelection[organKey] = prevSelectedId || '';
        }
      } catch (e) {
        window._mcpError[organKey] = `Load error: ${e.message}`;
        window._mcpPreviewSelection[organKey] = prevSelectedId || '';
      } finally {
        delete window._mcpLoading[organKey];
        renderMcpTab();
      }
    }

    function syncMcpToggleUi() {
      const enabled = !!(stateSettings?.mcp_enabled ?? stateSettings?.mcp?.enabled);
      const cb = document.getElementById('set-mcp-enabled');
      const badge = document.getElementById('set-mcp-enabled-badge');
      if (cb && !cb.disabled) cb.checked = enabled;
      if (badge) {
        badge.textContent = enabled ? 'ENABLED' : 'DISABLED';
        badge.className = 'badge ' + (enabled ? 'badge-green' : '');
      }
      const mcpPort = Number(stateSettings?.mcp_http_port ?? stateSettings?.mcp?.http_port ?? 8742) || 8742;
      const urlEl = document.getElementById('set-mcp-url');
      if (urlEl) {
        const host = window.location.hostname || '127.0.0.1';
        const proto = window.location.protocol === 'https:' ? 'https:' : 'http:';
        urlEl.value = `${proto}//${host}:${mcpPort}/mcp`;
      }
      const hdrEl = document.getElementById('set-mcp-auth-header');
      if (hdrEl && document.activeElement !== hdrEl) {
        hdrEl.value = String(stateSettings?.mcp_auth_header ?? stateSettings?.mcp?.auth_header ?? '');
      }
      const toEl = document.getElementById('set-mcp-timeout');
      if (toEl && document.activeElement !== toEl) {
        toEl.value = String(stateSettings?.mcp_timeout_sec ?? stateSettings?.mcp?.timeout_sec ?? 660);
      }
    }

    async function copyMcpUrl() {
      const urlEl = document.getElementById('set-mcp-url');
      const val = urlEl ? urlEl.value : '';
      if (!val) return;
      try {
        await navigator.clipboard.writeText(val);
        showToast(`Copied MCP URL: ${val}`);
      } catch (_) {
        if (urlEl) { urlEl.select(); document.execCommand('copy'); }
        showToast(`Copied MCP URL: ${val}`);
      }
    }

    async function saveMcpHttpSettings() {
      const btn = document.getElementById('btn-save-mcp-http');
      const hdrEl = document.getElementById('set-mcp-auth-header');
      const toEl = document.getElementById('set-mcp-timeout');
      const authHeader = hdrEl ? hdrEl.value.trim() : '';
      const timeoutSec = Math.round(Number(toEl ? toEl.value : 660));
      if (!Number.isFinite(timeoutSec) || timeoutSec < 10 || timeoutSec > 3600) {
        showToast('Timeout must be between 10 and 3600 seconds', true);
        return;
      }
      if (btn) btn.disabled = true;
      try {
        const res = await fetch('/admin/settings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ mcp_auth_header: authHeader, mcp_timeout_sec: timeoutSec })
        });
        const data = await res.json();
        if (!res.ok || data.error) {
          showToast('Failed saving MCP HTTP settings: ' + (data.error ? data.error.message : res.statusText), true);
          return;
        }
        stateSettings = Object.assign({}, stateSettings || {}, data);
        if (hdrEl) hdrEl.blur();
        if (toEl) toEl.blur();
        syncMcpToggleUi();
        showToast(`Saved MCP config (timeout=${data.mcp_timeout_sec}s${data.mcp_auth_header ? ', auth header set' : ''})`);
      } catch (e) {
        showToast('Save error: ' + e.message, true);
      } finally {
        if (btn) btn.disabled = false;
      }
    }

    async function toggleMcpEnabled(enabled) {
      const cb = document.getElementById('set-mcp-enabled');
      const prev = !!(stateSettings?.mcp_enabled ?? stateSettings?.mcp?.enabled);
      if (cb) cb.disabled = true;
      try {
        const res = await fetch('/admin/settings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ mcp_enabled: !!enabled })
        });
        const data = await res.json();
        if (!res.ok || data.error) {
          if (cb) cb.checked = prev;
          showToast('Failed updating MCP setting: ' + (data.error ? data.error.message : res.statusText), true);
          return;
        }
        stateSettings = Object.assign({}, stateSettings || {}, data);
        showToast(data.mcp_enabled ? 'MCP Server enabled (live)' : 'MCP Server disabled');
      } catch (e) {
        if (cb) cb.checked = prev;
        showToast('MCP setting error: ' + e.message, true);
      } finally {
        if (cb) cb.disabled = false;
        syncMcpToggleUi();
      }
    }

    function renderMcpTab() {
      syncMcpToggleUi();
      const container = document.getElementById('set-mcp-organs');
      const memBadge = document.getElementById('set-mcp-mem-badge');
      if (!container) return;

      const mem = (stateModels && stateModels.memory) || {};
      const availMib = mem.host_available_mib || mem.device_free_mib || 0;
      const safetyMib = mem.safety_margin_mib || 2048;
      const safeAvailMib = Math.max(0, availMib - safetyMib);
      if (memBadge) {
        memBadge.textContent = availMib > 0
          ? `Safe RAM/VRAM: ~${fmtGiB(safeAvailMib)} (Avail ${fmtGiB(availMib)} - Reserve ${fmtGiB(safetyMib)})`
          : 'Safe RAM/VRAM: --';
      }

      const loadedModels = (stateModels && stateModels.models) || [];
      const loadedPaths = new Set(loadedModels.map(m => m.model_path).filter(Boolean));
      const loadedIds = new Set(loadedModels.map(m => m.id).filter(Boolean));
      const catalogModels = (stateCatalog && stateCatalog.models) || [];

      MCP_ORGANS.forEach(org => {
        const candidates = [];
        const seenIds = new Set();

        catalogModels.forEach(m => {
          if (!org.match(m)) return;
          const id = m.id_suggestion || m.id || '';
          if (!id || seenIds.has(id)) return;
          seenIds.add(id);
          const isLoaded = m.sidecar ? loadedIds.has(id) : !!(loadedIds.has(id) || (m.path && loadedPaths.has(m.path)));
          const estMib = m.estimated_resident_mib || m.file_size_mib || m.size_mib || 0;
          candidates.push({
            id,
            backend: (m.backend || (m.sidecar ? 'sidecar' : 'gpu')).toUpperCase(),
            loaded: isLoaded,
            estMib,
            raw: m
          });
        });

        loadedModels.forEach(m => {
          const fakeCat = {
            id: m.id || '',
            task: m.task || '',
            capabilities: Array.isArray(m.capabilities) ? m.capabilities : []
          };
          if (!org.match(fakeCat)) return;
          const id = m.id || '';
          if (!id || seenIds.has(id)) return;
          seenIds.add(id);
          candidates.push({
            id,
            backend: backendOf(m),
            loaded: true,
            estMib: m.estimated_resident_mib || m.file_size_mib || 0,
            raw: null
          });
        });

        candidates.sort((a, b) => (b.loaded ? 1 : 0) - (a.loaded ? 1 : 0) || a.id.localeCompare(b.id));
        const loadedList = candidates.filter(c => c.loaded);
        const defaultLoadedId = loadedList.length ? loadedList[0].id : '';
        const loadingId = window._mcpLoading[org.key] || '';

        let selectedId = loadingId || window._mcpPreviewSelection[org.key];
        const stillExists = selectedId && candidates.some(c => c.id === selectedId);
        if (!stillExists) {
          selectedId = defaultLoadedId;
        } else if (!loadingId) {
          const curObj = candidates.find(c => c.id === selectedId);
          if (curObj && !curObj.loaded && defaultLoadedId) {
            selectedId = defaultLoadedId;
          } else if (curObj && !curObj.loaded && !defaultLoadedId && !window._mcpError[org.key]) {
            selectedId = '';
          }
        }
        window._mcpPreviewSelection[org.key] = selectedId || '';

        let row = container.querySelector(`.mcp-row[data-organ-row="${org.key}"]`);
        if (!row) {
          row = document.createElement('div');
          row.className = 'mcp-row';
          row.setAttribute('data-organ-row', org.key);
          row.innerHTML = `
            <div class="mcp-row-main">
              <div class="mcp-organ-label" title="${escHtml(org.desc)}">${escHtml(org.label)}</div>
              <select class="mcp-organ-select" data-organ="${escHtml(org.key)}"></select>
              <button type="button" class="mcp-param-btn" style="display:none;"></button>
              <div class="mcp-organ-status"></div>
            </div>
            <div class="mcp-warn" style="display:none;"></div>
            <div class="mcp-params-panel" style="display:none;"></div>
          `;
          container.appendChild(row);
        }

        const selEl = row.querySelector('select.mcp-organ-select');
        const paramBtn = row.querySelector('.mcp-param-btn');
        const statusEl = row.querySelector('.mcp-organ-status');
        const warnEl = row.querySelector('.mcp-warn');
        const panelEl = row.querySelector('.mcp-params-panel');

        // Never rebuild or mutate the <select> while user has it focused/open!
        const isFocused = (document.activeElement === selEl) || (selEl && selEl.dataset.interacting === '1');
        if (selEl && !isFocused) {
          const noneLabel = candidates.length
            ? (loadedList.length ? '-- Auto (Loaded) --' : '-- None (Not Loaded) --')
            : '-- None (No standalone model in catalog) --';
          const sig = [noneLabel, ...candidates.map(c => `${c.id}|${c.backend}|${c.estMib}|${c.loaded}`)].join(';;');
          if (selEl.dataset.sig !== sig) {
            selEl.innerHTML = [
              `<option value="">${escHtml(noneLabel)}</option>`,
              ...candidates.map(c => {
                const tag = c.loaded ? 'LOADED' : 'Unloaded';
                const memStr = c.estMib > 0 ? `, ~${fmtGiB(c.estMib)}` : '';
                return `<option value="${escHtml(c.id)}">${escHtml(c.id)} [${escHtml(c.backend)}${memStr}] — ${tag}</option>`;
              })
            ].join('');
            selEl.dataset.sig = sig;
          }
          if (selEl.value !== (selectedId || '')) {
            selEl.value = selectedId || '';
          }
          selEl.disabled = !!loadingId || candidates.length === 0;
        }

        if (selEl && !selEl.dataset.wired) {
          selEl.dataset.wired = '1';
          selEl.onmousedown = () => { selEl.dataset.interacting = '1'; };
          selEl.onblur = () => { selEl.dataset.interacting = '0'; };
          selEl.onchange = () => {
            selEl.dataset.interacting = '0';
            const chosenId = selEl.value;
            const prevId = window._mcpPreviewSelection[org.key] || '';
            window._mcpError[org.key] = '';
            if (!chosenId) {
              window._mcpPreviewSelection[org.key] = '';
              renderMcpTab();
              return;
            }
            const curCand = (selEl._candidates || []).find(c => c.id === chosenId);
            if (!curCand) return;
            if (curCand.loaded) {
              window._mcpPreviewSelection[org.key] = chosenId;
              renderMcpTab();
              return;
            }
            // Unloaded model selected -> check RAM/VRAM, then trigger live load!
            const curAvail = (stateModels?.memory?.host_available_mib || stateModels?.memory?.device_free_mib || 0);
            const curSafety = (stateModels?.memory?.safety_margin_mib || 2048);
            const curSafe = Math.max(0, curAvail - curSafety);
            if (curAvail > 0 && curCand.estMib > curSafe) {
              window._mcpError[org.key] = `Insufficient RAM/VRAM (~${fmtGiB(curCand.estMib)} needed, ~${fmtGiB(curSafe)} safely available)`;
              window._mcpPreviewSelection[org.key] = chosenId;
              showToast(window._mcpError[org.key], true);
              renderMcpTab();
              return;
            }
            if (curCand.raw) {
              mcpLoadOrganModel(org.key, curCand.raw, prevId);
            }
          };
        }
        if (selEl) selEl._candidates = candidates;

        const chosen = candidates.find(c => c.id === selectedId) || null;
        let statusHtml = `<span class="badge">Not Loaded</span>`;
        let warnText = '';
        let warnColor = '#fbbf24';

        if (loadingId) {
          statusHtml = `<span class="badge badge-primary"><span class="mcp-spinner"></span>Loading...</span>`;
        } else if (window._mcpError[org.key]) {
          statusHtml = `<span class="badge badge-red">⚠ Load Blocked</span>`;
          warnText = `⚠ ${window._mcpError[org.key]}`;
          warnColor = '#f87171';
        } else if (chosen && chosen.loaded) {
          statusHtml = `<span class="badge badge-green">READY · Loaded</span>`;
        } else if (chosen && !chosen.loaded) {
          const insufficient = availMib > 0 && chosen.estMib > safeAvailMib;
          if (insufficient) {
            statusHtml = `<span class="badge badge-red">⚠ Low RAM/VRAM</span>`;
            warnText = `⚠ Insufficient RAM/VRAM (~${fmtGiB(chosen.estMib)} needed, ~${fmtGiB(safeAvailMib)} safely available)`;
            warnColor = '#f87171';
          } else {
            statusHtml = `<span class="badge badge-amber">Not Loaded</span>`;
          }
        }

        if (statusEl) statusEl.innerHTML = statusHtml;
        if (warnEl) {
          if (warnText) {
            warnEl.style.display = 'block';
            warnEl.style.color = warnColor;
            warnEl.textContent = warnText;
          } else {
            warnEl.style.display = 'none';
            warnEl.textContent = '';
          }
        }

        // Layer-2 per-card MCP params (driven dynamically by /admin/mcp/schema)
        const targetCand = chosen || candidates[0] || null;
        const explicitTargetId = window._mcpParamTarget[org.key];
        const paramModelId = (explicitTargetId && candidates.some(c => c.id === explicitTargetId))
          ? explicitTargetId
          : (targetCand ? targetCand.id : '');
        const paramCand = candidates.find(c => c.id === paramModelId) || targetCand;
        const mcpCap = resolveOrganMcpCap(org.key, paramCand, loadedModels);
        const schemaDefs = getSchemaForCap(mcpCap);
        const hasAnyParamSchema = schemaDefs.length > 0 || (org.key === 'vision_ocr' && candidates.some(c => getSchemaForCap(resolveOrganMcpCap(org.key, c, loadedModels)).length > 0));

        if (paramBtn) {
          if (hasAnyParamSchema && candidates.length > 0) {
            const curCfg = paramModelId ? getConfiguredCardParams(mcpCap, paramModelId) : null;
            const customCount = curCfg ? Object.keys(curCfg).length : 0;
            paramBtn.style.display = 'inline-flex';
            paramBtn.classList.toggle('has-custom', customCount > 0);
            paramBtn.textContent = customCount > 0 ? `⚙ Params (${customCount})` : '⚙ Params';
            paramBtn.title = `Configure per-card MCP call defaults (${mcpCap})`;
            paramBtn.onclick = () => {
              window._mcpParamsOpen[org.key] = !window._mcpParamsOpen[org.key];
              if (panelEl) delete panelEl.dataset.renderedKey;
              renderMcpTab();
            };
          } else {
            paramBtn.style.display = 'none';
            window._mcpParamsOpen[org.key] = false;
          }
        }

        if (panelEl) {
          const isOpen = !!window._mcpParamsOpen[org.key] && hasAnyParamSchema && candidates.length > 0;
          if (!isOpen) {
            panelEl.style.display = 'none';
          } else {
            panelEl.style.display = 'flex';
            const curCfg = paramModelId ? getConfiguredCardParams(mcpCap, paramModelId) : null;
            const cardDefaults = getMcpCardDefaults(mcpCap, paramModelId);
            const cfgSig = JSON.stringify(curCfg || {});
            const defSig = JSON.stringify(cardDefaults || {});
            const candSig = candidates.map(c => c.id).join(',');
            const renderKey = `${org.key}|${mcpCap}|${paramModelId}|${cfgSig}|${defSig}|${candSig}`;
            if (panelEl.dataset.renderedKey !== renderKey) {
              panelEl.dataset.renderedKey = renderKey;
              const customKeys = curCfg ? Object.keys(curCfg).length : 0;
              panelEl.innerHTML = `
                <div class="mcp-params-head">
                  <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                    <span style="color:var(--muted);font-weight:600;">Card defaults (${escHtml(mcpCap)}):</span>
                    <select class="mcp-param-card-select" style="font-family:var(--mono);font-size:11px;padding:2px 6px;border-radius:5px;border:1px solid var(--border);background:#090c10;color:var(--text);">
                      ${candidates.map(c => `<option value="${escHtml(c.id)}"${c.id === paramModelId ? ' selected' : ''}>${escHtml(c.id)}${c.loaded ? ' (Loaded)' : ''}</option>`).join('')}
                    </select>
                    <span class="badge ${customKeys > 0 ? 'badge-primary' : ''}">${customKeys > 0 ? `Custom (${customKeys})` : 'Layer-3 Defaults'}</span>
                  </div>
                  <div style="display:flex;gap:6px;">
                    ${schemaDefs.length > 0 ? `<button type="button" class="btn-sm btn-primary mcp-param-save">💾 Save Params</button>` : ''}
                    ${schemaDefs.length > 0 ? `<button type="button" class="btn-sm mcp-param-reset" title="Reset all fields for this card to backend defaults">↺ Reset to Defaults</button>` : ''}
                  </div>
                </div>
                ${schemaDefs.length === 0
                  ? `<div style="font-size:11px;color:var(--muted);">No tunable layer-2 parameters for <code>${escHtml(mcpCap)}</code> (${escHtml(paramModelId)}).</div>`
                  : `<div class="mcp-params-grid">
                      ${schemaDefs.map(p => {
                        const effDefault = (p.key in cardDefaults) ? cardDefaults[p.key] : p.default;
                        const hasOverride = !!(curCfg && (p.key in curCfg));
                        const displayVal = hasOverride ? curCfg[p.key] : effDefault;
                        const labelHtml = escHtml(p.label || p.key);
                        const helpAttr = p.help ? ` title="${escHtml(p.help)}"` : '';
                        let ctrl = '';
                        if (p.kind === 'bool') {
                          const checked = displayVal ? ' checked' : '';
                          ctrl = `<label class="checkbox-row" style="margin:0;padding:4px 6px;border:1px solid var(--border);border-radius:5px;background:#090c10;"><input type="checkbox" data-param-key="${escHtml(p.key)}"${checked} /> <span style="font-size:11px;">${effDefault ? 'Default: On' : 'Default: Off'}</span></label>`;
                        } else if (p.kind === 'enum') {
                          const opts = p.enum || [];
                          const needEmpty = (effDefault === null || effDefault === undefined || effDefault === '');
                          const emptyOpt = needEmpty ? `<option value="">(Backend default)</option>` : '';
                          ctrl = `<select data-param-key="${escHtml(p.key)}">${emptyOpt}${opts.map(o => `<option value="${escHtml(o)}"${String(displayVal) === String(o) ? ' selected' : ''}>${escHtml(o)}</option>`).join('')}</select>`;
                        } else if (p.kind === 'int' || p.kind === 'float') {
                          const ph = (effDefault !== null && effDefault !== undefined) ? String(effDefault) : 'backend default';
                          const minAttr = p.min !== undefined ? ` min="${p.min}"` : '';
                          const maxAttr = p.max !== undefined ? ` max="${p.max}"` : '';
                          const stepAttr = p.kind === 'int' ? ' step="1"' : ' step="any"';
                          const curV = (displayVal !== null && displayVal !== undefined) ? String(displayVal) : '';
                          ctrl = `<input type="number"${stepAttr}${minAttr}${maxAttr} data-param-key="${escHtml(p.key)}" value="${escHtml(curV)}" placeholder="${escHtml(ph)}" />`;
                        } else {
                          const ph = (effDefault !== null && effDefault !== undefined && effDefault !== '') ? String(effDefault) : 'blank = default';
                          const curV = (displayVal !== null && displayVal !== undefined) ? String(displayVal) : '';
                          ctrl = `<input type="text" data-param-key="${escHtml(p.key)}" value="${escHtml(curV)}" placeholder="${escHtml(ph)}" />`;
                        }
                        return `<div class="mcp-param-field"${helpAttr}><label>${labelHtml}<span style="font-weight:400;font-family:var(--mono);opacity:0.75;">${escHtml(p.key)}</span></label>${ctrl}${p.help ? `<div class="mcp-param-help">${escHtml(p.help)}</div>` : ''}</div>`;
                      }).join('')}
                    </div>`
                }
              `;
              const cardSel = panelEl.querySelector('.mcp-param-card-select');
              if (cardSel) {
                cardSel.onchange = () => {
                  window._mcpParamTarget[org.key] = cardSel.value;
                  delete panelEl.dataset.renderedKey;
                  renderMcpTab();
                };
              }
              const saveBtn = panelEl.querySelector('.mcp-param-save');
              if (saveBtn) {
                saveBtn.onclick = () => saveMcpCardParams(org.key, mcpCap, paramModelId, panelEl);
              }
              const resetBtn = panelEl.querySelector('.mcp-param-reset');
              if (resetBtn) {
                resetBtn.onclick = () => resetMcpCardParams(org.key, mcpCap, paramModelId, panelEl);
              }
            }
          }
        }
      });
    }

    function switchSettingsTab(tab) {
      window._settingsTab = tab;
      ['default', 'port', 'auth', 'cache', 'mcp'].forEach(k => {
        const btn = document.getElementById('set-btn-' + k);
        const pane = document.getElementById('set-tab-' + k);
        if (btn) btn.classList.toggle('active', k === tab);
        if (pane) pane.classList.toggle('active', k === tab);
      });
      if (tab === 'cache') {
        loadDiskCache(false);
      } else if (tab === 'mcp') {
        renderMcpTab();
        Promise.all([fetchStatus(), fetchCatalog(), fetchMcpSchema(), loadSettingsSummary()]).then(() => renderMcpTab());
      }
    }

    async function openSettingsModal(initialTab) {
      document.getElementById('settings-modal').classList.add('open');
      switchSettingsTab(initialTab || window._settingsTab || 'default');
      const s = await loadSettingsSummary();
      if (s) populateSettingsForms(s);
    }

    function closeSettingsModal() {
      document.getElementById('settings-modal').classList.remove('open');
    }

    function populateSettingsForms(s) {
      renderStartupModelCards();
      syncMcpToggleUi();

      document.getElementById('set-port-running').textContent = ':' + (s.running_port || 8741);
      document.getElementById('set-port-configured').textContent = ':' + (s.configured_port || s.running_port || 8741);
      document.getElementById('set-port-config-path').textContent = s.config_path || '';
      document.getElementById('set-port').value = s.configured_port || s.running_port || 8741;
      document.getElementById('set-port-restart-note').style.display = s.restart_required ? 'block' : 'none';
      document.getElementById('set-restart-status').style.display = 'none';

      document.getElementById('set-web-auth-enabled').checked = !!s.web_auth_enabled;
      const webBadge = document.getElementById('set-web-pwd-badge');
      webBadge.textContent = s.web_password_set ? 'Password Set' : 'Not Set';
      webBadge.className = 'badge ' + (s.web_password_set ? 'badge-green' : '');
      document.getElementById('set-web-password').value = '';

      document.getElementById('set-api-auth-enabled').checked = !!s.api_auth_enabled;
      document.getElementById('set-api-share-web').checked = !!s.api_auth_share_web_password;
      const apiBadge = document.getElementById('set-api-key-badge');
      apiBadge.textContent = s.api_key_set ? 'Key Set' : (s.cli_api_key_active ? 'CLI Key Active' : 'Not Set');
      apiBadge.className = 'badge ' + ((s.api_key_set || s.cli_api_key_active) ? 'badge-green' : '');
      document.getElementById('set-api-key').value = '';
      document.getElementById('set-cli-key-note').style.display = s.cli_api_key_active ? 'block' : 'none';
      syncAuthFieldState();
    }

    function renderStartupModelCards() {
      const box = document.getElementById('set-startup-cards');
      const countEl = document.getElementById('set-startup-count');
      if (!box) return;
      const items = (stateSettings && Array.isArray(stateSettings.startup_models)) ? stateSettings.startup_models : [];
      if (countEl) countEl.textContent = `Startup Auto-Load Models (${items.length})`;
      if (!items.length) {
        box.innerHTML = `<div style="padding:20px;text-align:center;color:var(--muted);border:1px dashed var(--border);border-radius:8px;font-size:12px;">No startup auto-load models configured. Use "📌 Auto-Load" on any loaded model card to add it here.</div>`;
        return;
      }
      const loadedList = (stateModels && stateModels.models) || [];
      box.innerHTML = items.map(m => {
        const dev = (m.device || 'gpu').toLowerCase() === 'npu' ? 'NPU' : 'GPU';
        const isLoaded = loadedList.some(lm => lm.id === m.id || (!m.sidecar && m.path && (lm.model_path === m.path || lm.path === m.path)));
        const badges = [];
        badges.push(dev === 'NPU' ? '<span class="badge badge-amber">⚡ NPU</span>' : '<span class="badge badge-primary">🎮 GPU</span>');
        if (m.primary) badges.push('<span class="badge badge-primary">★ PRIMARY</span>');
        if (isLoaded) badges.push('<span class="badge badge-green">LOADED</span>');
        if (m.sidecar) {
          badges.push('<span class="badge">SIDECAR</span>');
        } else if (dev === 'NPU') {
          if (m.npu_quant) badges.push(`<span class="badge">${escHtml(m.npu_quant.toUpperCase())}</span>`);
        } else {
          if (m.max_context > 0) badges.push(`<span class="badge">CTX: ${Math.round(m.max_context / 1024)}K</span>`);
          if (m.session_count > 1) badges.push(`<span class="badge">${m.session_count} Sessions</span>`);
          if (m.kv_cache_quant) badges.push(`<span class="badge">KV: ${escHtml(m.kv_cache_quant)}</span>`);
          if (m.speculative && m.speculative !== 'off') badges.push(`<span class="badge">${escHtml(m.speculative.toUpperCase())}</span>`);
          if (m.vision_model_path) badges.push('<span class="badge">VISION</span>');
          if (m.enable_yarn) badges.push('<span class="badge">YARN</span>');
          if (m.enable_disk_cache) badges.push('<span class="badge">DISK CACHE</span>');
        }
        if (m.task === 'image_generation' || m.image_dtype) {
          if (m.image_dtype) badges.push(`<span class="badge">${escHtml(m.image_dtype)}</span>`);
          if (m.image_steps) badges.push(`<span class="badge">${m.image_steps} steps</span>`);
          if (m.image_size) badges.push(`<span class="badge">${escHtml(m.image_size)}</span>`);
          if (m.image_cpu_offload) badges.push(`<span class="badge">offload: ${escHtml(m.image_cpu_offload)}</span>`);
        }
        const canPrimary = !m.sidecar && !m.primary && (!m.task || m.task === 'chat');
        const subText = m.path || (m.sidecar ? `${m.task || 'sidecar'} managed process` : '');
        return `
          <div class="model-card${m.primary ? ' is-default' : ''}" style="border-left:3px solid ${dev === 'NPU' ? NPU_COLOR : GPU_COLOR};">
            <div class="model-top">
              <div>
                <div class="model-id">
                  <span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${dev === 'NPU' ? NPU_COLOR : GPU_COLOR}"></span>
                  <span>${escHtml(m.id)}</span>
                  ${badges.join('')}
                </div>
                <div class="model-path">${escHtml(subText)}</div>
              </div>
              <div class="model-actions">
                ${canPrimary ? `<button class="btn-sm" onclick="setStartupPrimary(decodeURIComponent('${encodeURIComponent(m.id)}'))" title="Set as primary default model">★ Primary</button>` : ''}
                <button class="btn-sm" onclick="openStartupEditModal(decodeURIComponent('${encodeURIComponent(m.id)}'))" title="Configure startup auto-load parameters">⚙ Configure</button>
                <button class="btn-sm btn-danger" onclick="removeStartupModel(decodeURIComponent('${encodeURIComponent(m.id)}'))" title="Remove from startup auto-load list">✕ Remove</button>
              </div>
            </div>
          </div>
        `;
      }).join('');
    }

    async function setStartupPrimary(id) {
      try {
        const res = await fetch('/admin/settings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ set_primary_startup_model: id })
        });
        const data = await res.json();
        if (!res.ok || data.error) {
          showToast('Failed to set primary default model: ' + (data.error ? data.error.message : res.statusText), true);
          return;
        }
        stateSettings = Object.assign({}, stateSettings || {}, data);
        renderStartupModelCards();
        showToast(`Set "${id}" as startup primary default model`);
      } catch (e) {
        showToast('Error: ' + e.message, true);
      }
    }

    async function removeStartupModel(id) {
      if (!confirm(`Remove "${id}" from startup auto-load list?`)) return;
      try {
        const res = await fetch('/admin/settings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ remove_startup_model: id })
        });
        const data = await res.json();
        if (!res.ok || data.error) {
          showToast('Failed to remove model: ' + (data.error ? data.error.message : res.statusText), true);
          return;
        }
        stateSettings = Object.assign({}, stateSettings || {}, data);
        renderStartupModelCards();
        renderLoadedModels();
        showToast(`Removed "${id}" from startup auto-load list`);
      } catch (e) {
        showToast('Error: ' + e.message, true);
      }
    }

    async function confirmAndRestartServer() {
      const targetPort = (stateSettings && stateSettings.configured_port) || livePort();
      if (!confirm(`Restart MBufo server (:${targetPort}) now to apply startup model changes? Active connections will briefly disconnect.`)) return;
      await triggerServerRestart(targetPort);
    }

    async function savePortSetting(andRestart) {
      const port = parseInt(document.getElementById('set-port').value, 10);
      if (!port || port < 1 || port > 65535) {
        showToast('Invalid port (must be 1-65535)', true);
        return;
      }
      if (andRestart && !confirm(`Save router port :${port} and restart mbufo server now? Active connections will reconnect.`)) {
        return;
      }
      try {
        const res = await fetch('/admin/settings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ port })
        });
        const data = await res.json();
        if (!res.ok || data.error) {
          showToast('Port save failed: ' + (data.error ? data.error.message : res.statusText), true);
          return;
        }
        stateSettings = Object.assign({}, stateSettings || {}, data);
        populateSettingsForms(stateSettings);
        showToast(`Configured port :${port} saved`);
        if (andRestart) {
          await triggerServerRestart(port);
        }
      } catch (e) {
        showToast('Port save error: ' + e.message, true);
      }
    }

    async function triggerServerRestart(targetPort) {
      const stBox = document.getElementById('set-restart-status');
      const newUrl = `${location.protocol}//${location.hostname}:${targetPort}/admin`;
      const healthUrl = `${location.protocol}//${location.hostname}:${targetPort}/health`;
      restartingServer = true;
      stopBackgroundPollers();
      if (stBox) {
        stBox.style.display = 'block';
        stBox.innerHTML = `Restarting mbufo server on port <strong>:${targetPort}</strong>... Waiting for /health... (<a href="${newUrl}" style="color:#60a5fa;">${newUrl}</a>)`;
      }
      try {
        await fetch('/admin/server/restart', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
      } catch (_) {}
      setTimeout(() => {
        let tries = 0;
        const timer = setInterval(async () => {
          tries += 1;
          try {
            await fetch(healthUrl, { mode: 'no-cors', cache: 'no-store' });
            clearInterval(timer);
            showToast(`Server ready on :${targetPort}! Redirecting...`);
            window.location.href = newUrl;
          } catch (_) {
            if (tries >= 60) {
              clearInterval(timer);
              restartingServer = false;
              if (stBox) stBox.innerHTML += '<br/><span style="color:var(--red);">Timed out waiting — click link above manually.</span>';
            }
          }
        }, 1200);
      }, 1500);
    }

    function syncAuthFieldState() {
      const share = document.getElementById('set-api-share-web').checked;
      document.getElementById('set-api-key').disabled = share;
    }

    function generateRandomApiKey() {
      const bytes = new Uint8Array(24);
      if (window.crypto && window.crypto.getRandomValues) {
        window.crypto.getRandomValues(bytes);
      } else {
        for (let i = 0; i < bytes.length; i++) bytes[i] = Math.floor(Math.random() * 256);
      }
      const hex = Array.from(bytes).map(b => b.toString(16).padStart(2, '0')).join('');
      document.getElementById('set-api-share-web').checked = false;
      syncAuthFieldState();
      document.getElementById('set-api-key').value = 'mb-' + hex;
      showToast('Generated new API key — remember to copy & Save Security Settings!');
    }

    async function copyApiKeyInput() {
      const val = document.getElementById('set-api-key').value.trim();
      if (!val) { showToast('Nothing in API Key box to copy', true); return; }
      try { await navigator.clipboard.writeText(val); showToast('Copied API key'); }
      catch (_) { showToast('Copy blocked by browser', true); }
    }

    async function saveAuthSettings() {
      const webEnabled = document.getElementById('set-web-auth-enabled').checked;
      const webPwd = document.getElementById('set-web-password').value;
      const apiEnabled = document.getElementById('set-api-auth-enabled').checked;
      const apiShare = document.getElementById('set-api-share-web').checked;
      const apiKey = document.getElementById('set-api-key').value.trim();

      if (webEnabled && !webPwd && !(stateSettings && stateSettings.web_password_set)) {
        showToast('Enter a Web UI password before enabling Layer 1 Web UI Auth', true);
        return;
      }
      if (apiEnabled && !apiShare && !apiKey && !(stateSettings && (stateSettings.api_key_set || stateSettings.cli_api_key_active))) {
        showToast('Enter/generate an API key (or enable Share Web Password) before enabling Layer 2 API Auth', true);
        return;
      }
      if (apiEnabled && apiShare && !webPwd && !(stateSettings && stateSettings.web_password_set)) {
        showToast('Layer 2 is set to share Web UI password, so please enter a Web UI password above', true);
        return;
      }

      const payload = {
        web_auth_enabled: webEnabled,
        api_auth_enabled: apiEnabled,
        api_auth_share_web_password: apiShare
      };
      if (webPwd) payload.web_password = webPwd;
      if (!apiShare && apiKey) payload.api_key = apiKey;

      try {
        const res = await fetch('/admin/settings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (!res.ok || data.error) {
          showToast('Auth save failed: ' + (data.error ? data.error.message : res.statusText), true);
          return;
        }
        // Keep current operator session signed in seamlessly if password just got set/updated
        if (webEnabled && webPwd) {
          await fetch('/admin/auth/login', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ password: webPwd })
          });
        }
        const s = await loadSettingsSummary();
        if (s) populateSettingsForms(s);
        showToast('Security & Auth settings updated cleanly!');
      } catch (e) {
        showToast('Auth save error: ' + e.message, true);
      }
    }

    async function clearWebPassword() {
      if (!confirm('Clear Web UI password and disable Layer 1 Web UI Auth?')) return;
      const res = await fetch('/admin/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ clear_web_password: true, web_auth_enabled: false })
      });
      if (res.ok) {
        const s = await loadSettingsSummary();
        if (s) populateSettingsForms(s);
        showToast('Cleared Web UI password');
      }
    }

    async function clearApiKeySetting() {
      if (!confirm('Clear dedicated API key? (You can still leave Layer 2 off or share Web UI password.)')) return;
      const res = await fetch('/admin/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ clear_api_key: true, api_auth_enabled: false })
      });
      if (res.ok) {
        const s = await loadSettingsSummary();
        if (s) populateSettingsForms(s);
        showToast('Cleared dedicated API key');
      }
    }

    // --- Disk Cache Tab ---
    async function loadDiskCache(showBanner) {
      try {
        const res = await fetch('/admin/disk-cache', { cache: 'no-store' });
        if (!res.ok) return;
        stateDiskCache = await res.json();
        renderDiskCacheSummary();
        renderDiskCacheTable();
        if (showBanner) showToast(`Disk cache refreshed (${stateDiskCache.checkpoint_count || 0} checkpoints)`);
      } catch (e) {
        showToast('Failed to query disk cache: ' + e.message, true);
      }
    }

    function renderDiskCacheSummary() {
      const c = stateDiskCache || {};
      document.getElementById('cache-summary-dir').textContent = c.directory || '(disabled)';
      document.getElementById('cache-summary-mode').textContent = c.enabled
        ? (c.live ? 'LIVE (DiskCatalog::Retire)' : 'OFFLINE (Direct Manifest Cleanup)')
        : 'DISABLED';
      document.getElementById('cache-summary-counts').textContent =
        `${c.checkpoint_count || 0} total (${c.compatible_count || 0} compat / ${c.incompatible_count || 0} incompat)`;
      document.getElementById('cache-summary-usage').textContent =
        `${fmtBytes(c.managed_bytes || 0)} / ${fmtBytes(c.capacity_bytes || 0)} (priv ${fmtBytes(c.sum_private_bytes || 0)} + chunks ${fmtBytes(c.sum_chunk_referenced_bytes || 0)})`;
      document.getElementById('cache-summary-compat').textContent = c.active_compatibility || '(no active runner loaded)';
      const btnIncompat = document.getElementById('btn-cache-del-incompat');
      if (btnIncompat) {
        btnIncompat.textContent = `🧹 Clean Incompatible (${c.incompatible_count || 0})`;
        btnIncompat.disabled = !(c.incompatible_count > 0);
      }
    }

    function filteredCacheEntries() {
      const entries = (stateDiskCache && stateDiskCache.entries) || [];
      const q = (document.getElementById('cache-search').value || '').toLowerCase().trim();
      return entries.filter(e => {
        if (!q) return true;
        return String(e.checkpoint_id).includes(q) ||
               (e.compatibility_hex || '').toLowerCase().includes(q) ||
               (e.purpose || '').toLowerCase().includes(q) ||
               (e.manifest_file || '').toLowerCase().includes(q);
      });
    }

    function toggleSelectAllCache() {
      const checked = document.getElementById('cache-select-all').checked;
      filteredCacheEntries().forEach(e => {
        if (checked) window._selectedCacheIds.add(String(e.checkpoint_id));
        else window._selectedCacheIds.delete(String(e.checkpoint_id));
      });
      renderDiskCacheTable();
    }

    function toggleCacheRow(idStr, checked) {
      if (checked) window._selectedCacheIds.add(idStr);
      else window._selectedCacheIds.delete(idStr);
    }

    function renderDiskCacheTable() {
      const tbody = document.getElementById('cache-tbody');
      const rows = filteredCacheEntries();
      if (!rows.length) {
        tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;color:var(--muted);padding:18px;">No disk cache checkpoints found.</td></tr>`;
        return;
      }
      tbody.innerHTML = rows.map(e => {
        const idStr = String(e.checkpoint_id);
        const chk = window._selectedCacheIds.has(idStr) ? 'checked' : '';
        const dt = e.mtime_epoch ? new Date(e.mtime_epoch * 1000).toLocaleString() : '--';
        const compatBadge = e.invalid
          ? `<span class="badge badge-red">INVALID</span>`
          : (e.compatible
              ? `<span class="badge badge-green">COMPAT</span>`
              : `<span class="badge badge-amber">INCOMPAT</span>`);
        return `
          <tr>
            <td><input type="checkbox" ${chk} onchange="toggleCacheRow('${idStr}', this.checked)" /></td>
            <td title="lineage ${e.lineage_id} · ${escHtml(e.manifest_file || '')}">#${idStr}</td>
            <td>${compatBadge} ${escHtml(e.purpose || '')} <span style="color:var(--muted);">${escHtml((e.compatibility_hex || '').slice(0, 12))}</span></td>
            <td>${Number(e.token_count || 0).toLocaleString()}</td>
            <td>${e.chunk_count || 0}</td>
            <td>${fmtBytes(e.private_bytes || 0)} / ${fmtBytes(e.manifest_bytes || 0)} / ${fmtBytes(e.chunk_bytes || 0)}</td>
            <td style="color:var(--muted);">${escHtml(dt)}</td>
            <td><button class="btn-sm btn-danger" onclick="deleteCacheIds(['${idStr}'])">🗑 Delete</button></td>
          </tr>
        `;
      }).join('');
    }

    async function doCacheDelete(payload, confirmMsg) {
      if (!confirm(confirmMsg)) return;
      try {
        const res = await fetch('/admin/disk-cache/delete', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (!res.ok || data.error) {
          showToast('Cache delete failed: ' + (data.error ? data.error.message : res.statusText), true);
          return;
        }
        window._selectedCacheIds.clear();
        document.getElementById('cache-select-all').checked = false;
        showToast(`Deleted ${data.deleted} checkpoint(s) (pinned skipped: ${data.skipped_pinned}, busy skipped: ${data.skipped_busy})`);
        await loadDiskCache(false);
      } catch (e) {
        showToast('Cache delete error: ' + e.message, true);
      }
    }

    function deleteCacheIds(idStrings) {
      const ids = idStrings.map(x => Number(x)).filter(n => Number.isFinite(n));
      if (!ids.length) return;
      doCacheDelete({ ids }, `Delete ${ids.length} disk cache checkpoint(s)?`);
    }

    function deleteSelectedCache() {
      const ids = Array.from(window._selectedCacheIds);
      if (!ids.length) { showToast('No checkpoints selected', true); return; }
      deleteCacheIds(ids);
    }

    function deleteIncompatibleCache() {
      doCacheDelete({ delete_incompatible: true }, 'Delete all incompatible disk cache checkpoints?');
    }

    function deleteAllCache() {
      doCacheDelete({ delete_all: true }, 'PURGE ALL disk cache checkpoints? Unpinned checkpoints and unreferenced chunks will be removed.');
    }

    // --- Auth Overlay & Boot ---
    async function submitLogin() {
      const pwd = document.getElementById('auth-login-password').value;
      const errEl = document.getElementById('auth-login-error');
      const btn = document.getElementById('auth-login-btn');
      errEl.style.display = 'none';
      btn.disabled = true;
      try {
        const res = await fetch('/admin/auth/login', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ password: pwd })
        });
        const data = await res.json();
        if (!res.ok || data.error || !data.authenticated) {
          errEl.textContent = (data.error && data.error.message) ? data.error.message : 'Invalid password';
          errEl.style.display = 'block';
          btn.disabled = false;
          return;
        }
        authLocked = false;
        document.getElementById('auth-overlay').classList.remove('open');
        document.body.classList.remove('auth-pending');
        btn.disabled = false;
        startDashboardBoot();
      } catch (e) {
        errEl.textContent = 'Login request error: ' + e.message;
        errEl.style.display = 'block';
        btn.disabled = false;
      }
    }

    function startDashboardBoot() {
      document.body.classList.remove('auth-pending');
      refreshAll();
      if (statusPollTimer) clearInterval(statusPollTimer);
      statusPollTimer = setInterval(fetchStatus, 3000);
    }

    async function checkAuthAndBoot() {
      try {
        const res = await fetch('/admin/auth/status', { cache: 'no-store' });
        if (res.ok) {
          const st = await res.json();
          if (st.web_auth_enabled && !st.authenticated) {
            handleWebAuthRequired('Password authentication is enabled. Enter Web UI password to unlock.');
            return;
          }
        }
      } catch (_) {}
      startDashboardBoot();
    }

    checkAuthAndBoot();
  </script>
</body>
</html>
)MBUFO_UI";

}  // namespace mbufo::server
