# Reusable tools / 可重用工具

只列使用者-facing entry points。`tools/mbufo/**` 是 implementation modules，
不是獨立工具；CI check scripts 與 MCP runtime modules也不納入這份核心清單。

## 五個核心入口

### 1. `tools/ci/verify_golden_loop.py`

全模型 isolated model-card verification 的主要入口。

```bash
python3 tools/ci/verify_golden_loop.py \
  --engines-manifest <manifest.json> \
  --bin build/release/mbufo \
  --out <evidence-dir> \
  --suites text,cache
```

`tools/ci/verify_live_gate.py` 是同一 `mbufo.verify.cli` 的另一個 wrapper，
暫標為 alias，不另算一個核心工具。

### 2. `tools/ci/quality.py`

quality card、ledger、freshness、oracle、mutation 等統一入口。

```bash
python3 tools/ci/quality.py ledger \
  --report <evidence-dir>/<engine>.json \
  --quality docs/models/<model>/QUALITY.md \
  --ledger docs/models/<model>/quality.jsonl
```

`tools/mbufo/quality/*.py` 是 implementation modules。
`tools/ci/release_charts.py` 與 `quality.py release` 都指向 release chart
implementation，暫標為 alias，不另算一個核心工具。

### 3. `tools/bench/model-bench.py`

每個模型的 benchmark 表格與 artifacts 主要入口。

```bash
python3 tools/bench/model-bench.py --model <model> run --target <target>
```

`tools/mbufo/model_bench/*.py` 是 implementation modules。

### 4. `tools/bench/verify_suite.py`

獨立的輕量 correctness suite：numeric、semantic、tools_noop、tool_ladder。
它與 `verify_golden_loop.py` 的用途不同，不是重複入口。

### 5. `tools/ci/contract_audit.py`

靜態 contract／OOP audit 入口。

```bash
python3 tools/ci/contract_audit.py --repo . --check
```

## 不另列為核心工具

- `tools/mbufo/quality/`、`tools/mbufo/verify/`、`tools/mbufo/model_bench/`：implementation modules。
- `tools/ci/check-*.py`：CI checks，不是使用者-facing benchmark/quality entry points。
- `tools/mbufo-mcp/`：MCP runtime modules與 tests。
- `tools/bench/` 的 model-specific A/B scripts、`tools/audio/`、`tools/convert/`、
  `tools/models/`、`tools/qwen27b/`、`tools/ds4/`、`tools/llama_parity/`、
  `tools/h3/`等：專用工具，依模型需求使用。

本次只建立文件與連結，**沒有刪除 alias或現有工具**。

## Evidence gate

The OOP contracts CI runs `tools/ci/check_verification_evidence.py` through
`check-docs.py` for pull requests. The PR template fields are required.

For a newly added engine, `devlab.json` must also declare `manifest`,
`quality`, `ledger`, and a non-empty `suites` list. The manifest must contain
an `engines` list, and the JSONL ledger must contain a `passed` entry matching
the PR raw JSON path, with a SHA-256 and passing results for every required
suite. Changes under `src/models/` or `src/cli/serve/` require real binary,
JSON evidence, verdict, SKIP declaration, and minimal repro/regression evidence.
