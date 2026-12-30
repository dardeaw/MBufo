## Required verification evidence

- Binary SHA-256: `<64 hexadecimal characters or N/A (docs-only)>`
- Raw JSON evidence path: `<path ending in .json or N/A (docs-only)>`
- Verdict: `passed`, `model-limited` (see docs/TESTING.md) or `N/A (docs-only)`
- Required suites SKIP: `none`, or `suite: reason` entries separated by `;`
- Minimal repro / regression evidence: `<path>` or `N/A (docs-only)`

For new engines and changes under `src/models/` or `src/cli/serve/`, all
fields must contain real evidence; `N/A` is not accepted.
