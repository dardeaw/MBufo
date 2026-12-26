# AGENTS.md

## Platform and build

Production targets Linux x86-64 AMD Strix Halo (`gfx1151`) only. CMake owns
compiler flags, dependencies and installation; Nix supplies the pinned toolchain.
Linux source-build prerequisites are in [README.md](README.md#build-from-source).

```sh
nix build                              # production package, no tests/tools
./result/bin/mbufo diagnose
nix build .#checks.x86_64-linux.pr      # bounded hosted CPU/repository checks
nix develop                            # GPU development and reference tools

# Same production build without Nix, with the documented dependencies installed
cmake --preset release
cmake --build --preset release --parallel 4
```

Stage only task-owned paths before Nix builds; flakes include tracked files.
Measure performance with `result/bin/mbufo` or `build/release/mbufo`. Preserve
compiler/dependency versions when comparing results.

## Focused tests

Formatting and Python repository checks may run on the editing host; they do
not need the remote GPU. Before committing C++ changes, run the shared CI check:

```sh
nix shell --inputs-from . nixpkgs#clang-tools -c python3 tools/ci/check-format.py
# Add --fix to apply formatting, then rerun the check.
```

Run the smallest check covering the change. `gpu-test` is RelWithDebInfo with
assertions enabled. Build only the affected target during iteration:

```sh
nix develop -c cmake --preset gpu-test
nix develop -c cmake --build --preset gpu-test --target <test-target>
nix develop -c ctest --preset gpu-full -R '^<test-name>$' --output-on-failure
```

The same CMake/CTest commands work outside Nix. `cmake --build --preset pr`
runs the hosted contract suite after configuring `cpu-test`. Full CPU checks,
sanitisers, GPU/operator/model checks and H3 quality tools remain available
locally; see [docs/TESTING.md](docs/TESTING.md). Do not run full model sweeps,
video generation or duplicate suites for routine edits. A missing-model skip
is not a quality pass. Broaden checks when shared behavior changes or failures
expose risk.

Text API functional/regression tests live in [tests/functional/](tests/functional/README.md).
Select suites explicitly. Model-specific changes need the affected model/modes;
use all four profiles only for shared behavior changes. Run correctness on the
candidate; use main for matched affected timing controls and suspected regressions,
not a duplicate full correctness run. Reuse baseline evidence only when revision,
toolchain, harness, model, settings and cache history match. Include `long-context`
and `cache` for continuation changes; verify loaded mode and actual drafts.
Correctness and expected prefill/cache work are strict; timings are
mandatory per request/phase at 5% and 3 ms, never averaged across requests.
Run once, investigate flags, then alternate main/PR only for affected histories;
use unchanged-main controls when needed and retain every result. Fix confirmed
regressions before publishing. Noisy evidence stays visibly inconclusive and
unqualified; do not widen margins or stop at reporting failures. Use the code
diff to select affected metrics; unrelated timing variance does not justify
another full matrix.
For reported coding-agent loops, also replay the affected workflow with
`tests/functional/pi_agent.py`; retain its sessions and inspect actual tool results.
Retain numerical quality tests and the standard speed benchmark. Keep these
tests in `tests/functional/`, outside hosted model CI; avoid full sweeps.

For any serving, model, speculative, tool, vision, or cache change, run the
bundled live gate ([tools/ci/verify_live_gate.py](tools/ci/verify_live_gate.py),
backed by `tools/mbufo/verify/`) against an isolated test server on
`127.0.0.1:<port>` (never production `8741`) before reporting the change ready:

```sh
python3 tools/ci/verify_live_gate.py \
  --url http://127.0.0.1:<port> \
  --expect-speculative <off|mtp|dflash2|dspark> \
  --expect-vision <on|off>
```

A live pass requires all five gates together—an HTTP 200 or single prompt reply
is never sufficient:
- **Speculative mode**: `draft_tokens > 0` when speculative decoding is active
  (`0` when `off`).
- **Clean output**: no leaked control tags, `U+FFFD`, private-use/garbage tokens,
  or garbled refusals in `content` or `reasoning_content` across greedy/sampled
  buffered and streamed responses.
- **Tools**: `tool_choice: "none"` suppression, valid streamed `tool_calls` JSON
  (greedy and sampled), and multi-turn `tool` result round-trip.
- **Prompt cache**: non-zero `cached_tokens` on repeated/extended prefixes and
  multi-turn tool loops with matching greedy answers and no `reservation_mismatch`.
- **Vision**: image color verification for multimodal models, or clean 4xx
  rejection for text-only models.

Pair this live gate with `tools/bench/verify_suite.py` (`--validate-prefill`
numeric cosine check and `tool_ladder`) and [docs/NEW_ENGINE_GUIDE.md](docs/NEW_ENGINE_GUIDE.md#5-verification)
for engine launches.

## Profiling and kernels

Apply [.agents/skills/optimize-kernel/SKILL.md](.agents/skills/optimize-kernel/SKILL.md).
Use `tools/bench/build.sh` for standalone HIP experiments,
`tools/bench/gfx1151_peak.hip` for measured hardware ceilings,
`tools/prof/prof.py` for pipeline/wall-time profiles, and
`tools/prof/isa_mix.py` for instruction analysis. Production paths must retain
quality; successful optimizations become the default, without extra switches.

NPU engines also run on Windows, on smaller machines. Before adding or changing
one, on Linux too, read the
[NPU engine checklist](docs/WINDOWS_NPU_PORT.md#npu-engine-checklist-for-new-models):

- Slice staging buffers from one allocation (`AllocSliced`). Windows accepts at
  most 6 buffer objects per submission, and slices of one object count once.
- Guard AVX-512 code with `defined(__GNUC__) || defined(__clang__)`; Windows
  clang does not define `__GNUC__`, so the scalar fallback runs silently.
- Vectorize and thread element-wise host work, and reuse scratch buffers across
  blocks and steps.
- Check which attention kernel length a new head count or token count gets.
- Do not keep the text encoder and the DiT resident without checking memory.
- Clear stale rows of a device-side KV cache; the kernel still reads the rest of
  the current 16-row block. Test by sending the same seeded request twice.

## Documentation

- Markdown files describe the current state only: the latest numbers and how to use the
  feature. No old figures, before/after comparisons, measurement dates, version or commit
  history, abandoned experiments or implementation stories.
- History goes to `CHANGELOG.md` and nowhere else.
- When a number changes, replace it; do not add a second table or a dated section.
- No personal information in any file: no names, accounts, e-mail addresses, host names,
  private IP addresses, passwords or home-directory paths. Use placeholders such as
  `<models-dir>` and `127.0.0.1`. Scan the diff before every push.

## Development

- Keep model code, tests, tools and numerical contracts with their model.
- Use the shared Qwen control-token constants for framing; see
  [src/models/qwen/AGENTS.md](src/models/qwen/AGENTS.md). Inspect their definitions
  when reviewing or changing behavior, and keep reference fixtures independent.
- Use one canonical long option and backend name per behavior; avoid aliases.
- Use `gh` for GitHub operations after checking `gh auth status`.
- Follow Conventional Commits with a single-line message. Title pull requests
  according to [the release policy](docs/RELEASING.md); squash merging retains
  that title on `main`. Mark breaking changes with `!` in the title, and leave
  version and changelog updates to the release workflow.
- Prefer `jj` when available (`jj version`); otherwise use Git.
- Follow the user's remote workflow and preserve unrelated work.
