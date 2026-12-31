# Releasing

MBufo uses squash merges and Conventional Commit pull request titles to keep
`main` machine-readable. A pull request may contain arbitrary work-in-progress
commits; its title becomes the single commit retained on `main`.

## Pull request titles

Titles have this form:

```text
<type>[(optional-scope)][!]: <description>
```

The accepted types are:

| Type | Purpose | Release effect |
| --- | --- | --- |
| `fix` | Correct user-visible behavior | Patch |
| `perf` | Improve user-visible performance | Patch |
| `feat` | Add backward-compatible functionality | Minor |
| `docs` | Change documentation only | None |
| `test` | Change tests only | None |
| `build` | Change the build system or dependencies | None by default |
| `ci` | Change automation only | None |
| `chore` | Repository maintenance | None |
| `refactor` | Restructure code without changing behavior | None |
| `style` | Change formatting without changing behavior | None |
| `revert` | Revert an earlier change | Determined from the reverted change |

Use a short, lowercase scope when it adds useful ownership context. Examples:

```text
fix(cache): preserve image prefixes after cancellation
perf(qwen): make prompt tokenization linear
feat(server): support constrained JSON output
docs: explain the release policy
feat(server)!: remove the legacy completion endpoint
```

Breaking changes must include `!` before the colon. Do not rely only on a pull
request body footer: the title is the canonical release signal retained by a
single-line squash merge.

## Version policy

Release versions follow Semantic Versioning. The compatibility surface is the
documented command-line interface, HTTP API and public Nix flake outputs. A
change is breaking when an existing documented use must be changed to keep
working.

Before `1.0.0`, MBufo uses this policy:

- `fix` and `perf` changes increment the patch version.
- `feat` changes increment the minor version.
- breaking changes increment the minor version.
- `1.0.0` is an explicit stability decision and is never selected implicitly.

After `1.0.0`, breaking changes increment the major version. A release uses the
largest required increment among all changes since the previous release.
Ordinary pull requests do not bump the version; release automation owns version
and changelog updates.

Git tags use `vX.Y.Z`. A released version is immutable. Development builds keep
their exact Git revision so diagnostics can identify the source independently
of the release version.

## Release flow

`version.txt` is the canonical release version. A daily GitHub workflow reads
the Conventional Commit history after the latest release and opens or updates
one release pull request. That pull request updates `version.txt`,
`CHANGELOG.md` and the release manifest. It receives the same CI as any other
change, plus the complete Devlab functional suite on Strix Halo (other pull
requests run its smaller PR tier). The workflow waits up to 160 minutes for the
pull request title, the repository checks and `devlab/functional`. If any of
them fails, errors or is still pending, it leaves the pull request open without
publishing a release and comments on it to notify the maintainers.

After the checks pass, the workflow squash-merges the release pull request and
immediately creates the immutable tag and GitHub Release. A manually dispatched
run follows the same process and is available for recovery. Do not edit the
version, changelog or release manifest in an ordinary feature or fix pull
request.

Nix keeps release identity and source identity separate. The default package is
a development build and reports `mbufo version development (<revision>)`.
Official artifacts build the `release` package from a `vX.Y.Z` tag and report
`mbufo version X.Y.Z (<revision>)`. Both package outputs retain the exact flake
revision; only the explicitly selected release output reads the semantic version
from `version.txt`.

After Release Please creates a GitHub Release, the same workflow sends its exact
`vX.Y.Z` tag to the Toolboxes repository. Toolboxes builds the release package
from that tag and publishes OCI images tagged `X.Y.Z`, `X.Y` and `latest`.
Rolling Toolboxes images remain separate: they follow MBufo `main` and use `edge`
and `sha-<revision>` tags.

### Fork Windows release zip (manual)

Windows artifacts are built by hand (no CI job covers Windows). From a
`vX.Y.Z` tag checkout, configure the `windows-npu` preset with
`-DMBUFO_RELEASE_VERSION=mbufo-vX.Y.Z` (without it `--version` reports
`development`), build `mbufo`, and zip `mbufo.exe` with its staged DLLs
(`hrx.dll`, `libopenblas.dll`, MinGW runtime) plus `docs/WINDOWS_NPU_PORT.md`
as `WINDOWS.md`. Attach the zip to the GitHub release for the tag.

For the GPU zip, use the `windows-hip` preset with all four GPUs in
`MBUFO_HIP_ARCH`. Beside `mbufo.exe` it also needs, from the TheRock dist of
each GPU, `rocblas/library/<gfx>`, `hipblaslt/library/<gfx>` and
`.kpack/{blas,solver}_lib_<gfx>.kpack`. Link `libomp.dll` from an open-source
LLVM build: Microsoft's `libomp140.x86_64.dll` may not be redistributed. Test
the unpacked zip with only the Windows directories on `PATH`.

## Model launch

The one-time procedure for taking any model from a checkout to a served,
verified model. Per-model specifics (exact commands, numbers, caveats)
live in the model's own card under `docs/models/<model>/`. Test commands
are in [TESTING.md](TESTING.md); startup/admin operations in
[RECOMMENDED_CONFIG_AND_SETUP.md](RECOMMENDED_CONFIG_AND_SETUP.md). Skip items only when the model
class genuinely lacks them.

### 1. Weights and derived files

- [ ] Download the official weights to the models root (`/mnt/nvme-data/...`).
      Nothing weight-sized enters git.
- [ ] Verify every file the loader opens is present. Some checkouts ship
      incomplete ancillary files — generate derived files only from the
      downloaded artifacts themselves (e.g. tokenizer `vocab.json` /
      `merges.txt` / `added_tokens_decoder` exported from `tokenizer.json`
      when the loader requires them but upstream omits them). Record any
      derivation in the model card.
- [ ] For generated bundles (graph exports, packed shards, sidecar
      artifacts): record the exact generation command/script in the model
      card, including the input checkpoint revision.

### 2. Build

- [ ] Build the variant the backend needs (`nix build` for production; a
      preset build for development). NPU backends require
      `MBUFO_ENABLE_NPU=ON`; HIP backends require the release preset.
- [ ] Confirm the binary fails fast on a wrong-backend invocation (e.g.
      `--backend npu` on a non-NPU build must refuse, not silently fall
      back) before declaring the build good.

### 3. Registration

- [ ] Backend registration in code: model spec / sidecar card / engine
      dispatch, with the served model id, display name, task, and defaults
      (quantization, steps, warmup) as constants near the registration.
- [ ] Catalog rows in `MODEL_CATALOG.md` **and both localized editions**
      (`MODEL_CATALOG.zh-Hant.md`, `MODEL_CATALOG.zh-CN.md`) — the three
      must carry the same model set. Add the quantization-format row when
      the engine accepts formats no other listed engine does.
- [ ] Index row in `docs/models/README.md`.
- [ ] Production auto-start (`startup_models` in the operator-owned
      `server_config.json`) is a separate, deliberate step: admin
      discoverability never requires it, and it is changed only on the
      operator's instruction. Mirror an existing entry of the same task
      class when asked.

### 4. Smoke verification — before declaring launch

All of these, on an isolated port with the production service untouched:

- [ ] `/health` → 200; `/v1/models` lists the served id.
- [ ] Every public route the model exposes answers once: sync generation,
      the jobs API (submit → poll → content → delete), and any
      model-specific route (vision, audio, embeddings, rerank).
- [ ] Output correctness against an independent oracle where one exists:
      greedy token agreement, layerwise cosine, image PSNR/cosine, or a
      same-seed byte-identical check (HTTP vs CLI). State the metric and
      threshold in the model card; "it returned 200" is not a pass.
- [ ] Negative paths spot-checked: unknown model id (404), malformed
      payload (400), delete/cancel semantics.
- [ ] Existing suites still green (see [TESTING.md](TESTING.md)).
- [ ] Production untouched: `8741/health` OK before and after; no leaked
      test servers (all test PIDs terminated).

Record the smoke results (metric, threshold) in the model card's verification section.

### 5. Docs and cleanup

- [ ] `docs/models/<model>/README.md` — card (acquisition, modes, usage).
- [ ] `BENCHMARKS.md` / `QUALITY.md` where measurements exist; mark missing cells as TODO explicitly.
- [ ] Remove all diagnostics before committing: no `*_DUMP` env hooks, no
      probe tests, no debug prints (grep the diff for them); delete test
      servers, temp outputs, and probe binaries before the final check.

### 6. Known gaps — accepted, written down

List every accepted gap in the model card before launch (unmeasured
timings, missing parity gates, unsupported modes). A gap that is written
down is a decision; a gap that is discovered later is a bug.

Timings follow `AGENTS.md`: mandatory per request/phase at 5% and 3 ms
tolerance, never averaged across requests. One commit per launch item;
stage only task-owned paths.

### Worked reference: MOSS-Image-SFT

The first model launched through this procedure. Its model-specific
notes:

- Weights: `OpenMOSS-Team/MOSS-Image-SFT` (~27 GB) to the models root.
  The loader requires three tokenizer files upstream omits
  (`vocab.json`, `merges.txt`, `added_tokens_decoder` inside
  `tokenizer_config.json`); generate them from `tokenizer/tokenizer.json`
  (`model.vocab`, `model.merges` with the `#version: 0.2` header,
  `added_tokens`).
- Build: NPU backend — `MBUFO_ENABLE_NPU=ON`; run with
  `mbufo serve image --model <dir> --backend npu
  --served-model-name MOSS-Image-SFT`. A non-NPU build fails fast with
  "this build has no NPU support".
- Registration: sidecar card `moss-image-sft-npu` (port 8790, task
  `image_generation`) in `npu_sidecar_proxy.cpp`.
  Auto-start via a `startup_models` entry (mirror `z-image-turbo-npu`)
  is operator-owned and deliberately not applied.
- Known gaps: no PSNR/cos E2E parity gate vs the python
  pipeline yet (layerwise parity is the gate); Q4 parity is visual only;
  image editing unsupported on this backend.
