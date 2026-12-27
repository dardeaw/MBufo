"""Golden-loop driver for MBufo live verification.

Runs every engine from ``tests/contracts/attention_golden.json`` (or an explicit
manifest), starting an isolated server per engine on 127.0.0.1 with a free port
and a process this module owns. Each engine writes one JSON report via
``--out DIR/<engine>.json``.

Safety rules (mirror docs/NEW_ENGINE_GUIDE.md):
  * never touch production port 8741 or the MCP port 8742;
  * only terminate processes started by this module;
  * servers run sequentially, one engine at a time.

Manifest format (optional, overrides auto-discovery)::

    {"engines": [
      {"id": "hy4_flash",
       "model": "/home/dardeaw/models/hy4.1-flash/Hy4.1-flash-Q4_K_M-00001-of-00002.gguf",
       "mmproj": "/home/dardeaw/models/hy4.1-flash/mmproj-Hy4-flash-bf16.gguf",
       "speculative": "off", "vision": "on", "context": 65536}
    ]}
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .checks import ALL_SUITES, run_live_gate
from .client import LiveClient

FORBIDDEN_PORTS = {8741, 8742}
DRAFT_MARKERS = ("dflash", "dfly", "dspark", "mtp", "eagle")
SKIP_MARKERS = ("mmproj", "vocab", "lora", "reranker", "embedding")
SPECULATIVE_FLAGS = {
    "dflash2": "--dflash-model",
    "dspark": "--dspark-model",
    "mtp": "--mtp-model",
}


@dataclass
class EngineSpec:
    id: str
    model: str | None = None
    mmproj: str | None = None
    draft_model: str | None = None
    speculative: str = "off"  # off | mtp | dflash2 | dspark
    vision: str = "auto"  # auto | on | off
    suites: str = "all"
    context: int = 65536
    sessions: int = 4
    kv: str = "q8"
    extra_serve_args: list[str] = field(default_factory=list)
    reason: str | None = None  # skip reason when no model asset is available


def load_golden_engines(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("engines", []) if isinstance(data, dict) else data
    ids = [row["engine"] for row in rows if isinstance(row, dict) and row.get("engine")]
    if not ids:
        raise ValueError(f"no engines found in {path}")
    return ids


def normalize(name: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", name.lower())).strip("_")


def parse_suites(text: str) -> tuple[str, ...]:
    if text.strip().lower() == "all":
        return ALL_SUITES
    chosen = tuple(part.strip() for part in text.split(",") if part.strip())
    unknown = [s for s in chosen if s not in ALL_SUITES]
    if unknown:
        raise ValueError(f"unknown suites {unknown!r}; expected {ALL_SUITES!r}")
    return chosen


def discover_assets(models_dir: Path) -> dict[str, dict[str, str]]:
    """Find GGUF assets below models_dir, grouped by their top-level directory.

    The models dir is often a symlink (~/models -> /mnt/nvme-data/models), so
    resolve it first. Hidden dirs and Hugging Face .cache dirs are pruned.
    """
    root = models_dir.resolve()
    found: dict[str, dict[str, str]] = {}
    if not root.is_dir():
        return found
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != ".cache"]
        base = Path(dirpath)
        for filename in sorted(filenames):
            if not filename.lower().endswith(".gguf"):
                continue
            lower = filename.lower()
            if any(marker in lower for marker in SKIP_MARKERS):
                continue
            path = base / filename
            try:
                rel = path.relative_to(root)
            except ValueError:
                continue
            key = rel.parts[0] if len(rel.parts) > 1 else path.stem
            entry = found.setdefault(key, {})
            if any(marker in lower for marker in DRAFT_MARKERS):
                entry.setdefault("draft_model", str(path))
            else:
                # Sharded models sort 00001 before 00002; use the first shard.
                entry.setdefault("model", str(path))
            if "mmproj" in lower:
                entry["mmproj"] = str(path)
    # mmproj files were skipped above; collect them in a second lightweight pass.
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != ".cache"]
        base = Path(dirpath)
        for filename in sorted(filenames):
            if "mmproj" not in filename.lower() or not filename.lower().endswith(".gguf"):
                continue
            path = base / filename
            try:
                rel = path.relative_to(root)
            except ValueError:
                continue
            key = rel.parts[0] if len(rel.parts) > 1 else path.stem
            found.setdefault(key, {})["mmproj"] = str(path)
    return found


def _apply_manifest_row(spec: EngineSpec, row: dict[str, Any]) -> None:
    for key in ("model", "mmproj", "draft_model", "speculative", "vision", "suites", "kv"):
        if key in row and row[key] is not None:
            setattr(spec, key, row[key])
    if row.get("context") is not None:
        spec.context = int(row["context"])
    if row.get("sessions") is not None:
        spec.sessions = int(row["sessions"])
    if row.get("extra_serve_args") is not None:
        spec.extra_serve_args = [str(arg) for arg in row["extra_serve_args"]]
    if row.get("reason"):
        spec.reason = str(row["reason"])


def specs_from_sources(
    golden_path: Path, manifest_path: Path | None, models_dir: Path
) -> list[EngineSpec]:
    ids = load_golden_engines(golden_path) if golden_path.is_file() else []
    manifest_rows: dict[str, dict[str, Any]] = {}
    if manifest_path is not None:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = data.get("engines", []) if isinstance(data, dict) else data
        for row in rows:
            if not isinstance(row, dict):
                continue
            engine_id = row.get("id") or row.get("engine")
            if engine_id:
                manifest_rows[str(engine_id)] = row
    discovered = discover_assets(models_dir)
    discovered_by_normalized = {normalize(key): value for key, value in discovered.items()}

    ordered_ids = list(ids)
    for engine_id in manifest_rows:
        if engine_id not in ordered_ids:
            ordered_ids.append(engine_id)
    if not ordered_ids:
        # No golden file and no manifest: fall back to discovered directories.
        ordered_ids = list(discovered)

    specs: list[EngineSpec] = []
    for engine_id in ordered_ids:
        spec = EngineSpec(id=engine_id)
        row = manifest_rows.get(engine_id)
        if row is not None:
            _apply_manifest_row(spec, row)
        else:
            assets = discovered_by_normalized.get(normalize(engine_id))
            if assets:
                spec.model = assets.get("model")
                spec.mmproj = assets.get("mmproj")
                spec.draft_model = assets.get("draft_model")
                draft = (spec.draft_model or "").lower()
                if "dflash" in draft or "dfly" in draft:
                    spec.speculative = "dflash2"
                elif "mtp" in draft:
                    spec.speculative = "mtp"
        if not spec.model and not spec.reason:
            spec.reason = "no model asset (provide --engines-manifest or install weights)"
        specs.append(spec)
    return specs


def free_port() -> int:
    while True:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        if port not in FORBIDDEN_PORTS:
            return port


def serve_command(spec: EngineSpec, binary: Path, port: int) -> list[str]:
    if not spec.model:
        raise ValueError(f"engine {spec.id} has no model asset")
    cmd = [
        str(binary), "serve", "--host", "127.0.0.1", "--port", str(port),
        "--sessions", str(spec.sessions), "llm", "-m", spec.model, "-c", str(spec.context),
        "--think", "off", "--kv-quant", spec.kv,
    ]
    if spec.mmproj:
        cmd += ["--mmproj", spec.mmproj]
    if spec.speculative != "off":
        if spec.speculative not in SPECULATIVE_FLAGS:
            raise ValueError(f"unknown speculative mode {spec.speculative!r}")
        if not spec.draft_model:
            raise ValueError(f"engine {spec.id}: speculative={spec.speculative} needs draft_model")
        cmd += ["--speculative", spec.speculative, SPECULATIVE_FLAGS[spec.speculative], spec.draft_model]
    cmd += list(spec.extra_serve_args)
    return cmd


def _http_json(url: str, timeout: float = 5) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode())


def wait_ready(base_url: str, proc: subprocess.Popen[bytes], timeout_s: float) -> str:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        for path in ("/ready", "/health"):
            try:
                with urllib.request.urlopen(base_url + path, timeout=2):
                    pass
                models = _http_json(base_url + "/v1/models")
                data = models.get("data", [])
                if data and data[0].get("id"):
                    return str(data[0]["id"])
            except Exception:
                pass
        time.sleep(1)
    raise TimeoutError(f"server at {base_url} did not become ready within {timeout_s}s")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _stop_own_process(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def run_engine(
    spec: EngineSpec,
    *,
    binary: Path,
    out_dir: Path,
    suites: tuple[str, ...],
    expect_vision: str,
    max_tokens: int,
    cache_words: int,
    max_recompute_ratio: float,
    request_timeout: int,
    startup_timeout: float,
    min_device_free_mib: int | None,
    max_rss_mib: int | None,
) -> str:
    target = out_dir / f"{spec.id}.json"
    payload: dict[str, Any] = {"schema": "mbufo-verify-golden-loop/1", "engine": spec.id}
    if not spec.model:
        payload.update(
            status="skipped", verdict="inconclusive", passed=False,
            reason=spec.reason or "no model asset",
        )
        write_json(target, payload)
        print(f"{spec.id}: SKIPPED ({payload['reason']})", flush=True)
        return "skipped"

    port = free_port()
    url = f"http://127.0.0.1:{port}"
    try:
        command = serve_command(spec, binary, port)
    except ValueError as exc:
        payload.update(status="error", verdict="failed", passed=False, error=str(exc))
        write_json(target, payload)
        print(f"{spec.id}: ERROR ({exc})", flush=True)
        return "error"
    log_path = out_dir / f"{spec.id}.server.log"
    payload.update(command=command, url=url, log=str(log_path))
    env = os.environ.copy()
    env.setdefault("LD_LIBRARY_PATH", "/opt/rocm/lib")
    env.setdefault("MBUFO_KV_WMMA", "1")
    env.setdefault("MBUFO_KV_I8", "2")
    proc: subprocess.Popen[bytes] | None = None
    try:
        with log_path.open("w") as log:
            proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        model_id = wait_ready(url, proc, startup_timeout)
        payload["model"] = model_id
        client = LiveClient(url, timeout=request_timeout)
        report = run_live_gate(
            client=client,
            model=model_id,
            suites=suites,
            expect_speculative=spec.speculative,
            expect_vision=spec.vision if spec.vision != "auto" else expect_vision,
            max_tokens=max_tokens,
            cache_words=cache_words,
            max_recompute_ratio=max_recompute_ratio,
            server_log=log_path,
            min_device_free_mib=min_device_free_mib,
            max_rss_mib=max_rss_mib,
        )
        payload["report"] = report.to_dict()
        payload["passed"] = report.passed
        payload["status"] = report.status
        payload["verdict"] = report.status
    except Exception as exc:  # keep looping: every engine still gets its JSON
        payload.update(status="error", verdict="failed", passed=False,
                       error=f"{type(exc).__name__}: {exc}")
    finally:
        _stop_own_process(proc)
    write_json(target, payload)
    print(f"{spec.id}: {payload['status'].upper()} -> {target}", flush=True)
    return str(payload["status"])


def run_from_args(args: Any) -> int:
    root = Path(__file__).resolve().parents[3]
    binary = args.bin or (root / "build" / "release" / "mbufo")
    golden = args.golden or (root / "tests" / "contracts" / "attention_golden.json")
    models_dir = args.models_dir or (Path.home() / "models")
    try:
        specs = specs_from_sources(golden, args.engines_manifest, models_dir)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.only:
        wanted = set(args.only)
        specs = [spec for spec in specs if spec.id in wanted]
        missing = wanted - {spec.id for spec in specs}
        if missing:
            print(f"error: unknown engines in --only: {sorted(missing)}", file=sys.stderr)
            return 2
    if not specs:
        print("error: no engines selected", file=sys.stderr)
        return 2

    if args.dry_run:
        for spec in specs:
            if not spec.model:
                print(f"[dry-run] {spec.id}: SKIPPED ({spec.reason})")
                continue
            try:
                command = serve_command(spec, binary, 0)
                print(f"[dry-run] {spec.id}: {' '.join(command)}")
            except ValueError as exc:
                print(f"[dry-run] {spec.id}: ERROR ({exc})")
        return 0

    if args.out is None:
        print("error: --golden-loop needs --out DIR (one JSON per engine)", file=sys.stderr)
        return 2
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.overwrite:
        existing = [spec.id for spec in specs if (out_dir / f"{spec.id}.json").exists()]
        if existing:
            print(
                f"error: refusing to overwrite existing reports: {existing}; "
                "choose a new --out DIR or pass --overwrite",
                file=sys.stderr,
            )
            return 2

    suites = parse_suites(args.suites)
    statuses: list[str] = []
    for spec in specs:
        try:
            status = run_engine(
                spec,
                binary=binary,
                out_dir=out_dir,
                suites=parse_suites(spec.suites),
                expect_vision=args.expect_vision,
                max_tokens=args.max_tokens,
                cache_words=args.cache_words,
                max_recompute_ratio=args.max_recompute_ratio,
                request_timeout=args.timeout,
                startup_timeout=args.startup_timeout,
                min_device_free_mib=args.min_device_free_mib,
                max_rss_mib=args.max_rss_mib,
            )
            statuses.append(status)
            if args.quality is not None or args.ledger is not None:
                from mbufo.quality.ledger import append_report
                target = out_dir / f"{spec.id}.json"
                append_report(
                    json.loads(target.read_text(encoding="utf-8")),
                    quality=args.quality, ledger=args.ledger, evidence=target,
                    model=spec.id,
                )
        except Exception as exc:  # defensive: never leave a server running
            print(f"{spec.id}: ERROR ({type(exc).__name__}: {exc})", file=sys.stderr)
            target = out_dir / f"{spec.id}.json"
            if not target.exists():
                write_json(target, {
                    "schema": "mbufo-verify-golden-loop/1", "engine": spec.id,
                    "status": "error", "verdict": "failed", "passed": False,
                    "error": f"{type(exc).__name__}: {exc}",
                })
            statuses.append("error")
    failed = [status for status in statuses if status in ("failed", "error")]
    inconclusive = [status for status in statuses if status in ("inconclusive", "skipped")]
    print(
        f"golden-loop done: {len(statuses)} engines, {len(failed)} failed/error, "
        f"{len(inconclusive)} inconclusive/skipped, reports in {out_dir}",
        flush=True,
    )
    if failed:
        return 1
    if inconclusive:
        return 2
    return 0
