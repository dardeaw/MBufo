"""Independent NumPy GGUF tensor/linear reference and logits comparison (G9).

This module never invokes MBufo's C++ loader or kernels.  It provides the
reference side of a logits oracle: decode a GGUF tensor, apply a linear head to
captured hidden states, and compare full distributions.  Architecture-specific
transformer adapters can use the same tensor API; unsupported tensor types or
missing architecture adapters are explicitly inconclusive, not a pass.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import mmap
from pathlib import Path
import struct
import sys
from typing import Any

import numpy as np

from ..gguf import DEQUANT, GGML_TYPE_NAME, parse_gguf, tensor_bytes
from .verdict import FAILED, INCONCLUSIVE, PASSED, exit_code

SCHEMA = "mbufo-reference-oracle/1"


class OracleUnavailable(ValueError):
    """The reference cannot decode this input; no conclusion is available."""


class GGUFReference:
    """Memory-mapped GGUF reader with an independent NumPy decode path."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.info = parse_gguf(self.path)
        self._stream = self.path.open("rb")
        self._data = mmap.mmap(self._stream.fileno(), 0, access=mmap.ACCESS_READ)
        self.tensors = {row["name"]: row for row in self.info["tensors"]}

    def close(self) -> None:
        self._data.close()
        self._stream.close()

    def __enter__(self) -> "GGUFReference":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def raw(self, name: str) -> memoryview:
        if name not in self.tensors:
            raise OracleUnavailable(f"tensor {name!r} is not present")
        row = self.tensors[name]
        size = tensor_bytes(self.info, row)
        if size is None or size <= 0:
            raise OracleUnavailable(f"tensor {name!r} has unsupported type {row.get('type_name')}")
        start = self.info["data_offset"] + int(row["offset"])
        end = start + size
        if start < 0 or end > len(self._data):
            raise ValueError(f"tensor {name!r} extends beyond the GGUF data section")
        return memoryview(self._data)[start:end]

    def tensor(self, name: str) -> np.ndarray:
        row = self.tensors.get(name)
        if row is None:
            raise OracleUnavailable(f"tensor {name!r} is not present")
        if row["type"] not in DEQUANT:
            raise OracleUnavailable(
                f"tensor {name!r} uses unsupported GGML type {row.get('type_name', row['type'])}"
            )
        raw = np.frombuffer(self.raw(name), dtype=np.uint8)
        try:
            values = DEQUANT[row["type"]](raw)
        except (ValueError, IndexError, AssertionError, struct.error) as error:
            raise ValueError(f"cannot decode tensor {name!r}: {error}") from error
        expected = math.prod(int(d) for d in row["shape"])
        if values.size != expected:
            raise ValueError(
                f"tensor {name!r}: decoded {values.size} values, expected {expected} from {row['shape']}"
            )
        return np.asarray(values, dtype=np.float32).reshape(row["shape"])

    def logits(
        self, hidden_states: Any, *, weight: str = "output.weight", bias: str | None = None
    ) -> np.ndarray:
        """Apply ``hidden @ weight.T`` without any MBufo C++ code."""
        weights = self.tensor(weight)
        if weights.ndim != 2:
            raise OracleUnavailable(f"linear weight {weight!r} must be a 2-D matrix")
        hidden = np.asarray(hidden_states, dtype=np.float32)
        if hidden.ndim == 0 or hidden.shape[-1] != weights.shape[1]:
            raise ValueError(
                f"hidden shape {hidden.shape} does not match weight input width {weights.shape[1]}"
            )
        result = np.matmul(hidden, weights.T)
        if bias is not None:
            bias_values = self.tensor(bias)
            if bias_values.ndim != 1 or bias_values.shape[0] != weights.shape[0]:
                raise ValueError(f"bias {bias!r} does not match the output width")
            result = result + bias_values
        return np.asarray(result, dtype=np.float32)


def _softmax(vector: np.ndarray) -> np.ndarray:
    shifted = vector - np.max(vector)
    values = np.exp(shifted)
    return values / values.sum()


def _compare_logit_row(
    old: np.ndarray, new: np.ndarray, *, atol: float, rtol: float, top_k: int
) -> tuple[dict[str, Any], bool]:
    """Compare one vocabulary vector; never mix separate token positions."""
    difference = new - old
    tolerance = atol + rtol * np.abs(old)
    old_prob, new_prob = _softmax(old), _softmax(new)
    kl = float(np.sum(old_prob * (np.log(np.maximum(old_prob, 1e-300)) -
                                   np.log(np.maximum(new_prob, 1e-300)))))
    js = 0.0
    for x, y in zip(old_prob, new_prob):
        total = x + y
        if x:
            js += x * math.log(2 * x / total) / 2
        if y:
            js += y * math.log(2 * y / total) / 2
    k = min(top_k, old.size)
    old_top = set(np.argsort(-old, kind="stable")[:k].tolist())
    new_top = set(np.argsort(-new, kind="stable")[:k].tolist())
    metrics = {
        "max_absolute_error": float(np.max(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference ** 2))),
        "cosine": float(np.dot(old, new) /
                        max(np.linalg.norm(old) * np.linalg.norm(new), 1e-300)),
        "kl_nats": kl,
        "jensen_shannon_nats": js,
        "max_probability_difference": float(np.max(np.abs(old_prob - new_prob))),
        "same_top1": bool(np.argmax(old) == np.argmax(new)),
        "top_k_overlap": len(old_top & new_top),
        "top_k": k,
        "within_tolerance": bool(np.all(np.abs(difference) <= tolerance)),
    }
    return metrics, metrics["within_tolerance"] and metrics["same_top1"]


def compare_logits(
    reference: Any,
    candidate: Any,
    *,
    atol: float = 1e-3,
    rtol: float = 1e-3,
    top_k: int = 8,
) -> dict[str, Any]:
    """Compare logits and distributions independently at every token position.

    The last axis is the vocabulary.  For batched/sequential logits, each row
    is compared separately; a good row cannot hide a bad row.  Shape errors
    and non-finite values are failures.  Empty input is inconclusive.
    """
    if atol < 0 or rtol < 0 or top_k < 1:
        raise ValueError("atol/rtol must be non-negative and top_k must be positive")
    old = np.asarray(reference, dtype=np.float64)
    new = np.asarray(candidate, dtype=np.float64)
    if old.size == 0 or new.size == 0:
        return {"status": INCONCLUSIVE, "passed": False, "reason": "empty logits"}
    if old.shape != new.shape:
        return {"status": FAILED, "passed": False, "reason": f"shape {old.shape} != {new.shape}",
                "reference_shape": list(old.shape), "candidate_shape": list(new.shape)}
    if old.ndim == 0:
        return {"status": FAILED, "passed": False, "reason": "logits need a vocabulary axis"}
    if not np.isfinite(old).all() or not np.isfinite(new).all():
        return {"status": FAILED, "passed": False, "reason": "non-finite logits"}

    old_rows = old.reshape(-1, old.shape[-1])
    new_rows = new.reshape(-1, new.shape[-1])
    rows = []
    failing_rows = []
    for index, (old_row, new_row) in enumerate(zip(old_rows, new_rows)):
        row_metrics, row_passed = _compare_logit_row(
            old_row, new_row, atol=atol, rtol=rtol, top_k=top_k,
        )
        rows.append({"row": index, **row_metrics})
        if not row_passed:
            failing_rows.append(index)

    difference = new_rows - old_rows
    metrics = {
        "max_absolute_error": max(row["max_absolute_error"] for row in rows),
        "rmse": float(np.sqrt(np.mean(difference ** 2))),
        "cosine": float(np.dot(old_rows.ravel(), new_rows.ravel()) /
                        max(np.linalg.norm(old_rows) * np.linalg.norm(new_rows), 1e-300)),
        # Distribution metrics use the worst row, not a flattened softmax over
        # unrelated token positions.  The per-row values remain in ``rows``.
        "kl_nats": max(row["kl_nats"] for row in rows),
        "jensen_shannon_nats": max(row["jensen_shannon_nats"] for row in rows),
        "max_probability_difference": max(row["max_probability_difference"] for row in rows),
        "same_top1": all(row["same_top1"] for row in rows),
        "top_k_overlap": min(row["top_k_overlap"] for row in rows),
        "top_k": min(top_k, old_rows.shape[1]),
        "within_tolerance": all(row["within_tolerance"] for row in rows),
    }
    passed = not failing_rows
    return {
        "status": PASSED if passed else FAILED,
        "passed": passed,
        "atol": atol,
        "rtol": rtol,
        "metrics": metrics,
        "rows": rows,
        "row_count": len(rows),
        "failing_rows": failing_rows,
        "reason": None if passed else "logits/distribution differ beyond the declared oracle limits",
    }


def load_array(path: Path, key: str | None = None) -> np.ndarray:
    """Load JSON, .npy, or raw little-endian float32 captured activations."""
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if path.suffix == ".f32":
        return np.fromfile(path, dtype="<f4")
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and key:
        data = data[key]
    elif isinstance(data, dict):
        for candidate in (key, "logits", "hidden_states", "values"):
            if candidate and candidate in data:
                data = data[candidate]
                break
    return np.asarray(data, dtype=np.float32)


def run_oracle(args: argparse.Namespace) -> dict[str, Any]:
    report: dict[str, Any] = {"schema": SCHEMA, "status": INCONCLUSIVE, "passed": False}
    try:
        hidden = load_array(args.hidden, "hidden_states")
        candidate = load_array(args.candidate, "logits")
        with GGUFReference(args.gguf) as reference:
            expected = reference.logits(hidden, weight=args.tensor, bias=args.bias_tensor)
        report.update(compare_logits(expected, candidate, atol=args.atol, rtol=args.rtol, top_k=args.top_k))
        report["reference"] = {
            "gguf": str(args.gguf), "tensor": args.tensor, "bias": args.bias_tensor,
            "shape": list(expected.shape), "sha256": _file_sha256(args.gguf),
        }
    except OracleUnavailable as error:
        report.update(status=INCONCLUSIVE, reason=str(error))
    except (OSError, ValueError, TypeError, KeyError, AssertionError, json.JSONDecodeError) as error:
        report.update(status=FAILED, reason=f"{type(error).__name__}: {error}")
    report["recorded_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    return report


def _file_sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--tensor", default="output.weight", help="GGUF linear weight tensor")
    parser.add_argument("--bias-tensor", default=None)
    parser.add_argument("--hidden", type=Path, required=True, help="captured hidden states (JSON/.npy/.f32)")
    parser.add_argument("--candidate", type=Path, required=True, help="MBufo logits (JSON/.npy/.f32)")
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True, help="write the oracle JSON report")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_oracle(args)
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.out.with_suffix(args.out.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.out)
    except OSError as error:
        print(f"error: cannot write {args.out}: {error}", file=sys.stderr)
        return 1
    print(f"{report['status']}: {report.get('reason') or 'logits oracle complete'} -> {args.out}")
    return exit_code(report["status"])


if __name__ == "__main__":
    raise SystemExit(main())
