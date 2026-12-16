#!/usr/bin/env python3
"""Build an expert-cache seed (MODEL.gguf.expert-histogram) for DS41 streaming.

Two input kinds are accepted and may be mixed:
  * oracle routes.npz files: arrays [40, tokens, 6] of routed expert ids;
  * DS41_EXPERT_TRACE binary traces (DS41_EXPERT_TRACE=path runs): the actual
    routes of every Prepare ('P' records). Counts are performance hints only;
    they never change routing or numerical results.

Output format DS41_EXPERT_HISTOGRAM_V1 must stay exactly as the parser in
src/models/deepseek41flash/runtime/expert_store.cpp expects: first line the
magic, then "<layer> <expert> <count>" rows, most counted first, one row per
(layer, expert) pair, counts > 0. The engine falls back to its built-in
ranking when the file is missing or malformed.
"""
import argparse
import struct
from pathlib import Path

import numpy as np

# Trace format (src/core/hip/expert_stream/store.cpp, version 2):
#   magic "GUFOXTRC" (8 bytes) + u32 version, then records:
#   'S' snapshot: u32 n_layer, n_expert, top_k, n_pieces; u64 read_margin;
#       u64 tick; u64 cache_limit; u64 cache_bytes; u64 available;
#       u64 chunk_bytes; f64 use_half_life; u32 use_cap; f64 max_class;
#       u32 clock_rows; f64 seed_uses; u32 recent_rows; u32 sweep_tokens;
#       u32 n_classes + u64[n_classes]; per layer: u32 class, u64 clock,
#       u64[n_pieces] source bytes; u32 n_slots + 3*u32 per slot; then per
#       (layer, expert): f64 uses + u64 last. A run may carry several 'S'
#       records (one per trace session); each redefines the layout.
#   'P' prepare: u64 start, u64 routes_at, u64 end, u32 layer, u32 n_tokens,
#       u64 read_wait, u64 demand, u64 adopted, i32[n_tokens*top_k] routes,
#       u8[n_tokens*top_k] hit flags.
#   'Q' prediction: u32 layer, u32 lead, u32 n_tokens, u32 k,
#       i32[n_tokens*k] ids. Predictions are not counted (they may never be
#       routed); only 'P' records reflect actual expert use.


def count_trace(path: Path, counts: np.ndarray, experts_per_layer: int) -> None:
    data = path.read_bytes()
    magic = b"GUFOXTRC"
    if data[:8] != magic:
        raise ValueError(f"{path}: not a DS41 expert trace (bad magic)")
    (version,) = struct.unpack_from("<I", data, 8)
    if version != 2:
        raise ValueError(f"{path}: unsupported trace version {version}")
    pos = 12
    n_layer = n_expert = top_k = n_pieces = 0
    end = len(data)

    def take(fmt):
        nonlocal pos
        size = struct.calcsize(fmt)
        if pos + size > end:
            raise ValueError(f"{path}: truncated trace at offset {pos}")
        values = struct.unpack_from(fmt, data, pos)
        pos += size
        return values

    while pos < end:
        kind = chr(data[pos])
        pos += 1
        if kind == "S":
            (n_layer, n_expert, top_k, n_pieces) = take("<IIII")
            take("<QQQQQ")  # read_margin, tick, cache_limit, cache_bytes, available
            take("<Q")      # chunk_bytes
            take("<dI")     # use_half_life, use_cap
            take("<d")      # max_class
            take("<I")      # clock_rows
            take("<d")      # seed_uses
            take("<II")     # recent_rows, sweep_tokens
            (n_classes,) = take("<I")
            pos += 8 * n_classes
            for _ in range(n_layer):
                take("<IQ")
                pos += 8 * n_pieces
            (n_slots,) = take("<I")
            pos += 12 * n_slots
            pos += (8 + 8) * n_layer * n_expert  # per entry: f64 uses + u64 last
            if pos > end:
                raise ValueError(f"{path}: truncated trace snapshot")
            if n_expert != experts_per_layer:
                raise ValueError(
                    f"{path}: trace has {n_expert} experts/layer, expected {experts_per_layer}")
        elif kind == "P":
            (_, _, _, layer, n_tokens, _, _, _) = take("<QQQIIQQQ")
            n_routes = n_tokens * top_k
            routes = np.frombuffer(data, dtype="<i4", count=n_routes, offset=pos)
            pos += 4 * n_routes + n_routes  # routes + hit flags
            if pos > end:
                raise ValueError(f"{path}: truncated trace prepare record")
            if layer >= counts.shape[0]:
                raise ValueError(f"{path}: prepare layer {layer} out of range")
            valid = routes[(routes >= 0) & (routes < experts_per_layer)]
            if valid.size:
                counts[layer] += np.bincount(
                    valid.astype(np.int64),
                    minlength=experts_per_layer).astype(np.uint64)
        elif kind == "Q":
            (_, _, n_tokens, k) = take("<IIII")
            pos += 4 * n_tokens * k
            if pos > end:
                raise ValueError(f"{path}: truncated trace prediction record")
        else:
            raise ValueError(f"{path}: unknown trace record {kind!r} at offset {pos - 1}")


def count_routes(path: Path, counts: np.ndarray, experts_per_layer: int) -> None:
    with np.load(path, allow_pickle=False) as archive:
        for name in archive.files:
            routes = archive[name]
            if routes.ndim != 3 or routes.shape[0] != 40 or routes.shape[2] != 6:
                raise ValueError(f"{path}:{name} is not [40, tokens, 6]")
            if not np.issubdtype(routes.dtype, np.integer) or np.any(routes < 0) \
                    or np.any(routes >= experts_per_layer):
                raise ValueError(f"{path}:{name} has invalid expert IDs")
            for layer in range(40):
                counts[layer] += np.bincount(
                    routes[layer].ravel().astype(np.int64),
                    minlength=experts_per_layer).astype(np.uint64)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True,
                        help="First backbone GGUF shard")
    parser.add_argument("--experts", type=int, default=384,
                        help="Routed experts per layer (default 384, the DS41 build)")
    parser.add_argument("inputs", type=Path, nargs="+",
                        help="Oracle routes.npz files and/or DS41_EXPERT_TRACE files")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite an existing .expert-histogram")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error("the first backbone shard does not exist")
    counts = np.zeros((40, args.experts), dtype=np.uint64)
    for path in args.inputs:
        if path.suffix == ".npz":
            count_routes(path, counts, args.experts)
        else:
            count_trace(path, counts, args.experts)
    output = Path(str(args.model) + ".expert-histogram")
    mode = "w" if args.force else "x"
    with output.open(mode, encoding="ascii") as out:
        out.write("DS41_EXPERT_HISTOGRAM_V1\n")
        for layer in range(40):
            for expert in np.argsort(-counts[layer].astype(np.int64), kind="stable"):
                if counts[layer, expert]:
                    out.write(f"{layer} {expert} {counts[layer, expert]}\n")
    print(f"wrote {output}: {int(counts.sum())} routed uses")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
