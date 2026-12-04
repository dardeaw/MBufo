"""IRON design for a running top-K over a bf16 vector: one core, tiles of `tile_size`, int32[2K+4] state out."""
from ml_dtypes import bfloat16
import numpy as np

from aie.iron import ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.helpers.taplib.tap import TensorAccessPattern
from aie.iron.controlflow import range_


def topk_design(dev, size, num_columns, tile_size, trace_size, kernel_fn):
    import os
    device_layout = os.environ.get("TOPK_LAYOUT") == "device"
    if size % tile_size != 0:
        raise ValueError(f"size ({size}) must be a multiple of {tile_size}")
    iters = size // tile_size
    blk = 256 * 1024  # one [256 x 1024] block of a device activation matrix
    # device layout: the vector is row 0 of a 1 x size device matrix, i.e. the first 1024 elements of each block
    tensor_ty = np.ndarray[(iters * blk if device_layout else size,), np.dtype[bfloat16]]
    tile_ty = np.ndarray[(tile_size,), np.dtype[bfloat16]]
    K = 64
    state_ty = np.ndarray[(2 * K + 4,), np.dtype[np.int32]]

    of_in = ObjectFifo(tile_ty, name="in")
    of_out = ObjectFifo(state_ty, name="out", depth=1)

    def core_body(f_in, f_out, fn):
        state = f_out.acquire(1)  # the running state lives here for the whole scan
        x = f_in.acquire(1)
        fn(x, state, tile_size, 1)
        f_in.release(1)
        for _ in range_(iters - 1):
            x = f_in.acquire(1)
            fn(x, state, tile_size, 0)
            f_in.release(1)
        f_out.release(1)

    worker = Worker(core_body, [of_in.cons(), of_out.prod(), kernel_fn])
    if device_layout:
        in_tap = TensorAccessPattern((1, iters * blk), 0, [1, 1, iters, tile_size], [0, 0, blk, 1])
    else:
        in_tap = TensorAccessPattern((1, size), 0, [1, 1, 1, size], [0, 0, 0, 1])
    out_tap = TensorAccessPattern((1, 2 * K + 4), 0, [1, 1, 1, 2 * K + 4], [0, 0, 0, 1])

    def sequence(A, C, in_prod, out_cons):
        tg = TaskGroup()
        in_prod.fill(A, in_tap, group=tg)
        out_cons.drain(C, out_tap, wait=True, group=tg)
        tg.finish()

    rt = Runtime(sequence, [tensor_ty, state_ty, of_in.prod(), of_out.cons()])
    prog = Program(dev, rt, workers=[worker])
    return prog.resolve_program()