"""IRON design for LayerNorm with gamma/beta: three buffers (in, gb, out); gb = gamma[1024] ++ beta[1024]."""
from ml_dtypes import bfloat16
import numpy as np

from aie.iron import ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.helpers.taplib.tap import TensorAccessPattern
from aie.iron.controlflow import range_


def ln_affine_design(dev, size, num_columns, tile_size, trace_size, kernel_fn):
    n = tile_size * num_columns
    if size % n != 0:
        raise ValueError(f"size ({size}) must be a multiple of {n}")
    iters = size // n
    chunk = size // num_columns
    tensor_ty = np.ndarray[(size,), np.dtype[bfloat16]]
    gb_full_ty = np.ndarray[(2 * tile_size,), np.dtype[bfloat16]]
    tile_ty = np.ndarray[(tile_size,), np.dtype[bfloat16]]

    of_in = [ObjectFifo(tile_ty, name=f"in_{i}") for i in range(num_columns)]
    of_gb = [ObjectFifo(gb_full_ty, name=f"gb_{i}", depth=1) for i in range(num_columns)]
    of_out = [ObjectFifo(tile_ty, name=f"out_{i}") for i in range(num_columns)]

    def core_body(f_in, f_gb, f_out, fn):
        gb = f_gb.acquire(1)  # gamma and beta stay resident for the whole call
        for _ in range_(iters):
            x = f_in.acquire(1)
            y = f_out.acquire(1)
            fn(x, gb, y, tile_size)
            f_in.release(1)
            f_out.release(1)
        f_gb.release(1)

    workers = [
        Worker(core_body, [of_in[i].cons(), of_gb[i].cons(), of_out[i].prod(), kernel_fn])
        for i in range(num_columns)
    ]
    taps = [TensorAccessPattern((1, size), chunk * i, [1, 1, 1, chunk], [0, 0, 0, 1]) for i in range(num_columns)]
    gb_tap = TensorAccessPattern((1, 2 * tile_size), 0, [1, 1, 1, 2 * tile_size], [0, 0, 0, 1])

    def sequence(A, GB, C, in_prods, gb_prods, out_conses):
        tg = TaskGroup()
        for i in range(num_columns):
            in_prods[i].fill(A, taps[i], group=tg)
            gb_prods[i].fill(GB, gb_tap, group=tg)
        for i in range(num_columns):
            out_conses[i].drain(C, taps[i], wait=True, group=tg)
        tg.finish()

    rt = Runtime(
        sequence,
        [tensor_ty, gb_full_ty, tensor_ty,
         [o.prod() for o in of_in], [o.prod() for o in of_gb], [o.cons() for o in of_out]],
    )
    prog = Program(dev, rt, workers=workers)
    return prog.resolve_program()