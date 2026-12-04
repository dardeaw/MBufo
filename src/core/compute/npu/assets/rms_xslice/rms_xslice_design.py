"""IRON design: weighted RMSNorm over rows that span `slices` 1024-column slices of a device activation chunk.

A device matrix is [256-row chunk][1024-col slice][256 x 1024 block]; the dispatch covers one chunk (slices blocks). The
shim DMA gathers a row's slices into one tile of slices*1024 elements (row-major gather: rows 32 per core, 8 cores), so
the vendor rms_norm and mul kernels see whole rows and the statistic spans the full width.
"""
from ml_dtypes import bfloat16
import numpy as np

from aie.iron import ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.helpers.taplib.tap import TensorAccessPattern
from aie.iron.controlflow import range_

BLK = 256 * 1024
CORES = 8
ROWS_PER_CORE = 256 // CORES


def rms_xslice_design(dev, slices, epsilon, *, rms_norm_kernel, eltwise_mul_kernel):
    w = slices * 1024
    total = slices * BLK
    tensor_ty = np.ndarray[(total,), np.dtype[bfloat16]]
    weights_ty = np.ndarray[(w,), np.dtype[bfloat16]]
    tile_ty = np.ndarray[(w,), np.dtype[bfloat16]]
    depth = 1 if w > 4096 else 2

    of_in = [ObjectFifo(tile_ty, name=f"in_{i}", depth=depth) for i in range(CORES)]
    of_w = ObjectFifo(weights_ty, name="w", depth=1)
    of_mid = [ObjectFifo(tile_ty, name=f"mid_{i}", depth=depth) for i in range(CORES)]
    of_out = [ObjectFifo(tile_ty, name=f"out_{i}", depth=depth) for i in range(CORES)]

    def body_norm(f_in, f_mid, fn):
        for _ in range_(ROWS_PER_CORE):
            x = f_in.acquire(1)
            y = f_mid.acquire(1)
            fn(x, y, w, epsilon)
            f_in.release(1)
            f_mid.release(1)

    def body_mul(f_mid, f_w, f_out, fn):
        wt = f_w.acquire(1)
        for _ in range_(ROWS_PER_CORE):
            x = f_mid.acquire(1)
            y = f_out.acquire(1)
            fn(x, wt, y, w)
            f_mid.release(1)
            f_out.release(1)
        f_w.release(1)

    workers = [Worker(body_norm, [of_in[i].cons(), of_mid[i].prod(), rms_norm_kernel]) for i in range(CORES)]
    workers += [Worker(body_mul, [of_mid[i].cons(), of_w.cons(), of_out[i].prod(), eltwise_mul_kernel]) for i in range(CORES)]

    taps = [
        TensorAccessPattern((1, total), i * ROWS_PER_CORE * 1024, [ROWS_PER_CORE, slices, 1, 1024], [1024, BLK, 0, 1])
        for i in range(CORES)
    ]
    w_tap = TensorAccessPattern((1, w), 0, [1, 1, 1, w], [0, 0, 0, 1])

    def sequence(A, B, C, in_p, w_p, out_c):
        tg = TaskGroup()
        for i in range(CORES):
            in_p[i].fill(A, taps[i], group=tg)
        w_p.fill(B, w_tap, group=tg)
        for i in range(CORES):
            out_c[i].drain(C, taps[i], wait=True, group=tg)
        tg.finish()

    rt = Runtime(sequence, [tensor_ty, weights_ty, tensor_ty, [o.prod() for o in of_in], of_w.prod(), [o.cons() for o in of_out]])
    return Program(dev, rt, workers=workers).resolve_program()