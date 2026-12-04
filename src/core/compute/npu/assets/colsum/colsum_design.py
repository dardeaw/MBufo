"""IRON design: scaled column sum over `rows` rows of a device activation matrix with one 1024-wide slice.

The matrix is [256-row chunk][256 x 1024 block] (device layout, one slice): `chunks` blocks are `chunks * 256` rows. One
core; row tiles stream in, the result row leaves as bf16. Args: (matrix region, scale[1024], out[1024]).
"""
from ml_dtypes import bfloat16
import numpy as np

from aie.iron import ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.helpers.taplib.tap import TensorAccessPattern
from aie.iron.controlflow import range_


def colsum_design(dev, chunks, kernel_fn):
    rows = chunks * 256
    blk = 256 * 1024
    in_ty = np.ndarray[(chunks * blk,), np.dtype[bfloat16]]
    row_ty = np.ndarray[(1024,), np.dtype[bfloat16]]

    of_in = ObjectFifo(row_ty, name="in")
    of_sc = ObjectFifo(row_ty, name="sc", depth=1)
    of_out = ObjectFifo(row_ty, name="out", depth=1)

    def core_body(f_in, f_sc, f_out, fn):
        sc = f_sc.acquire(1)
        out = f_out.acquire(1)
        x = f_in.acquire(1)
        fn(x, sc, out, 1, 0)
        f_in.release(1)
        for _ in range_(rows - 2):
            x = f_in.acquire(1)
            fn(x, sc, out, 0, 0)
            f_in.release(1)
        x = f_in.acquire(1)
        fn(x, sc, out, 0, 1)
        f_in.release(1)
        f_sc.release(1)
        f_out.release(1)

    worker = Worker(core_body, [of_in.cons(), of_sc.cons(), of_out.prod(), kernel_fn])
    in_tap = TensorAccessPattern((1, chunks * blk), 0, [1, 1, chunks * 256, 1024], [0, 0, 1024, 1])
    one_tap = TensorAccessPattern((1, 1024), 0, [1, 1, 1, 1024], [0, 0, 0, 1])

    def sequence(A, S, C, in_prod, sc_prod, out_cons):
        tg = TaskGroup()
        in_prod.fill(A, in_tap, group=tg)
        sc_prod.fill(S, one_tap, group=tg)
        out_cons.drain(C, one_tap, wait=True, group=tg)
        tg.finish()

    rt = Runtime(sequence, [in_ty, row_ty, row_ty, of_in.prod(), of_sc.prod(), of_out.cons()])
    prog = Program(dev, rt, workers=[worker])
    return prog.resolve_program()