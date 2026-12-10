"""Small-M ("GEMV") Q8 GEMM: C[16, 1024] = A[16, 1024] @ B_q8[1024, 1024] with the weights split over all 16 cores.

The ordinary kernel (build_gemm_q8) broadcasts every B tile of a column to its four cores and gives each of them a
16-row slice of A, so each core streams a quarter of the matrix per dispatch (295 KB) however few rows are real.
Here core (column c, row r) owns the N tile c * 256 + r * 64 outright: it streams only its own 16 B tiles (74 KB) plus
the shared A tile per K step. The weight layout is unchanged ([C, N_tiles_col, K_tiles, 4608]).

  ~/venv-npu/bin/python e33_gemv_q8.py [--export DIR]
"""
import argparse, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import e10_quant_gemm as E
from aie.iron.controlflow import range_
from e10_quant_gemm import iron, bf16, K, Tile, Worker, ObjectFifo, Runtime, Program, TaskGroup, TensorAccessPattern, In, Out


def build_gemv_q8(K_dim=1024, N_dim=1024):
    M, R, C, MT, KT, NT = 16, 4, 4, 16, 64, 64
    K_tiles, N_col, N_tiles_col = K_dim // KT, N_dim // C, (N_dim // C) // NT
    assert N_tiles_col == R
    TB = E.Q8_TILE_BYTES
    mm_base = K.mm_bfp(MT, KT, NT, mixed=True)
    a_ty = np.ndarray[(MT * KT,), np.dtype[bf16]]
    b_ty = np.ndarray[(TB,), np.dtype[np.uint8]]
    b2_ty = np.ndarray[(2 * TB,), np.dtype[np.uint8]]
    c_ty = np.ndarray[(MT * NT,), np.dtype[bf16]]
    c2_ty = np.ndarray[(2 * MT * NT,), np.dtype[bf16]]
    mm_k = mm_base.object_file.bind("matmul_vectorized_different_datatypes", [a_ty, b_ty, c_ty])
    z_k, ce_k = K.zero((MT * NT,), bf16), K.conv_even()
    tap_tile_a = TensorAccessPattern([MT * KT], 0, [2, 8, 8, 8], [512, 8, 64, 1])
    tap_c1 = TensorAccessPattern([MT * NT], 0, [2, 8, 8, 8], [512, 8, 64, 1])
    col_b_bytes = N_tiles_col * K_tiles * TB
    total_b_bytes = C * col_b_bytes
    A_ty = np.ndarray[(M * K_dim,), np.dtype[bf16]]
    B_ty = np.ndarray[(total_b_bytes,), np.dtype[np.uint8]]
    C_ty = np.ndarray[(M * N_dim,), np.dtype[bf16]]

    @iron.jit
    def gemv_q8_kernel(A_in: In, B_in: In, C_out: Out):
        of_a_in = [ObjectFifo(a_ty, depth=4, name=f"gv_ai_{c}") for c in range(C)]
        of_a_bc = [of_a_in[c].cons(depth=2).forward(tile=Tile(4 + c, 1), depth=2, to_stream=tap_tile_a, name=f"gv_ab_{c}") for c in range(C)]
        # two B streams per column (the shim has two MM2S channels), each split between two cores
        of_b_in = [[ObjectFifo(b2_ty, depth=2, name=f"gv_bi_{c}_{h}") for h in range(2)] for c in range(C)]
        of_b_core = [[None] * R for _ in range(C)]
        for c in range(C):
            for h in range(2):
                subs = of_b_in[c][h].cons(depth=2).split([0, TB], tile=Tile(c, 1), depths=[2, 2], obj_types=[b_ty, b_ty],
                                                         names=[f"gv_bc_{c}_{2*h}", f"gv_bc_{c}_{2*h+1}"])
                of_b_core[c][2 * h], of_b_core[c][2 * h + 1] = subs[0], subs[1]
        of_c_out = [[ObjectFifo(c2_ty, depth=2, to_stream=tap_c1, name=f"gv_co_{c}_{pr}") for pr in range(2)] for c in range(C)]
        of_c_in = [[None] * R for _ in range(C)]
        for c in range(C):
            for pr in range(2):
                subs = of_c_out[c][pr].prod().join([0, MT * NT], tile=Tile(c, 1), depths=[2, 2], obj_types=[c_ty, c_ty],
                                                   names=[f"gv_ci_{c}_{pr*2}", f"gv_ci_{c}_{pr*2+1}"])
                of_c_in[c][pr * 2], of_c_in[c][pr * 2 + 1] = subs[0], subs[1]

        def body(oa, ob, oc, mm_fn, z_fn, ce_fn):
            ce_fn()
            ct = oc.acquire(1)
            z_fn(ct)
            for _ in range_(K_tiles):
                w = ob.acquire(1)
                a = oa.acquire(1)
                mm_fn(a, w, ct)
                oa.release(1)
                ob.release(1)
            oc.release(1)

        workers = [
            Worker(body, fn_args=[of_a_bc[c].cons(), of_b_core[c][r].cons(), of_c_in[c][r].prod(), mm_k, z_k, ce_k], tile=Tile(c, 2 + r))
            for c in range(C) for r in range(R)
        ]
        a_hdls = [of_a_in[c].prod(tile=Tile(4 + c, 0)) for c in range(C)]
        b_hdls = [of_b_in[c][h].prod(tile=Tile(c, 0)) for c in range(C) for h in range(2)]
        c_hdls = [of_c_out[c][pr].cons(tile=Tile(c, 0)) for c in range(C) for pr in range(2)]

        def seq(A_t, B_t, C_t, *hdls):
            ahs, bhs, chs = hdls[:C], hdls[C:3 * C], hdls[3 * C:]
            tg = TaskGroup()
            for c in range(C):
                ahs[c].fill(A_t, tap=TensorAccessPattern([M * K_dim], 0, [1, K_tiles, MT, KT], [0, KT, K_dim, 1]), group=tg)
                for h in range(2):
                    bhs[c * 2 + h].fill(B_t, tap=TensorAccessPattern([total_b_bytes], c * col_b_bytes + 2 * h * K_tiles * TB, [1, K_tiles, 2, TB], [0, TB, K_tiles * TB, 1]), group=tg)
                for pr in range(2):
                    chs[c * 2 + pr].drain(C_t, tap=TensorAccessPattern([M * N_dim], c * N_col + pr * 2 * NT, [1, 2, MT, NT], [0, NT, N_dim, 1]), wait=True, group=tg)
            tg.finish()

        rt = Runtime(seq, [A_ty, B_ty, C_ty, *a_hdls, *b_hdls, *c_hdls])
        return Program(E.DEV, rt, workers=workers).resolve_program()

    return gemv_q8_kernel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", type=Path)
    ap.add_argument("--iters", type=int, default=30)
    a = ap.parse_args()
    fn = build_gemv_q8()
    hdl, cos, med = E.verify_and_bench("q8_gemv_16x1024x1024", fn, 1024, 1024, "q8", iters=a.iters, m_rows=16)
    if a.export:
        a.export.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(hdl.xclbin_path, a.export / "q8_gemv_1024x1024.xclbin")
        shutil.copyfile(hdl.insts_path, a.export / "q8_gemv_1024x1024.insts.bin")
        print("exported", flush=True)


if __name__ == "__main__":
    main()