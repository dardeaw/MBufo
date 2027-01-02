"""Export the wide-N GEMM: C[64 * m, N] = A[64 * m, K] @ B[K, N] with Q8 weights, K = 64 * k, N = 768 * n, m = 1..4.

  ~/venv-npu/bin/python e41_gemm_wide_export.py <out_dir> [KxNxM ...]

The 1024-block kernels pad every dimension to 1024 and run one dispatch per block. Here one dispatch is the whole
product, with no padding for models whose widths are multiples of 768 (Cohere Transcribe: 768, 1536, 2304, 4608). One
xclbin serves every shape: the numbers of K tiles, row blocks and N passes are run-time parameters written by the
instruction stream. Each of the 32 cores holds 96 output columns and up to 64 rows, so a weight tile is streamed once per
256 rows. Compiles only, it never opens the NPU.

Buffers (host side in npu_wide_gemm.cpp):
  A  bfp16ebs8 [4 core rows][k tiles][m][16 x 64 tile], as [8 K blocks][2] blocks of 8 x 8
  B  bfp16ebs8 [8 columns][n passes][k tiles][96 x 64 tile of B^T], as [6][8 K blocks][2] blocks
  C  bf16      [64 * m][N], row-major
Writes q8_wide768.xclbin and q8_wide768_k<K>_n<N>_m<64 * m>.insts.bin.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from aie.iron import ExternalFunction, WorkerRuntimeBarrier
from e10_quant_gemm import (
    DEV, K, Buffer, In, ObjectFifo, Out, Program, Runtime, TaskGroup, TensorAccessPattern, Tile, Worker, bf16, iron,
    range_,
)

R, C, MT, KT, NT, MAX_M = 4, 8, 16, 64, 96, 4
N_UNIT = C * NT
A_TILE, B_TILE = MT * KT * 9 // 8, NT * KT * 9 // 8
DC = 2  # C tiles per FIFO
SHAPES = [(768, 4608), (768, 2304), (768, 1536), (768, 768), (2304, 768), (4096, 768)]


def build(kd: int, nd: int, mb: int):
    kt, nb = kd // KT, nd // N_UNIT
    assert kt * KT == kd and nb * N_UNIT == nd and 1 <= mb <= MAX_M
    rows = 64 * mb
    a_ty = np.ndarray[(A_TILE,), np.dtype[np.uint8]]
    b_ty = np.ndarray[(B_TILE,), np.dtype[np.uint8]]
    c_ty = np.ndarray[(MT * NT,), np.dtype[bf16]]
    c2_ty = np.ndarray[(2 * MT * NT,), np.dtype[bf16]]
    acc_ty = np.ndarray[(MAX_M * MT * NT,), np.dtype[np.float32]]
    step_k = ExternalFunction(
        "gemm_f32_step_bfp_at", source_file=str(Path(__file__).resolve().parent / "gemm_longk" / "gemm_f32.cc"),
        arg_types=[a_ty, b_ty, acc_ty, np.int32], compile_flags=[f"-DDIM_M={MT}", f"-DDIM_K={KT}", f"-DDIM_N={NT}"])
    zero_k = step_k.object_file.bind("gemm_f32_zero_at", [acc_ty, np.int32])
    finish_k = step_k.object_file.bind("gemm_f32_finish_at", [acc_ty, c_ty, np.int32])
    ce_k = K.conv_even()
    tap_c1 = TensorAccessPattern([MT * NT], 0, [MT // 8, 8, NT // 8, 8], [NT * 8, 8, 64, 1])
    a_run, b_run = kt * mb * A_TILE, nb * kt * B_TILE
    a_buf = np.ndarray[(R * a_run,), np.dtype[np.uint8]]
    b_buf = np.ndarray[(C * b_run,), np.dtype[np.uint8]]
    c_buf = np.ndarray[(rows * nd,), np.dtype[bf16]]

    @iron.jit
    def gemm_wide(A_in: In, B_in: In, C_out: Out):
        a_in = [ObjectFifo(a_ty, depth=4, name=f"ai_{r}") for r in range(R)]
        a_bc = [a_in[r].cons(depth=4).forward(tile=Tile(4 + r, 1), depth=4, name=f"ab_{r}")
                for r in range(R)]
        b_in = [ObjectFifo(b_ty, depth=4, name=f"bi_{c}") for c in range(C)]
        b_mem = [b_in[c].cons(depth=4).forward(tile=Tile(c, 1), depth=4, name=f"bm_{c}") for c in range(C)]
        c_out = [[ObjectFifo(c2_ty, depth=DC, to_stream=tap_c1, name=f"co_{c}_{p}") for p in range(2)] for c in range(C)]
        c_in = [[None] * R for _ in range(C)]
        for c in range(C):
            for p in range(2):
                c_in[c][2 * p], c_in[c][2 * p + 1] = c_out[c][p].prod().join(
                    [0, MT * NT], tile=Tile(c, 1), depths=[DC, DC], obj_types=[c_ty, c_ty],
                    names=[f"ci_{c}_{2 * p}", f"ci_{c}_{2 * p + 1}"])
        cores = [(c, r) for c in range(C) for r in range(R)]
        rtps = [Buffer(np.ndarray[(3,), np.dtype[np.int32]], name=f"shape_{c}_{r}", use_write_rtp=True) for c, r in cores]
        bars = [WorkerRuntimeBarrier() for _ in cores]

        def body(oa, ob, oc, rtp, bar, ce, zero, step, finish, acc):
            bar.wait_for_value(1)  # the shape of this dispatch is written
            n_k, n_m, n_n = rtp[0], rtp[1], rtp[2]
            bar.release_with_value(-1)  # the next dispatch waits for its own set(1)
            ce()
            for _ in range_(n_n):
                for m in range_(n_m):
                    zero(acc, m)
                for _ in range_(n_k):
                    b = ob.acquire(1)
                    for m in range_(n_m):
                        a = oa.acquire(1)
                        step(a, b, acc, m)
                        oa.release(1)
                    ob.release(1)
                for m in range_(n_m):
                    ct = oc.acquire(1)
                    finish(acc, ct, m)
                    oc.release(1)

        workers = []
        for i, (c, r) in enumerate(cores):
            here = Tile(c, 2 + r)
            workers.append(Worker(body, fn_args=[
                a_bc[r].cons(depth=2), b_mem[c].cons(depth=2), c_in[c][r].prod(), rtps[i], bars[i], ce_k, zero_k, step_k,
                finish_k, Buffer(acc_ty, name=f"acc_{c}_{r}", tile=here)], tile=here, stack_size=2048))

        ah = [a_in[r].prod(tile=Tile(4 + r, 0)) for r in range(R)]
        bh = [b_in[c].prod(tile=Tile(c, 0)) for c in range(C)]
        ch = [c_out[c][p].cons(tile=Tile(c, 0)) for c in range(C) for p in range(2)]

        def seq(A_t, B_t, C_t, *h):
            for t in rtps:
                t[0], t[1], t[2] = kt, mb, nb
            for b in bars:
                b.set(1)
            tg = TaskGroup()
            for r in range(R):
                tap = TensorAccessPattern([R * a_run], r * a_run, [nb, 1, a_run // A_TILE, A_TILE], [0, 0, A_TILE, 1])
                h[r].fill(A_t, tap=tap, group=tg)
            for c in range(C):
                tap = TensorAccessPattern([C * b_run], c * b_run, [1, 1, b_run // 768, 768], [0, 0, 768, 1])
                h[R + c].fill(B_t, tap=tap, group=tg)
                for p in range(2):
                    tap = TensorAccessPattern([rows * nd], p * 2 * MT * nd + c * NT, [nb, mb, 2 * MT, NT],
                                              [N_UNIT, 64 * nd, nd, 1])
                    h[R + C + 2 * c + p].drain(C_t, tap=tap, wait=True, group=tg)
            tg.finish()

        rt = Runtime(seq, [a_buf, b_buf, c_buf, *ah, *bh, *ch])
        return Program(DEV, rt, workers=workers).resolve_program()

    return gemm_wide


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    shapes = [tuple(map(int, s.split("x"))) for s in sys.argv[2:]] or [
        (k, n, 64 * m) for k, n in SHAPES for m in range(1, MAX_M + 1)]
    for k, n, m in shapes:
        name = f"q8_wide768_k{k}_n{n}_m{m}"
        build(k, n, m // 64).compile(xclbin_path=out / f"{name}.xclbin", inst_path=out / f"{name}.insts.bin")


if __name__ == "__main__":
    main()