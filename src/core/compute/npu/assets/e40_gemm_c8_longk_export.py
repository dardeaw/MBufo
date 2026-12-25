"""Export the 32-core long-K GEMM: C[256, 1024] = A[256, S * 1024] @ B[S * 1024, 1024], S = 1..4, Q8 and Q4 weights.

  ~/venv-npu/bin/python e40_gemm_c8_longk_export.py <out_dir> [q8|q4 ...]

One xclbin per weight format serves every S: the number of K tiles is a run-time parameter that the instruction stream
writes, so the S variants differ only in their insts. The weights are S ordinary 1024x1024 blocks that follow each other
in memory (no repacking); the activations are one row-major [256][S * 1024] BF16 buffer. The K sum happens in the cores
(float32, rounded to BF16 once at the end): one dispatch and one output replace S of each. Compiles only, it never opens the NPU.

Writes {q8,q4}_c8_1024x1024_m256.xclbin and {q8,q4}_c8_1024x1024_m256_k{1..4}.insts.bin.
Raw time per dispatch on Krackan (chains of 12, Q8): 16-core S = 1 161 us, this kernel at S = 4 about 320 us.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from aie.iron import ExternalFunction, WorkerRuntimeBarrier
from e10_quant_gemm import (
    DEV, K, Q4_TILE_BYTES, Q8_TILE_BYTES, Buffer, In, ObjectFifo, Out, Program, Runtime, TaskGroup,
    TensorAccessPattern, Tile, Worker, bf16, iron, range_,
)

MB, R, C, MT, KT, NT = 4, 4, 8, 16, 64, 64
M, DIM = 64 * MB, 1024
N_COL = DIM // C
NT_COL = N_COL // NT
DC = 2  # C tiles per FIFO


def build(mode: str, s: int):
    q4 = mode == "q4"
    bt = Q4_TILE_BYTES if q4 else Q8_TILE_BYTES
    run = (DIM // KT) * bt  # one N tile of one block: its 16 K tiles
    block = C * NT_COL * run
    kd = s * DIM

    a_ty = np.ndarray[(MT * KT,), np.dtype[bf16]]
    b_ty = np.ndarray[(bt,), np.dtype[np.uint8]]
    w_ty = np.ndarray[(Q8_TILE_BYTES,), np.dtype[np.uint8]]
    c_ty = np.ndarray[(MT * NT,), np.dtype[bf16]]
    c2_ty = np.ndarray[(2 * MT * NT,), np.dtype[bf16]]
    acc_ty = np.ndarray[(MT * NT,), np.dtype[np.float32]]
    step_k = ExternalFunction(
        "gemm_f32_step", source_file=str(Path(__file__).resolve().parent / "gemm_longk" / "gemm_f32.cc"),
        arg_types=[a_ty, w_ty, acc_ty], compile_flags=[f"-DDIM_M={MT}", f"-DDIM_K={KT}", f"-DDIM_N={NT}"])
    zero_k = step_k.object_file.bind("gemm_f32_zero", [acc_ty])
    finish_k = step_k.object_file.bind("gemm_f32_finish", [acc_ty, c_ty])
    ce_k = K.conv_even()
    q4_k = K.quant.q4nx_dequant(m_tile=NT, k_tile=KT, group=32, ct_k=KT, s=8, t=8) if q4 else None
    tap_a1 = TensorAccessPattern([MT * KT], 0, [2, 8, 8, 8], [512, 8, 64, 1])
    tap_c1 = TensorAccessPattern([MT * NT], 0, [2, 8, 8, 8], [512, 8, 64, 1])
    a_buf = np.ndarray[(M * kd,), np.dtype[bf16]]
    b_buf = np.ndarray[(s * block,), np.dtype[np.uint8]]
    c_buf = np.ndarray[(M * DIM,), np.dtype[bf16]]

    @iron.jit
    def gemm_c8_longk(A_in: In, B_in: In, C_out: Out):
        a_in = [ObjectFifo(a_ty, depth=4, name=f"ai_{r}") for r in range(R)]
        a_bc = [a_in[r].cons(depth=2).forward(tile=Tile(4 + r, 1), depth=2, to_stream=tap_a1, name=f"ab_{r}")
                for r in range(R)]
        b_in = [ObjectFifo(b_ty, depth=4, name=f"bi_{c}") for c in range(C)]
        b_mem = [b_in[c].cons(depth=2).forward(tile=Tile(c, 1), depth=2, name=f"bm_{c}") for c in range(C)]
        c_out = [[ObjectFifo(c2_ty, depth=DC, to_stream=tap_c1, name=f"co_{c}_{p}") for p in range(2)] for c in range(C)]
        c_in = [[None] * R for _ in range(C)]
        for c in range(C):
            for p in range(2):
                c_in[c][2 * p], c_in[c][2 * p + 1] = c_out[c][p].prod().join(
                    [0, MT * NT], tile=Tile(c, 1), depths=[DC, DC], obj_types=[c_ty, c_ty],
                    names=[f"ci_{c}_{2 * p}", f"ci_{c}_{2 * p + 1}"])
        cores = [(c, r) for c in range(C) for r in range(R)]
        rtps = [Buffer(np.ndarray[(1,), np.dtype[np.int32]], name=f"kt_{c}_{r}", use_write_rtp=True) for c, r in cores]
        bars = [WorkerRuntimeBarrier() for _ in cores]

        def body(oa, ob, oc, rtp, bar, ce, zero, step, finish, dequant, w, *acc):
            bar.wait_for_value(1)  # the K tile count of this dispatch is written
            kk = rtp[0]
            bar.release_with_value(-1)  # the next dispatch waits for its own set(1)
            ce()
            for _ in range_(NT_COL):
                for m in range(MB):
                    zero(acc[m])
                for _ in range_(kk):
                    b = ob.acquire(1)
                    if q4:
                        dequant(b, w)
                    for m in range(MB):
                        a = oa.acquire(1)
                        step(a, w if q4 else b, acc[m])
                        oa.release(1)
                    ob.release(1)
                for m in range(MB):
                    ct = oc.acquire(1)
                    finish(acc[m], ct)
                    oc.release(1)

        workers = []
        for i, (c, r) in enumerate(cores):
            here = Tile(c, 2 + r)
            args = [a_bc[r].cons(), b_mem[c].cons(), c_in[c][r].prod(), rtps[i], bars[i], ce_k, zero_k, step_k, finish_k,
                    q4_k, Buffer(w_ty, name=f"w_{c}_{r}", tile=here) if q4 else None]
            args += [Buffer(acc_ty, name=f"acc_{c}_{r}_{m}", tile=here) for m in range(MB)]
            workers.append(Worker(body, fn_args=args, tile=here, stack_size=2048))

        ah = [a_in[r].prod(tile=Tile(4 + r, 0)) for r in range(R)]
        bh = [b_in[c].prod(tile=Tile(c, 0)) for c in range(C)]
        ch = [c_out[c][p].cons(tile=Tile(c, 0)) for c in range(C) for p in range(2)]

        def seq(A_t, B_t, C_t, *h):
            for t in rtps:
                t[0] = kd // KT
            for b in bars:
                b.set(1)
            tg = TaskGroup()
            for r in range(R):
                tap = TensorAccessPattern([M * kd], r * MT * kd, [kd // KT, MB, MT, KT], [KT, 64 * kd, kd, 1])
                for _ in range(NT_COL):
                    h[r].fill(A_t, tap=tap, group=tg)
            for c in range(C):
                tap = TensorAccessPattern([s * block], c * NT_COL * run, [NT_COL, s, run // 1024, 1024], [run, block, 1024, 1])
                h[R + c].fill(B_t, tap=tap, group=tg)
                for p in range(2):
                    tap = TensorAccessPattern([M * DIM], p * 2 * MT * DIM + c * N_COL, [NT_COL, MB, 2 * MT, NT], [NT, 64 * DIM, DIM, 1])
                    h[R + C + 2 * c + p].drain(C_t, tap=tap, wait=True, group=tg)
            tg.finish()

        rt = Runtime(seq, [a_buf, b_buf, c_buf, *ah, *bh, *ch])
        return Program(DEV, rt, workers=workers).resolve_program()

    return gemm_c8_longk


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for mode in sys.argv[2:] or ["q8", "q4"]:
        for s in (1, 2, 3, 4):
            base = out / f"{mode}_c8_1024x1024_m256"
            xcl = Path(f"{base}.xclbin") if s == 1 else out / f"{mode}_k{s}.xclbin"
            build(mode, s).compile(xclbin_path=xcl, inst_path=Path(f"{base}_k{s}.insts.bin"))
            if s != 1:
                xcl.unlink()  # same cores as S = 1
            print(f"exported {base.name}_k{s}", flush=True)


if __name__ == "__main__":
    main()
