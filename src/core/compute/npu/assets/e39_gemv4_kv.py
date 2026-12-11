"""Stage 63: Q8 GEMV x4 with run-time K (1024 / 2048 / 4096) and run-time block count, ONE xclbin.

Like e35 (block count is an RTP the instruction stream writes) plus the K-tile count as a second RTP, so the
K=1024 / 2048 / 4096 variants and 1..4 blocks per dispatch all share one hardware image and differ only in their
instruction streams (no hardware-context switch between them). Each of the (up to) four blocks per dispatch is a
16 x K x 1024 product (A_i = [16][K] row-major bf16, B_i = packed Q8 [column][n tile][k tile], C_i = [16][1024]).
B for K = s * 1024 is the "composite" long-K layout ([column][n tile][K block][k tile]) = pack_matrix_q8_bfp16(w, K, 1024).

  ~/venv-npu/bin/python e39_gemv4_kv.py [--export DIR]

Exports q8_gemv4_kv.xclbin and q8_gemv4_kv_k{1,2,4}_nb{1..4}.insts.bin.
"""
import argparse, shutil, sys, hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import e10_quant_gemm as E
from aie.iron.controlflow import range_
from aie.iron import Buffer
from aie.iron.worker import WorkerRuntimeBarrier
from e10_quant_gemm import iron, bf16, K, Tile, Worker, ObjectFifo, Runtime, Program, TaskGroup, TensorAccessPattern, In, Out

NB = 4


def build_gemv4_kv(nb, K_dim, N_dim=1024):
    M, R, C, MT, KT, NT = 16, 4, 4, 16, 64, 64
    K_tiles, N_col, N_tiles_col = K_dim // KT, N_dim // C, (N_dim // C) // NT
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

    krtps = [Buffer(np.ndarray[(2,), np.dtype[np.int32]], name=f"nbrtp_{c}_{r}", use_write_rtp=True) for c in range(C) for r in range(R)]
    kbars = [WorkerRuntimeBarrier() for _ in range(C * R)]

    @iron.jit
    def gemv4_kv_kernel(A0: In, A1: In, A2: In, A3: In, B0: In, B1: In, B2: In, B3: In, C0: Out, C1: Out, C2: Out, C3: Out):
        of_a_in = [ObjectFifo(a_ty, depth=4, name=f"g4_ai_{c}") for c in range(C)]
        of_a_bc = [of_a_in[c].cons(depth=2).forward(tile=Tile(4 + c, 1), depth=2, to_stream=tap_tile_a, name=f"g4_ab_{c}") for c in range(C)]
        of_b_in = [[ObjectFifo(b2_ty, depth=2, name=f"g4_bi_{c}_{h}") for h in range(2)] for c in range(C)]
        of_b_core = [[None] * R for _ in range(C)]
        for c in range(C):
            for h in range(2):
                subs = of_b_in[c][h].cons(depth=2).split([0, TB], tile=Tile(c, 1), depths=[2, 2], obj_types=[b_ty, b_ty],
                                                         names=[f"g4_bc_{c}_{2*h}", f"g4_bc_{c}_{2*h+1}"])
                of_b_core[c][2 * h], of_b_core[c][2 * h + 1] = subs[0], subs[1]
        of_c_out = [[ObjectFifo(c2_ty, depth=2, to_stream=tap_c1, name=f"g4_co_{c}_{pr}") for pr in range(2)] for c in range(C)]
        of_c_in = [[None] * R for _ in range(C)]
        for c in range(C):
            for pr in range(2):
                subs = of_c_out[c][pr].prod().join([0, MT * NT], tile=Tile(c, 1), depths=[2, 2], obj_types=[c_ty, c_ty],
                                                   names=[f"g4_ci_{c}_{pr*2}", f"g4_ci_{c}_{pr*2+1}"])
                of_c_in[c][pr * 2], of_c_in[c][pr * 2 + 1] = subs[0], subs[1]

        def body(oa, ob, oc, mm_fn, z_fn, ce_fn, krtp, bar):
            bar.wait_for_value(1)
            nn = krtp[0]
            kk = krtp[1]
            bar.release_with_value(-1)
            ce_fn()
            for _ in range_(nn):
                ct = oc.acquire(1)
                z_fn(ct)
                for _ in range_(kk):
                    w = ob.acquire(1)
                    a = oa.acquire(1)
                    mm_fn(a, w, ct)
                    oa.release(1)
                    ob.release(1)
                oc.release(1)

        workers = [
            Worker(body, fn_args=[of_a_bc[c].cons(), of_b_core[c][r].cons(), of_c_in[c][r].prod(), mm_k, z_k, ce_k, krtps[c * R + r], kbars[c * R + r]], tile=Tile(c, 2 + r))
            for c in range(C) for r in range(R)
        ]
        a_hdls = [of_a_in[c].prod(tile=Tile(4 + c, 0)) for c in range(C)]
        b_hdls = [of_b_in[c][h].prod(tile=Tile(c, 0)) for c in range(C) for h in range(2)]
        c_hdls = [of_c_out[c][pr].cons(tile=Tile(c, 0)) for c in range(C) for pr in range(2)]

        def seq(a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, *hdls):
            As, Bs, Cs = (a0, a1, a2, a3), (b0, b1, b2, b3), (c0, c1, c2, c3)
            ahs, bhs, chs = hdls[:C], hdls[C:3 * C], hdls[3 * C:]
            for r in krtps:
                r[0] = nb
                r[1] = K_tiles
            for b in kbars:
                b.set(1)
            tg = TaskGroup()
            for i in range(nb):
                for c in range(C):
                    ahs[c].fill(As[i], tap=TensorAccessPattern([M * K_dim], 0, [1, K_tiles, MT, KT], [0, KT, K_dim, 1]), group=tg)
                    for h in range(2):
                        bhs[c * 2 + h].fill(Bs[i], tap=TensorAccessPattern([total_b_bytes], c * col_b_bytes + 2 * h * K_tiles * TB, [1, K_tiles, 2, TB], [0, TB, K_tiles * TB, 1]), group=tg)
                    for pr in range(2):
                        chs[c * 2 + pr].drain(Cs[i], tap=TensorAccessPattern([M * N_dim], c * N_col + pr * 2 * NT, [1, 2, MT, NT], [0, NT, N_dim, 1]), wait=(i == nb - 1), group=tg)
            tg.finish()

        rt = Runtime(seq, [A_ty] * NB + [B_ty] * NB + [C_ty] * NB + [*a_hdls, *b_hdls, *c_hdls])
        return Program(E.DEV, rt, workers=workers).resolve_program()

    return gemv4_kv_kernel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", type=Path)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--ks", default="1,2,4")
    a = ap.parse_args()
    rng = np.random.default_rng(7)
    hashes = {}
    first_xclbin = None
    for s in [int(x) for x in a.ks.split(",")]:
        KD = s * 1024
        As = [rng.normal(0, 0.5, (16, KD)).astype(bf16) for _ in range(NB)]
        Ws = [rng.normal(0, 0.05, (KD, 1024)).astype(np.float32) for _ in range(NB)]
        Ad = [iron.tensor(x.reshape(-1), dtype=bf16) for x in As]
        Bd = [iron.tensor(E.pack_matrix_q8_bfp16(w, KD, 1024), dtype=np.uint8) for w in Ws]
        for nb in (4, 3, 2, 1):
            fn = build_gemv4_kv(nb, KD)
            Cd = [iron.zeros(16 * 1024, dtype=bf16) for _ in range(NB)]
            hdl, kres = fn(*Ad, *Bd, *Cd)
            ts = []
            for _ in range(a.iters):
                _, kres = fn(*Ad, *Bd, *Cd)
                ts.append(kres.npu_time / 1e3)
            coss = []
            for i in range(nb):
                got = Cd[i].numpy().reshape(16, 1024).astype(np.float32)
                ref = (As[i].astype(np.float32) @ Ws[i]).astype(bf16).astype(np.float32)
                cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref)))
                coss.append(cos)
                assert cos > 0.9998, (s, nb, i, cos)
            print(f"K={KD} nb={nb}: cos_min={min(coss):.6f} npu_median={np.median(ts):.1f}us", flush=True)
            hashes[(s, nb)] = hashlib.md5(open(hdl.xclbin_path, "rb").read()).hexdigest()
            if a.export:
                a.export.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(hdl.insts_path, a.export / f"q8_gemv4_kv_k{s}_nb{nb}.insts.bin")
                if first_xclbin is None:
                    first_xclbin = hdl.xclbin_path
                    shutil.copyfile(hdl.xclbin_path, a.export / "q8_gemv4_kv.xclbin")
    same = len(set(hashes.values())) == 1
    print("xclbin hashes", sorted(set(hashes.values())), "identical" if same else "DIFFERENT", flush=True)
    if not same:
        sys.exit(2)


if __name__ == "__main__":
    main()
