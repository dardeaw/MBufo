"""4-block small-M Q4 (q4nx) GEMV prototype (Stage 61): Q4 twin of e34 — each core dequantises its own B tile into L1 (q4nx_dequant) then mm_bfp. Original e34 doc: 4-block small-M Q8 GEMM: four independent 16x1024x1024 products per dispatch (A_i, B_i, C_i, i = 0..3).

Same core program and dataflow as e33_gemv_q8, but each shim handle is filled / drained four times, once per argument,
and the cores loop over the four blocks, so one launch (about 20 us of fixed cost) serves four blocks.

  ~/venv-npu/bin/python e37_gemv4_q4.py [--export DIR]
"""
import argparse, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import e10_quant_gemm as E
from aie.iron.controlflow import range_
from e10_quant_gemm import iron, bf16, K, Tile, Worker, ObjectFifo, Runtime, Program, TaskGroup, TensorAccessPattern, In, Out, Buffer

NB = 4


def build_gemv4_q4(K_dim=1024, N_dim=1024):
    M, R, C, MT, KT, NT = 16, 4, 4, 16, 64, 64
    K_tiles, N_col, N_tiles_col = K_dim // KT, N_dim // C, (N_dim // C) // NT
    TB = E.Q4_TILE_BYTES
    TW = E.Q8_TILE_BYTES
    q4_k = K.quant.q4nx_dequant(m_tile=NT, k_tile=KT, group=32, ct_k=KT, s=8, t=8)
    bw_ty = np.ndarray[(TW,), np.dtype[np.uint8]]
    mm_base = K.mm_bfp(MT, KT, NT, mixed=True)
    a_ty = np.ndarray[(MT * KT,), np.dtype[bf16]]
    b_ty = np.ndarray[(TB,), np.dtype[np.uint8]]
    b2_ty = np.ndarray[(2 * TB,), np.dtype[np.uint8]]
    c_ty = np.ndarray[(MT * NT,), np.dtype[bf16]]
    c2_ty = np.ndarray[(2 * MT * NT,), np.dtype[bf16]]
    mm_k = mm_base.object_file.bind("matmul_vectorized_different_datatypes", [a_ty, bw_ty, c_ty])
    z_k, ce_k = K.zero((MT * NT,), bf16), K.conv_even()
    tap_tile_a = TensorAccessPattern([MT * KT], 0, [2, 8, 8, 8], [512, 8, 64, 1])
    tap_c1 = TensorAccessPattern([MT * NT], 0, [2, 8, 8, 8], [512, 8, 64, 1])
    col_b_bytes = N_tiles_col * K_tiles * TB
    total_b_bytes = C * col_b_bytes
    A_ty = np.ndarray[(M * K_dim,), np.dtype[bf16]]
    B_ty = np.ndarray[(total_b_bytes,), np.dtype[np.uint8]]
    C_ty = np.ndarray[(M * N_dim,), np.dtype[bf16]]

    @iron.jit
    def gemv4_q4_kernel(A0: In, A1: In, A2: In, A3: In, B0: In, B1: In, B2: In, B3: In, C0: Out, C1: Out, C2: Out, C3: Out):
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

        w_l1 = [[Buffer(bw_ty, name=f"g4q_wl1_{c}_{r}", tile=Tile(c, 2 + r)) for r in range(R)] for c in range(C)]

        def body(oa, ob, oc, w_buf, q4_fn, mm_fn, z_fn, ce_fn):
            ce_fn()
            for _ in range_(NB):
                ct = oc.acquire(1)
                z_fn(ct)
                for _ in range_(K_tiles):
                    w = ob.acquire(1)
                    a = oa.acquire(1)
                    q4_fn(w, w_buf)
                    mm_fn(a, w_buf, ct)
                    oa.release(1)
                    ob.release(1)
                oc.release(1)

        workers = [
            Worker(body, fn_args=[of_a_bc[c].cons(), of_b_core[c][r].cons(), of_c_in[c][r].prod(), w_l1[c][r], q4_k, mm_k, z_k, ce_k], tile=Tile(c, 2 + r), stack_size=2048)
            for c in range(C) for r in range(R)
        ]
        a_hdls = [of_a_in[c].prod(tile=Tile(4 + c, 0)) for c in range(C)]
        b_hdls = [of_b_in[c][h].prod(tile=Tile(c, 0)) for c in range(C) for h in range(2)]
        c_hdls = [of_c_out[c][pr].cons(tile=Tile(c, 0)) for c in range(C) for pr in range(2)]

        def seq(a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, *hdls):
            As, Bs, Cs = (a0, a1, a2, a3), (b0, b1, b2, b3), (c0, c1, c2, c3)
            ahs, bhs, chs = hdls[:C], hdls[C:3 * C], hdls[3 * C:]
            tg = TaskGroup()
            for i in range(NB):
                for c in range(C):
                    ahs[c].fill(As[i], tap=TensorAccessPattern([M * K_dim], 0, [1, K_tiles, MT, KT], [0, KT, K_dim, 1]), group=tg)
                    for h in range(2):
                        bhs[c * 2 + h].fill(Bs[i], tap=TensorAccessPattern([total_b_bytes], c * col_b_bytes + 2 * h * K_tiles * TB, [1, K_tiles, 2, TB], [0, TB, K_tiles * TB, 1]), group=tg)
                    for pr in range(2):
                        chs[c * 2 + pr].drain(Cs[i], tap=TensorAccessPattern([M * N_dim], c * N_col + pr * 2 * NT, [1, 2, MT, NT], [0, NT, N_dim, 1]), wait=(i == NB - 1), group=tg)
            tg.finish()

        rt = Runtime(seq, [A_ty] * NB + [B_ty] * NB + [C_ty] * NB + [*a_hdls, *b_hdls, *c_hdls])
        return Program(E.DEV, rt, workers=workers).resolve_program()

    return gemv4_q4_kernel


def main():
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", type=Path)
    ap.add_argument("--iters", type=int, default=30)
    a = ap.parse_args()
    fn = build_gemv4_q4()
    rng = np.random.default_rng(7)
    As = [rng.normal(0, 0.5, (16, 1024)).astype(bf16) for _ in range(NB)]
    Ws = [rng.normal(0, 0.05, (1024, 1024)).astype(np.float32) for _ in range(NB)]
    Ad = [iron.tensor(x.reshape(-1), dtype=bf16) for x in As]
    Bd = [iron.tensor(E.pack_matrix_q4_q4nx(w, 1024, 1024), dtype=np.uint8) for w in Ws]
    Cd = [iron.zeros(16 * 1024, dtype=bf16) for _ in range(NB)]
    hdl, kres = fn(*Ad, *Bd, *Cd)
    ts = []
    for _ in range(a.iters):
        _, kres = fn(*Ad, *Bd, *Cd)
        ts.append(kres.npu_time / 1e3)
    for i in range(NB):
        got = Cd[i].numpy().reshape(16, 1024).astype(np.float32)
        ref = (As[i].astype(np.float32) @ Ws[i]).astype(bf16).astype(np.float32)
        cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref)))
        print(f"block {i}: cos={cos:.7f}", flush=True)
        assert cos > 0.99
    print(f"q4 gemv x4: npu_median={np.median(ts):.1f}us", flush=True)
    if a.export:
        a.export.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(hdl.xclbin_path, a.export / "q4_gemv4_1024x1024.xclbin")
        shutil.copyfile(hdl.insts_path, a.export / "q4_gemv4_1024x1024.insts.bin")
        print("exported", flush=True)


if __name__ == "__main__":
    main()