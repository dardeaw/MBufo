"""GEMM + element-wise overlay: ONE hardware image holding the Q8 1024x1024 GEMM (4x4 cores, columns 0-3) and the
opcode-driven element-wise cores (columns 4-7, one core each). Every variant (gemm, add, mul, silu, rms, swiglu)
builds the same workers and fifos; only the runtime sequence (which handles it fills/drains, the op RTP) differs.

  ~/venv-npu/bin/python e32_gemm_elt_overlay.py <out_dir> [m_blocks]

Writes ovl_<variant>.insts.bin for every variant and ovl.xclbin (from the gemm variant), and checks each variant on
the device against numpy.
"""
import hashlib, shutil, sys
from pathlib import Path
import numpy as np
from ml_dtypes import bfloat16
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e10_quant_gemm as E
from e10_quant_gemm import iron, bf16, DEV, Q8_TILE_BYTES
from aie.helpers.taplib import TensorAccessPattern
from aie.helpers.dialects.scf import if_, else_
from aie.iron import Buffer, In, Out, kernels as K
from aie.iron.controlflow import range_
from aie.iron.dataflow import ObjectFifo
from aie.iron.device import Tile
from aie.iron.program import Program
from aie.iron.runtime import Runtime, TaskGroup
from aie.iron.worker import Worker

ELT_COLS, TILE, NELEM = 4, 1024, 262144
ND = NELEM // (ELT_COLS * TILE)  # tiles per element-wise core (64)
OPS = ["add", "mul", "silu", "rms", "swiglu"]
EPS = 1e-6
KD = ND_ = 1024


def build(variant: str, m_blocks: int = 1):
    MB = m_blocks
    K_dim = N_dim = 1024
    M, R, C, MT, KT, NT = 64 * MB, 4, 4, 16, 64, 64
    DC = max(2, min(2 * MB, 4))
    K_tiles, N_col = K_dim // KT, N_dim // C
    N_tiles_col = N_col // NT
    mm_base = K.mm_bfp(MT, KT, NT, mixed=True)
    a_ty = np.ndarray[(MT * KT,), np.dtype[bf16]]
    b_ty = np.ndarray[(Q8_TILE_BYTES,), np.dtype[np.uint8]]
    c_ty = np.ndarray[(MT * NT,), np.dtype[bf16]]
    c2_ty = np.ndarray[(2 * MT * NT,), np.dtype[bf16]]
    mm_k = mm_base.object_file.bind("matmul_vectorized_different_datatypes", [a_ty, b_ty, c_ty])
    z_k, ce_k = K.zero((MT * NT,), bf16), K.conv_even()
    tap_tile_a = TensorAccessPattern([MT * KT], 0, [2, 8, 8, 8], [512, 8, 64, 1])
    tap_c1 = TensorAccessPattern([MT * NT], 0, [2, 8, 8, 8], [512, 8, 64, 1])
    a_cols = [C + r for r in range(R)]
    col_b_bytes = N_tiles_col * K_tiles * Q8_TILE_BYTES
    total_b_bytes = C * col_b_bytes
    is_gemm = variant == "gemm"
    op_code = 0 if is_gemm else OPS.index(variant)

    tile_ty = np.ndarray[(TILE,), np.dtype[bf16]]
    k_add, k_mul = K.eltwise.add_sized(TILE), K.eltwise.mul_sized(TILE)
    k_silu, k_rms = K.activation.silu_sized(TILE), K.norm.rms_norm_eps(TILE)
    chunk = NELEM // ELT_COLS

    # host argument types: the gemm variant and the element-wise variants have different shapes (3 arguments each)
    if is_gemm:
        A_ty = np.ndarray[(M * K_dim,), np.dtype[bf16]]
        B_ty = np.ndarray[(total_b_bytes,), np.dtype[np.uint8]]
        C_ty = np.ndarray[(M * N_dim,), np.dtype[bf16]]
    else:
        A_ty = B_ty = C_ty = np.ndarray[(NELEM,), np.dtype[bf16]]

    @iron.jit
    def ovl(A_in: In, B_in: In, C_out: Out):
        # ---- GEMM (columns 0-3), A enters through the shims of columns 0-3 so columns 4-7 keep their shim DMAs
        of_a_in = [ObjectFifo(a_ty, depth=4, name=f"q8_ai_{r}") for r in range(R)]
        of_a_bc = [
            of_a_in[r].cons(depth=2).forward(tile=Tile(a_cols[r], 1), depth=2, to_stream=tap_tile_a, name=f"q8_ab_{r}")
            for r in range(R)
        ]
        of_b_in = [ObjectFifo(b_ty, depth=4, name=f"q8_bi_{c}") for c in range(C)]
        of_b_mem = [of_b_in[c].cons(depth=2).forward(tile=Tile(c, 1), depth=2, name=f"q8_bm_{c}") for c in range(C)]
        of_c_out = [[ObjectFifo(c2_ty, depth=DC, to_stream=tap_c1, name=f"q8_co_{c}_{pr}") for pr in range(2)] for c in range(C)]
        of_c_in = [[None] * R for _ in range(C)]
        for c in range(C):
            for pr in range(2):
                subs = of_c_out[c][pr].prod().join(
                    [0, MT * NT], tile=Tile(c, 1), depths=[DC, DC], obj_types=[c_ty, c_ty],
                    names=[f"q8_ci_{c}_{pr*2}", f"q8_ci_{c}_{pr*2+1}"],
                )
                of_c_in[c][pr * 2], of_c_in[c][pr * 2 + 1] = subs[0], subs[1]

        def gemm_body(oa, ob, oc, mm_fn, z_fn, ce_fn):
            ce_fn()
            for _ in range_(N_tiles_col):
                cts = oc.acquire(MB)
                for mb in range(MB):
                    z_fn(cts if MB == 1 else cts[mb])
                for _ in range_(K_tiles):
                    w = ob.acquire(1)
                    for mb in range(MB):
                        a = oa.acquire(1)
                        mm_fn(a, w, cts if MB == 1 else cts[mb])
                        oa.release(1)
                    ob.release(1)
                oc.release(MB)

        workers = [
            Worker(gemm_body, fn_args=[of_a_bc[r].cons(), of_b_mem[c].cons(), of_c_in[c][r].prod(), mm_k, z_k, ce_k], tile=Tile(c, 2 + r))
            for c in range(C) for r in range(R)
        ]
        # ---- element-wise cores on columns 4-7 (row 2)
        e1 = [ObjectFifo(tile_ty, name=f"e1_{i}") for i in range(ELT_COLS)]
        e2 = [ObjectFifo(tile_ty, name=f"e2_{i}") for i in range(ELT_COLS)]
        eo = [ObjectFifo(tile_ty, name=f"eo_{i}") for i in range(ELT_COLS)]
        rtps = [Buffer(np.ndarray[(1,), np.dtype[np.int32]], name=f"eop_{i}", use_write_rtp=True) for i in range(ELT_COLS)]
        tmp = [Buffer(tile_ty, name=f"etmp_{i}") for i in range(ELT_COLS)]

        def elt_body(f1, f2, fo, rtp, tm, add_fn, mul_fn, silu_fn, rms_fn):
            for _ in range_(ND):
                a = f1.acquire(1)
                b = f2.acquire(1)
                o = fo.acquire(1)
                op = rtp[0]
                with if_(op < 1) as i0:
                    add_fn(a, b, o, TILE)
                with else_(i0):
                    with if_(op < 2) as i1:
                        mul_fn(a, b, o, TILE)
                    with else_(i1):
                        with if_(op < 3) as i2:
                            silu_fn(a, o, TILE)
                        with else_(i2):
                            with if_(op < 4) as i3:
                                rms_fn(a, o, TILE, EPS)
                            with else_(i3):
                                silu_fn(a, tm, TILE)
                                mul_fn(tm, b, o, TILE)
                f1.release(1)
                f2.release(1)
                fo.release(1)

        workers += [
            Worker(elt_body, fn_args=[e1[i].cons(), e2[i].cons(), eo[i].prod(), rtps[i], tmp[i], k_add, k_mul, k_silu, k_rms], tile=Tile(C + i, 2))
            for i in range(ELT_COLS)
        ]

        a_hdls = [of_a_in[r].prod(tile=Tile(r, 0)) for r in range(R)]
        b_hdls = [of_b_in[c].prod(tile=Tile(c, 0)) for c in range(C)]
        c_hdls = [of_c_out[c][pr].cons(tile=Tile(c, 0)) for c in range(C) for pr in range(2)]
        e1h = [e1[i].prod(tile=Tile(C + i, 0)) for i in range(ELT_COLS)]
        e2h = [e2[i].prod(tile=Tile(C + i, 0)) for i in range(ELT_COLS)]
        eoh = [eo[i].cons(tile=Tile(C + i, 0)) for i in range(ELT_COLS)]
        etaps = [TensorAccessPattern([1, NELEM], chunk * i, [1, 1, 1, chunk], [0, 0, 0, 1]) for i in range(ELT_COLS)]

        def seq(A_t, B_t, C_t, *h):
            ahs = h[:R]; bhs = h[R:R + C]; chs = h[R + C:R + C + 2 * C]
            e1s = h[R + 3 * C:R + 3 * C + ELT_COLS]
            e2s = h[R + 3 * C + ELT_COLS:R + 3 * C + 2 * ELT_COLS]
            eos = h[R + 3 * C + 2 * ELT_COLS:]
            if not is_gemm:
                for r in rtps:
                    r[0] = op_code
            tg = TaskGroup()
            if is_gemm:
                for r in range(R):
                    tap_a = TensorAccessPattern([M * K_dim], (r * MT) * K_dim, [K_tiles, MB, MT, KT], [KT, 64 * K_dim, K_dim, 1])
                    for _ in range(N_tiles_col):
                        ahs[r].fill(A_t, tap=tap_a, group=tg)
                for c in range(C):
                    tap_w = TensorAccessPattern([total_b_bytes], c * col_b_bytes, [1, 1, N_tiles_col * K_tiles, Q8_TILE_BYTES], [1, 1, Q8_TILE_BYTES, 1])
                    bhs[c].fill(B_t, tap=tap_w, group=tg)
                    for pr in range(2):
                        row_off = pr * (2 * MT)
                        tap_c = TensorAccessPattern([M * N_dim], row_off * N_dim + c * N_col, [N_tiles_col, MB, 2 * MT, NT], [NT, 64 * N_dim, N_dim, 1])
                        chs[c * 2 + pr].drain(C_t, tap=tap_c, wait=True, group=tg)
            else:
                for i in range(ELT_COLS):
                    e1s[i].fill(A_t, etaps[i], group=tg)
                    e2s[i].fill(B_t, etaps[i], group=tg)
                for i in range(ELT_COLS):
                    eos[i].drain(C_t, etaps[i], wait=True, group=tg)
            tg.finish()

        rt = Runtime(seq, [A_ty, B_ty, C_ty, *a_hdls, *b_hdls, *c_hdls, *e1h, *e2h, *eoh])
        return Program(DEV, rt, workers=workers).resolve_program()

    return ovl


def elt_ref(op, a, b):
    a = a.astype(np.float32); b = b.astype(np.float32)
    silu = lambda x: x / (1 + np.exp(-x))
    if op == 0: return a + b
    if op == 1: return a * b
    if op == 2: return silu(a)
    if op == 3:
        x = a.reshape(-1, TILE)
        return (x / np.sqrt((x * x).mean(1, keepdims=True) + EPS)).reshape(-1)
    return silu(a) * b


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    mb = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    rng = np.random.default_rng(5)
    shas = {}
    # gemm
    rows = 64 * mb
    A = rng.normal(0, 0.5, (rows, 1024)).astype(bf16)
    W = rng.normal(0, 0.05, (1024, 1024)).astype(np.float32)
    Bp = E.pack_matrix_q8_bfp16(W, 1024, 1024)
    Ad, Bd, Cd = iron.tensor(A.reshape(-1), dtype=bf16), iron.tensor(Bp, dtype=np.uint8), iron.zeros(rows * 1024, dtype=bf16)
    hdl, _ = build("gemm", mb)(Ad, Bd, Cd)
    got = np.asarray(Cd.numpy() if hasattr(Cd, "numpy") else Cd).astype(np.float32).reshape(rows, 1024)
    ref = A.astype(np.float32) @ W
    cos = float((got * ref).sum() / np.sqrt((got ** 2).sum() * (ref ** 2).sum()))
    shas["gemm"] = hashlib.sha256(Path(hdl.xclbin_path).read_bytes()).hexdigest()[:16]
    shutil.copyfile(hdl.xclbin_path, out / "ovl.xclbin")
    shutil.copyfile(hdl.insts_path, out / "ovl_gemm.insts.bin")
    print(f"gemm: cos={cos:.5f} xclbin_sha={shas['gemm']}", flush=True)
    # element-wise variants
    X = rng.normal(0, 1.5, NELEM).astype(bf16)
    Y = rng.normal(0, 1.0, NELEM).astype(bf16)
    for code, name in enumerate(OPS):
        Xd, Yd, Zd = iron.tensor(X, dtype=bf16), iron.tensor(Y, dtype=bf16), iron.zeros(NELEM, dtype=bf16)
        hdl, _ = build(name, mb)(Xd, Yd, Zd)
        g = np.asarray(Zd.numpy() if hasattr(Zd, "numpy") else Zd).astype(np.float32)
        r = elt_ref(code, X, Y)
        cs = float((g * r).sum() / np.sqrt((g ** 2).sum() * (r ** 2).sum()))
        shas[name] = hashlib.sha256(Path(hdl.xclbin_path).read_bytes()).hexdigest()[:16]
        shutil.copyfile(hdl.insts_path, out / f"ovl_{name}.insts.bin")
        print(f"{name}: cos={cs:.5f} xclbin_sha={shas[name]}", flush=True)


if __name__ == "__main__":
    main()
