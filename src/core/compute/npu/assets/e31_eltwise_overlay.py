"""Element-wise overlay prototype: ONE hardware image, many ops, selected per dispatch through an RTP written by the
instruction stream (the xclbin bytes stay identical, only the instruction stream differs).

  ~/venv-npu/bin/python e31_eltwise_overlay.py <out_dir>

Core (8 columns x 1 core, tile 1024 bf16, 256x1024 block = 32 tiles per core): inputs in1, in2, output out.
Ops: 0 add (in1+in2), 1 mul (in1*in2), 2 silu(in1), 3 rms_norm(in1) eps 1e-6, 4 swiglu = silu(in1)*in2 (two kernel calls).
Unary ops ignore in2 (the stream still carries it; that costs bandwidth but keeps one dataflow).
Writes ovl_elt_<op>.insts.bin and ovl_elt.xclbin (the shared image) and checks every op against numpy and
that all xclbin variants are byte-identical.
"""
import hashlib, shutil, sys
from pathlib import Path
import numpy as np
from ml_dtypes import bfloat16
import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.helpers.dialects.scf import if_, else_
from aie.iron import Buffer, In, Out, kernels as K
from aie.iron.controlflow import range_
from aie.iron.dataflow import ObjectFifo
from aie.iron.program import Program
from aie.iron.runtime import Runtime, TaskGroup
from aie.iron.worker import Worker
from aie.utils import get_current_device

DEV = get_current_device()
iron.set_current_device(DEV)
bf16 = bfloat16
COLS, TILE, NELEM = 8, 1024, 262144
ND = NELEM // (COLS * TILE)  # tiles per core
OPS = ["add", "mul", "silu", "rms", "swiglu"]
EPS = 1e-6


def build(op_code: int):
    tile_ty = np.ndarray[(TILE,), np.dtype[bf16]]
    tensor_ty = np.ndarray[(NELEM,), np.dtype[bf16]]
    k_add, k_mul = K.eltwise.add_sized(TILE), K.eltwise.mul_sized(TILE)
    k_silu = K.activation.silu_sized(TILE)
    k_rms = K.norm.rms_norm_eps(TILE)
    chunk = NELEM // COLS

    @iron.jit
    def ovl(A: In, B: In, C: Out):
        of1 = [ObjectFifo(tile_ty, name=f"o1_{i}") for i in range(COLS)]
        of2 = [ObjectFifo(tile_ty, name=f"o2_{i}") for i in range(COLS)]
        ofo = [ObjectFifo(tile_ty, name=f"oo_{i}") for i in range(COLS)]
        rtps = [Buffer(np.ndarray[(1,), np.dtype[np.int32]], name=f"op_{i}", use_write_rtp=True) for i in range(COLS)]
        tmp = [Buffer(tile_ty, name=f"tmp_{i}") for i in range(COLS)]

        def body(f1, f2, fo, rtp, tm, add_fn, mul_fn, silu_fn, rms_fn):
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

        workers = [
            Worker(body, fn_args=[of1[i].cons(), of2[i].cons(), ofo[i].prod(), rtps[i], tmp[i], k_add, k_mul, k_silu, k_rms])
            for i in range(COLS)
        ]
        taps = [TensorAccessPattern([1, NELEM], chunk * i, [1, 1, 1, chunk], [0, 0, 0, 1]) for i in range(COLS)]

        def seq(A_t, B_t, C_t, *h):
            p1, p2, co = h[:COLS], h[COLS:2 * COLS], h[2 * COLS:]
            for r in rtps:
                r[0] = op_code
            tg = TaskGroup()
            for i in range(COLS):
                p1[i].fill(A_t, taps[i], group=tg)
                p2[i].fill(B_t, taps[i], group=tg)
            for i in range(COLS):
                co[i].drain(C_t, taps[i], wait=True, group=tg)
            tg.finish()

        rt = Runtime(seq, [tensor_ty, tensor_ty, tensor_ty, *[f.prod() for f in of1], *[f.prod() for f in of2], *[f.cons() for f in ofo]])
        return Program(DEV, rt, workers=workers).resolve_program()

    return ovl


def ref(op, a, b):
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
    rng = np.random.default_rng(5)
    A = rng.normal(0, 1.5, NELEM).astype(bf16)
    B = rng.normal(0, 1.0, NELEM).astype(bf16)
    shas = {}
    for code, name in enumerate(OPS):
        fn = build(code)
        Ad, Bd = iron.tensor(A, dtype=bf16), iron.tensor(B, dtype=bf16)
        Cd = iron.zeros(NELEM, dtype=bf16)
        hdl, _ = fn(Ad, Bd, Cd)
        got = np.asarray(Cd.numpy() if hasattr(Cd, "numpy") else Cd).astype(np.float32)
        r = ref(code, A, B)
        cos = float((got * r).sum() / np.sqrt((got ** 2).sum() * (r ** 2).sum()))
        err = float(np.abs(got - r).max())
        sha = hashlib.sha256(Path(hdl.xclbin_path).read_bytes()).hexdigest()[:16]
        shas[name] = sha
        shutil.copyfile(hdl.insts_path, out / f"ovl_elt_{name}.insts.bin")
        shutil.copyfile(hdl.xclbin_path, out / f"ovl_elt_{name}.xclbin")
        if code == 0:
            shutil.copyfile(hdl.xclbin_path, out / "ovl_elt.xclbin")
        print(f"{name}: cos={cos:.5f} max_abs_err={err:.4f} xclbin_sha={sha}", flush=True)
    print("xclbin identical across ops:", len(set(shas.values())) == 1)


if __name__ == "__main__":
    main()
