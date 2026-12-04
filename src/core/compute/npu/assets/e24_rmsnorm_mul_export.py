"""Device-side bf16 weighted RMSNorm (eps 1e-6; rows of 1024 and of 128 for per-head QK-norm) and elementwise mul
(SwiGLU gate), IRON vendor operators.

  ~/venv-npu/bin/python e24_rmsnorm_mul_export.py <out_dir>

Writes `rms_norm_bf16_262144` (rows of 1024), `rms_norm_bf16_hd128_262144` (rows of 128) and `mul_bf16_262144`
(.xclbin + .insts.bin) and checks each vs numpy. RMSNorm args: in, weight[width], out.
"""
import os, sys, shutil
from pathlib import Path
import numpy as np
from ml_dtypes import bfloat16
import aie.utils as aie_utils
from aie.utils.benchmark import run_iters
from iron.common import AIEContext
from iron.operators.rms_norm.op import RMSNorm
from iron.operators.elementwise_mul.op import ElementwiseMul

N = 262144


def export(name, op, work, out):
    op.compile()
    base = out / f"{name}_{N}"
    shutil.copy(work / f"{op.name}.xclbin", str(base) + ".xclbin")
    shutil.copy(work / f"{op.name}.bin", str(base) + ".insts.bin")
    return base


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    work = Path(os.environ.get("RMS_WORK", "/tmp/rms_mul_work"))
    T = aie_utils.DEFAULT_TENSOR_CLASS
    rng = np.random.default_rng(1)

    for width, name in ((1024, "rms_norm_bf16"), (128, "rms_norm_bf16_hd128")):
        ctx = AIEContext(build_dir=work / name)
        op = RMSNorm(size=N, num_aie_columns=8, num_channels=1, tile_size=width, weighted=True, epsilon=1e-6, context=ctx)
        base = export(name, op, work / name, out)
        x = rng.normal(0, 2, N).astype(bfloat16); w = rng.normal(1, 0.3, width).astype(bfloat16)
        args = [T(x, dtype=x.dtype), T(w, dtype=w.dtype), T((N,), dtype=bfloat16)]
        r = run_iters(op.get_callable(), *args, warmup=1, iters=5)
        got = args[2].data.astype(np.float32).reshape(-1, width)
        xf = x.astype(np.float64).reshape(-1, width)
        ref = xf / np.sqrt((xf * xf).mean(1, keepdims=True) + 1e-6) * w.astype(np.float64)
        cos = float((got * ref).sum() / np.sqrt((got ** 2).sum() * (ref ** 2).sum()))
        print(f"{name}: npu={r.npu.avg_us:.0f}us max_abs_err={np.abs(got - ref).max():.4f} cos={cos:.6f} -> {base.name}", flush=True)

    ctx = AIEContext(build_dir=work / "mul")
    op = ElementwiseMul(size=N, tile_size=1024, num_aie_columns=8, context=ctx)
    base = export("mul_bf16", op, work / "mul", out)
    a = rng.normal(0, 1, N).astype(bfloat16); b = rng.normal(0, 1, N).astype(bfloat16)
    args = [T(a, dtype=a.dtype), T(b, dtype=b.dtype), T((N,), dtype=bfloat16)]
    r = run_iters(op.get_callable(), *args, warmup=1, iters=5)
    got = args[2].data.astype(np.float32)
    ref = a.astype(np.float32) * b.astype(np.float32)
    print(f"mul: npu={r.npu.avg_us:.0f}us max_abs_err={np.abs(got-ref).max():.4f} -> {base.name}", flush=True)


if __name__ == "__main__":
    main()