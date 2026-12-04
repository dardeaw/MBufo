"""Device-side bf16 RoPE (IRON, HF two-halves) for one 256x1024 activation block: 256 positions x (1024/head_dim) heads.

  ~/venv-npu/bin/python e25_rope_export.py <out_dir>

Writes `rope_bf16_hd<D>_262144` for head_dim 128 and 64. Args: x block, angles (256 rows of interleaved cos,sin x head_dim/2), out.
"""
import os, sys, shutil
from pathlib import Path
import numpy as np
from ml_dtypes import bfloat16
import aie.utils as aie_utils
from aie.utils.benchmark import run_iters
from iron.common import AIEContext
from iron.operators.rope.op import RoPE

POS = 256


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    work = Path(os.environ.get("ROPE_WORK", "/tmp/rope_work"))
    T = aie_utils.DEFAULT_TENSOR_CLASS
    rng = np.random.default_rng(3)
    for hd in (128, 64):
        rows = POS * (1024 // hd)
        ctx = AIEContext(build_dir=work / f"hd{hd}")
        op = RoPE(rows=rows, cols=hd, angle_rows=POS, num_aie_columns=8, method_type=0, context=ctx)
        op.compile()
        base = out / f"rope_bf16_hd{hd}_262144"
        shutil.copy(work / f"hd{hd}" / f"{op.name}.xclbin", str(base) + ".xclbin")
        shutil.copy(work / f"hd{hd}" / f"{op.name}.bin", str(base) + ".insts.bin")
        x = rng.normal(0, 2, (rows, hd)).astype(bfloat16)
        th = rng.uniform(0, 6.28, (POS, hd // 2))
        ang = np.empty((POS, hd), dtype=np.float32)
        ang[:, 0::2] = np.cos(th); ang[:, 1::2] = np.sin(th)
        ang = ang.astype(bfloat16)
        args = [T(x, dtype=x.dtype), T(ang, dtype=ang.dtype), T((rows, hd), dtype=bfloat16)]
        r = run_iters(op.get_callable(), *args, warmup=1, iters=5)
        got = args[2].data.astype(np.float32).reshape(rows, hd)
        rep = rows // POS
        c = np.repeat(ang[:, 0::2].astype(np.float32), rep, 0); sn = np.repeat(ang[:, 1::2].astype(np.float32), rep, 0)
        xf = x.astype(np.float32); h = hd // 2
        ref = np.concatenate([xf[:, :h] * c - xf[:, h:] * sn, xf[:, h:] * c + xf[:, :h] * sn], 1)
        print(f"rope hd={hd}: npu={r.npu.avg_us:.0f}us max_abs_err={np.abs(got-ref).max():.4f} -> {base.name}", flush=True)


if __name__ == "__main__":
    main()