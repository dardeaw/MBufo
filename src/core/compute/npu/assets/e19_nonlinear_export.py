"""Device-side bf16 GELU (tanh) and LayerNorm (no affine) from IRON, one 256x1024 block per dispatch.

  ~/venv-npu/bin/python e19_nonlinear_export.py <out_dir>

Writes `gelu_bf16_262144` and `layer_norm_bf16_262144` (.xclbin + .insts.bin) and checks each against numpy.
Every 1024-element line of the block is one row of the device activation layout, so LayerNorm normalizes rows.
"""
import os, sys, shutil
from pathlib import Path
import numpy as np
from ml_dtypes import bfloat16
import aie.utils as aie_utils
from aie.utils.benchmark import run_iters
from iron.common import AIEContext
from iron.operators.gelu.op import GELU
from iron.operators.layer_norm.op import LayerNorm

N = 262144


def check(name, op, ctx_dir, out, ref_fn, scale):
    op.compile()
    base = out / f"{name}_{N}"
    shutil.copy(ctx_dir / f"{op.name}.xclbin", str(base) + ".xclbin")
    shutil.copy(ctx_dir / f"{op.name}.bin", str(base) + ".insts.bin")
    fn = op.get_callable()
    T = aie_utils.DEFAULT_TENSOR_CLASS
    rng = np.random.default_rng(1)
    x = (rng.normal(0, scale, N)).astype(bfloat16)
    args = [T(x, dtype=x.dtype), T((N,), dtype=bfloat16)]
    r = run_iters(fn, *args, warmup=1, iters=5)
    got = args[1].data.astype(np.float32)
    ref = ref_fn(x.astype(np.float64))
    err = np.abs(got - ref)
    print(f"{name}: npu={r.npu.avg_us:.0f}us max_abs_err={err.max():.4f} mean_abs_err={err.mean():.5f} -> {base.name}", flush=True)


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    work = Path(os.environ.get("NL_WORK", "/tmp/nonlinear_work"))
    ctx = AIEContext(build_dir=work / "gelu")
    op = GELU(size=N, num_aie_columns=8, num_channels=1, tile_size=1024, context=ctx)
    check("gelu_bf16", op, work / "gelu", out, lambda t: 0.5 * t * (1 + np.tanh(0.7978845608028654 * (t + 0.044715 * t ** 3))), 2.0)
    ctx = AIEContext(build_dir=work / "ln")
    op = LayerNorm(size=N, num_aie_columns=8, num_channels=1, tile_size=1024, context=ctx)
    check("layer_norm_bf16", op, work / "ln", out, lambda t: ((t.reshape(-1, 1024) - t.reshape(-1, 1024).mean(1, keepdims=True)) / np.sqrt(t.reshape(-1, 1024).var(1, keepdims=True) + 1e-5)).reshape(-1), 2.0)


if __name__ == "__main__":
    main()