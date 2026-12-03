"""Device-side bf16 tanh, sigmoid and SiLU (IRON), one 256x1024 block per dispatch.

  ~/venv-npu/bin/python e23_activations_export.py <out_dir>

Writes `tanh_bf16_262144`, `sigmoid_bf16_262144`, `silu_bf16_262144` (.xclbin + .insts.bin) and checks each against numpy.
"""
import os, sys, shutil
from pathlib import Path
import numpy as np
from ml_dtypes import bfloat16
import aie.utils as aie_utils
from aie.utils.benchmark import run_iters
from iron.common import AIEContext
from iron.operators.tanh.op import Tanh
from iron.operators.sigmoid.op import Sigmoid
from iron.operators.silu.op import SiLU

N = 262144


def check(name, op, ctx_dir, out, ref_fn, scale):
    op.compile()
    base = out / f"{name}_{N}"
    shutil.copy(ctx_dir / f"{op.name}.xclbin", str(base) + ".xclbin")
    shutil.copy(ctx_dir / f"{op.name}.bin", str(base) + ".insts.bin")
    fn = op.get_callable()
    T = aie_utils.DEFAULT_TENSOR_CLASS
    rng = np.random.default_rng(1)
    x = rng.normal(0, scale, N).astype(bfloat16)
    args = [T(x, dtype=x.dtype), T((N,), dtype=bfloat16)]
    r = run_iters(fn, *args, warmup=1, iters=5)
    got = args[1].data.astype(np.float32)
    ref = ref_fn(x.astype(np.float64))
    err = np.abs(got - ref)
    print(f"{name}: npu={r.npu.avg_us:.0f}us max_abs_err={err.max():.4f} mean_abs_err={err.mean():.5f} -> {base.name}", flush=True)


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    work = Path(os.environ.get("ACT_WORK", "/tmp/activations_work"))
    for name, cls, ref in (
        ("tanh_bf16", Tanh, np.tanh),
        ("sigmoid_bf16", Sigmoid, lambda t: 1 / (1 + np.exp(-t))),
        ("silu_bf16", SiLU, lambda t: t / (1 + np.exp(-t))),
    ):
        ctx = AIEContext(build_dir=work / name)
        kw = {} if cls is SiLU else {"num_channels": 1}  # SiLU fixes one channel
        op = cls(size=N, num_aie_columns=8, tile_size=1024, context=ctx, **kw)
        check(name, op, work / name, out, ref, 2.0)


if __name__ == "__main__":
    main()