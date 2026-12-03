"""Device-side elementwise bf16 add (IRON's ElementwiseAdd operator) for the GEMM K-block sums.

  ~/venv-npu/bin/python e17_eltwise_add_export.py <out_dir> <elements> [<elements> ...]

Writes `add_bf16_<elements>.{xclbin,insts.bin}` and, as a check, runs the kernel once and prints the NPU time and the
maximum difference to numpy. `elements` must be a multiple of 8 columns x tile_size (1024).
"""
import os, sys, shutil
from pathlib import Path
import numpy as np
from ml_dtypes import bfloat16
import aie.utils as aie_utils
from aie.utils.benchmark import run_iters
from iron.common import AIEContext
from iron.operators.elementwise_add.op import ElementwiseAdd


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    work = Path(os.environ.get("ADD_WORK", "/tmp/eltwise_add_work"))
    for n in (int(x) for x in sys.argv[2:]):
        ctx = AIEContext(build_dir=work / f"n{n}")
        op = ElementwiseAdd(size=n, tile_size=1024, num_aie_columns=8, context=ctx)
        op.compile()
        build = work / f"n{n}"
        base = out / f"add_bf16_{n}"
        shutil.copy(build / f"{op.name}.xclbin", str(base) + ".xclbin")
        shutil.copy(build / f"{op.name}.bin", str(base) + ".insts.bin")
        fn = op.get_callable()
        T = aie_utils.DEFAULT_TENSOR_CLASS
        rng = np.random.default_rng(1)
        a = rng.normal(0, 1, n).astype(bfloat16); b = rng.normal(0, 1, n).astype(bfloat16)
        args = [T(a, dtype=a.dtype), T(b, dtype=b.dtype), T((n,), dtype=bfloat16)]
        r = run_iters(fn, *args, warmup=1, iters=5)
        got = args[2].data.astype(np.float32)
        err = float(np.abs(got - (a.astype(np.float32) + b.astype(np.float32))).max())
        print(f"add n={n}: npu={r.npu.avg_us:.0f}us max_abs_err_vs_fp32={err:.4f} -> {base.name}", flush=True)


if __name__ == "__main__":
    main()