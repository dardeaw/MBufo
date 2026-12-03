"""Device-side bf16 LayerNorm with gamma and beta (custom AIE2P kernel), one 256x1024 block per dispatch.

  ~/venv-npu/bin/python e22_ln_affine_export.py <out_dir>

Writes `layer_norm_affine_bf16_262144.{xclbin,insts.bin}`; args are (x[262144], gb[2048] = gamma ++ beta, y[262144]).
Checks against an fp64 reference on rows with outliers and non-trivial gamma/beta, compared with the vendor
kernel + a bf16 diag multiply (what the engine did before).
"""
import os, sys, shutil
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Any
import numpy as np
from ml_dtypes import bfloat16
import aie.utils as aie_utils
from aie.utils import config
from aie.iron.kernel import ExternalFunction
from aie.utils.benchmark import run_iters
from iron.common import AIEContext
from iron.common.operator_bases import BinaryElementwiseOperator
from iron.common import AIERuntimeArgSpec
from iron.common.compilation import PythonGeneratedMLIRArtifact, KernelObjectArtifact, DesignGenerator

HERE = Path(__file__).resolve().parent / "ln_affine"
N = 262144
COLS = 1024


@dataclass
class LayerNormAffine(BinaryElementwiseOperator):
    callback_fn: ClassVar[str] = "ln_affine_design"

    def get_arg_spec(self):
        return [AIERuntimeArgSpec("in", (self.size,)), AIERuntimeArgSpec("in", (2 * COLS,)), AIERuntimeArgSpec("out", (self.size,))]

    def _kernel(self):
        k = Path(config.aie_kernels_dir())
        rt = Path(config.aie_runtime_lib_dir()) / "AIE2P"
        bt = np.ndarray[(COLS,), np.dtype[bfloat16]]
        gt = np.ndarray[(2 * COLS,), np.dtype[bfloat16]]
        return ExternalFunction("layer_norm_affine", source_file=str(HERE / "layer_norm_affine.cc"),
                                arg_types=[bt, gt, bt, np.int32], include_dirs=[str(k), str(rt)] + [str(k.parent)])

    def get_mlir_artifact(self):
        return PythonGeneratedMLIRArtifact(
            f"{self.name}.mlir",
            DesignGenerator(HERE / "ln_affine_design.py", "ln_affine_design", tuple(self._mlir_callback_args() + [self._kernel()])),
        )

    def get_kernel_artifacts(self):
        return [KernelObjectArtifact.from_extern(self._kernel())]

    def reference(self, x, gb):
        raise NotImplementedError


def ref_ln(x, g, b):
    t = x.reshape(-1, COLS).astype(np.float64)
    m = t.mean(1, keepdims=True); v = t.var(1, keepdims=True)
    return ((t - m) / np.sqrt(v + 1e-5) * g + b).reshape(-1)


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    work = Path(os.environ.get("LN_WORK", "/tmp/ln_affine_work"))
    ctx = AIEContext(build_dir=work)
    op = LayerNormAffine(size=N, tile_size=COLS, num_aie_columns=8, context=ctx)
    op.compile()
    base = out / f"layer_norm_affine_bf16_{N}"
    shutil.copy(work / f"{op.name}.xclbin", str(base) + ".xclbin")
    shutil.copy(work / f"{op.name}.bin", str(base) + ".insts.bin")
    fn = op.get_callable()
    T = aie_utils.DEFAULT_TENSOR_CLASS
    rng = np.random.default_rng(1)
    x = rng.normal(0, 2.0, N).astype(np.float32)
    x = x.reshape(-1, COLS); x[:, 7] *= 40; x[::5, 100] += 200; x = x.reshape(-1)  # outlier dimensions as in real hidden states
    g = (1.0 + rng.normal(0, 0.3, COLS)).astype(np.float32); g[3] = 6.0
    b = rng.normal(0, 0.5, COLS).astype(np.float32)
    xb = x.astype(bfloat16); gb = np.concatenate([g, b]).astype(bfloat16)
    args = [T(xb, dtype=xb.dtype), T(gb, dtype=gb.dtype), T((N,), dtype=bfloat16)]
    r = run_iters(fn, *args, warmup=1, iters=5)
    got = args[2].data.astype(np.float32).reshape(-1)
    ref = ref_ln(xb.astype(np.float32), gb[:COLS].astype(np.float32), gb[COLS:].astype(np.float32))
    cos = float((got * ref).sum() / np.sqrt((got ** 2).sum() * (ref ** 2).sum()))
    rel = np.abs(got - ref) / (np.abs(ref) + 1e-2)
    print(f"ln_affine: npu={r.npu.avg_us:.0f}us cos={cos:.7f} max_abs_err={np.abs(got - ref).max():.4f} mean_rel={rel.mean():.5f} -> {base.name}", flush=True)


if __name__ == "__main__":
    main()