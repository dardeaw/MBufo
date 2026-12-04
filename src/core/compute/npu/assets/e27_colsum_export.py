"""Device-side mean pooling over rows (custom AIE2P kernel): scaled column sum of `chunks` x 256 rows, one slice.

  ~/venv-npu/bin/python e27_colsum_export.py <out_dir>

Writes `colsum_c<chunks>_bf16` for chunks 1, 2, 4, 8 (256 to 2048 rows); args (matrix region, scale[1024] = 1/n, out[1024]).
Rows past n must be zero (the host clears them). Checked against numpy.
"""
import os, sys, shutil
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from ml_dtypes import bfloat16
import aie.utils as aie_utils
from aie.utils import config
from aie.iron.kernel import ExternalFunction
from aie.utils.benchmark import run_iters
from iron.common import AIEContext, AIERuntimeArgSpec, MLIROperator
from iron.common.compilation import PythonGeneratedMLIRArtifact, KernelObjectArtifact, DesignGenerator

HERE = Path(__file__).resolve().parent / "colsum"


@dataclass
class ColSum(MLIROperator):
    chunks: int
    context: object = field(default=None, repr=False)

    def __post_init__(self):
        MLIROperator.__init__(self, context=self.context)

    def get_arg_spec(self):
        return [AIERuntimeArgSpec("in", (self.chunks * 262144,)), AIERuntimeArgSpec("in", (1024,)), AIERuntimeArgSpec("out", (1024,))]

    def _kernel(self):
        k = Path(config.aie_kernels_dir())
        rt = Path(config.aie_runtime_lib_dir()) / "AIE2P"
        bt = np.ndarray[(1024,), np.dtype[bfloat16]]
        return ExternalFunction("colsum_step", source_file=str(HERE / "colsum.cc"),
                                arg_types=[bt, bt, bt, np.int32, np.int32], include_dirs=[str(k), str(rt)] + [str(k.parent)])

    def get_mlir_artifact(self):
        return PythonGeneratedMLIRArtifact(
            f"{self.name}.mlir",
            DesignGenerator(HERE / "colsum_design.py", "colsum_design", (aie_utils.get_current_device(), self.chunks, self._kernel())),
        )

    def get_kernel_artifacts(self):
        return [KernelObjectArtifact.from_extern(self._kernel())]


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    work0 = Path(os.environ.get("COLSUM_WORK", "/tmp/colsum_work"))
    T = aie_utils.DEFAULT_TENSOR_CLASS
    rng = np.random.default_rng(4)
    for chunks in (1, 2, 4, 8):
        work = work0 / f"c{chunks}"
        ctx = AIEContext(build_dir=work)
        op = ColSum(chunks=chunks, context=ctx)
        op.compile()
        base = out / f"colsum_c{chunks}_bf16"
        shutil.copy(work / f"{op.name}.xclbin", str(base) + ".xclbin")
        shutil.copy(work / f"{op.name}.bin", str(base) + ".insts.bin")
        n = chunks * 256 - 37  # rows past n are zero
        x = rng.normal(0.3, 2, (chunks * 256, 1024)).astype(np.float32); x[n:] = 0
        xb = x.astype(bfloat16)
        sc = np.full(1024, 1.0 / n, dtype=np.float32).astype(bfloat16)
        args = [T(xb.reshape(-1), dtype=bfloat16), T(sc, dtype=bfloat16), T((1024,), dtype=bfloat16)]
        r = run_iters(op.get_callable(), *args, warmup=1, iters=3)
        got = args[2].data.astype(np.float32)
        ref = xb.astype(np.float32).sum(0) / n
        print(f"colsum chunks={chunks}: npu={r.npu.avg_us:.0f}us max_abs_err={np.abs(got-ref).max():.4f} cos={float(got@ref/np.linalg.norm(got)/np.linalg.norm(ref)):.6f} -> {base.name}", flush=True)


if __name__ == "__main__":
    main()