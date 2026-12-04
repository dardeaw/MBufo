"""Device-side bf16 weighted RMSNorm over rows wider than one slice (2048, 3072, 4096 ...), device layout, one 256-row chunk.

  ~/venv-npu/bin/python e28_rms_xslice_export.py <out_dir> [slices ...]   (default 2 3 4)

Writes `rms_norm_x<slices>_bf16` (.xclbin + .insts.bin); args (chunk region [slices x 256 x 1024], weight[slices*1024], out
region). eps 1e-6. Checked against numpy with the data laid out as a device matrix.
"""
import os, sys, shutil
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from ml_dtypes import bfloat16
import aie.utils as aie_utils
from aie.iron.kernels import eltwise, norm
from aie.utils.benchmark import run_iters
from iron.common import AIEContext, AIERuntimeArgSpec, MLIROperator
from iron.common.compilation import PythonGeneratedMLIRArtifact, KernelObjectArtifact, DesignGenerator

HERE = Path(__file__).resolve().parent / "rms_xslice"
BLK = 262144


@dataclass
class RmsXSlice(MLIROperator):
    slices: int
    context: object = field(default=None, repr=False)

    def __post_init__(self):
        MLIROperator.__init__(self, context=self.context)

    def _kernels(self):
        w = self.slices * 1024
        return {"rms_norm_kernel": norm.rms_norm_eps(w), "eltwise_mul_kernel": eltwise.mul_sized(w)}

    def get_arg_spec(self):
        return [AIERuntimeArgSpec("in", (self.slices * BLK,)), AIERuntimeArgSpec("in", (self.slices * 1024,)),
                AIERuntimeArgSpec("out", (self.slices * BLK,))]

    def get_mlir_artifact(self):
        return PythonGeneratedMLIRArtifact(
            f"{self.name}.mlir",
            DesignGenerator(HERE / "rms_xslice_design.py", "rms_xslice_design",
                            (aie_utils.get_current_device(), self.slices, 1e-6), self._kernels()),
        )

    def get_kernel_artifacts(self):
        return [KernelObjectArtifact.from_extern(k) for k in self._kernels().values()]


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    work0 = Path(os.environ.get("RMSX_WORK", "/tmp/rmsx_work"))
    T = aie_utils.DEFAULT_TENSOR_CLASS
    rng = np.random.default_rng(6)
    for S in [int(a) for a in sys.argv[2:]] or [2, 3, 4]:
        work = work0 / f"s{S}"
        ctx = AIEContext(build_dir=work)
        op = RmsXSlice(slices=S, context=ctx)
        op.compile()
        base = out / f"rms_norm_x{S}_bf16"
        shutil.copy(work / f"{op.name}.xclbin", str(base) + ".xclbin")
        shutil.copy(work / f"{op.name}.bin", str(base) + ".insts.bin")
        x = rng.normal(0, 2, (256, S * 1024)).astype(np.float32)
        x[:, 5] *= 30
        xb = x.astype(bfloat16)
        wt = rng.normal(1, 0.3, S * 1024).astype(bfloat16)
        dev_in = np.zeros(S * BLK, dtype=bfloat16)  # [slice][256 x 1024]
        for s in range(S):
            dev_in[s * BLK:(s + 1) * BLK] = xb[:, s * 1024:(s + 1) * 1024].reshape(-1)
        args = [T(dev_in, dtype=bfloat16), T(wt, dtype=bfloat16), T((S * BLK,), dtype=bfloat16)]
        r = run_iters(op.get_callable(), *args, warmup=1, iters=3)
        o = args[2].data.astype(np.float32).reshape(S, 256, 1024).transpose(1, 0, 2).reshape(256, S * 1024)
        xf = xb.astype(np.float64)
        ref = xf / np.sqrt((xf * xf).mean(1, keepdims=True) + 1e-6) * wt.astype(np.float64)
        cos = float((o * ref).sum() / np.sqrt((o ** 2).sum() * (ref ** 2).sum()))
        print(f"rms_norm_x{S}: npu={r.npu.avg_us:.0f}us max_abs_err={np.abs(o - ref).max():.4f} cos={cos:.6f} -> {base.name}", flush=True)


if __name__ == "__main__":
    main()