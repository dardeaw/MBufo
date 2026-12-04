"""Device-side top-64 over a bf16 vector (custom AIE2P kernel, one core): the heavy part of top-k / top-p sampling.

  ~/venv-npu/bin/python e30_topk_export.py <out_dir>

Writes `argmax_bf16_<N>` (.xclbin + .insts.bin) for N = 152064 (Qwen3 vocabulary padded to 256) and checks it against
numpy on random logits, on ties, and with the maximum in the first and last tile. Args: (x[N] bf16, state[4] int32);
state[0] = index of the first maximum, state[1] = the maximum as float bits.
"""
import os, sys, shutil
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar
import numpy as np
from ml_dtypes import bfloat16
import aie.utils as aie_utils
from aie.utils import config
from aie.iron.kernel import ExternalFunction
from aie.utils.benchmark import run_iters
from iron.common import AIEContext, AIERuntimeArgSpec
from iron.common.operator_bases import BinaryElementwiseOperator
from iron.common.compilation import PythonGeneratedMLIRArtifact, KernelObjectArtifact, DesignGenerator

HERE = Path(__file__).resolve().parent / "topk"
DEVICE = os.environ.get("TOPK_LAYOUT") == "device"
TILE = 1024 if DEVICE else 256


@dataclass
class TopK(BinaryElementwiseOperator):
    callback_fn: ClassVar[str] = "topk_design"

    def get_arg_spec(self):
        return [AIERuntimeArgSpec("in", ((self.size // TILE) * 262144 if DEVICE else self.size,)), AIERuntimeArgSpec("out", (132,), np.int32)]

    def _kernel(self):
        k = Path(config.aie_kernels_dir())
        rt = Path(config.aie_runtime_lib_dir()) / "AIE2P"
        bt = np.ndarray[(TILE,), np.dtype[bfloat16]]
        st = np.ndarray[(132,), np.dtype[np.int32]]
        return ExternalFunction("topk_step", source_file=str(HERE / "topk.cc"),
                                arg_types=[bt, st, np.int32, np.int32], include_dirs=[str(k), str(rt)] + [str(k.parent)])

    def get_mlir_artifact(self):
        return PythonGeneratedMLIRArtifact(
            f"{self.name}.mlir",
            DesignGenerator(HERE / "topk_design.py", "topk_design", tuple(self._mlir_callback_args() + [self._kernel()])),
        )

    def get_kernel_artifacts(self):
        return [KernelObjectArtifact.from_extern(self._kernel())]

    def reference(self, x):
        raise NotImplementedError


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    work = Path(os.environ.get("TOPK_WORK", "/tmp/topk_work"))
    n = int(sys.argv[2]) if len(sys.argv) > 2 else (152576 if DEVICE else 152064)
    ctx = AIEContext(build_dir=work)
    op = TopK(size=n, tile_size=TILE, num_aie_columns=1, context=ctx)
    op.compile()
    base = out / (f"topk64_dev_bf16_{n}" if DEVICE else f"topk64_bf16_{n}")
    shutil.copy(work / f"{op.name}.xclbin", str(base) + ".xclbin")
    shutil.copy(work / f"{op.name}.bin", str(base) + ".insts.bin")
    fn = op.get_callable()
    T = aie_utils.DEFAULT_TENSOR_CLASS
    rng = np.random.default_rng(2)
    cases = []
    for _ in range(4):
        cases.append(rng.normal(0, 3, n).astype(bfloat16))
    x = np.full(n, -5, dtype=np.float32); x[0] = 7; cases.append(x.astype(bfloat16))              # first element
    x = np.full(n, -5, dtype=np.float32); x[n - 1] = 7; cases.append(x.astype(bfloat16))          # last element
    x = np.full(n, -5, dtype=np.float32); x[[300, 5000, 90000]] = 7; cases.append(x.astype(bfloat16))  # ties
    bad = 0
    for i, x in enumerate(cases):
        if DEVICE:  # place the vector as row 0 of a device matrix: 1024 elements at the start of each 256x1024 block
            xd = np.zeros((n // TILE) * 262144, dtype=bfloat16)
            for s_ in range(n // TILE):
                xd[s_ * 262144: s_ * 262144 + TILE] = x[s_ * TILE:(s_ + 1) * TILE]
            args = [T(xd, dtype=xd.dtype), T((132,), dtype=np.int32)]
        else:
            args = [T(x, dtype=x.dtype), T((132,), dtype=np.int32)]
        r = run_iters(fn, *args, warmup=0, iters=1)
        st = args[1].data.reshape(-1)
        got_i = st[:64].astype(np.int64)
        got_v = st[64:128].view(np.float32)
        xf = x.astype(np.float32)
        order = np.lexsort((np.arange(n), -xf))[:64]   # value descending, lower index first on ties
        ok = np.array_equal(got_i, order) and np.array_equal(got_v, xf[order])
        bad += not ok
        print(f"case {i}: {'ok' if ok else 'MISMATCH'} npu={r.npu.avg_us:.0f}us", flush=True)
    print(f"topk n={n}: mismatches {bad} -> {base.name}", flush=True)


if __name__ == "__main__":
    main()