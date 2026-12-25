"""Probe: throughput of IRON's own flash MHA operator (online softmax, multi-pipeline, causal, d=64 only).

Run: ~/venv-npu/bin/python e14_vendor_mha_probe.py <heads> <seq> <pipelines> [d=64]
d=128 fails to build: the design assumes d == B_kv (V reuses the K fifo type, the O and V access
patterns are (B_q, B_kv)). Results in docs/NPU_ATTENTION_AND_H3.md.
"""
import sys
import numpy as np
from ml_dtypes import bfloat16
import aie.utils as aie_utils
from aie.utils.benchmark import run_iters
from iron.common import AIEContext
from iron.operators.mha.op import MHA
from iron.common import MLIROperator
def _pi(self):
    self.B_q = 64
    self.B_kv = 64
    MLIROperator.__init__(self, context=self.context)
MHA.__post_init__ = _pi
MHAx = MHA
H, S, d, pipes = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[4]) if len(sys.argv) > 4 else 64, int(sys.argv[3])
ctx = AIEContext(build_dir=__import__("pathlib").Path.home().joinpath("mha_build"))
op = MHAx(num_heads=H, seq_len=S, d=d, num_KV_heads=0, num_of_pipelines=pipes, context=ctx)
op.compile()
fn = op.get_callable()
T = aie_utils.DEFAULT_TENSOR_CLASS
rng = np.random.default_rng(1)
args = []
for spec in op.get_arg_spec():
    if spec.direction == "in":
        a = (rng.random(spec.shape) * 4 - 2).astype(bfloat16)
        args.append(T(a, dtype=a.dtype))
    else:
        args.append(T(spec.shape, dtype=spec.dtype))
b = run_iters(fn, *args, warmup=1, iters=3)
us = b.npu.avg_us
fl = 4.0 * S * S * d * H
print(f"vendor MHA H={H} S={S} d={d} pipes={pipes}: {us:.0f}us  {fl/(us*1e-6)/1e12:.2f} TFLOPS (full-matrix equivalent; causal does about half)", flush=True)