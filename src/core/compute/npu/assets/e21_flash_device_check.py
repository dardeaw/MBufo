"""Check the device-layout flash attention (FLASH_LAYOUT=device) against numpy, outside the C++ runtime.

  FLASH_D=64 FLASH_LAYOUT=device ~/venv-npu/bin/python e21_flash_device_check.py <heads> <seq>

Q, K, V and O are [S_pad x heads*d] bf16 matrices in the device activation layout (256-row chunks, 1024-column
slices, each slice a contiguous 256 x 1024 block).
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from ml_dtypes import bfloat16
import e15_flash_mha_d128 as F


def to_dev(m):  # [rows, cols] -> flat device layout
    rows, cols = m.shape
    ch, sl = rows // 256, cols // 1024
    return m.reshape(ch, 256, sl, 1024).transpose(0, 2, 1, 3).reshape(-1)


def from_dev(flat, rows, cols):
    ch, sl = rows // 256, cols // 1024
    return flat.reshape(ch, sl, 256, 1024).transpose(0, 2, 1, 3).reshape(rows, cols)


def main():
    H, S = int(sys.argv[1]), int(sys.argv[2])
    d = F.D
    work = Path(os.environ.get("MHA_WORK", "/tmp/flash_dev_check"))
    op, _ = F.build_op(H, S, 8, 0, work)
    import aie.utils as aie_utils
    from aie.utils.benchmark import run_iters
    fn = op.get_callable()
    T = aie_utils.DEFAULT_TENSOR_CLASS
    rng = np.random.default_rng(1)
    S_pad = op._calculate_seq_padding(S, 8)
    cols = (H * d + 1023) // 1024 * 1024  # device matrices are padded to whole 1024-column slices (zeros beyond H*d)
    def mk(scale):
        m = np.zeros((S_pad, cols), dtype=np.float32)
        m[:S, :H * d] = rng.normal(0, scale, (S, H * d))
        return m.astype(bfloat16)
    Q, K, V = mk(2.0), mk(2.0), mk(1.0)
    spec = op.get_arg_spec()
    args = [T(to_dev(Q), dtype=bfloat16), T(to_dev(K), dtype=bfloat16), T(to_dev(V), dtype=bfloat16),
            T(np.zeros(S_pad * cols, dtype=bfloat16), dtype=bfloat16)]  # O is a full 1024-wide device matrix (spec shape is H*d wide)
    run_iters(fn, *args, warmup=1, iters=2)
    O = from_dev(args[3].data, S_pad, cols).astype(np.float32)
    cs = []
    for h in range(H):
        q = Q[:S, h * d:(h + 1) * d].astype(np.float32)
        k = K[:S, h * d:(h + 1) * d].astype(np.float32)
        v = V[:S, h * d:(h + 1) * d].astype(np.float32)
        s = q @ k.T / np.sqrt(d)
        p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        ref = p @ v
        got = O[:S, h * d:(h + 1) * d]
        cs.append(float(np.dot(ref.ravel(), got.ravel()) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-30)))
    print(f"device-layout flash d={d} H={H} S={S} S_pad={S_pad}: cos min={min(cs):.5f} max={max(cs):.5f}", flush=True)


if __name__ == "__main__":
    main()