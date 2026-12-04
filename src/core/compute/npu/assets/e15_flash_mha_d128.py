"""Flash attention for head_dim 128, bidirectional, built from IRON's own MHA operator.

IRON's `iron.operators.mha` is a complete on-chip flash attention (64x64 blocks, online softmax,
up to 8 pipelines) but only for d == 64 and causal. This runs it at d=128 without a causal mask by
using the modified kernel (`flash_mha/mha_d128.cc`) and design (`flash_mha/design_d128.py`).

  ~/venv-npu/bin/python e15_flash_mha_d128.py <heads> <seq> <pipelines> [kv_heads=0]

Verifies against numpy (softmax(Q K^T / sqrt(d)) V, full matrix) and reports the NPU time.
`build_op` is also used by e16_flash_mha_export.py.
"""
import os, sys, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
FLASH = HERE / "flash_mha"
D = int(os.environ.get("FLASH_D", "128"))
CAUSAL = os.environ.get("FLASH_CAUSAL") == "1"  # lower-triangular mask (Qwen3 decoders)


def kernel_tree(dst: Path, tag: int = 0) -> Path:
    """A kernel source tree identical to the SDK's except for linalg/mha.cc."""
    import aie.utils.config as cfg
    src = Path(cfg.aie_kernels_dir())
    if dst.exists():
        shutil.rmtree(dst)
    root = dst / "aie_kernels"  # MLIR_AIE_KERNEL_SOURCES points at the directory holding aie_kernels/
    root.mkdir(parents=True)
    for entry in src.iterdir():
        if entry.name == "linalg":
            continue
        os.symlink(entry, root / entry.name)
    (root / "linalg").mkdir()
    for f in (src / "linalg").iterdir():
        if f.name != "mha.cc":
            os.symlink(f, root / "linalg" / f.name)
    text = (FLASH / "mha_d128.cc").read_text()
    (root / "linalg" / "mha.cc").write_text(("#define MHA_CAUSAL 1\n" if CAUSAL else "") + f"#define MHA_BUILD_TAG {tag}\n" + text)
    return dst


_patched = False


def _patch_operator():
    global _patched
    if _patched:
        return
    import numpy as np  # noqa: F401
    from ml_dtypes import bfloat16
    import aie.utils as _u
    from iron.common import MLIROperator, PythonGeneratedMLIRArtifact, DesignGenerator
    from iron.operators.mha.op import MHA

    def post_init(self):
        self.B_q = 64
        self.B_kv = 64
        MLIROperator.__init__(self, context=self.context)

    def get_mlir_artifact(self):
        return PythonGeneratedMLIRArtifact(
            f"{self.name}.mlir",
            DesignGenerator(
                FLASH / "design_d128.py", "fused_mha", (),
                {
                    "dev": _u.get_current_device(), "heads": self.num_heads, "S_q": self.seq_len,
                    "S_kv": self.seq_len, "d": self.d, "B_q": self.B_q, "B_kv": self.B_kv,
                    "num_KV_heads": self.num_KV_heads, "number_of_pipelines": self.num_of_pipelines,
                    "emulate_bf16_mmul_with_bfp16": True, "trace_size": 0, "verbose": False,
                    "device_layout": os.environ.get("FLASH_LAYOUT") == "device",
                    **self._kernels(),
                },
            ),
        )

    orig_kernels = MHA._kernels

    def kernels(self):
        from aie.iron.kernels import zero
        k = orig_kernels(self)
        k["zero_o_kernel"] = zero((self.B_q, self.d), bfloat16)  # O is B_q x d
        return k

    MHA._kernels = kernels
    MHA.__post_init__ = post_init
    MHA.get_mlir_artifact = get_mlir_artifact
    _patched = True


def build_op(H: int, S: int, pipes: int, kvh: int, work: Path):
    """Compile the d=128 bidirectional flash MHA; returns (op, build_dir)."""
    # One kernel tree per padded length: the length is baked into the core programs (see mha_d128.cc).
    pad = (S + 511) // 512 * 512
    tree = work / f"kernels_p{pad}"
    if not tree.exists():  # built artifacts refer to this tree; never recreate it per build
        kernel_tree(tree, pad)
    os.environ["MLIR_AIE_KERNEL_SOURCES"] = str(tree)
    _patch_operator()
    from iron.common import AIEContext
    from iron.operators.mha.op import MHA
    ctx = AIEContext(build_dir=work / "build")
    op = MHA(num_heads=H, seq_len=S, d=D, num_KV_heads=kvh, num_of_pipelines=pipes, context=ctx)
    op.compile()
    return op, work / "build"


def main():
    H, S, pipes = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    kvh = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    d = D
    work = Path(os.environ.get("MHA_WORK", "/tmp/flash_mha_work"))
    op, _ = build_op(H, S, pipes, kvh, work)

    import numpy as np
    from ml_dtypes import bfloat16
    import aie.utils as aie_utils
    from aie.utils.benchmark import run_iters

    fn = op.get_callable()
    T = aie_utils.DEFAULT_TENSOR_CLASS
    rng = np.random.default_rng(1)
    kv = kvh if kvh else H
    S_pad = op._calculate_seq_padding(S, pipes)
    Q = (rng.normal(0, 1, (H, S, d))).astype(bfloat16)
    Kk = (rng.normal(0, 1, (kv, S, d))).astype(bfloat16)
    V = (rng.normal(0, 1, (kv, S, d))).astype(bfloat16)

    def pad(x):
        out = np.zeros((x.shape[0], S_pad, d), dtype=bfloat16)
        out[:, :S] = x
        return out

    spec = op.get_arg_spec()
    args = [T(pad(Q).reshape(-1), dtype=bfloat16), T(pad(Kk).reshape(-1), dtype=bfloat16),
            T(pad(V).reshape(-1), dtype=bfloat16), T(spec[3].shape, dtype=spec[3].dtype)]
    b = run_iters(fn, *args, warmup=1, iters=3)
    us = b.npu.avg_us
    got = args[3].data.reshape(H, S_pad, d)[:, :S].astype(np.float32)
    cs = []
    for h in range(H):
        k32 = Kk[h // (H // kv)].astype(np.float32)
        v32 = V[h // (H // kv)].astype(np.float32)
        s = Q[h].astype(np.float32) @ k32.T / np.sqrt(d)
        if CAUSAL:
            s = np.where(np.tril(np.ones_like(s)) > 0, s, -1e30)
        p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        ref = p @ v32
        cs.append(float(np.dot(ref.ravel(), got[h].ravel()) / (np.linalg.norm(ref) * np.linalg.norm(got[h]))))
    fl = 4.0 * S * S * d * H
    print(f"flash d={d} H={H} S={S} pipes={pipes}: {us:.0f}us {fl/(us*1e-6)/1e12:.2f} TFLOPS cos_min={min(cs):.5f}", flush=True)


if __name__ == "__main__":
    main()