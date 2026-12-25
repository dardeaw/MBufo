import pathlib, shutil, time
from dataclasses import dataclass, field
import numpy as np
from ml_dtypes import bfloat16
import aie.utils as aie_utils
from aie.dialects._aie_enum_gen import AIEArch
from aie.iron import Buffer, ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.device import NPU2, Tile
from aie.iron.kernel import ExternalFunction
from aie.iron.kernels._common import _include_dirs, _portable_flags
from aie.helpers.taplib import TensorAccessPattern
from iron.common import AIERuntimeArgSpec, DesignGenerator, KernelObjectArtifact, MLIROperator, PythonGeneratedMLIRArtifact

T_CHUNK = 32
N_CHUNKS = 16
T_TOTAL = T_CHUNK * N_CHUNKS  # 512
TOK_STRIDE = 400
R, C = 4, 8
bf16 = bfloat16

def get_kernels():
    src = str(pathlib.Path(__file__).resolve().parent / "kernels" / "qwen3_gdn_rec_pp.cc")
    inc = list(_include_dirs())
    flags = list(_portable_flags())
    rec_fn = ExternalFunction(
        "qwen3_gdn_rec_bf16_chunk",
        source_file=src,
        arg_types=[
            np.ndarray[(T_CHUNK * TOK_STRIDE,), np.dtype[bf16]],
            np.ndarray[(128 * 32,), np.dtype[bf16]],
            np.ndarray[(T_CHUNK * 32,), np.dtype[bf16]],
            np.int32, np.int32, np.int32,
        ],
        include_dirs=inc,
        compile_flags=flags,
    )
    drain_fn = rec_fn.object_file.bind(
        "qwen3_gdn_drain_s_slice",
        [np.ndarray[(128 * 32,), np.dtype[bf16]], np.int32, np.ndarray[(1024,), np.dtype[bf16]]],
    )
    return rec_fn, drain_fn

def gdn_rec_pp_design(dev, *, kernels=None):
    rec_fn, drain_fn = kernels if kernels is not None else get_kernels()
    in_ty = np.ndarray[(T_CHUNK * TOK_STRIDE,), np.dtype[bf16]]
    s_ty = np.ndarray[(128 * 32,), np.dtype[bf16]]
    o_ty = np.ndarray[(T_CHUNK * 32,), np.dtype[bf16]]
    o2_ty = np.ndarray[(2 * T_CHUNK * 32,), np.dtype[bf16]]

    In_ty = np.ndarray[(C * N_CHUNKS * T_CHUNK * TOK_STRIDE,), np.dtype[bf16]]
    O_ty = np.ndarray[(C * (N_CHUNKS + 4) * R * T_CHUNK * 32,), np.dtype[bf16]]

    of_in = [ObjectFifo(in_ty, depth=2, name=f"gdn_in_{c}") for c in range(C)]
    of_in_bc = [of_in[c].cons(depth=2).forward(tile=Tile(c, 1), depth=2, name=f"gdn_ib_{c}") for c in range(C)]
    of_out = [[ObjectFifo(o2_ty, depth=2, name=f"gdn_out_{c}_{pr}") for pr in range(2)] for c in range(C)]
    of_out_in = [[None] * R for _ in range(C)]
    for c in range(C):
        for pr in range(2):
            subs = of_out[c][pr].prod().join(
                [0, T_CHUNK * 32], tile=Tile(c, 1), depths=[2, 2], obj_types=[o_ty, o_ty],
                names=[f"gdn_oi_{c}_{pr*2}", f"gdn_oi_{c}_{pr*2+1}"],
            )
            of_out_in[c][pr * 2], of_out_in[c][pr * 2 + 1] = subs[0], subs[1]
    s_bufs = [[Buffer(s_ty, name=f"s_l1_{c}_{r}", tile=Tile(c, 2 + r)) for r in range(R)] for c in range(C)]

    def body(oi, oo, s_buf, r_idx, fn, dfn):
        for ch in range(N_CHUNKS):
            a = oi.acquire(1)
            o = oo.acquire(1)
            fn(a, s_buf, o, T_CHUNK, 1 if ch == 0 else 0, r_idx)
            oi.release(1)
            oo.release(1)
        for sch in range(4):
            o = oo.acquire(1)
            dfn(s_buf, sch * 1024, o)
            oo.release(1)

    workers = [
        Worker(body, fn_args=[of_in_bc[c].cons(), of_out_in[c][r].prod(), s_bufs[c][r], r, rec_fn, drain_fn], tile=Tile(c, 2 + r), stack_size=2048)
        for c in range(C) for r in range(R)
    ]
    in_hdls = [of_in[c].prod(tile=Tile(c, 0)) for c in range(C)]
    out_hdls = [of_out[c][pr].cons(tile=Tile(c, 0)) for c in range(C) for pr in range(2)]

    def seq(I_t, O_t, *hdls):
        ihs, ohs = hdls[:C], hdls[C:]
        tg = TaskGroup()
        for c in range(C):
            tap_i = TensorAccessPattern([C * N_CHUNKS * T_CHUNK * TOK_STRIDE], c * N_CHUNKS * T_CHUNK * TOK_STRIDE, [1, 1, 1, N_CHUNKS * T_CHUNK * TOK_STRIDE], [0, 0, 0, 1])
            ihs[c].fill(I_t, tap=tap_i, group=tg)
            for pr in range(2):
                tap_o = TensorAccessPattern(
                    [C, N_CHUNKS + 4, 2, 2 * T_CHUNK * 32],
                    (c * (N_CHUNKS + 4) * 4 + pr * 2) * T_CHUNK * 32,
                    [1, N_CHUNKS + 4, 1, 2 * T_CHUNK * 32],
                    [0, 4 * T_CHUNK * 32, 0, 1],
                )
                ohs[c * 2 + pr].drain(O_t, tap=tap_o, wait=True, group=tg)
        tg.finish()

    rt = Runtime(seq, [In_ty, O_ty, *in_hdls, *out_hdls])
    return Program(dev, rt, workers=workers).resolve_program()

@dataclass
class Qwen3GdnRecPp(MLIROperator):
    context: object = field(default=None, repr=False)
    def __post_init__(self):
        dev = aie_utils.get_current_device()
        if dev.arch != AIEArch.AIE2p:
            raise NotImplementedError("requires AIE2P")
        MLIROperator.__init__(self, context=self.context)
    @property
    def name(self) -> str:
        dev = aie_utils.get_current_device().resolve().name
        return f"Qwen3_GdnRecPp_{dev}"
    def get_mlir_artifact(self):
        return PythonGeneratedMLIRArtifact(
            f"{self.name}.mlir",
            DesignGenerator(
                pathlib.Path(__file__).resolve().parent / "gdn_rec_pp_op.py",
                "gdn_rec_pp_design",
                (aie_utils.get_current_device(),),
                {"kernels": get_kernels()},
            ),
        )
    def get_kernel_artifacts(self):
        return [KernelObjectArtifact.from_extern(get_kernels()[0])]
    def get_arg_spec(self):
        return [
            AIERuntimeArgSpec("in", (C * N_CHUNKS * T_CHUNK * TOK_STRIDE,), dtype=bf16),
            AIERuntimeArgSpec("out", (C * (N_CHUNKS + 4) * R * T_CHUNK * 32,), dtype=bf16),
        ]

if __name__ == "__main__":
    shutil.rmtree(__import__("os").path.expanduser("~/build/aie2p"), ignore_errors=True)
    aie_utils.set_current_device(NPU2())
    op = Qwen3GdnRecPp()
    op.compile()
    out_dir = pathlib.Path("/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm/fused_layer")
    stem = "qwen3_gdn_rec_bf16_pp"
    shutil.copy2(op.xclbin_artifact.filename, out_dir / f"{stem}.xclbin")
    shutil.copy2(op.insts_artifact.filename, out_dir / f"{stem}.insts.bin")
    print(f"Exported {stem}.xclbin ({(out_dir / f'{stem}.xclbin').stat().st_size} B) + .insts.bin ({(out_dir / f'{stem}.insts.bin').stat().st_size} B)")
