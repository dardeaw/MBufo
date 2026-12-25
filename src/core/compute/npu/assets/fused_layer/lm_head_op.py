from dataclasses import dataclass, field
import pathlib
import numpy as np
from ml_dtypes import bfloat16
import aie.utils as aie_utils
from aie.iron.kernel import ExternalFunction
from aie.iron.kernels._common import _include_dirs, _portable_flags
from iron.common import (
    AIERuntimeArgSpec,
    DesignGenerator,
    KernelObjectArtifact,
    MLIROperator,
    PythonGeneratedMLIRArtifact,
)
from iron.operators.flm.q4nx import GROUP, K_TILE, M_TILE, packed_bytes
from lm_head_design import check_shape

@dataclass
class Qwen3LMHead(MLIROperator):
    dim: int
    vocab: int
    softcap: float = 0.0
    context: object = field(default=None, repr=False)

    def __post_init__(self):
        check_shape(aie_utils.get_current_device(), self.dim, self.vocab)
        MLIROperator.__init__(self, context=self.context)

    @property
    def name(self) -> str:
        dev = aie_utils.get_current_device().resolve().name
        return f"Qwen3_LMHead_d{self.dim}_v{self.vocab}_{dev}"

    def quantized_size(self) -> int:
        return packed_bytes(self.vocab * self.dim)

    def _kernel(self):
        kdir = pathlib.Path(__file__).resolve().parent / "kernels"
        site_kdir = pathlib.Path.home().joinpath("venv-npu/lib/python3.12/site-packages/aie_kernels")
        inc = [str(kdir), str(site_kdir), str(site_kdir / "common")] + list(_include_dirs())
        flags = [
            f"-DQ4NX_M_TILE={M_TILE}",
            f"-DQ4NX_K_TILE={K_TILE}",
            f"-DQ4NX_GROUP={GROUP}",
            f"-DFLM_GEMMA4_LM_HEAD_DIM={self.dim}",
        ] + list(_portable_flags())
        fn = ExternalFunction(
            "q4nx_lm_head_rms",
            source_file=str(kdir / "qwen3_lm_head.cc"),
            arg_types=[np.ndarray[(self.dim,), np.dtype[bfloat16]], np.ndarray[(self.dim // GROUP,), np.dtype[bfloat16]]],
            include_dirs=inc,
            compile_flags=flags,
        )
        fn.q4nx_lm_head_rms = fn
        fn.q4nx_lm_head_zero = fn.object_file.bind(
            "q4nx_lm_head_zero", [np.ndarray[(M_TILE,), np.dtype[np.float32]]]
        )
        fn.q4nx_lm_head_block = fn.object_file.bind(
            "q4nx_lm_head_block",
            [
                np.ndarray[(packed_bytes(M_TILE * K_TILE) // 2,), np.dtype[bfloat16]],
                np.ndarray[(self.dim,), np.dtype[bfloat16]],
                np.ndarray[(M_TILE,), np.dtype[np.float32]],
                np.ndarray[(self.dim // GROUP,), np.dtype[bfloat16]],
                np.int32,
            ],
        )
        fn.q4nx_lm_head_epilogue = fn.object_file.bind(
            "q4nx_lm_head_epilogue",
            [np.ndarray[(M_TILE,), np.dtype[bfloat16]], np.ndarray[(M_TILE,), np.dtype[np.float32]], np.ndarray[(1,), np.dtype[np.float32]]],
        )
        return fn

    def get_mlir_artifact(self):
        return PythonGeneratedMLIRArtifact(
            f"{self.name}.mlir",
            DesignGenerator(
                pathlib.Path(__file__).resolve().parent / "lm_head_design.py",
                "lm_head",
                (aie_utils.get_current_device(), self.dim, self.vocab, self.softcap),
                {"lm_head_kernel": self._kernel()},
            ),
        )

    def get_kernel_artifacts(self):
        return [KernelObjectArtifact.from_extern(self._kernel())]

    def get_arg_spec(self):
        return [
            AIERuntimeArgSpec("out", (self.vocab,), dtype=bfloat16),
            AIERuntimeArgSpec("in", (self.quantized_size() // 4,), dtype=np.uint32),
            AIERuntimeArgSpec("in", (2 * self.dim,), dtype=bfloat16),
        ]
