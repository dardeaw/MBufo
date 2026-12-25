import argparse, pathlib, shutil
from dataclasses import dataclass, field
import numpy as np
from ml_dtypes import bfloat16
import aie.utils as aie_utils
from aie.dialects._aie_enum_gen import AIEArch
from aie.iron.device import NPU2
from iron.common import AIERuntimeArgSpec, DesignGenerator, KernelObjectArtifact, MLIROperator, PythonGeneratedMLIRArtifact
from gdn_design import Qwen3GdnGeometry, qwen3_gdn_kernels
from gdn_1d_design import gdn_1d_arg_sizes, qwen3_gdn_mid_kernels

GEOMS = {
    "2b": dict(hidden=2048, inter=6144, in_proj=8704, gate=2048, nkh=16, nvh=16),
    "4b": dict(hidden=2560, inter=9216, in_proj=12800, gate=4096, nkh=16, nvh=32),
}

@dataclass
class Qwen3Gdn1dLayer(MLIROperator):
    geometry: Qwen3GdnGeometry
    n_kh: int
    n_vh: int
    context: object = field(default=None, repr=False)
    def __post_init__(self):
        dev = aie_utils.get_current_device()
        if dev.arch != AIEArch.AIE2p:
            raise NotImplementedError("requires AIE2P")
        MLIROperator.__init__(self, context=self.context)
    @property
    def name(self) -> str:
        dev = aie_utils.get_current_device().resolve().name
        return f"Qwen3_Gdn1d_{self.geometry.name}_{dev}"
    def get_dispatch_params(self):
        return {"context_len": np.int32, "max_l": np.int32}
    def get_mlir_artifact(self):
        return PythonGeneratedMLIRArtifact(
            f"{self.name}.mlir",
            DesignGenerator(
                pathlib.Path(__file__).resolve().parent / "gdn_1d_design.py",
                "qwen3_gdn_1d_layer",
                (aie_utils.get_current_device(), self.geometry, self.n_kh, self.n_vh),
                {"kernels": qwen3_gdn_kernels(self.geometry), "mid_kernels": qwen3_gdn_mid_kernels(self.geometry, self.n_vh)},
            ),
        )
    def get_kernel_artifacts(self):
        ks = list(qwen3_gdn_kernels(self.geometry).values()) + [qwen3_gdn_mid_kernels(self.geometry, self.n_vh)["conv"]]
        return [KernelObjectArtifact.from_extern(fn) for fn in ks]
    def get_arg_spec(self):
        sizes = gdn_1d_arg_sizes(self.geometry, self.n_vh)
        return [
            AIERuntimeArgSpec("inout", (sizes["x"],), dtype=bfloat16),
            AIERuntimeArgSpec("in", (sizes["proj"],), dtype=bfloat16),
            AIERuntimeArgSpec("in", (sizes["rms"],), dtype=bfloat16),
            AIERuntimeArgSpec("inout", (sizes["gdn_io"],), dtype=bfloat16),
            AIERuntimeArgSpec("inout", (sizes["gdn_state"],), dtype=bfloat16),
        ]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geometry", choices=["2b", "4b"], required=True)
    ap.add_argument("--export", type=str, default="/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm/fused_layer")
    args = ap.parse_args()
    shutil.rmtree(__import__("os").path.expanduser("~/build/aie2p"), ignore_errors=True)
    p = GEOMS[args.geometry]
    stem = f"qwen35_{args.geometry}_gdn_1d"
    aie_utils.set_current_device(NPU2())
    g = Qwen3GdnGeometry(model_dim=p["hidden"], intermediate_size=p["inter"],
                         in_proj_dim=p["in_proj"], gate_dim=p["gate"], name=stem)
    op = Qwen3Gdn1dLayer(geometry=g, n_kh=p["nkh"], n_vh=p["nvh"], context=None)
    op.compile()
    out_dir = pathlib.Path(args.export); out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(op.xclbin_artifact.filename, out_dir / f"{stem}.xclbin")
    (out_dir / f"{stem}.insts.bin").write_bytes(b"txn-dispatch\n")
    mlir_dir = pathlib.Path("build") / f"{op.name}.mlir.d"
    dgen = (mlir_dir / "dispatch_gen.cpp").read_text()
    dgen = dgen.replace('#include "aie/Runtime/TxnEncoding.h"', '#pragma once\n#include "src/core/compute/npu/assets/fused_layer/TxnEncoding.h"', 1)
    dgen = dgen.replace("std::optional<std::vector<uint32_t>> generate_txn_main_sequence", f"std::optional<std::vector<uint32_t>> generate_txn_{stem}", 1)
    sig = f"std::optional<std::vector<uint32_t>> generate_txn_{stem}"
    if f"inline {sig}" not in dgen:
        dgen = dgen.replace(sig, f"inline {sig}", 1)
    marker = 'extern "C" AIE_DISPATCH_EXPORT'
    if marker in dgen:
        dgen = dgen.split(marker, 1)[0]
    hpp_path = pathlib.Path(__file__).resolve().parent / f"{stem}_txn_gen.hpp"
    hpp_path.write_text(dgen)
    print(f"Exported {stem}.xclbin ({(out_dir / f'{stem}.xclbin').stat().st_size} B) + {hpp_path.name} ({hpp_path.stat().st_size} B) -> {out_dir}")

if __name__ == "__main__":
    main()
