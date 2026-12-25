"""Export driver for single-layer GDN fused decode (phase 0/1, per-layer).
Geometry must match C++ FusedGdnDecodeLayerOp packing:
  in_proj_dim = in_proj_pad_ = round_up512(qkv_dim + gate_dim + 2*nvh)
    2B: qkv=6144 gate=2048 nvh=16 -> 8704
    4B: qkv=8192 gate=4096 nvh=32 -> 12800
  gate_dim = nvh*vd (out_proj K): 2B 2048, 4B 4096
Usage:
  python gdn_op.py --geometry 2b --phase 0
  python gdn_op.py --geometry 2b --phase 1
Output stems: qwen35_{2b,4b}_gdn_p{0,1}.xclbin/.insts.bin (what C++ expects
via KernelStem + suffix). Also copies to *_gdn.xclbin? No: C++ loads
hybrid stem xclbin for phases; see npu_gdn_decode_layer.hpp Prepare() which
uses KernelStem()="qwen35_{2b,4b}_hybrid" xclbin for both phases. To pair
single-layer kernels with that loader, additionally copy p0 xclbin to the
hybrid stem name ONLY if the compiled programs are identical -- they are
not (hybrid is 4-layer cycle). So this driver writes distinct stems and
the C++ loader must be pointed at them (separate fix).
"""
import argparse, pathlib, shutil
from dataclasses import dataclass, field
import numpy as np
from ml_dtypes import bfloat16
import aie.utils as aie_utils
from aie.dialects._aie_enum_gen import AIEArch
from aie.iron.device import NPU2
from iron.common import AIERuntimeArgSpec, DesignGenerator, KernelObjectArtifact, MLIROperator, PythonGeneratedMLIRArtifact
from gdn_design import Qwen3GdnGeometry, arg_sizes, qwen3_gdn_kernels, qwen3_gdn_layer

GEOMS = {
    "2b": dict(hidden=2048, inter=6144, in_proj=8704, gate=2048),
    "4b": dict(hidden=2560, inter=9216, in_proj=12800, gate=4096),
}

@dataclass
class Qwen3GdnLayer(MLIROperator):
    geometry: Qwen3GdnGeometry
    phase: int
    context: object = field(default=None, repr=False)
    def __post_init__(self):
        dev = aie_utils.get_current_device()
        if dev.arch != AIEArch.AIE2p:
            raise NotImplementedError("requires AIE2P")
        MLIROperator.__init__(self, context=self.context)
    @property
    def name(self) -> str:
        dev = aie_utils.get_current_device().resolve().name
        return f"Qwen3_Gdn_{self.geometry.name}_p{self.phase}_{dev}"
    def get_dispatch_params(self):
        return {"context_len": np.int32, "max_l": np.int32}
    def get_mlir_artifact(self):
        return PythonGeneratedMLIRArtifact(
            f"{self.name}.mlir",
            DesignGenerator(
                pathlib.Path(__file__).resolve().parent / "gdn_design.py",
                "qwen3_gdn_layer",
                (aie_utils.get_current_device(), self.geometry, self.phase),
                {"kernels": qwen3_gdn_kernels(self.geometry)},
            ),
        )
    def get_kernel_artifacts(self):
        return [KernelObjectArtifact.from_extern(fn) for fn in qwen3_gdn_kernels(self.geometry).values()]
    def get_arg_spec(self):
        sizes = arg_sizes(self.geometry)
        return [
            AIERuntimeArgSpec("inout", (sizes["x"],), dtype=bfloat16),
            AIERuntimeArgSpec("in", (sizes["proj"],), dtype=bfloat16),
            AIERuntimeArgSpec("in", (sizes["rms"],), dtype=bfloat16),
            AIERuntimeArgSpec("inout", (sizes["gdn_io"],), dtype=bfloat16),
        ]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geometry", choices=["2b", "4b"], required=True)
    ap.add_argument("--phase", type=int, choices=[0, 1], required=True)
    ap.add_argument("--export", type=str, default="/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm/fused_layer")
    ap.add_argument("--rm-cache", action="store_true", default=True)
    args = ap.parse_args()
    if args.rm_cache:
        shutil.rmtree(__import__("os").path.expanduser("~/build/aie2p"), ignore_errors=True)
    p = GEOMS[args.geometry]
    stem = f"qwen35_{args.geometry}_gdn_p{args.phase}"
    aie_utils.set_current_device(NPU2())
    g = Qwen3GdnGeometry(model_dim=p["hidden"], intermediate_size=p["inter"],
                         in_proj_dim=p["in_proj"], gate_dim=p["gate"], name=stem)
    op = Qwen3GdnLayer(geometry=g, phase=args.phase, context=None)
    op.compile()
    # Capture dispatch_gen cpp -> txn_gen hpp for the C++ runtime.
    # The cpp is built beside the mlir artifact; locate it via the artifacts.
    try:
        disp = getattr(op, "dispatch_artifact", None)
        print(f"[gdn_op] dispatch_artifact={disp!r} filename={getattr(disp, 'filename', None)!r}")
        print(f"[gdn_op] xclbin={op.xclbin_artifact.filename!r}")
        mlir_dir = pathlib.Path(op.get_mlir_artifact().filename).parent
        print(f"[gdn_op] mlir_dir={mlir_dir}")
        for cand in sorted(mlir_dir.glob("*.cpp"))[:5]:
            print(f"  cpp cand: {cand} {cand.stat().st_size}")
    except Exception as e:
        print(f"[gdn_op] artifact introspect failed: {e!r}")
    out_dir = pathlib.Path(args.export); out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(op.xclbin_artifact.filename, out_dir / f"{stem}.xclbin")
    insts_src = getattr(op, "insts_artifact", None)
    if insts_src is not None:
        shutil.copy2(insts_src.filename, out_dir / f"{stem}.insts.bin")
    else:
        disp = getattr(op, "dispatch_artifact", None)
        if disp is not None and pathlib.Path(disp.filename).exists():
            shutil.copy2(disp.filename, out_dir / f"{stem}.insts.bin")
        else:
            (out_dir / f"{stem}.insts.bin").write_bytes(b"txn-dispatch\n")
    print(f"Exported {stem}.xclbin + .insts.bin -> {out_dir}")

if __name__ == "__main__":
    main()
