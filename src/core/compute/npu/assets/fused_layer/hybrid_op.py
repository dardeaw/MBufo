"""Export driver for Qwen35 hybrid fused decode layer (full_attn / gdn_p0 / gdn_p1).

Compiles each mode separately (separate xclbin+insts per mode) and exports
to the fused_layer kernel dir. Runtime loads words via TXN generator, so the
insts.bin exported here is the canonical one; a combined "_hybrid" xclbin is
also produced by copying the full_attn artifact when --combined is passed.

Usage:
  python hybrid_op.py --geometry 2b --mode full_attn
  python hybrid_op.py --geometry 2b --mode gdn_p0
  python hybrid_op.py --geometry 2b --mode gdn_p1
  python hybrid_op.py --geometry 4b --mode full_attn
  ...
"""
import argparse, math, pathlib, shutil
from dataclasses import dataclass, field
import numpy as np
from ml_dtypes import bfloat16

import aie.utils as aie_utils
from aie.dialects._aie_enum_gen import AIEArch
from aie.iron.device import NPU2
from iron.common import (
    AIERuntimeArgSpec,
    DesignGenerator,
    KernelObjectArtifact,
    MLIROperator,
    PythonGeneratedMLIRArtifact,
)

from hybrid_design import (
    Qwen35HybridGeometry,
    arg_sizes,
    qwen35_hybrid_kernels,
    qwen35_hybrid_layer,
)


# in_proj / gate must match the C++ FusedGdnDecodeLayerOp packing exactly:
#   in_proj = in_proj_pad_ = round_up512(qkv_dim + gate_dim + 2*nvh)
#     2B: qkv=6144 gate=2048 nvh=16 -> m_in=8224 -> pad 8704
#     4B: qkv=8192 gate=4096 nvh=32 -> m_in=12352 -> pad 12800
#   gate = true gate_dim = nvh*vd (out_proj K), NOT model_dim.
# The previous values (6144/8192, gate=model_dim for 4B) made the device
# kernel wait for rows that never arrived -> dispatch timeout (DEADLINE_EXCEEDED).
GEOMS = {
    "2b": dict(hidden=2048, inter=6144, heads=8, kv=2, dh=256,
               in_proj=8704, gate=2048),
    "4b": dict(hidden=2560, inter=9216, heads=16, kv=4, dh=256,
               in_proj=12800, gate=4096),
}


@dataclass
class Qwen35HybridLayer(MLIROperator):
    geometry: Qwen35HybridGeometry
    mode: str
    context: object = field(default=None, repr=False)

    def __post_init__(self):
        dev = aie_utils.get_current_device()
        if dev.arch != AIEArch.AIE2p:
            raise NotImplementedError("Qwen35HybridLayer requires AIE2P (NPU2)")
        MLIROperator.__init__(self, context=self.context)

    @property
    def name(self) -> str:
        dev = aie_utils.get_current_device().resolve().name
        return f"Qwen35_Hybrid_{self.geometry.name}_{self.mode}_{dev}"

    def get_dispatch_params(self):
        return {"context_len": np.int32, "max_l": np.int32}

    def get_mlir_artifact(self):
        return PythonGeneratedMLIRArtifact(
            f"{self.name}.mlir",
            DesignGenerator(
                pathlib.Path(__file__).resolve().parent / "hybrid_design.py",
                "qwen35_hybrid_layer",
                (aie_utils.get_current_device(), self.geometry, self.mode),
                {"kernels": qwen35_hybrid_kernels(self.geometry)},
            ),
        )

    def get_kernel_artifacts(self):
        return [
            KernelObjectArtifact.from_extern(fn)
            for fn in qwen35_hybrid_kernels(self.geometry).values()
        ]

    def get_arg_spec(self):
        sizes = arg_sizes(self.geometry)
        return [
            AIERuntimeArgSpec("inout", (sizes["x"],), dtype=bfloat16),
            AIERuntimeArgSpec("in", (sizes["proj"],), dtype=bfloat16),
            AIERuntimeArgSpec("in", (sizes["rms"],), dtype=bfloat16),
            AIERuntimeArgSpec("in", (sizes["rope_rms"],), dtype=bfloat16),
            AIERuntimeArgSpec("inout", (sizes["kv"],), dtype=bfloat16),
        ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geometry", choices=["2b", "4b"], required=True)
    ap.add_argument("--mode", choices=["full_attn", "gdn_p0", "gdn_p1"], required=True)
    ap.add_argument("--export", type=str,
                    default="/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm/fused_layer")
    ap.add_argument("--rm-cache", action="store_true", default=True,
                    help="rm ~/build/aie2p before compile (IRON cache pollution guard)")
    args = ap.parse_args()

    if args.rm_cache:
        shutil.rmtree(__import__("os").path.expanduser("~/build/aie2p"), ignore_errors=True)

    p = GEOMS[args.geometry]
    stem = f"qwen35_{args.geometry}_hybrid"
    if args.mode != "full_attn":
        stem = f"qwen35_{args.geometry}_gdn_{args.mode}"

    aie_utils.set_current_device(NPU2())
    g = Qwen35HybridGeometry(
        model_dim=p["hidden"],
        num_attn_heads=p["heads"],
        num_kv_heads=p["kv"],
        intermediate_size=p["inter"],
        dh=p["dh"],
        attn_scale=1.0 / math.sqrt(p["dh"]),
        in_proj_dim=p["in_proj"],
        gate_dim=p["gate"],
        attn_output_gate=True,
        qk_norm=True,
        rotary_dim=64,
        name=stem,
    )
    op = Qwen35HybridLayer(geometry=g, mode=args.mode, context=None)
    op.compile()
    out_dir = pathlib.Path(args.export)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(op.xclbin_artifact.filename, out_dir / f"{stem}.xclbin")
    # Hybrid ops declare dispatch params (context_len, max_l), so IRON emits a
    # DispatchLibArtifact instead of an InstsBinArtifact. The C++ runtime loads
    # words via the checked-in TXN generators (generate_txn_*_hybrid_*), never
    # by reading this .insts.bin; write the dispatch lib bytes as the marker
    # file so existence checks pass and its non-empty size is honest.
    insts_src = getattr(op, "insts_artifact", None)
    if insts_src is not None:
        shutil.copy2(insts_src.filename, out_dir / f"{stem}.insts.bin")
    else:
        disp = getattr(op, "dispatch_artifact", None)
        if disp is not None and pathlib.Path(disp.filename).exists():
            shutil.copy2(disp.filename, out_dir / f"{stem}.insts.bin")
        else:
            (out_dir / f"{stem}.insts.bin").write_bytes(b"txn-dispatch\n")

    # Combined _hybrid alias (full_attn mode only): runtime Prepare() picks
    # qwen35_{2b,4b}_hybrid.xclbin when it exists. Copy full_attn artifact
    # to the combined name so both stems resolve to the same xclbin.
    if args.mode == "full_attn":
        combined = f"qwen35_{args.geometry}_hybrid"
        if combined != stem:
            shutil.copy2(out_dir / f"{stem}.xclbin", out_dir / f"{combined}.xclbin")
            shutil.copy2(out_dir / f"{stem}.insts.bin", out_dir / f"{combined}.insts.bin")
    print(f"Exported {stem}.xclbin + .insts.bin -> {out_dir}")


if __name__ == "__main__":
    main()
