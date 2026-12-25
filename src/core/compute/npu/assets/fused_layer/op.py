from dataclasses import dataclass, field
import argparse, math, pathlib, shutil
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

from design import Qwen3DecodeGeometry, arg_sizes, qwen3_decode_layer, qwen3_layer_kernels


@dataclass
class Qwen3FusedDecodeLayer(MLIROperator):
    geometry: Qwen3DecodeGeometry
    context: object = field(default=None, repr=False)

    def __post_init__(self):
        dev = aie_utils.get_current_device()
        if dev.arch != AIEArch.AIE2p:
            raise NotImplementedError("Qwen3FusedDecodeLayer requires AIE2P (NPU2)")
        MLIROperator.__init__(self, context=self.context)

    @property
    def name(self) -> str:
        dev = aie_utils.get_current_device().resolve().name
        return f"Qwen3_FusedDecode_{self.geometry.name}_{dev}"

    def get_dispatch_params(self):
        return {"context_len": np.int32, "max_l": np.int32}

    def get_mlir_artifact(self):
        return PythonGeneratedMLIRArtifact(
            f"{self.name}.mlir",
            DesignGenerator(
                pathlib.Path(__file__).resolve().parent / "design.py",
                "qwen3_decode_layer",
                (aie_utils.get_current_device(), self.geometry),
                {"kernels": qwen3_layer_kernels(self.geometry)},
            ),
        )

    def get_kernel_artifacts(self):
        return [
            KernelObjectArtifact.from_extern(fn)
            for fn in qwen3_layer_kernels(self.geometry).values()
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
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--inter", type=int, default=6144)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv", type=int, default=8)
    ap.add_argument("--dh", type=int, default=128)
    ap.add_argument("--qk-norm", type=int, default=1)
    ap.add_argument("--gelu", type=int, default=0)
    ap.add_argument("--attn-gate", type=int, default=0)
    ap.add_argument("--rotary-dim", type=int, default=0)
    ap.add_argument("--rm-cache", action="store_true", default=True)
    ap.add_argument("--export", type=str, default="/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm/fused_layer")
    args = ap.parse_args()

    if args.rm_cache:
        shutil.rmtree(__import__("os").path.expanduser("~/build/aie2p"), ignore_errors=True)
    aie_utils.set_current_device(NPU2())
    stem = f"qwen3_decode_h{args.hidden}_i{args.inter}_hq{args.heads}_hk{args.kv}_d{args.dh}"
    if args.qk_norm:
        stem += "_qkn"
    if args.attn_gate:
        stem += "_gate"

    g = Qwen3DecodeGeometry(
        model_dim=args.hidden,
        num_attn_heads=args.heads,
        num_kv_heads=args.kv,
        intermediate_size=args.inter,
        dh=args.dh,
        attn_scale=1.0 / math.sqrt(args.dh),
        gelu=bool(args.gelu),
        qk_norm=bool(args.qk_norm),
        attn_output_gate=bool(args.attn_gate),
        rotary_dim=(args.rotary_dim if args.rotary_dim else None),
        name=stem,
    )
    op = Qwen3FusedDecodeLayer(geometry=g, context=None)
    op.compile()
    out_dir = pathlib.Path(args.export)
    out_dir.mkdir(parents=True, exist_ok=True)
    xclbin = op.xclbin_artifact.filename
    shutil.copy2(xclbin, out_dir / f"{stem}.xclbin")
    insts_src = getattr(op, "insts_artifact", None)
    if insts_src is not None:
        shutil.copy2(insts_src.filename, out_dir / f"{stem}.insts.bin")
    else:
        disp = getattr(op, "dispatch_artifact", None)
        if disp is not None and pathlib.Path(disp.filename).exists():
            shutil.copy2(disp.filename, out_dir / f"{stem}.insts.bin")
        else:
            (out_dir / f"{stem}.insts.bin").write_bytes(b"txn-dispatch\n")
    print(f"Exported {out_dir / stem}.xclbin and .insts.bin")


if __name__ == "__main__":
    main()
