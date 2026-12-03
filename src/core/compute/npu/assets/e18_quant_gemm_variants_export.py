"""Export the instruction streams that turn the GEMM cores into an adder (see build_gemm_q8, variants).

  ~/venv-npu/bin/python e18_quant_gemm_variants_export.py <out_dir> [rows ...]      rows in {64, 128, 256}

For each row count writes q8_1024x1024[_m128|_m256]_{pitch4,sum,sum_pitch4}.{xclbin,insts.bin}. The sum stream is meant to be
loaded with the *ordinary* kernel's xclbin (same configuration image, so no hardware-context reload when the GEMM
and the sum alternate); the xclbins are exported too so that can be compared with loading the variant's own.
"""
import shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import e10_quant_gemm as E
from e10_quant_gemm import iron, bf16


def export(out: Path, rows: int):
    mb = rows // 64
    tag = {64: "", 128: "_m128", 256: "_m256"}[rows]
    for variant in ("pitch4", "sum", "sum_pitch4"):
        fn = E.build_gemm_q8(1024, 1024, mb, variant)
        a_elems = rows * (4096 if variant.startswith("sum") else 1024)
        c_elems = rows * (4096 if variant.endswith("pitch4") else 1024)
        Ad = iron.tensor(np.zeros(a_elems, dtype=bf16), dtype=bf16)
        Bd = iron.tensor(E.selector_b_q8() if variant.startswith("sum") else np.zeros(4 * 4 * 16 * E.Q8_TILE_BYTES, dtype=np.uint8), dtype=np.uint8)
        Cd = iron.zeros(c_elems, dtype=bf16)
        hdl, _ = fn(Ad, Bd, Cd)
        base = out / f"q8_1024x1024{tag}_{variant}"
        shutil.copyfile(hdl.xclbin_path, str(base) + ".xclbin")
        shutil.copyfile(hdl.insts_path, str(base) + ".insts.bin")
        print(f"exported {base.name}", flush=True)


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    for r in ([int(x) for x in sys.argv[2:]] or [64, 128, 256]):
        export(out, r)


if __name__ == "__main__":
    main()