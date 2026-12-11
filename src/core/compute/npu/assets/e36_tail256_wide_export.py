"""Export 256x256 Q8 / Q4 GEMM kernels that process 128 / 256 rows per dispatch (the tail-block twins of e18 / e29).

  ~/venv-npu/bin/python e36_tail256_wide_export.py <out_dir>

Writes {q8,q4}_256x256_m{128,256}.{xclbin,insts.bin}; each is verified against numpy (cos) and timed on the device.
"""
import shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e10_quant_gemm as E


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    for mode, build in (("q8", E.build_gemm_q8), ("q4", E.build_gemm_q4)):
        for rows in (64, 128, 256):
            name = f"{mode}_256x256" + {64: "", 128: "_m128", 256: "_m256"}[rows]
            hdl, cos, med_us = E.verify_and_bench(name, build(256, 256, rows // 64), 256, 256, mode, iters=15, m_rows=rows)
            if rows > 64:
                shutil.copyfile(hdl.xclbin_path, out / f"{name}.xclbin")
                shutil.copyfile(hdl.insts_path, out / f"{name}.insts.bin")
                print(f"exported {name} cos={cos:.6f} {med_us:.1f}us", flush=True)


if __name__ == "__main__":
    main()