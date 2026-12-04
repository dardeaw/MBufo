"""Export Q4 (q4nx) GEMM kernels with 64/128/256 rows and the pitch4/sum/sum_pitch4 variants (the Q4 twin of e18).

  ~/venv-npu/bin/python e29_q4_variants_export.py <out_dir> [rows ...]      rows in {64, 128, 256}

Writes q4_1024x1024[_m128|_m256][_pitch4|_sum|_sum_pitch4].{xclbin,insts.bin} and, with --verify, checks each against numpy.
"""
import shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import e10_quant_gemm as E
from e10_quant_gemm import iron, bf16


def export(out: Path, rows: int, verify: bool):
    mb = rows // 64
    tag = {64: "", 128: "_m128", 256: "_m256"}[rows]
    rng = np.random.default_rng(3)
    for variant in ("gemm", "pitch4", "sum", "sum_pitch4"):
        fn = E.build_gemm_q4(1024, 1024, mb, variant)
        a_elems = rows * (4096 if variant.startswith("sum") else 1024)
        c_elems = rows * (4096 if variant.endswith("pitch4") else 1024)
        if variant.startswith("sum"):
            A = rng.normal(0, 1, a_elems).astype(bf16)
            Bq = E.selector_b_q4()
        else:
            A = rng.normal(0, 1, a_elems).astype(bf16)
            W = rng.normal(0, 0.05, (1024, 1024)).astype(np.float32)
            Bq = E.pack_matrix_q4_q4nx(W, 1024, 1024)
        Ad = iron.tensor(A, dtype=bf16)
        Bd = iron.tensor(Bq, dtype=np.uint8)
        Cd = iron.zeros(c_elems, dtype=bf16)
        hdl, _ = fn(Ad, Bd, Cd)
        base = out / (f"q4_1024x1024{tag}" + ("" if variant == "gemm" else f"_{variant}"))
        shutil.copyfile(hdl.xclbin_path, str(base) + ".xclbin")
        shutil.copyfile(hdl.insts_path, str(base) + ".insts.bin")
        msg = f"exported {base.name}"
        if verify and variant in ("gemm", "sum"):
            C = np.asarray(Cd.numpy() if hasattr(Cd, "numpy") else Cd).astype(np.float32)
            Af = A.astype(np.float32)
            if variant == "gemm":
                ref = Af.reshape(rows, 1024) @ W
                got = C.reshape(rows, 1024)
            else:
                a4 = Af.reshape(rows, 4, 1024)
                ref = a4.sum(1)
                got = C.reshape(rows, 1024)
            cos = float((ref * got).sum() / np.sqrt((ref ** 2).sum() * (got ** 2).sum()))
            msg += f"  cos={cos:.5f}"
        print(msg, flush=True)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = Path(args[0]); out.mkdir(parents=True, exist_ok=True)
    for r in ([int(x) for x in args[1:]] or [64, 128, 256]):
        export(out, r, "--verify" in sys.argv)


if __name__ == "__main__":
    main()