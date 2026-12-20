"""Export a runtime bundle for the d=128 bidirectional flash MHA (see e15_flash_mha_d128.py).

  ~/venv-npu/bin/python e16_flash_mha_export.py <out_dir> <heads>:<pad> [<heads>:<pad> ...]

For each entry it builds the kernel for `pad` tokens (a multiple of 512 = 64 x 8 pipelines) and
writes `flash_d128_h<H>_p<pad>.xclbin`, `.insts.bin` and `.patch`. The instruction stream carries
the real sequence length (S_q_eff / S_kv_eff) as immediate writes; the `.patch` file lists their
word offsets, found by diffing the stream against one built for pad-1 tokens, so the runtime can
serve any length in (pad-512, pad] from the one kernel by overwriting those words.
"""
import os, sys, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import e15_flash_mha_d128 as F


def insts_of(op, build):
    return np.fromfile(build / f"{op.name}.bin", dtype=np.uint32)


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    work = Path(os.environ.get("MHA_WORK", "/tmp/flash_mha_export"))
    for spec in sys.argv[2:]:
        parts = [int(x) for x in spec.split(":")]  # H:pad[:kv_heads]  (kv_heads 0 = multi-head)
        H, pad = parts[0], parts[1]
        kvh = parts[2] if len(parts) > 2 else 0
        assert pad % 512 == 0
        op_a, build = F.build_op(H, pad, 8, kvh, work)
        a = insts_of(op_a, build)
        dev = os.environ.get("FLASH_LAYOUT") == "device"
        base = out / (f"flash_dev{'c' if F.CAUSAL else ''}_d{F.D}_h{H}{f'_k{kvh}' if kvh else ''}_p{pad}" if dev else f"flash_{'c' if F.CAUSAL else 'd'}{F.D}_h{H}{f'_k{kvh}' if kvh else ''}_p{pad}")
        shutil.copy(build / f"{op_a.name}.xclbin", str(base) + ".xclbin")
        a.tofile(str(base) + ".insts.bin")
        op_b, build_b = F.build_op(H, pad - 1, 8, kvh, work)
        b = insts_of(op_b, build_b)
        assert a.shape == b.shape, "instruction streams differ in length"
        diff = np.nonzero(a != b)[0]
        assert len(diff) > 0 and all(a[i] == pad and b[i] == pad - 1 for i in diff), "unexpected differences"
        Path(str(base) + ".patch").write_text("\n".join(str(int(i)) for i in diff) + "\n")
        print(f"exported {base.name}: {len(a)} words, {len(diff)} length words", flush=True)


if __name__ == "__main__":
    main()