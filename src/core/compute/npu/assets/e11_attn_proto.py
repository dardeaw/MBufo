"""Prototype: e07 fused QK^T -> softmax -> PV pipeline at head_dim 128, no mask, scale folded into Q.
Run: ~/venv-npu/bin/python e11_attn_proto.py --s 512 1024  (results in docs/NPU_ATTENTION_AND_H3.md)."""
import sys, time, argparse
from pathlib import Path\nsys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import e07_attn as A
from e07_attn import iron, bf16

def run(S, d=128, Hq=4, Hkv=1, Mq=8, iters=10):
    rng = np.random.default_rng(3)
    Q = (rng.normal(0, 1, (Hq, S, d)) / np.sqrt(d)).astype(bf16)   # scale folded into Q
    Kk = rng.normal(0, 1, (Hkv, S, d)).astype(bf16)
    V = rng.normal(0, 1, (Hkv, S, d)).astype(bf16)
    mask = np.zeros((S, S), dtype=bf16)
    fn = A.build_attn_gqa_core(S, d, Hq, Hkv, Mq)
    Qd = iron.tensor(Q.reshape(-1), dtype=bf16); Kd = iron.tensor(Kk.reshape(-1), dtype=bf16)
    Vd = iron.tensor(V.reshape(-1), dtype=bf16); Md = iron.tensor(mask.reshape(-1), dtype=bf16)
    Cd = iron.zeros(S * Hq * d, dtype=bf16)
    for _ in range(3):
        _, kr = fn(Qd, Kd, Vd, Md, Cd)
    ts = []
    for _ in range(iters):
        _, kr = fn(Qd, Kd, Vd, Md, Cd); ts.append(kr.npu_time / 1e3)
    got = Cd.numpy().reshape(S, Hq, d).astype(np.float32)
    q32, k32, v32 = Q.astype(np.float32), Kk.astype(np.float32), V.astype(np.float32)
    errs = []
    for h in range(Hq):
        s = q32[h] @ k32[h // (Hq // Hkv)].T
        p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        ref = p @ v32[h // (Hq // Hkv)]
        errs.append(float(np.dot(ref.ravel(), got[:, h].ravel()) / (np.linalg.norm(ref) * np.linalg.norm(got[:, h]))))
    med = float(np.median(ts))
    fl = 4.0 * S * S * d * Hq
    print(f"S={S} d={d} Hq={Hq} Hkv={Hkv} Mq={Mq}: npu={med:.0f}us  {fl/(med*1e-6)/1e12:.2f} TFLOPS  cos_min={min(errs):.5f}", flush=True)

ap = argparse.ArgumentParser(); ap.add_argument("--s", type=int, nargs="+", default=[512]); ap.add_argument("--mq", type=int, default=8)
a = ap.parse_args()
for S in a.s:
    try: run(S, Mq=a.mq)
    except Exception as e: print("FAIL S=%d: %s" % (S, str(e)[:300].replace("\n", " ")), flush=True)