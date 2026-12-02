"""Experiment: attention QK^T and PV on the block-fp16 (bfp16ebs8) matmul, one core per head.

Run: ~/venv-npu/bin/python e12_attn_bfp_stages.py        (QK^T, S=512 d=128 4 heads)
     ~/venv-npu/bin/python e12_attn_bfp_stages.py pv      (PV, random probabilities)
     ~/venv-npu/bin/python e12_attn_bfp_stages.py pvreal  (PV, softmax of random logits)
K and V are packed on the host into 64x64 bfp16 B tiles (same packer as the GEMM engine).
Results are in docs/NPU_ATTENTION_AND_H3.md."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import e07_attn as A
import e10_quant_gemm as E
from e07_attn import iron, bf16, K, Tile, ObjectFifo, Worker, Runtime, Program, TaskGroup, TensorAccessPattern, In, Out, range_, DEV

def pack_k_bfp(Kmat, S, d):
    """K[S,d] -> [S_tiles, D_tiles, 4608] bfp16 B tiles holding K_tile^T (reduction over d)."""
    St, Dt = S // 64, d // 64
    out = np.empty((St, Dt, E.Q8_TILE_BYTES), dtype=np.uint8)
    for st in range(St):
        for dt in range(Dt):
            tile = Kmat[st*64:(st+1)*64, dt*64:(dt+1)*64].astype(np.float32).T  # [d64, key64]
            out[st, dt] = E.pack_tile_q8_bfp16(tile)
    return out.reshape(-1)

def build_qkt_bfp(S, d, H, MQ=16):
    KT = NT = 64
    Q_strips, S_tiles, D_tiles = S // MQ, S // KT, d // KT
    mm = K.mm_bfp(MQ, KT, NT, mixed=True)
    a_ty = np.ndarray[(MQ * KT,), np.dtype[bf16]]
    b_ty = np.ndarray[(E.Q8_TILE_BYTES,), np.dtype[np.uint8]]
    s_ty = np.ndarray[(MQ * NT,), np.dtype[bf16]]
    mm_k = mm.object_file.bind("matmul_vectorized_different_datatypes", [a_ty, b_ty, s_ty])
    z_k, ce_k = K.zero((MQ * NT,), bf16), K.conv_even()
    tap_a = TensorAccessPattern([MQ * KT], 0, [2, 8, 8, 8], [512, 8, 64, 1])
    tap_s = TensorAccessPattern([MQ * NT], 0, [MQ // 8, 8, 8, 8], [512, 8, 64, 1]) if MQ == 16 else None
    Q_ty = np.ndarray[(H * S * d,), np.dtype[bf16]]
    K_ty = np.ndarray[(H * S_tiles * D_tiles * E.Q8_TILE_BYTES,), np.dtype[np.uint8]]
    S_ty = np.ndarray[(H * S * S,), np.dtype[bf16]]

    @iron.jit
    def qkt_bfp(Q_in: In, K_in: In, S_out: Out):
        of_q_in = [ObjectFifo(a_ty, depth=2, name=f"bq_qi_{h}") for h in range(H)]
        of_q_mem = [of_q_in[h].cons().forward(tile=Tile(h, 1), depth=D_tiles, to_stream=tap_a, name=f"bq_qm_{h}") for h in range(H)]
        of_k_in = [ObjectFifo(b_ty, depth=2, name=f"bq_ki_{h}") for h in range(H)]
        of_k_mem = [of_k_in[h].cons().forward(tile=Tile(4 + h, 1), depth=2, name=f"bq_km_{h}") for h in range(H)]
        of_s_in = [ObjectFifo(s_ty, depth=2, name=f"bq_si_{h}") for h in range(H)]
        of_s_mem = [of_s_in[h].cons().forward(tile=Tile(h, 1), depth=2, to_stream=tap_s, name=f"bq_sm_{h}") for h in range(H)]

        def body(oq, ok, os_out, mm_fn, z_fn, ce_fn):
            ce_fn()
            for _ in range_(Q_strips):
                q_tiles = oq.acquire(D_tiles)
                for _ in range_(S_tiles):
                    s_t = os_out.acquire(1)
                    z_fn(s_t)
                    for dt in range(D_tiles):
                        k_t = ok.acquire(1)
                        mm_fn(q_tiles[dt], k_t, s_t)
                        ok.release(1)
                    os_out.release(1)
                oq.release(D_tiles)

        workers = [Worker(body, fn_args=[of_q_mem[h].cons(), of_k_mem[h].cons(), of_s_in[h].prod(), mm_k, z_k, ce_k], tile=Tile(h, 2)) for h in range(H)]
        q_h = [of_q_in[h].prod(tile=Tile(h, 0)) for h in range(H)]
        k_h = [of_k_in[h].prod(tile=Tile(4 + h, 0)) for h in range(H)]
        s_h = [of_s_mem[h].cons(tile=Tile(h, 0)) for h in range(H)]

        def seq(Q_t, K_t, S_t, *hdls):
            qh, kh, sh = hdls[:H], hdls[H:2 * H], hdls[2 * H:]
            B = min(4, Q_strips)
            for g0 in range(0, Q_strips, B):
                cnt = min(B, Q_strips - g0)
                tg = TaskGroup()
                for h in range(H):
                    qh[h].fill(Q_t, tap=TensorAccessPattern([H * S * d], h * S * d + g0 * MQ * d, [cnt, D_tiles, MQ, KT], [MQ * d, KT, d, 1]), group=tg)
                    sh[h].drain(S_t, tap=TensorAccessPattern([H * S * S], h * S * S + g0 * MQ * S, [cnt, S_tiles, MQ, NT], [MQ * S, NT, S, 1]), wait=True, group=tg)
                    tapk = TensorAccessPattern([K_ty.__args__[0][0] if False else H * S_tiles * D_tiles * E.Q8_TILE_BYTES], h * S_tiles * D_tiles * E.Q8_TILE_BYTES, [S_tiles * D_tiles, E.Q8_TILE_BYTES], [E.Q8_TILE_BYTES, 1])
                    for _ in range(cnt):
                        kh[h].fill(K_t, tap=tapk, group=tg)
                tg.finish()

        rt = Runtime(seq, [Q_ty, K_ty, S_ty, *q_h, *k_h, *s_h])
        return Program(DEV, rt, workers=workers).resolve_program()
    return qkt_bfp

if __name__ == "__main__" and not (len(sys.argv) > 1 and sys.argv[1] == "pv"):
    S, d, H = 512, 128, 4
    rng = np.random.default_rng(5)
    Q = rng.normal(0, .25, (H, S, d)).astype(bf16); Km = rng.normal(0, .25, (H, S, d)).astype(bf16)
    kp = np.concatenate([pack_k_bfp(Km[h], S, d) for h in range(H)])
    fn = build_qkt_bfp(S, d, H)
    args = [A._npu_tensor(Q), iron.tensor(kp, dtype=np.uint8), A._npu_zeros(H * S * S)]
    hdl, cs, call_us, hw_us = A.bench_kernel(fn, args, iters=10)
    got = args[2].numpy().reshape(H, S, S).astype(np.float32)
    ref = np.einsum("hqd,hkd->hqk", Q.astype(np.float32), Km.astype(np.float32))
    cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref)))
    print(f"QKT bfp d={d} H={H}: hw={hw_us:.0f}us {2.0*H*S*S*d/(hw_us*1e-6)/1e12:.3f} TFLOPS cos={cos:.6f}", flush=True)

def pack_v_bfp(V, S, d):
    """V[S,d] -> [S_tiles, D_tiles, 4608] bfp16 B tiles (reduction over keys)."""
    St, Dt = S // 64, d // 64
    out = np.empty((St, Dt, E.Q8_TILE_BYTES), dtype=np.uint8)
    for st in range(St):
        for dt in range(Dt):
            out[st, dt] = E.pack_tile_q8_bfp16(V[st*64:(st+1)*64, dt*64:(dt+1)*64].astype(np.float32))
    return out.reshape(-1)


def build_pv_bfp(S, d, H, MQ=16):
    KT = NT = 64
    Q_strips, S_tiles, D_tiles = S // MQ, S // KT, d // NT
    mm = K.mm_bfp(MQ, KT, NT, mixed=True)
    a_ty = np.ndarray[(MQ * KT,), np.dtype[bf16]]
    b_ty = np.ndarray[(E.Q8_TILE_BYTES,), np.dtype[np.uint8]]
    c_ty = np.ndarray[(MQ * NT,), np.dtype[bf16]]
    mm_k = mm.object_file.bind("matmul_vectorized_different_datatypes", [a_ty, b_ty, c_ty])
    z_k, ce_k = K.zero((MQ * NT,), bf16), K.conv_even()
    tap_a = TensorAccessPattern([MQ * KT], 0, [2, 8, 8, 8], [512, 8, 64, 1])
    tap_c = TensorAccessPattern([MQ * NT], 0, [MQ // 8, 8, 8, 8], [512, 8, 64, 1])
    P_ty = np.ndarray[(H * S * S,), np.dtype[bf16]]
    V_ty = np.ndarray[(H * S_tiles * D_tiles * E.Q8_TILE_BYTES,), np.dtype[np.uint8]]
    C_ty = np.ndarray[(H * S * d,), np.dtype[bf16]]
    vbytes = S_tiles * D_tiles * E.Q8_TILE_BYTES

    @iron.jit
    def pv_bfp(P_in: In, V_in: In, C_out: Out):
        of_p_in = [ObjectFifo(a_ty, depth=2, name=f"bp_pi_{h}") for h in range(H)]
        of_p_mem = [of_p_in[h].cons().forward(tile=Tile(h, 1), depth=2, to_stream=tap_a, name=f"bp_pm_{h}") for h in range(H)]
        of_v_in = [ObjectFifo(b_ty, depth=2, name=f"bp_vi_{h}") for h in range(H)]
        of_v_mem = [of_v_in[h].cons().forward(tile=Tile(4 + h, 1), depth=2, name=f"bp_vm_{h}") for h in range(H)]
        of_c_in = [ObjectFifo(c_ty, depth=D_tiles, name=f"bp_ci_{h}") for h in range(H)]
        of_c_mem = [of_c_in[h].cons().forward(tile=Tile(h, 1), depth=2, to_stream=tap_c, name=f"bp_cm_{h}") for h in range(H)]

        def body(op, ov, oc, mm_fn, z_fn, ce_fn):
            ce_fn()
            for _ in range_(Q_strips):
                c_tiles = oc.acquire(D_tiles)
                for dt in range(D_tiles):
                    z_fn(c_tiles[dt])
                for _ in range_(S_tiles):
                    p = op.acquire(1)
                    for dt in range(D_tiles):
                        v = ov.acquire(1)
                        mm_fn(p, v, c_tiles[dt])
                        ov.release(1)
                    op.release(1)
                oc.release(D_tiles)

        workers = [Worker(body, fn_args=[of_p_mem[h].cons(), of_v_mem[h].cons(), of_c_in[h].prod(), mm_k, z_k, ce_k], tile=Tile(h, 2)) for h in range(H)]
        p_h = [of_p_in[h].prod(tile=Tile(h, 0)) for h in range(H)]
        v_h = [of_v_in[h].prod(tile=Tile(4 + h, 0)) for h in range(H)]
        c_h = [of_c_mem[h].cons(tile=Tile(h, 0)) for h in range(H)]

        def seq(P_t, V_t, C_t, *hdls):
            ph, vh, ch = hdls[:H], hdls[H:2 * H], hdls[2 * H:]
            B = min(4, Q_strips)
            for g0 in range(0, Q_strips, B):
                cnt = min(B, Q_strips - g0)
                tg = TaskGroup()
                for h in range(H):
                    ph[h].fill(P_t, tap=TensorAccessPattern([H * S * S], h * S * S + g0 * MQ * S, [cnt, S_tiles, MQ, KT], [MQ * S, KT, S, 1]), group=tg)
                    ch[h].drain(C_t, tap=TensorAccessPattern([H * S * d], h * S * d + g0 * MQ * d, [cnt, D_tiles, MQ, NT], [MQ * d, NT, d, 1]), wait=True, group=tg)
                    tapv = TensorAccessPattern([H * vbytes], h * vbytes, [vbytes], [1])
                    for _ in range(cnt):
                        vh[h].fill(V_t, tap=tapv, group=tg)
                tg.finish()

        rt = Runtime(seq, [P_ty, V_ty, C_ty, *p_h, *v_h, *c_h])
        return Program(DEV, rt, workers=workers).resolve_program()
    return pv_bfp


def test_pv():
    S, d, H = 512, 128, 4
    rng = np.random.default_rng(9)
    P = np.abs(rng.normal(0, .2, (H, S, S))).astype(np.float32); P = (P / P.sum(-1, keepdims=True)).astype(bf16)
    V = rng.normal(0, .5, (H, S, d)).astype(bf16)
    vp = np.concatenate([pack_v_bfp(V[h], S, d) for h in range(H)])
    fn = build_pv_bfp(S, d, H)
    args = [A._npu_tensor(P), iron.tensor(vp, dtype=np.uint8), A._npu_zeros(H * S * d)]
    hdl, cs, call_us, hw_us = A.bench_kernel(fn, args, iters=10)
    got = args[2].numpy().reshape(H, S, d).astype(np.float32)
    ref = np.einsum("hqk,hkd->hqd", P.astype(np.float32), V.astype(np.float32))
    cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref)))
    print(f"PV bfp d={d} H={H}: hw={hw_us:.0f}us {2.0*H*S*S*d/(hw_us*1e-6)/1e12:.3f} TFLOPS cos={cos:.6f}", flush=True)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "pv":
    test_pv()


def test_pv_real():
    S, d, H = 512, 128, 4
    rng = np.random.default_rng(11)
    Q = rng.normal(0, 1, (H, S, d)); Kk = rng.normal(0, 1, (H, S, d))
    V = rng.normal(0, 1, (H, S, d)).astype(bf16)
    for logit_std in (1.0, 3.0):
        s = np.einsum("hqd,hkd->hqk", Q, Kk) / np.sqrt(d) * logit_std
        p = np.exp(s - s.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
        P = p.astype(bf16)
        vp = np.concatenate([pack_v_bfp(V[h], S, d) for h in range(H)])
        fn = build_pv_bfp(S, d, H)
        args = [A._npu_tensor(P), iron.tensor(vp, dtype=np.uint8), A._npu_zeros(H * S * d)]
        hdl, cs, call_us, hw_us = A.bench_kernel(fn, args, iters=5)
        got = args[2].numpy().reshape(H, S, d).astype(np.float32)
        ref = np.einsum("hqk,hkd->hqd", P.astype(np.float32), V.astype(np.float32))
        cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref)))
        rel = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
        print(f"PV bfp realistic logit_std={logit_std}: cos={cos:.6f} rel_err={rel:.4f}", flush=True)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "pvreal":
    test_pv_real()
