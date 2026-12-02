"""Fused NPU attention for diffusion transformers (bidirectional, no mask, scale folded into Q).

Per column (one head): QK^T on the block-fp16 matmul (K packed on the host into bfp16 tiles), a
direct row softmax, and PV on the plain bf16 matmul split over two cores (even / odd Q strips,
sharing one V pass). Scores and probabilities stay in the mem tile. Derived from the e07 fused core.

  ~/venv-npu/bin/python e13_attn_fused.py [S]      # S=512 default; verifies against numpy
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import e07_attn as A
import e10_quant_gemm as E
from e07_attn import (iron, bf16, K, Tile, ObjectFifo, Worker, Runtime, Program, TaskGroup,
                      TensorAccessPattern, In, Out, range_, DEV, Buffer, ir, memref, constant, _i32)

KB_TILE = E.Q8_TILE_BYTES  # 4608


def pack_k(Kmat, S, d):
    """K[S,d] -> bfp16 B tiles [S_tiles, D_tiles] holding K_tile^T (reduction over d)."""
    St, Dt = S // 64, d // 64
    out = np.empty((St, Dt, KB_TILE), dtype=np.uint8)
    for st in range(St):
        for dt in range(Dt):
            out[st, dt] = E.pack_tile_q8_bfp16(Kmat[st*64:(st+1)*64, dt*64:(dt+1)*64].astype(np.float32).T)
    return out.reshape(-1)


def tile_v(V, S, d):
    """V[S,d] -> row-major 64x64 blocks in (S_tile, D_tile) order, flat."""
    return np.ascontiguousarray(V.reshape(S // 64, 64, d // 64, 64).transpose(0, 2, 1, 3)).reshape(-1)


def build_attn_fused(S: int, d: int, H: int, M_q: int = 16):
    """H heads (<= 4), one column each (K and V streams share shims 4..7 two at a time); MHA (each head has its own K and V)."""
    KT, NT, RB = 64, 64, 8
    Q_strips, S_tiles, D_tiles = S // M_q, S // KT, d // KT
    assert M_q == 16 and Q_strips % 2 == 0 and H <= 4 and S % 512 == 0
    bands = M_q // 4
    sbands = M_q // RB
    KBY = S_tiles * D_tiles * KB_TILE
    SD = 2 if S <= 512 else 1  # score buffer depth (mem tile budget)

    mm_qk_base = K.mm_bfp(M_q, KT, NT, mixed=True)
    mm_pv = K.mm(M_q, KT, NT, bf16, bf16, b_col_maj=False)
    _, lay_v, _ = mm_pv.contract.layouts
    zero_s, zero_c = K.zero((M_q * NT,), bf16), K.zero((M_q * NT,), bf16)
    sm_k, ce_k = K.softmax(S), K.conv_even()

    q_ty = np.ndarray[(M_q * KT,), np.dtype[bf16]]
    k_ty = np.ndarray[(KB_TILE,), np.dtype[np.uint8]]
    v_ty = np.ndarray[(KT * NT,), np.dtype[bf16]]
    c_ty = np.ndarray[(M_q * NT,), np.dtype[bf16]]
    s_i8 = np.ndarray[(M_q * S * 2,), np.dtype[np.int8]]
    b_i8 = np.ndarray[(RB * S * 2,), np.dtype[np.int8]]
    mm_qk = mm_qk_base.object_file.bind("matmul_vectorized_different_datatypes", [q_ty, k_ty, c_ty])

    tap_a = TensorAccessPattern([M_q * KT], 0, [M_q // 8, 8, 8, 8], [512, 8, 64, 1])
    tap_s_mem = TensorAccessPattern([M_q * S * 2], 0, [sbands, S_tiles, 2, RB * 64], [RB * 128, M_q * 128, RB * 64, 1])
    tap_s_sm = TensorAccessPattern([RB * S * 2], 0, [S_tiles * 8, RB, 16], [16, S * 2, 1])
    tap_p_sm = TensorAccessPattern([M_q * S * 2], 0, [S_tiles, M_q, 128], [128, S * 2, 1])
    tap_p_mem = TensorAccessPattern([M_q * S * 2], 0, [S_tiles * bands, 8, 4, 16], [512, 16, 128, 1])
    tap_c_mem = TensorAccessPattern([M_q * NT], 0, [bands, 4, 8, 8], [256, 8, 32, 1])

    Q_ty = np.ndarray[(H * S * d,), np.dtype[bf16]]
    K_ty = np.ndarray[(H * KBY,), np.dtype[np.uint8]]
    V_ty = np.ndarray[(H * S * d,), np.dtype[bf16]]
    C_ty = np.ndarray[(S * H * d,), np.dtype[bf16]]

    @iron.jit
    def attn_fused(Q_in: In, K_in: In, V_in: In, Ctx_out: Out):
        sh_q = [Tile(h, 0) for h in range(H)]
        mem_q = [Tile(h, 1) for h in range(H)]
        sh_k = [Tile(4 + h // 2, 0) for h in range(H)]  # two K streams per shim
        mem_k = [Tile(4 + h // 2, 1) for h in range(H)]
        sh_v = [Tile(6 + h // 2, 0) for h in range(H)]
        mem_v = [Tile(6 + h // 2, 1) for h in range(H)]

        of_q_in = [ObjectFifo(q_ty, depth=2, name=f"af_qi_{h}") for h in range(H)]
        of_q_mem = [of_q_in[h].cons().forward(tile=mem_q[h], depth=D_tiles, to_stream=tap_a, name=f"af_qm_{h}") for h in range(H)]
        of_k_in = [ObjectFifo(k_ty, depth=2, name=f"af_ki_{h}") for h in range(H)]
        of_k_mem = [of_k_in[h].cons().forward(tile=mem_k[h], depth=2, name=f"af_km_{h}") for h in range(H)]
        of_v_in = [ObjectFifo(v_ty, depth=2, name=f"af_vi_{h}") for h in range(H)]
        of_v_mem = [of_v_in[h].cons().forward(tile=mem_v[h], depth=2, to_stream=lay_v.stream, name=f"af_vm_{h}") for h in range(H)]

        of_s_in = [ObjectFifo(s_i8, depth=SD, name=f"af_si_{h}") for h in range(H)]
        of_s_mem = []
        for h in range(H):
            f = of_s_in[h].cons().forward(tile=mem_q[h], depth=SD, to_stream=tap_s_mem, name=f"af_sm_{h}")
            f._consumer_obj_type = b_i8
            f._from_stream_per_cons = tap_s_sm
            of_s_mem.append(f)

        of_p_in = [[ObjectFifo(s_i8, depth=1, to_stream=tap_p_sm, name=f"af_pi_{h}_{j}") for j in range(2)] for h in range(H)]
        of_p_mem = [[of_p_in[h][j].cons().forward(tile=mem_q[h], depth=1, to_stream=tap_p_mem, name=f"af_pm_{h}_{j}") for j in range(2)] for h in range(H)]
        of_c_in = [[ObjectFifo(c_ty, depth=D_tiles, name=f"af_ci_{h}_{j}") for j in range(2)] for h in range(H)]
        of_c_mem = [[of_c_in[h][j].cons().forward(tile=mem_q[h], depth=2, to_stream=tap_c_mem, name=f"af_cm_{h}_{j}") for j in range(2)] for h in range(H)]

        def qk_body(oq, ok, os_out, mm_fn, z_fn, ce_fn):
            ce_fn()
            s_tile_ty = ir.MemRefType.get([M_q * NT], ir.BF16Type.get())
            for _ in range_(Q_strips):
                q_tiles = oq.acquire(D_tiles)
                s_buf = os_out.acquire(1)
                for st in range(S_tiles):
                    s_v = memref.view(s_tile_ty, s_buf, constant(st * M_q * NT * 2, index=True), [])
                    z_fn(s_v)
                    for dt in range(D_tiles):
                        k_t = ok.acquire(1)
                        mm_fn(q_tiles[dt], k_t, s_v)
                        ok.release(1)
                os_out.release(1)
                oq.release(D_tiles)

        def sm_body(os_in, op_a, op_b, sm_fn, ce_fn):
            ce_fn()
            row_ty = ir.MemRefType.get([S], ir.BF16Type.get())
            c_s = _i32(S)

            def strip(op_out):
                p_buf = op_out.acquire(1)
                for b in range(sbands):
                    s_band = os_in.acquire(1)
                    for r in range(RB):
                        s_row = memref.view(row_ty, s_band, constant(r * S * 2, index=True), [])
                        p_row = memref.view(row_ty, p_buf, constant((b * RB + r) * S * 2, index=True), [])
                        sm_fn(s_row, p_row, c_s)
                    os_in.release(1)
                op_out.release(1)

            for _ in range_(Q_strips // 2):
                strip(op_a)
                strip(op_b)

        def pv_body(op, ov, oc, mm_fn, z_fn, ce_fn):
            ce_fn()
            p_ty = ir.MemRefType.get([M_q * KT], ir.BF16Type.get())
            for _ in range_(Q_strips // 2):
                c_tiles = oc.acquire(D_tiles)
                for dt in range(D_tiles):
                    z_fn(c_tiles[dt])
                p_buf = op.acquire(1)
                for st in range(S_tiles):
                    p_v = memref.view(p_ty, p_buf, constant(st * M_q * KT * 2, index=True), [])
                    for dt in range(D_tiles):
                        v_t = ov.acquire(1)
                        mm_fn(p_v, v_t, c_tiles[dt])
                        ov.release(1)
                op.release(1)
                oc.release(D_tiles)

        workers = []
        for h in range(H):
            workers.append(Worker(qk_body, fn_args=[of_q_mem[h].cons(), of_k_mem[h].cons(), of_s_in[h].prod(), mm_qk, zero_s, ce_k], tile=Tile(h, 2)))
            workers.append(Worker(sm_body, fn_args=[of_s_mem[h].cons(), of_p_in[h][0].prod(), of_p_in[h][1].prod(), sm_k, ce_k], tile=Tile(h, 3)))
            for j in range(2):
                workers.append(Worker(pv_body, fn_args=[of_p_mem[h][j].cons(), of_v_mem[h].cons(), of_c_in[h][j].prod(), mm_pv, zero_c, ce_k], tile=Tile(h, 4 + j)))

        q_hdls = [of_q_in[h].prod(tile=sh_q[h]) for h in range(H)]
        c_hdls = [of_c_mem[h][j].cons(tile=sh_q[h]) for h in range(H) for j in range(2)]
        k_hdls = [of_k_in[h].prod(tile=sh_k[h]) for h in range(H)]
        v_hdls = [of_v_in[h].prod(tile=sh_v[h]) for h in range(H)]

        def seq(Q_t, K_t, V_t, C_t, *hdls):
            qhs, chs = hdls[:H], hdls[H:3 * H]
            khs, vhs = hdls[3 * H:4 * H], hdls[4 * H:5 * H]
            tg = TaskGroup()
            for h in range(H):
                qhs[h].fill(Q_t, tap=TensorAccessPattern([H * S * d], h * S * d, [Q_strips, D_tiles, M_q, KT], [M_q * d, KT, d, 1]), group=tg)
                for j in range(2):
                    tap_c = TensorAccessPattern([S * H * d], h * d + j * M_q * H * d, [Q_strips // 2, D_tiles, M_q, NT], [2 * M_q * H * d, NT, H * d, 1])
                    chs[h * 2 + j].drain(C_t, tap=tap_c, wait=True, group=tg)
                khs[h].fill(K_t, tap=TensorAccessPattern([H * KBY], h * KBY, [Q_strips, KBY // 512, 512], [0, 512, 1]), group=tg)
                vhs[h].fill(V_t, tap=TensorAccessPattern([H * S * d], h * S * d, [Q_strips // 2, (S * d) // 512, 512], [0, 512, 1]), group=tg)
            tg.finish()

        rt = Runtime(seq, [Q_ty, K_ty, V_ty, C_ty, *q_hdls, *c_hdls, *k_hdls, *v_hdls])
        return Program(DEV, rt, workers=workers).resolve_program()

    return attn_fused


def main(S=512, d=128, H=4, iters=10):
    rng = np.random.default_rng(3)
    Q = (rng.normal(0, 1, (H, S, d)) / np.sqrt(d)).astype(bf16)
    Kk = rng.normal(0, 1, (H, S, d)).astype(bf16)
    V = rng.normal(0, 1, (H, S, d)).astype(bf16)
    fn = build_attn_fused(S, d, H)
    Qd = iron.tensor(Q.reshape(-1), dtype=bf16)
    Kd = iron.tensor(np.concatenate([pack_k(Kk[h], S, d) for h in range(H)]), dtype=np.uint8)
    Vd = iron.tensor(np.concatenate([tile_v(V[h], S, d) for h in range(H)]), dtype=bf16)
    Cd = iron.zeros(S * H * d, dtype=bf16)
    for _ in range(3):
        _, kr = fn(Qd, Kd, Vd, Cd)
    ts = []
    for _ in range(iters):
        _, kr = fn(Qd, Kd, Vd, Cd)
        ts.append(kr.npu_time / 1e3)
    got = Cd.numpy().reshape(S, H, d).astype(np.float32)
    cs = []
    for h in range(H):
        s = Q[h].astype(np.float32) @ Kk[h].astype(np.float32).T
        p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        ref = p @ V[h].astype(np.float32)
        cs.append(float(np.dot(ref.ravel(), got[:, h].ravel()) / (np.linalg.norm(ref) * np.linalg.norm(got[:, h]))))
    med = float(np.median(ts))
    print(f"fused S={S} d={d} H={H}: npu={med:.0f}us {4.0*S*S*d*H/(med*1e-6)/1e12:.2f} TFLOPS cos_min={min(cs):.5f}", flush=True)


if __name__ == "__main__":
    main(S=int(sys.argv[1]) if len(sys.argv) > 1 else 512)