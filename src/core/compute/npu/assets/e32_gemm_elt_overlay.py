"""GEMM + element-wise overlay: ONE hardware image holding the Q8 1024x1024 GEMM (4x4 cores, columns 0-3) and the
opcode-driven element-wise cores (columns 4-7, one core each). Every variant (gemm, add, mul, silu, rms, swiglu)
builds the same workers and fifos; only the runtime sequence (which handles it fills/drains, the op RTP) differs.

  ~/venv-npu/bin/python e32_gemm_elt_overlay.py <out_dir> [m_blocks]

Writes ovl_<variant>.insts.bin for every variant and ovl.xclbin (from the gemm variant), and checks each variant on
the device against numpy.
"""
import hashlib, shutil, sys
from pathlib import Path
import numpy as np
from ml_dtypes import bfloat16
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e10_quant_gemm as E
from e10_quant_gemm import iron, bf16, DEV, Q8_TILE_BYTES
from aie.helpers.taplib import TensorAccessPattern
from aie.helpers.dialects.scf import if_, else_
from aie.iron import Buffer, In, Out, kernels as K
from aie.iron.controlflow import range_
from aie.iron.dataflow import ObjectFifo
from aie.iron.device import Tile
from aie.iron.program import Program
from aie.iron.runtime import Runtime, TaskGroup
from aie.iron.worker import Worker, WorkerRuntimeBarrier
from aie.iron.kernel import ExternalFunction
from aie.utils import config

ELT_COLS, TILE, NELEM = 4, 1024, 262144
import os as _os2
ELT_FLAGS = _os2.environ.get("E32_ELT_FLAGS", "-Os").split()   # code size of the element-wise kernels (16 KB program memory)
ND = NELEM // (ELT_COLS * TILE)  # tiles per element-wise core (64)
OPS = ["add", "mul", "silu", "rms", "swiglu", "rms128", "rope128", "rope64", "gelu", "lng"]   # op code = index; attention is 10
M64_OPS = [o + "_m64" for o in OPS]
M128_OPS = [o + "_m128" for o in OPS]
RMS2_VARIANTS = ["rms2", "rms2_m64"]   # 2048-wide RMSNorm (row = same row of two consecutive blocks), op code 11
SWIGLU_G = {"swiglu_m64_g2": 2, "swiglu_m64_g3": 3, "swiglu_m64_g5": 5, "swiglu_m64_g10": 10}   # G consecutive device blocks, first 64 rows of each
# decode attention (one query row; head_dim 128, 2 KV heads = 4 query heads per element-wise core): one variant per padded
# context length (tokens), all with the K cache at token 0 and the V cache at token KV_TOK of one combined buffer
ATTN_PADS = [256, 512, 1024, 2048, 4096]
ATTN_VARIANTS = [f"attn_p{n}" for n in ATTN_PADS]
# bidirectional prefill attention (head_dim 64, 16 heads) on the GEMM cores: variant pf_p<keys>; (query blocks of 64 rows per
# dispatch, key count) -- queries beyond 256 rows are split over several dispatches by the engine
# pf_*: head_dim 64 (32-key objects); pg_*: head_dim 128 GQA 16/8, causal (16-key objects), (query blocks, keys, head_dim / 64)
PF_VARIANTS = {"pf_p64": (1, 64, 1), "pf_p128": (2, 128, 1), "pf_p256": (4, 256, 1), "pf_p512": (4, 512, 1),
               "pg_p64": (1, 64, 2), "pg_p128": (2, 128, 2), "pg_p256": (2, 256, 2), "pg_p256b": (2, 256, 2)}
# ph<pass>_*: 32 q heads / 8 kv heads (Qwen3-4B): pass 0 = q heads 0..15 (kv 0..3), pass 1 = q heads 16..31 (kv 4..7);
# the engine hands each pass the matching two Q / O slices, only the kv head of local head h differs: h // 4 + 4 * pass
PF_KV = {}   # variant -> (q heads per kv head, first kv head)
for _ps in range(2):
    for _nm, _v in (("p64", (1, 64, 2)), ("p128", (2, 128, 2)), ("p256", (2, 256, 2)), ("p256b", (2, 256, 2))):
        PF_VARIANTS[f"ph{_ps}_{_nm}"] = _v
        PF_KV[f"ph{_ps}_{_nm}"] = (4, 4 * _ps)
PF_QBASE = {"pg_p256b": 2, "ph0_p256b": 2, "ph1_p256b": 2}   # first query block of the dispatch (causal mask position)
KV_TOK = 4096   # first 64 rows (65536 elements) only: the element-wise cores run a quarter of the tiles
GEMM_VARIANTS = ["gemm", "pitch4", "sum", "sum_pitch4", "gemm_k2", "gemm_k3", "gemm_k4", "gemm_wn8",
                 "gemm_k2_pitch4", "gemm_k3_pitch4", "gemm_k4_pitch4"]   # *_pitch4: long-K chunk writing into one of 4 slots of a row
WN_G = 8   # N blocks of 1024 per dispatch in the wide-N variant (LM head)
import os as _os
Q4 = _os.environ.get('E32_Q4') == '1'   # overlay_q4: Q4 (q4nx) weights dequantised on the core, no prefill-attention variants
BT = E.Q4_TILE_BYTES if Q4 else Q8_TILE_BYTES   # weight bytes per 64x64 tile
BLK = 256 * 1024  # elements of one device activation block (256 rows x 1024); K slices of a chunk are consecutive blocks
HERE = Path(__file__).resolve().parent / "overlay"
EPS = 1e-6
KD = ND_ = 1024


def build(variant: str, m_blocks: int = 1):
    MB = m_blocks
    K_dim = N_dim = 1024
    M, R, C, MT, KT, NT = 64 * MB, 4, 4, 16, 64, 64
    DC = max(2, min(2 * MB, 4))
    K_tiles, N_col = K_dim // KT, N_dim // C
    N_tiles_col = N_col // NT
    mm_base = K.mm_bfp(MT, KT, NT, mixed=True)
    a_ty = np.ndarray[(MT * KT,), np.dtype[bf16]]
    b_ty = np.ndarray[(Q8_TILE_BYTES,), np.dtype[np.uint8]]
    bq_ty = np.ndarray[(E.Q4_TILE_BYTES,), np.dtype[np.uint8]]
    bf_ty = bq_ty if Q4 else b_ty   # object type of the weight fifo
    c_ty = np.ndarray[(MT * NT,), np.dtype[bf16]]
    c2_ty = np.ndarray[(2 * MT * NT,), np.dtype[bf16]]
    mm_k = mm_base.object_file.bind("matmul_vectorized_different_datatypes", [a_ty, b_ty, c_ty])
    z_k, ce_k = K.zero((MT * NT,), bf16), K.conv_even()
    q4_k = K.quant.q4nx_dequant(m_tile=NT, k_tile=KT, group=32, ct_k=KT, s=8, t=8) if Q4 else None
    tap_tile_a = TensorAccessPattern([MT * KT], 0, [2, 8, 8, 8], [512, 8, 64, 1])
    tap_c1 = TensorAccessPattern([MT * NT], 0, [2, 8, 8, 8], [512, 8, 64, 1])
    a_cols = [C + r for r in range(R)]
    col_b_bytes = N_tiles_col * K_tiles * BT
    total_b_bytes = C * col_b_bytes
    is_gemm = variant in GEMM_VARIANTS
    EG = SWIGLU_G.get(variant, 1)   # device blocks per dispatch (element-wise multi-block variants)
    vb = "swiglu_m64" if EG > 1 else variant
    is_rms2 = variant in RMS2_VARIANTS
    is_m64 = vb in M64_OPS or variant == "rms2_m64"
    is_m128 = variant in M128_OPS
    ROWFRAC = 4 if is_m64 else (2 if is_m128 else 1)   # element-wise variants process 1/ROWFRAC of the 256-row block
    is_attn = variant in ATTN_VARIANTS
    is_pf = variant in PF_VARIANTS
    PF_NQB, PF_NK, PF_ND = PF_VARIANTS.get(variant, (0, 0, 1))
    PF_NKB = PF_NK // (32 // PF_ND)   # K/V object pairs per head
    PF_AEL = PF_NQB * 64 * 1024 + ((BLK) if PF_ND == 2 else 0)   # elements of the Q / O buffer (head_dim 128: two slices)
    PF_V_B = 512 * 2048   # byte offset of V (K and V regions are 512 rows for every variant)
    PF_HDR_B = 2 * PF_V_B + 4 * 2048   # header object after K, V and 4 pad rows
    PF_B_BYTES = PF_HDR_B + 4608
    NPAD = int(variant.split("_p")[1]) if is_attn else 0
    op_code = 10 if is_attn else (11 if is_rms2 else 0 if (is_gemm or is_pf) else OPS.index(vb.replace("_m64", "").replace("_m128", "")))
    elt_tiles = NPAD // 4 if is_attn else (ND // ROWFRAC) * EG   # tiles per element-wise core in this dispatch
    is_sum = variant in ("sum", "sum_pitch4")
    KS = int(variant.split("_")[1][1]) if variant.startswith("gemm_k") else 1   # K slices accumulated inside the core
    G = WN_G if variant == "gemm_wn8" else 1   # N blocks per dispatch
    PITCH = 4 * N_dim if variant.endswith("pitch4") else N_dim
    A_PITCH = 4 * K_dim if is_sum else K_dim

    tile_ty = np.ndarray[(TILE,), np.dtype[bf16]]
    k_add, k_mul = K.eltwise.add_sized(TILE), K.eltwise.mul_sized(TILE)
    k_silu = K.activation.silu_sized(TILE)
    kd, rt = Path(config.aie_kernels_dir()), Path(config.aie_runtime_lib_dir()) / "AIE2P"
    inc = [str(kd), str(rt), str(kd.parent)]
    i32, f32 = np.int32, np.float32
    k_rms = ExternalFunction("ovl_rms_rows", source_file=str(HERE / "ovl_rms_rows.cc"), arg_types=[tile_ty, tile_ty, i32, i32, f32], include_dirs=inc, compile_flags=ELT_FLAGS)
    k_rope = ExternalFunction("ovl_rope_rows", source_file=str(HERE / "ovl_rope_rows.cc"), arg_types=[tile_ty, tile_ty, tile_ty, i32, i32], include_dirs=inc, compile_flags=ELT_FLAGS)
    chunk = (NELEM // ROWFRAC) // ELT_COLS
    k_gelu = K.activation.gelu_sized(TILE)
    k_ln = ExternalFunction("ovl_ln_gamma", source_file=str(HERE / "ovl_ln_gamma.cc"), arg_types=[tile_ty, tile_ty, tile_ty, i32], include_dirs=inc, compile_flags=ELT_FLAGS)
    k_pf = ExternalFunction("ovl_pf_step", source_file=str(HERE / "ovl_pf_attn.cc"), arg_types=[a_ty, b_ty, b_ty, a_ty, i32, i32], include_dirs=inc)
    k_rms2 = ExternalFunction("ovl_rms2", source_file=str(HERE / "ovl_rms2.cc"), arg_types=[tile_ty, tile_ty, tile_ty, tile_ty, tile_ty, tile_ty, f32], include_dirs=inc, compile_flags=ELT_FLAGS)
    k_attn = ExternalFunction("ovl_attn_step", source_file=str(HERE / "ovl_attn_dec.cc"), arg_types=[tile_ty, tile_ty, tile_ty, i32], include_dirs=inc, compile_flags=ELT_FLAGS)

    # host argument types: the gemm variant and the element-wise variants have different shapes (3 arguments each)
    if is_gemm:
        A_ty = np.ndarray[((M * A_PITCH) if KS == 1 else KS * BLK,), np.dtype[bf16]]
        B_ty = np.ndarray[(KS * G * total_b_bytes,), np.dtype[np.uint8]]
        C_ty = np.ndarray[((M * PITCH) if G == 1 else G * BLK,), np.dtype[bf16]]
    elif is_pf:
        A_ty = np.ndarray[(PF_AEL,), np.dtype[bf16]]
        B_ty = np.ndarray[(PF_B_BYTES,), np.dtype[np.uint8]]
        C_ty = np.ndarray[(PF_AEL,), np.dtype[bf16]]
    elif is_rms2:
        A_ty = C_ty = np.ndarray[(2 * NELEM,), np.dtype[bf16]]
        B_ty = np.ndarray[(2 * TILE,), np.dtype[bf16]]
    elif is_attn:
        A_ty = np.ndarray[(2 * BLK,), np.dtype[bf16]]
        B_ty = np.ndarray[(2 * KV_TOK * 1024,), np.dtype[bf16]]
        C_ty = np.ndarray[(2 * BLK,), np.dtype[bf16]]
    else:
        A_ty = B_ty = C_ty = np.ndarray[(NELEM * EG,), np.dtype[bf16]]

    @iron.jit
    def ovl(A_in: In, B_in: In, C_out: Out):
        # ---- GEMM (columns 0-3), A enters through the shims of columns 0-3 so columns 4-7 keep their shim DMAs
        of_a_in = [ObjectFifo(a_ty, depth=4, name=f"q8_ai_{r}") for r in range(R)]
        of_a_bc = [
            of_a_in[r].cons(depth=2).forward(tile=Tile(a_cols[r], 1), depth=2, to_stream=tap_tile_a, name=f"q8_ab_{r}")
            for r in range(R)
        ]
        of_b_in = [ObjectFifo(bf_ty, depth=4, name=f"q8_bi_{c}") for c in range(C)]
        of_b_mem = [of_b_in[c].cons(depth=2).forward(tile=Tile(c, 1), depth=2, name=f"q8_bm_{c}") for c in range(C)]
        of_c_out = [[ObjectFifo(c2_ty, depth=DC, to_stream=tap_c1, name=f"q8_co_{c}_{pr}") for pr in range(2)] for c in range(C)]
        of_c_in = [[None] * R for _ in range(C)]
        for c in range(C):
            for pr in range(2):
                subs = of_c_out[c][pr].prod().join(
                    [0, MT * NT], tile=Tile(c, 1), depths=[DC, DC], obj_types=[c_ty, c_ty],
                    names=[f"q8_ci_{c}_{pr*2}", f"q8_ci_{c}_{pr*2+1}"],
                )
                of_c_in[c][pr * 2], of_c_in[c][pr * 2 + 1] = subs[0], subs[1]

        krtps = [Buffer(np.ndarray[(6,), np.dtype[np.int32]], name=f"krtp_{c}_{r}", use_write_rtp=True) for c in range(C) for r in range(R)]

        kbars = [WorkerRuntimeBarrier() for _ in range(C * R)]
        if Q4:
            pfq = [Buffer(b_ty, name=f"q4_wl1_{c}_{r}", tile=Tile(c, 2 + r)) for c in range(C) for r in range(R)]
            pfb = [None] * (C * R)
        else:
            pfq = [Buffer(a_ty, name=f"pfq_{c}_{r}") for c in range(C) for r in range(R)]
            pfb = [Buffer(b_ty, name=f"pfb_{c}_{r}") for c in range(C) for r in range(R)]

        def make_gemm_body(col):
            def gemm_body(oa, ob, oc, mm_fn, z_fn, ce_fn, krtp, bar, pf_fn, dq, db):
                bar.wait_for_value(1)   # the K tile count is written by the instruction stream of this dispatch
                kk = krtp[0]
                nn = krtp[1]   # N tiles of this dispatch (wide-N variants run several 1024-wide blocks)
                md = krtp[2]   # 0 = GEMM, 1 = prefill attention
                nqd = krtp[3]   # Q tiles per head (query blocks x head_dim halves)
                nkb = krtp[4]   # K/V object pairs per head
                rr = krtp[5]    # this core's row
                bar.release_with_value(-1)   # re-arm: the next dispatch waits for its own set(1)
                with if_(md < 1) as msel:
                    ce_fn()
                    for _ in range_(nn):
                        cts = oc.acquire(MB)
                        for mb in range(MB):
                            z_fn(cts if MB == 1 else cts[mb])
                        for _ in range_(kk):
                            w = ob.acquire(1)
                            for mb in range(MB):
                                a = oa.acquire(1)
                                mm_fn(a, w, cts if MB == 1 else cts[mb])
                                oa.release(1)
                            ob.release(1)
                        oc.release(MB)
                with else_(msel):
                    hdr = ob.acquire(1)
                    pf_fn(dq, hdr, hdr, dq, 0, rr)
                    ob.release(1)
                    for cc in range(4):   # column cc owns the query heads 4 cc .. 4 cc + 3
                        if cc == col:
                            for _ in range_(4):
                                pf_fn(dq, db, db, dq, 4, rr)
                                for _ in range_(nqd):
                                    qa = oa.acquire(1)
                                    pf_fn(qa, db, db, dq, 1, rr)
                                    oa.release(1)
                                for _ in range_(nkb):
                                    kv = ob.acquire(2)
                                    pf_fn(dq, kv[0], kv[1], dq, 2, rr)
                                    ob.release(2)
                                for _ in range_(nqd):
                                    oo = oc.acquire(1)
                                    pf_fn(dq, db, db, oo, 3, rr)
                                    oc.release(1)
                        else:
                            for _ in range_(4 * nqd):
                                oa.acquire(1)
                                oa.release(1)
            return gemm_body

        def gemm_body_q4(oa, ob, oc, mm_fn, z_fn, ce_fn, krtp, bar, q4_fn, w_buf):
            bar.wait_for_value(1)
            kk = krtp[0]
            nn = krtp[1]
            bar.release_with_value(-1)
            ce_fn()
            for _ in range_(nn):
                cts = oc.acquire(MB)
                for mb in range(MB):
                    z_fn(cts if MB == 1 else cts[mb])
                for _ in range_(kk):
                    wq = ob.acquire(1)
                    q4_fn(wq, w_buf)
                    for mb in range(MB):
                        a = oa.acquire(1)
                        mm_fn(a, w_buf, cts if MB == 1 else cts[mb])
                        oa.release(1)
                    ob.release(1)
                oc.release(MB)

        workers = ([
            Worker(gemm_body_q4, fn_args=[of_a_bc[r].cons(), of_b_mem[c].cons(), of_c_in[c][r].prod(), mm_k, z_k, ce_k, krtps[c * R + r], kbars[c * R + r], q4_k, pfq[c * R + r]], tile=Tile(c, 2 + r), stack_size=2048)
            for c in range(C) for r in range(R)
        ] if Q4 else [
            Worker(make_gemm_body(c), fn_args=[of_a_bc[r].cons(), of_b_mem[c].cons(), of_c_in[c][r].prod(), mm_k, z_k, ce_k, krtps[c * R + r], kbars[c * R + r], k_pf, pfq[c * R + r], pfb[c * R + r]], tile=Tile(c, 2 + r), stack_size=6144)
            for c in range(C) for r in range(R)
        ])
        # ---- element-wise cores on columns 4-7 (row 2)
        e1 = [ObjectFifo(tile_ty, name=f"e1_{i}") for i in range(ELT_COLS)]
        e2 = [ObjectFifo(tile_ty, name=f"e2_{i}") for i in range(ELT_COLS)]
        eo = [ObjectFifo(tile_ty, name=f"eo_{i}") for i in range(ELT_COLS)]
        rtps = [Buffer(np.ndarray[(2,), np.dtype[np.int32]], name=f"eop_{i}", use_write_rtp=True) for i in range(ELT_COLS)]
        ebars = [WorkerRuntimeBarrier() for _ in range(ELT_COLS)]
        tmp = [Buffer(tile_ty, name=f"etmp_{i}") for i in range(ELT_COLS)]

        def elt_body(f1, f2, fo, rtp, tm, add_fn, mul_fn, silu_fn, rms_fn, rope_fn, ebar, attn_fn, gelu_fn, ln_fn, rms2_fn):
            ebar.wait_for_value(1)   # op and tile count are written by the instruction stream of this dispatch
            nt_ = rtp[1]
            ebar.release_with_value(-1)
            op0 = rtp[0]
            with if_(op0 < 10) as isel:
                for _ in range_(nt_):
                    a = f1.acquire(1)
                    b = f2.acquire(1)
                    o = fo.acquire(1)
                    op = rtp[0]
                    with if_(op < 1) as i0:
                        add_fn(a, b, o, TILE)
                    with else_(i0):
                        with if_(op < 2) as i1:
                            mul_fn(a, b, o, TILE)
                        with else_(i1):
                            with if_(op < 3) as i2:
                                silu_fn(a, o, TILE)
                            with else_(i2):
                                with if_(op < 4) as i3:
                                    rms_fn(a, tm, TILE, 1, EPS)
                                    mul_fn(tm, b, o, TILE)
                                with else_(i3):
                                    with if_(op < 5) as i4:
                                        silu_fn(a, tm, TILE)
                                        mul_fn(tm, b, o, TILE)
                                    with else_(i4):
                                        with if_(op < 6) as i5:
                                            rms_fn(a, tm, 128, 8, EPS)
                                            mul_fn(tm, b, o, TILE)
                                        with else_(i5):
                                            with if_(op < 7) as i6:
                                                rope_fn(a, b, o, 128, 8)
                                            with else_(i6):
                                                with if_(op < 8) as i7:
                                                    rope_fn(a, b, o, 64, 16)
                                                with else_(i7):
                                                    with if_(op < 9) as i8:
                                                        gelu_fn(a, o, TILE)
                                                    with else_(i8):
                                                        ln_fn(a, b, o, TILE)
                    f1.release(1)
                    f2.release(1)
                    fo.release(1)
            with else_(isel):
                with if_(op0 < 11) as isa:
                    # decode attention: q object (with n_valid), then nt_ K / V objects, then the context object
                    qo = f1.acquire(1)
                    attn_fn(qo, qo, tm, 0)
                    f1.release(1)
                    for _ in range_(nt_):
                        ko = f2.acquire(1)
                        vo = f1.acquire(1)
                        attn_fn(ko, vo, tm, 1)
                        f2.release(1)
                        f1.release(1)
                    oo = fo.acquire(1)
                    attn_fn(tm, tm, oo, 2)
                    fo.release(1)
                with else_(isa):
                    # 2048-wide RMSNorm: nt_ pairs of tiles (the same row of two blocks), weights w0 / w1 per pair
                    for _ in range_(nt_):
                        xs = f1.acquire(2)
                        ws = f2.acquire(2)
                        ys = fo.acquire(2)
                        rms2_fn(xs[0], xs[1], ws[0], ws[1], ys[0], ys[1], EPS)
                        f1.release(2)
                        f2.release(2)
                        fo.release(2)

        workers += [
            Worker(elt_body, fn_args=[e1[i].cons(), e2[i].cons(), eo[i].prod(), rtps[i], tmp[i], k_add, k_mul, k_silu, k_rms, k_rope, ebars[i], k_attn, k_gelu, k_ln, k_rms2], tile=Tile(C + i, 2), stack_size=4096)
            for i in range(ELT_COLS)
        ]

        a_hdls = [of_a_in[r].prod(tile=Tile(r, 0)) for r in range(R)]
        b_hdls = [of_b_in[c].prod(tile=Tile(c, 0)) for c in range(C)]
        c_hdls = [of_c_out[c][pr].cons(tile=Tile(c, 0)) for c in range(C) for pr in range(2)]
        e1h = [e1[i].prod(tile=Tile(C + i, 0)) for i in range(ELT_COLS)]
        e2h = [e2[i].prod(tile=Tile(C + i, 0)) for i in range(ELT_COLS)]
        eoh = [eo[i].cons(tile=Tile(C + i, 0)) for i in range(ELT_COLS)]
        etaps = [TensorAccessPattern([1, NELEM * EG], chunk * i, [1, 1, EG, chunk], [0, 0, NELEM, 1]) for i in range(ELT_COLS)]
        # second operand per op: full stream (add, mul, swiglu); a constant 1024 tile for silu (ignored); the weight
        # row repeated (rms: 1024; rms128: 128 repeated 8x per tile); the angle row of the token (rope: tile t reads
        # 1024 elements at t*hd, of which the first hd are the token's angles)
        base_op = vb.replace("_m64", "").replace("_m128", "")

        def btap(i):
            if base_op in ("add", "mul", "swiglu"):
                return etaps[i]
            if base_op in ("silu", "rms", "gelu", "lng"):
                return TensorAccessPattern([1, NELEM], 0, [1, 1, elt_tiles, TILE], [0, 0, 0, 1])
            if base_op == "rms128":
                return TensorAccessPattern([1, NELEM], 0, [elt_tiles, 8, 1, 128], [0, 0, 0, 1])
            hd = 128 if base_op == "rope128" else 64
            return TensorAccessPattern([1, NELEM], i * elt_tiles * hd, [1, 1, elt_tiles, TILE], [0, 0, hd, 1])

        def seq(A_t, B_t, C_t, *h):
            ahs = h[:R]; bhs = h[R:R + C]; chs = h[R + C:R + C + 2 * C]
            e1s = h[R + 3 * C:R + 3 * C + ELT_COLS]
            e2s = h[R + 3 * C + ELT_COLS:R + 3 * C + 2 * ELT_COLS]
            eos = h[R + 3 * C + 2 * ELT_COLS:]
            if is_pf:
                for r in krtps:
                    r[0] = 0
                    r[1] = 0
                    r[2] = 1
                    r[3] = PF_NQB * PF_ND
                    r[4] = PF_NKB
                for ci in range(C):
                    for ri in range(R):
                        krtps[ci * R + ri][5] = ri + 4 * PF_QBASE.get(variant, 0)
                for b in kbars:
                    b.set(1)
            elif not is_gemm:
                for r in rtps:
                    r[0] = op_code
                    r[1] = elt_tiles
                for b in ebars:
                    b.set(1)
            else:
                for r in krtps:
                    r[0] = K_tiles * KS
                    r[1] = N_tiles_col * G
                    r[2] = 0
                    r[3] = 0
                    r[4] = 0
                for b in kbars:
                    b.set(1)
            tg = TaskGroup()
            if is_gemm:
                for r in range(R):
                    if is_sum:
                        for nt in range(N_tiles_col):
                            tap_a = TensorAccessPattern([M * A_PITCH], (r * MT) * A_PITCH + nt * NT, [K_tiles, MB, MT, KT], [N_col, 64 * A_PITCH, A_PITCH, 1])
                            ahs[r].fill(A_t, tap=tap_a, group=tg)
                    elif G > 1:   # the same A tiles are replayed for every N tile of every block (stride 0)
                        tap_a = TensorAccessPattern([M * K_dim], (r * MT) * K_dim, [N_tiles_col * G, K_tiles, MT, KT], [0, KT, K_dim, 1])
                        ahs[r].fill(A_t, tap=tap_a, group=tg)
                    elif KS == 1:
                        tap_a = TensorAccessPattern([M * K_dim], (r * MT) * K_dim, [K_tiles, MB, MT, KT], [KT, 64 * K_dim, K_dim, 1])
                        for _ in range(N_tiles_col):
                            ahs[r].fill(A_t, tap=tap_a, group=tg)
                    else:
                        if MB == 1:  # the MB dimension is free for the slice dimension: one fill per N tile
                            tap_a = TensorAccessPattern([KS * BLK], (r * MT) * K_dim, [KS, K_tiles, MT, KT], [BLK, KT, K_dim, 1])
                            for _ in range(N_tiles_col):
                                ahs[r].fill(A_t, tap=tap_a, group=tg)
                        else:
                            for _ in range(N_tiles_col):
                                for sl in range(KS):
                                    tap_a = TensorAccessPattern([KS * BLK], sl * BLK + (r * MT) * K_dim, [K_tiles, MB, MT, KT], [KT, 64 * K_dim, K_dim, 1])
                                    ahs[r].fill(A_t, tap=tap_a, group=tg)
                for c in range(C):
                    if G > 1:   # G consecutive weight blocks, this column's share of each
                        tap_w = TensorAccessPattern([G * total_b_bytes], c * col_b_bytes, [1, G, N_tiles_col * K_tiles, BT], [0, total_b_bytes, BT, 1])
                    elif KS == 1:
                        tap_w = TensorAccessPattern([total_b_bytes], c * col_b_bytes, [1, 1, N_tiles_col * K_tiles, BT], [1, 1, BT, 1])
                    else:  # composite weights, per column [N tile][slice][K tile]: one linear stream
                        tap_w = TensorAccessPattern([KS * total_b_bytes], c * KS * col_b_bytes, [1, 1, N_tiles_col * KS * K_tiles, BT], [1, 1, BT, 1])
                    bhs[c].fill(B_t, tap=tap_w, group=tg)
                    for pr in range(2):
                        row_off = pr * (2 * MT)
                        if G > 1:   # block g of the output is one device block (BLK elements) further
                            tap_c = TensorAccessPattern([G * BLK], row_off * PITCH + c * N_col, [G, N_tiles_col, 2 * MT, NT], [BLK, NT, PITCH, 1])
                        else:
                            tap_c = TensorAccessPattern([M * PITCH], row_off * PITCH + c * N_col, [N_tiles_col, MB, 2 * MT, NT], [NT, 64 * PITCH, PITCH, 1])
                        chs[c * 2 + pr].drain(C_t, tap=tap_c, wait=True, group=tg)
            elif is_pf:
                for r in range(R):
                    for sl in range(PF_ND):   # head_dim 128: the 2048-wide Q is two 1024-wide slices of 8 heads
                        tap_a = TensorAccessPattern([PF_AEL], sl * BLK + r * 16 * 1024, [16, PF_NQB, 16, 64], [64, 64 * 1024, 1024, 1])
                        ahs[r].fill(A_t, tap=tap_a, group=tg)
                for c in range(C):
                    bhs[c].fill(B_t, tap=TensorAccessPattern([PF_B_BYTES], PF_HDR_B, [1, 1, 1, 4608], [0, 0, 0, 1]), group=tg)
                    for hh in range(4):
                        h = 4 * c + hh
                        if PF_ND == 1:
                            tap_kv = TensorAccessPattern([PF_B_BYTES], h * 128, [PF_NKB, 2, 36, 128], [32 * 2048, PF_V_B, 2048, 1])
                        else:   # kv head h // 2: 256 bytes per key row, 18 rows per object (16 keys + 2 ignored)
                            tap_kv = TensorAccessPattern([PF_B_BYTES], (h // PF_KV.get(variant, (2, 0))[0] + PF_KV.get(variant, (2, 0))[1]) * 256, [PF_NKB, 2, 18, 256], [16 * 2048, PF_V_B, 2048, 1])
                        bhs[c].fill(B_t, tap=tap_kv, group=tg)
                    for pr in range(2):
                        if PF_ND == 1:
                            tap_o = TensorAccessPattern([PF_AEL], pr * 32 * 1024 + c * 256, [4, PF_NQB, 32, 64], [64, 64 * 1024, 1024, 1])
                        else:
                            tap_o = TensorAccessPattern([PF_AEL], (c // 2) * BLK + (c % 2) * 512 + pr * 32 * 1024, [8, PF_NQB, 32, 64], [64, 64 * 1024, 1024, 1])
                        chs[c * 2 + pr].drain(C_t, tap=tap_o, wait=True, group=tg)
            elif is_rms2:
                rows_pc = elt_tiles
                for i in range(ELT_COLS):
                    xtap = TensorAccessPattern([1, 2 * NELEM], i * rows_pc * TILE, [1, rows_pc, 2, TILE], [0, TILE, NELEM, 1])
                    wtap = TensorAccessPattern([1, 2 * TILE], 0, [1, rows_pc, 2, TILE], [0, 0, TILE, 1])
                    e1s[i].fill(A_t, xtap, group=tg)
                    e2s[i].fill(B_t, wtap, group=tg)
                for i in range(ELT_COLS):
                    xtap = TensorAccessPattern([1, 2 * NELEM], i * rows_pc * TILE, [1, rows_pc, 2, TILE], [0, TILE, NELEM, 1])
                    eos[i].drain(C_t, xtap, wait=True, group=tg)
            elif is_attn:
                for i in range(ELT_COLS):
                    qtap = TensorAccessPattern([2 * BLK], (i // 2) * BLK + (i % 2) * 512, [1, 1, 2, 512], [0, 0, 1024, 1])
                    vtap = TensorAccessPattern([2 * KV_TOK * 1024], KV_TOK * 1024 + i * 256, [1, NPAD // 4, 4, 256], [0, 4096, 1024, 1])
                    ktap = TensorAccessPattern([2 * KV_TOK * 1024], i * 256, [1, NPAD // 4, 4, 256], [0, 4096, 1024, 1])
                    e1s[i].fill(A_t, qtap, group=tg)
                    e1s[i].fill(B_t, vtap, group=tg)
                    e2s[i].fill(B_t, ktap, group=tg)
                otap = [TensorAccessPattern([2 * BLK], (i // 2) * BLK + (i % 2) * 512, [1, 1, 1, 1024], [0, 0, 0, 1]) for i in range(ELT_COLS)]
                # a column writes 1024 elements, the second half of an even column overlaps the first half of the
                # next (odd) one: the odd columns drain after the even ones are complete
                for i in range(0, ELT_COLS, 2):
                    eos[i].drain(C_t, otap[i], wait=True, group=tg)
            else:
                for i in range(ELT_COLS):
                    e1s[i].fill(A_t, etaps[i], group=tg)
                    e2s[i].fill(B_t, btap(i), group=tg)
                for i in range(ELT_COLS):
                    eos[i].drain(C_t, etaps[i], wait=True, group=tg)
            tg.finish()
            if is_attn:
                tg2 = TaskGroup()
                for i in range(1, ELT_COLS, 2):
                    eos[i].drain(C_t, otap[i], wait=True, group=tg2)
                tg2.finish()

        rt = Runtime(seq, [A_ty, B_ty, C_ty, *a_hdls, *b_hdls, *c_hdls, *e1h, *e2h, *eoh])
        return Program(DEV, rt, workers=workers).resolve_program()

    return ovl


def elt_ref(op, a, b):
    a = a.astype(np.float32); b = b.astype(np.float32)
    silu = lambda x: x / (1 + np.exp(-x))
    if op == 0: return a + b
    if op == 1: return a * b
    if op == 2: return silu(a)
    if op in (3, 5):
        cols = 1024 if op == 3 else 128
        x = a.reshape(-1, cols)
        return (x / np.sqrt((x * x).mean(1, keepdims=True) + EPS) * b[:cols]).reshape(-1)
    if op == 4: return silu(a) * b
    if op == 8:
        t = a
        return 0.5 * t * (1 + np.tanh(0.7978845608028654 * (t + 0.044715 * t ** 3)))
    if op == 9:
        x = a.reshape(-1, 1024)
        mu = x.mean(1, keepdims=True)
        return ((x - mu) / np.sqrt(x.var(1, keepdims=True) + 1e-5) * b[:1024]).reshape(-1)
    hd = 128 if op == 6 else 64
    x = a.reshape(-1, 1024 // hd, hd)            # row t of 1024 = the heads of token t
    ang = b[: x.shape[0] * hd].reshape(-1, hd)     # angle row t, cos/sin interleaved
    c, sn = ang[:, 0::2][:, None, :], ang[:, 1::2][:, None, :]
    h = hd // 2
    out = np.concatenate([x[..., :h] * c - x[..., h:] * sn, x[..., h:] * c + x[..., :h] * sn], -1)
    return out.reshape(-1)


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    if Q4:
        (out / 'q4_overlay').write_text('q4nx weights; kernels load under the q4_* names\n')
    mb = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    rng = np.random.default_rng(5)
    shas = {}
    # gemm variants (insts for all; numerical check for the plain one, the others are compared against the stock
    # kernels by npu_overlay2_probe)
    rows = 64 * mb
    W = rng.normal(0, 0.05, (1024, 1024)).astype(np.float32)
    pack_w = E.pack_matrix_q4_q4nx if Q4 else E.pack_matrix_q8_bfp16
    Bp = pack_w(W, 1024, 1024)
    import os
    only = os.environ.get('E32_ONLY')
    for gv in GEMM_VARIANTS:
        if only and gv not in only.split(','):
            continue
        if Q4 and gv == "gemm_wn8":
            continue
        if gv == "gemm_wn8":
            Ws = [rng.normal(0, 0.05, (1024, 1024)).astype(np.float32) for _ in range(WN_G)]
            A = rng.normal(0, 0.5, (rows, 1024)).astype(bf16)
            Bv = np.concatenate([E.pack_matrix_q8_bfp16(w, 1024, 1024).reshape(-1) for w in Ws])
            Ad, Bd = iron.tensor(A.reshape(-1), dtype=bf16), iron.tensor(Bv, dtype=np.uint8)
            Cd = iron.zeros(WN_G * BLK, dtype=bf16)
            hdl, _ = build(gv, mb)(Ad, Bd, Cd)
            got = np.asarray(Cd.numpy() if hasattr(Cd, "numpy") else Cd).astype(np.float32)
            cs = []
            for g in range(WN_G):
                gg = got[g * BLK: g * BLK + rows * 1024].reshape(rows, 1024)
                rr = A.astype(np.float32) @ Ws[g]
                cs.append(float((gg * rr).sum() / np.sqrt((gg ** 2).sum() * (rr ** 2).sum())))
            print(f"gemm_wn8: min block cos={min(cs):.5f} all={[round(x, 4) for x in cs]}", flush=True)
            shas[gv] = hashlib.sha256(Path(hdl.xclbin_path).read_bytes()).hexdigest()[:16]
            shutil.copyfile(hdl.insts_path, out / f"ovl_{gv}.insts.bin")
            print(f"{gv}: xclbin_sha={shas[gv]}", flush=True)
            continue
        sm, p4 = gv in ("sum", "sum_pitch4"), gv.endswith("pitch4")
        ks = int(gv.split("_")[1][1]) if gv.startswith("gemm_k") else 1
        if ks > 1:
            Ws = [rng.normal(0, 0.05, (1024, 1024)).astype(np.float32) for _ in range(ks)]
            Af = np.zeros((ks * BLK,), dtype=np.float32).astype(bf16)
            As = [rng.normal(0, 0.5, (rows, 1024)).astype(bf16) for _ in range(ks)]
            for sl in range(ks):
                Af[sl * BLK: sl * BLK + rows * 1024] = As[sl].reshape(-1)
            A = Af
            per = [pack_w(w, 1024, 1024).reshape(4, 4, 16, BT) for w in Ws]  # [c][nt][kt]
            Bv = np.stack(per, axis=2).reshape(-1)   # [c][nt][slice][kt]
        else:
            A = rng.normal(0, 0.5, (rows, 4096 if sm else 1024)).astype(bf16)
            Bv = (E.selector_b_q4() if Q4 else E.selector_b_q8()) if sm else Bp
        Ad, Bd = iron.tensor(A.reshape(-1), dtype=bf16), iron.tensor(Bv, dtype=np.uint8)
        Cd = iron.zeros(rows * (4096 if p4 else 1024), dtype=bf16)
        hdl, _ = build(gv, mb)(Ad, Bd, Cd)
        shas[gv] = hashlib.sha256(Path(hdl.xclbin_path).read_bytes()).hexdigest()[:16]
        if gv == "gemm":
            shutil.copyfile(hdl.xclbin_path, out / "ovl.xclbin")
            got = np.asarray(Cd.numpy() if hasattr(Cd, "numpy") else Cd).astype(np.float32).reshape(rows, 1024)
            ref = A.astype(np.float32) @ W
            cos = float((got * ref).sum() / np.sqrt((got ** 2).sum() * (ref ** 2).sum()))
            print(f"gemm: cos={cos:.5f}", flush=True)
        if ks > 1:
            got = np.asarray(Cd.numpy() if hasattr(Cd, "numpy") else Cd).astype(np.float32)
            got = got.reshape(rows, 4096)[:, :1024] if p4 else got.reshape(rows, 1024)
            ref = sum(As[sl].astype(np.float32) @ Ws[sl] for sl in range(ks))
            cos = float((got * ref).sum() / np.sqrt((got ** 2).sum() * (ref ** 2).sum()))
            print(f"{gv}: cos={cos:.5f}", flush=True)
            for sl in range(ks):
                r1 = As[sl].astype(np.float32) @ Ws[sl]
                print(f"   vs slice {sl} alone: cos={float((got * r1).sum() / np.sqrt((got ** 2).sum() * (r1 ** 2).sum())):.4f}  norm got {np.linalg.norm(got):.2f} ref {np.linalg.norm(ref):.2f} slice {np.linalg.norm(r1):.2f}", flush=True)
        shutil.copyfile(hdl.insts_path, out / f"ovl_{gv}.insts.bin")
        print(f"{gv}: xclbin_sha={shas[gv]}", flush=True)
    if only == 'pf':
        for name, (nqb, nk, nd) in PF_VARIANTS.items():
            if nd == 2:
                pg_test(rng, out, name, n_valid=nk - 5 if nk > 64 else 27, causal=True, qoff=64 * PF_QBASE.get(name, 0))
                pg_test(rng, out, name, n_valid=nk - 5 if nk > 64 else 27, causal=False, qoff=64 * PF_QBASE.get(name, 0))
            else:
                pf_test(rng, out, name, n_valid=nk - 5 if nk > 64 else 27)
        return
    if only == 'attn':
        for npad in ATTN_PADS:
            attn_test(rng, out, n_valid=npad - 37, npad=npad)
        return
    # element-wise variants
    X = rng.normal(0, 1.5, NELEM).astype(bf16)
    Y = rng.normal(0, 1.0, NELEM).astype(bf16)
    for name in OPS + M64_OPS + M128_OPS:
        code = OPS.index(name.replace("_m64", "").replace("_m128", ""))
        if only and only != 'elt':
            break
        Xd, Yd, Zd = iron.tensor(X, dtype=bf16), iron.tensor(Y, dtype=bf16), iron.zeros(NELEM, dtype=bf16)
        hdl, _ = build(name, mb)(Xd, Yd, Zd)
        g = np.asarray(Zd.numpy() if hasattr(Zd, "numpy") else Zd).astype(np.float32)
        r = elt_ref(code, X, Y)
        if name in M64_OPS or name in M128_OPS:
            frac = 4 if name in M64_OPS else 2
            tail_zero = bool((g[NELEM // frac:] == 0).all())
            g, r = g[:NELEM // frac], r[:NELEM // frac]
            print(f"{name}: rows beyond 64 untouched: {tail_zero}", flush=True)
        cs = float((g * r).sum() / np.sqrt((g ** 2).sum() * (r ** 2).sum()))
        shas[name] = hashlib.sha256(Path(hdl.xclbin_path).read_bytes()).hexdigest()[:16]
        shutil.copyfile(hdl.insts_path, out / f"ovl_{name}.insts.bin")
        print(f"{name}: cos={cs:.5f} xclbin_sha={shas[name]}", flush=True)
    if not only or only in ('elt', 'rms2'):
        W2 = rng.normal(1.0, 0.3, 2 * TILE).astype(bf16)
        X2 = rng.normal(0, 1.5, 2 * NELEM).astype(bf16)
        for name in RMS2_VARIANTS:
            Xd, Wd, Zd = iron.tensor(X2, dtype=bf16), iron.tensor(W2, dtype=bf16), iron.zeros(2 * NELEM, dtype=bf16)
            hdl, _ = build(name, mb)(Xd, Wd, Zd)
            g = np.asarray(Zd.numpy() if hasattr(Zd, "numpy") else Zd).astype(np.float32)
            rows = NELEM // TILE // (4 if name.endswith("m64") else 1)
            x0 = X2[:NELEM].astype(np.float32).reshape(-1, TILE)[:rows]
            x1 = X2[NELEM:].astype(np.float32).reshape(-1, TILE)[:rows]
            ms = ((x0 ** 2).sum(1) + (x1 ** 2).sum(1)) / 2048.0
            inv = 1.0 / np.sqrt(ms + EPS)
            r0 = x0 * inv[:, None] * W2[:TILE].astype(np.float32)
            r1 = x1 * inv[:, None] * W2[TILE:].astype(np.float32)
            g0 = g[:NELEM].reshape(-1, TILE)[:rows]
            g1 = g[NELEM:].reshape(-1, TILE)[:rows]
            gg = np.concatenate([g0.ravel(), g1.ravel()]); rr = np.concatenate([r0.ravel(), r1.ravel()])
            cs = float((gg * rr).sum() / np.sqrt((gg ** 2).sum() * (rr ** 2).sum()))
            print(f"{name}: cos={cs:.5f} maxabs={np.abs(gg - rr).max():.4f} untouched tail ok={bool((g0.ravel().size == rows * TILE))}", flush=True)
            shutil.copyfile(hdl.insts_path, out / f"ovl_{name}.insts.bin")
    for name, eg in SWIGLU_G.items():
        if only and only != 'elt' and name not in only.split(','):
            continue
        Xg = rng.normal(0, 1.5, eg * NELEM).astype(bf16)
        Yg = rng.normal(0, 1.0, eg * NELEM).astype(bf16)
        Xd, Yd, Zd = iron.tensor(Xg, dtype=bf16), iron.tensor(Yg, dtype=bf16), iron.zeros(eg * NELEM, dtype=bf16)
        hdl, _ = build(name, mb)(Xd, Yd, Zd)
        g = np.asarray(Zd.numpy() if hasattr(Zd, "numpy") else Zd).astype(np.float32)
        cl = []
        for b in range(eg):
            sl = slice(b * NELEM, b * NELEM + NELEM // 4)
            r = elt_ref(4, Xg[sl], Yg[sl])
            cl.append(float((g[sl] * r).sum() / np.sqrt((g[sl] ** 2).sum() * (r ** 2).sum())))
        shas[name] = hashlib.sha256(Path(hdl.xclbin_path).read_bytes()).hexdigest()[:16]
        shutil.copyfile(hdl.insts_path, out / f"ovl_{name}.insts.bin")
        print(f"{name}: min block cos={min(cl):.5f} xclbin_sha={shas[name]}", flush=True)


def pf_test(rng, out, name, n_valid):
    nqb, nk, _nd = PF_VARIANTS[name]
    SQ = nqb * 64
    q = rng.normal(0, 1.0, (SQ, 1024)).astype(bf16)
    Kc = rng.normal(0, 1.0, (nk, 1024)).astype(bf16)
    Vc = rng.normal(0, 1.0, (nk, 1024)).astype(bf16)
    Kc[n_valid:] = rng.normal(0, 6.0, Kc[n_valid:].shape).astype(bf16)
    hdr_b = 2 * 512 * 2048 + 4 * 2048
    B = np.zeros(hdr_b + 4608, dtype=np.uint8)
    B[:nk * 2048] = Kc.reshape(-1).view(np.uint8)
    B[512 * 2048: 512 * 2048 + nk * 2048] = Vc.reshape(-1).view(np.uint8)
    B[hdr_b: hdr_b + 20] = np.array([n_valid, nqb, 1, 0, 0], dtype=np.int32).view(np.uint8)
    Ad, Bd = iron.tensor(q.reshape(-1), dtype=bf16), iron.tensor(B, dtype=np.uint8)
    Cd = iron.zeros(SQ * 1024, dtype=bf16)
    hdl, _ = build(name, 1)(Ad, Bd, Cd)
    got = np.asarray(Cd.numpy() if hasattr(Cd, "numpy") else Cd).astype(np.float32).reshape(SQ, 1024)
    import time
    t0 = time.perf_counter()
    for _ in range(10):
        build(name, 1)(Ad, Bd, Cd)
    print(f"{name}: {(time.perf_counter() - t0) * 100:.2f} ms per dispatch (incl. host overhead)", flush=True)
    ref = np.zeros((SQ, 1024), dtype=np.float32)
    for h in range(16):
        qh = q[:, h * 64:(h + 1) * 64].astype(np.float32)
        kh = Kc[:n_valid, h * 64:(h + 1) * 64].astype(np.float32)
        vh = Vc[:n_valid, h * 64:(h + 1) * 64].astype(np.float32)
        sc = qh @ kh.T / 8.0
        pr = np.exp(sc - sc.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
        ref[:, h * 64:(h + 1) * 64] = pr @ vh
    cs = float((got * ref).sum() / np.sqrt((got ** 2).sum() * (ref ** 2).sum()))
    per = [float((got[:, h * 64:(h + 1) * 64] * ref[:, h * 64:(h + 1) * 64]).sum() / np.sqrt(((got[:, h * 64:(h + 1) * 64]) ** 2).sum() * ((ref[:, h * 64:(h + 1) * 64]) ** 2).sum())) for h in range(16)]
    print(f"{name}: n={n_valid} cos={cs:.5f} min head cos={min(per):.5f} maxabs err={np.abs(got - ref).max():.4f}", flush=True)
    shutil.copyfile(hdl.insts_path, out / f"ovl_{name}.insts.bin")


def pg_test(rng, out, name, n_valid, causal, qoff=0):
    nqb, nk, _nd = PF_VARIANTS[name]
    SQ = nqb * 64
    q = rng.normal(0, 1.0, (SQ, 2048)).astype(bf16)
    Kc = rng.normal(0, 1.0, (nk, 1024)).astype(bf16)
    Vc = rng.normal(0, 1.0, (nk, 1024)).astype(bf16)
    Kc[n_valid:] = rng.normal(0, 6.0, Kc[n_valid:].shape).astype(bf16)
    hdr_b = 2 * 512 * 2048 + 4 * 2048
    B = np.zeros(hdr_b + 4608, dtype=np.uint8)
    B[:nk * 2048] = Kc.reshape(-1).view(np.uint8)
    B[512 * 2048: 512 * 2048 + nk * 2048] = Vc.reshape(-1).view(np.uint8)
    B[hdr_b: hdr_b + 20] = np.array([n_valid, nqb, 2, int(causal), 0], dtype=np.int32).view(np.uint8)
    A = np.zeros(BLK + SQ * 1024, dtype=np.float32).astype(bf16)
    for sl in range(2):
        A[sl * BLK: sl * BLK + SQ * 1024] = q[:, sl * 1024:(sl + 1) * 1024].reshape(-1)
    Ad, Bd = iron.tensor(A, dtype=bf16), iron.tensor(B, dtype=np.uint8)
    Cd = iron.zeros(BLK + SQ * 1024, dtype=bf16)
    hdl, _ = build(name, 1)(Ad, Bd, Cd)
    g = np.asarray(Cd.numpy() if hasattr(Cd, "numpy") else Cd).astype(np.float32)
    got = np.concatenate([g[sl * BLK: sl * BLK + SQ * 1024].reshape(SQ, 1024) for sl in range(2)], axis=1)
    import time
    t0 = time.perf_counter()
    for _ in range(10):
        build(name, 1)(Ad, Bd, Cd)
    print(f"{name}: {(time.perf_counter() - t0) * 100:.2f} ms per dispatch (incl. host overhead)", flush=True)
    ref = np.zeros((SQ, 2048), dtype=np.float32)
    for h in range(16):
        kv = h // PF_KV.get(name, (2, 0))[0] + PF_KV.get(name, (2, 0))[1]
        qh = q[:, h * 128:(h + 1) * 128].astype(np.float32)
        kh = Kc[:n_valid, kv * 128:(kv + 1) * 128].astype(np.float32)
        vh = Vc[:n_valid, kv * 128:(kv + 1) * 128].astype(np.float32)
        sc = qh @ kh.T / np.sqrt(128.0)
        if causal:
            ii = qoff + np.arange(SQ)[:, None]
            sc = np.where(np.arange(n_valid)[None, :] <= ii, sc, -1e30)
        pr = np.exp(sc - sc.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
        ref[:, h * 128:(h + 1) * 128] = pr @ vh
    cs = float((got * ref).sum() / np.sqrt((got ** 2).sum() * (ref ** 2).sum()))
    per = [float((got[:, h * 128:(h + 1) * 128] * ref[:, h * 128:(h + 1) * 128]).sum() / np.sqrt(((got[:, h * 128:(h + 1) * 128]) ** 2).sum() * ((ref[:, h * 128:(h + 1) * 128]) ** 2).sum())) for h in range(16)]
    print(f"{name}: n={n_valid} causal={causal} cos={cs:.5f} min head cos={min(per):.5f} maxabs err={np.abs(got - ref).max():.4f}", flush=True)
    shutil.copyfile(hdl.insts_path, out / f"ovl_{name}.insts.bin")


def attn_test(rng, out, n_valid=200, npad=256):
    name = f"attn_p{npad}"
    q = rng.normal(0, 1.0, (16, 128)).astype(bf16)
    Kc = rng.normal(0, 1.0, (KV_TOK, 8, 128)).astype(bf16)   # rows beyond n_valid are garbage that must be masked
    Vc = rng.normal(0, 1.0, (KV_TOK, 8, 128)).astype(bf16)
    Kc[n_valid:] = rng.normal(0, 6.0, Kc[n_valid:].shape).astype(bf16)
    A = np.zeros(2 * BLK, dtype=np.float32).astype(bf16)
    for c in range(4):
        base = (c // 2) * BLK
        A[base + (c % 2) * 512: base + (c % 2) * 512 + 512] = q[4 * c:4 * c + 4].reshape(-1)
        idx = base + 1024 + (c % 2) * 512
        u = A.view(np.uint16)
        u[idx] = n_valid & 0xFFFF
        u[idx + 1] = n_valid >> 16
    B = np.zeros(2 * KV_TOK * 1024, dtype=np.float32).astype(bf16)
    B[:KV_TOK * 1024] = Kc.reshape(-1)
    B[KV_TOK * 1024:] = Vc.reshape(-1)
    Ad, Bd = iron.tensor(A, dtype=bf16), iron.tensor(B, dtype=bf16)
    Cd = iron.zeros(2 * BLK, dtype=bf16)
    hdl, _ = build(name, 1)(Ad, Bd, Cd)
    got = np.asarray(Cd.numpy() if hasattr(Cd, "numpy") else Cd).astype(np.float32)
    ref = np.zeros((16, 128), dtype=np.float32)
    for h in range(16):
        kv = h // 2
        sc = Kc[:n_valid, kv].astype(np.float32) @ q[h].astype(np.float32) / np.sqrt(128.0)
        p = np.exp(sc - sc.max()); p /= p.sum()
        ref[h] = p @ Vc[:n_valid, kv].astype(np.float32)
    res = np.zeros((16, 128), dtype=np.float32)
    for c in range(4):
        for hh in range(4):
            o0 = (c // 2) * BLK + (c % 2) * 512 + hh * 128
            res[4 * c + hh] = got[o0:o0 + 128]
    cs = float((res * ref).sum() / np.sqrt((res ** 2).sum() * (ref ** 2).sum()))
    per = [float((res[h] * ref[h]).sum() / np.sqrt((res[h] ** 2).sum() * (ref[h] ** 2).sum())) for h in range(16)]
    print(f"{name}: n={n_valid} cos={cs:.5f} min head cos={min(per):.5f} maxabs err={np.abs(res - ref).max():.4f}", flush=True)
    shutil.copyfile(hdl.insts_path, out / f"ovl_{name}.insts.bin")


if __name__ == "__main__":
    main()
