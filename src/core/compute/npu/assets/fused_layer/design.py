from dataclasses import dataclass, field
from functools import partial
import pathlib
import numpy as np
from ml_dtypes import bfloat16

from aie.dialects import arith
from aie.dialects.aie import DMAChannelDir
from aie.dialects.aiex import (
    _as_i32,
    dma_await_task,
    dma_free_task,
    dma_start_task,
    npu_write32,
    shim_dma_single_bd_task,
)
from aie.extras import types as T
from aie.extras.dialects.arith import constant
from aie.helpers.npdtypes import np_ndarray_type_get_shape
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (
    Acquire,
    Bd,
    Buffer,
    DmaChannel,
    ObjectFifo,
    Program,
    Release,
    Runtime,
    TileDma,
    Worker,
)
from aie.iron.controlflow import range_
from aie.iron.dataflow import Flow, PacketFlow
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction
from aie.iron.kernels._common import _include_dirs, _portable_flags
from iron.operators.flm import q4nx
from iron.operators.flm.layer.design import (
    MAX_CONTEXT,
    W_BLOCK,
    X_SLICE,
    LK,
    PROJ_COLS,
    _BF16,
    _RTP_TY,
    _Ctx,
    _ProjPkt,
    _ShimPkt,
    _X_FROM_ATTN,
    _X_FROM_GLU,
    _X_FROM_RMS,
    _build_proj_gather_mem,
    _build_proj_weight_mem,
    _build_proj_x_mem,
    _ceil_mul,
    _connect,
    _single_bd,
    ping_pong,
)


@dataclass(frozen=True)
class Qwen3DecodeGeometry:
    model_dim: int
    num_attn_heads: int
    num_kv_heads: int
    intermediate_size: int
    dh: int
    attn_scale: float
    glu_slice: int = 1024
    gelu: bool = False
    qk_norm: bool = True
    rotary_dim: int | None = None
    attn_output_gate: bool = False
    name: str = field(default="qwen3", compare=False)

    def flags(self) -> list[str]:
        rdim = self.dh if self.rotary_dim is None else self.rotary_dim
        return [
            f"-DQWEN3_DECODE_MODEL_DIM={self.model_dim}",
            f"-DQWEN3_DECODE_NUM_ATTN_HEADS={self.num_attn_heads}",
            f"-DQWEN3_DECODE_NUM_KV_HEADS={self.num_kv_heads}",
            f"-DQWEN3_DECODE_INTERMEDIATE_SIZE={self.intermediate_size}",
            f"-DQWEN3_DECODE_GLU_SLICE={self.glu_slice}",
            f"-DQWEN3_DECODE_DH={self.dh}",
            f"-DQWEN3_DECODE_ROTARY_DIM={rdim}",
            f"-DQWEN3_DECODE_ATTN_SCALE={float(self.attn_scale)!r}f",
            f"-DQWEN3_DECODE_GELU={int(self.gelu)}",
            f"-DQWEN3_DECODE_QK_NORM={int(self.qk_norm)}",
            f"-DQWEN3_DECODE_ATTN_OUTPUT_GATE={int(self.attn_output_gate)}",
        ]


QWEN3_PLACEMENT = {
    "attn_qk": (2, 2),
    "attn_kv": (2, 3),
    "rms": (3, 2),
    "glu": (3, 3),
    "rope": (3, 4),
    "proj_gather_0": (0, 1),
    "proj_x": (1, 1),
    "attn_mem": (2, 1),
    "proj_gather_1": (6, 1),
    "proj_weight": (7, 1),
    "kv_shim": (2, 0),
    "x_shim": (3, 0),
}

RMS_LOCKS = dict(
    w_prod_lock=0, w_cons_lock=1, y_prod_lock=2, y_cons_lock=3,
    x_prod_lock=4, x_cons_lock=5, out_prod_lock=7, out_cons_lock=8,
)
ROPE_LOCKS = dict(
    qkv_prod_lock=0, qkv_cons_lock=1, k_prod_lock=4, k_cons_lock=5,
    v_prod_lock=6, v_cons_lock=7, rope_prod_lock=8, rope_cons_lock=9,
)
GLU_LOCKS = dict(x_prod_lock=0, x_cons_lock=1, y_prod_lock=2, y_cons_lock=3)
PROJ_LOCKS = dict(
    x_prod_lock=0, x_cons_lock=1, w_prod_lock=2, w_cons_lock=3,
    y_prod_ping_lock=4, y_prod_pong_lock=5, y_cons_ping_lock=7, y_cons_pong_lock=8,
)
ATTN_HANDSHAKE_LOCK = 8
ATTN_KV_LOCKS = dict(
    o_prod_lock=0, o_cons_lock=1, v_prod_lock=2, v_cons_lock=3, l_cons_lock=ATTN_HANDSHAKE_LOCK,
)
ATTN_QK_LOCKS = dict(k_prod_lock=2, k_cons_lock=3, l_prod_lock=ATTN_HANDSHAKE_LOCK)

RTP_ADDRESSES = {
    "attn_qk": 57344,
    "attn_kv": 14976,
}


def qwen3_layer_kernels(g: Qwen3DecodeGeometry) -> dict[str, ExternalFunction]:
    kdir = pathlib.Path(__file__).resolve().parent / "kernels"
    site_kdir = pathlib.Path.home().joinpath("venv-npu/lib/python3.12/site-packages/aie_kernels")
    rt_aie2p = __import__("os").path.expanduser("~/venv-npu/lib/python3.12/site-packages/fastflow_sdk_compiler/aie_runtime_lib/AIE2P")
    inc = [str(kdir), str(site_kdir), str(site_kdir / "common"), str(site_kdir / "activation"), rt_aie2p] + list(_include_dirs())
    base_flags = g.flags() + list(_portable_flags())

    def lock_flags(prefix, locks):
        return [f"-D{prefix}_{k.upper()}={int(v)}" for k, v in locks.items()]

    D, I, DH = g.model_dim, g.intermediate_size, g.dh
    NQ, NKV = g.num_attn_heads, g.num_kv_heads
    kv_pairs = NKV // 2
    q_per_group = NQ // NKV
    q_per_group_pad = ((q_per_group + 3) // 4) * 4
    q_padded_per_cu = 2 * q_per_group_pad

    rms_fn = ExternalFunction(
        "qwen3_rms_residual",
        source_file=str(kdir / "qwen3_rms_residual.cc"),
        arg_types=[
            np.ndarray[(D + 16,), _BF16], np.ndarray[(D,), _BF16], np.ndarray[(D,), _BF16],
            np.ndarray[(D,), _BF16], np.ndarray[(2 * D,), _BF16], np.ndarray[(2 * D,), _BF16],
        ],
        include_dirs=inc,
        compile_flags=base_flags + lock_flags("QWEN3_RMS", RMS_LOCKS),
    )
    glu_fn = ExternalFunction(
        "qwen3_glu",
        source_file=str(kdir / "qwen3_glu.cc"),
        arg_types=[
            np.ndarray[(I,), _BF16], np.ndarray[(g.glu_slice,), _BF16], np.ndarray[(g.glu_slice,), _BF16],
            np.ndarray[(g.glu_slice // 2,), _BF16], np.ndarray[(g.glu_slice // 2,), _BF16],
        ],
        include_dirs=inc,
        compile_flags=base_flags + lock_flags("QWEN3_GLU", GLU_LOCKS),
    )
    proj_fn = ExternalFunction(
        "qwen3_proj",
        source_file=str(kdir / "qwen3_proj.cc"),
        arg_types=[
            np.ndarray[(X_SLICE,), _BF16], np.ndarray[(X_SLICE,), _BF16],
            np.ndarray[(W_BLOCK,), _BF16], np.ndarray[(W_BLOCK,), _BF16],
            np.ndarray[(2 * q4nx.M_TILE + 16,), _BF16], np.ndarray[(2 * q4nx.M_TILE + 16,), _BF16],
            np.ndarray[(q4nx.M_TILE,), np.dtype[np.float32]],
            np.ndarray[(D // 32,), _BF16],
            np.int32,
        ],
        include_dirs=inc,
        compile_flags=base_flags + lock_flags("QWEN3_PROJ", PROJ_LOCKS),
    )
    q_out_elems = 2 * NQ * DH if g.attn_output_gate else NQ * DH
    rope_args = [
        np.ndarray[(q_out_elems,), _BF16], np.ndarray[(NKV * DH,), _BF16], np.ndarray[(NKV * DH,), _BF16],
        np.ndarray[(DH,), _BF16], np.ndarray[(DH,), _BF16],
        np.ndarray[(3 * DH,), _BF16],
    ]
    rope_fn = ExternalFunction(
        "qwen3_rope",
        source_file=str(kdir / "qwen3_rope.cc"),
        arg_types=rope_args,
        include_dirs=inc,
        compile_flags=base_flags + lock_flags("QWEN3_ROPE", ROPE_LOCKS),
    )
    s_ty = np.ndarray[(q_padded_per_cu * LK + 16,), _BF16]
    qk_fn = ExternalFunction(
        "qwen3_attn_qk_begin",
        source_file=str(kdir / "qwen3_attn_qk.cc"),
        arg_types=[np.ndarray[(kv_pairs * 16,), _BF16]],
        include_dirs=inc,
        compile_flags=base_flags + lock_flags("QWEN3_ATTN_QK", ATTN_QK_LOCKS),
    )
    qk_fn.qwen3_attn_qk_begin = qk_fn
    qk_fn.qwen3_attn_qk_half = qk_fn.object_file.bind(
        "qwen3_attn_qk_half",
        [
            np.ndarray[(NQ * DH,), _BF16],
            np.ndarray[(LK * DH,), _BF16], np.ndarray[(LK * DH,), _BF16],
            s_ty, np.ndarray[(kv_pairs * 16,), _BF16],
            np.ndarray[(kv_pairs * 8,), np.dtype[np.float32]],
            np.int32, np.int32, np.int32, np.int32,
        ],
    )
    qk_fn.qwen3_attn_qk_store_c = qk_fn.object_file.bind(
        "qwen3_attn_qk_store_c",
        [s_ty, np.ndarray[(kv_pairs * 8,), np.dtype[np.float32]], np.int32],
    )
    qk_fn.qwen3_attn_qk_prep_gate = qk_fn.object_file.bind(
        "qwen3_attn_qk_prep_gate",
        [np.ndarray[(2 * NQ * DH,), _BF16], np.ndarray[(NQ * DH,), _BF16], np.ndarray[(NQ * DH,), _BF16]],
    )

    kv_fn = ExternalFunction(
        "qwen3_attn_kv_begin",
        source_file=str(kdir / "qwen3_attn_kv.cc"),
        arg_types=[
            np.ndarray[(kv_pairs * 8 * DH,), np.dtype[np.float32]],
            np.ndarray[(kv_pairs * 16,), np.dtype[np.float32]],
        ],
        include_dirs=inc,
        compile_flags=base_flags + lock_flags("QWEN3_ATTN_KV", ATTN_KV_LOCKS),
    )
    kv_fn.qwen3_attn_kv_begin = kv_fn
    kv_fn.qwen3_attn_kv_s_begin = kv_fn.object_file.bind(
        "qwen3_attn_kv_s_begin",
        [s_ty, np.ndarray[(kv_pairs * 8 * DH,), np.dtype[np.float32]], np.ndarray[(kv_pairs * 16,), np.dtype[np.float32]], np.int32],
    )
    kv_fn.qwen3_attn_kv_v_half = kv_fn.object_file.bind(
        "qwen3_attn_kv_v_half",
        [s_ty, np.ndarray[(LK * DH,), _BF16], np.ndarray[(LK * DH,), _BF16], np.ndarray[(kv_pairs * 8 * DH,), np.dtype[np.float32]], np.int32, np.int32],
    )
    kv_fin_args = [np.ndarray[(kv_pairs * 8 * DH,), np.dtype[np.float32]], np.ndarray[(NQ * DH,), _BF16], np.ndarray[(kv_pairs * 16,), np.dtype[np.float32]]]
    if g.attn_output_gate:
        kv_fin_args.append(np.ndarray[(NQ * DH,), _BF16])
    kv_fn.qwen3_attn_kv_finish = kv_fn.object_file.bind("qwen3_attn_kv_finish", kv_fin_args)

    return {
        "rms_residual": rms_fn,
        "glu": glu_fn,
        "proj_main": proj_fn,
        "rope": rope_fn,
        "attn_qk": qk_fn,
        "attn_kv": kv_fn,
    }


def weight_layout(g: Qwen3DecodeGeometry):
    D, I, DH = g.model_dim, g.intermediate_size, g.dh
    dq, dk = g.num_attn_heads * DH, g.num_kv_heads * DH
    dq_proj = 2 * dq if g.attn_output_gate else dq
    shapes = {
        "qkv": (dq_proj + 2 * dk, D),
        "o": (D, dq),
        "up_gate": (2 * I, D),
        "down": (D, I),
    }
    layout, offset = {}, 0
    for name, (dout, din) in shapes.items():
        size = q4nx.packed_bytes(dout * din) // 2
        layout[name] = (offset, size, dout, din)
        offset += size
    return layout


def arg_sizes(g: Qwen3DecodeGeometry):
    D, dk = g.model_dim, g.num_kv_heads * g.dh
    wl = weight_layout(g)
    proj = sum(v[1] for v in wl.values())
    return {
        "x": D,
        "proj": proj,
        "rms": 2 * D,
        "rope_rms": 3 * g.dh,
        "kv": 2 * dk * MAX_CONTEXT,
    }


def _sequence(g: Qwen3DecodeGeometry, rtp, x_arg, proj_arg, rms_arg, rope_rms_arg, kv_arg, context_len, max_l):
    D, DH = g.model_dim, g.dh
    dk = g.num_kv_heads * DH
    L = context_len + _as_i32(1)
    weights = weight_layout(g)

    for key, (col, row) in (("attn_qk", QWEN3_PLACEMENT["attn_qk"]), ("attn_kv", QWEN3_PLACEMENT["attn_kv"])):
        npu_write32(column=col, row=row, address=rtp[key], value=L)

    window = []
    def flush(force=False):
        limit = 0 if force else 2
        while len(window) > limit:
            for task, token in window.pop(0):
                if token:
                    dma_await_task(task)
                dma_free_task(task)

    def emit(*legs):
        dma_start_task(*[t for t, _ in legs])
        window.append(legs)
        flush()

    def leg(symbol, mem, off, length, token=True, pkt=None):
        size_len = length if isinstance(length, int) else arith.extsi(T.i64(), length)
        task = shim_dma_single_bd_task(
            symbol, mem, offset=off, sizes=[1, 1, 1, size_len], strides=[0, 0, 0, 1],
            transfer_len=length, issue_token=token, packet=None if pkt is None else (0, pkt),
        )
        return task, token

    emit(leg("send_x", x_arg.op, 0, D, pkt=_ShimPkt.to_rms))
    emit(leg("send_rms", rms_arg.op, 0, 2 * D, pkt=_ShimPkt.to_rms))
    emit(leg("send_x", rope_rms_arg.op, 0, 3 * DH, pkt=_ShimPkt.to_rope))
    recv_y, _ = leg("recv_y", x_arg.op, 0, D)
    dma_start_task(recv_y)

    def move_weights(w_tuple):
        offset, _, dout, din = w_tuple
        bpr = din // q4nx.K_TILE
        stripe = bpr * W_BLOCK
        cores = len(PROJ_COLS) * 4
        for rnd in range(dout // q4nx.M_TILE // cores):
            legs = []
            for ci, col in enumerate(PROJ_COLS):
                for half in (0, 1):
                    off = offset + (rnd * cores + ci * 4 + 2 * half) * stripe
                    legs.append(leg(f"proj_w{half}_{col}", proj_arg.op, off, 2 * stripe))
            emit(*legs)

    v_cache_off = max_l * DK_VAL if False else max_l * _as_i32(dk)
    move_weights(weights["qkv"])
    L_off = (L - 1) * _as_i32(dk)
    emit(leg("recv_k", kv_arg.op, L_off, dk))
    emit(leg("recv_k", kv_arg.op, L_off + v_cache_off, dk))
    flush(force=True)

    d2m = _ceil_mul(L, LK) * _as_i32(dk)
    emit(leg("move_k", kv_arg.op, 0, d2m, pkt=12))
    emit(leg("move_v", kv_arg.op, v_cache_off, d2m, pkt=12))

    for name in ("o", "up_gate", "down"):
        move_weights(weights[name])
    flush(force=True)
    dma_await_task(recv_y)
    dma_free_task(recv_y)


def qwen3_decode_layer(dev, g: Qwen3DecodeGeometry, *, kernels=None):
    if kernels is None:
        kernels = qwen3_layer_kernels(g)
    D, I, DH = g.model_dim, g.intermediate_size, g.dh
    NQ, NKV = g.num_attn_heads, g.num_kv_heads
    kv_pairs = NKV // 2
    q_per_group = NQ // NKV
    q_per_group_pad = ((q_per_group + 3) // 4) * 4
    q_padded_per_cu = 2 * q_per_group_pad

    sizes = arg_sizes(g)
    rt = Runtime(
        partial(_sequence, g, RTP_ADDRESSES),
        [
            np.ndarray[(sizes["x"],), _BF16],
            np.ndarray[(sizes["proj"],), _BF16],
            np.ndarray[(sizes["rms"],), _BF16],
            np.ndarray[(sizes["rope_rms"],), _BF16],
            np.ndarray[(sizes["kv"],), _BF16],
            np.int32,
            np.int32,
        ],
    )
    workers = []
    grid = {(c, r): Tile(c, r, tile_type=dev.get_tile_type(c, r)) for r in range(dev.rows) for c in range(dev.cols)}
    t = {stage: grid[at] for stage, at in QWEN3_PLACEMENT.items()}

    class Ctx(_Ctx):
        def entry(self, name, symbol):
            return getattr(self.kernels[name], symbol, self.kernels[name])
    ctx = Ctx(rt, workers, g, RTP_ADDRESSES, kernels)

    # 1. RMS + Residual
    rms_t = t["rms"]
    rms_k = ctx.entry("rms_residual", "qwen3_rms_residual")
    rms_y_pkt_ty, rms_x_ty, _, _, rms_w_ty, rms_x_buf_ty = rms_k.arg_types()
    rms_x0 = Buffer(type=rms_x_ty, name="rms_x0", tile=rms_t)
    rms_x1 = Buffer(type=rms_x_ty, name="rms_x1", tile=rms_t)
    rms_xbuf = Buffer(type=rms_x_buf_ty, name="rms_xbuf", tile=rms_t)
    rms_w = Buffer(type=rms_w_ty, name="rms_w", tile=rms_t)
    rms_yout = Buffer(type=rms_x_ty, name="rms_yout", tile=rms_t)
    rms_y = Buffer(type=rms_y_pkt_ty, name="rms_y", tile=rms_t)
    rl = ctx.locks(rms_t, RMS_LOCKS, dict(w_prod_lock=1, w_cons_lock=0, y_prod_lock=0, y_cons_lock=0, x_prod_lock=2, x_cons_lock=0, out_prod_lock=1, out_cons_lock=0))
    workers.append(Worker(lambda *a: a[-1](*a[:-1]), [rms_y, rms_x0, rms_x1, rms_yout, rms_w, rms_xbuf, rms_k], tile=rms_t, stack_size=4096))
    rt.add_tile_dma(TileDma(rms_t, [
        DmaChannel(DMAChannelDir.S2MM, 0, ping_pong(rms_x0, rms_x1, rl["x_prod_lock"], rl["x_cons_lock"], tap=TensorAccessPattern(rms_x0.shape, 0, [D], [1]))),
        _single_bd(DMAChannelDir.S2MM, 1, rms_w, rl["w_prod_lock"], rl["w_cons_lock"], tap=TensorAccessPattern(rms_w.shape, 0, [2 * D], [1])),
        _single_bd(DMAChannelDir.MM2S, 0, rms_y, rl["y_cons_lock"], rl["y_prod_lock"], tap=TensorAccessPattern(rms_y.shape, 14, [D + 2], [1])),
        _single_bd(DMAChannelDir.MM2S, 1, rms_yout, rl["out_cons_lock"], rl["out_prod_lock"], tap=TensorAccessPattern(rms_yout.shape, 0, [D], [1])),
    ]))

    # 2. RoPE
    q_out_elems = 2 * NQ * DH if g.attn_output_gate else NQ * DH
    q_of = ObjectFifo(np.ndarray[(q_out_elems,), _BF16], name="q_in", depth=1 if g.attn_output_gate else 2)
    gate_of = ObjectFifo(np.ndarray[(NQ * DH,), _BF16], name="gate_in", depth=1, delegate_tile=t["attn_kv"]) if g.attn_output_gate else None
    rope_t = t["rope"]
    rope_k = ctx.entry("rope", "qwen3_rope")
    q_ty, kv_ty, _, qkv_ty, _, rope_ty = rope_k.arg_types()
    qkv0, qkv1 = Buffer(type=qkv_ty, name="rope_qkv0", tile=rope_t), Buffer(type=qkv_ty, name="rope_qkv1", tile=rope_t)
    k_buf, v_buf = Buffer(type=kv_ty, name="rope_k", tile=rope_t), Buffer(type=kv_ty, name="rope_v", tile=rope_t)
    rope_buf = Buffer(type=rope_ty, name="rope_w", tile=rope_t)
    lk = ctx.locks(rope_t, ROPE_LOCKS, dict(qkv_prod_lock=2, qkv_cons_lock=0, k_prod_lock=1, k_cons_lock=0, v_prod_lock=1, v_cons_lock=0, rope_prod_lock=1, rope_cons_lock=0))
    def rope_body(q_h, kk, v, q0, q1, rb, kern):
        q = q_h.acquire(1)
        kern(q, kk, v, q0, q1, rb)
        q_h.release(1)
    workers.append(Worker(rope_body, [q_of.prod(), k_buf, v_buf, qkv0, qkv1, rope_buf, rope_k], tile=rope_t, stack_size=4096))
    rt.add_tile_dma(TileDma(rope_t, [
        DmaChannel(DMAChannelDir.S2MM, 0, ping_pong(qkv0, qkv1, lk["qkv_prod_lock"], lk["qkv_cons_lock"])),
        DmaChannel(DMAChannelDir.MM2S, 1, [
            Bd(k_buf, acquires=[Acquire(lk["k_cons_lock"])], releases=[Release(lk["k_prod_lock"])], next=1),
            Bd(v_buf, acquires=[Acquire(lk["v_cons_lock"])], releases=[Release(lk["v_prod_lock"])], next=0),
        ]),
        _single_bd(DMAChannelDir.S2MM, 1, rope_buf, lk["rope_prod_lock"], lk["rope_cons_lock"]),
    ]))

    # 3. GLU
    glu_t = t["glu"]
    glu_k = ctx.entry("glu", "qwen3_glu")
    glu_hid_ty, glu_ug_ty, _, glu_y_ty, _ = glu_k.arg_types()
    gx0, gx1 = Buffer(type=glu_ug_ty, name="glu_x0", tile=glu_t), Buffer(type=glu_ug_ty, name="glu_x1", tile=glu_t)
    gy0, gy1 = Buffer(type=glu_y_ty, name="glu_y0", tile=glu_t), Buffer(type=glu_y_ty, name="glu_y1", tile=glu_t)
    ghid = Buffer(type=glu_hid_ty, name="glu_hid", tile=glu_t)
    gl = ctx.locks(glu_t, GLU_LOCKS, dict(x_prod_lock=2, x_cons_lock=0, y_prod_lock=2, y_cons_lock=0))
    workers.append(Worker(lambda *a: a[-1](*a[:-1]), [ghid, gx0, gx1, gy0, gy1, glu_k], tile=glu_t, stack_size=4096))
    rt.add_tile_dma(TileDma(glu_t, [
        DmaChannel(DMAChannelDir.S2MM, 0, ping_pong(gx0, gx1, gl["x_prod_lock"], gl["x_cons_lock"])),
        DmaChannel(DMAChannelDir.MM2S, 0, ping_pong(gy0, gy1, gl["y_cons_lock"], gl["y_prod_lock"], packet=(0, _X_FROM_GLU))),
    ]))

    # 4. 16 Proj cores + memtiles
    proj_k = ctx.entry("proj_main", "qwen3_proj")
    px_ty, _, pw_ty, _, py_ty, _, pyacc_ty, pbcol_ty, _ = proj_k.arg_types()
    proj_send_tiles = []
    for grp in range(2):
        gsend = []
        for csub in (0, 1):
            col = PROJ_COLS[2 * grp + csub]
            for row_pair in range(2):
                st = grid[col, 2 + row_pair * 2]
                nt = grid[col, 3 + row_pair * 2]
                sy0, sy1 = Buffer(type=py_ty, name=f"py0_{st.row}_{st.col}", tile=st), Buffer(type=py_ty, name=f"py1_{st.row}_{st.col}", tile=st)
                for pt, send_out in ((st, True), (nt, False)):
                    r, c = pt.row, pt.col
                    x0, x1 = Buffer(type=px_ty, name=f"px0_{r}_{c}", tile=pt), Buffer(type=px_ty, name=f"px1_{r}_{c}", tile=pt)
                    w0, w1 = Buffer(type=pw_ty, name=f"pw0_{r}_{c}", tile=pt), Buffer(type=pw_ty, name=f"pw1_{r}_{c}", tile=pt)
                    yacc = Buffer(type=pyacc_ty, name=f"pyacc_{r}_{c}", tile=pt)
                    bcol = Buffer(type=pbcol_ty, name=f"pbcol_{r}_{c}", tile=pt)
                    pk = ctx.locks(pt, PROJ_LOCKS, dict(x_prod_lock=2, x_cons_lock=0, w_prod_lock=2, w_cons_lock=0, y_prod_ping_lock=2, y_prod_pong_lock=2, y_cons_ping_lock=0, y_cons_pong_lock=0))
                    def pbody(xx0, xx1, ww0, ww1, yy0, yy1, ya, bc, fn, so=int(send_out)):
                        fn(xx0, xx1, ww0, ww1, yy0, yy1, ya, bc, constant(so))
                    workers.append(Worker(pbody, [x0, x1, w0, w1, sy0, sy1, yacc, bcol, proj_k], tile=pt, stack_size=10240))
                    chans = [
                        DmaChannel(DMAChannelDir.S2MM, 0, ping_pong(x0, x1, pk["x_prod_lock"], pk["x_cons_lock"])),
                        DmaChannel(DMAChannelDir.S2MM, 1, ping_pong(w0, w1, pk["w_prod_lock"], pk["w_cons_lock"])),
                    ]
                    if send_out:
                        chans.append(DmaChannel(DMAChannelDir.MM2S, 0, [
                            Bd(y, tap=TensorAccessPattern(y.shape, 14, [2 * q4nx.M_TILE + 2], [1]),
                               acquires=[Acquire(pk[f"y_cons_{h}_lock"], value=2)],
                               releases=[Release(pk[f"y_prod_{h}_lock"], value=2)], next=nxt)
                            for y, h, nxt in ((sy0, "ping", 1), (sy1, "pong", 0))
                        ]))
                    rt.add_tile_dma(TileDma(pt, chans))
                gsend.append(st)
        proj_send_tiles.append(gsend)

    _build_proj_gather_mem(ctx, t["proj_gather_0"])
    _build_proj_gather_mem(ctx, t["proj_gather_1"])
    _build_proj_weight_mem(ctx, t["proj_weight"])
    _build_proj_x_mem(ctx, t["proj_x"])

    # 5. Attention QK & KV + MemTile
    of_s = ObjectFifo(ctx.entry("attn_kv", "qwen3_attn_kv_s_begin").arg_types()[0], name="attn_s", delegate_tile=t["attn_kv"])
    qk_t, kv_t = t["attn_qk"], t["attn_kv"]
    qk_begin = ctx.entry("attn_qk", "qwen3_attn_qk_begin")
    qk_half = ctx.entry("attn_qk", "qwen3_attn_qk_half")
    qk_storec = ctx.entry("attn_qk", "qwen3_attn_qk_store_c")
    k0 = Buffer(type=qk_half.arg_types()[1], name="qk_k0", tile=qk_t)
    k1 = Buffer(type=qk_half.arg_types()[2], name="qk_k1", tile=qk_t)
    qkl = ctx.locks(qk_t, ATTN_QK_LOCKS, dict(k_prod_lock=2, k_cons_lock=0, l_prod_lock=0))
    L_qk = ctx.rtp_buffer(qk_t, "attn_qk", "RTP_L_QK")
    m_buf = Buffer(type=qk_half.arg_types()[4], name="qk_m", tile=qk_t)
    c_loc = Buffer(type=qk_half.arg_types()[5], name="qk_c", tile=qk_t)
    q_in_order = TensorAccessPattern((NQ, DH), 0, [NQ, DH // 8, 8], [8, NQ * 8, 1])

    if g.attn_output_gate:
        qk_prep = ctx.entry("attn_qk", "qwen3_attn_qk_prep_gate")
        q_tr_buf = Buffer(type=np.ndarray[(NQ * DH,), _BF16], name="qk_q_tr", tile=qk_t)
        def qk_body(s_out, q_h, q_tr, g_out, kk0, kk1, mm, cc, rtp_l, kp, kb, kh, ks):
            q_raw = q_h.acquire(1)
            gt = g_out.acquire(1)
            kp(q_raw, q_tr, gt)
            g_out.release(1)
            q_h.release(1)
            kb(mm)
            for i in range_((rtp_l[0] + (LK - 1)) // LK):
                for pair in range_(kv_pairs):
                    s = s_out.acquire(1)
                    for j in range_(2):
                        kh(q_tr, kk0, kk1, s, mm, cc, pair, j, i, rtp_l[0])
                    ks(s, cc, pair)
                    s_out.release(1)
        workers.append(Worker(qk_body, [of_s.prod(), q_of.cons(), q_tr_buf, gate_of.prod(), k0, k1, m_buf, c_loc, L_qk, qk_prep, qk_begin, qk_half, qk_storec], tile=qk_t, stack_size=4096))
    else:
        def qk_body(s_out, q_h, kk0, kk1, mm, cc, rtp_l, kb, kh, ks):
            q = q_h.acquire(1)
            kb(mm)
            for i in range_((rtp_l[0] + (LK - 1)) // LK):
                for pair in range_(kv_pairs):
                    s = s_out.acquire(1)
                    for j in range_(2):
                        kh(q, kk0, kk1, s, mm, cc, pair, j, i, rtp_l[0])
                    ks(s, cc, pair)
                    s_out.release(1)
            q_h.release(1)
        workers.append(Worker(qk_body, [of_s.prod(), q_of.cons(from_stream=q_in_order), k0, k1, m_buf, c_loc, L_qk, qk_begin, qk_half, qk_storec], tile=qk_t, stack_size=4096))
    rt.add_tile_dma(TileDma(qk_t, [DmaChannel(DMAChannelDir.S2MM, 1, ping_pong(k0, k1, qkl["k_prod_lock"], qkl["k_cons_lock"]))]))

    kv_begin = ctx.entry("attn_kv", "qwen3_attn_kv_begin")
    kv_sbeg = ctx.entry("attn_kv", "qwen3_attn_kv_s_begin")
    kv_vhalf = ctx.entry("attn_kv", "qwen3_attn_kv_v_half")
    kv_fin = ctx.entry("attn_kv", "qwen3_attn_kv_finish")
    v0, v1 = Buffer(type=kv_vhalf.arg_types()[1], name="kv_v0", tile=kv_t), Buffer(type=kv_vhalf.arg_types()[2], name="kv_v1", tile=kv_t)
    y_acc, o_buf, l_buf = Buffer(type=kv_fin.arg_types()[0], name="kv_y", tile=kv_t), Buffer(type=kv_fin.arg_types()[1], name="kv_o", tile=kv_t), Buffer(type=kv_fin.arg_types()[2], name="kv_l", tile=kv_t)
    kvl = ctx.locks(kv_t, ATTN_KV_LOCKS, dict(o_prod_lock=D // (q4nx.M_TILE * 16), o_cons_lock=0, v_prod_lock=2, v_cons_lock=0, l_cons_lock=0))
    L_kv = ctx.rtp_buffer(kv_t, "attn_kv", "RTP_L_KV")

    if g.attn_output_gate:
        def kv_body(s_in, g_in, vv0, vv1, yy, ll, oo, rtp_l, kb, ksb, kvh, kf):
            kb(yy, ll)
            for _ in range_((rtp_l[0] + (LK - 1)) // LK):
                for pair in range_(kv_pairs):
                    s = s_in.acquire(1)
                    ksb(s, yy, ll, pair)
                    for j in range_(2):
                        kvh(s, vv0, vv1, yy, pair, j)
                    s_in.release(1)
            gt = g_in.acquire(1)
            kf(yy, oo, ll, gt)
            g_in.release(1)
        workers.append(Worker(kv_body, [of_s.cons(), gate_of.cons(), v0, v1, y_acc, l_buf, o_buf, L_kv, kv_begin, kv_sbeg, kv_vhalf, kv_fin], tile=kv_t, stack_size=6144))
    else:
        def kv_body(s_in, vv0, vv1, yy, ll, oo, rtp_l, kb, ksb, kvh, kf):
            kb(yy, ll)
            for _ in range_((rtp_l[0] + (LK - 1)) // LK):
                for pair in range_(kv_pairs):
                    s = s_in.acquire(1)
                    ksb(s, yy, ll, pair)
                    for j in range_(2):
                        kvh(s, vv0, vv1, yy, pair, j)
                    s_in.release(1)
            kf(yy, oo, ll)
        workers.append(Worker(kv_body, [of_s.cons(), v0, v1, y_acc, l_buf, o_buf, L_kv, kv_begin, kv_sbeg, kv_vhalf, kv_fin], tile=kv_t, stack_size=6144))
    rt.add_tile_dma(TileDma(kv_t, [
        DmaChannel(DMAChannelDir.S2MM, 1, ping_pong(v0, v1, kvl["v_prod_lock"], kvl["v_cons_lock"])),
        _single_bd(DMAChannelDir.MM2S, 0, o_buf, kvl["o_cons_lock"], kvl["o_prod_lock"], packet=(0, _X_FROM_ATTN)),
    ]))

    # Attention memtile
    amt = t["attn_mem"]
    k_row = NKV * DH
    pair_w = 2 * DH
    # FLM two-KV-head orders: k=(k_row//8,16,8)/strides(8,k_row,1),
    # v=(k_row//8,LK,8)/strides(8,k_row,1). Local multi-pair tap looped pairs
    # per chunk; FLM order sends whole rows for the kernel's transpose loads.
    k_tap = TensorAccessPattern((LK, k_row), 0, [k_row // 8, 16, 8], [8, k_row, 1])
    v_tap = TensorAccessPattern((LK, k_row), 0, [k_row // 8, LK, 8], [8, k_row, 1])
    amt_chans = []
    for ch, (key, lids, tap) in enumerate((("k", (0, 1), k_tap), ("v", (3, 4), v_tap))):
        b0 = Buffer(type=np.ndarray[(LK, k_row), _BF16], name=f"amt_{key}0", tile=amt)
        b1 = Buffer(type=np.ndarray[(LK, k_row), _BF16], name=f"amt_{key}1", tile=amt)
        prod, cons = ctx.add_locks(amt, [(lids[0], 2), (lids[1], 0)])
        amt_chans += [
            DmaChannel(DMAChannelDir.S2MM, ch, ping_pong(b0, b1, prod, cons)),
            DmaChannel(DMAChannelDir.MM2S, ch, ping_pong(b0, b1, cons, prod, tap=tap)),
        ]
    rt.add_tile_dma(TileDma(amt, amt_chans))

    # 6. Routing
    x_shim, kv_shim, proj_x = t["x_shim"], t["kv_shim"], t["proj_x"]
    _connect(rt, x_shim, 0, rms_t, 0, pkt_id=_ShimPkt.to_rms, shim_symbol="send_x")
    _connect(rt, x_shim, 1, rms_t, 1, pkt_id=_ShimPkt.to_rms, shim_symbol="send_rms")
    _connect(rt, x_shim, 0, rope_t, 1, pkt_id=_ShimPkt.to_rope)
    _connect(rt, rms_t, 1, x_shim, 0, shim_symbol="recv_y")
    _connect(rt, rms_t, 0, proj_x, 3, pkt_id=_X_FROM_RMS)

    for col in PROJ_COLS:
        for ch in (0, 1):
            _connect(rt, grid[col, 0], ch, grid[col, 1], 4 + ch, shim_symbol=f"proj_w{ch}_{col}")
        for j in range(4):
            _connect(rt, grid[col, 1], j, grid[col, 2 + j], 1)
            _connect(rt, proj_x, 4, grid[col, 2 + j], 0)

    pkts = [_ProjPkt.to_rope, _ProjPkt.to_rms, _ProjPkt.to_glu]
    for gather_mt, send_tiles in zip((t["proj_gather_0"], t["proj_gather_1"]), proj_send_tiles):
        for j, st in enumerate(send_tiles):
            for pk in pkts:
                _connect(rt, st, 0, gather_mt, j, pkt_id=pk, keep_pkt_header=(j == 0))
    for ch, gather_mt in enumerate((t["proj_gather_0"], t["proj_gather_1"])):
        for pk in pkts:
            _connect(rt, gather_mt, 4, proj_x, ch, pkt_id=pk, keep_pkt_header=(ch == 0))

    for dst, pk in ((glu_t, _ProjPkt.to_glu), (rms_t, _ProjPkt.to_rms), (rope_t, _ProjPkt.to_rope)):
        _connect(rt, proj_x, 5, dst, 0, pkt_id=pk)

    _connect(rt, rope_t, 1, kv_shim, 0, shim_symbol="recv_k")
    _connect(rt, kv_t, 0, proj_x, 3, pkt_id=_X_FROM_ATTN)
    _connect(rt, glu_t, 0, proj_x, 3, pkt_id=_X_FROM_GLU)

    _connect(rt, kv_shim, 0, amt, 0, pkt_id=12, shim_symbol="move_k")
    _connect(rt, kv_shim, 1, amt, 1, pkt_id=12, shim_symbol="move_v")
    _connect(rt, amt, 0, qk_t, 1)
    _connect(rt, amt, 1, kv_t, 1)

    return Program(dev, rt, workers=workers).resolve_program()
