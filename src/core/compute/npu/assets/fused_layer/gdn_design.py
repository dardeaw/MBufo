from dataclasses import dataclass, field
from functools import partial
import pathlib
import numpy as np

from aie.dialects.aie import DMAChannelDir
from aie.dialects.aiex import (
    dma_await_task,
    dma_free_task,
    dma_start_task,
    npu_write32,
    shim_dma_single_bd_task,
)
from aie.extras.dialects.arith import constant
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (
    Acquire,
    Bd,
    Buffer,
    DmaChannel,
    Program,
    Release,
    Runtime,
    TileDma,
    Worker,
)
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction
from aie.iron.kernels._common import _include_dirs, _portable_flags
from iron.operators.flm import q4nx
from iron.operators.flm.layer.design import (
    W_BLOCK,
    X_SLICE,
    PROJ_COLS,
    _BF16,
    _Ctx,
    _ProjPkt,
    _ShimPkt,
    _X_FROM_ATTN,
    _X_FROM_GLU,
    _X_FROM_RMS,
    _build_proj_gather_mem,
    _build_proj_weight_mem,
    _build_proj_x_mem,
    _connect,
    _single_bd,
    ping_pong,
)


@dataclass(frozen=True)
class Qwen3GdnGeometry:
    model_dim: int
    intermediate_size: int
    in_proj_dim: int
    gate_dim: int
    glu_slice: int = 1024
    name: str = field(default="qwen3_gdn", compare=False)

    def flags(self) -> list[str]:
        return [
            f"-DQWEN3_DECODE_MODEL_DIM={self.model_dim}",
            "-DQWEN3_DECODE_NUM_ATTN_HEADS=8",
            "-DQWEN3_DECODE_NUM_KV_HEADS=2",
            f"-DQWEN3_DECODE_INTERMEDIATE_SIZE={self.intermediate_size}",
            f"-DQWEN3_DECODE_GLU_SLICE={self.glu_slice}",
            "-DQWEN3_DECODE_DH=128",
            "-DQWEN3_DECODE_ATTN_SCALE=0.1f",
            "-DQWEN3_DECODE_GELU=0",
            "-DQWEN3_DECODE_QK_NORM=0",
            "-DQWEN3_DECODE_ATTN_OUTPUT_GATE=0",
            f"-DQWEN3_GDN_IN_PROJ={self.in_proj_dim}",
            f"-DQWEN3_GDN_GATE_DIM={self.gate_dim}",
        ]


GDN_PLACEMENT = {
    "rms": (3, 2),
    "glu": (3, 3),
    "proj_gather_0": (0, 1),
    "proj_x": (1, 1),
    "proj_gather_1": (6, 1),
    "proj_weight": (7, 1),
    "gdn_shim": (2, 0),
    "x_shim": (3, 0),
}

RMS_LOCKS = dict(
    w_prod_lock=0, w_cons_lock=1, y_prod_lock=2, y_cons_lock=3,
    x_prod_lock=4, x_cons_lock=5, out_prod_lock=7, out_cons_lock=8,
)
GLU_LOCKS = dict(x_prod_lock=0, x_cons_lock=1, y_prod_lock=2, y_cons_lock=3)
PROJ_LOCKS = dict(
    x_prod_lock=0, x_cons_lock=1, w_prod_lock=2, w_cons_lock=3,
    y_prod_ping_lock=4, y_prod_pong_lock=5, y_cons_ping_lock=7, y_cons_pong_lock=8,
)
PHASE_RTP_ADDR = 0xF000


def qwen3_gdn_kernels(g: Qwen3GdnGeometry) -> dict[str, ExternalFunction]:
    kdir = pathlib.Path(__file__).resolve().parent / "kernels"
    site_kdir = pathlib.Path.home().joinpath("venv-npu/lib/python3.12/site-packages/aie_kernels")
    rt_aie2p = __import__("os").path.expanduser("~/venv-npu/lib/python3.12/site-packages/fastflow_sdk_compiler/aie_runtime_lib/AIE2P")
    inc = [str(kdir), str(site_kdir), str(site_kdir / "common"), str(site_kdir / "activation"), rt_aie2p] + list(_include_dirs())
    base_flags = g.flags() + list(_portable_flags())

    def lock_flags(prefix, locks):
        return [f"-D{prefix}_{k.upper()}={int(v)}" for k, v in locks.items()]

    D, I = g.model_dim, g.intermediate_size
    max_k = max(D, g.gate_dim, I)

    rms_fn = ExternalFunction(
        "qwen3_gdn_rms",
        source_file=str(kdir / "qwen3_gdn_rms.cc"),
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
        "qwen3_gdn_proj",
        source_file=str(kdir / "qwen3_gdn_proj.cc"),
        arg_types=[
            np.ndarray[(X_SLICE,), _BF16], np.ndarray[(X_SLICE,), _BF16],
            np.ndarray[(W_BLOCK,), _BF16], np.ndarray[(W_BLOCK,), _BF16],
            np.ndarray[(2 * q4nx.M_TILE + 16,), _BF16], np.ndarray[(2 * q4nx.M_TILE + 16,), _BF16],
            np.ndarray[(q4nx.M_TILE,), np.dtype[np.float32]],
            np.ndarray[(max_k // 32,), _BF16],
            np.int32,
        ],
        include_dirs=inc,
        compile_flags=base_flags + lock_flags("QWEN3_PROJ", PROJ_LOCKS),
    )
    return {"rms_residual": rms_fn, "glu": glu_fn, "proj_main": proj_fn}


def weight_layout(g: Qwen3GdnGeometry):
    D, I = g.model_dim, g.intermediate_size
    shapes = {
        "in_proj": (g.in_proj_dim, D),
        "out_proj": (D, g.gate_dim),
        "up_gate": (2 * I, D),
        "down": (D, I),
    }
    layout, offset = {}, 0
    for name, (dout, din) in shapes.items():
        size = q4nx.packed_bytes(dout * din) // 2
        layout[name] = (offset, size, dout, din)
        offset += size
    return layout


def arg_sizes(g: Qwen3GdnGeometry):
    wl = weight_layout(g)
    return {
        "x": g.model_dim,
        "proj": sum(v[1] for v in wl.values()),
        "rms": 2 * g.model_dim,
        "gdn_io": max(g.in_proj_dim, g.gate_dim),
    }


def _sequence(g: Qwen3GdnGeometry, phase: int, x_arg, proj_arg, rms_arg, gdn_io_arg, context_len, max_l):
    D = g.model_dim
    weights = weight_layout(g)

    window = []
    def flush(force=False):
        limit = 0 if force else 4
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
        task = shim_dma_single_bd_task(
            symbol, mem, offset=off, sizes=[1, 1, 1, length], strides=[0, 0, 0, 1],
            transfer_len=length, issue_token=token, packet=None if pkt is None else (0, pkt),
        )
        return task, token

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

    if phase == 0:
        emit(leg("send_x", x_arg.op, 0, D, pkt=_ShimPkt.to_rms))
        emit(leg("send_rms", rms_arg.op, 0, 2 * D, pkt=_ShimPkt.to_rms))
        recv_in, _ = leg("recv_gdn_in", gdn_io_arg.op, 0, g.in_proj_dim)
        dma_start_task(recv_in)
        move_weights(weights["in_proj"])
        flush(force=True)
        dma_await_task(recv_in)
        dma_free_task(recv_in)
    else:
        recv_y, _ = leg("recv_y", x_arg.op, 0, D)
        dma_start_task(recv_y)
        out_w = weights["out_proj"]
        offset, _, dout, din = out_w
        bpr = din // q4nx.K_TILE
        stripe = bpr * W_BLOCK
        cores = len(PROJ_COLS) * 4
        for rnd in range(dout // q4nx.M_TILE // cores):
            emit(leg("send_gdn_out", gdn_io_arg.op, 0, g.gate_dim, token=False, pkt=_X_FROM_ATTN))
            legs = []
            for ci, col in enumerate(PROJ_COLS):
                for half in (0, 1):
                    off = offset + (rnd * cores + ci * 4 + 2 * half) * stripe
                    legs.append(leg(f"proj_w{half}_{col}", proj_arg.op, off, 2 * stripe))
            emit(*legs)
        for name in ("up_gate", "down"):
            move_weights(weights[name])
        flush(force=True)
        dma_await_task(recv_y)
        dma_free_task(recv_y)


def qwen3_gdn_layer(dev, g: Qwen3GdnGeometry, phase: int = 0, *, kernels=None):
    if kernels is None:
        kernels = qwen3_gdn_kernels(g)
    D, I = g.model_dim, g.intermediate_size
    sizes = arg_sizes(g)
    rt = Runtime(
        partial(_sequence, g, phase),
        [
            np.ndarray[(sizes["x"],), _BF16],
            np.ndarray[(sizes["proj"],), _BF16],
            np.ndarray[(sizes["rms"],), _BF16],
            np.ndarray[(sizes["gdn_io"],), _BF16],
            np.int32,
            np.int32,
        ],
    )
    workers = []
    grid = {(c, r): Tile(c, r, tile_type=dev.get_tile_type(c, r)) for r in range(dev.rows) for c in range(dev.cols)}
    t = {stage: grid[at] for stage, at in GDN_PLACEMENT.items()}

    class Ctx(_Ctx):
        def entry(self, name, symbol):
            return getattr(self.kernels[name], symbol, self.kernels[name])
    ctx = Ctx(rt, workers, g, {"rms": PHASE_RTP_ADDR, "proj": PHASE_RTP_ADDR}, kernels)

    # 1. RMS + Residual
    rms_t = t["rms"]
    rms_k = ctx.entry("rms_residual", "qwen3_gdn_rms")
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

    # 2. GLU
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

    # 3. 16 Proj cores + memtiles
    proj_k = ctx.entry("proj_main", "qwen3_gdn_proj")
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

    # 4. Routing
    x_shim, gdn_shim, proj_x = t["x_shim"], t["gdn_shim"], t["proj_x"]
    _connect(rt, x_shim, 0, rms_t, 0, pkt_id=_ShimPkt.to_rms, shim_symbol="send_x")
    _connect(rt, x_shim, 1, rms_t, 1, pkt_id=_ShimPkt.to_rms, shim_symbol="send_rms")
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

    _connect(rt, proj_x, 5, glu_t, 0, pkt_id=_ProjPkt.to_glu)
    _connect(rt, proj_x, 5, rms_t, 0, pkt_id=_ProjPkt.to_rms)
    _connect(rt, proj_x, 5, gdn_shim, 0, pkt_id=_ProjPkt.to_rope, shim_symbol="recv_gdn_in")
    _connect(rt, gdn_shim, 0, proj_x, 3, pkt_id=_X_FROM_ATTN, shim_symbol="send_gdn_out")
    _connect(rt, glu_t, 0, proj_x, 3, pkt_id=_X_FROM_GLU)

    return Program(dev, rt, workers=workers).resolve_program()
