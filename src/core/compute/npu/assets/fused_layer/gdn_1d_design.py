from functools import partial
import pathlib
import numpy as np

from aie.dialects.aie import DMAChannelDir
from aie.dialects.aiex import (
    dma_await_task,
    dma_free_task,
    dma_start_task,
    shim_dma_single_bd_task,
)
from aie.extras.dialects.arith import constant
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
    TaskGroup,
    TileDma,
    Worker,
)
from aie.iron.device import Tile
from aie.iron.kernel import ExternalFunction
from aie.iron.kernels._common import _include_dirs, _portable_flags
from iron.operators.flm import q4nx
from iron.operators.flm.layer.design import (
    W_BLOCK,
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
from gdn_design import (
    GDN_PLACEMENT,
    GLU_LOCKS,
    PHASE_RTP_ADDR,
    PROJ_LOCKS,
    RMS_LOCKS,
    Qwen3GdnGeometry,
    qwen3_gdn_kernels,
    weight_layout,
)


def gdn_1d_arg_sizes(g: Qwen3GdnGeometry, n_vh: int) -> dict[str, int]:
    w = weight_layout(g)
    last_off, last_bytes, _, _ = w["down"]
    n_conv = (g.gate_dim + 4096) // 1024
    n_gate = g.gate_dim // 1024
    gdn_io = (n_conv + n_gate + 1) * 1024
    gdn_state = (n_conv * 7 + 1) * 1024 + n_vh * 4 * 128 * 32
    return {
        "x": g.model_dim,
        "proj": (last_off + last_bytes) // 2,
        "rms": 2 * g.model_dim,
        "gdn_io": gdn_io,
        "gdn_state": gdn_state,
    }


def qwen3_gdn_mid_kernels(g: Qwen3GdnGeometry, n_vh: int) -> dict[str, ExternalFunction]:
    kdir = pathlib.Path(__file__).resolve().parent / "kernels"
    site_kdir = pathlib.Path.home().joinpath("venv-npu/lib/python3.12/site-packages/aie_kernels")
    rt_aie2p = __import__("os").path.expanduser("~/venv-npu/lib/python3.12/site-packages/fastflow_sdk_compiler/aie_runtime_lib/AIE2P")
    inc = [str(kdir), str(site_kdir), str(site_kdir / "common"), str(site_kdir / "activation"), rt_aie2p] + list(_include_dirs())
    flags = g.flags() + list(_portable_flags())
    src = str(kdir / "qwen3_gdn_mid.cc")
    qkv_dim = g.gate_dim + 4096

    conv_fn = ExternalFunction(
        "qwen3_gdn_conv1d_1024",
        source_file=src,
        arg_types=[
            np.ndarray[(1024,), _BF16],
            np.ndarray[(4096,), _BF16],
            np.ndarray[(4096,), _BF16],
            np.ndarray[(1024,), _BF16],
            np.ndarray[(3072,), _BF16],
        ],
        include_dirs=inc,
        compile_flags=flags,
    )
    copy_fn = conv_fn.object_file.bind("qwen3_gdn_copy_1024", [np.ndarray[(1024,), _BF16], np.ndarray[(1024,), _BF16]])
    copy_off4 = conv_fn.object_file.bind("qwen3_gdn_copy_off", [np.ndarray[(1024,), _BF16], np.ndarray[(4096,), _BF16], np.int32])
    copy_off_qkv = conv_fn.object_file.bind("qwen3_gdn_copy_off8", [np.ndarray[(1024,), _BF16], np.ndarray[(qkv_dim,), _BF16], np.int32])
    copy_off_z = copy_off4 if g.gate_dim == 4096 else conv_fn.object_file.bind("qwen3_gdn_copy_off_z", [np.ndarray[(1024,), _BF16], np.ndarray[(g.gate_dim,), _BF16], np.int32])
    prep_fn = conv_fn.object_file.bind(
        "qwen3_gdn_prep_head",
        [
            np.ndarray[(qkv_dim,), _BF16],
            np.ndarray[(1024,), _BF16],
            np.ndarray[(1024,), _BF16],
            np.ndarray[(n_vh,), np.dtype[np.float32]],
            np.ndarray[(n_vh,), np.dtype[np.float32]],
            np.int32,
            np.int32,
            np.int32,
            np.ndarray[(400,), _BF16],
        ],
    )
    rec_fn = conv_fn.object_file.bind(
        "qwen3_gdn_rec4_step_bf16",
        [
            np.ndarray[(400,), _BF16],
            np.ndarray[(128 * 32,), _BF16],
            np.ndarray[(128 * 32,), _BF16],
            np.ndarray[(32,), _BF16],
            np.int32,
        ],
    )
    gn_fn = conv_fn.object_file.bind(
        "qwen3_gdn_gated_norm_128",
        [
            np.ndarray[(128,), _BF16],
            np.ndarray[(g.gate_dim,), _BF16],
            np.ndarray[(1024,), _BF16],
            np.int32,
            np.int32,
            np.ndarray[(1024,), _BF16],
            np.int32,
        ],
    )
    return {
        "conv": conv_fn,
        "copy": copy_fn,
        "copy_off4": copy_off4,
        "copy_off_qkv": copy_off_qkv,
        "copy_off_z": copy_off_z,
        "prep": prep_fn,
        "rec": rec_fn,
        "gn": gn_fn,
    }


def _sequence_1d(g: Qwen3GdnGeometry, n_vh: int, x_arg, proj_arg, rms_arg, gdn_io_arg, gdn_state_arg, context_len, max_l, ih, cwh, coh, goh, *shs):
    D = g.model_dim
    weights = weight_layout(g)
    n_conv = (g.gate_dim + 4096) // 1024
    n_gate = g.gate_dim // 1024
    off_params = n_conv * 7 * 1024
    off_S = (n_conv * 7 + 1) * 1024
    sih, soh = shs[:2], shs[2:4]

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

    # 1. Phase 0: RMSNorm + in_proj -> gdn_io_arg
    emit(leg("send_x", x_arg.op, 0, D, pkt=_ShimPkt.to_rms))
    emit(leg("send_rms", rms_arg.op, 0, 2 * D, pkt=_ShimPkt.to_rms))
    recv_in, _ = leg("recv_gdn_in", gdn_io_arg.op, 0, g.in_proj_dim)
    dma_start_task(recv_in)
    move_weights(weights["in_proj"])
    flush(force=True)
    dma_await_task(recv_in)
    dma_free_task(recv_in)

    # 2. GDN Mid: conv1d + prep + rec4 + gated_norm (all in-place on gdn_state_arg & gdn_io_arg)
    # Every MM2S fill must also wait=True so shim DMA BDs are fully retired
    # before Phase 1 starts and before the next layer re-programs BDs 0..3
    # (without MM2S waits, back-to-back L0/L1/L2 calls deadlock at L2 with ert state 8).
    tg = TaskGroup()
    io_len = (n_conv + n_gate + 1) * 1024
    ih.fill(gdn_io_arg, tap=TensorAccessPattern([io_len], 0, [1, 1, 1, io_len], [0, 0, 0, 1]), wait=True, group=tg)
    # Stream interleaved [n_conv, 7, 1024] + 1024 params in 1 BD; drain cs_out back into cs slots via 2D TAP in 1 BD
    cwh.fill(gdn_state_arg, tap=TensorAccessPattern([off_S + n_vh * 4 * 128 * 32], 0, [1, 1, 1, n_conv * 7 * 1024 + 1024], [0, 0, 0, 1]), wait=True, group=tg)
    coh.drain(gdn_state_arg, tap=TensorAccessPattern([off_S + n_vh * 4 * 128 * 32], 4 * 1024, [1, n_conv, 1, 3072], [0, 7 * 1024, 0, 1]), wait=True, group=tg)
    goh.drain(gdn_io_arg, tap=TensorAccessPattern([io_len], 0, [1, 1, 1, g.gate_dim], [0, 0, 0, 1]), wait=True, group=tg)
    for pr in range(2):
        sih[pr].fill(
            gdn_state_arg,
            tap=TensorAccessPattern([off_S + n_vh * 4 * 128 * 32], off_S + pr * 2 * 128 * 32, [1, n_vh, 1, 2 * 128 * 32], [0, 4 * 128 * 32, 0, 1]),
            wait=True, group=tg,
        )
        soh[pr].drain(
            gdn_state_arg,
            tap=TensorAccessPattern([off_S + n_vh * 4 * 128 * 32], off_S + pr * 2 * 128 * 32, [1, n_vh, 1, 2 * 128 * 32], [0, 4 * 128 * 32, 0, 1]),
            wait=True, group=tg,
        )
    tg.finish()

    # 3. Phase 1: out_proj + residual + RMSNorm + MLP + residual -> x_arg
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


def qwen3_gdn_1d_layer(dev, g: Qwen3GdnGeometry, n_kh: int, n_vh: int, *, kernels=None, mid_kernels=None):
    if kernels is None:
        kernels = qwen3_gdn_kernels(g)
    if mid_kernels is None:
        mid_kernels = qwen3_gdn_mid_kernels(g, n_vh)
    D, I = g.model_dim, g.intermediate_size
    sizes = gdn_1d_arg_sizes(g, n_vh)
    n_conv = (g.gate_dim + 4096) // 1024
    n_gate = g.gate_dim // 1024
    qkv_dim = g.gate_dim + 4096
    nkh_shift = 0 if n_kh == n_vh else 1

    workers = []
    grid = {(c, r): Tile(c, r, tile_type=dev.get_tile_type(c, r)) for r in range(dev.rows) for c in range(dev.cols)}
    t = {stage: grid[at] for stage, at in GDN_PLACEMENT.items()}

    # ObjectFifos for GDN mid-step (placed on cols 2, 3, 4, 5)
    t1k = np.ndarray[(1024,), _BF16]
    t3k = np.ndarray[(3072,), _BF16]
    t4k = np.ndarray[(4096,), _BF16]
    t400 = np.ndarray[(400,), _BF16]
    s_ty = np.ndarray[(128 * 32,), _BF16]
    s2_ty = np.ndarray[(2 * 128 * 32,), _BF16]
    o_ty = np.ndarray[(32,), _BF16]
    o4_ty = np.ndarray[(128,), _BF16]

    of_io = ObjectFifo(t1k, depth=2, name="io_in")
    of_cso = ObjectFifo(t3k, depth=2, name="cs_out")
    of_csw = ObjectFifo(t1k, depth=2, name="csw_in")
    of_c2p = ObjectFifo(t1k, depth=2, name="c2p")
    of_tok = ObjectFifo(t400, depth=2, name="tok")
    of_tok_bc = of_tok.cons(depth=2).forward(tile=Tile(4, 1), depth=2, name="tok_bc")

    of_sin = [ObjectFifo(s2_ty, depth=2, name=f"sin_{pr}") for pr in range(2)]
    of_sin_sub = [None] * 4
    for pr in range(2):
        subs = of_sin[pr].cons(depth=2).split([0, 128 * 32], tile=Tile(4, 1), depths=[2, 2], obj_types=[s_ty, s_ty], names=[f"sin_s_{pr*2}", f"sin_s_{pr*2+1}"])
        of_sin_sub[pr * 2], of_sin_sub[pr * 2 + 1] = subs[0], subs[1]

    of_sout = [ObjectFifo(s2_ty, depth=2, name=f"sout_{pr}") for pr in range(2)]
    of_sout_sub = [None] * 4
    for pr in range(2):
        subs = of_sout[pr].prod().join([0, 128 * 32], tile=Tile(5, 1), depths=[2, 2], obj_types=[s_ty, s_ty], names=[f"sout_j_{pr*2}", f"sout_j_{pr*2+1}"])
        of_sout_sub[pr * 2], of_sout_sub[pr * 2 + 1] = subs[0], subs[1]

    of_o_all = ObjectFifo(o4_ty, depth=2, name="o_all")
    of_o_subs = of_o_all.prod().join([0, 32, 64, 96], tile=Tile(3, 1), depths=[2, 2, 2, 2], obj_types=[o_ty] * 4, names=[f"o_j_{r}" for r in range(4)])
    of_gout = ObjectFifo(t1k, depth=2, name="gout")

    io_h = of_io.prod(tile=Tile(5, 0))
    csw_h = of_csw.prod(tile=Tile(5, 0))
    cso_h = of_cso.cons(tile=Tile(5, 0))
    gout_h = of_gout.cons(tile=Tile(5, 0))
    sin_hs = [of_sin[pr].prod(tile=Tile(4, 0)) for pr in range(2)]
    sout_hs = [of_sout[pr].cons(tile=Tile(4, 0)) for pr in range(2)]

    rt = Runtime(
        partial(_sequence_1d, g, n_vh),
        [
            np.ndarray[(sizes["x"],), _BF16],
            np.ndarray[(sizes["proj"],), _BF16],
            np.ndarray[(sizes["rms"],), _BF16],
            np.ndarray[(sizes["gdn_io"],), _BF16],
            np.ndarray[(sizes["gdn_state"],), _BF16],
            np.int32,
            np.int32,
            io_h, csw_h, cso_h, gout_h, *sin_hs, *sout_hs,
        ],
    )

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

    # 4. Routing for Phase 0 & 1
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

    # 5. GDN mid-step workers
    cw_tmp = Buffer(t4k, name="cw_tmp", tile=Tile(2, 2))
    cs_tmp = Buffer(t4k, name="cs_tmp", tile=Tile(2, 2))
    qkv_l1 = Buffer(np.ndarray[(qkv_dim,), _BF16], name="qkv_l1", tile=Tile(2, 3))
    z_l1 = Buffer(np.ndarray[(g.gate_dim,), _BF16], name="z_l1", tile=Tile(2, 3))
    ab_l1 = Buffer(t1k, name="ab_l1", tile=Tile(2, 3))
    par_l1 = Buffer(t1k, name="par_l1", tile=Tile(2, 3))
    dec_l1 = Buffer(np.ndarray[(n_vh,), np.dtype[np.float32]], name="dec_l1", tile=Tile(2, 3))
    bet_l1 = Buffer(np.ndarray[(n_vh,), np.dtype[np.float32]], name="bet_l1", tile=Tile(2, 3))

    def conv_body(oio, ocsw, ocso, oc2p, cwt, cst, fn_conv, fn_cp, fn_cpo4):
        for _ in range(n_conv):
            for k in range(4):
                w = ocsw.acquire(1); fn_cpo4(w, cwt, k * 1024); ocsw.release(1)
            for k in range(3):
                w = ocsw.acquire(1); fn_cpo4(w, cst, k * 1024); ocsw.release(1)
            x = oio.acquire(1); co = ocso.acquire(1); yo = oc2p.acquire(1)
            fn_conv(x, cst, cwt, yo, co)
            oio.release(1); ocso.release(1); oc2p.release(1)
        for _ in range(n_gate + 1):
            x = oio.acquire(1); yo = oc2p.acquire(1)
            fn_cp(x, yo)
            oio.release(1); oc2p.release(1)
        w = ocsw.acquire(1); yo = oc2p.acquire(1)
        fn_cp(w, yo)
        ocsw.release(1); oc2p.release(1)

    def prep_norm_body(oc2p, otok, oo, ogout, ql1, zl1, abl1, pl1, dl1, bl1, fn_cp, fn_cpoq, fn_cpoz, fn_prep, fn_gn):
        for ch in range(n_conv):
            inp = oc2p.acquire(1); fn_cpoq(inp, ql1, ch * 1024); oc2p.release(1)
        for ch in range(n_gate):
            inp = oc2p.acquire(1); fn_cpoz(inp, zl1, ch * 1024); oc2p.release(1)
        inp = oc2p.acquire(1); fn_cp(inp, abl1); oc2p.release(1)
        inp = oc2p.acquire(1); fn_cp(inp, pl1); oc2p.release(1)

        for h in range(min(2, n_vh)):
            t_buf = otok.acquire(1)
            fn_prep(ql1, abl1, pl1, dl1, bl1, h, h >> nkh_shift, n_vh, t_buf)
            otok.release(1)

        for ch in range(n_gate):
            go = ogout.acquire(1)
            for hh in range(8):
                h = ch * 8 + hh
                o = oo.acquire(1)
                fn_gn(o, zl1, pl1, h, n_vh * 4, go, hh * 128)
                oo.release(1)
                if h + 2 < n_vh:
                    t_buf = otok.acquire(1)
                    fn_prep(ql1, abl1, pl1, dl1, bl1, h + 2, (h + 2) >> nkh_shift, n_vh, t_buf)
                    otok.release(1)
            ogout.release(1)

    def rec_body(ot, osi, oso, oo, r_idx, fn):
        for _ in range(n_vh):
            t_buf = ot.acquire(1); si = osi.acquire(1); so = oso.acquire(1); o = oo.acquire(1)
            fn(t_buf, si, so, o, r_idx)
            ot.release(1); osi.release(1); oso.release(1); oo.release(1)

    workers.append(Worker(
        conv_body,
        fn_args=[of_io.cons(), of_csw.cons(), of_cso.prod(), of_c2p.prod(), cw_tmp, cs_tmp, mid_kernels["conv"], mid_kernels["copy"], mid_kernels["copy_off4"]],
        tile=Tile(2, 2), stack_size=2048,
    ))
    workers.append(Worker(
        prep_norm_body,
        fn_args=[of_c2p.cons(), of_tok.prod(), of_o_all.cons(), of_gout.prod(), qkv_l1, z_l1, ab_l1, par_l1, dec_l1, bet_l1, mid_kernels["copy"], mid_kernels["copy_off_qkv"], mid_kernels["copy_off_z"], mid_kernels["prep"], mid_kernels["gn"]],
        tile=Tile(2, 3), stack_size=4096,
    ))
    for r in range(4):
        workers.append(Worker(
            rec_body,
            fn_args=[of_tok_bc.cons(), of_sin_sub[r].cons(), of_sout_sub[r].prod(), of_o_subs[r].prod(), r, mid_kernels["rec"]],
            tile=Tile(4, 2 + r), stack_size=2048,
        ))

    return Program(dev, rt, workers=workers).resolve_program()
