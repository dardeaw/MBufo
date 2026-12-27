#!/usr/bin/env python3
"""Convert Fermion's neutrino-2-server.weights to MBufo inkling2 GGUF.

Adapted from danslo/neutrino2-vulkan's converter (MIT, Copyright (c) 2026
Daniel Oliveira; see LICENSE-neutrino2-vulkan next to this file) with the
tensor names, metadata keys and loop-query layout rewritten for MBufo's
existing `inkling2` model (src/models/inkling), which is the pre-mainline
(unsloth) layout: block_count counts layer visits, loop tensors are
`loop_{attn,k,v,mlp}_{down,gain,forget}`, and the cross-pass message
queries are the two global tensors loop_res_query / loop_kv_res_query.

  --mode dense   unpack everything into standard ggml types. Loads in
                 unmodified MBufo. Large: this is the correctness check.
  --mode packed  keep the trellis-coded expert bits (tb_* tensors, needs
                 MBufo's core trellis kernel), attention/output unpacked
                 to Q8_0 so they ride the existing dense paths.
  --verify       compare this file's decoders with Fermion's own on a sample of every tensor kind.

Needs the fermion-research wheel for this Python version, unpacked and on
PYTHONPATH. It supplies the tokenizer, the chat template and the constants
of the format: rotation factors, codebook expansion and quantizer centroids.

The output is a derivative of Fermion's weights and stays under the
Fermion Community License 1.1. Powered by Neutrino, Fermion Research.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

N_LAYER, N_EMBD, N_FF, N_EXPERT = 24, 2304, 1152, 128
LOOP_START, LOOP_END = 6, 18
GLOBAL_LAYERS = (5, 11, 17, 23)
TILE, STEPS = 576, 144            # weights and trellis steps per tile: 4 weights per step
CODEBOOK_SCALE = 36.0             # codebook entries are integers / 36
HEADER_BYTES = 272736
MODELS = Path(os.environ.get("FERMION_MODEL_DIR") or Path.home() / ".fermion" / "models")

# ---------------------------------------------------------------- container


class Weights:
    """FERMV510: magic, u32 length, sha256 and zlib of a JSON manifest, then the tensors back to back."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.mm = np.memmap(self.path, np.uint8, "r")
        head = self.mm[:HEADER_BYTES].tobytes()
        if head[:8] != b"FERMV510":
            raise SystemExit(f"{path}: not a Neutrino-2 server weight file (magic {head[:8]!r})")
        n = struct.unpack("<I", head[8:12])[0]
        comp = head[44:44 + n]
        if hashlib.sha256(comp).digest() != head[12:44]:
            raise SystemExit(f"{path}: manifest checksum mismatch, the file is damaged")
        man = json.loads(zlib.decompress(comp))
        if man["format"] != "fermion_v51_wire_v1" or man["header_bytes"] != HEADER_BYTES:
            raise SystemExit(f"{path}: unsupported format {man['format']}")
        self.entries, pos = {}, HEADER_BYTES
        for meta, size, _sha in man["entries"]:
            self.entries[meta[0], meta[1]] = (pos, size, meta)
            pos += size
        if pos != man["total_bytes"] or pos != self.path.stat().st_size:
            raise SystemExit(f"{path}: size {self.path.stat().st_size} does not match the manifest ({pos})")

    def raw(self, scope, name):
        pos, size, meta = self.entries[scope, name]
        return self.mm[pos:pos + size], meta

    def arr(self, scope, name):
        b, meta = self.raw(scope, name)
        return meta[4] if meta[2] == "const" else np.frombuffer(b.tobytes(), meta[3]).reshape(meta[4])


class DraftWeights:
    """The draft head, FERMSPC1: magic, u32 length, sha256 and zlib of a JSON manifest, then the tensors back to back."""

    def __init__(self, path: Path):
        buf = Path(path).read_bytes()
        if buf[:8] != b"FERMSPC1":
            raise SystemExit(f"{path}: not a Neutrino-2 server draft head (magic {buf[:8]!r})")
        n = struct.unpack("<I", buf[8:12])[0]
        comp = buf[44:44 + n]
        if hashlib.sha256(comp).digest() != buf[12:44]:
            raise SystemExit(f"{path}: manifest checksum mismatch, the file is damaged")
        man = json.loads(zlib.decompress(comp))
        self.config, self.entries, pos = man["config"], {}, 44 + n
        if man["format"] != "fermion_fspec_v1" or self.config["arch"] != "eagle3_v2_nf4_g128_v2":
            raise SystemExit(f"{path}: unsupported draft head {man['format']} {self.config['arch']}")
        for e in man["entries"]:
            raw = buf[pos:pos + e["size"]]
            if hashlib.sha256(raw).hexdigest() != e["sha256"]:
                raise SystemExit(f"{path}: checksum mismatch in {e['name']}, the file is damaged")
            self.entries[e["name"]] = (raw, e["meta"])
            pos += e["size"]
        if pos != len(buf):
            raise SystemExit(f"{path}: {len(buf) - pos} bytes left over")

    def __getitem__(self, name) -> np.ndarray:
        raw, m = self.entries[name]
        if m["scheme"] == "fp32":
            return np.frombuffer(raw, "<f4").reshape(m["shape"])
        if m["scheme"] == "bf16":
            return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32).reshape(m["shape"])
        if m["scheme"] != "nf4_g128":
            raise ValueError(f"{name}: unknown scheme {m['scheme']}")
        # 4-bit codes, the first one in the low bits, then a f16 scale for each group of 128 columns
        q = np.frombuffer(raw[:m["q_len"]], np.uint8)
        sc = np.frombuffer(raw[m["q_len"]:], "<f2").astype(np.float32).reshape(m["sc_shape"])
        x = NF4[np.stack([q & 15, q >> 4], axis=1)].reshape(m["shape"])
        return x * np.repeat(sc, m["gsize"], axis=1)


# ---------------------------------------------------------------- decoding

# 4-bit centroids of the draft head: quantiles of the normal distribution
NF4 = np.array([0.12839500606060028, 0.38804829120635986, 0.6567590832710266, 0.9423404932022095,
                1.2562311887741089, 1.6180464029312134, 2.069017171859741, 2.7325894832611084], np.float32)
NF4 = np.concatenate([-NF4[::-1], NF4])

_VENDOR = None


def vendor():
    global _VENDOR
    if _VENDOR is None:
        try:
            import torch
            from fermion._neutrino2._gpu import _codec
        except ImportError as exc:
            raise SystemExit(f"cannot import the fermion-research wheel ({exc}); run this inside `nix develop`")
        torch.set_num_threads(1)
        _VENDOR = _codec
    return _VENDOR


def codebook(w: Weights, name="exp_lut_i8") -> np.ndarray:
    """[65536, 4] float32: the four weights selected by each 16-bit trellis state."""
    return vendor().expand_hyb_l16_table(w.arr("lut", name).copy()).numpy()


def trellis_states(tiles: np.ndarray, rate: int) -> np.ndarray:
    """[n, 18*rate] bytes to [n, 144] states. A tile is a circular MSB-first bit string; the state of step t
    is the 16 bits ending at bit (t+1)*rate."""
    nbits = STEPS * rate
    off = (np.arange(STEPS) * rate + rate - 16) % nbits
    b, sh = off >> 3, off & 7
    nb = tiles.shape[1]
    x = (tiles[:, b].astype(np.uint32) << 16) | (tiles[:, (b + 1) % nb].astype(np.uint32) << 8) | tiles[:, (b + 2) % nb]
    return (x >> (8 - sh).astype(np.uint32)) & 0xFFFF


def unpack_bits(buf: np.ndarray, count: int, bits: int) -> np.ndarray:
    """Little-endian bit-packed codes."""
    x = np.unpackbits(buf, bitorder="little", count=count * bits).reshape(-1, bits)
    return (x << np.arange(bits, dtype=np.uint8)).sum(1, dtype=np.uint8)


_ROT = {}


def rot_factors(layer: int, name: str, n: int):
    """R = diag(signs) @ kron(Q.T, H), with H the normalized Sylvester-Hadamard matrix."""
    key = (layer, name, n)
    if key not in _ROT:
        c = vendor()
        spec = c.rot_spec_for(layer, name, n)
        if spec is None:
            raise ValueError(f"no rotation for {key}")
        size, seed = spec
        _ROT[key] = tuple(t.float().numpy() for t in (
            c.r3_signs(layer, seed, n, "cpu"), c.rot_ortho_q(layer, seed, n // size, "cpu"), c.sylvester(size, "cpu")))
    return _ROT[key]


def unrotate(x: np.ndarray, layer: int, name: str) -> np.ndarray:
    """x @ R.T, for the rows of x."""
    s, q, h = rot_factors(layer, name, x.shape[1])
    y = np.einsum("nib,ij->njb", x.reshape(len(x), len(q), len(h)), q, optimize=True)
    return (y @ h).reshape(x.shape) * s


def expert_tiles(w: Weights, layer: int, side: str, e: int):
    rates = w.arr(f"L{layer:02d}", f"{side}::rates")
    rate = int(rates[e])
    k = int((rates[:e] == rate).sum())      # experts of one rate are stored together, in expert order
    n = N_EMBD * (N_EMBD if side == "gu" else N_FF) // TILE
    pos, _, _ = w.entries[f"L{layer:02d}", f"{side}::p_r{rate}"]
    size = n * 18 * rate
    return rate, np.asarray(w.mm[pos + k * size:pos + (k + 1) * size]).reshape(n, 18 * rate)


def tile_words(rate: int) -> int:
    return (STEPS * rate + 31) // 32


def pack_tiles(tiles: np.ndarray, rate: int, rows: int = N_EMBD) -> np.ndarray:
    """The tiles of an expert as big-endian bit strings in native u32 words, see ggml_mul_mat_id_tb in the patch.

    A tile of an odd rate ends in half a word: it gets its own last 16 bits in front, which fills the word and makes
    the wrap-around of the first steps explicit. The words of 32 rows are interleaved, for contiguous reads on the GPU."""
    if rate & 1:
        tiles = np.concatenate([tiles[:, -2:], tiles], axis=1)
    words = np.ascontiguousarray(tiles).view(">u4").astype("<u4").view(np.int32)
    words = words.reshape(rows // 32, 32, -1, tile_words(rate)) # row block, row, tile of the row, word
    return np.ascontiguousarray(words.transpose(0, 2, 3, 1)).ravel()


def decode_packed(w: Weights, layer: int, side: str, e: int) -> np.ndarray:
    """An expert in rotated space from the packed layout, decoded like the shader does. Only for --verify."""
    rate, tiles = expert_tiles(w, layer, side, e)
    n = tile_words(rate)
    v = pack_tiles(tiles, rate).view(np.uint32).reshape(N_EMBD // 32, -1, n, 32).transpose(0, 3, 1, 2).reshape(-1, n)
    x = decode_words(v, rate, w.arr("lut", "exp_lut_i8"))
    return x.reshape(N_EMBD, -1) * w.arr(f"L{layer:02d}", f"{side}::alpha")[e].astype(np.float32)[:, None]


def decode_words(v: np.ndarray, rate: int, lut: np.ndarray) -> np.ndarray:
    """[n, tile_words(rate)] words to [n, 144, 4] weights."""
    v = v.astype(np.uint64)
    end = (np.arange(STEPS) + 1) * rate + 16 * (rate & 1)
    k = (end - 1) // 32                 # word k - 1 wraps around for k = 0
    m = (((v[:, k - 1] << np.uint64(32)) | v[:, k]) >> (32 * (k + 1) - end).astype(np.uint64)).astype(np.uint32) & 0xFFFF
    m ^= m >> 8
    m = m * 0x88B5 & 0xFFFF
    m ^= m >> 7
    m = m * 0xDB2D & 0xFFFF
    m ^= m >> 9
    x = lut[m & 1023].astype(np.float32)
    x = np.take_along_axis(x, ((np.arange(4) + (m >> 14)[..., None]) & 3).astype(np.int64), 2)
    return np.where(m[..., None] >> (10 + np.arange(4)) & 1, -x, x) / np.float32(CODEBOOK_SCALE)


def decode_expert(w: Weights, layer: int, side: str, e: int, book: np.ndarray, rotated=False) -> np.ndarray:
    rate, tiles = expert_tiles(w, layer, side, e)
    alpha = w.arr(f"L{layer:02d}", f"{side}::alpha")[e].astype(np.float32)
    x = book[trellis_states(tiles, rate)].reshape(N_EMBD, -1) * alpha[:, None]
    return x if rotated else unrotate(x, layer, side)


def decode_attn(w: Weights, layer: int, name: str) -> np.ndarray:
    scope = f"L{layer}.{name}"
    rows, cols = w.arr(scope, "shape")
    bits, group = int(w.arr(scope, "bits")), int(w.arr(scope, "gsize"))
    q = unpack_bits(w.arr(scope, "q"), rows * cols, bits).reshape(rows, cols)
    x = vendor().NF_CENTROIDS_NP[bits][q] * np.repeat(w.arr(scope, "sc").astype(np.float32), group, axis=1)
    x = unrotate(x.astype(np.float32), layer, name)
    if (scope, "eora_A") in w.entries:      # low-rank correction, outside the rotation
        x += w.arr(scope, "eora_A").astype(np.float32) @ w.arr(scope, "eora_B").astype(np.float32)
    return x


# The normal-float centroids become int8: factors that round them best, at most 0.3% of the peak off
NF_FACTOR = {3: 40.921, 4: 44.544, 5: 36.128}


def nf_table() -> np.ndarray:
    """[1347] int32: two int8 centroids for each pair of codes, for 3, 4 and 5 bits, then 1/factor of each as float32."""
    parts = []
    for bits, factor in NF_FACTOR.items():
        c = np.rint(np.asarray(vendor().NF_CENTROIDS_NP[bits], np.float64) * factor).astype(np.int8).view(np.uint8).astype(np.int32)
        parts.append((c[None, :] | c[:, None] << 8).ravel())    # the first code of a pair is in the low bits
    return np.concatenate(parts + [(1 / np.array(list(NF_FACTOR.values()), np.float32)).view(np.int32)]).astype(np.int32)


def pack_nf(q: np.ndarray, sc: np.ndarray, rows: int, cols: int, bits: int) -> np.ndarray:
    """[rows/32, cols/group, 16 + group*bits] int32, see ggml_inkling2_nf in the patch: for 32 rows and a group of
    columns the f16 scales, then the codes. 32 codes fill `bits` words, and the words of the 32 rows are interleaved."""
    groups = sc.shape[1]
    x = np.frombuffer(q.tobytes(), "<u4").reshape(rows // 32, 32, groups, -1).transpose(0, 2, 3, 1).reshape(rows // 32, groups, -1)
    s = np.ascontiguousarray(sc.astype("<f2").reshape(rows // 32, 32, groups).transpose(0, 2, 1)).view("<u4")
    return np.concatenate([s, x], axis=2).astype("<u4").view(np.int32)


def unpack_nf(x: np.ndarray, table: np.ndarray, bits: int) -> np.ndarray:
    """The matrix in rotated space from the layout of pack_nf, decoded like the shader does. Only for --verify."""
    blocks, groups, n = x.shape
    x = x.view(np.uint32)
    sc = np.ascontiguousarray(x[:, :, :16]).view("<f2").astype(np.float32)          # block, group, row
    w = x[:, :, 16:].reshape(blocks, groups, -1, bits, 32).astype(np.uint64)        # block, group, 32 codes, word, row
    pos = np.arange(16) * 2 * bits
    lo, hi = w[:, :, :, pos // 32], w[:, :, :, np.minimum(pos // 32 + 1, bits - 1)]
    code = ((hi << np.uint64(32) | lo) >> (pos % 32).astype(np.uint64)[:, None]) & np.uint64((1 << 2 * bits) - 1)
    pair = table[{3: 0, 4: 64, 5: 320}[bits] + code.astype(np.int64)]
    v = np.stack([pair & 255, pair >> 8], axis=4).astype(np.uint8).view(np.int8).astype(np.float32) # ..., pair, first or second, row
    v = v * sc[:, :, None, None, None, :] * table[1344 + bits - 3:1345 + bits - 3].view(np.float32)
    return v.reshape(blocks, -1, 32).transpose(0, 2, 1).reshape(blocks * 32, -1)


def attn_nf(w: Weights, layer: int, name: str) -> np.ndarray:
    scope = f"L{layer}.{name}"
    rows, cols = (int(x) for x in w.arr(scope, "shape"))
    return pack_nf(w.arr(scope, "q"), w.arr(scope, "sc"), rows, cols, int(w.arr(scope, "bits")))


def head_parts(w: Weights) -> dict:
    """The output table as stored, see decode_vocab: its rows are sorted by tier, `pos` has the row of each token."""
    buf, meta = w.raw("head", "vocab_v51")
    m, buf = meta[3], np.asarray(buf)
    cols, start, rate, n4, n3, n = m["C"], m["vb_start"], m["tail_r"], m["n_q4"], m["n_q3"], m["n_tail"]
    tier = unpack_bits(buf[:start // 4], start, 2)
    pos = start // 4

    def take(size):
        nonlocal pos
        pos += size
        return buf[pos - size:pos]

    out = {}
    for bits, rows in ((4, n4), (3, n3)):
        group = m[f"q{bits}_g"]
        q = take(rows * cols * bits // 8)
        sc = np.frombuffer(take(rows * (cols // group) * 2).tobytes(), "<f2").reshape(rows, -1)
        out[f"nf_q{bits}"] = pack_nf(q, sc, rows, cols, bits)
    out["nf_tail"] = pack_tiles(take(n * cols // TILE * 18 * rate).reshape(-1, 18 * rate), rate, n)
    out["nf_tail_index"] = np.array([0, rate], np.int32)
    out["nf_tail_scale"] = np.frombuffer(take(n * 2).tobytes(), "<f2").astype(np.float32) / np.float32(CODEBOOK_SCALE)
    out["nf_tail_codebook"] = np.ascontiguousarray(w.arr("lut", "vocab_lut_i8")).view("<i4").ravel()
    raw = np.frombuffer(take((m["NV"] - start) * cols * 2).tobytes(), "<u2").astype(np.uint32) << 16
    out["rest"] = raw.view(np.float32).reshape(-1, cols)
    order = np.concatenate([np.flatnonzero(tier == t) for t in (0, 1, 2)] + [np.arange(start, m["NV"])])
    if pos != len(buf) or len(order) != m["NV"]:
        raise ValueError("unexpected layout of the output table")
    out["nf_pos"] = np.argsort(order).astype(np.int32)
    return out


def decode_vocab(w: Weights, name: str, book: np.ndarray, limit: int | None = None) -> np.ndarray:
    """2-bit tier map, then 4-bit rows, 3-bit rows, trellis rows, and BF16 rows for the special tokens."""
    buf, meta = w.raw(name, "vocab_v51")
    m, buf = meta[3], np.asarray(buf)
    cols, start, rate = m["C"], m["vb_start"], m["tail_r"]
    tier = unpack_bits(buf[:start // 4], start, 2)
    out = np.empty((m["NV"], cols), np.float32)
    pos = start // 4

    def take(n):
        nonlocal pos
        pos += n
        return buf[pos - n:pos]

    for code, n, bits in ((0, m["n_q4"], 4), (1, m["n_q3"], 3)):
        group = m[f"q{bits}_g"]
        q = take(n * cols * bits // 8)
        sc = np.frombuffer(take(n * (cols // group) * 2).tobytes(), "<f2").astype(np.float32).reshape(n, -1)
        ids, cent = np.flatnonzero(tier == code), vendor().NF_CENTROIDS_NP[bits].astype(np.float32)
        for a in range(0, min(n, limit or n), 4096):
            b = min(a + 4096, n)
            c = unpack_bits(q[a * cols * bits // 8:b * cols * bits // 8], (b - a) * cols, bits).reshape(-1, cols)
            out[ids[a:b]] = unrotate(cent[c] * np.repeat(sc[a:b], group, axis=1), 0, name)
    n, per = m["n_tail"], cols // TILE
    tiles = take(n * per * 18 * rate).reshape(-1, 18 * rate)
    alpha = np.frombuffer(take(n * 2).tobytes(), "<f2").astype(np.float32)
    ids = np.flatnonzero(tier == 2)
    for a in range(0, min(n, limit or n), 4096):
        b = min(a + 4096, n)
        x = book[trellis_states(tiles[a * per:b * per], rate)].reshape(-1, cols) * alpha[a:b, None]
        out[ids[a:b]] = unrotate(x, 0, name)
    raw = np.frombuffer(take((m["NV"] - start) * cols * 2).tobytes(), "<u2").astype(np.uint32) << 16
    out[start:] = raw.view(np.float32).reshape(-1, cols)
    if pos != len(buf):
        raise ValueError(f"{name}: {len(buf) - pos} bytes left over")
    return out


def decode_side(w: Weights, name: str) -> np.ndarray:
    import torch
    raw, meta = w.raw("side", name)
    return vendor()._dequant_side_entry(raw.tobytes(), meta[3], torch.device("cpu")).float().numpy()


def side_q8(w: Weights, name: str) -> np.ndarray | None:
    """An 8-bit matrix as Q8_0 blocks, or None if it is stored otherwise. The file has a scale per 64 values and
    Q8_0 one per 32, so each scale is stored twice and nothing is lost."""
    raw, meta = w.raw("side", name)
    m = meta[3]
    if m["mode"] != "q8_g64":
        return None
    rows, cols = m["shape"]
    raw = np.asarray(raw)
    q = raw[:rows * cols].astype(np.int16) - 127
    if len(raw) != rows * cols + rows * cols // 64 * 2 or q.max() > 127:
        raise ValueError(f"{name}: unexpected 8-bit layout")
    sc = np.repeat(raw[rows * cols:].reshape(rows, cols // 64, 2), 2, axis=1)
    return np.concatenate([sc, q.astype(np.int8).view(np.uint8).reshape(rows, cols // 32, 32)], axis=2).reshape(rows, -1)


# ---------------------------------------------------------------- tensor names

ATTN = {
    "self_attn.q_proj.linear": "attn_q", "self_attn.k_proj.linear": "attn_k", "self_attn.v_proj.linear": "attn_v",
    "self_attn.o_proj.linear": "attn_output", "self_attn.o_proj.gate_proj": "attn_gate",
    "self_attn.relative_position_bias.linear": "attn_rel",
}
SIDE = {
    "input_layernorm.weight": "attn_norm", "q_input_layernorm.weight": "attn_q_inp_norm",
    "k_input_layernorm.weight": "attn_k_inp_norm", "v_input_layernorm.weight": "attn_v_inp_norm",
    "attention_input.query": "attn_res_query", "mlp_input.query": "ffn_res_query",
    "post_attention_layernorm.weight": "ffn_norm", "mlp.gate.weight": "ffn_gate_inp",
    "post_attention_convolution.conv1d.weight": "attn_post_conv", "post_mlp_convolution.conv1d.weight": "ffn_post_conv",
    "self_attn.q_proj.norm.scale": "attn_q_clip", "self_attn.sink_proj.weight": "attn_sink_proj",
    "self_attn.relative_position_bias.norm.scale": "attn_rel_clip", "self_attn.relative_position_bias.proj": "attn_rel_bias",
}
for _x in "kv":
    SIDE[f"self_attn.{_x}_proj.sconv.conv1d.weight"] = f"attn_{_x}_conv"
    SIDE[f"self_attn.{_x}_proj.sconv.static_weight"] = f"attn_{_x}_conv"
    SIDE[f"self_attn.{_x}_proj.sconv.weight_proj.weight"] = f"attn_{_x}_conv_proj"
# MBufo (unsloth) loop-controller names: q->attn, mlp->mlp, no "_ctrl_".
for _x, _y in (("q", "attn"), ("k", "k"), ("v", "v"), ("mlp", "mlp")):
    for _a, _b in (("down_proj", "down"), ("message_gate_proj", "gain"), ("forget_gate_proj", "forget")):
        SIDE[f"{_x}_message_gate.{_a}.weight"] = f"loop_{_y}_{_b}"


def side_tensor(w: Weights, name: str) -> tuple[str, np.ndarray]:
    x = decode_side(w, name)
    top = {"embed_tokens.embed_norm.weight": "token_embd_norm", "final_input.query": "output_res_query", "norm.weight": "output_norm"}
    if name in top:
        return top[name] + ".weight", x
    _, layer, rest = name.split(".", 2)
    if rest.endswith("conv1d.weight"):
        x = x[:, 0, :]
    elif rest.endswith("static_weight"):
        x = x[::-1].T
    elif rest == "self_attn.relative_position_bias.proj":
        x = x.T
    return f"blk.{layer}.{SIDE[rest]}.weight", np.ascontiguousarray(x)


# ---------------------------------------------------------------- output

_W = _BOOK = None


def _init(path):
    global _W, _BOOK
    os.environ["OMP_NUM_THREADS"] = "1"
    _W = Weights(path)
    _BOOK = codebook(_W)


def _dense_expert(job):
    import gguf
    layer, side, e, qtype = job
    return gguf.quants.quantize(decode_expert(_W, layer, side, e, _BOOK), gguf.GGMLQuantizationType[qtype])


def tokenizer_dir() -> Path:
    import fermion
    return Path(fermion.__file__).parent / "_neutrino2" / "tokenizer"


def add_metadata(g, args):
    a = g.arch
    g.add_type("model")
    g.add_name("Neutrino 2")
    g.add_string("general.basename", "Neutrino-2")
    g.add_string("general.license", "other")
    g.add_string("general.license.name", "Fermion Community License 1.1")
    g.add_string("general.license.link", "https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md")
    g.add_string("general.description", f"Converted from Fermion Research's neutrino-2-server.weights ({args.mode}). Powered by Neutrino, Fermion Research")
    # MBufo inkling2 (unsloth) metadata: block_count counts layer visits
    # (48 = 24 physical + 12 core layers x 2 repeat passes), loop keys are
    # loop.core_start/core_end + num_loops, matching InklingConfig::FromGguf.
    u32 = {
        "block_count": 48, "context_length": 131072, "embedding_length": N_EMBD, "feed_forward_length": N_FF,
        "expert_count": N_EXPERT, "expert_used_count": 8, "expert_feed_forward_length": N_FF,
        "attention.key_length": 128, "attention.value_length": 128, "attention.key_length_swa": 128, "attention.value_length_swa": 128,
        "vocab_size": 200058, "vocab_size_unpadded": 200058, "rope.dimension_count": 0, "attention.sliding_window": 1024,
        "shortconv.l_cache": 4, "attn_res.block_size": 6, "attention.relative_length": 16, "attention.relative_extent": 1024,
        "attention.log_scale_floor": 8192, "num_loops": 3, "loop.core_start": LOOP_START, "loop.core_end": LOOP_END, "loop.gate_rank": 64,
    }
    f32 = {
        "attention.layer_norm_rms_epsilon": 1e-6, "expert_weights_scale": 8.0, "activation.situ_beta": 4.0,
        "activation.situ_linear_beta": 25.0, "final_logit_softcapping": 30.0, "attention.qk_clip": 22.627416997969522,
        "attention.relative_clip": 8.0, "attention.log_scale_alpha": 0.1,
    }
    for k, v in u32.items():
        g.add_uint32(f"{a}.{k}", v)
    for k, v in f32.items():
        g.add_float32(f"{a}.{k}", v)
    g.add_array(f"{a}.attention.head_count", [24] * N_LAYER)
    g.add_array(f"{a}.attention.head_count_kv", [8] * N_LAYER)
    g.add_array(f"{a}.attention.sliding_window_pattern", [i not in GLOBAL_LAYERS for i in range(N_LAYER)])
    g.add_bool(f"{a}.loop.varying", False)
    # Weight-format declaration (data,not a behavior switch): the loader
    # binds trellis experts iff tb_* tensors are present; this key makes
    # the format auditable from metadata alone.
    g.add_bool("neutrino2.packed_experts", args.mode == "packed")
    # Draft-head declaration （身分證）: the separate 131MB eagle3 draft
    # (neutrino-2-draft.gguf) binds to this model by this kind string.
    g.add_string("neutrino2.draft_kind", "eagle3_v2_nf4_g128_v2")
    add_tokenizer(g)
    g.add_quantization_version(2)


def add_tokenizer(g):
    d = tokenizer_dir()
    tk = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    tokens, types = [None] * 200058, [5] * 200058
    for t, i in tk["model"]["vocab"].items():
        tokens[i], types[i] = t, 1
    for t in tk["added_tokens"]:
        if t["id"] < len(tokens):
            tokens[t["id"]], types[t["id"]] = t["content"], 3 if t["special"] else 4
    tokens = [t if t is not None else f"[PAD{i}]" for i, t in enumerate(tokens)]
    g.add_tokenizer_model("gpt2")
    g.add_tokenizer_pre("inkling2")
    g.add_token_list(tokens)
    g.add_token_types(types)
    g.add_token_merges([m if isinstance(m, str) else " ".join(m) for m in tk["model"]["merges"]])
    g.add_eos_token_id(200006)
    g.add_eot_token_id(200006)
    g.add_pad_token_id(199999)
    g.add_add_bos_token(False)
    g.add_add_eos_token(False)
    g.add_chat_template((d / "chat_template.jinja").read_text(encoding="utf-8"))


def convert(w: Weights, args):
    import gguf
    Q = gguf.GGMLQuantizationType
    out = Path(args.out or MODELS / f"neutrino-2-{args.mode}.gguf")
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists, pass --force to replace it")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    g = gguf.GGUFWriter(tmp, "inkling2")
    add_metadata(g, args)
    plan = []       # (name, function returning the data)

    def add(name, shape, qtype, fn):
        if qtype in (Q.F32, Q.F16, Q.I8, Q.I32):
            dt = {Q.F32: np.float32, Q.F16: np.float16, Q.I8: np.int8, Q.I32: np.int32}[qtype]
            nbytes = int(np.prod(shape)) * np.dtype(dt).itemsize
            g.add_tensor_info(name, shape, np.dtype(dt), nbytes)
        else:
            bs = gguf.quant_shape_to_byte_shape(shape, qtype)
            nbytes = int(np.prod(bs))
            g.add_tensor_info(name, bs, np.dtype(np.uint8), nbytes, raw_dtype=qtype)
        plan.append((name, nbytes, fn))

    dense_t, exp_t = Q[args.dense_type], Q[args.expert_type]
    book_v = codebook(w, "vocab_lut_i8")
    # MBufo packed mode: only experts stay trellis-coded; attention,
    # output table and side matrices are unpacked (dense paths), so the
    # native-bits NF layout is never emitted here.
    native = False
    if native:
        add("nf_table", (1347,), Q.I32, nf_table)
        head = head_parts(w)
        rot = rot_factors(0, "head", N_EMBD)
        for name, x in (*head.items(), ("nf_rot_sign", rot[0]), ("nf_rot_q", rot[1])):
            add(f"output.{name}", x.shape, Q.I32 if x.dtype == np.int32 else Q.F32, lambda x=x: x)
    for name, key in (("token_embd", "embed"), ("output", "head")):
        if native and key == "head":
            continue
        add(f"{name}.weight", (200058, N_EMBD), dense_t, lambda key=key: gguf.quants.quantize(decode_vocab(w, key, book_v), dense_t))
    for (scope, name) in w.entries:
        if scope != "side":
            continue
        if name == "message_input.query":
            x = decode_side(w, name)        # [12 core layers, (q, k, v, ffn), n_embd]
            # MBufo global layout: loop_res_query holds interleaved (q, ffn)
            # pairs per core layer, loop_kv_res_query holds (k, v) pairs.
            loop_res = np.empty((2 * len(x), N_EMBD), np.float32)
            loop_kv = np.empty((2 * len(x), N_EMBD), np.float32)
            for i in range(len(x)):
                loop_res[2 * i], loop_res[2 * i + 1] = x[i, 0], x[i, 3]
                loop_kv[2 * i], loop_kv[2 * i + 1] = x[i, 1], x[i, 2]
            add("loop_res_query.weight", loop_res.shape, Q.F32, lambda v=loop_res: v)
            add("loop_kv_res_query.weight", loop_kv.shape, Q.F32, lambda v=loop_kv: v)
        else:
            n, x = side_tensor(w, name)
            q8 = side_q8(w, name) if native else None
            if q8 is not None:
                add(n, x.shape, Q.Q8_0, lambda q8=q8: q8)
            else:
                add(n, x.shape, Q.F32, lambda x=x: x)
    bias = w.arr("bias", "e_score_correction_bias")
    if args.mode == "dense":
        try:
            _ctx = mp.get_context("fork")
        except ValueError:  # Windows: fork unavailable, spawn workers instead
            _ctx = mp.get_context("spawn")
        pool = _ctx.Pool(args.jobs, _init, (w.path,))
    else:
        pool = None

    def experts(layer, side):
        return np.stack(pool.map(_dense_expert, [(layer, side, e, args.expert_type) for e in range(N_EXPERT)], chunksize=4))

    def packed(layer, side):
        """The tiles of all experts, in expert order."""
        rates = w.arr(f"L{layer:02d}", f"{side}::rates")
        return np.concatenate([pack_tiles(expert_tiles(w, layer, side, e)[1], int(rates[e])) for e in range(N_EXPERT)])

    def index(layer, side):
        """[128, 2]: first word of each expert in tb_data, and its rate."""
        rates = w.arr(f"L{layer:02d}", f"{side}::rates").astype(np.int64)
        size = np.array([tile_words(int(r)) for r in rates]) * (N_EMBD * (N_EMBD if side == "gu" else N_FF) // TILE)
        return np.stack([np.cumsum(size) - size, rates], axis=1).astype(np.int32), int(size.sum())

    for i in range(N_LAYER):
        add(f"blk.{i}.exp_probs_b.bias", (N_EXPERT,), Q.F32, lambda i=i: bias[i].astype(np.float32))
        for src, dst in ATTN.items():
            shape = tuple(int(x) for x in w.arr(f"L{i}.{src}", "shape"))
            if native:
                x = attn_nf(w, i, src)
                add(f"blk.{i}.{dst}.nf_data", x.shape, Q.I32, lambda i=i, src=src: attn_nf(w, i, src))
                if dst in ("attn_q", "attn_output"):    # the others use the rotation of attn_q
                    s, q, _ = rot_factors(i, src, shape[1])
                    add(f"blk.{i}.{dst}.nf_rot_sign", s.shape, Q.F32, lambda s=s: s)
                    add(f"blk.{i}.{dst}.nf_rot_q", q.shape, Q.F32, lambda q=q: q)
                for part in "AB":
                    if (f"L{i}.{src}", f"eora_{part}") in w.entries:
                        x = w.arr(f"L{i}.{src}", f"eora_{part}").astype(np.float16)
                        add(f"blk.{i}.{dst}.corr_{part.lower()}", x.shape, Q.F16, lambda x=x: x)
                continue
            add(f"blk.{i}.{dst}.weight", shape, dense_t, lambda i=i, src=src: gguf.quants.quantize(decode_attn(w, i, src), dense_t))
        for side, name, cols in (("gu", "ffn_gate_up_exps", N_EMBD), ("dn", "ffn_down_exps", N_FF)):
            if args.mode == "dense":
                add(f"blk.{i}.{name}.weight", (N_EXPERT, N_EMBD, cols), exp_t, lambda i=i, side=side: experts(i, side))
                continue
            idx, size = index(i, side)
            s, q, _ = rot_factors(i, side, cols)
            add(f"blk.{i}.{name}.tb_data", (size,), Q.I32, lambda i=i, side=side: packed(i, side))
            add(f"blk.{i}.{name}.tb_index", (N_EXPERT, 2), Q.I32, lambda idx=idx: idx)
            add(f"blk.{i}.{name}.tb_scale", (N_EXPERT, N_EMBD), Q.F32, lambda i=i, side=side: w.arr(f"L{i:02d}", f"{side}::alpha").astype(np.float32) / np.float32(CODEBOOK_SCALE))
            add(f"blk.{i}.{name}.tb_rot_sign", s.shape, Q.F32, lambda s=s: s)
            add(f"blk.{i}.{name}.tb_rot_q", q.shape, Q.F32, lambda q=q: q)
    if args.mode == "packed":
        cb = np.ascontiguousarray(w.arr("lut", "exp_lut_i8")).view("<i4").ravel()
        add("trellis_codebook", cb.shape, Q.I32, lambda: cb)

    total = sum(n for _, n, _ in plan)
    print(f"writing {len(plan)} tensors, {total / 1e9:.2f} GB, to {out}", flush=True)
    g.write_header_to_file()
    g.write_kv_data_to_file()
    g.write_ti_data_to_file()
    t0, done = time.time(), 0
    for i, (name, nbytes, fn) in enumerate(plan):
        x = np.ascontiguousarray(fn())
        if x.nbytes != nbytes:
            raise ValueError(f"{name}: {x.nbytes} bytes, expected {nbytes}")
        g.write_tensor_data(x)
        done += nbytes
        if i % 40 == 0 or i == len(plan) - 1:
            print(f"  {100 * done / total:5.1f}%  {time.time() - t0:5.0f}s  {name}", flush=True)
    g.close()
    if pool:
        pool.close()
    tmp.rename(out)
    print("done:", out)


# ---------------------------------------------------------------- verification


def draft_tensors(w: Weights, d: DraftWeights) -> dict:
    """The draft head under its GGUF names. The factors that only scale the output of a norm are merged into it."""
    taps = np.stack([d[f"tap_norms.{i}.weight"] for i in range(4)])
    mix = d["fuse_ch_weight"] * taps                # rows: the context of the 3 layers, then the input of the first step
    out = {
        "token_embd_norm.weight": w_embed_norm(w),
        "token_embd_norm.bias": d["step_bias"],
        "output_norm.weight": d["norm.weight"],
        "markov_ctx_mix.weight": mix[3],
        "markov_ctx_norm.weight": d["input_dflare_norm.weight"] * d["gate_tgt"],
        "rec_norm.weight": d["rec_norm.weight"] * d["gate_rec"],
    }
    names = {
        "attn_norm": "input_layernorm", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
        "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
        "attn_k_ctx": "self_attn.k_proj_ctx", "attn_v_ctx": "self_attn.v_proj_ctx", "attn_k_ctx_norm": "self_attn.k_norm_ctx",
        "ctx_norm": "dflare_norm", "ffn_norm": "post_attention_layernorm",
        "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
    }
    for i in range(3):
        out[f"blk.{i}.ctx_mix.weight"] = mix[i]
        for a, b in names.items():
            out[f"blk.{i}.{a}.weight"] = d[f"layers.{i}.{b}.weight"]
    return out


def w_embed_norm(w: Weights) -> np.ndarray:
    for scope, name in w.entries:
        if scope == "side":
            n, x = side_tensor(w, name)
            if n == "token_embd_norm.weight":
                return x
    raise ValueError("no norm for the token embeddings")


def draft_vocab(w: Weights) -> np.ndarray:
    """The tokens the head can propose: the common ones, with 4 bits in the output table, and the special ones."""
    buf, meta = w.raw("head", "vocab_v51")
    start = meta[3]["vb_start"]
    tier = unpack_bits(np.asarray(buf)[:start // 4], start, 2)
    return np.concatenate([np.flatnonzero(tier == 0), np.arange(start, meta[3]["NV"])]).astype(np.int32)


def convert_draft(w: Weights, args):
    import gguf
    Q = gguf.GGMLQuantizationType
    d = DraftWeights(args.draft)
    out = Path(args.out or MODELS / "neutrino-2-draft.gguf")
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists, pass --force to replace it")
    tmp = out.with_name(out.name + ".part")
    g = gguf.GGUFWriter(tmp, "dflash")
    g.add_type("model")
    g.add_name("Neutrino 2 Draft")
    g.add_string("general.license", "other")
    g.add_string("general.license.name", "Fermion Community License 1.1")
    g.add_string("general.license.link", "https://huggingface.co/FermionResearch/Neutrino-2-Draft/blob/main/LICENSE.md")
    g.add_string("general.description", "Converted from Fermion Research's neutrino-2-draft-server.weights. Powered by Neutrino, Fermion Research")
    # Identity （身分證）: this draft is NOT MBufo's DSpark/DFlash head.
    # It is Fermion's eagle3_v2 head over 4 target states (loop pass
    # outputs + final norm); the runtime consumer is a later phase and
    # must key off these declarations, never off tensor presence alone.
    g.add_string("neutrino2.source_model", "neutrino-2")
    g.add_string("neutrino2.draft_kind", "eagle3_v2_nf4_g128_v2")
    g.add_string("neutrino2.draft_source_file", "neutrino-2-draft-server.weights")
    g.add_uint32("neutrino2.draft_bytes", 136455910)
    c = d.config
    windows = c["layer_windows"]
    for k, v in {
        "block_count": 3, "context_length": 131072, "embedding_length": N_EMBD, "feed_forward_length": c["intermediate_size"],
        "attention.head_count": c["num_attention_heads"], "attention.head_count_kv": c["num_key_value_heads"],
        "attention.key_length": c["head_dim"], "attention.value_length": c["head_dim"],
        "attention.key_length_swa": c["head_dim"], "attention.value_length_swa": c["head_dim"],
        "attention.sliding_window": min(windows), "attention.sliding_window_global": max(windows),
        "rope.dimension_count": c["head_dim"], "block_size": 8,
    }.items():
        g.add_uint32(f"dflash.{k}", v)
    g.add_float32("dflash.attention.layer_norm_rms_epsilon", c["rms_norm_eps"])
    g.add_float32("dflash.rope.freq_base", c["rope_theta"])
    g.add_float32("dflash.final_logit_softcapping", c["final_logit_softcapping"])
    g.add_array("dflash.attention.sliding_window_pattern", [x == min(windows) for x in windows])
    # llama.cpp takes the states before a layer, Fermion counts the ones after it. 48 is the output of the last norm
    g.add_array("dflash.target_layers", [min(i + 1, 48) for i in c["target_layer_ids"]])
    # llama.cpp's names for: the first row of a draft batch is not a guess, a draft starts from a state of the context, and
    # there is no estimate of how likely a draft is right (the original has one, but needs inputs that are not documented)
    for k, v in {"attention.causal": True, "sample_from_anchor": False, "has_markov_context": True, "has_confidence_head": False}.items():
        g.add_bool(f"dflash.{k}", v)
    add_tokenizer(g)
    g.add_mask_token_id(199999)     # fills the places of the tokens to propose, never read
    g.add_quantization_version(2)

    qtype, ids = Q[args.draft_type], draft_vocab(w)
    lut = codebook(w, "vocab_lut_i8")
    head, embd = decode_vocab(w, "head", lut)[ids], decode_vocab(w, "embed", lut)[ids]
    g.add_tensor("d2t", ids)
    for name, x in {"output.weight": head, "draft_embd.weight": embd, **draft_tensors(w, d)}.items():
        x = np.ascontiguousarray(x, np.float32)
        if x.ndim == 2 and "ctx_mix" not in name:
            g.add_tensor(name, gguf.quants.quantize(x, qtype), raw_dtype=qtype)
        else:
            g.add_tensor(name, x)
    g.write_header_to_file()
    g.write_kv_data_to_file()
    g.write_tensors_to_file()
    g.close()
    tmp.rename(out)
    print(f"wrote {out} ({out.stat().st_size / 1e9:.2f} GB, {len(ids)} tokens)")


def verify(w: Weights):
    import torch
    c, cpu, bad = vendor(), torch.device("cpu"), 0
    torch.set_num_threads(4)

    def check(what, mine, ref, tol):
        nonlocal bad
        err = float(np.abs(mine - ref).max() / np.abs(ref).max())
        bad += err > tol
        print(f"  {'ok  ' if err <= tol else 'FAIL'} {what}: relative error {err:.1e}", flush=True)

    book = codebook(w)
    seen = set()
    for layer in (0, 6, 11, 17, 23):
        for side in ("gu", "dn"):
            s = f"L{layer:02d}"
            rates = w.arr(s, f"{side}::rates")
            todo = [r for r in np.unique(rates) if (side, int(r)) not in seen]
            if not todo:
                continue
            raw = {n[4:]: w.arr(sc, n) for sc, n in w.entries if sc == s and n.startswith(side + "::")}
            ce = c.CompactExpertSide.from_raw_dict(raw, layer, side, cpu)
            for r in todo:
                seen.add((side, int(r)))
                e = int(np.flatnonzero(rates == r)[-1])
                ref = ce.materialize_rotated(torch.tensor(book), torch.tensor([e]))[0].float()
                check(f"expert L{layer} {side} #{e} rate {r}", decode_expert(w, layer, side, e, book, rotated=True), ref.numpy(), 4e-3)
                check("  packed layout", decode_packed(w, layer, side, e), decode_expert(w, layer, side, e, book, rotated=True), 1e-6)
                check("  un-rotated", decode_expert(w, layer, side, e, book), c.rot_apply(ref, layer, side, inv=True).numpy(), 4e-3)
    for layer in (0, 5, 6, 17):
        for name in ATTN:
            scope = f"L{layer}.{name}"
            raw = {n: w.arr(sc, n) for sc, n in w.entries if sc == scope}
            check(f"{scope}", decode_attn(w, layer, name), c._dequant_attn_linear(raw, layer, name, cpu, torch.float32).numpy(), 1e-5)
    table = nf_table()
    for layer in (0, 5, 6, 17):
        for name in ATTN:
            scope = f"L{layer}.{name}"
            bits = int(w.arr(scope, "bits"))
            x = unrotate(unpack_nf(attn_nf(w, layer, name), table, bits), layer, name)
            if (scope, "eora_A") in w.entries:
                x += w.arr(scope, "eora_A").astype(np.float32) @ w.arr(scope, "eora_B").astype(np.float32)
            check(f"{scope}, packed layout", x, decode_attn(w, layer, name), 5e-3)
    for scope, name in w.entries:
        q8 = side_q8(w, name) if scope == "side" else None
        if q8 is not None and ("layers.9." in name or "layers.0." in name):
            b = q8.reshape(len(q8), -1, 34)
            x = (np.ascontiguousarray(b[:, :, :2]).view("<f2") * b[:, :, 2:].view(np.int8).astype(np.float32)).reshape(len(q8), -1)
            check(f"{name}, Q8_0", x, decode_side(w, name), 4e-3)   # the reference is rounded to BF16
    vb = torch.tensor(codebook(w, "vocab_lut_i8"))
    head, ref = head_parts(w), decode_vocab(w, "head", vb.numpy())
    n4, n3, n = 32 * len(head["nf_q4"]), 32 * len(head["nf_q3"]), len(head["nf_tail_scale"])
    order = np.argsort(head["nf_pos"])
    for bits, a, b in ((4, 0, n4), (3, n4, n4 + n3)):
        x = unrotate(unpack_nf(head[f"nf_q{bits}"][:128], table, bits), 0, "head")
        check(f"head, {bits}-bit rows, packed layout", x, ref[order[a:b][:len(x)]], 5e-3)
    rate = int(head["nf_tail_index"][1])
    x = head["nf_tail"][:128 * 4 * tile_words(rate) * 32].view(np.uint32).reshape(128, 4, -1, 32).transpose(0, 3, 1, 2)
    x = decode_words(x.reshape(-1, tile_words(rate)), rate, w.arr("lut", "vocab_lut_i8")).reshape(4096, -1) * head["nf_tail_scale"][:4096, None]
    check("head, trellis rows, packed layout", unrotate(x * np.float32(CODEBOOK_SCALE), 0, "head"), ref[order[n4 + n3:][:4096]], 1e-5)
    check("head, last rows, packed layout", head["rest"], ref[order[n4 + n3 + n:]], 0)
    for name in ("embed", "head"):
        buf, meta = w.raw(name, "vocab_v51")
        check(f"{name}, all rows", decode_vocab(w, name, vb.numpy()), c._dequant_vocab_packed(buf.tobytes(), meta[3], name, vb, cpu, torch.float32).numpy(), 1e-5)
    print("all checks passed" if not bad else f"{bad} checks FAILED")
    return bad


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("weights", nargs="?", type=Path, default=MODELS / "neutrino-2-server.weights")
    p.add_argument("--mode", choices=("dense", "packed"), default="packed")
    p.add_argument("--out", type=Path, help="default: neutrino-2-MODE.gguf in ~/.fermion/models")
    p.add_argument("--dense-type", default="Q8_0", help="type of the attention and vocabulary tensors")
    p.add_argument("--expert-type", default="Q4_0", help="type of the experts with --mode dense (MBufo consumes Q4_0/Q8_0 experts)")
    p.add_argument("--draft", type=Path, nargs="?", const=MODELS / "neutrino-2-draft-server.weights",
                   help="convert Fermion's 131MB draft head (eagle3_v2) instead of the model")
    p.add_argument("--draft-type", default="Q4_0", help="type of the draft head matrices")
    p.add_argument("--jobs", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 4)))
    p.add_argument("--force", action="store_true", help="replace an existing output file")
    p.add_argument("--verify", action="store_true", help="only check the decoders against Fermion's")
    args = p.parse_args()
    w = Weights(args.weights)
    if args.verify:
        sys.exit(1 if verify(w) else 0)
    if args.draft:
        convert_draft(w, args)
    else:
        convert(w, args)


if __name__ == "__main__":
    main()
