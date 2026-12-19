"""Generate GOT-OCR2 vision graph bundle (graph.json + FP32 safetensors)
from the stock HF checkpoint (ucaslcl/GOT-OCR2_0 / stepfun-ai/GOT-OCR2_0).

Encoder: SAM-style ViTDet (vary_b): patch16 embed -> 64x64 tokens,
12 blocks (window-14 attention except global blocks 2/5/8/11), decomposed
relative position bias (baked into [H*H, head_dim] tables consumed by the
runner's `sam_attn` op), neck (1x1 conv + LN2d + 3x3 conv + LN2d),
net_2/net_3 stride-2 convs, flatten to 256 tokens, mm_projector_vary.

Usage: python build_got_bundle.py <checkpoint_dir> <out_bundle_dir>
"""
import json
import os
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file

CKPT = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)

print("loading checkpoint...")
sd = load_file(os.path.join(CKPT, "model.safetensors"))
print("tensors:", len(sd))


def getf(name):
    return sd[name].float()


V = "model.vision_tower_high."
out = {}

out["patch.w"] = getf(V + "patch_embed.proj.weight")  # [768,3,16,16] OIHW as-is
out["patch.b"] = getf(V + "patch_embed.proj.bias")
out["pos"] = getf(V + "pos_embed")  # [1,64,64,768] BHWC as-is

GLOBAL_BLOCKS = {2, 5, 8, 11}
WINDOW = 14
GRID = 64
for i in range(12):
    b = f"b{i}."
    base = f"{V}blocks.{i}."
    out[b + "ln1.w"] = getf(base + "norm1.weight")
    out[b + "ln1.b"] = getf(base + "norm1.bias")
    out[b + "ln2.w"] = getf(base + "norm2.weight")
    out[b + "ln2.b"] = getf(base + "norm2.bias")
    out[b + "qkv.w"] = getf(base + "attn.qkv.weight").T.contiguous()
    out[b + "qkv.b"] = getf(base + "attn.qkv.bias")
    out[b + "proj.w"] = getf(base + "attn.proj.weight").T.contiguous()
    out[b + "proj.b"] = getf(base + "attn.proj.bias")
    out[b + "fc1.w"] = getf(base + "mlp.lin1.weight").T.contiguous()
    out[b + "fc1.b"] = getf(base + "mlp.lin1.bias")
    out[b + "fc2.w"] = getf(base + "mlp.lin2.weight").T.contiguous()
    out[b + "fc2.b"] = getf(base + "mlp.lin2.bias")
    # Bake decomposed rel-pos tables: table[h*H+k] = rel_pos[h-k+(H-1)]
    # (matches get_rel_pos() when q_size == k_size == H; runner sam_attn).
    H = GRID if i in GLOBAL_BLOCKS else WINDOW
    for axis, sfx in (("h", "relh"), ("w", "relw")):
        rp = getf(base + f"attn.rel_pos_{axis}")
        assert rp.shape[0] == 2 * H - 1, (i, axis, tuple(rp.shape), H)
        tab = torch.empty(H * H, rp.shape[1], dtype=torch.float32)
        for h in range(H):
            for k in range(H):
                tab[h * H + k] = rp[h - k + H - 1]
        out[b + sfx] = tab

out["neck0.w"] = getf(V + "neck.0.weight")  # [256,768,1,1], no bias
out["neck1.w"] = getf(V + "neck.1.weight")
out["neck1.b"] = getf(V + "neck.1.bias")
out["neck2.w"] = getf(V + "neck.2.weight")  # [256,256,3,3], no bias
out["neck3.w"] = getf(V + "neck.3.weight")
out["neck3.b"] = getf(V + "neck.3.bias")
out["net2.w"] = getf(V + "net_2.weight")  # [512,256,3,3] s2
out["net3.w"] = getf(V + "net_3.weight")  # [1024,512,3,3] s2
out["mmproj.w"] = getf("model.mm_projector_vary.weight").T.contiguous()
out["mmproj.b"] = getf("model.mm_projector_vary.bias")

print("bundle tensors:", len(out))
save_file(out, os.path.join(OUT, "model.safetensors"), metadata={"format": "pt"})

# ---------------- graph construction ----------------
nodes = []
ctr = [0]


def fresh():
    ctr[0] += 1
    return f"v{ctr[0]}"


def node(op, ins, outs, attrs=None):
    nodes.append({"op": op, "in": ins, "out": outs, "attrs": attrs or {}, "struct": ""})


def P(name):
    return {"param": name}


def C(vals):
    return {"const": list(vals)}


MM = {"transpose_x": False, "transpose_y": False}
LN_LAST = {"begin_norm_axis": 3, "epsilon": 1e-06}
LN_CHAN = {"begin_norm_axis": 1, "epsilon": 1e-06}  # LN2d on NHWC conv output


def mm(inp, wname):
    o = fresh()
    node("matmul", [inp, P(wname)], [o], MM)
    return o


def addb(inp, bname):
    o = fresh()
    node("add", [inp, P(bname)], [o], {})
    return o


def add2(a, b):
    o = fresh()
    node("add", [a, b], [o], {})
    return o


def ln(inp, wname, bname, attrs):
    o = [fresh(), fresh(), fresh()]
    node("layer_norm", [inp, P(wname), P(bname)], o, attrs)
    return o[0]


def tp(inp, perm):
    o = fresh()
    node("transpose", [inp], [o], {"perm": list(perm)})
    return o


def rs(inp, shape):
    o = fresh()
    node("reshape", [inp, C(shape)], [o], {})
    return o


def conv(inp, wname, bname, strides, pads):
    ins = [inp, P(wname)] + ([P(bname)] if bname else [])
    o = fresh()
    node("conv2d", ins, [o], {"strides": list(strides), "paddings": list(pads),
                              "dilations": [1, 1], "groups": 1})
    return o


def lin_flat(inp, rows, wname, bname):
    """Linear on flattened [rows, C] matmul+bias (no reshape of result)."""
    x = rs(inp, [rows, -1]) if isinstance(rows, int) else inp
    x = addb(mm(x, wname), bname)
    return x


v1 = fresh()
node("data", [], [v1], {"shape": [1, 3, 1024, 1024], "name": "x"})

cur = conv(v1, "patch.w", "patch.b", [16, 16], [0, 0])  # [1,768,64,64] nhwc
cur = tp(cur, [0, 2, 3, 1])  # BHWC [1,64,64,768]
cur = add2(cur, P("pos"))

for i in range(12):
    b = f"b{i}."
    windowed = i not in GLOBAL_BLOCKS
    resid = cur
    x = ln(cur, b + "ln1.w", b + "ln1.b", LN_LAST)
    if windowed:
        # window_partition: pad 64->70, [1,5,14,5,14,C] -> transpose -> [25,14,14,C]
        x = fresh()
        node("pad", [nodes[-1]["out"][0]], [x], {"pad_end": [0, 6, 6, 0]})
        x = rs(x, [1, 5, 14, 5, 14, 768])
        x = tp(x, [0, 1, 3, 2, 4, 5])
        x = rs(x, [25, 14, 14, 768])
        B, H, W = 25, 14, 14
    else:
        B, H, W = 1, 64, 64
    rows = B * H * W
    # qkv linear -> [B,H,W,2304]
    x = lin_flat(x, rows, b + "qkv.w", b + "qkv.b")
    x = rs(x, [B, H, W, 2304])
    # sam attention with baked rel-pos tables
    a = fresh()
    node("sam_attn", [x, P(b + "relh"), P(b + "relw")], [a], {"heads": 12})
    x = a
    # proj linear -> [B,H,W,768]
    x = lin_flat(x, rows, b + "proj.w", b + "proj.b")
    x = rs(x, [B, H, W, 768])
    if windowed:
        # window_unpartition: [25,14,14,C] -> [1,70,70,C] -> slice to 64x64
        x = rs(x, [1, 5, 5, 14, 14, 768])
        x = tp(x, [0, 1, 3, 2, 4, 5])
        x = rs(x, [1, 70, 70, 768])
        s1 = fresh()
        node("slice", [x, C([0]), C([64])], [s1], {"axes": [1], "decrease_axis": []})
        s2 = fresh()
        node("slice", [s1, C([0]), C([64])], [s2], {"axes": [2], "decrease_axis": []})
        x = s2
    cur = add2(resid, x)
    # MLP
    resid = cur
    x = ln(cur, b + "ln2.w", b + "ln2.b", LN_LAST)
    x = lin_flat(x, 4096, b + "fc1.w", b + "fc1.b")
    g = fresh()
    node("gelu", [x], [g], {"approximate": False})
    x = lin_flat(g, None, b + "fc2.w", b + "fc2.b")
    x = rs(x, [1, 64, 64, 768])
    cur = add2(resid, x)

# neck: BHWC -> BCHW, conv1x1, LN2d, conv3x3 pad1, LN2d
cur = tp(cur, [0, 3, 1, 2])  # [1,768,64,64]
cur = conv(cur, "neck0.w", None, [1, 1], [0, 0])
cur = ln(cur, "neck1.w", "neck1.b", LN_CHAN)
cur = conv(cur, "neck2.w", None, [1, 1], [1, 1])
cur = ln(cur, "neck3.w", "neck3.b", LN_CHAN)
cur = conv(cur, "net2.w", None, [2, 2], [1, 1])  # [1,512,32,32]
cur = conv(cur, "net3.w", None, [2, 2], [1, 1])  # [1,1024,16,16]
cur = tp(cur, [0, 2, 3, 1])  # BHWC [1,16,16,1024]
cur = rs(cur, [1, 256, 1024])
cur = addb(mm(cur, "mmproj.w"), "mmproj.b")
o = fresh()
node("fetch", [cur], [o], {})

graph = {"nodes": nodes, "inputs": ["x"], "outputs": [o]}
with open(os.path.join(OUT, "graph.json"), "w", encoding="utf-8") as f:
    json.dump(graph, f)
print("graph nodes:", len(nodes), "output:", o)
print("written to", OUT)
