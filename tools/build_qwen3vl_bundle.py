"""Generate Qwen3-VL-2B vision graph bundle (graph.json + FP32 safetensors)
from the stock HF checkpoint (Qwen/Qwen3-VL-2B-Instruct). Mirror of the
qwen35 bundle topology plus DeepStack merger branches after blocks 5/11/17.

Usage: python build_vl2b_bundle.py <checkpoint_dir> <out_bundle_dir>
"""
import glob, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file, load_file

CKPT = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)

print("loading checkpoint shards...")
sd = {}
for p in sorted(glob.glob(os.path.join(CKPT, "*.safetensors"))):
    sd.update(load_file(p))
print("tensors:", len(sd))

def getf(name):
    return sd[name].float()

V = "model.visual."
out = {}

# patch embed: [1024,3,2,16,16] -> reshape [1024,1536] -> T [1536,1024]
pw = getf(V + "patch_embed.proj.weight")
out["patch.w"] = pw.reshape(pw.shape[0], 1536).T.contiguous()
out["patch.b"] = getf(V + "patch_embed.proj.bias")

# pos embed: [2304,1024] (48x48) -> bilinear resize 28x28 (align_corners=False)
pos = getf(V + "pos_embed.weight")
grid = pos.reshape(48, 48, 1024).permute(2, 0, 1).unsqueeze(0)
resized = F.interpolate(grid, size=(28, 28), mode="bilinear", align_corners=False)
out["pos"] = resized[0].permute(1, 2, 0).reshape(1, 784, 1024).contiguous()
# Host patchify emits tokens in spatial-merge order (2x2 blocks contiguous);
# permute pos (and rope below) rows from raster to that order.
def merged_order_perm():
    perm = []
    for by in range(14):
        for bx in range(14):
            for my in range(2):
                for mx in range(2):
                    perm.append((2 * by + my) * 28 + (2 * bx + mx))
    return perm
PERM = merged_order_perm()
out["pos"] = out["pos"][:, PERM, :].contiguous()

# axial 2D rope [784,64]: inv_freq_i = 10000^(-2i/32), i=0..15 (16 pairs);
# dims 0-15 = h angles, 16-31 = w angles, 32-63 = duplicate of 0-31.
N, GS = 784, 28
inv = 10000.0 ** (-np.arange(16, dtype=np.float64) / 16.0)
cos = np.empty((N, 64), dtype=np.float32)
sin = np.empty((N, 64), dtype=np.float32)
for t in range(N):
    h, w = divmod(t, GS)
    ah = h * inv
    aw = w * inv
    a = np.concatenate([ah, aw])
    cos[t] = np.concatenate([np.cos(a), np.cos(a)])
    sin[t] = np.concatenate([np.sin(a), np.sin(a)])
out["rope.cos"] = torch.from_numpy(cos)[PERM]
out["rope.sin"] = torch.from_numpy(sin)[PERM]

NLAYERS = 24
for i in range(NLAYERS):
    b = f"b{i}."
    base = f"{V}blocks.{i}."
    out[b + "qkv.w"] = getf(base + "attn.qkv.weight").T.contiguous()
    out[b + "qkv.b"] = getf(base + "attn.qkv.bias")
    out[b + "proj.w"] = getf(base + "attn.proj.weight").T.contiguous()
    out[b + "proj.b"] = getf(base + "attn.proj.bias")
    out[b + "ln1.w"] = getf(base + "norm1.weight")
    out[b + "ln1.b"] = getf(base + "norm1.bias")
    out[b + "ln2.w"] = getf(base + "norm2.weight")
    out[b + "ln2.b"] = getf(base + "norm2.bias")
    out[b + "fc1.w"] = getf(base + "mlp.linear_fc1.weight").T.contiguous()
    out[b + "fc1.b"] = getf(base + "mlp.linear_fc1.bias")
    out[b + "fc2.w"] = getf(base + "mlp.linear_fc2.weight").T.contiguous()
    out[b + "fc2.b"] = getf(base + "mlp.linear_fc2.bias")

out["merger.ln.w"] = getf(V + "merger.norm.weight")
out["merger.ln.b"] = getf(V + "merger.norm.bias")
out["merger.fc1.w"] = getf(V + "merger.linear_fc1.weight").T.contiguous()
out["merger.fc1.b"] = getf(V + "merger.linear_fc1.bias")
out["merger.fc2.w"] = getf(V + "merger.linear_fc2.weight").T.contiguous()
out["merger.fc2.b"] = getf(V + "merger.linear_fc2.bias")

for k in range(3):
    d = f"ds{k}."
    base = f"{V}deepstack_merger_list.{k}."
    out[d + "ln.w"] = getf(base + "norm.weight")
    out[d + "ln.b"] = getf(base + "norm.bias")
    out[d + "fc1.w"] = getf(base + "linear_fc1.weight").T.contiguous()
    out[d + "fc1.b"] = getf(base + "linear_fc1.bias")
    out[d + "fc2.w"] = getf(base + "linear_fc2.weight").T.contiguous()
    out[d + "fc2.b"] = getf(base + "linear_fc2.bias")

print("bundle tensors:", len(out))
save_file(out, os.path.join(OUT, "model.safetensors"), metadata={"format": "pt"})

# graph construction
nodes = []
ctr = [0]
def fresh():
    ctr[0] += 1
    return f"v{ctr[0]}"
def node(op, ins, outs, attrs=None):
    nodes.append({"op": op, "in": ins, "out": outs, "attrs": attrs or {}, "struct": ""})
def P(name):
    return {"param": name}
MM = {"transpose_x": False, "transpose_y": False}
LN = {"begin_norm_axis": 2, "epsilon": 1e-06}

v1 = fresh()
node("data", [], [v1], {"shape": [1, 784, 1536], "name": "x"})
def mm(inp, wname):
    o = fresh(); node("matmul", [inp, P(wname)], [o], MM); return o
def addb(inp, bname):
    o = fresh(); node("add", [inp, P(bname)], [o], {}); return o
def add2(a, b):
    o = fresh(); node("add", [a, b], [o], {}); return o
def ln(inp, wname, bname):
    o = [fresh(), fresh(), fresh()]
    node("layer_norm", [inp, P(wname), P(bname)], o, LN)
    return o[0]

cur = addb(mm(v1, "patch.w"), "patch.b")
cur2 = fresh()
node("add", [cur, P("pos")], [cur2], {})
cur = cur2

ds_tensors = {}
DEEPSTACK_AFTER = {5, 11, 17}
for i in range(NLAYERS):
    b = f"b{i}."
    resid1 = cur
    x = ln(cur, b + "ln1.w", b + "ln1.b")
    x = addb(mm(x, b + "qkv.w"), b + "qkv.b")
    slices = []
    for s, (lo, hi) in enumerate([(0, 1024), (1024, 2048), (2048, 3072)]):
        o = fresh()
        node("slice", [x, {"const": [lo]}, {"const": [hi]}], [o], {"axes": [2], "decrease_axis": []})
        slices.append(o)
    q_, k_, v_ = slices
    rq = fresh(); node("rope", [q_, P("rope.cos"), P("rope.sin")], [rq], {"heads": 16, "head_dim": 64})
    rk = fresh(); node("rope", [k_, P("rope.cos"), P("rope.sin")], [rk], {"heads": 16, "head_dim": 64})
    a = fresh(); node("sdpa", [rq, rk, v_], [a], {"heads": 16, "head_dim": 64})
    x = addb(mm(a, b + "proj.w"), b + "proj.b")
    cur = add2(resid1, x)
    resid2 = cur
    x = ln(cur, b + "ln2.w", b + "ln2.b")
    x = addb(mm(x, b + "fc1.w"), b + "fc1.b")
    g = fresh(); node("gelu", [x], [g], {"approximate": True}); x = g
    x = addb(mm(x, b + "fc2.w"), b + "fc2.b")
    cur = add2(resid2, x)
    if i in DEEPSTACK_AFTER:
        k = sorted(DEEPSTACK_AFTER).index(i)
        d = f"ds{k}."
        dx = ln(cur, d + "ln.w", d + "ln.b")
        r = fresh(); node("reshape", [dx, {"const": [0, 196, 4096]}], [r], {})
        dx = addb(mm(r, d + "fc1.w"), d + "fc1.b")
        g = fresh(); node("gelu", [dx], [g], {"approximate": False}); dx = g
        dx = addb(mm(dx, d + "fc2.w"), d + "fc2.b")
        ds_tensors[k] = dx

# main merger
x = ln(cur, "merger.ln.w", "merger.ln.b")
r = fresh(); node("reshape", [x, {"const": [0, 196, 4096]}], [r], {})
x = addb(mm(r, "merger.fc1.w"), "merger.fc1.b")
g = fresh(); node("gelu", [x], [g], {"approximate": False}); x = g
x = addb(mm(x, "merger.fc2.w"), "merger.fc2.b")
main_out = x

outs = []
for src in [main_out, ds_tensors[0], ds_tensors[1], ds_tensors[2]]:
    o = fresh()
    node("fetch", [src], [o], {})
    outs.append(o)
graph = {"nodes": nodes, "inputs": ["x"], "outputs": outs}
with open(os.path.join(OUT, "graph.json"), "w", encoding="utf-8") as f:
    json.dump(graph, f)
print("graph nodes:", len(nodes), "outputs:", outs)
print("written to", OUT)
