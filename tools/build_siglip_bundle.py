"""Generate a SigLIP vision graph bundle (graph.json + FP32 model.safetensors)
from a stock HF checkpoint (google/siglip-base-patch16-224 or
google/siglip-so400m-patch14-384). Usage:
    python tools/build_siglip_bundle.py <checkpoint_dir> <out_bundle_dir>
Validated byte-exact against the reference siglip_base_real bundle.
"""
import json, os, sys
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

CKPT = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)

cfg = json.load(open(os.path.join(CKPT, "config.json")))
vc = cfg.get("vision_config", cfg)
# Dims derived from checkpoint tensors (configs vary in completeness):
# patch weight [H,3,P,P], pos [G*G,H], fc1 [INTER,H], layers probed by keys.
def _all_keys(shards):
    ks = set()
    for p in shards:
        with safe_open(p, framework="pt") as f:
            ks.update(f.keys())
    return ks

import glob as _glob
_shards0 = sorted(_glob.glob(os.path.join(CKPT, "*.safetensors")))
_keys0 = _all_keys(_shards0)
def _shape0(name):
    for p in _shards0:
        with safe_open(p, framework="pt") as f:
            if name in f.keys():
                return list(f.get_slice(name).get_shape())
    raise KeyError(name)

_pw = _shape0("vision_model.embeddings.patch_embedding.weight")
H = _pw[0]
PATCH = _pw[2]
INTER = _shape0("vision_model.encoder.layers.0.mlp.fc1.weight")[0]
LAYERS = 0
while f"vision_model.encoder.layers.{LAYERS}.layer_norm1.weight" in _keys0:
    LAYERS += 1
HEADS = vc.get("num_attention_heads") or (H // 64)
HEAD_DIM = H // HEADS
_pos_rows = _shape0("vision_model.embeddings.position_embedding.weight")[0]
GRID = int(round(_pos_rows ** 0.5))
TOKENS = GRID * GRID
IMG = vc.get("image_size") or (GRID * PATCH)
print(f"hidden={H} layers={LAYERS} heads={HEADS} head_dim={HEAD_DIM} inter={INTER} patch={PATCH} img={IMG} grid={GRID} tokens={TOKENS}")

_SD = None
def get(name, shards):
    global _SD
    if _SD is None:
        from safetensors.torch import load_file
        _SD = {}
        for p in shards:
            _SD.update(load_file(p))
        print("loaded shards into dict:", len(_SD), "tensors", flush=True)
    if name not in _SD:
        raise KeyError(name)
    return _SD[name].float()

import glob
shards = sorted(glob.glob(os.path.join(CKPT, "*.safetensors")))
print("shards:", [os.path.basename(p) for p in shards])

V = "vision_model."
out = {}

# patch
out["patch.w"] = get(V + "embeddings.patch_embedding.weight", shards)
out["patch.b"] = get(V + "embeddings.patch_embedding.bias", shards)
# pos
pos = get(V + "embeddings.position_embedding.weight", shards)  # [G*G, H]
if pos.shape[0] != TOKENS:
    # bilinear resize from checkpoint grid to target grid (align_corners=False)
    import torch.nn.functional as F
    gsrc = int(round(pos.shape[0] ** 0.5))
    t = pos.reshape(gsrc, gsrc, H).permute(2, 0, 1).unsqueeze(0)
    t = F.interpolate(t, size=(GRID, GRID), mode="bilinear", align_corners=False)
    pos = t[0].permute(1, 2, 0).reshape(TOKENS, H)
out["pos"] = pos.reshape(1, TOKENS, H).contiguous()
# blocks
for i in range(LAYERS):
    b = f"l{i}."
    base = f"{V}encoder.layers.{i}."
    out[b + "ln1.w"] = get(base + "layer_norm1.weight", shards)
    out[b + "ln1.b"] = get(base + "layer_norm1.bias", shards)
    out[b + "ln2.w"] = get(base + "layer_norm2.weight", shards)
    out[b + "ln2.b"] = get(base + "layer_norm2.bias", shards)
    out[b + "q.w"] = get(base + "self_attn.q_proj.weight", shards).T.contiguous()
    out[b + "q.b"] = get(base + "self_attn.q_proj.bias", shards)
    out[b + "k.w"] = get(base + "self_attn.k_proj.weight", shards).T.contiguous()
    out[b + "k.b"] = get(base + "self_attn.k_proj.bias", shards)
    out[b + "v.w"] = get(base + "self_attn.v_proj.weight", shards).T.contiguous()
    out[b + "v.b"] = get(base + "self_attn.v_proj.bias", shards)
    out[b + "o.w"] = get(base + "self_attn.out_proj.weight", shards).T.contiguous()
    out[b + "o.b"] = get(base + "self_attn.out_proj.bias", shards)
    out[b + "fc1.w"] = get(base + "mlp.fc1.weight", shards).T.contiguous()
    out[b + "fc1.b"] = get(base + "mlp.fc1.bias", shards)
    out[b + "fc2.w"] = get(base + "mlp.fc2.weight", shards).T.contiguous()
    out[b + "fc2.b"] = get(base + "mlp.fc2.bias", shards)
# post ln
out["post.w"] = get(V + "post_layernorm.weight", shards)
out["post.b"] = get(V + "post_layernorm.bias", shards)
# MAP head
out["head.probe"] = get(V + "head.probe", shards)
inproj_w = get(V + "head.attention.in_proj_weight", shards)  # [3H, H]
inproj_b = get(V + "head.attention.in_proj_bias", shards)
for j, nm in enumerate(["q", "k", "v"]):
    out[f"head.{nm}.w"] = inproj_w[j * H:(j + 1) * H].T.contiguous()
    out[f"head.{nm}.b"] = inproj_b[j * H:(j + 1) * H].contiguous()
out["head.o.w"] = get(V + "head.attention.out_proj.weight", shards).T.contiguous()
out["head.o.b"] = get(V + "head.attention.out_proj.bias", shards)
out["head.ln.w"] = get(V + "head.layernorm.weight", shards)
out["head.ln.b"] = get(V + "head.layernorm.bias", shards)
out["head.fc1.w"] = get(V + "head.mlp.fc1.weight", shards).T.contiguous()
out["head.fc1.b"] = get(V + "head.mlp.fc1.bias", shards)
out["head.fc2.w"] = get(V + "head.mlp.fc2.weight", shards).T.contiguous()
out["head.fc2.b"] = get(V + "head.mlp.fc2.bias", shards)

print("tensors:", len(out))
save_file(out, os.path.join(OUT, "model.safetensors"), metadata={"format": "pt"})

# graph construction (mirrors siglip_base_real topology)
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
node("data", [], [v1], {"shape": [-1, 3, IMG, IMG], "name": "x"})
v2 = fresh()
node("conv2d", [v1, P("patch.w"), P("patch.b")], [v2],
     {"strides": [PATCH, PATCH], "paddings": [0, 0], "dilations": [1, 1], "groups": 1, "padding_algorithm": "EXPLICIT"})
v3 = fresh(); node("flatten", [v2], [v3], {"start_axis": 2, "stop_axis": 3})
v4 = fresh(); node("transpose", [v3], [v4], {"perm": [0, 2, 1]})
cur = fresh(); node("add", [v4, P("pos")], [cur], {})

def ln(inp, wname, bname):
    o = [fresh(), fresh(), fresh()]
    node("layer_norm", [inp, P(wname), P(bname)], o, LN)
    return o[0]
def mm(inp, wname):
    o = fresh(); node("matmul", [inp, P(wname)], [o], MM); return o
def addb(inp, bname):
    o = fresh(); node("add", [inp, P(bname)], [o], {}); return o
def add2(a, b):
    o = fresh(); node("add", [a, b], [o], {}); return o

for i in range(LAYERS):
    b = f"l{i}."
    resid = cur
    x = ln(cur, b + "ln1.w", b + "ln1.b")
    q = addb(mm(x, b + "q.w"), b + "q.b")
    k = addb(mm(x, b + "k.w"), b + "k.b")
    v = addb(mm(x, b + "v.w"), b + "v.b")
    a = fresh(); node("sdpa", [q, k, v], [a], {"heads": HEADS, "head_dim": HEAD_DIM})
    x = addb(mm(a, b + "o.w"), b + "o.b")
    cur = add2(resid, x)
    x = ln(cur, b + "ln2.w", b + "ln2.b")
    x = addb(mm(x, b + "fc1.w"), b + "fc1.b")
    g = fresh(); node("gelu", [x], [g], {"approximate": True}); x = g
    x = addb(mm(x, b + "fc2.w"), b + "fc2.b")
    cur = add2(cur, x)

post = ln(cur, "post.w", "post.b")
# MAP head
# probe path: matmul(probe_param, q.w) is a param-param matmul in graph form:
qv = fresh(); node("matmul", [P("head.probe"), P("head.q.w")], [qv], MM)
qv = addb(qv, "head.q.b")
t = fresh(); node("reshape", [qv, {"const": [0, 1, HEADS, HEAD_DIM]}], [t], {})
qt = fresh(); node("transpose", [t], [qt], {"perm": [0, 2, 1, 3]})
kv_ = addb(mm(post, "head.k.w"), "head.k.b")
t = fresh(); node("reshape", [kv_, {"const": [0, TOKENS, HEADS, HEAD_DIM]}], [t], {})
kt = fresh(); node("transpose", [t], [kt], {"perm": [0, 2, 1, 3]})
vv = addb(mm(post, "head.v.w"), "head.v.b")
t = fresh(); node("reshape", [vv, {"const": [0, TOKENS, HEADS, HEAD_DIM]}], [t], {})
vt = fresh(); node("transpose", [t], [vt], {"perm": [0, 2, 1, 3]})
kt2 = fresh(); node("transpose", [kt], [kt2], {"perm": [0, 1, 3, 2]})
attn = fresh(); node("matmul", [qt, kt2], [attn], MM)
sc = fresh(); node("scale", [attn, {"const": HEAD_DIM ** -0.5}], [sc], {"bias": 0.0})
sm = fresh(); node("softmax", [sc], [sm], {"axis": -1})
pooled = fresh(); node("matmul", [sm, vt], [pooled], MM)
t = fresh(); node("transpose", [pooled], [t], {"perm": [0, 2, 1, 3]})
r = fresh(); node("reshape", [t, {"const": [0, 1, H]}], [r], {})
o = addb(mm(r, "head.o.w"), "head.o.b")
x = ln(o, "head.ln.w", "head.ln.b")
x = addb(mm(x, "head.fc1.w"), "head.fc1.b")
g = fresh(); node("gelu", [x], [g], {"approximate": True}); x = g
x = addb(mm(x, "head.fc2.w"), "head.fc2.b")
x = add2(o, x)
fin = fresh(); node("reshape", [x, {"const": [0, H]}], [fin], {})
fo1 = fresh(); node("fetch", [fin], [fo1], {})
fo2 = fresh(); node("fetch", [post], [fo2], {})

graph = {"nodes": nodes, "inputs": ["x"], "outputs": [fin, post]}
with open(os.path.join(OUT, "graph.json"), "w", encoding="utf-8") as f:
    json.dump(graph, f)
print("graph nodes:", len(nodes), "written to", OUT)
