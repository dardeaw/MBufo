"""Export a Paddle PIR inference model (inference.json + inference.pdiparams) for the NPU+CPU engine.

  ~/venv-f04/bin/python e35_paddle_pir_export.py <model_dir> <out_dir> [--no-fold]

Writes (out_dir):
  model.safetensors   every parameter, fp32, Paddle layouts (conv [cout, cin/groups, kh, kw]; matmul [K, N]).
                      BatchNorm that directly follows a conv is folded into it: `<conv>.weight`, `<conv>.bias`;
                      a BatchNorm after anything else becomes an `affine` node with `<bn>.scale`, `<bn>.shift`.
  graph.json          the program in block order: {op, in, out, attrs, struct}. Inputs are value ids ("v12"),
                      {"param": name} or {"const": value}; constants (full / full_int_array) are inlined.
  inventory.txt       conv signatures with counts (what the NPU conv path must cover) and op histogram.
The fold is checked layer by layer against conv + batch_norm on random input (max abs diff printed).
"""
import json, sys, collections
from pathlib import Path
import numpy as np
import paddle
from safetensors.numpy import save_file

paddle.enable_static()


def val_id(v, ids):
    for k, u in ids:
        if k.is_same(v):
            return u
    u = f"v{len(ids)}"
    ids.append((v, u))
    return u


def jsonable(x):
    if isinstance(x, (bool, int, float, str)) or x is None:
        return x
    if isinstance(x, (list, tuple)):
        return [jsonable(i) for i in x]
    return str(x)


def main():
    model_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    fold = "--no-fold" not in sys.argv
    out.mkdir(parents=True, exist_ok=True)
    exe = paddle.static.Executor(paddle.CPUPlace())
    prog, feeds, fetches = paddle.static.load_inference_model(str(model_dir / "inference"), exe)
    scope = paddle.static.global_scope()

    def param(name):
        return np.array(scope.find_var(name).get_tensor()).astype(np.float32)

    ids = []
    nodes = []          # dicts
    consts = {}         # value id -> const
    pname = {}          # value id -> parameter name
    producer = {}       # value id -> node index
    for op in prog.global_block().ops:
        nm = op.name()
        attrs = op.attrs()
        if nm == "builtin.parameter":
            pname[val_id(op.result(0), ids)] = attrs["parameter_name"]
            continue
        if nm in ("pd_op.full", "pd_op.full_int_array"):
            v = attrs["value"]
            consts[val_id(op.result(0), ids)] = jsonable(v)
            continue
        ins = []
        for i in range(op.num_operands()):
            u = val_id(op.operand_source(i), ids)
            ins.append({"param": pname[u]} if u in pname else {"const": consts[u]} if u in consts else u)
        outs = [val_id(op.result(i), ids) for i in range(op.num_results())]
        keep = {k: jsonable(v) for k, v in attrs.items() if k not in ("stop_gradient", "place", "persistable", "trainable", "need_clip", "is_parameter", "is_distributed", "struct_name")}
        nodes.append({"op": nm.replace("pd_op.", "").replace("builtin.", ""), "in": ins, "out": outs, "attrs": keep, "struct": jsonable(attrs.get("struct_name", ""))})
        for o in outs:
            producer[o] = len(nodes) - 1

    uses = collections.Counter()
    for n in nodes:
        for i in n["in"]:
            if isinstance(i, str):
                uses[i] += 1
    # (builtin.combine results are used through their node, counted above)

    tensors = {}
    report = []
    max_err = 0.0
    checks = []
    folded = 0
    dead = set()
    for idx, n in enumerate(nodes):
        if n["op"] != "batch_norm_":
            continue
        x, mean, var, gamma, beta = n["in"][0], n["in"][1]["param"], n["in"][2]["param"], n["in"][3]["param"], n["in"][4]["param"]
        eps = float(n["attrs"]["epsilon"])
        s = param(gamma) / np.sqrt(param(var) + eps)
        t = param(beta) - param(mean) * s
        pi = producer.get(x)
        if fold and pi is not None and nodes[pi]["op"] in ("conv2d", "depthwise_conv2d") and uses[x] == 1 and nodes[pi]["in"][1].get("param") if pi is not None and isinstance(nodes[pi]["in"][1], dict) else False:
            cv = nodes[pi]
            wname = cv["in"][1]["param"]
            w = param(wname)
            base = wname.rsplit(".", 1)[0]
            tensors[base + ".weight"] = (w * s.reshape(-1, 1, 1, 1)).astype(np.float32)
            tensors[base + ".bias"] = t.astype(np.float32)
            checks.append((cv["attrs"], w, tensors[base + ".weight"], tensors[base + ".bias"], param(mean), param(var), param(gamma), param(beta), eps))
            cv["in"] = [cv["in"][0], {"param": base + ".weight"}, {"param": base + ".bias"}]
            cv["out"] = [n["out"][0]]   # the conv now produces the BN output
            producer[n["out"][0]] = pi
            dead.add(idx)
            folded += 1
        else:
            base = gamma.rsplit(".", 1)[0]
            tensors[base + ".scale"] = s.astype(np.float32)
            tensors[base + ".shift"] = t.astype(np.float32)
            n["op"] = "affine"
            n["in"] = [x, {"param": base + ".scale"}, {"param": base + ".shift"}]
            n["out"] = [n["out"][0]]
            n["attrs"] = {"data_format": n["attrs"].get("data_format", "NCHW")}
    nodes = [n for i, n in enumerate(nodes) if i not in dead]
    # the remaining parameters, unchanged (conv weights that were folded are replaced above)
    used = {i["param"] for n in nodes for i in n["in"] if isinstance(i, dict) and "param" in i}
    for p in sorted(used):
        if p not in tensors:
            tensors[p] = param(p)
    save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, str(out / "model.safetensors"))
    json.dump({"inputs": list(feeds), "outputs": [val_id(f, ids) for f in fetches], "nodes": nodes}, open(out / "graph.json", "w"), ensure_ascii=False)

    # fold check (dygraph): conv + batch_norm on random input against the folded conv
    paddle.disable_static()
    import paddle.nn.functional as Fn
    for a, w, wf, bf, mean_, var_, gamma_, beta_, eps in checks:
        g = int(a.get("groups", 1))
        xin = paddle.to_tensor(np.random.default_rng(0).standard_normal((1, w.shape[1] * g, 17, 19)).astype(np.float32))
        kw = dict(stride=a["strides"], padding=a["paddings"], dilation=a["dilations"], groups=g)
        ref = Fn.batch_norm(Fn.conv2d(xin, paddle.to_tensor(w), **kw), paddle.to_tensor(mean_), paddle.to_tensor(var_),
                            paddle.to_tensor(gamma_), paddle.to_tensor(beta_), training=False, epsilon=eps).numpy()
        got = Fn.conv2d(xin, paddle.to_tensor(wf), paddle.to_tensor(bf), **kw).numpy()
        max_err = max(max_err, float(np.abs(ref - got).max() / (np.abs(ref).max() + 1e-9)))
    conv = collections.Counter()
    ops = collections.Counter(n["op"] for n in nodes)
    for n in nodes:
        if n["op"] in ("conv2d", "depthwise_conv2d", "conv2d_transpose"):
            w = tensors[n["in"][1]["param"]]
            a = n["attrs"]
            conv[(n["op"], w.shape[1] * int(a.get("groups", 1)), w.shape[0], w.shape[2], w.shape[3], tuple(a["strides"]), tuple(a["paddings"]), int(a.get("groups", 1)))] += 1
    with open(out / "inventory.txt", "w") as f:
        f.write(f"folded BN: {folded}; max relative fold error {max_err:.2e}; tensors {len(tensors)}\nops: {dict(ops)}\n")
        f.write("conv (op, cin, cout, kh, kw, strides, paddings, groups): count\n")
        for k, c in sorted(conv.items(), key=lambda kv: -kv[1]):
            f.write(f"  {k}: {c}\n")
    print(f"{model_dir.name}: nodes {len(nodes)}, folded BN {folded}, tensors {len(tensors)}, max rel fold err {max_err:.2e}")


if __name__ == "__main__":
    main()