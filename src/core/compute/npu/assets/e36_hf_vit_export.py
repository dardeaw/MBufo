"""Export a HuggingFace ViT-style vision tower (SigLIP, InternViT) to graph.json + model.safetensors in the op
vocabulary of PaddleGraphRunner, and write a PyTorch reference output for the same input.

  CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= python3 e36_hf_vit_export.py siglip <out_dir> [--base|--so400m]
Weights are random (seeded) unless --pretrained <path> is given: the export is a structural/numerical gate of the
engine against transformers, not an accuracy test."""
import json, sys, os
import numpy as np
os.environ.setdefault("CUDA_VISIBLE_DEVICES", ""); os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
import torch
from safetensors.numpy import save_file


class G:
    def __init__(self): self.nodes = []; self.params = {}; self.n = 0
    def var(self): self.n += 1; return f"v{self.n}"
    def param(self, name, t): self.params[name] = np.ascontiguousarray(t.detach().cpu().numpy().astype(np.float32)); return {"param": name}
    def op(self, op, ins, attrs=None, nout=1):
        outs = [self.var() for _ in range(nout)]
        self.nodes.append({"op": op, "in": ins, "out": outs, "attrs": attrs or {}, "struct": ""})
        return outs[0] if nout == 1 else outs
    def c(self, v): return {"const": v}
    def linear(self, x, lin, name):
        y = self.op("matmul", [x, self.param(name + ".w", lin.weight.t())], {"transpose_x": False, "transpose_y": False})
        return self.op("add", [y, self.param(name + ".b", lin.bias)]) if lin.bias is not None else y
    def ln(self, x, ln, name, eps):
        return self.op("layer_norm", [x, self.param(name + ".w", ln.weight), self.param(name + ".b", ln.bias)], {"begin_norm_axis": 2, "epsilon": eps}, nout=3)[0]
    def heads(self, x, T, H, D):  # [1,T,H*D] -> [1,H,T,D]
        return self.op("transpose", [self.op("reshape", [x, self.c([0, T, H, D])])], {"perm": [0, 2, 1, 3]})
    def save(self, out, inputs, outputs):
        os.makedirs(out, exist_ok=True)
        for o in outputs: self.nodes.append({"op": "fetch", "in": [o], "out": [self.var()], "attrs": {}, "struct": ""})
        json.dump({"nodes": self.nodes, "inputs": inputs, "outputs": outputs}, open(f"{out}/graph.json", "w"))
        save_file(self.params, f"{out}/model.safetensors")


def export_siglip(out, preset):
    from transformers import SiglipVisionConfig, SiglipVisionModel
    cfg = dict(base=dict(hidden_size=768, intermediate_size=3072, num_hidden_layers=12, num_attention_heads=12, image_size=224, patch_size=16),
               so400m=dict(hidden_size=1152, intermediate_size=4304, num_hidden_layers=27, num_attention_heads=16, image_size=384, patch_size=14),
               tiny=dict(hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4, image_size=64, patch_size=16))[preset]
    torch.manual_seed(0)
    pre = os.environ.get("PRETRAINED_DIR")
    if pre:
        m = SiglipVisionModel.from_pretrained(pre, torch_dtype=torch.float32).eval()
        cfg = dict(hidden_size=m.config.hidden_size, num_attention_heads=m.config.num_attention_heads, image_size=m.config.image_size, patch_size=m.config.patch_size)
    else:
        m = SiglipVisionModel(SiglipVisionConfig(**cfg, layer_norm_eps=1e-6, hidden_act="gelu_pytorch_tanh")).eval()
    v = getattr(m, 'vision_model', m)
    C, H, S, P = cfg["hidden_size"], cfg["num_attention_heads"], cfg["image_size"], cfg["patch_size"]
    D = C // H; T = (S // P) ** 2; eps = 1e-6
    g = G()
    x = g.op("data", [], {"shape": [-1, 3, S, S], "name": "x"})
    pe = v.embeddings.patch_embedding
    h = g.op("conv2d", [x, g.param("patch.w", pe.weight), g.param("patch.b", pe.bias)], {"strides": [P, P], "paddings": [0, 0], "dilations": [1, 1], "groups": 1, "padding_algorithm": "EXPLICIT"})
    h = g.op("transpose", [g.op("flatten", [h], {"start_axis": 2, "stop_axis": 3})], {"perm": [0, 2, 1]})
    h = g.op("add", [h, g.param("pos", v.embeddings.position_embedding.weight[None])])
    for i, L in enumerate(v.encoder.layers):
        n = f"l{i}"
        a = g.ln(h, L.layer_norm1, n + ".ln1", eps)
        q = g.linear(a, L.self_attn.q_proj, n + ".q"); k = g.linear(a, L.self_attn.k_proj, n + ".k"); vv = g.linear(a, L.self_attn.v_proj, n + ".v")
        o = g.op("sdpa", [q, k, vv], {"heads": H, "head_dim": D})
        h = g.op("add", [h, g.linear(o, L.self_attn.out_proj, n + ".o")])
        a = g.ln(h, L.layer_norm2, n + ".ln2", eps)
        a = g.op("gelu", [g.linear(a, L.mlp.fc1, n + ".fc1")], {"approximate": True})
        h = g.op("add", [h, g.linear(a, L.mlp.fc2, n + ".fc2")])
    h = g.ln(h, v.post_layernorm, "post", eps)
    # attention-pooling head: one probe query attends over the tokens
    hd = v.head
    ipw, ipb = hd.attention.in_proj_weight, hd.attention.in_proj_bias
    def proj(inp, j, name):
        y = g.op("matmul", [inp, g.param(f"head.{name}.w", ipw[j * C:(j + 1) * C].t())], {"transpose_x": False, "transpose_y": False})
        return g.op("add", [y, g.param(f"head.{name}.b", ipb[j * C:(j + 1) * C])])
    q = g.heads(proj(g.param("head.probe", hd.probe), 0, "q"), 1, H, D)
    k = g.heads(proj(h, 1, "k"), T, H, D); vv = g.heads(proj(h, 2, "v"), T, H, D)
    s = g.op("scale", [g.op("matmul", [q, g.op("transpose", [k], {"perm": [0, 1, 3, 2]})], {"transpose_x": False, "transpose_y": False}), g.c(D ** -0.5)], {"bias": 0.0})
    ctx = g.op("matmul", [g.op("softmax", [s], {"axis": -1}), vv], {"transpose_x": False, "transpose_y": False})
    ctx = g.op("reshape", [g.op("transpose", [ctx], {"perm": [0, 2, 1, 3]}), g.c([0, 1, C])])
    a = g.linear(ctx, hd.attention.out_proj, "head.o")
    r = a
    a = g.ln(a, hd.layernorm, "head.ln", eps)
    a = g.op("gelu", [g.linear(a, hd.mlp.fc1, "head.fc1")], {"approximate": True})
    pooled = g.op("add", [r, g.linear(a, hd.mlp.fc2, "head.fc2")])
    pooled = g.op("reshape", [pooled, g.c([0, C])])
    g.save(out, ["x"], [pooled, h])
    xin = torch.randn(1, 3, S, S, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        o = m(pixel_values=xin)
    xin.numpy().astype(np.float32).tofile(f"{out}/in.bin")
    np.concatenate([o.pooler_output.numpy().ravel(), o.last_hidden_state.numpy().ravel()]).astype(np.float32).tofile(f"{out}/ref.bin")
    print("siglip", preset, "tokens", T, "pooled", tuple(o.pooler_output.shape), "hidden", tuple(o.last_hidden_state.shape), "input", (3, S, S))


def load_internvl_hf(pre):
    """Original-format InternVL2.5 checkpoint (vision_model / mlp1 / language_model) -> transformers InternVLForConditionalGeneration."""
    import json
    from transformers import InternVLConfig, InternVLForConditionalGeneration
    from safetensors.torch import load_file
    c = json.load(open(pre + "/config.json")); vc, lc = c["vision_config"], c["llm_config"]
    cfg = InternVLConfig(vision_config=dict(hidden_size=vc["hidden_size"], intermediate_size=vc["intermediate_size"], num_hidden_layers=vc["num_hidden_layers"],
                                            num_attention_heads=vc["num_attention_heads"], image_size=[vc["image_size"]] * 2, patch_size=[vc["patch_size"]] * 2, use_qk_norm=False,
                                            attention_bias=True, layer_norm_eps=vc["layer_norm_eps"], hidden_act="gelu", norm_type="layer_norm"),
                         text_config=dict(model_type="qwen2", hidden_size=lc["hidden_size"], intermediate_size=lc["intermediate_size"], num_hidden_layers=lc["num_hidden_layers"],
                                          num_attention_heads=lc["num_attention_heads"], num_key_value_heads=lc["num_key_value_heads"], vocab_size=lc["vocab_size"],
                                          rms_norm_eps=lc["rms_norm_eps"], rope_theta=lc["rope_theta"], tie_word_embeddings=False, max_position_embeddings=lc["max_position_embeddings"]),
                         downsample_ratio=c["downsample_ratio"], image_token_id=151667, vision_feature_layer=-1, vision_feature_select_strategy="default", tie_word_embeddings=False)
    sd = load_file(pre + "/model.safetensors"); out = {}
    for k, v in sd.items():
        v = v.float()
        if k.startswith("vision_model."):
            r = k[len("vision_model."):]
            r = (r.replace("embeddings.class_embedding", "embeddings.cls_token").replace("embeddings.patch_embedding", "embeddings.patch_embeddings.projection")
                  .replace("embeddings.position_embedding", "embeddings.position_embeddings").replace("encoder.layers.", "encoder.layer.")
                  .replace(".norm1.", ".layernorm_before.").replace(".norm2.", ".layernorm_after.").replace(".attn.proj.", ".attention.projection_layer.")
                  .replace(".ls1", ".lambda_1").replace(".ls2", ".lambda_2"))
            if ".attn.qkv." in r:
                base = r.split(".attn.qkv.")[0] + ".attention."; kind = r.split(".attn.qkv.")[1]
                C = v.shape[0] // 3
                for j, nm in enumerate(["q_proj", "k_proj", "v_proj"]): out["model.vision_tower." + base + nm + "." + kind] = v[j * C:(j + 1) * C]
                continue
            out["model.vision_tower." + r] = v
        elif k.startswith("mlp1."):
            r = k[5:]; idx = r[0]
            nm = {"0": "layer_norm", "1": "linear_1", "3": "linear_2"}[idx]
            out["model.multi_modal_projector." + nm + r[1:]] = v
        elif k == "language_model.lm_head.weight": out["lm_head.weight"] = v
        elif k.startswith("language_model.model."): out["model.language_model." + k[len("language_model.model."):]] = v
        else: raise SystemExit("unmapped key " + k)
    m = InternVLForConditionalGeneration(cfg).eval()
    miss = m.load_state_dict(out, strict=False)
    print("internvl load: missing", [x for x in miss.missing_keys if "rotary" not in x][:5], "unexpected", miss.unexpected_keys[:5])
    return m


def export_internvl(out, preset):
    """InternViT (cls token, layer scale, pre-LN) + pixel shuffle + MLP projector = InternVL get_image_features."""
    from transformers import InternVLConfig, InternVLModel
    v = dict(tiny=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, image_size=[64, 64], patch_size=[16, 16], text_h=32),
             real=dict(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24, num_attention_heads=16, image_size=[448, 448], patch_size=[14, 14], text_h=896))[preset]
    th = v.pop("text_h")
    tc = dict(model_type="qwen2", hidden_size=th, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, vocab_size=100)
    cfg = InternVLConfig(vision_config=dict(**v, use_qk_norm=False, attention_bias=True, layer_norm_eps=1e-6), text_config=tc, downsample_ratio=0.5)
    torch.manual_seed(0)
    m = InternVLModel(cfg).eval()
    if os.environ.get('PRETRAINED_DIR'): m = load_internvl_hf(os.environ['PRETRAINED_DIR']).model.eval()
    vt = m.vision_tower
    C, H = v["hidden_size"], v["num_attention_heads"]; D = C // H
    S, P = v["image_size"][0], v["patch_size"][0]; g = S // P; T = g * g + 1; eps = 1e-6
    G_ = G()
    x = G_.op("data", [], {"shape": [-1, 3, S, S], "name": "x"})
    pj = vt.embeddings.patch_embeddings.projection
    h = G_.op("conv2d", [x, G_.param("patch.w", pj.weight), G_.param("patch.b", pj.bias)], {"strides": [P, P], "paddings": [0, 0], "dilations": [1, 1], "groups": 1, "padding_algorithm": "EXPLICIT"})
    h = G_.op("transpose", [G_.op("flatten", [h], {"start_axis": 2, "stop_axis": 3})], {"perm": [0, 2, 1]})
    cls = G_.param("cls", vt.embeddings.cls_token)
    h = G_.op("concat", [G_.op("combine", [cls, h]), G_.c(1.0)])
    h = G_.op("add", [h, G_.param("pos", vt.embeddings.position_embeddings)])
    def lin(x_, l, name):
        y = G_.op("matmul", [x_, G_.param(name + ".w", l.weight.t())], {"transpose_x": False, "transpose_y": False})
        return G_.op("add", [y, G_.param(name + ".b", l.bias)]) if l.bias is not None else y
    for i, L in enumerate(vt.encoder.layer):
        n = f"l{i}"
        a = G_.ln(h, L.layernorm_before, n + ".ln1", eps)
        at = L.attention
        o = G_.op("sdpa", [lin(a, at.q_proj, n + ".q"), lin(a, at.k_proj, n + ".k"), lin(a, at.v_proj, n + ".v")], {"heads": H, "head_dim": D})
        o = lin(o, at.projection_layer, n + ".o")
        h = G_.op("add", [G_.op("multiply", [o, G_.param(n + ".ls1", L.lambda_1)]), h])
        a = G_.ln(h, L.layernorm_after, n + ".ln2", eps)
        a = G_.op("gelu", [lin(a, L.mlp.fc1, n + ".fc1")], {"approximate": False})
        a = lin(a, L.mlp.fc2, n + ".fc2")
        h = G_.op("add", [G_.op("multiply", [a, G_.param(n + ".ls2", L.lambda_2)]), h])
    feats = G_.op("slice", [h, G_.c([1]), G_.c([T])], {"axes": [1], "decrease_axis": []})
    sp = G_.op("reshape", [feats, G_.c([0, g, g, -1])])
    sp = G_.op("reshape", [sp, G_.c([0, g, g // 2, -1])])
    sp = G_.op("transpose", [sp], {"perm": [0, 2, 1, 3]})
    sp = G_.op("reshape", [sp, G_.c([0, g // 2, g // 2, -1])])
    sp = G_.op("transpose", [sp], {"perm": [0, 2, 1, 3]})
    sp = G_.op("reshape", [sp, G_.c([0, -1, 4 * C])])
    pr = m.multi_modal_projector
    y = G_.ln(sp, pr.layer_norm, "proj.ln", pr.layer_norm.eps)
    y = G_.op("gelu", [lin(y, pr.linear_1, "proj.l1")], {"approximate": False})
    y = lin(y, pr.linear_2, "proj.l2")
    G_.save(out, ["x"], [y, h])
    xin = torch.randn(1, 3, S, S, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        o = m.get_image_features(pixel_values=xin, vision_feature_layer=-1, vision_feature_select_strategy="default")
        full = vt(pixel_values=xin).last_hidden_state
    xin.numpy().astype(np.float32).tofile(f"{out}/in.bin")
    np.concatenate([o.pooler_output.numpy().ravel(), full.numpy().ravel()]).astype(np.float32).tofile(f"{out}/ref.bin")
    print("internvl", preset, "tokens", T, "projected", tuple(o.pooler_output.shape), "input", (3, S, S))



def export_qwen3vl(out, preset):
    """Qwen3-VL vision tower for ONE image of a fixed grid: patch embed (conv3d as a matmul), interpolated position
    embedding and 2-D rotary tables baked as parameters, fused-qkv blocks, patch merger and the DeepStack mergers.
    Outputs: merged features [1, N/4, out_hidden] then the DeepStack features."""
    from transformers import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl import modeling_qwen3_vl as q
    cfgd = dict(tiny=dict(depth=4, hidden_size=128, intermediate_size=256, num_heads=4, out_hidden_size=64, num_position_embeddings=64, deepstack_visual_indexes=[1, 2], grid=(1, 8, 8)),
                real=dict(depth=24, hidden_size=1024, intermediate_size=4096, num_heads=16, out_hidden_size=2048, num_position_embeddings=2304, deepstack_visual_indexes=[5, 11, 17], grid=(1, 28, 28)))[preset]
    grid = cfgd.pop("grid")
    cfg = Qwen3VLVisionConfig(in_channels=3, patch_size=16, temporal_patch_size=2, spatial_merge_size=2, hidden_act="gelu_pytorch_tanh", **cfgd)
    torch.manual_seed(0)
    pre = os.environ.get("PRETRAINED_DIR")
    if pre:  # real checkpoint, grid given as GRID="t,h,w" (patch counts)
        from transformers import Qwen3VLForConditionalGeneration
        vm = Qwen3VLForConditionalGeneration.from_pretrained(pre, torch_dtype=torch.float32).model.visual.eval()
        cfg = vm.config
        grid = tuple(int(x) for x in os.environ["GRID"].split(","))
    else:
        vm = q.Qwen3VLVisionModel(cfg).eval()
    C, H = cfg.hidden_size, cfg.num_heads; D = C // H; N = grid[0] * grid[1] * grid[2]; Kp = 3 * 2 * 16 * 16
    grid_thw = torch.tensor([list(grid)])
    patches = torch.randn(N, Kp, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        o = vm(hidden_states=patches, grid_thw=grid_thw)
        ii, iw = q.get_vision_interpolation_indices_and_weights(grid_thw, num_grid_per_side=vm.num_grid_per_side, mode=vm.interpolation_mode,
                                                                align_corners=vm.interpolation_align_corners, spatial_merge_size=cfg.spatial_merge_size, kwargs={})
        pos = (vm.pos_embed(ii) * iw[:, :, None]).sum(1)
        pid = q.get_vision_position_ids(grid_thw, vm.spatial_merge_size, kwargs={})
        cos, sin = vm.rotary_pos_emb(vm.patch_embed(patches), pid)
    g = G()
    x = g.op("data", [], {"shape": [1, N, Kp], "name": "x"})
    pe = vm.patch_embed.proj
    h = g.op("matmul", [x, g.param("patch.w", pe.weight.reshape(C, -1).t())], {"transpose_x": False, "transpose_y": False})
    h = g.op("add", [h, g.param("patch.b", pe.bias)])
    h = g.op("add", [h, g.param("pos", pos[None])])
    cosp, sinp = g.param("rope.cos", cos), g.param("rope.sin", sin)
    def lin(x_, l, name):
        y = g.op("matmul", [x_, g.param(name + ".w", l.weight.t())], {"transpose_x": False, "transpose_y": False})
        return g.op("add", [y, g.param(name + ".b", l.bias)]) if l.bias is not None else y
    def merger(x_, mg, name, post):
        if post:
            y = g.op("reshape", [x_, g.c([0, N // 4, 4 * C])]); y = g.ln(y, mg.norm, name + ".ln", 1e-6)
        else:
            y = g.ln(x_, mg.norm, name + ".ln", 1e-6); y = g.op("reshape", [y, g.c([0, N // 4, 4 * C])])
        y = g.op("gelu", [lin(y, mg.linear_fc1, name + ".fc1")], {"approximate": False})
        return lin(y, mg.linear_fc2, name + ".fc2")
    deep = []
    for i, blk in enumerate(vm.blocks):
        n = f"b{i}"
        a = g.ln(h, blk.norm1, n + ".ln1", 1e-6)
        qkv = lin(a, blk.attn.qkv, n + ".qkv")
        qq, kk, vv = [g.op("slice", [qkv, g.c([j * C]), g.c([(j + 1) * C])], {"axes": [2], "decrease_axis": []}) for j in range(3)]
        qq = g.op("rope", [qq, cosp, sinp], {"heads": H, "head_dim": D}); kk = g.op("rope", [kk, cosp, sinp], {"heads": H, "head_dim": D})
        o_ = g.op("sdpa", [qq, kk, vv], {"heads": H, "head_dim": D})
        h = g.op("add", [h, lin(o_, blk.attn.proj, n + ".proj")])
        a = g.ln(h, blk.norm2, n + ".ln2", 1e-6)
        a = g.op("gelu", [lin(a, blk.mlp.linear_fc1, n + ".fc1")], {"approximate": True})
        h = g.op("add", [h, lin(a, blk.mlp.linear_fc2, n + ".fc2")])
        if i in cfg.deepstack_visual_indexes:
            deep.append(merger(h, vm.deepstack_merger_list[cfg.deepstack_visual_indexes.index(i)], f"ds{i}", True))
    main = merger(h, vm.merger, "merger", False)
    g.save(out, ["x"], [main] + deep)
    patches.numpy().astype(np.float32).tofile(f"{out}/in.bin")
    np.concatenate([o.pooler_output.numpy().ravel()] + [f.numpy().ravel() for f in o.deepstack_features]).astype(np.float32).tofile(f"{out}/ref.bin")
    print("qwen3vl", preset, "patches", N, "merged", tuple(o.pooler_output.shape), "deepstack", len(o.deepstack_features), "input", (1, N, Kp))



def export_got(out, preset):
    """GOT-OCR2 vision tower (SAM ViTDet: window / global attention with decomposed rel-pos, neck) + conv projector."""
    from transformers import GotOcr2Config, GotOcr2Model
    from transformers.models.got_ocr2 import modeling_got_ocr2 as gm
    vcfg = dict(tiny=dict(num_hidden_layers=4, global_attn_indexes=[1, 3], hidden_size=64, mlp_dim=128, num_attention_heads=4, output_channels=32, image_size=128, patch_size=16, window_size=4),
                real=dict())[preset]
    th = 896 if preset == "real" else 32
    tc = dict(model_type="qwen2", hidden_size=th, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, vocab_size=100)
    torch.manual_seed(0)
    pre = os.environ.get("PRETRAINED_DIR")
    if pre:
        from transformers import GotOcr2ForConditionalGeneration
        m = GotOcr2ForConditionalGeneration.from_pretrained(pre, torch_dtype=torch.float32).model.eval()
    else:
        m = GotOcr2Model(GotOcr2Config(text_config=tc, vision_config=vcfg)).eval()
    with torch.no_grad():
      if not pre:  # random-initialised rel-pos / pos tables are tiny: scale them up so they matter
          # the stock config initialises with std 1e-10 (outputs ~0): re-draw every tensor with usable magnitudes
          for n_, p_ in m.named_parameters():
              if "language_model" in n_: continue
              if p_.ndim == 1 and ("layer_norm" in n_): p_.copy_(1 + 0.1 * torch.randn_like(p_))
              elif "rel_pos" in n_ or n_.endswith("pos_embed"): p_.normal_(0, 0.3)
              elif p_.ndim == 1: p_.normal_(0, 0.1)
              else: p_.normal_(0, 0.5 / (p_[0].numel() ** 0.5) * 2)
    vt, vc = m.vision_tower, m.vision_tower.config
    C, H, S, P, ws = vc.hidden_size, vc.num_attention_heads, vc.image_size, vc.patch_size, vc.window_size
    D = C // H; g_ = S // P
    g = G()
    def ln4(x, l, name):  # layer norm over the last axis of a logical [B,H,W,C] tensor
        return g.op("layer_norm", [x, g.param(name + ".w", l.weight), g.param(name + ".b", l.bias)], {"begin_norm_axis": 3, "epsilon": l.eps}, nout=3)[0]
    x = g.op("data", [], {"shape": [-1, 3, S, S], "name": "x"})
    pj = vt.patch_embed.projection
    h = g.op("conv2d", [x, g.param("patch.w", pj.weight), g.param("patch.b", pj.bias)], {"strides": [P, P], "paddings": [0, 0], "dilations": [1, 1], "groups": 1, "padding_algorithm": "EXPLICIT"})
    h = g.op("transpose", [h], {"perm": [0, 2, 3, 1]})
    h = g.op("add", [h, g.param("pos", vt.pos_embed)])
    for i, L in enumerate(vt.layers):
        n = f"l{i}"
        a = ln4(h, L.layer_norm1, n + ".ln1")
        win = L.window_size > 0
        if win:
            pad = (ws - g_ % ws) % ws; gp = g_ + pad
            if pad: a = g.op("pad", [a], {"pad_end": [0, pad, pad, 0]})
            a = g.op("reshape", [a, g.c([1, gp // ws, ws, gp // ws, ws, C])])
            a = g.op("transpose", [a], {"perm": [0, 1, 3, 2, 4, 5]})
            a = g.op("reshape", [a, g.c([-1, ws, ws, C])])
            q = ws
        else:
            q = g_
        at = L.attn
        qkv = g.linear(a, at.qkv, n + ".qkv")
        def rel(rp, k):
            L_ = 2 * k - 1
            r = torch.nn.functional.interpolate(rp.reshape(1, rp.shape[0], -1).transpose(1, 2), size=L_, mode="linear").reshape(-1, L_).permute(1, 0)
            idx = (torch.arange(k)[:, None] - torch.arange(k)[None, :] + (k - 1)).long()
            return r[idx]
        with torch.no_grad():
            rh, rw = rel(at.rel_pos_h, q), rel(at.rel_pos_w, q)
        o = g.op("sam_attn", [qkv, g.param(n + ".rh", rh), g.param(n + ".rw", rw)], {"heads": H, "scale": at.scale})
        o = g.linear(o, at.proj, n + ".proj")
        if win:
            o = g.op("reshape", [o, g.c([1, gp // ws, gp // ws, ws, ws, C])])
            o = g.op("transpose", [o], {"perm": [0, 1, 3, 2, 4, 5]})
            o = g.op("reshape", [o, g.c([1, gp, gp, C])])
            if pad:
                o = g.op("slice", [o, g.c([0]), g.c([g_])], {"axes": [1], "decrease_axis": []})
                o = g.op("slice", [o, g.c([0]), g.c([g_])], {"axes": [2], "decrease_axis": []})
        h = g.op("add", [h, o])
        a = ln4(h, L.layer_norm2, n + ".ln2")
        a = g.op("gelu", [g.linear(a, L.mlp.lin1, n + ".fc1")], {"approximate": False})
        h = g.op("add", [h, g.linear(a, L.mlp.lin2, n + ".fc2")])
    nk = vt.neck
    y = g.op("transpose", [h], {"perm": [0, 3, 1, 2]})
    y = g.op("conv2d", [y, g.param("neck.c1", nk.conv1.weight)], {"strides": [1, 1], "paddings": [0, 0], "dilations": [1, 1], "groups": 1, "padding_algorithm": "EXPLICIT"})
    y = g.op("transpose", [y], {"perm": [0, 2, 3, 1]}); y = ln4(y, nk.layer_norm1, "neck.ln1"); y = g.op("transpose", [y], {"perm": [0, 3, 1, 2]})
    y = g.op("conv2d", [y, g.param("neck.c2", nk.conv2.weight)], {"strides": [1, 1], "paddings": [1, 1], "dilations": [1, 1], "groups": 1, "padding_algorithm": "EXPLICIT"})
    y = g.op("transpose", [y], {"perm": [0, 2, 3, 1]}); y = ln4(y, nk.layer_norm2, "neck.ln2"); y = g.op("transpose", [y], {"perm": [0, 3, 1, 2]})
    neck = y
    pr = m.multi_modal_projector
    y = g.op("conv2d", [y, g.param("proj.c1", pr.conv_upsampler1.weight)], {"strides": [2, 2], "paddings": [1, 1], "dilations": [1, 1], "groups": 1, "padding_algorithm": "EXPLICIT"})
    y = g.op("conv2d", [y, g.param("proj.c2", pr.conv_upsampler2.weight)], {"strides": [2, 2], "paddings": [1, 1], "dilations": [1, 1], "groups": 1, "padding_algorithm": "EXPLICIT"})
    y = g.op("transpose", [g.op("flatten", [y], {"start_axis": 2, "stop_axis": 3})], {"perm": [0, 2, 1]})
    y = g.linear(y, pr.multimodal_projector, "proj.lin")
    g.save(out, ["x"], [y, neck])
    xin = torch.randn(1, 3, S, S, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        o = m.get_image_features(pixel_values=xin)
    xin.numpy().astype(np.float32).tofile(f"{out}/in.bin")
    np.concatenate([o.pooler_output.numpy().ravel(), o.last_hidden_state.numpy().ravel()]).astype(np.float32).tofile(f"{out}/ref.bin")
    print("got", preset, "projected", tuple(o.pooler_output.shape), "neck", tuple(o.last_hidden_state.shape), "input", (3, S, S))


if __name__ == "__main__":
    kind, out = sys.argv[1], sys.argv[2]
    if kind == "siglip": export_siglip(out, sys.argv[3].lstrip("-") if len(sys.argv) > 3 else "base")
    elif kind == "internvl": export_internvl(out, sys.argv[3].lstrip("-") if len(sys.argv) > 3 else "real")
    elif kind == "qwen3vl": export_qwen3vl(out, sys.argv[3].lstrip("-") if len(sys.argv) > 3 else "real")
    elif kind == "got": export_got(out, sys.argv[3].lstrip("-") if len(sys.argv) > 3 else "real")
    else: raise SystemExit("unknown model " + kind)