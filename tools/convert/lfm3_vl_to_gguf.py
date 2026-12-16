#!/usr/bin/env python3
"""Convert LFM3-VL-2B (HF safetensors) to MBufo GGUF: text + mmproj.

usage:
  lfm3_vl_to_gguf.py <model_dir> <out_text.gguf> <out_mmproj.gguf>

The HF checkpoint ships language_model.* (24 layers: gated short-conv,
full attention, sliding attention), vision_tower.* (14 mixed layers +
patchifier) and multi_modal_projector.*. This script exports both halves:

- text GGUF, architecture `lfm3`: tensor names follow the llama.cpp `blk.N.*`
  convention (token_embd, attn_norm / post_attention_norm / ffn_norm /
  post_ffn_norm, ssm_in / ssm_conv1d / ssm_out for conv layers,
  attn_q/k/v/output + attn_gate + attn_q_norm/k_norm for attention layers,
  ffn_gate=w1 / ffn_up=w3 / ffn_down=w2, output_norm). Weights and norms
  are stored F32; the loader narrows matrices to F16 on device.
  `lfm3.layer_types` records the per-layer kind strings
  ("conv" | "full_attention" | "sliding_attention") from the config.
- mmproj GGUF, architecture `clip`, projector_type `lfm3_merger`: vision
  tensors under `v.blk.N.*` (ln1/ln2, attn_qkv fused? no — kept separate as
  attn_q/k/v/out to match the mmproj shape checks), conv layers as
  `conv_in`/`spatial_conv`/`conv_out`, patchifier as `v.patch_embd.weight`
  (+ `.1` second temporal half, split like Qwen mmproj), projector as
  `mm.0`/`mm.2` with its LayerNorm as `mm.norm`.

Only torch + gguf + safetensors are needed. Tokenizer keys are written from
the checkpoint's own tokenizer.json (LFM3 has its own 128k vocabulary).
"""
import json
import sys

import numpy as np
import torch
from gguf import GGUFWriter, GGUFValueType as VT
from safetensors import safe_open

ARCH = "lfm3"


def put(w, name, tensor):
    """HF [out, in] -> GGUF [in, out]: the gguf writer reverses the numpy
    shape when writing dims, so pass the HF array unchanged in C order."""
    t = tensor.detach().to(torch.float32) if tensor.dtype != torch.float32 else tensor
    w.add_tensor(name, t.numpy().copy())


def put_f32(w, name, tensor):
    t = tensor.detach().float()
    w.add_tensor(name, t.numpy().copy())


def main():
    model_dir, out_text, out_mmproj = sys.argv[1:4]
    cfg = json.load(open(model_dir + "/config.json"))
    tc = cfg["text_config"]
    vc = cfg["vision_config"]
    layer_types = tc["layer_types"]
    n_layers = tc["num_hidden_layers"]

    def get(hf, name):
        return hf.get_tensor(name)

    # ------------------------------------------------------------ text half
    with safe_open(model_dir + "/model.safetensors", framework="pt") as hf:
        def T(name):
            return get(hf, name)

        w = GGUFWriter(out_text, ARCH)
        w.add_name("LFM3-VL-2B")
        w.add_description("LFM3-VL-2B language model (converted from HF safetensors)")
        w.add_context_length(tc["max_position_embeddings"])
        w.add_embedding_length(tc["hidden_size"])
        w.add_block_count(n_layers)
        w.add_feed_forward_length(tc["intermediate_size"])
        w.add_head_count(tc["num_attention_heads"])
        w.add_head_count_kv(tc["num_key_value_heads"])
        w.add_layer_norm_rms_eps(tc["norm_eps"])
        w.add_key_value("lfm3.head_dim", tc["head_dim"], VT.UINT32)
        w.add_key_value("lfm3.sandwich_norm", True, VT.BOOL)
        w.add_key_value("lfm3.sliding_window", tc["sliding_window"], VT.UINT32)
        w.add_key_value("lfm3.conv_kernel", tc["conv_L_cache"], VT.UINT32)
        w.add_key_value("lfm3.layer_types", layer_types, VT.ARRAY, sub_type=VT.STRING)
        w.add_key_value("lfm3.rope.full_theta", tc["rope_parameters"]["full_attention"]["rope_theta"], VT.FLOAT32)
        w.add_key_value("lfm3.rope.full_partial", tc["rope_parameters"]["full_attention"]["partial_rotary_factor"], VT.FLOAT32)
        w.add_key_value("lfm3.rope.sliding_theta", float(tc["rope_parameters"]["sliding_attention"]["rope_theta"]), VT.FLOAT32)

        tok = json.load(open(model_dir + "/tokenizer.json"))
        vocab = tok["model"]["vocab"]  # token string -> id
        merges = tok["model"].get("merges", [])
        added = {t["content"]: t for t in tok.get("added_tokens", [])}
        by_id = sorted(vocab.items(), key=lambda kv: kv[1])
        tokens = [t for t, _ in by_id]
        # Pad to full vocab with added tokens in id slots.
        vocab_size = tc["vocab_size"]
        full = [""] * vocab_size
        for t, i in by_id:
            full[i] = t
        for t in added.values():
            full[t["id"]] = t["content"]
        w.add_tokenizer_model("llama")
        w.add_token_list(full)
        w.add_token_types([1] * vocab_size)
        w.add_token_merges([m if isinstance(m, str) else " ".join(m) for m in merges])
        w.add_bos_token_id(tc["bos_token_id"])
        w.add_eos_token_id(tc["eos_token_id"])
        w.add_pad_token_id(tc["pad_token_id"])

        # Embedding table: HF [vocab, hidden]; the writer reverses dims,
        # so pass it unchanged (gguf dims become [hidden, vocab]).
        put(w, "token_embd.weight",
            T("model.language_model.embed_tokens.weight"))
        put_f32(w, "output_norm.weight", T("model.language_model.embedding_norm.weight"))

        for i in range(n_layers):
            p = f"model.language_model.layers.{i}."
            gp = f"blk.{i}."
            put_f32(w, gp + "attn_norm.weight", T(p + "operator_norm.weight"))
            put_f32(w, gp + "ffn_norm.weight", T(p + "ffn_norm.weight"))
            put_f32(w, gp + "post_attention_norm.weight", T(p + "post_operator_norm.weight"))
            put_f32(w, gp + "post_ffn_norm.weight", T(p + "post_ffn_norm.weight"))
            # FeedForward: w2(silu(w1(x)) * w3(x)) -> gate=w1, up=w3, down=w2
            put(w, gp + "ffn_gate.weight", T(p + "feed_forward.w1.weight"))
            put(w, gp + "ffn_up.weight", T(p + "feed_forward.w3.weight"))
            put(w, gp + "ffn_down.weight", T(p + "feed_forward.w2.weight"))
            kind = layer_types[i]
            if kind == "conv":
                put(w, gp + "ssm_in.weight", T(p + "conv.in_proj.weight"))
                # HF depthwise conv weight [2048, 1, 7] -> numpy [7, 2048]:
                # tap-major rows; the writer reverses it to gguf [2048, 7].
                cwv = T(p + "conv.conv.weight").float()
                w.add_tensor(gp + "ssm_conv1d.weight",
                             cwv.numpy().reshape(2048, 7).T.copy())
                put(w, gp + "ssm_out.weight", T(p + "conv.out_proj.weight"))
            else:
                put(w, gp + "attn_q.weight", T(p + "self_attn.q_proj.weight"))
                put(w, gp + "attn_k.weight", T(p + "self_attn.k_proj.weight"))
                put(w, gp + "attn_v.weight", T(p + "self_attn.v_proj.weight"))
                put(w, gp + "attn_output.weight", T(p + "self_attn.o_proj.weight"))
                put(w, gp + "attn_gate.weight", T(p + "self_attn.gate_proj.weight"))
                put_f32(w, gp + "attn_q_norm.weight", T(p + "self_attn.q_norm.weight"))
                put_f32(w, gp + "attn_k_norm.weight", T(p + "self_attn.k_norm.weight"))

        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        print(f"text -> {out_text}")

    # ---------------------------------------------------------- mmproj half
    with safe_open(model_dir + "/model.safetensors", framework="pt") as hf:
        def T(name):
            return get(hf, name)

        m = GGUFWriter(out_mmproj, "clip")
        m.add_name("LFM3-VL-2B mmproj")
        m.add_key_value("general.type", "mmproj", VT.STRING)
        m.add_key_value("clip.has_vision_encoder", True, VT.BOOL)
        m.add_key_value("clip.use_gelu", True, VT.BOOL)
        m.add_key_value("clip.projector_type", "lfm3_merger", VT.STRING)
        m.add_key_value("clip.vision.projection_dim", tc["hidden_size"], VT.UINT32)
        m.add_key_value("clip.vision.patch_size", vc["patch_size"], VT.UINT32)
        m.add_key_value("clip.vision.embedding_length", vc["hidden_size"], VT.UINT32)
        m.add_key_value("clip.vision.feed_forward_length", vc["intermediate_size"], VT.UINT32)
        m.add_key_value("clip.vision.block_count", vc["num_hidden_layers"], VT.UINT32)
        m.add_key_value("clip.vision.attention.head_count", vc["num_attention_heads"], VT.UINT32)
        m.add_key_value("clip.vision.attention.head_count_kv", vc["num_key_value_heads"], VT.UINT32)
        m.add_key_value("clip.vision.attention.head_dim", vc["hidden_size"] // vc["num_attention_heads"], VT.UINT32)
        m.add_key_value("clip.vision.spatial_merge_size", vc["spatial_merge_size"], VT.UINT32)
        m.add_key_value("clip.vision.temporal_patch_size", vc["temporal_patch_size"], VT.UINT32)
        m.add_key_value("clip.vision.image_size", 0, VT.UINT32)  # dynamic smart_resize
        m.add_key_value("clip.vision.attention.layer_norm_epsilon", vc["norm_eps"], VT.FLOAT32)
        m.add_key_value("clip.vision.image_mean", [0.5, 0.5, 0.5], VT.ARRAY, sub_type=VT.FLOAT64)
        m.add_key_value("clip.vision.image_std", [0.5, 0.5, 0.5], VT.ARRAY, sub_type=VT.FLOAT64)
        m.add_key_value("clip.vision.layer_types", vc["layer_types"], VT.ARRAY, sub_type=VT.STRING)
        m.add_key_value("clip.vision.conv_kernel_size", vc["conv_kernel_size"], VT.UINT32)
        m.add_key_value("clip.vision.rope_theta", float(vc["rope_parameters"]["rope_theta"]), VT.FLOAT32)

        # Patchifier [1024, 1536] with K = [C, T, Ph, Pw] -> split temporal
        # halves into .weight / .weight.1. Keep each half in HF native
        # [hidden, 768] C-order; the writer reverses dims to gguf
        # [768, hidden] with rows = hidden, which is exactly the GEMM
        # layout the HIP vision encoder consumes. (The previous
        # transposed [768, hidden] numpy payload scrambled every row.)
        pw = T("model.vision_tower.patchifier.weight").float()  # [1024, 3*2*16*16]
        pw = pw.reshape(1024, 3, 2, 16, 16)
        for t in (0, 1):
            half = pw[:, :, t].reshape(1024, 3 * 256).contiguous()  # [1024, 768]
            name = "v.patch_embd.weight" if t == 0 else "v.patch_embd.weight.1"
            m.add_tensor(name, half.numpy().copy())
        put_f32(m, "v.embedding_norm.weight", T("model.vision_tower.embedding_norm.weight"))

        for i in range(vc["num_hidden_layers"]):
            p = f"model.vision_tower.layers.{i}."
            gp = f"v.blk.{i}."
            put_f32(m, gp + "ln1.weight", T(p + "operator_norm.weight"))
            put_f32(m, gp + "ln2.weight", T(p + "ffn_norm.weight"))
            put(m, gp + "ffn_gate.weight", T(p + "feed_forward.w1.weight"))
            put(m, gp + "ffn_up.weight", T(p + "feed_forward.w3.weight"))
            put(m, gp + "ffn_down.weight", T(p + "feed_forward.w2.weight"))
            kind = vc["layer_types"][i]
            if kind == "conv":
                put(m, gp + "conv_in.weight", T(p + "conv.in_proj.weight"))
                # HF [1024, 1, 3, 3]; write [1024, 9] channel-major so the
                # writer reverses dims to gguf [1024, 3, 3] with
                # w[c, tap] rows intact for the spatial kernel.
                sw = T(p + "conv.spatial_conv.weight").float()
                m.add_tensor(gp + "spatial_conv.weight",
                             sw.numpy().reshape(1024, 9).copy())
                put(m, gp + "conv_out.weight", T(p + "conv.out_proj.weight"))
            else:
                put(m, gp + "attn_q.weight", T(p + "self_attn.q_proj.weight"))
                put(m, gp + "attn_k.weight", T(p + "self_attn.k_proj.weight"))
                put(m, gp + "attn_v.weight", T(p + "self_attn.v_proj.weight"))
                put(m, gp + "attn_output.weight", T(p + "self_attn.out_proj.weight"))
                put_f32(m, gp + "attn_q_norm.weight", T(p + "self_attn.q_layernorm.weight"))
                put_f32(m, gp + "attn_k_norm.weight", T(p + "self_attn.k_layernorm.weight"))

        pr = "model.multi_modal_projector."
        put_f32(m, "mm.norm.weight", T(pr + "layer_norm.weight"))
        put_f32(m, "mm.norm.bias", T(pr + "layer_norm.bias"))
        put(m, "mm.0.weight", T(pr + "linear_1.weight"))
        put_f32(m, "mm.0.bias", T(pr + "linear_1.bias"))
        put(m, "mm.2.weight", T(pr + "linear_2.weight"))
        put_f32(m, "mm.2.bias", T(pr + "linear_2.bias"))

        m.write_header_to_file()
        m.write_kv_data_to_file()
        m.write_tensors_to_file()
        m.close()
        print(f"mmproj -> {out_mmproj}")


if __name__ == "__main__":
    main()
