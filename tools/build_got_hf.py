"""Prepare the got-ocr2-hf model dir (LM safetensors + tokenizer.json)
from the stock GOT-OCR2 checkpoint and a Qwen2.5 tokenizer.json base.

The NPU vision service expects (spec primary_dir):
  - model.safetensors with keys under `language_model.model.*`
    (layers / embed_tokens / norm), tied LM head (no lm_head), and
  - tokenizer.json whose model.vocab/merges are the Qwen2 tiktoken BPE
    (Qwen/Qwen2.5-0.5B tokenizer.json, vocab ids 0..151642 verified
    byte-identical to GOT's qwen.tiktoken ranks) plus GOT added_tokens:
    <|endoftext|>=151643, <|im_start|>=151644, <|im_end|>=151645,
    <|extra_0..204|>=151646..151850, <ref>=151851, </ref>=151852,
    <box>=151853, </box>=151854, <quad>=151855, </quad>=151856,
    <img>=151857, </img>=151858, <imgpad>=151859 (total vocab 151860).

Usage:
  python build_got_hf.py <got_checkpoint_dir> <qwen25_tokenizer_json> <out_dir>
"""
import json
import os
import sys

from safetensors.torch import load_file, save_file

CKPT = sys.argv[1]
BASE_TOK = sys.argv[2]
OUTDIR = sys.argv[3]
os.makedirs(OUTDIR, exist_ok=True)

sd = load_file(os.path.join(CKPT, "model.safetensors"))
out = {}
for k, v in sd.items():
    if k.startswith("model.vision_tower") or k.startswith("model.mm_projector"):
        continue
    if k == "lm_head.weight":
        continue  # tied embeddings
    if k.startswith("model.layers.") or k in ("model.embed_tokens.weight",
                                               "model.norm.weight"):
        out["language_model." + k] = v
print("LM tensors:", len(out))
save_file(out, os.path.join(OUTDIR, "model.safetensors"),
          metadata={"format": "pt"})
del sd, out

base = json.load(open(BASE_TOK, encoding="utf-8"))
vocab = base["model"]["vocab"]
merges = base["model"]["merges"]
assert len(vocab) == 151643 and max(vocab.values()) == 151642, len(vocab)

IMAGE_ST = ["<ref>", "</ref>", "<box>", "</box>", "<quad>", "</quad>",
            "<img>", "</img>", "<imgpad>"]
SPECIALS = (["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
            + [f"<|extra_{i}|>" for i in range(205)] + IMAGE_ST)
added = [{
    "id": 151643 + idx,
    "content": content,
    "single_word": False,
    "lstrip": False,
    "rstrip": False,
    "normalized": False,
    "special": True,
} for idx, content in enumerate(SPECIALS)]

tok = {"version": "1.0",
       "model": {"type": "BPE", "vocab": vocab, "merges": merges},
       "added_tokens": added}
with open(os.path.join(OUTDIR, "tokenizer.json"), "w", encoding="utf-8") as f:
    json.dump(tok, f, ensure_ascii=False)
print("written:", OUTDIR, sorted(os.listdir(OUTDIR)))
