import pathlib, numpy as np, gguf
base = pathlib.Path(r"C:\Users\馮\AppData\Local\Temp\opencode\neutrino-local")
r = gguf.GGUFReader(str(base / "neutrino-2-draft.gguf"))
T = {t.name: t for t in r.tensors}
def meta(k):
    f = r.get_field(k)
    return f.contents() if f else None
def tensor(name):
    t = T[name]
    arr = np.asarray(t.data)
    # quantized matrices stored as blocks; dequantize by type name in tensor type
    return t
def f32(name):
    t = T[name]
    return np.asarray(t.data).astype(np.float32)
def mat(name):
    t = T[name]
    raw = np.asarray(t.data).reshape(-1).view(np.uint8)
    # determine ggml type from tensor type id via gguf constants on tensor object
    from gguf.constants import GGMLQuantizationType as Q
    tt = t.tensor_type
    if tt == Q.F32:
        return np.asarray(t.data).astype(np.float32)
    return gguf.quants.dequantize(raw, tt).astype(np.float32)

H = 2304; LAYERS = 3
eps = float(meta("dflash.attention.layer_norm_rms_epsilon"))
freq = float(meta("dflash.rope.freq_base"))
n_head = int(meta("dflash.attention.head_count")); n_kv = int(meta("dflash.attention.head_count_kv"))
hd = int(meta("dflash.attention.key_length"))
windows = [int(meta("dflash.attention.sliding_window")), int(meta("dflash.attention.sliding_window_global"))]
print("eps", eps, "freq", freq, "heads", n_head, n_kv, "hd", hd, "windows(min,max)", windows)
d2t = np.asarray(T["d2t"].data).reshape(-1).astype(np.int64)
print("d2t", d2t.shape, d2t.min(), d2t.max())

def rms(x, gamma=None):
    ms = np.mean(x * x, axis=-1, keepdims=True)
    y = x / np.sqrt(ms + eps)
    return y if gamma is None else y * gamma

def rope(x, pos):
    # x [..., n_head, hd], llama-style rotate-half pairs (even/odd interleaved via freqs per pair dim)
    half = hd // 2
    freqs = 1.0 / (freq ** (np.arange(half, dtype=np.float32) / half))  # [half]
    ang = pos[:, None] * freqs[None, :]  # [T,half]
    cos = np.cos(ang); sin = np.sin(ang)
    x1 = x[..., 0::2]; x2 = x[..., 1::2]
    # broadcast heads
    cos = cos[:, None, :]; sin = sin[:, None, :]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out

def silu(x): return x / (1.0 + np.exp(-x))

rng = np.random.default_rng(3)
n_ctx = 8
states = rng.standard_normal((n_ctx, 4, H)).astype(np.float32) * 0.5  # [tok, tap, h]
feats = rms(states)  # rms_norm no gamma, per (tok,tap) vector

def mix_cur(mix, norm_name):
    # mix [h,4]; cur[t] = sum_i feats[t,i]*mix[:,i]; then RMS norm with gamma
    cur = np.einsum('tih,ih->th', feats, mix)
    g = f32(norm_name) if norm_name else None
    return rms(cur, g)

first_state = mix_cur(f32("markov_ctx_mix.weight"), "markov_ctx_norm.weight")[-1]
ctx_K, ctx_V = [], []
for il in range(LAYERS):
    cur = mix_cur(f32(f"blk.{il}.ctx_mix.weight"), f"blk.{il}.ctx_norm.weight").T  # [h,T]
    K = (mat(f"blk.{il}.attn_k_ctx.weight").reshape(-1, H) @ cur).T.reshape(n_ctx, n_kv, hd)
    V = (mat(f"blk.{il}.attn_v_ctx.weight").reshape(-1, H) @ cur).T.reshape(n_ctx, n_kv, hd)
    K = rms(K, f32(f"blk.{i}.attn_k_ctx_norm.weight") if False else f32(f"blk.{il}.attn_k_ctx_norm.weight"))
    K = rope(K, np.arange(n_ctx))
    ctx_K.append(K); ctx_V.append(V)
print("ctx K shapes", [c.shape for c in ctx_K])

tok_embd = mat("token_embd.weight") if "token_embd.weight" in T else None
draft_embd = mat("draft_embd.weight").T  # stored [n_embd, n_vocab_draft]? get_rows uses rows per token -> handle below
print("draft_embd raw shape", draft_embd.shape)
# gguf matrix stored dims reversed: tensor data rows = vocab? For get_rows, weight is [vocab, embd] in ggml ne=[embd, vocab].
# mat() returns flattened dequant in stored order; reshape using tensor shape:
def mat2(name):
    t = T[name]
    raw = np.asarray(t.data).reshape(-1).view(np.uint8)
    from gguf.constants import GGMLQuantizationType as Q
    d = gguf.quants.dequantize(raw, t.tensor_type).astype(np.float32) if t.tensor_type != Q.F32 else np.asarray(t.data).astype(np.float32)
    dims = list(t.shape)  # ggml dims [ne0, ne1] reversed vs numpy
    return d.reshape(dims[1], dims[0]) if len(dims) == 2 else d

draft_embd = mat2("draft_embd.weight")  # [vocab_draft, h]
out_w = mat2("output.weight")
print("draft_embd", draft_embd.shape, "out_w", out_w.shape)

last_tok_restricted = 0
embd = draft_embd[last_tok_restricted]
rec = first_state.copy()
tok_norm_w = f32("token_embd_norm.weight"); tok_norm_b = f32("token_embd_norm.bias")
pos0 = n_ctx
tokens_out = []
for step in range(3):
    inpL = rms(embd[None, :], tok_norm_w)[0] + tok_norm_b + rec
    for il in range(LAYERS):
        cur = rms(inpL[None, :], f32(f"blk.{il}.attn_norm.weight"))[0]
        Qv = (mat2(f"blk.{il}.attn_q.weight") @ cur).reshape(n_head, hd)
        Kv = (mat2(f"blk.{il}.attn_k.weight") @ cur).reshape(n_kv, hd)
        Vv = (mat2(f"blk.{il}.attn_v.weight") @ cur).reshape(n_kv, hd)
        Qv = rope(rms(Qv, f32(f"blk.{il}.attn_q_norm.weight"))[None], np.array([pos0]))[0]
        Kv = rope(rms(Kv, f32(f"blk.{il}.attn_k_norm.weight"))[None], np.array([pos0]))[0]
        # full K/V: context + this step (simplified cache: context only + current)
        Kall = np.concatenate([ctx_K[il], Kv[None]], axis=0)  # [T+1,kv,hd]
        Vall = np.concatenate([ctx_V[il], Vv[None]], axis=0)
        # GQA repeat
        rep = n_head // n_kv
        Kexp = np.repeat(Kall, rep, axis=1); Vexp = np.repeat(Vall, rep, axis=1)
        sc = np.einsum('hd,thd->ht', Qv, Kexp) / np.sqrt(hd)
        sc = sc - sc.max(axis=1, keepdims=True); wts = np.exp(sc); wts /= wts.sum(axis=1, keepdims=True)
        attn = np.einsum('ht,thd->hd', wts, Vexp)
        cur2 = mat2(f"blk.{il}.attn_output.weight") @ attn.reshape(-1)
        ffn_inp = cur2 + inpL
        h1 = rms(ffn_inp[None, :], f32(f"blk.{il}.ffn_norm.weight"))[0]
        gate = mat2(f"blk.{il}.ffn_gate.weight") @ h1
        up = mat2(f"blk.{il}.ffn_up.weight") @ h1
        ffn = mat2(f"blk.{il}.ffn_down.weight") @ (silu(gate) * up)
        inpL = ffn + ffn_inp
    cur = rms(inpL[None, :], f32("output_norm.weight"))[0]
    logits = out_w @ cur
    logits = 30.0 * np.tanh(logits / 30.0)
    best = int(np.argmax(logits))
    tokens_out.append(int(d2t[best]))
    embd = draft_embd[best]
    rec = rms(inpL[None, :], f32("rec_norm.weight"))[0]
    pos0 += 1
    print(f"step{step} best_restricted={best} token={int(d2t[best])} logit={float(logits[best]):.3f} nan={bool(np.isnan(logits).any())}")
print("TOKENS_OUT", tokens_out)
print("EAGLE_REF_DONE")
