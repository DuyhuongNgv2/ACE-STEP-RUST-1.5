#!/usr/bin/env python3
"""Golden Reference (numpy, outside Rust product): module + e2e fixtures."""
import json, struct, sys, os
import numpy as np

CKPT = sys.argv[1] if len(sys.argv) > 1 else "checkpoint"
OUT = sys.argv[2] if len(sys.argv) > 2 else "fixtures"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(42)
manifest = {}

def save(name, arr):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    a.tofile(os.path.join(OUT, name + ".bin"))
    manifest[name] = list(a.shape)

class ST:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.header = json.loads(self.f.read(n))
        self.start = 8 + n
    def load(self, name):
        info = self.header[name]
        s, e = info["data_offsets"]
        self.f.seek(self.start + s)
        raw = self.f.read(e - s)
        shape = info["shape"]
        if info["dtype"] == "BF16":
            u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            return u.view(np.float32).reshape(shape).copy()
        if info["dtype"] == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        raise ValueError(info["dtype"])
    def find(self, cands):
        for c in cands:
            if c in self.header: return self.load(c)
        raise KeyError(cands)

def rms(x, w, eps=1e-6):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w

def silu(x):
    return x / (1 + np.exp(-x))

def rope(x, theta=1_000_000.0):
    # x [S,H,D]
    S, H, D = x.shape
    half = D // 2
    freqs = 1.0 / theta ** (np.arange(0, D, 2) / D)
    ang = np.arange(S)[:, None] * freqs[None, :]
    cos = np.concatenate([np.cos(ang), np.cos(ang)], -1).astype(np.float32)[:, None, :]
    sin = np.concatenate([np.sin(ang), np.sin(ang)], -1).astype(np.float32)[:, None, :]
    rot = np.concatenate([-x[..., half:], x[..., :half]], -1)
    return x * cos + rot * sin

def attn(q, k, v, causal=False, sliding=None):
    # q [S,H,D], k/v [Sk,Hkv,D]
    S, H, D = q.shape
    Sk, Hkv, _ = k.shape
    g = H // Hkv
    k = np.repeat(k, g, axis=1); v = np.repeat(v, g, axis=1)
    scores = np.einsum("shd,thd->hst", q, k) / np.sqrt(D)
    if causal:
        mask = np.triu(np.ones((S, Sk), bool), 1)
        scores = np.where(mask[None], -1e30, scores)
    if sliding is not None:
        i = np.arange(S)[:, None]; j = np.arange(Sk)[None, :]
        scores = np.where((np.abs(i - j) > sliding)[None], -1e30, scores)
    scores = scores - scores.max(-1, keepdims=True)
    p = np.exp(scores); p = p / p.sum(-1, keepdims=True)
    out = np.einsum("hst,thd->shd", p, v)
    return out.reshape(S, H * D)

def mlp(st, p, x):
    return (silu(x @ st.load(p + "gate_proj.weight").T) * (x @ st.load(p + "up_proj.weight").T)) @ st.load(p + "down_proj.weight").T

def qwen_layer(st, p, x, cfg):
    S = x.shape[0]
    h = rms(x, st.load(p + "input_layernorm.weight"))
    q = rms((h @ st.load(p + "self_attn.q_proj.weight").T).reshape(S, cfg["heads"], cfg["hd"]), st.load(p + "self_attn.q_norm.weight"))
    k = rms((h @ st.load(p + "self_attn.k_proj.weight").T).reshape(S, cfg["kv"], cfg["hd"]), st.load(p + "self_attn.k_norm.weight"))
    v = (h @ st.load(p + "self_attn.v_proj.weight").T).reshape(S, cfg["kv"], cfg["hd"])
    q = rope(q); k = rope(k)
    x = x + attn(q, k, v, causal=True) @ st.load(p + "self_attn.o_proj.weight").T
    h = rms(x, st.load(p + "post_attention_layernorm.weight"))
    return x + mlp(st, p + "mlp.", h)

def qwen_forward(st, ids, cfg, prefix=""):
    emb = st.find([prefix + "embed_tokens.weight", "model.embed_tokens.weight", "embed_tokens.weight"])
    x = emb[np.array(ids)]
    for l in range(cfg["layers"]):
        x = qwen_layer(st, f"{prefix}layers.{l}.", x, cfg)
    return rms(x, st.find([prefix + "norm.weight", "model.norm.weight", "norm.weight"]))

QCFG = dict(hidden=1024, layers=28, heads=16, kv=8, hd=128)

# --- Qwen encoder fixture ---
qst = ST(os.path.join(CKPT, "Qwen3-Embedding-0.6B/model.safetensors"))
cap_ids = [151643, 9707, 25, 220, 576, 9707, 13, 151643]
lyr_ids = [151643, 9707, 220, 576, 13, 151643]
save("qwen_cap_ids", np.array(cap_ids, dtype=np.float32))
save("qwen_lyr_ids", np.array(lyr_ids, dtype=np.float32))
text_h = qwen_forward(qst, cap_ids, QCFG)
lyric_emb = qwen_forward(qst, lyr_ids, QCFG)
save("qwen_text_hidden", text_h)
save("qwen_lyric_emb", lyric_emb)
print("qwen done", text_h.shape)

# --- LM logits fixture ---
lst = ST(os.path.join(CKPT, "acestep-5Hz-lm-0.6B/model.safetensors"))
lm_h = qwen_forward(lst, cap_ids, QCFG, prefix="model.")
emb = lst.find(["model.embed_tokens.weight", "embed_tokens.weight"])
logits = lm_h[-1] @ emb.T
save("lm_logits", logits.reshape(1, -1))
print("lm done", logits.shape)

# --- ACE modules ---
dst = ST(os.path.join(CKPT, "acestep-v15-turbo/model.safetensors"))
H, HD, NH, NKV = 2048, 128, 16, 8

def ace_attn(p, x, kv, sliding=None, use_rope=True):
    S = x.shape[0]
    q = rms((x @ dst.load(p + "q_proj.weight").T).reshape(S, NH, HD), dst.load(p + "q_norm.weight"))
    k = rms((kv @ dst.load(p + "k_proj.weight").T).reshape(kv.shape[0], NKV, HD), dst.load(p + "k_norm.weight"))
    v = (kv @ dst.load(p + "v_proj.weight").T).reshape(kv.shape[0], NKV, HD)
    if use_rope:
        q = rope(q); k = rope(k)
    return attn(q, k, v, causal=False, sliding=sliding) @ dst.load(p + "o_proj.weight").T

def enc_layer(p, x, layer):
    sliding = 128 if layer % 2 == 0 else None
    h = rms(x, dst.load(p + "input_layernorm.weight"))
    x = x + ace_attn(p + "self_attn.", h, h, sliding=sliding)
    h = rms(x, dst.load(p + "post_attention_layernorm.weight"))
    return x + mlp(dst, p + "mlp.", h)

def enc_stack(p, layers, x):
    for l in range(layers):
        x = enc_layer(f"{p}layers.{l}.", x, l)
    return rms(x, dst.load(p + "norm.weight"))

# condition
timbre_ac = rng.standard_normal((8, 64)).astype(np.float32)
save("timbre_acoustic", timbre_ac)
text_p = text_h @ dst.load("encoder.text_projector.weight").T
lyric_p = lyric_emb @ dst.load("encoder.lyric_encoder.embed_tokens.weight").T + dst.load("encoder.lyric_encoder.embed_tokens.bias")
lyric_h = enc_stack("encoder.lyric_encoder.", 8, lyric_p)
timbre_p = timbre_ac @ dst.load("encoder.timbre_encoder.embed_tokens.weight").T + dst.load("encoder.timbre_encoder.embed_tokens.bias")
timbre_h = enc_stack("encoder.timbre_encoder.", 4, timbre_p)[:1]
cond = np.concatenate([lyric_h, timbre_h, text_p], 0)
save("condition_out", cond)
print("condition done", cond.shape)

# FSQ
LEVELS = [8, 8, 8, 5, 5, 5]
def fsq_bound(z):
    out = np.zeros_like(z)
    for j, L in enumerate(LEVELS):
        half_l = (L - 1) * 1.001 / 2
        offset = 0.5 if L % 2 == 0 else 0.0
        shift = np.arctanh(offset / half_l)
        out[:, j] = np.round(np.tanh(z[:, j] + shift) * half_l - offset) / (L // 2)
    return out

def fsq_quantize(x):
    z = x @ dst.load("tokenizer.quantizer.project_in.weight").T + dst.load("tokenizer.quantizer.project_in.bias")
    codes = fsq_bound(z)
    idx = np.zeros(x.shape[0], dtype=np.int64)
    mult = 1
    for j, L in enumerate(LEVELS):
        digit = np.round(codes[:, j] * (L // 2) + (L // 2)).astype(np.int64)
        idx += digit * mult
        mult *= L
    return codes @ dst.load("tokenizer.quantizer.project_out.weight").T + dst.load("tokenizer.quantizer.project_out.bias"), idx

def fsq_from_idx(idx):
    codes = np.zeros((len(idx), 6), dtype=np.float32)
    rem = idx.copy()
    for j, L in enumerate(LEVELS):
        codes[:, j] = (rem % L - (L // 2)) / (L // 2)
        rem //= L
    return codes @ dst.load("tokenizer.quantizer.project_out.weight").T + dst.load("tokenizer.quantizer.project_out.bias")

pooled = rng.standard_normal((4, 2048)).astype(np.float32)
save("fsq_input", pooled)
quant, idx = fsq_quantize(pooled)
save("fsq_quantized", quant)
save("fsq_indices", idx.astype(np.float32))
print("fsq done", idx)

# detokenizer
def detok(q):
    x = q @ dst.load("detokenizer.embed_tokens.weight").T + dst.load("detokenizer.embed_tokens.bias")
    special = dst.load("detokenizer.special_tokens")[0]
    outs = []
    for i in range(x.shape[0]):
        g = x[i][None, :] + special
        h = enc_stack("detokenizer.", 2, g)
        outs.append(h @ dst.load("detokenizer.proj_out.weight").T + dst.load("detokenizer.proj_out.bias"))
    return np.concatenate(outs, 0)

save("detok_out", detok(quant))
print("detok done")

# DiT
def time_embed(p, t):
    half = 128
    freqs = np.exp(-np.log(10000) * np.arange(half) / half)
    ang = t * 1000 * freqs
    tf = np.concatenate([np.cos(ang), np.sin(ang)]).astype(np.float32)[None, :]
    h = silu(tf @ dst.load(p + "linear_1.weight").T + dst.load(p + "linear_1.bias"))
    temb = h @ dst.load(p + "linear_2.weight").T + dst.load(p + "linear_2.bias")
    proj = silu(temb) @ dst.load(p + "time_proj.weight").T + dst.load(p + "time_proj.bias")
    return temb[0], proj.reshape(6, 2048)

def dit_layer(l, x, enc, tproj):
    p = f"decoder.layers.{l}."
    table = dst.load(p + "scale_shift_table")[0]
    params = table + tproj
    h = rms(x, dst.load(p + "self_attn_norm.weight")) * (1 + params[1]) + params[0]
    sliding = 128 if l % 2 == 0 else None
    x = x + ace_attn(p + "self_attn.", h, h, sliding=sliding) * params[2]
    h = rms(x, dst.load(p + "cross_attn_norm.weight"))
    x = x + ace_attn(p + "cross_attn.", h, enc, use_rope=False)
    h = rms(x, dst.load(p + "mlp_norm.weight")) * (1 + params[4]) + params[3]
    return x + mlp(dst, p + "mlp.", h) * params[5]

def dit_forward(lat, ctx, enc, t):
    T = lat.shape[0]
    cat = np.concatenate([ctx, lat], -1)  # [T,192]
    w = dst.load("decoder.proj_in.1.weight"); b = dst.load("decoder.proj_in.1.bias")
    x = (cat.reshape(T // 2, 2, 192).transpose(0, 2, 1) * w[:, :, :][None].transpose(0, 1, 2)[:, :, :]).sum(-1) if False else None
    # conv patch: out[t2, o] = sum_c sum_k cat[2*t2+k, c] * w[o,c,k] + b
    x = np.einsum("tkc,ock->to", cat.reshape(T // 2, 2, 192), w) + b
    enc = enc @ dst.load("decoder.condition_embedder.weight").T + dst.load("decoder.condition_embedder.bias")
    temb_t, tp_t = time_embed("decoder.time_embed.", t)
    temb_r, tp_r = time_embed("decoder.time_embed_r.", 0.0)
    tproj = tp_t + tp_r; temb = temb_t + temb_r
    for l in range(24):
        x = dit_layer(l, x, enc, tproj)
    table = dst.load("decoder.scale_shift_table")[0]
    x = rms(x, dst.load("decoder.norm_out.weight")) * (1 + table[1] + temb) + (table[0] + temb)
    ow = dst.load("decoder.proj_out.1.weight"); ob = dst.load("decoder.proj_out.1.bias")
    # conv transpose k2 s2: out[2*t+k, o] += x[t,c]*ow[c,o,k]
    out = np.zeros((T, 64), dtype=np.float32)
    contrib = np.einsum("tc,cok->tko", x, ow)
    out.reshape(T // 2, 2, 64)[:] = contrib + ob
    return out

lat = rng.standard_normal((20, 64)).astype(np.float32)
ctx = rng.standard_normal((20, 128)).astype(np.float32)
save("dit_latents", lat); save("dit_context", ctx)
vel = dit_forward(lat, ctx, cond, 0.75)
save("dit_velocity", vel)
print("dit done", vel.shape)

# VAE decoder (numpy conv via im2col matmul)
vst = ST(os.path.join(CKPT, "vae/diffusion_pytorch_model.safetensors"))
def wn(p):
    v = vst.load(p + ".weight_v"); g = vst.load(p + ".weight_g")
    n = np.sqrt((v.reshape(v.shape[0], -1) ** 2).sum(-1))
    return v * (g.reshape(-1) / n).reshape(-1, 1, 1)
def conv1d(x, w, b, stride=1, pad=0, dil=1):
    Cin, T = x.shape; Cout, _, K = w.shape
    xp = np.pad(x, ((0, 0), (pad, pad)))
    Tout = (T + 2 * pad - dil * (K - 1) - 1) // stride + 1
    cols = np.stack([xp[:, dil * k:dil * k + stride * Tout:stride] for k in range(K)], 1)  # Cin,K,Tout
    out = w.reshape(Cout, -1) @ cols.reshape(-1, Tout)
    if b is not None: out += b[:, None]
    return out
def convt1d(x, w, b, stride, pad):
    Cin, T = x.shape; _, Cout, K = w.shape
    Tout = (T - 1) * stride - 2 * pad + K
    out = np.zeros((Cout, Tout), dtype=np.float32)
    for k in range(K):
        seg = w[:, :, k].T @ x  # Cout,T
        start = k - pad
        first = max(0, (0 - start + stride - 1) // stride) if start < 0 else 0
        pos0 = start + first * stride
        seg = seg[:, first:]
        n = min(seg.shape[1], (Tout - pos0 + stride - 1) // stride)
        if n > 0:
            out[:, pos0:pos0 + n * stride:stride] += seg[:, :n]
    if b is not None: out += b[:, None]
    return out
def snake(x, a, b):
    a = np.exp(a.reshape(-1, 1)); b = np.exp(b.reshape(-1, 1))  # SnakeBeta logscale
    return x + (1.0 / b) * np.sin(a * x) ** 2
def res_unit(p, x, dil):
    h = snake(x, vst.load(p + ".snake1.alpha"), vst.load(p + ".snake1.beta"))
    h = conv1d(h, wn(p + ".conv1"), vst.load(p + ".conv1.bias"), 1, 3 * dil, dil)
    h = snake(h, vst.load(p + ".snake2.alpha"), vst.load(p + ".snake2.beta"))
    h = conv1d(h, wn(p + ".conv2"), vst.load(p + ".conv2.bias"), 1, 0, 1)
    return x + h
def vae_decode(lat):
    h = conv1d(lat, wn("decoder.conv1"), vst.load("decoder.conv1.bias"), 1, 3, 1)
    for blk, stride in enumerate([10, 6, 4, 4, 2]):
        bp = f"decoder.block.{blk}"
        h = snake(h, vst.load(bp + ".snake1.alpha"), vst.load(bp + ".snake1.beta"))
        w = wn(bp + ".conv_t1")
        h = convt1d(h, w, vst.load(bp + ".conv_t1.bias"), stride, (w.shape[2] - stride) // 2)
        for ui, dil in enumerate([1, 3, 9]):
            h = res_unit(f"{bp}.res_unit{ui+1}", h, dil)
    h = snake(h, vst.load("decoder.snake1.alpha"), vst.load("decoder.snake1.beta"))
    b2 = vst.load("decoder.conv2.bias") if "decoder.conv2.bias" in vst.header else None
    return conv1d(h, wn("decoder.conv2"), b2, 1, 3, 1)

vlat = rng.standard_normal((64, 2)).astype(np.float32)
save("vae_latent", vlat)
save("vae_out", vae_decode(vlat))
print("vae done")

# Philox reference (same algorithm spec as Rust rng.rs)
def philox(seed, n):
    M0, M1, W0, W1 = 0xD2511F53, 0xCD9E8D57, 0x9E3779B9, 0xBB67AE85
    key = [seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF]
    out = []
    block = 0
    while len(out) < n:
        ctr = [block & 0xFFFFFFFF, (block >> 32) & 0xFFFFFFFF, 0, 0]
        k = key[:]
        for _ in range(10):
            hi0 = (M0 * ctr[0]) >> 32; lo0 = (M0 * ctr[0]) & 0xFFFFFFFF
            hi1 = (M1 * ctr[2]) >> 32; lo1 = (M1 * ctr[2]) & 0xFFFFFFFF
            ctr = [hi1 ^ ctr[1] ^ k[0], lo1, hi0 ^ ctr[3] ^ k[1], lo0]
            k = [(k[0] + W0) & 0xFFFFFFFF, (k[1] + W1) & 0xFFFFFFFF]
        out.extend(ctr); block += 1
    return out[:n]

def philox_normals(seed, n):
    u = philox(seed, 2 * ((n + 1) // 2))
    out = []
    for i in range(0, len(u), 2):
        u1 = 1.0 - ((u[i] >> 8) * (1.0 / 16777216.0))
        u2 = 1.0 - ((u[i + 1] >> 8) * (1.0 / 16777216.0))
        r = np.sqrt(-2 * np.log(u1)); th = 2 * np.pi * u2
        out.append(r * np.cos(th))
        if len(out) < n: out.append(r * np.sin(th))
    return np.array(out[:n], dtype=np.float32)

save("philox_normals", philox_normals(42, 16).reshape(1, -1))

# E2E: T from ACE_E2E_T (default 20), Philox noise, 8-step Euler shift3 + DCW double, VAE decode
E2E_T = int(os.environ.get("ACE_E2E_T", "20"))
def haar(x):
    T = x.shape[0]
    half = (T + 1) // 2
    xp = np.pad(x, ((0, half * 2 - T), (0, 0)))
    a = xp[0::2]; b = xp[1::2]
    return (a + b) / np.sqrt(2), (a - b) / np.sqrt(2)
def ihaar(lo, hi, T):
    a = (lo + hi) / np.sqrt(2); b = (lo - hi) / np.sqrt(2)
    out = np.zeros((lo.shape[0] * 2, lo.shape[1]), dtype=np.float32)
    out[0::2] = a; out[1::2] = b
    return out[:T]
def dcw(x, y, t):
    xl, xh = haar(x); yl, yh = haar(y)
    xl = xl + t * 0.05 * (xl - yl)
    xh = xh + (1 - t) * 0.02 * (xh - yh)
    return ihaar(xl, xh, x.shape[0])

noise = philox_normals(42, E2E_T * 64).reshape(E2E_T, 64)
save("e2e_noise", noise)
ctx_e = np.zeros((E2E_T, 128), dtype=np.float32)
ctx_e[:, 64:] = 1.0
xt = noise.copy()
sched = [1.0, 0.9545454545454546, 0.9, 0.8333333333333334, 0.75, 0.6428571428571429, 0.5, 0.3]
for i, t in enumerate(sched):
    vt = dit_forward(xt, ctx_e, cond, t)
    before = xt.copy()
    if i == len(sched) - 1:
        xt = xt - vt * t
    else:
        xt = xt - vt * (t - sched[i + 1])
    xt = dcw(xt, before - vt * t, t)
save("e2e_latent", xt)
audio = vae_decode(xt.T.copy())
save("e2e_audio", audio)
print("e2e done", xt.shape, audio.shape)

json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
print("fixtures written:", sorted(manifest.keys()))
