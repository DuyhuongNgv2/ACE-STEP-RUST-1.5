#!/usr/bin/env python3
"""Golden Reference long E2E only (numpy, outside Rust product).

Reuses condition_out + e2e_noise fixtures from gen_reference.py output,
runs the 8-step Euler shift3 + DCW double sampler at T=150 (~6s) and VAE
decode, writes e2e_latent/e2e_audio into the fixtures_long dir.
No weight cache: peak memory stays low on small machines.
"""
import json, struct, sys, os
import numpy as np

CKPT = sys.argv[1] if len(sys.argv) > 1 else "checkpoint"
OUT = sys.argv[2] if len(sys.argv) > 2 else "fixtures_long"
E2E_T = int(os.environ.get("ACE_E2E_T", "150"))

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

def rms(x, w, eps=1e-6):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w

def silu(x):
    return x / (1 + np.exp(-x))

def rope(x, theta=1_000_000.0):
    S, H, D = x.shape
    half = D // 2
    freqs = 1.0 / theta ** (np.arange(0, D, 2) / D)
    ang = np.arange(S)[:, None] * freqs[None, :]
    cos = np.concatenate([np.cos(ang), np.cos(ang)], -1).astype(np.float32)[:, None, :]
    sin = np.concatenate([np.sin(ang), np.sin(ang)], -1).astype(np.float32)[:, None, :]
    rot = np.concatenate([-x[..., half:], x[..., :half]], -1)
    return x * cos + rot * sin

def attn(q, k, v, sliding=None):
    S, H, D = q.shape
    Sk, Hkv, _ = k.shape
    g = H // Hkv
    k = np.repeat(k, g, axis=1); v = np.repeat(v, g, axis=1)
    scores = np.einsum("shd,thd->hst", q, k) / np.sqrt(D)
    if sliding is not None:
        i = np.arange(S)[:, None]; j = np.arange(Sk)[None, :]
        scores = np.where((np.abs(i - j) > sliding)[None], -1e30, scores)
    scores = scores - scores.max(-1, keepdims=True)
    p = np.exp(scores); p = p / p.sum(-1, keepdims=True)
    out = np.einsum("hst,thd->shd", p, v)
    return out.reshape(S, H * D)

def mlp(st, p, x):
    return (silu(x @ st.load(p + "gate_proj.weight").T) * (x @ st.load(p + "up_proj.weight").T)) @ st.load(p + "down_proj.weight").T

dst = ST(os.path.join(CKPT, "acestep-v15-turbo/model.safetensors"))
H, HD, NH, NKV = 2048, 128, 16, 8

def ace_attn(p, x, kv, sliding=None, use_rope=True):
    S = x.shape[0]
    q = rms((x @ dst.load(p + "q_proj.weight").T).reshape(S, NH, HD), dst.load(p + "q_norm.weight"))
    k = rms((kv @ dst.load(p + "k_proj.weight").T).reshape(kv.shape[0], NKV, HD), dst.load(p + "k_norm.weight"))
    v = (kv @ dst.load(p + "v_proj.weight").T).reshape(kv.shape[0], NKV, HD)
    if use_rope:
        q = rope(q); k = rope(k)
    return attn(q, k, v, sliding=sliding) @ dst.load(p + "o_proj.weight").T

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
    cat = np.concatenate([ctx, lat], -1)
    w = dst.load("decoder.proj_in.1.weight"); b = dst.load("decoder.proj_in.1.bias")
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
    out = np.zeros((T, 64), dtype=np.float32)
    contrib = np.einsum("tc,cok->tko", x, ow)
    out.reshape(T // 2, 2, 64)[:] = contrib + ob
    return out

vst = ST(os.path.join(CKPT, "vae/diffusion_pytorch_model.safetensors"))
def wn(p):
    v = vst.load(p + ".weight_v"); g = vst.load(p + ".weight_g")
    n = np.sqrt((v.reshape(v.shape[0], -1) ** 2).sum(-1))
    return v * (g.reshape(-1) / n).reshape(-1, 1, 1)
def conv1d(x, w, b, stride=1, pad=0, dil=1):
    Cin, T = x.shape; Cout, _, K = w.shape
    xp = np.pad(x, ((0, 0), (pad, pad)))
    Tout = (T + 2 * pad - dil * (K - 1) - 1) // stride + 1
    cols = np.stack([xp[:, dil * k:dil * k + stride * Tout:stride] for k in range(K)], 1)
    out = w.reshape(Cout, -1) @ cols.reshape(-1, Tout)
    if b is not None: out += b[:, None]
    return out
def convt1d(x, w, b, stride, pad):
    Cin, T = x.shape; _, Cout, K = w.shape
    Tout = (T - 1) * stride - 2 * pad + K
    out = np.zeros((Cout, Tout), dtype=np.float32)
    for k in range(K):
        seg = w[:, :, k].T @ x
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
    a = np.exp(a.reshape(-1, 1)); b = np.exp(b.reshape(-1, 1))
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

def load_bin(name, shape):
    return np.fromfile(os.path.join(OUT, name + ".bin"), dtype=np.float32).reshape(shape).copy()

cond = load_bin("condition_out", (15, 2048))
noise = load_bin("e2e_noise", (E2E_T, 64))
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
    print(f"step {i+1}/{len(sched)} done", flush=True)
np.ascontiguousarray(xt, dtype=np.float32).tofile(os.path.join(OUT, "e2e_latent.bin"))
audio = vae_decode(xt.T.copy())
np.ascontiguousarray(audio, dtype=np.float32).tofile(os.path.join(OUT, "e2e_audio.bin"))
manifest = {}
mpath = os.path.join(OUT, "manifest.json")
if os.path.exists(mpath):
    manifest = json.load(open(mpath))
# rebuild manifest from the short fixtures manifest shapes + long overrides
short = json.load(open(os.path.join(os.path.dirname(os.path.abspath(OUT)), "fixtures", "manifest.json"))) if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(OUT)), "fixtures", "manifest.json")) else {}
manifest.update(short)
manifest["e2e_noise"] = [E2E_T, 64]
manifest["e2e_latent"] = [E2E_T, 64]
manifest["e2e_audio"] = list(audio.shape)
json.dump(manifest, open(mpath, "w"), indent=1)
print("e2e long done", xt.shape, audio.shape)
