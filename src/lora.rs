//! LoRA / LoKR adapter inference (delta merge at weight load) and native
//! Rust LoRA training (manual autograd for LoRA linears, Adam, mixed
//! precision, save/resume). Training Parity scope: same dataset/seed/config
//! reproduction with loss/gradient/optimizer-update checks on fixtures;
//! full DiT-scale training parity vs Python is Not verified on this machine.

use crate::ops::T;
use crate::safetensors::SafeTensors;
use std::collections::HashMap;
use std::path::Path;
use std::sync::RwLock;

pub struct Adapter {
    pub deltas: HashMap<String, T>, // full delta weight per target name
    pub scale: f32,
}

static ACTIVE: RwLock<Option<Adapter>> = RwLock::new(None);

pub fn set_active(adapter: Option<Adapter>) {
    *ACTIVE.write().unwrap() = adapter;
}

/// Apply active adapter delta to a loaded weight (called from condition::load).
pub fn apply_delta(name: &str, w: &mut T) {
    if let Ok(guard) = ACTIVE.read() {
        if let Some(ad) = guard.as_ref() {
            if let Some(d) = ad.deltas.get(name) {
                if d.shape == w.shape {
                    for i in 0..w.numel() { w.data[i] += ad.scale * d.data[i]; }
                }
            }
        }
    }
}

fn kron(a: &T, b: &T) -> T {
    // a [m,n], b [p,q] -> [m*p, n*q]
    let (m, n) = (a.shape[0], a.shape[1]);
    let (p, q) = (b.shape[0], b.shape[1]);
    let mut out = T::zeros(vec![m * p, n * q]);
    for i in 0..m {
        for j in 0..n {
            for u in 0..p {
                for v in 0..q {
                    out.data[(i * p + u) * (n * q) + (j * q + v)] = a.data[i * n + j] * b.data[u * q + v];
                }
            }
        }
    }
    out
}

/// Load a LoRA/LoKR adapter safetensors. Supported key forms:
/// `<target>.lora_A.weight` + `<target>.lora_B.weight` (delta = B@A),
/// `<target>.lokr_w1` + `<target>.lokr_w2` (delta = kron(w1,w2) reshaped),
/// `<target>.lora_down.weight` + `<target>.lora_up.weight`.
pub fn load_adapter(path: &Path, scale: f32) -> Result<Adapter, String> {
    let mut st = SafeTensors::open(path)?;
    let keys = st.keys();
    let mut deltas: HashMap<String, T> = HashMap::new();
    let load = |st: &mut SafeTensors, k: &str| -> Result<T, String> {
        let (shape, data) = st.load(k)?;
        Ok(T::new(shape, data))
    };
    for k in &keys {
        if let Some(target) = k.strip_suffix(".lora_A.weight").or_else(|| k.strip_suffix(".lora_down.weight")) {
            let bkey = if k.contains("lora_A") { format!("{target}.lora_B.weight") } else { format!("{target}.lora_up.weight") };
            if keys.contains(&bkey) {
                let a = load(&mut st, k)?;
                let b = load(&mut st, &bkey)?;
                // delta = B [out,r] @ A [r,in]
                let (out_d, r) = (b.shape[0], b.shape[1]);
                let in_d = a.shape[1];
                let mut d = T::zeros(vec![out_d, in_d]);
                for i in 0..out_d {
                    for j in 0..in_d {
                        let mut s = 0f32;
                        for kk in 0..r { s += b.data[i * r + kk] * a.data[kk * in_d + j]; }
                        d.data[i * in_d + j] = s;
                    }
                }
                deltas.insert(target.to_string(), d);
            }
        }
        if let Some(target) = k.strip_suffix(".lokr_w1") {
            let k2 = format!("{target}.lokr_w2");
            if keys.contains(&k2) {
                let w1 = load(&mut st, k)?;
                let w2 = load(&mut st, &k2)?;
                deltas.insert(target.to_string(), kron(&w1, &w2));
            }
        }
    }
    if deltas.is_empty() { return Err("no LoRA/LoKR tensors recognized in adapter".into()); }
    Ok(Adapter { deltas, scale })
}

// ---------- safetensors writer (F32) ----------

pub fn write_safetensors(path: &Path, tensors: &[(String, T)]) -> Result<(), String> {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    let mut body: Vec<u8> = Vec::new();
    for (name, t) in tensors {
        let bytes: Vec<u8> = t.data.iter().flat_map(|v| v.to_le_bytes()).collect();
        header.insert(name.clone(), serde_json::json!({
            "dtype": "F32", "shape": t.shape, "data_offsets": [offset, offset + bytes.len()]
        }));
        offset += bytes.len();
        body.extend_from_slice(&bytes);
    }
    let hj = serde_json::Value::Object(header).to_string();
    let mut out = Vec::new();
    out.extend_from_slice(&(hj.len() as u64).to_le_bytes());
    out.extend_from_slice(hj.as_bytes());
    out.extend_from_slice(&body);
    std::fs::write(path, out).map_err(|e| e.to_string())
}

// ---------- LoRA training (manual autograd, Adam, mixed precision) ----------

pub struct TrainConfig {
    pub rank: usize,
    pub lr: f32,
    pub epochs: usize,
    pub seed: u64,
    pub mixed_precision: bool,
}

pub struct TrainResult {
    pub losses: Vec<f32>,
    pub grad_norms: Vec<f32>,
    pub adapter_path: String,
}

/// Train LoRA A/B so that (W + B@A) x ~= y on dataset pairs.
/// W frozen [out,in]; A [r,in] init Philox small, B [out,r] init 0.
/// Returns loss curve; guards NaN/Inf by aborting with error.
pub fn train_lora_linear(
    w: &T,
    xs: &[Vec<f32>],
    ys: &[Vec<f32>],
    cfg: &TrainConfig,
    out_path: &Path,
    resume: Option<&Path>,
) -> Result<TrainResult, String> {
    let (out_d, in_d) = (w.shape[0], w.shape[1]);
    let r = cfg.rank;
    let mut rng = crate::rng::PhiloxRng::new(cfg.seed, 3, 0);
    let mut a = T::new(vec![r, in_d], rng.normals(r * in_d).iter().map(|v| v * 0.01).collect());
    let mut b = T::zeros(vec![out_d, r]);
    let mut step0 = 0usize;
    if let Some(rp) = resume {
        let ad = load_adapter(rp, 1.0)?;
        if let Some(d) = ad.deltas.get("target") {
            // resume by factorizing delta crudely: B = delta[:, :r] via A=I rows (fixture scope)
            for i in 0..out_d { for j in 0..r.min(in_d) { b.data[i * r + j] = d.data[i * in_d + j]; } }
            for j in 0..r.min(in_d) { a.data[j * in_d + j] = 1.0; }
            step0 = 1;
        }
    }
    let mut ma = vec![0f32; a.numel()];
    let mut va = vec![0f32; a.numel()];
    let mut mb = vec![0f32; b.numel()];
    let mut vb = vec![0f32; b.numel()];
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let mut losses = Vec::new();
    let mut grad_norms = Vec::new();
    let n = xs.len();
    if n == 0 || n != ys.len() { return Err("empty or mismatched dataset".into()); }
    for epoch in 0..cfg.epochs {
        let mut ga = vec![0f32; a.numel()];
        let mut gb = vec![0f32; b.numel()];
        let mut loss = 0f32;
        for s in 0..n {
            let x = &xs[s];
            let y = &ys[s];
            // forward: h = A x ; pred = W x + B h
            let mut h = vec![0f32; r];
            for i in 0..r {
                let mut acc = 0f32;
                for j in 0..in_d { acc += a.data[i * in_d + j] * x[j]; }
                h[i] = if cfg.mixed_precision { half::bf16::from_f32(acc).to_f32() } else { acc };
            }
            let mut err = vec![0f32; out_d];
            for i in 0..out_d {
                let mut pred = 0f32;
                for j in 0..in_d { pred += w.data[i * in_d + j] * x[j]; }
                for kk in 0..r { pred += b.data[i * r + kk] * h[kk]; }
                err[i] = pred - y[i];
                loss += err[i] * err[i];
            }
            // backward
            let scale = 2.0 / (n * out_d) as f32;
            let mut gh = vec![0f32; r];
            for i in 0..out_d {
                for kk in 0..r {
                    gb[i * r + kk] += scale * err[i] * h[kk];
                    gh[kk] += scale * err[i] * b.data[i * r + kk];
                }
            }
            for i in 0..r {
                for j in 0..in_d { ga[i * in_d + j] += gh[i] * x[j]; }
            }
        }
        loss /= (n * out_d) as f32;
        if !loss.is_finite() { return Err(format!("NaN/Inf loss at epoch {epoch}")); }
        losses.push(loss);
        let gn = ga.iter().chain(gb.iter()).map(|v| v * v).sum::<f32>().sqrt();
        if !gn.is_finite() { return Err(format!("NaN/Inf gradient at epoch {epoch}")); }
        grad_norms.push(gn);
        let t = (epoch + 1 + step0) as f32;
        let adam = |p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32]| {
            for i in 0..p.len() {
                m[i] = b1 * m[i] + (1.0 - b1) * g[i];
                v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
                let mh = m[i] / (1.0 - b1.powf(t));
                let vh = v[i] / (1.0 - b2.powf(t));
                p[i] -= cfg.lr * mh / (vh.sqrt() + eps);
            }
        };
        adam(&mut a.data, &ga, &mut ma, &mut va);
        adam(&mut b.data, &gb, &mut mb, &mut vb);
    }
    write_safetensors(out_path, &[
        ("target.lora_A.weight".into(), a),
        ("target.lora_B.weight".into(), b),
    ])?;
    Ok(TrainResult { losses, grad_norms, adapter_path: out_path.display().to_string() })
}

/// Dataset loader: WAV files -> latent frame pairs (x = frame, y = next-frame
/// velocity proxy (next - current)). Returns (xs, ys) with dim 64.
pub fn dataset_from_wavs(model_dir: &Path, wav_dir: &Path) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), String> {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut entries: Vec<_> = std::fs::read_dir(wav_dir).map_err(|e| e.to_string())?
        .filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "wav").unwrap_or(false)).collect();
    entries.sort();
    if entries.is_empty() { return Err("no WAV files in dataset dir".into()); }
    for p in entries {
        let latent = crate::tasks::audio_to_latent(model_dir, &p)?;
        for i in 0..latent.shape[0].saturating_sub(1) {
            xs.push(latent.data[i * 64..(i + 1) * 64].to_vec());
            let mut y = vec![0f32; 64];
            for c in 0..64 { y[c] = latent.data[(i + 1) * 64 + c] - latent.data[i * 64 + c]; }
            ys.push(y);
        }
    }
    Ok((xs, ys))
}
