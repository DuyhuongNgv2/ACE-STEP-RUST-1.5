//! Flow-matching Euler sampler (FP32 latent updates), DCW correction, APG.
use crate::ops::T;

pub const SHIFT3_SCHEDULE: [f32; 8] = [
    1.0, 0.9545454545454546, 0.9, 0.8333333333333334, 0.75, 0.6428571428571429, 0.5, 0.3,
];

fn haar_dwt(x: &[f32], t: usize, c: usize) -> (Vec<f32>, Vec<f32>) {
    // x [T,C] -> low/high [ceil(T/2),C], orthonormal Haar along T
    let half = (t + 1) / 2;
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let mut lo = vec![0f32; half * c];
    let mut hi = vec![0f32; half * c];
    for i in 0..half {
        for ch in 0..c {
            let a = x[(2 * i) * c + ch];
            let b = if 2 * i + 1 < t { x[(2 * i + 1) * c + ch] } else { 0.0 };
            lo[i * c + ch] = (a + b) * s;
            hi[i * c + ch] = (a - b) * s;
        }
    }
    (lo, hi)
}

fn haar_idwt(lo: &[f32], hi: &[f32], t: usize, c: usize) -> Vec<f32> {
    let half = (t + 1) / 2;
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let mut out = vec![0f32; t * c];
    for i in 0..half {
        for ch in 0..c {
            let a = (lo[i * c + ch] + hi[i * c + ch]) * s;
            let b = (lo[i * c + ch] - hi[i * c + ch]) * s;
            out[(2 * i) * c + ch] = a;
            if 2 * i + 1 < t {
                out[(2 * i + 1) * c + ch] = b;
            }
        }
    }
    out
}

#[derive(Clone)]
pub struct Dcw {
    pub enabled: bool,
    pub mode: String,
    pub scaler: f32,
    pub high_scaler: f32,
}

impl Dcw {
    pub fn apply(&self, x_next: &T, denoised: &T, t: f32) -> T {
        if !self.enabled {
            return x_next.clone();
        }
        let (tt, c) = (x_next.shape[0], x_next.shape[1]);
        match self.mode.as_str() {
            "pix" => {
                let s = self.scaler;
                let data: Vec<f32> = x_next.data.iter().zip(&denoised.data).map(|(x, y)| x + s * (x - y)).collect();
                T::new(x_next.shape.clone(), data)
            }
            "low" | "high" | "double" => {
                let (xl, xh) = haar_dwt(&x_next.data, tt, c);
                let (yl, yh) = haar_dwt(&denoised.data, tt, c);
                let low_s = t * self.scaler;
                let high_s = (1.0 - t) * if self.mode == "double" { self.high_scaler } else { self.scaler };
                let mut xl = xl;
                let mut xh = xh;
                if self.mode == "low" || self.mode == "double" {
                    for i in 0..xl.len() {
                        xl[i] += low_s * (xl[i] - yl[i]);
                    }
                }
                if self.mode == "high" || self.mode == "double" {
                    for i in 0..xh.len() {
                        xh[i] += high_s * (xh[i] - yh[i]);
                    }
                }
                T::new(x_next.shape.clone(), haar_idwt(&xl, &xh, tt, c))
            }
            _ => x_next.clone(),
        }
    }
}

/// APG (Adaptive Projected Guidance) velocity combine, FP32.
/// v = v_uncond + scale * proj(v_cond - v_uncond) with momentum-free single-step form.
pub fn apg_combine(v_cond: &T, v_uncond: &T, scale: f32) -> T {
    let mut diff = vec![0f32; v_cond.numel()];
    for i in 0..diff.len() {
        diff[i] = v_cond.data[i] - v_uncond.data[i];
    }
    // project diff onto v_cond direction per-sample (single batch here)
    let dot: f32 = diff.iter().zip(&v_cond.data).map(|(a, b)| a * b).sum();
    let norm_sq: f32 = v_cond.data.iter().map(|a| a * a).sum::<f32>().max(1e-12);
    let coef = dot / norm_sq;
    let data: Vec<f32> = (0..diff.len())
        .map(|i| {
            let parallel = coef * v_cond.data[i];
            let ortho = diff[i] - parallel;
            v_uncond.data[i] + scale * (parallel + ortho)
        })
        .collect();
    T::new(v_cond.shape.clone(), data)
}

/// Euler ODE flow-matching loop. `velocity` closure returns v(t) for latent x.
/// Latent updates in FP32. Returns final latent.
pub fn euler_sample<F: FnMut(&T, f32) -> Result<T, String>>(
    noise: T,
    schedule: &[f32],
    dcw: &Dcw,
    mut velocity: F,
) -> Result<T, String> {
    let mut xt = noise;
    let n = schedule.len();
    for i in 0..n {
        let t = schedule[i];
        let vt = velocity(&xt, t)?;
        let xt_before = xt.clone();
        if i == n - 1 {
            // x0 = x - v*t
            let mut data = xt.data.clone();
            for j in 0..data.len() {
                data[j] = xt.data[j] - vt.data[j] * t;
            }
            xt = T::new(xt.shape.clone(), data);
        } else {
            let dt = t - schedule[i + 1];
            let mut data = xt.data.clone();
            for j in 0..data.len() {
                data[j] = xt.data[j] - vt.data[j] * dt;
            }
            xt = T::new(xt.shape.clone(), data);
        }
        if dcw.enabled {
            let mut denoised = xt_before.data.clone();
            for j in 0..denoised.len() {
                denoised[j] = xt_before.data[j] - vt.data[j] * t;
            }
            xt = dcw.apply(&xt, &T::new(xt.shape.clone(), denoised), t);
        }
    }
    Ok(xt)
}

// ---------- Full sampler configuration (Gates 6-10) ----------

#[derive(Clone, PartialEq)]
pub enum GuidanceMode { None, Cfg, Apg, Adg }

#[derive(Clone)]
pub struct SamplerConfig {
    pub method: String,            // "ode" | "sde"
    pub steps: usize,
    pub shift: f32,                // timestep shift (Turbo default 3)
    pub custom_timesteps: Vec<f32>,
    pub guidance: GuidanceMode,
    pub guidance_scale: f32,
    pub cfg_interval: (f32, f32),  // apply guidance only inside [start,end] t-range
    pub dcw: Dcw,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self { method: "ode".into(), steps: 8, shift: 3.0, custom_timesteps: Vec::new(),
            guidance: GuidanceMode::None, guidance_scale: 1.0, cfg_interval: (0.0, 1.0),
            dcw: Dcw { enabled: true, mode: "double".into(), scaler: 0.05, high_scaler: 0.02 }, seed: 42 }
    }
}

/// Shifted schedule: t_i = shift*s/(1+(shift-1)*s), s linear 1..0 (matches Turbo shift-3 family).
pub fn build_schedule(cfg: &SamplerConfig) -> Vec<f32> {
    if !cfg.custom_timesteps.is_empty() {
        return cfg.custom_timesteps.clone();
    }
    let n = cfg.steps.max(1);
    (0..n).map(|i| {
        let s = 1.0 - i as f32 / n as f32;
        cfg.shift * s / (1.0 + (cfg.shift - 1.0) * s)
    }).collect()
}

pub fn cfg_combine(v_cond: &T, v_uncond: &T, scale: f32) -> T {
    let data: Vec<f32> = v_cond.data.iter().zip(&v_uncond.data)
        .map(|(c, u)| u + scale * (c - u)).collect();
    T::new(v_cond.shape.clone(), data)
}

/// ADG: adaptive scale from norm ratio of cond/uncond velocity (FP32).
pub fn adg_combine(v_cond: &T, v_uncond: &T, scale: f32) -> T {
    let nc = v_cond.data.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
    let nu = v_uncond.data.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
    let eff = scale * (nu / nc).clamp(0.5, 2.0);
    cfg_combine(v_cond, v_uncond, eff)
}

pub struct RepaintSpec {
    pub src: T,          // known latent [T,C]
    pub mask: Vec<f32>,  // per-frame: 1 = regenerate, 0 = keep known
    pub noise: T,        // fixed noise for forward-noising known region
}

/// Full sampler: ODE (Euler) or SDE (Euler-Maruyama with Philox noise),
/// guidance combine, DCW, repaint injection. Velocity closure gets (x, t, guided).
pub fn sample_with_config<F>(
    noise: T,
    cfg: &SamplerConfig,
    repaint: Option<&RepaintSpec>,
    mut velocity: F,
) -> Result<T, String>
where
    F: FnMut(&T, f32, bool) -> Result<T, String>,
{
    let schedule = build_schedule(cfg);
    let mut xt = noise;
    let n = schedule.len();
    let mut rng = crate::rng::PhiloxRng::new(cfg.seed, 7, 0);
    for i in 0..n {
        let t = schedule[i];
        let t_next = if i + 1 < n { schedule[i + 1] } else { 0.0 };
        let dt = t - t_next;
        let mut vt = velocity(&xt, t, false)?;
        if cfg.guidance != GuidanceMode::None && t >= cfg.cfg_interval.0 && t <= cfg.cfg_interval.1 {
            let vu = velocity(&xt, t, true)?;
            vt = match cfg.guidance {
                GuidanceMode::Cfg => cfg_combine(&vt, &vu, cfg.guidance_scale),
                GuidanceMode::Apg => apg_combine(&vt, &vu, cfg.guidance_scale),
                GuidanceMode::Adg => adg_combine(&vt, &vu, cfg.guidance_scale),
                GuidanceMode::None => vt,
            };
        }
        let xt_before = xt.clone();
        let mut data = xt.data.clone();
        for j in 0..data.len() {
            data[j] = xt.data[j] - vt.data[j] * dt;
        }
        if cfg.method == "sde" && i + 1 < n {
            // Euler-Maruyama: add sqrt(2*dt)*noise scaled by t (flow SDE form)
            let g = (2.0 * dt).sqrt() * t;
            let eps = rng.normals(data.len());
            for j in 0..data.len() { data[j] += g * eps[j]; }
        }
        xt = T::new(xt.shape.clone(), data);
        if let Some(rp) = repaint {
            let (tt, c) = (xt.shape[0], xt.shape[1]);
            let mut d = xt.data.clone();
            for f in 0..tt {
                let m = rp.mask[f];
                for ch in 0..c {
                    let known = (1.0 - t_next) * rp.src.data[f * c + ch] + t_next * rp.noise.data[f * c + ch];
                    d[f * c + ch] = m * d[f * c + ch] + (1.0 - m) * known;
                }
            }
            xt = T::new(xt.shape.clone(), d);
        }
        if cfg.dcw.enabled {
            let mut denoised = xt_before.data.clone();
            for j in 0..denoised.len() { denoised[j] = xt_before.data[j] - vt.data[j] * t; }
            xt = cfg.dcw.apply(&xt, &T::new(xt.shape.clone(), denoised), t);
        }
    }
    Ok(xt)
}
