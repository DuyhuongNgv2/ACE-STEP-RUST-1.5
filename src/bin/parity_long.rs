//! Long E2E parity: Rust vs Python Golden Reference fixtures (T=150, ~6s).
//! Same condition fixture, same Philox seed-42 noise, same 8-step Euler
//! shift3 + DCW double schedule as Phase 2 short parity, longer latent.
//! Usage: parity_long <checkpoint_dir> <fixtures_long_dir>
use acestep_rust_native::condition::AceCfg;
use acestep_rust_native::dit::dit_forward;
use acestep_rust_native::ops::T;
use acestep_rust_native::safetensors::SafeTensors;
use acestep_rust_native::sampler::{euler_sample, Dcw, SHIFT3_SCHEDULE};
use acestep_rust_native::vae;
use std::path::PathBuf;

fn load_fixture(dir: &PathBuf, name: &str, manifest: &serde_json::Value) -> T {
    let shape: Vec<usize> = manifest[name].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    let raw = std::fs::read(dir.join(format!("{name}.bin"))).unwrap();
    let mut data = Vec::new();
    for i in 0..raw.len() / 4 {
        data.push(f32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]));
    }
    T::new(shape, data)
}

fn metrics(name: &str, got: &T, want: &T) -> (f32, f32, f64) {
    assert_eq!(got.shape, want.shape, "{name} shape mismatch {:?} vs {:?}", got.shape, want.shape);
    let mut max_abs = 0f32;
    let mut se = 0f64;
    let mut sw = 0f64;
    let mut dot = 0f64;
    let mut sg = 0f64;
    for i in 0..got.numel() {
        let d = (got.data[i] - want.data[i]) as f64;
        if d.abs() as f32 > max_abs { max_abs = d.abs() as f32; }
        se += d * d;
        sw += (want.data[i] as f64).powi(2);
        sg += (got.data[i] as f64).powi(2);
        dot += got.data[i] as f64 * want.data[i] as f64;
    }
    let rms = (se / got.numel() as f64).sqrt() as f32;
    let corr = dot / (sg.sqrt() * sw.sqrt() + 1e-30);
    println!("{name}: max_abs={max_abs:.3e} rms_err={rms:.3e} corr={corr:.6} shape={:?}", got.shape);
    (max_abs, rms, corr)
}

fn main() {
    let ckpt = PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| "checkpoint".into()));
    let fix = PathBuf::from(std::env::args().nth(2).unwrap_or_else(|| "fixtures_long".into()));
    let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fix.join("manifest.json")).unwrap()).unwrap();
    let ace = AceCfg::turbo();
    let cond = load_fixture(&fix, "condition_out", &manifest);
    let noise = load_fixture(&fix, "e2e_noise", &manifest);
    let t = noise.shape[0];
    println!("long parity: T={t} latent frames (~{:.1}s at 25Hz)", t as f32 / 25.0);
    let mut ctx_e = T::zeros(vec![t, 128]);
    for i in 0..t {
        for c in 0..64 {
            ctx_e.data[i * 128 + 64 + c] = 1.0;
        }
    }
    let dcw = Dcw { enabled: true, mode: "double".into(), scaler: 0.05, high_scaler: 0.02 };
    let mut dst = SafeTensors::open(&ckpt.join("acestep-v15-turbo/model.safetensors")).unwrap();
    let latent = euler_sample(noise, &SHIFT3_SCHEDULE, &dcw, |x, tt| dit_forward(&mut dst, &ace, x, &ctx_e, &cond, tt)).unwrap();
    drop(dst);
    let (lat_max, _lat_rms, lat_corr) = metrics("e2e_long_latent", &latent, &load_fixture(&fix, "e2e_latent", &manifest));
    let mut vst = SafeTensors::open(&ckpt.join("vae/diffusion_pytorch_model.safetensors")).unwrap();
    let mut lat_ct = T::zeros(vec![64, t]);
    for i in 0..t {
        for c in 0..64 {
            lat_ct.data[c * t + i] = latent.data[i * 64 + c];
        }
    }
    let audio = vae::decode(&mut vst, &lat_ct).unwrap();
    let (aud_max, _aud_rms, aud_corr) = metrics("e2e_long_audio", &audio, &load_fixture(&fix, "e2e_audio", &manifest));
    // Phase 2 short thresholds were latent 3.173e-3 / audio 1.812e-3 max_abs;
    // long run allows accumulated drift up to 2e-2 with corr >= 0.999.
    let pass = lat_max <= 2e-2 && aud_max <= 2e-2 && lat_corr >= 0.999 && aud_corr >= 0.999;
    println!("LONG PARITY {}", if pass { "PASS" } else { "FAIL" });
    if !pass { std::process::exit(1); }
}
