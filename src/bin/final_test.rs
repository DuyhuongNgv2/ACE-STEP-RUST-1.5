//! Internal final-completion tests (CPU). Usage: final_test <checkpoint_dir>
use acestep_rust_native::ops::T;
use acestep_rust_native::sampler::{sample_with_config, GuidanceMode, SamplerConfig};
use acestep_rust_native::tokenizer::BpeTokenizer;
use acestep_rust_native::{lora, models, registry, vae};
use acestep_rust_native::safetensors::SafeTensors;
use std::path::PathBuf;

fn main() {
    let ckpt = PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| "checkpoint".into()));
    let mut pass = 0; let mut total = 0;
    let mut check = |name: &str, ok: bool, detail: String| {
        total += 1; if ok { pass += 1; }
        println!("[{}] {} {}", if ok { "PASS" } else { "FAIL" }, name, detail);
    };
    // catalog
    check("catalog", models::DIT_MODELS.len() == 6 && models::LM_MODELS.len() == 3, "6 DiT + 3 LM".into());
    let dit = models::resolve_dit(&ckpt, "acestep-v15-turbo");
    check("resolve turbo", dit.is_ok(), dit.map(|d| d.cfg.model_version).unwrap_or_default());
    // registry
    match registry::verify(&ckpt, &[]) {
        Ok(lines) => check("registry sha256", true, format!("{} entries", lines.len())),
        Err(e) => check("registry sha256", false, e),
    }
    // tokenizer decode roundtrip
    match BpeTokenizer::load(&ckpt.join("Qwen3-Embedding-0.6B/tokenizer.json")) {
        Ok(tok) => {
            let ids = tok.encode("Hello world, this is a test!");
            let back = tok.decode(&ids);
            check("tokenizer roundtrip", back.contains("Hello world"), back);
        }
        Err(e) => check("tokenizer roundtrip", false, e),
    }
    // sampler SDE + CFG finite
    let noise = T::new(vec![10, 64], vec![0.5; 640]);
    let mut scfg = SamplerConfig::default();
    scfg.method = "sde".into(); scfg.guidance = GuidanceMode::Cfg; scfg.guidance_scale = 2.0;
    let out = sample_with_config(noise, &scfg, None, |x, _t, _u| Ok(x.clone()));
    check("sampler sde+cfg finite", out.map(|t| t.data.iter().all(|v| v.is_finite())).unwrap_or(false), "".into());
    // VAE encode/decode roundtrip short
    match SafeTensors::open(&ckpt.join("vae/diffusion_pytorch_model.safetensors")) {
        Ok(mut vst) => {
            let audio = T::new(vec![2, 1920], (0..3840).map(|i| ((i % 1920) as f32 / 48000.0 * 440.0 * 6.28318).sin() * 0.5).collect());
            match vae::encode(&mut vst, &audio).and_then(|lat| vae::decode(&mut vst, &lat)) {
                Ok(rec) => {
                    let finite = rec.data.iter().all(|v| v.is_finite());
                    let rms = (rec.data.iter().map(|v| v * v).sum::<f32>() / rec.numel() as f32).sqrt();
                    check("vae roundtrip", finite && rms > 0.01, format!("rms={rms:.4} shape={:?}", rec.shape));
                }
                Err(e) => check("vae roundtrip", false, e),
            }
        }
        Err(e) => check("vae roundtrip", false, e),
    }
    // LoRA train + adapter inference
    {
        let w = T::zeros(vec![8, 8]);
        let xs: Vec<Vec<f32>> = (0..16).map(|i| (0..8).map(|j| ((i * 8 + j) as f32).sin()).collect()).collect();
        let ys: Vec<Vec<f32>> = xs.iter().map(|x| x.iter().map(|v| v * 2.0).collect()).collect();
        let cfg = lora::TrainConfig { rank: 4, lr: 0.05, epochs: 30, seed: 42, mixed_precision: true };
        let out_path = std::env::temp_dir().join("final_test_adapter.safetensors");
        match lora::train_lora_linear(&w, &xs, &ys, &cfg, &out_path, None) {
            Ok(res) => {
                let decreased = res.losses.last().unwrap_or(&1.0) < res.losses.first().unwrap_or(&0.0);
                let ad = lora::load_adapter(&out_path, 1.0);
                check("lora train+load", decreased && ad.is_ok(),
                    format!("loss {:.4} -> {:.4}", res.losses.first().unwrap_or(&0.0), res.losses.last().unwrap_or(&0.0)));
            }
            Err(e) => check("lora train+load", false, e),
        }
    }
    println!("TOTAL {pass}/{total}");
    if pass != total { std::process::exit(1); }
}
