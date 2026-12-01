use acestep_rust_native::condition::{condition_encode, detokenize, fsq_from_indices, fsq_quantize, AceCfg};
use acestep_rust_native::dit::dit_forward;
use acestep_rust_native::ops::T;
use acestep_rust_native::qwen3::{forward as qwen_forward, lm_logits_last, Qwen3Config};
use acestep_rust_native::resample::resample_sinc_kaiser;
use acestep_rust_native::rng::PhiloxRng;
use acestep_rust_native::safetensors::SafeTensors;
use acestep_rust_native::sampler::{euler_sample, Dcw, SHIFT3_SCHEDULE};
use acestep_rust_native::tokenizer::BpeTokenizer;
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

fn compare(name: &str, got: &T, want: &T) {
    assert_eq!(got.shape, want.shape, "{name} shape mismatch {:?} vs {:?}", got.shape, want.shape);
    let mut max_abs = 0f32;
    let mut max_rel = 0f32;
    for i in 0..got.numel() {
        let d = (got.data[i] - want.data[i]).abs();
        if d > max_abs { max_abs = d; }
        let r = d / (want.data[i].abs() + 1e-6);
        if r > max_rel { max_rel = r; }
    }
    println!("{name}: max_abs={max_abs:.3e} max_rel={max_rel:.3e}");
}

fn main() {
    let ckpt = PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| "checkpoint".into()));
    let fix = PathBuf::from(std::env::args().nth(2).unwrap_or_else(|| "fixtures".into()));
    let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fix.join("manifest.json")).unwrap()).unwrap();
    let ace = AceCfg::turbo();
    let qcfg = Qwen3Config { hidden: 1024, layers: 28, heads: 16, kv_heads: 8, head_dim: 128, intermediate: 3072, eps: 1e-6, theta: 1_000_000.0, vocab: 151669 };

    // tokenizer parity
    let tok_fix: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fix.join("tokenizer_fixture.json")).unwrap()).unwrap();
    for name in ["Qwen3-Embedding-0.6B", "acestep-5Hz-lm-0.6B"] {
        let tok = BpeTokenizer::load(&ckpt.join(format!("{name}/tokenizer.json"))).unwrap();
        let mut ok = 0;
        let mut total = 0;
        for (sent, ids) in tok_fix[name].as_object().unwrap() {
            total += 1;
            let want: Vec<u32> = ids.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            let got = tok.encode(sent);
            if got == want { ok += 1; } else { println!("TOKENIZER MISMATCH {name} {sent:?}: got {got:?} want {want:?}"); }
        }
        println!("tokenizer {name}: {ok}/{total} sentences exact");
    }

    // philox
    let mut rng = PhiloxRng::new(42, 0, 0);
    let got = T::new(vec![1, 16], rng.normals(16));
    compare("philox_normals", &got, &load_fixture(&fix, "philox_normals", &manifest));

    // qwen encoder
    let cap_ids: Vec<u32> = load_fixture(&fix, "qwen_cap_ids", &manifest).data.iter().map(|v| *v as u32).collect();
    let lyr_ids: Vec<u32> = load_fixture(&fix, "qwen_lyr_ids", &manifest).data.iter().map(|v| *v as u32).collect();
    let mut qst = SafeTensors::open(&ckpt.join("Qwen3-Embedding-0.6B/model.safetensors")).unwrap();
    let text_h = qwen_forward(&mut qst, &qcfg, &cap_ids, "").unwrap();
    compare("qwen_text_hidden", &text_h, &load_fixture(&fix, "qwen_text_hidden", &manifest));
    let lyric_emb = qwen_forward(&mut qst, &qcfg, &lyr_ids, "").unwrap();
    compare("qwen_lyric_emb", &lyric_emb, &load_fixture(&fix, "qwen_lyric_emb", &manifest));
    drop(qst);

    // LM logits
    let mut lst = SafeTensors::open(&ckpt.join("acestep-5Hz-lm-0.6B/model.safetensors")).unwrap();
    let lm_h = qwen_forward(&mut lst, &qcfg, &cap_ids, "").unwrap();
    let logits = lm_logits_last(&mut lst, &qcfg, &lm_h, "").unwrap();
    compare("lm_logits", &T::new(vec![1, logits.len()], logits), &load_fixture(&fix, "lm_logits", &manifest));
    drop(lst);

    // condition
    let mut dst = SafeTensors::open(&ckpt.join("acestep-v15-turbo/model.safetensors")).unwrap();
    let timbre_ac = load_fixture(&fix, "timbre_acoustic", &manifest);
    let cond = condition_encode(&mut dst, &ace, &text_h, &lyric_emb, &timbre_ac).unwrap();
    compare("condition_out", &cond, &load_fixture(&fix, "condition_out", &manifest));

    // FSQ
    let pooled = load_fixture(&fix, "fsq_input", &manifest);
    let (quant, idx) = fsq_quantize(&mut dst, &pooled).unwrap();
    compare("fsq_quantized", &quant, &load_fixture(&fix, "fsq_quantized", &manifest));
    let want_idx = load_fixture(&fix, "fsq_indices", &manifest);
    let idx_ok = idx.iter().zip(&want_idx.data).all(|(a, b)| *a as f32 == *b);
    println!("fsq_indices exact: {idx_ok}");
    let requant = fsq_from_indices(&mut dst, &idx).unwrap();
    compare("fsq_requantized", &requant, &quant);

    // detokenizer
    let detok = detokenize(&mut dst, &ace, &quant).unwrap();
    compare("detok_out", &detok, &load_fixture(&fix, "detok_out", &manifest));

    // DiT velocity
    let lat = load_fixture(&fix, "dit_latents", &manifest);
    let ctx = load_fixture(&fix, "dit_context", &manifest);
    let vel = dit_forward(&mut dst, &ace, &lat, &ctx, &cond, 0.75).unwrap();
    compare("dit_velocity", &vel, &load_fixture(&fix, "dit_velocity", &manifest));

    // VAE
    let mut vst = SafeTensors::open(&ckpt.join("vae/diffusion_pytorch_model.safetensors")).unwrap();
    let vlat = load_fixture(&fix, "vae_latent", &manifest);
    let vout = vae::decode(&mut vst, &vlat).unwrap();
    compare("vae_out", &vout, &load_fixture(&fix, "vae_out", &manifest));
    let vchunk = vae::decode_chunked(&mut vst, &vlat, 1, 1).unwrap();
    compare("vae_chunked_vs_unchunked", &vchunk, &vout);
    drop(vst);

    // resample self-check: 440Hz sine 22050 -> 48000, energy preserved approx
    let sine: Vec<f32> = (0..22050).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 22050.0).sin()).collect();
    let rs = resample_sinc_kaiser(&sine, 22050, 48000);
    let rms = (rs.iter().map(|v| v * v).sum::<f32>() / rs.len() as f32).sqrt();
    println!("resample 22050->48000: len={} rms={rms:.4} (expect ~0.7071)", rs.len());

    // E2E short
    let noise = load_fixture(&fix, "e2e_noise", &manifest);
    let mut ctx_e = T::zeros(vec![20, 128]);
    for i in 0..20 {
        for c in 0..64 {
            ctx_e.data[i * 128 + 64 + c] = 1.0;
        }
    }
    let dcw = Dcw { enabled: true, mode: "double".into(), scaler: 0.05, high_scaler: 0.02 };
    let latent = euler_sample(noise, &SHIFT3_SCHEDULE, &dcw, |x, t| dit_forward(&mut dst, &ace, x, &ctx_e, &cond, t)).unwrap();
    compare("e2e_latent", &latent, &load_fixture(&fix, "e2e_latent", &manifest));
    drop(dst);
    let mut vst = SafeTensors::open(&ckpt.join("vae/diffusion_pytorch_model.safetensors")).unwrap();
    let mut lat_ct = T::zeros(vec![64, 20]);
    for i in 0..20 {
        for c in 0..64 {
            lat_ct.data[c * 20 + i] = latent.data[i * 64 + c];
        }
    }
    let audio = vae::decode(&mut vst, &lat_ct).unwrap();
    compare("e2e_audio", &audio, &load_fixture(&fix, "e2e_audio", &manifest));
    println!("PARITY DONE");
}
