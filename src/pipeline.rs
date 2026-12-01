//! End-to-end Text2Music pipeline (Turbo 2B).
use crate::condition::{condition_encode, detokenize, fsq_from_indices, AceCfg};
use crate::dit::dit_forward;
use crate::ops::T;
use crate::qwen3::{forward as qwen_forward, lm_logits_last, Qwen3Config};
use crate::registry;
use crate::rng::PhiloxRng;
use crate::safetensors::SafeTensors;
use crate::sampler::{euler_sample, Dcw, SHIFT3_SCHEDULE};
use crate::tokenizer::BpeTokenizer;
use crate::vae;
use std::path::{Path, PathBuf};

pub struct PipelineConfig {
    pub ckpt: PathBuf,
    pub caption: String,
    pub lyrics: String,
    pub duration_sec: f32,
    pub seed: u64,
    pub use_lm: bool,
    pub dcw: Dcw,
}

fn parse_qwen_cfg(path: &Path) -> Result<Qwen3Config, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let j: serde_json::Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    Ok(Qwen3Config {
        hidden: j["hidden_size"].as_u64().unwrap_or(1024) as usize,
        layers: j["num_hidden_layers"].as_u64().unwrap_or(28) as usize,
        heads: j["num_attention_heads"].as_u64().unwrap_or(16) as usize,
        kv_heads: j["num_key_value_heads"].as_u64().unwrap_or(8) as usize,
        head_dim: j["head_dim"].as_u64().unwrap_or(128) as usize,
        intermediate: j["intermediate_size"].as_u64().unwrap_or(3072) as usize,
        eps: j["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
        theta: j["rope_theta"].as_f64().unwrap_or(1_000_000.0),
        vocab: j["vocab_size"].as_u64().unwrap_or(151669) as usize,
    })
}

fn load_silence(ckpt: &Path, t: usize) -> T {
    // silence_latent.bin exported by tools/export_silence.py (f32 [frames,64])
    let p = ckpt.join("silence_latent.bin");
    if let Ok(raw) = std::fs::read(&p) {
        let frames = raw.len() / 4 / 64;
        let mut data = vec![0f32; t * 64];
        let mut finite = true;
        for i in 0..t.min(frames) {
            for c in 0..64 {
                let off = (i * 64 + c) * 4;
                let v = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                finite &= v.is_finite();
                data[i * 64 + c] = v;
            }
        }
        if finite {
            return T::new(vec![t, 64], data);
        }
    }
    T::zeros(vec![t, 64])
}

fn audio_code_token_ids(tok: &BpeTokenizer) -> Vec<u32> {
    // audio code tokens are added tokens named <|audio_code_N|>; discover via encode probe
    let mut ids = Vec::new();
    for n in 0..64000 {
        let s = format!("<|audio_code_{n}|>");
        let enc = tok.encode(&s);
        if enc.len() == 1 {
            ids.push(enc[0]);
        } else {
            break;
        }
    }
    ids
}

pub fn generate(cfg: &PipelineConfig) -> Result<T, String> {
    // 1. registry verify (stage: registry)
    let _lines = registry::verify(&cfg.ckpt, &[])?;
    let ace = AceCfg::turbo();
    let latent_t = ((cfg.duration_sec * 25.0).round() as usize).max(10);
    let latent_t = latent_t + (latent_t % 2); // patch_size 2

    // 2. text encoding (stage: Qwen3 encoder; tensors dropped after stage)
    let (text_hidden, lyric_hidden) = {
        let tok = BpeTokenizer::load(&cfg.ckpt.join("Qwen3-Embedding-0.6B/tokenizer.json"))?;
        let qcfg = parse_qwen_cfg(&cfg.ckpt.join("Qwen3-Embedding-0.6B/config.json"))?;
        let mut st = SafeTensors::open(&cfg.ckpt.join("Qwen3-Embedding-0.6B/model.safetensors"))?;
        let cap_ids = tok.encode(&cfg.caption);
        let lyr_ids = tok.encode(&cfg.lyrics);
        let th = qwen_forward(&mut st, &qcfg, &cap_ids, "")?;
        let lh = qwen_forward(&mut st, &qcfg, &lyr_ids, "")?;
        (th, lh)
    };

    // 3. LM codes -> FSQ detokenize -> src latents (stage: LM)
    let src_latents = if cfg.use_lm {
        let tok = BpeTokenizer::load(&cfg.ckpt.join("acestep-5Hz-lm-0.6B/tokenizer.json"))?;
        let lcfg = parse_qwen_cfg(&cfg.ckpt.join("acestep-5Hz-lm-0.6B/config.json"))?;
        let code_ids = audio_code_token_ids(&tok);
        if code_ids.is_empty() {
            return Err("no audio code tokens found in LM tokenizer".into());
        }
        let mut prompt = tok.encode(&cfg.caption);
        prompt.extend(tok.encode(&cfg.lyrics));
        let n_codes = latent_t / 5;
        let mut st = SafeTensors::open(&cfg.ckpt.join("acestep-5Hz-lm-0.6B/model.safetensors"))?;
        let mut codes: Vec<i64> = Vec::new();
        for _ in 0..n_codes {
            let hidden = qwen_forward(&mut st, &lcfg, &prompt, "")?;
            let logits = lm_logits_last(&mut st, &lcfg, &hidden, "")?;
            let mut best: Option<(usize, f32)> = None;
            for (ci, &tid) in code_ids.iter().enumerate() {
                let v = logits[tid as usize];
                if best.map(|(_, bv)| v > bv).unwrap_or(true) {
                    best = Some((ci, v));
                }
            }
            let (ci, _) = best.unwrap();
            codes.push(ci as i64);
            prompt.push(code_ids[ci]);
        }
        drop(st);
        // FSQ detokenize codes -> 25Hz hints
        let mut dst = SafeTensors::open(&cfg.ckpt.join("acestep-v15-turbo/model.safetensors"))?;
        let quantized = fsq_from_indices(&mut dst, &codes)?;
        let hints = detokenize(&mut dst, &ace, &quantized)?;
        // crop/pad to latent_t
        let mut src = T::zeros(vec![latent_t, 64]);
        let take = hints.shape[0].min(latent_t);
        src.data[..take * 64].copy_from_slice(&hints.data[..take * 64]);
        src
    } else {
        load_silence(&cfg.ckpt, latent_t)
    };

    // 4. condition + context (stage: condition/DiT)
    let mut dst = SafeTensors::open(&cfg.ckpt.join("acestep-v15-turbo/model.safetensors"))?;
    let timbre_acoustic = load_silence(&cfg.ckpt, 750.min(latent_t.max(1)));
    let enc = condition_encode(&mut dst, &ace, &text_hidden, &lyric_hidden, &timbre_acoustic)?;
    let mut context = T::zeros(vec![latent_t, 128]);
    for i in 0..latent_t {
        context.data[i * 128..i * 128 + 64].copy_from_slice(&src_latents.data[i * 64..(i + 1) * 64]);
        for c in 0..64 {
            context.data[i * 128 + 64 + c] = 1.0; // chunk mask ones
        }
    }
    // 5. noise (Philox, seed-locked) + sampler (FP32 updates)
    let mut rng = PhiloxRng::new(cfg.seed, 0, 0);
    let noise = T::new(vec![latent_t, 64], rng.normals(latent_t * 64));
    let latent = euler_sample(noise, &SHIFT3_SCHEDULE, &cfg.dcw, |x, t| {
        dit_forward(&mut dst, &ace, x, &context, &enc, t)
    })?;
    drop(dst);

    // 6. VAE decode (stage: VAE, FP32, chunked)
    let mut vst = SafeTensors::open(&cfg.ckpt.join("vae/diffusion_pytorch_model.safetensors"))?;
    let mut latent_ct = T::zeros(vec![64, latent_t]);
    for i in 0..latent_t {
        for c in 0..64 {
            latent_ct.data[c * latent_t + i] = latent.data[i * 64 + c];
        }
    }
    let audio = vae::decode_chunked(&mut vst, &latent_ct, 50, 5)?;
    // [2,T] -> interleaved
    let t = audio.shape[1];
    let mut interleaved = vec![0f32; t * 2];
    for i in 0..t {
        interleaved[2 * i] = audio.data[i];
        interleaved[2 * i + 1] = audio.data[t + i];
    }
    Ok(T::new(vec![t, 2], interleaved))
}
