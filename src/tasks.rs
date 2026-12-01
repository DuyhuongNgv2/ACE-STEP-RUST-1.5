//! Music tasks: Text2Music, Cover, Repaint, Extract, Lego, Complete,
//! Flow-Edit, Retake, Remix. All tasks run the same DiT sampler core with
//! task-specific context/mask/initial-latent construction (Gate 0 semantics).

use crate::condition::{condition_encode, detokenize, fsq_from_indices, AceCfg};
use crate::dit::dit_forward;
use crate::models::{resolve_dit, MemoryPlan};
use crate::ops::T;
use crate::qwen3::{forward as qwen_forward, lm_logits_last, Qwen3Config};
use crate::rng::PhiloxRng;
use crate::safetensors::SafeTensors;
use crate::sampler::{sample_with_config, RepaintSpec, SamplerConfig};
use crate::tokenizer::BpeTokenizer;
use crate::{registry, resample, vae};
use std::path::{Path, PathBuf};

#[derive(Clone, PartialEq, Debug)]
pub enum Task {
    Text2Music, Cover, Repaint, Extract, Lego, Complete, FlowEdit, Retake, Remix,
}

impl Task {
    pub fn parse(s: &str) -> Result<Task, String> {
        Ok(match s {
            "text2music" => Task::Text2Music,
            "cover" => Task::Cover,
            "repaint" => Task::Repaint,
            "extract" => Task::Extract,
            "lego" => Task::Lego,
            "complete" => Task::Complete,
            "flow-edit" | "flow_edit" => Task::FlowEdit,
            "retake" => Task::Retake,
            "remix" => Task::Remix,
            other => return Err(format!("unknown task {other}")),
        })
    }
    pub fn needs_track_checkpoint(&self) -> bool {
        matches!(self, Task::Extract | Task::Lego | Task::Complete)
    }
    pub fn needs_source_audio(&self) -> bool {
        !matches!(self, Task::Text2Music)
    }
    /// Task instruction prepended to the caption (semantics per Gate 0 source
    /// trace of task_utils TASK_INSTRUCTIONS; exact wording Not verified).
    pub fn instruction(&self, track: &str) -> String {
        match self {
            Task::Text2Music => String::new(),
            Task::Cover => "Cover the source song with a new arrangement: ".into(),
            Task::Repaint => "Regenerate the selected region of the source song: ".into(),
            Task::Extract => format!("Extract the {track} track from the source song: "),
            Task::Lego => format!("Add the {track} track to the source song: "),
            Task::Complete => "Complete the missing part of the source song: ".into(),
            Task::FlowEdit => "Edit the source song toward the target description: ".into(),
            Task::Retake => "Retake the source song with variation: ".into(),
            Task::Remix => "Remix the source song: ".into(),
        }
    }
}

pub struct TaskConfig {
    pub model_dir: PathBuf,
    pub dit_model: String,
    pub lm_model: String,
    pub task: Task,
    pub caption: String,
    pub lyrics: String,
    pub track_name: String,
    pub source_audio: Option<PathBuf>, // WAV 16-bit PCM
    pub duration_sec: f32,
    pub repaint_start: f32, // seconds
    pub repaint_end: f32,
    pub cover_strength: f32, // 0..1
    pub retake_variance: f32,
    pub sampler: SamplerConfig,
    pub use_lm: bool,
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

/// Read 16-bit PCM WAV (mono/stereo) -> interleaved f32 + sample rate.
pub fn read_wav(path: &Path) -> Result<(Vec<f32>, u32, usize), String> {
    let raw = std::fs::read(path).map_err(|e| e.to_string())?;
    if raw.len() < 44 || &raw[0..4] != b"RIFF" { return Err("not a WAV file".into()); }
    let channels = u16::from_le_bytes([raw[22], raw[23]]) as usize;
    let rate = u32::from_le_bytes([raw[24], raw[25], raw[26], raw[27]]);
    let bits = u16::from_le_bytes([raw[34], raw[35]]);
    if bits != 16 { return Err(format!("only 16-bit PCM WAV supported, got {bits}")); }
    // find data chunk
    let mut off = 12usize;
    let mut data_off = 44usize;
    while off + 8 <= raw.len() {
        let size = u32::from_le_bytes([raw[off + 4], raw[off + 5], raw[off + 6], raw[off + 7]]) as usize;
        if &raw[off..off + 4] == b"data" { data_off = off + 8; break; }
        off += 8 + size;
    }
    let mut out = Vec::new();
    let mut i = data_off;
    while i + 1 < raw.len() {
        out.push(i16::from_le_bytes([raw[i], raw[i + 1]]) as f32 / 32768.0);
        i += 2;
    }
    Ok((out, rate, channels.max(1)))
}

/// Source audio -> 25Hz latent [T,64] via resample 48k + VAE encode.
pub fn audio_to_latent(model_dir: &Path, wav_path: &Path) -> Result<T, String> {
    let (samples, rate, channels) = read_wav(wav_path)?;
    let frames = samples.len() / channels;
    // deinterleave to [2,T]
    let mut stereo = vec![0f32; frames * 2];
    for i in 0..frames {
        stereo[i] = samples[i * channels];
        stereo[frames + i] = if channels > 1 { samples[i * channels + 1] } else { samples[i * channels] };
    }
    let audio = if rate != 48000 {
        let l = resample::resample_sinc_kaiser(&stereo[..frames], rate, 48000);
        let r = resample::resample_sinc_kaiser(&stereo[frames..], rate, 48000);
        let t = l.len().min(r.len());
        let mut d = vec![0f32; t * 2];
        d[..t].copy_from_slice(&l[..t]);
        d[t..].copy_from_slice(&r[..t]);
        T::new(vec![2, t], d)
    } else {
        T::new(vec![2, frames], stereo)
    };
    // pad to multiple of 1920
    let t = audio.shape[1];
    let padded = ((t + 1919) / 1920) * 1920;
    let mut d = vec![0f32; padded * 2];
    d[..t].copy_from_slice(&audio.data[..t]);
    d[padded..padded + t].copy_from_slice(&audio.data[t..]);
    let audio = T::new(vec![2, padded], d);
    let mut vst = SafeTensors::open(&model_dir.join("vae/diffusion_pytorch_model.safetensors"))?;
    let latent_ct = vae::encode(&mut vst, &audio)?; // [64,T]
    let lt = latent_ct.shape[1];
    let mut latent = T::zeros(vec![lt, 64]);
    for i in 0..lt {
        for c in 0..64 { latent.data[i * 64 + c] = latent_ct.data[c * lt + i]; }
    }
    Ok(latent)
}

fn lm_codes_to_src(cfg: &TaskConfig, latent_t: usize) -> Result<T, String> {
    let lm_dir = cfg.model_dir.join(&cfg.lm_model);
    let tok = BpeTokenizer::load(&lm_dir.join("tokenizer.json"))?;
    let lcfg = parse_qwen_cfg(&lm_dir.join("config.json"))?;
    let mut code_ids = Vec::new();
    for n in 0..64000 {
        let enc = tok.encode(&format!("<|audio_code_{n}|>"));
        if enc.len() == 1 { code_ids.push(enc[0]); } else { break; }
    }
    if code_ids.is_empty() { return Err("no audio code tokens in LM tokenizer".into()); }
    let mut prompt = tok.encode(&cfg.caption);
    prompt.extend(tok.encode(&cfg.lyrics));
    let mut st = SafeTensors::open(&lm_dir.join("model.safetensors"))?;
    let mut codes: Vec<i64> = Vec::new();
    for _ in 0..latent_t / 5 {
        let hidden = qwen_forward(&mut st, &lcfg, &prompt, "")?;
        let logits = lm_logits_last(&mut st, &lcfg, &hidden, "")?;
        let mut best = (0usize, f32::MIN);
        for (ci, &tid) in code_ids.iter().enumerate() {
            let v = logits[tid as usize];
            if v > best.1 { best = (ci, v); }
        }
        codes.push(best.0 as i64);
        prompt.push(code_ids[best.0]);
    }
    drop(st);
    let dit = resolve_dit(&cfg.model_dir, &cfg.dit_model)?;
    let mut dst = SafeTensors::open(&dit.weights)?;
    let quantized = fsq_from_indices(&mut dst, &codes)?;
    let hints = detokenize(&mut dst, &dit.cfg, &quantized)?;
    let mut src = T::zeros(vec![latent_t, 64]);
    let take = hints.shape[0].min(latent_t);
    src.data[..take * 64].copy_from_slice(&hints.data[..take * 64]);
    Ok(src)
}

/// Run one music task end-to-end. Returns interleaved stereo audio [T,2].
pub fn run_task(cfg: &TaskConfig) -> Result<T, String> {
    let dit = resolve_dit(&cfg.model_dir, &cfg.dit_model)?;
    let ace: &AceCfg = &dit.cfg;
    if cfg.task.needs_track_checkpoint() && !ace.supports_track_tasks() {
        return Err(format!("task requires Base/XL Base checkpoint; {} does not support Extract/Lego/Complete", cfg.dit_model));
    }
    let _ = registry::verify(&cfg.model_dir, &[]);
    let plan = MemoryPlan::for_vram(12, if cfg.dit_model.contains("xl") { "XL" } else { "2B" });

    // source latent (stage: VAE encode, released after)
    let src_latent: Option<T> = match &cfg.source_audio {
        Some(p) => Some(audio_to_latent(&cfg.model_dir, p)?),
        None => None,
    };
    if cfg.task.needs_source_audio() && src_latent.is_none() {
        return Err("task requires source audio".into());
    }
    let latent_t = match &src_latent {
        Some(s) => s.shape[0],
        None => {
            let t = ((cfg.duration_sec * 25.0).round() as usize).max(10);
            t + (t % 2)
        }
    };

    // text encoding (stage: Qwen3)
    let caption_full = format!("{}{}", cfg.task.instruction(&cfg.track_name), cfg.caption);
    let (text_hidden, lyric_hidden) = {
        let tok = BpeTokenizer::load(&cfg.model_dir.join("Qwen3-Embedding-0.6B/tokenizer.json"))?;
        let qcfg = parse_qwen_cfg(&cfg.model_dir.join("Qwen3-Embedding-0.6B/config.json"))?;
        let mut st = SafeTensors::open(&cfg.model_dir.join("Qwen3-Embedding-0.6B/model.safetensors"))?;
        let th = qwen_forward(&mut st, &qcfg, &tok.encode(&caption_full), "")?;
        let lh = qwen_forward(&mut st, &qcfg, &tok.encode(&cfg.lyrics), "")?;
        (th, lh)
    };

    // context src: LM hints (text2music), source latent (audio tasks), silence fallback
    let src = match (&src_latent, cfg.use_lm) {
        (Some(s), _) => {
            let mut out = T::zeros(vec![latent_t, 64]);
            let take = s.shape[0].min(latent_t);
            out.data[..take * 64].copy_from_slice(&s.data[..take * 64]);
            out
        }
        (None, true) => lm_codes_to_src(cfg, latent_t)?,
        (None, false) => T::zeros(vec![latent_t, 64]),
    };

    // mask per task
    let mut mask = vec![1f32; latent_t];
    match cfg.task {
        Task::Repaint | Task::Complete => {
            let s = (cfg.repaint_start * 25.0) as usize;
            let e = ((cfg.repaint_end * 25.0) as usize).min(latent_t);
            for m in mask.iter_mut() { *m = 0.0; }
            for f in s..e { mask[f] = 1.0; }
        }
        _ => {}
    }

    let mut dst = SafeTensors::open(&dit.weights)?;
    let timbre = src.clone();
    let enc = condition_encode(&mut dst, ace, &text_hidden, &lyric_hidden, &timbre)?;
    let ctx_ch = ace.in_channels - ace.audio_dim;
    let mut context = T::zeros(vec![latent_t, ctx_ch]);
    for i in 0..latent_t {
        context.data[i * ctx_ch..i * ctx_ch + 64].copy_from_slice(&src.data[i * 64..(i + 1) * 64]);
        for c in 64..ctx_ch { context.data[i * ctx_ch + c] = mask[i]; }
    }

    let mut rng = PhiloxRng::new(cfg.sampler.seed, 0, 0);
    let noise = T::new(vec![latent_t, 64], rng.normals(latent_t * 64));
    // initial latent by task
    let init = match cfg.task {
        Task::Cover | Task::Remix => {
            let s = cfg.cover_strength.clamp(0.0, 1.0);
            let mut d = noise.data.clone();
            for j in 0..d.len() { d[j] = s * noise.data[j] + (1.0 - s) * src.data[j]; }
            T::new(noise.shape.clone(), d)
        }
        Task::Retake => {
            let v = cfg.retake_variance.clamp(0.0, 1.0);
            let mut d = noise.data.clone();
            for j in 0..d.len() { d[j] = v * noise.data[j] + (1.0 - v) * src.data[j]; }
            T::new(noise.shape.clone(), d)
        }
        _ => noise.clone(),
    };
    let repaint = if matches!(cfg.task, Task::Repaint | Task::Complete) {
        Some(RepaintSpec { src: src.clone(), mask: mask.clone(), noise: noise.clone() })
    } else { None };

    let mut scfg = cfg.sampler.clone();
    if cfg.task == Task::FlowEdit { scfg.dcw.enabled = false; } // Flow-Edit v1 forces DCW off
    let latent = if cfg.task == Task::FlowEdit {
        // velocity = v_target - v_source_prompt (source prompt = empty caption enc)
        let empty_text = {
            let tok = BpeTokenizer::load(&cfg.model_dir.join("Qwen3-Embedding-0.6B/tokenizer.json"))?;
            let qcfg = parse_qwen_cfg(&cfg.model_dir.join("Qwen3-Embedding-0.6B/config.json"))?;
            let mut st = SafeTensors::open(&cfg.model_dir.join("Qwen3-Embedding-0.6B/model.safetensors"))?;
            qwen_forward(&mut st, &qcfg, &tok.encode(""), "")?
        };
        let enc_src = condition_encode(&mut dst, ace, &empty_text, &lyric_hidden, &timbre)?;
        sample_with_config(init, &scfg, repaint.as_ref(),
            |x, t, uncond| {
                if uncond {
                    dit_forward(&mut dst, ace, x, &context, &enc_src, t)
                } else {
                    let vt = dit_forward(&mut dst, ace, x, &context, &enc, t)?;
                    let vs = dit_forward(&mut dst, ace, x, &context, &enc_src, t)?;
                    let mut d = vt.data.clone();
                    for j in 0..d.len() { d[j] = vs.data[j] + (vt.data[j] - vs.data[j]); }
                    Ok(T::new(vt.shape.clone(), d))
                }
            })?
    } else {
        sample_with_config(init, &scfg, repaint.as_ref(),
            |x, t, _uncond| dit_forward(&mut dst, ace, x, &context, &enc, t))?
    };
    drop(dst);

    // VAE decode (stage: VAE)
    let mut vst = SafeTensors::open(&cfg.model_dir.join("vae/diffusion_pytorch_model.safetensors"))?;
    let mut latent_ct = T::zeros(vec![64, latent_t]);
    for i in 0..latent_t {
        for c in 0..64 { latent_ct.data[c * latent_t + i] = latent.data[i * 64 + c]; }
    }
    let audio = vae::decode_chunked(&mut vst, &latent_ct, plan.vae_chunk_frames, plan.vae_overlap_frames)?;
    let t = audio.shape[1];
    let mut interleaved = vec![0f32; t * 2];
    for i in 0..t {
        interleaved[2 * i] = audio.data[i];
        interleaved[2 * i + 1] = audio.data[t + i];
    }
    Ok(T::new(vec![t, 2], interleaved))
}
