//! LM 5Hz text capabilities: audio understanding, create_sample,
//! format_sample, automatic lyrics/metadata generation.
//! Greedy decode over the LM vocabulary (no KV cache yet; short outputs).

use crate::condition::{fsq_from_indices, tokenize};
use crate::models::resolve_dit;
use crate::qwen3::{forward as qwen_forward, lm_logits_last, Qwen3Config};
use crate::safetensors::SafeTensors;
use crate::tasks::audio_to_latent;
use crate::tokenizer::BpeTokenizer;
use std::path::Path;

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
        vocab: j["vocab_size"].as_u64().unwrap_or(217204) as usize,
    })
}

/// Greedy text generation from a prompt. Stops at EOS (151645) or max_new.
pub fn lm_generate_text(model_dir: &Path, lm_model: &str, prompt: &str, max_new: usize) -> Result<String, String> {
    let lm_dir = model_dir.join(lm_model);
    let tok = BpeTokenizer::load(&lm_dir.join("tokenizer.json"))?;
    let cfg = parse_qwen_cfg(&lm_dir.join("config.json"))?;
    let mut st = SafeTensors::open(&lm_dir.join("model.safetensors"))?;
    let mut ids = tok.encode(prompt);
    let start = ids.len();
    for _ in 0..max_new {
        let hidden = qwen_forward(&mut st, &cfg, &ids, "")?;
        let logits = lm_logits_last(&mut st, &cfg, &hidden, "")?;
        let mut best = (0usize, f32::MIN);
        for (i, &v) in logits.iter().enumerate() {
            if v > best.1 { best = (i, v); }
        }
        if best.0 == 151645 { break; }
        ids.push(best.0 as u32);
    }
    Ok(tok.decode(&ids[start..]))
}

/// Audio understanding: WAV -> latent -> FSQ codes -> LM description prompt.
pub fn understand_music(model_dir: &Path, dit_model: &str, lm_model: &str, wav: &Path) -> Result<String, String> {
    let latent = audio_to_latent(model_dir, wav)?;
    let dit = resolve_dit(model_dir, dit_model)?;
    let mut dst = SafeTensors::open(&dit.weights)?;
    let (_q, indices) = tokenize(&mut dst, &dit.cfg, &latent)?;
    let _ = fsq_from_indices(&mut dst, &indices)?;
    drop(dst);
    let codes: Vec<String> = indices.iter().take(50).map(|i| format!("<|audio_code_{i}|>")).collect();
    let prompt = format!("Describe this music in detail: {}", codes.join(""));
    lm_generate_text(model_dir, lm_model, &prompt, 64)
}

/// Create sample: LM expands a short idea into caption + lyrics draft.
pub fn create_sample(model_dir: &Path, lm_model: &str, idea: &str) -> Result<String, String> {
    lm_generate_text(model_dir, lm_model, &format!("Create a song caption and lyrics for: {idea}"), 128)
}

/// Format sample/input: LM normalizes user caption/lyrics into structured form.
pub fn format_sample(model_dir: &Path, lm_model: &str, caption: &str, lyrics: &str) -> Result<String, String> {
    lm_generate_text(model_dir, lm_model, &format!("Format this song input. Caption: {caption}. Lyrics: {lyrics}"), 128)
}

/// Automatic lyrics + metadata generation from a caption.
pub fn generate_lyrics_metadata(model_dir: &Path, lm_model: &str, caption: &str) -> Result<String, String> {
    lm_generate_text(model_dir, lm_model, &format!("Write song lyrics and metadata (title, genre, mood, bpm) for: {caption}"), 160)
}
