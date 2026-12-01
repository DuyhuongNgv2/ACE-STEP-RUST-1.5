//! Condition encoder (text projector + lyric + timbre), FSQ tokenizer/detokenizer.
use crate::ops::{add, apply_rope, attention, linear, rms_norm, silu, MaskKind, T};
use crate::safetensors::SafeTensors;

pub struct AceCfg {
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub eps: f32,
    pub theta: f64,
    pub sliding_window: usize,
    pub layer_types: Vec<String>,
    pub text_hidden: usize,
    pub lyric_layers: usize,
    pub timbre_layers: usize,
    pub pooler_layers: usize,
    pub pool_window: usize,
    pub audio_dim: usize,
    pub timbre_dim: usize,
    pub layers: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub is_turbo: bool,
    pub model_version: String,
}

impl AceCfg {
    pub fn turbo() -> Self {
        let mut layer_types = Vec::new();
        for i in 0..24 {
            layer_types.push(if i % 2 == 0 { "sliding_attention".into() } else { "full_attention".into() });
        }
        Self {
            hidden: 2048, heads: 16, kv_heads: 8, head_dim: 128, intermediate: 6144,
            eps: 1e-6, theta: 1_000_000.0, sliding_window: 128, layer_types,
            text_hidden: 1024, lyric_layers: 8, timbre_layers: 4, pooler_layers: 2,
            pool_window: 5, audio_dim: 64, timbre_dim: 64,
            layers: 24, in_channels: 192, patch_size: 2, is_turbo: true,
            model_version: "turbo".into(),
        }
    }
    /// Build config from a checkpoint config.json (2B and XL families share schema).
    pub fn from_config(path: &std::path::Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let j: serde_json::Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        let layers = j["num_audio_decoder_hidden_layers"].as_u64().or_else(|| j["num_hidden_layers"].as_u64()).unwrap_or(24) as usize;
        let layer_types: Vec<String> = j["layer_types"].as_array()
            .map(|a| a.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect())
            .filter(|v: &Vec<String>| !v.is_empty())
            .unwrap_or_else(|| (0..layers).map(|i| if i % 2 == 0 { "sliding_attention".into() } else { "full_attention".into() }).collect());
        Ok(Self {
            hidden: j["hidden_size"].as_u64().unwrap_or(2048) as usize,
            heads: j["num_attention_heads"].as_u64().unwrap_or(16) as usize,
            kv_heads: j["num_key_value_heads"].as_u64().unwrap_or(8) as usize,
            head_dim: j["head_dim"].as_u64().unwrap_or(128) as usize,
            intermediate: j["intermediate_size"].as_u64().unwrap_or(6144) as usize,
            eps: j["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            theta: j["rope_theta"].as_f64().unwrap_or(1_000_000.0),
            sliding_window: j["sliding_window"].as_u64().unwrap_or(128) as usize,
            layer_types,
            text_hidden: j["text_hidden_dim"].as_u64().unwrap_or(1024) as usize,
            lyric_layers: j["num_lyric_encoder_hidden_layers"].as_u64().unwrap_or(8) as usize,
            timbre_layers: j["num_timbre_encoder_hidden_layers"].as_u64().unwrap_or(4) as usize,
            pooler_layers: j["num_attention_pooler_hidden_layers"].as_u64().unwrap_or(2) as usize,
            pool_window: j["pool_window_size"].as_u64().unwrap_or(5) as usize,
            audio_dim: j["audio_acoustic_hidden_dim"].as_u64().unwrap_or(64) as usize,
            timbre_dim: j["timbre_hidden_dim"].as_u64().unwrap_or(64) as usize,
            layers,
            in_channels: j["in_channels"].as_u64().unwrap_or(192) as usize,
            patch_size: j["patch_size"].as_u64().unwrap_or(2) as usize,
            is_turbo: j["is_turbo"].as_bool().unwrap_or(false),
            model_version: j["model_version"].as_str().unwrap_or("unknown").to_string(),
        })
    }
    /// Tasks supported by this checkpoint family (Model Zoo): Base/XL Base carry
    /// Extract/Lego/Complete; SFT/Turbo do not.
    pub fn supports_track_tasks(&self) -> bool {
        self.model_version.contains("base")
    }
    fn mask_for(&self, layer: usize) -> MaskKind {
        if self.layer_types[layer % self.layer_types.len()] == "sliding_attention" {
            MaskKind::SlidingBidirectional(self.sliding_window)
        } else {
            MaskKind::Bidirectional
        }
    }
}

pub fn load(st: &mut SafeTensors, name: &str) -> Result<T, String> {
    let (shape, data) = st.load(name)?;
    let mut t = T::new(shape, data);
    crate::lora::apply_delta(name, &mut t);
    Ok(t)
}

/// AceStepAttention (self or cross). q from x; k/v from kv_src (== x for self).
pub fn ace_attention(
    st: &mut SafeTensors,
    cfg: &AceCfg,
    prefix: &str,
    x: &T,
    kv_src: &T,
    mask: MaskKind,
    rope: bool,
) -> Result<T, String> {
    let sq = x.shape[0];
    let sk = kv_src.shape[0];
    let qw = load(st, &format!("{prefix}q_proj.weight"))?;
    let kw = load(st, &format!("{prefix}k_proj.weight"))?;
    let vw = load(st, &format!("{prefix}v_proj.weight"))?;
    let ow = load(st, &format!("{prefix}o_proj.weight"))?;
    let qn = load(st, &format!("{prefix}q_norm.weight"))?;
    let kn = load(st, &format!("{prefix}k_norm.weight"))?;
    let mut q = linear(x, &qw, None).reshape(vec![sq, cfg.heads, cfg.head_dim]);
    let mut k = linear(kv_src, &kw, None).reshape(vec![sk, cfg.kv_heads, cfg.head_dim]);
    let v = linear(kv_src, &vw, None).reshape(vec![sk, cfg.kv_heads, cfg.head_dim]);
    q = rms_norm(&q, &qn.data, cfg.eps);
    k = rms_norm(&k, &kn.data, cfg.eps);
    if rope {
        apply_rope(&mut q.data, sq, cfg.heads, cfg.head_dim, cfg.theta);
        apply_rope(&mut k.data, sk, cfg.kv_heads, cfg.head_dim, cfg.theta);
    }
    let attn = attention(&q, &k, &v, mask).reshape(vec![sq, cfg.hidden]);
    Ok(linear(&attn, &ow, None))
}

pub fn ace_mlp(st: &mut SafeTensors, cfg: &AceCfg, prefix: &str, x: &T) -> Result<T, String> {
    let gate = linear(x, &load(st, &format!("{prefix}gate_proj.weight"))?, None);
    let up = linear(x, &load(st, &format!("{prefix}up_proj.weight"))?, None);
    let mut act = silu(&gate);
    for i in 0..act.numel() {
        act.data[i] *= up.data[i];
    }
    let _ = cfg;
    Ok(linear(&act, &load(st, &format!("{prefix}down_proj.weight"))?, None))
}

/// AceStepEncoderLayer (bidirectional, pre-norm).
pub fn encoder_layer(st: &mut SafeTensors, cfg: &AceCfg, prefix: &str, layer: usize, x: &T) -> Result<T, String> {
    let p = format!("{prefix}layers.{layer}.");
    let normed = rms_norm(x, &load(st, &format!("{p}input_layernorm.weight"))?.data, cfg.eps);
    let attn = ace_attention(st, cfg, &format!("{p}self_attn."), &normed, &normed, cfg.mask_for(layer), true)?;
    let x = add(x, &attn);
    let normed = rms_norm(&x, &load(st, &format!("{p}post_attention_layernorm.weight"))?.data, cfg.eps);
    let mlp = ace_mlp(st, cfg, &format!("{p}mlp."), &normed)?;
    Ok(add(&x, &mlp))
}

fn encoder_stack(st: &mut SafeTensors, cfg: &AceCfg, prefix: &str, layers: usize, x: &T) -> Result<T, String> {
    let mut h = x.clone();
    for l in 0..layers {
        h = encoder_layer(st, cfg, prefix, l, &h)?;
    }
    let norm_w = load(st, &format!("{prefix}norm.weight"))?;
    Ok(rms_norm(&h, &norm_w.data, cfg.eps))
}

/// Lyric encoder: inputs_embeds [S,1024] -> [S,2048]
pub fn lyric_encode(st: &mut SafeTensors, cfg: &AceCfg, embeds: &T) -> Result<T, String> {
    let p = "encoder.lyric_encoder.";
    let proj = linear(embeds, &load(st, &format!("{p}embed_tokens.weight"))?, Some(&load(st, &format!("{p}embed_tokens.bias"))?.data));
    encoder_stack(st, cfg, p, cfg.lyric_layers, &proj)
}

/// Timbre encoder: packed acoustic [T,64] (batch 1) -> [1,2048] (position 0 output)
pub fn timbre_encode(st: &mut SafeTensors, cfg: &AceCfg, acoustic: &T) -> Result<T, String> {
    let p = "encoder.timbre_encoder.";
    let proj = linear(acoustic, &load(st, &format!("{p}embed_tokens.weight"))?, Some(&load(st, &format!("{p}embed_tokens.bias"))?.data));
    let h = encoder_stack(st, cfg, p, cfg.timbre_layers, &proj)?;
    Ok(T::new(vec![1, cfg.hidden], h.data[..cfg.hidden].to_vec()))
}

/// Condition encoder: text [St,1024], lyric embeds [Sl,1024], timbre acoustic [Tt,64]
/// -> packed [Sl+1+St, 2048] (lyric, timbre, text order per pack_sequences with all-valid masks)
pub fn condition_encode(st: &mut SafeTensors, cfg: &AceCfg, text: &T, lyric: &T, timbre_acoustic: &T) -> Result<T, String> {
    let text_h = linear(text, &load(st, "encoder.text_projector.weight")?, None);
    let lyric_h = lyric_encode(st, cfg, lyric)?;
    let timbre_h = timbre_encode(st, cfg, timbre_acoustic)?;
    let total = lyric_h.shape[0] + timbre_h.shape[0] + text_h.shape[0];
    let mut data = Vec::with_capacity(total * cfg.hidden);
    data.extend_from_slice(&lyric_h.data);
    data.extend_from_slice(&timbre_h.data);
    data.extend_from_slice(&text_h.data);
    Ok(T::new(vec![total, cfg.hidden], data))
}

/// AttentionPooler: patches [T,P,D] -> [T,D] (special token at position 0)
pub fn attention_pool(st: &mut SafeTensors, cfg: &AceCfg, patches: &T) -> Result<T, String> {
    let (t, p, d) = (patches.shape[0], patches.shape[1], patches.shape[2]);
    let pre = "tokenizer.attention_pooler.";
    let flat = patches.reshape(vec![t * p, d]);
    let proj = linear(&flat, &load(st, &format!("{pre}embed_tokens.weight"))?, Some(&load(st, &format!("{pre}embed_tokens.bias"))?.data));
    let special = load(st, &format!("{pre}special_token"))?;
    // build [T, P+1, D]
    let mut seq = T::zeros(vec![t * (p + 1), d]);
    for i in 0..t {
        seq.data[i * (p + 1) * d..i * (p + 1) * d + d].copy_from_slice(&special.data[..d]);
        seq.data[i * (p + 1) * d + d..(i + 1) * (p + 1) * d]
            .copy_from_slice(&proj.data[i * p * d..(i + 1) * p * d]);
    }
    // run layers per patch group: treat each group independently with shared positions 0..P
    let mut out = T::zeros(vec![t, d]);
    for i in 0..t {
        let group = T::new(vec![p + 1, d], seq.data[i * (p + 1) * d..(i + 1) * (p + 1) * d].to_vec());
        let h = encoder_stack(st, cfg, pre, cfg.pooler_layers, &group)?;
        out.data[i * d..(i + 1) * d].copy_from_slice(&h.data[..d]);
    }
    Ok(out)
}

pub const FSQ_LEVELS: [i64; 6] = [8, 8, 8, 5, 5, 5];

fn fsq_codebook_size() -> i64 {
    FSQ_LEVELS.iter().product()
}

/// FSQ quantize: x [T,2048] -> (quantized [T,2048], indices [T])
/// ResidualFSQ(dim=2048, levels, num_quantizers=1): project_in 2048->6, quantize, project_out 6->2048.
pub fn fsq_quantize(st: &mut SafeTensors, x: &T) -> Result<(T, Vec<i64>), String> {
    let pre = "tokenizer.quantizer.";
    let proj_in = load(st, &format!("{pre}project_in.weight"))?;
    let proj_in_b = load(st, &format!("{pre}project_in.bias"))?;
    let proj_out = load(st, &format!("{pre}project_out.weight"))?;
    let proj_out_b = load(st, &format!("{pre}project_out.bias"))?;
    let z = linear(x, &proj_in, Some(&proj_in_b.data)); // [T,6]
    let t = z.shape[0];
    let mut codes = vec![0f32; t * 6];
    let mut indices = vec![0i64; t];
    for i in 0..t {
        let mut idx: i64 = 0;
        let mut mult: i64 = 1;
        for j in 0..6 {
            let l = FSQ_LEVELS[j];
            // vector_quantize_pytorch FSQ.bound (eps=1e-3):
            // half_l=(L-1)*(1+eps)/2; offset=0.5 if L even; shift=atanh(offset/half_l);
            // bounded=tanh(z+shift)*half_l-offset; code=round(bounded)/(L//2)
            let half_l = (l as f64 - 1.0) * 1.001 / 2.0;
            let offset = if l % 2 == 0 { 0.5 } else { 0.0 };
            let shift = (offset / half_l).atanh();
            let half_width = (l / 2) as f64;
            let v = z.data[i * 6 + j] as f64;
            let bounded = (v + shift).tanh() * half_l - offset;
            let q = bounded.round();
            codes[i * 6 + j] = (q / half_width) as f32;
            let digit = (q + half_width) as i64;
            idx += digit * mult;
            mult *= l;
        }
        indices[i] = idx;
    }
    let codes_t = T::new(vec![t, 6], codes);
    let quantized = linear(&codes_t, &proj_out, Some(&proj_out_b.data));
    Ok((quantized, indices))
}

/// FSQ dequantize from indices: indices [T] -> quantized [T,2048]
pub fn fsq_from_indices(st: &mut SafeTensors, indices: &[i64]) -> Result<T, String> {
    let pre = "tokenizer.quantizer.";
    let proj_out = load(st, &format!("{pre}project_out.weight"))?;
    let proj_out_b = load(st, &format!("{pre}project_out.bias"))?;
    let t = indices.len();
    let mut codes = vec![0f32; t * 6];
    for i in 0..t {
        let mut rem = indices[i];
        for j in 0..6 {
            let l = FSQ_LEVELS[j];
            let digit = rem % l;
            rem /= l;
            let half = (l / 2) as f32;
            codes[i * 6 + j] = (digit as f32 - half) / half;
        }
    }
    let _ = fsq_codebook_size();
    Ok(linear(&T::new(vec![t, 6], codes), &proj_out, Some(&proj_out_b.data)))
}

/// Audio tokenizer: acoustic [T,64] -> (quantized [T/5,2048], indices)
pub fn tokenize(st: &mut SafeTensors, cfg: &AceCfg, acoustic: &T) -> Result<(T, Vec<i64>), String> {
    let proj = linear(acoustic, &load(st, "tokenizer.audio_acoustic_proj.weight")?, Some(&load(st, "tokenizer.audio_acoustic_proj.bias")?.data));
    let t = proj.shape[0] / cfg.pool_window;
    let patches = proj.reshape(vec![t, cfg.pool_window, cfg.hidden]);
    let pooled = attention_pool(st, cfg, &patches)?;
    fsq_quantize(st, &pooled)
}

/// Detokenizer: quantized [T,2048] -> acoustic [T*5,64]
pub fn detokenize(st: &mut SafeTensors, cfg: &AceCfg, quantized: &T) -> Result<T, String> {
    let pre = "detokenizer.";
    let t = quantized.shape[0];
    let proj = linear(quantized, &load(st, &format!("{pre}embed_tokens.weight"))?, Some(&load(st, &format!("{pre}embed_tokens.bias"))?.data));
    let special = load(st, &format!("{pre}special_tokens"))?; // [1,P,D]
    let p = cfg.pool_window;
    let mut out = T::zeros(vec![t * p, cfg.audio_dim]);
    for i in 0..t {
        let mut group = T::zeros(vec![p, cfg.hidden]);
        for j in 0..p {
            for d in 0..cfg.hidden {
                group.data[j * cfg.hidden + d] = proj.data[i * cfg.hidden + d] + special.data[j * cfg.hidden + d];
            }
        }
        let h = encoder_stack(st, cfg, pre, cfg.pooler_layers, &group)?;
        let acoustic = linear(&h, &load(st, &format!("{pre}proj_out.weight"))?, Some(&load(st, &format!("{pre}proj_out.bias"))?.data));
        out.data[i * p * cfg.audio_dim..(i + 1) * p * cfg.audio_dim].copy_from_slice(&acoustic.data);
    }
    Ok(out)
}
