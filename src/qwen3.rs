//! Qwen3 transformer (embedding encoder + causal LM share this core).
use crate::ops::{apply_rope, attention, linear, rms_norm, silu, MaskKind, T};
use crate::safetensors::SafeTensors;

pub struct Qwen3Config {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub eps: f32,
    pub theta: f64,
    pub vocab: usize,
}

fn load(st: &mut SafeTensors, prefix: &str, name: &str) -> Result<T, String> {
    let cands = vec![
        format!("{prefix}{name}"),
        format!("model.{prefix}{name}"),
        name.to_string(),
    ];
    let (shape, data) = st.load_candidates(&cands)?;
    Ok(T::new(shape, data))
}

fn layer_forward(
    st: &mut SafeTensors,
    cfg: &Qwen3Config,
    layer: usize,
    x: &T,
    prefix: &str,
) -> Result<T, String> {
    let seq = x.shape[0];
    let p = format!("{prefix}layers.{layer}.");
    // attention
    let normed = rms_norm(x, &load(st, &p, "input_layernorm.weight")?.data, cfg.eps);
    let qw = load(st, &p, "self_attn.q_proj.weight")?;
    let kw = load(st, &p, "self_attn.k_proj.weight")?;
    let vw = load(st, &p, "self_attn.v_proj.weight")?;
    let ow = load(st, &p, "self_attn.o_proj.weight")?;
    let qn = load(st, &p, "self_attn.q_norm.weight")?;
    let kn = load(st, &p, "self_attn.k_norm.weight")?;
    let mut q = linear(&normed, &qw, None).reshape(vec![seq, cfg.heads, cfg.head_dim]);
    let mut k = linear(&normed, &kw, None).reshape(vec![seq, cfg.kv_heads, cfg.head_dim]);
    let v = linear(&normed, &vw, None).reshape(vec![seq, cfg.kv_heads, cfg.head_dim]);
    q = rms_norm(&q, &qn.data, cfg.eps);
    k = rms_norm(&k, &kn.data, cfg.eps);
    apply_rope(&mut q.data, seq, cfg.heads, cfg.head_dim, cfg.theta);
    apply_rope(&mut k.data, seq, cfg.kv_heads, cfg.head_dim, cfg.theta);
    let attn = attention(&q, &k, &v, MaskKind::Causal).reshape(vec![seq, cfg.heads * cfg.head_dim]);
    let attn_out = linear(&attn, &ow, None);
    let x = crate::ops::add(x, &attn_out);
    // mlp
    let normed = rms_norm(&x, &load(st, &p, "post_attention_layernorm.weight")?.data, cfg.eps);
    let gate = linear(&normed, &load(st, &p, "mlp.gate_proj.weight")?, None);
    let up = linear(&normed, &load(st, &p, "mlp.up_proj.weight")?, None);
    let mut act = silu(&gate);
    for i in 0..act.numel() {
        act.data[i] *= up.data[i];
    }
    let down = linear(&act, &load(st, &p, "mlp.down_proj.weight")?, None);
    Ok(crate::ops::add(&x, &down))
}

/// Full forward: token ids -> last hidden states [S, hidden]
pub fn forward(
    st: &mut SafeTensors,
    cfg: &Qwen3Config,
    token_ids: &[u32],
    prefix: &str,
) -> Result<T, String> {
    let seq = token_ids.len();
    let emb = load(st, prefix, "embed_tokens.weight")?;
    let mut x = T::zeros(vec![seq, cfg.hidden]);
    for (i, &id) in token_ids.iter().enumerate() {
        let src = &emb.data[id as usize * cfg.hidden..(id as usize + 1) * cfg.hidden];
        x.data[i * cfg.hidden..(i + 1) * cfg.hidden].copy_from_slice(src);
    }
    for layer in 0..cfg.layers {
        x = layer_forward(st, cfg, layer, &x, prefix)?;
    }
    let norm_w = load(st, prefix, "norm.weight")?;
    Ok(rms_norm(&x, &norm_w.data, cfg.eps))
}

/// LM logits for last position: hidden [S,H] -> logits [vocab] (tied embeddings)
pub fn lm_logits_last(st: &mut SafeTensors, cfg: &Qwen3Config, hidden: &T, prefix: &str) -> Result<Vec<f32>, String> {
    let seq = hidden.shape[0];
    let last = T::new(vec![1, cfg.hidden], hidden.data[(seq - 1) * cfg.hidden..].to_vec());
    // lm_head may exist separately; fall back to tied embed_tokens
    let head = match load(st, prefix, "lm_head.weight") {
        Ok(h) => h,
        Err(_) => load(st, prefix, "embed_tokens.weight")?,
    };
    let logits = linear(&last, &head, None);
    Ok(logits.data)
}
