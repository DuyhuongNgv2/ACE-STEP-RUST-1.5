//! AceStep DiT (Turbo 2B): proj_in, timestep embeds, 24 layers, proj_out.
//! DiT compute precision: BF16 (weights/activations rounded to BF16 at linear
//! boundaries; CPU path accumulates F32 inside matmul, CUDA path uses BF16 tensors).
use crate::condition::{ace_attention, ace_mlp, load, AceCfg};
use crate::ops::{add, conv1d, conv_transpose1d, linear, rms_norm, silu, MaskKind, T};
use crate::safetensors::SafeTensors;

fn bf16_round(x: &T) -> T {
    let data: Vec<f32> = x.data.iter().map(|v| half::bf16::from_f32(*v).to_f32()).collect();
    T::new(x.shape.clone(), data)
}

/// Linear with BF16-rounded input/weight (DiT BF16 compute emulation on CPU).
fn linear_bf16(x: &T, w: &T, bias: Option<&[f32]>) -> T {
    linear(&bf16_round(x), &bf16_round(w), bias)
}

fn timestep_embedding(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0f32; dim];
    for i in 0..half {
        let freq = (-(10000f32.ln()) * i as f32 / half as f32).exp();
        let ang = t * 1000.0 * freq;
        out[i] = ang.cos();
        out[half + i] = ang.sin();
    }
    out
}

/// Returns (temb [2048], timestep_proj [6,2048])
fn time_embed(st: &mut SafeTensors, prefix: &str, t: f32, hidden: usize) -> Result<(Vec<f32>, T), String> {
    let freq = T::new(vec![1, 256], timestep_embedding(t, 256));
    let h = linear(&freq, &load(st, &format!("{prefix}linear_1.weight"))?, Some(&load(st, &format!("{prefix}linear_1.bias"))?.data));
    let h = silu(&h);
    let temb = linear(&h, &load(st, &format!("{prefix}linear_2.weight"))?, Some(&load(st, &format!("{prefix}linear_2.bias"))?.data));
    let act = silu(&temb);
    let proj = linear(&act, &load(st, &format!("{prefix}time_proj.weight"))?, Some(&load(st, &format!("{prefix}time_proj.bias"))?.data));
    Ok((temb.data, proj.reshape(vec![6, hidden])))
}

fn dit_layer(
    st: &mut SafeTensors,
    cfg: &AceCfg,
    layer: usize,
    x: &T,
    enc: &T,
    tproj: &T, // [6,2048]
) -> Result<T, String> {
    let p = format!("decoder.layers.{layer}.");
    let table = load(st, &format!("{p}scale_shift_table"))?; // [1,6,2048]
    let seq = x.shape[0];
    let d = cfg.hidden;
    // params[i] = table[i] + tproj[i]
    let mut params: Vec<Vec<f32>> = Vec::new();
    for i in 0..6 {
        let mut row = vec![0f32; d];
        for j in 0..d {
            row[j] = table.data[i * d + j] + tproj.data[i * d + j];
        }
        params.push(row);
    }
    let modulate = |h: &T, shift: &[f32], scale: &[f32]| -> T {
        let mut out = h.data.clone();
        for i in 0..seq {
            for j in 0..d {
                out[i * d + j] = h.data[i * d + j] * (1.0 + scale[j]) + shift[j];
            }
        }
        T::new(h.shape.clone(), out)
    };
    let gated_add = |x: &T, y: &T, gate: &[f32]| -> T {
        let mut out = x.data.clone();
        for i in 0..seq {
            for j in 0..d {
                out[i * d + j] = x.data[i * d + j] + y.data[i * d + j] * gate[j];
            }
        }
        T::new(x.shape.clone(), out)
    };
    // self-attention (sliding for even layers)
    let normed = rms_norm(x, &load(st, &format!("{p}self_attn_norm.weight"))?.data, cfg.eps);
    let normed = modulate(&normed, &params[0], &params[1]);
    let mask = if cfg.layer_types[layer] == "sliding_attention" {
        MaskKind::SlidingBidirectional(cfg.sliding_window)
    } else {
        MaskKind::Bidirectional
    };
    let attn = ace_attention(st, cfg, &format!("{p}self_attn."), &normed, &normed, mask, true)?;
    let x = gated_add(x, &attn, &params[2]);
    // cross-attention
    let normed = rms_norm(&x, &load(st, &format!("{p}cross_attn_norm.weight"))?.data, cfg.eps);
    let attn = ace_attention(st, cfg, &format!("{p}cross_attn."), &normed, enc, MaskKind::Bidirectional, false)?;
    let x = add(&x, &attn);
    // mlp
    let normed = rms_norm(&x, &load(st, &format!("{p}mlp_norm.weight"))?.data, cfg.eps);
    let normed = modulate(&normed, &params[3], &params[4]);
    let mlp = ace_mlp(st, cfg, &format!("{p}mlp."), &normed)?;
    Ok(gated_add(&x, &mlp, &params[5]))
}

/// DiT forward: latents [T,64], context [T,128], enc [S,2048], t scalar -> velocity [T,64]
pub fn dit_forward(st: &mut SafeTensors, cfg: &AceCfg, latents: &T, context: &T, enc: &T, t: f32) -> Result<T, String> {
    let seq = latents.shape[0];
    // cat context+latents -> [T,192], proj_in conv patch2
    let in_ch = cfg.in_channels;
    let ctx_ch = in_ch - cfg.audio_dim;
    let mut cat = T::zeros(vec![seq, in_ch]);
    for i in 0..seq {
        cat.data[i * in_ch..i * in_ch + ctx_ch].copy_from_slice(&context.data[i * ctx_ch..(i + 1) * ctx_ch]);
        cat.data[i * in_ch + ctx_ch..(i + 1) * in_ch].copy_from_slice(&latents.data[i * cfg.audio_dim..(i + 1) * cfg.audio_dim]);
    }
    // [T,192] -> [192,T] conv1d k2 s2 -> [2048,T/2] -> [T/2,2048]
    let mut ct = T::zeros(vec![in_ch, seq]);
    for i in 0..seq {
        for c in 0..192 {
            ct.data[c * seq + i] = cat.data[i * in_ch + c];
        }
    }
    let proj_w = load(st, "decoder.proj_in.1.weight")?;
    let proj_b = load(st, "decoder.proj_in.1.bias")?;
    let patched = conv1d(&ct, &proj_w, Some(&proj_b.data), cfg.patch_size, 0, 1);
    let t2 = patched.shape[1];
    let mut x = T::zeros(vec![t2, cfg.hidden]);
    for i in 0..t2 {
        for c in 0..cfg.hidden {
            x.data[i * cfg.hidden + c] = patched.data[c * t2 + i];
        }
    }
    // condition embedder
    let enc = linear_bf16(enc, &load(st, "decoder.condition_embedder.weight")?, Some(&load(st, "decoder.condition_embedder.bias")?.data));
    // timestep embeds (t and t-r with r=t in inference -> diff 0)
    let (temb_t, tproj_t) = time_embed(st, "decoder.time_embed.", t, cfg.hidden)?;
    let (temb_r, tproj_r) = time_embed(st, "decoder.time_embed_r.", 0.0, cfg.hidden)?;
    let mut tproj = tproj_t.clone();
    for i in 0..tproj.numel() {
        tproj.data[i] += tproj_r.data[i];
    }
    let mut temb = temb_t.clone();
    for i in 0..temb.len() {
        temb[i] += temb_r[i];
    }
    for layer in 0..cfg.layers {
        x = dit_layer(st, cfg, layer, &x, &enc, &tproj)?;
    }
    // norm_out with scale-shift from temb
    let table = load(st, "decoder.scale_shift_table")?; // [1,2,2048]
    let normed = rms_norm(&x, &load(st, "decoder.norm_out.weight")?.data, cfg.eps);
    let mut out = normed.data.clone();
    for i in 0..t2 {
        for j in 0..cfg.hidden {
            let shift = table.data[j] + temb[j];
            let scale = table.data[cfg.hidden + j] + temb[j];
            out[i * cfg.hidden + j] = normed.data[i * cfg.hidden + j] * (1.0 + scale) + shift;
        }
    }
    // proj_out conv transpose patch2: [2048,T/2] -> [64,T]
    let mut ot = T::zeros(vec![cfg.hidden, t2]);
    for i in 0..t2 {
        for c in 0..cfg.hidden {
            ot.data[c * t2 + i] = out[i * cfg.hidden + c];
        }
    }
    let ow = load(st, "decoder.proj_out.1.weight")?;
    let ob = load(st, "decoder.proj_out.1.bias")?;
    let vel = conv_transpose1d(&ot, &ow, Some(&ob.data), cfg.patch_size, 0);
    let mut result = T::zeros(vec![seq, cfg.audio_dim]);
    for i in 0..seq {
        for c in 0..cfg.audio_dim {
            result.data[i * cfg.audio_dim + c] = vel.data[c * seq + i];
        }
    }
    Ok(result)
}
