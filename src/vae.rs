//! Oobleck VAE decoder (FP32 upcast), overlapped chunked decode.
use crate::condition::load;
use crate::ops::{conv1d, conv_transpose1d, snake_beta, weight_norm, T};
use crate::safetensors::SafeTensors;

fn wn_conv(st: &mut SafeTensors, prefix: &str) -> Result<(T, Option<Vec<f32>>), String> {
    let v = load(st, &format!("{prefix}.weight_v"))?;
    let g = load(st, &format!("{prefix}.weight_g"))?;
    let w = weight_norm(&v, &g.data);
    let bias = load(st, &format!("{prefix}.bias")).ok().map(|b| b.data);
    Ok((w, bias))
}

fn res_unit(st: &mut SafeTensors, prefix: &str, x: &T, dilation: usize) -> Result<T, String> {
    let a1 = load(st, &format!("{prefix}.snake1.alpha"))?;
    let b1 = load(st, &format!("{prefix}.snake1.beta"))?;
    let h = snake_beta(x, &a1.data, &b1.data);
    let (w1, bias1) = wn_conv(st, &format!("{prefix}.conv1"))?;
    let h = conv1d(&h, &w1, bias1.as_deref(), 1, 3 * dilation, dilation);
    let a2 = load(st, &format!("{prefix}.snake2.alpha"))?;
    let b2 = load(st, &format!("{prefix}.snake2.beta"))?;
    let h = snake_beta(&h, &a2.data, &b2.data);
    let (w2, bias2) = wn_conv(st, &format!("{prefix}.conv2"))?;
    let h = conv1d(&h, &w2, bias2.as_deref(), 1, 0, 1);
    let mut out = x.data.clone();
    for i in 0..out.len() {
        out[i] += h.data[i];
    }
    Ok(T::new(x.shape.clone(), out))
}

/// Decoder: latent [64,T] -> audio [2,T*1920]
pub fn decode(st: &mut SafeTensors, latent: &T) -> Result<T, String> {
    let (w, b) = wn_conv(st, "decoder.conv1")?;
    let mut h = conv1d(latent, &w, b.as_deref(), 1, 3, 1);
    let strides = [10usize, 6, 4, 4, 2];
    let dilations = [1usize, 3, 9];
    for block in 0..5 {
        let bp = format!("decoder.block.{block}");
        let a = load(st, &format!("{bp}.snake1.alpha"))?;
        let be = load(st, &format!("{bp}.snake1.beta"))?;
        h = snake_beta(&h, &a.data, &be.data);
        let (w, b) = wn_conv(st, &format!("{bp}.conv_t1"))?;
        let stride = strides[block];
        let kernel = w.shape[2];
        // diffusers Oobleck: padding = ceil(stride/2)? conv_transpose with kernel=2*stride,
        // padding=stride/2 gives output T*stride. Use padding = (kernel-stride)/2.
        let padding = (kernel - stride) / 2;
        h = conv_transpose1d(&h, &w, b.as_deref(), stride, padding);
        for (ui, &dil) in dilations.iter().enumerate() {
            h = res_unit(st, &format!("{bp}.res_unit{}", ui + 1), &h, dil)?;
        }
    }
    let a = load(st, "decoder.snake1.alpha")?;
    let be = load(st, "decoder.snake1.beta")?;
    h = snake_beta(&h, &a.data, &be.data);
    let (w, b) = wn_conv(st, "decoder.conv2")?;
    Ok(conv1d(&h, &w, b.as_deref(), 1, 3, 1))
}

/// Overlapped chunked decode: split latent into chunks with overlap frames,
/// decode each, trim overlap regions (no crossfade seams beyond trim).
pub fn decode_chunked(st: &mut SafeTensors, latent: &T, chunk: usize, overlap: usize) -> Result<T, String> {
    let (c, t) = (latent.shape[0], latent.shape[1]);
    if t <= chunk {
        return decode(st, latent);
    }
    let upsample = 1920usize;
    let mut out = T::zeros(vec![2, t * upsample]);
    let mut start = 0usize;
    while start < t {
        let end = (start + chunk).min(t);
        let ctx_start = start.saturating_sub(overlap);
        let ctx_end = (end + overlap).min(t);
        let mut sub = T::zeros(vec![c, ctx_end - ctx_start]);
        for ch in 0..c {
            sub.data[ch * (ctx_end - ctx_start)..(ch + 1) * (ctx_end - ctx_start)]
                .copy_from_slice(&latent.data[ch * t + ctx_start..ch * t + ctx_end]);
        }
        let dec = decode(st, &sub)?;
        let trim_left = (start - ctx_start) * upsample;
        let take = (end - start) * upsample;
        for ch in 0..2 {
            out.data[ch * t * upsample + start * upsample..ch * t * upsample + start * upsample + take]
                .copy_from_slice(&dec.data[ch * dec.shape[1] + trim_left..ch * dec.shape[1] + trim_left + take]);
        }
        start = end;
    }
    Ok(out)
}

/// Encoder: audio [2,T] -> latent [64,T/1920] (mean half of 128ch output).
/// Oobleck encoder: conv1 k7, 5 blocks (res units dil 1/3/9, snake, strided conv
/// ratios 2/4/4/6/10), snake, conv2 -> 128ch; latent = first 64 channels.
pub fn encode(st: &mut SafeTensors, audio: &T) -> Result<T, String> {
    let (w, b) = wn_conv(st, "encoder.conv1")?;
    let mut h = conv1d(audio, &w, b.as_deref(), 1, 3, 1);
    let ratios = [2usize, 4, 4, 6, 10];
    let dilations = [1usize, 3, 9];
    for block in 0..5 {
        let bp = format!("encoder.block.{block}");
        for (ui, &dil) in dilations.iter().enumerate() {
            h = res_unit(st, &format!("{bp}.res_unit{}", ui + 1), &h, dil)?;
        }
        let a = load(st, &format!("{bp}.snake1.alpha"))?;
        let be = load(st, &format!("{bp}.snake1.beta"))?;
        h = snake_beta(&h, &a.data, &be.data);
        let (w, b) = wn_conv(st, &format!("{bp}.conv1"))?;
        let stride = ratios[block];
        h = conv1d(&h, &w, b.as_deref(), stride, stride / 2, 1);
    }
    let a = load(st, "encoder.snake1.alpha")?;
    let be = load(st, "encoder.snake1.beta")?;
    h = snake_beta(&h, &a.data, &be.data);
    let (w, b) = wn_conv(st, "encoder.conv2")?;
    let out = conv1d(&h, &w, b.as_deref(), 1, 1, 1); // [128,T]
    let t = out.shape[1];
    let mut latent = T::zeros(vec![64, t]);
    for c in 0..64 {
        latent.data[c * t..(c + 1) * t].copy_from_slice(&out.data[c * t..(c + 1) * t]);
    }
    Ok(latent)
}
