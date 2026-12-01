//! Windowed-sinc resampler with Kaiser window (audio input -> 48 kHz).

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let x2 = x * x / 4.0;
    for k in 1..30 {
        term *= x2 / (k as f64 * k as f64);
        sum += term;
    }
    sum
}

fn kaiser(x: f64, beta: f64) -> f64 {
    if x.abs() > 1.0 {
        return 0.0;
    }
    bessel_i0(beta * (1.0 - x * x).sqrt()) / bessel_i0(beta)
}

/// Resample mono f32 audio from src_rate to dst_rate (48_000 target use).
/// Kaiser beta 8.6 (~90 dB stopband), half-width 16 zero crossings.
pub fn resample_sinc_kaiser(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if src_rate == dst_rate {
        return input.to_vec();
    }
    let ratio = dst_rate as f64 / src_rate as f64;
    let out_len = ((input.len() as f64) * ratio).round() as usize;
    let cutoff = ratio.min(1.0); // anti-alias when downsampling
    let half_width = 16.0f64;
    let beta = 8.6f64;
    let mut out = vec![0f32; out_len];
    for n in 0..out_len {
        let center = n as f64 / ratio;
        let start = (center - half_width / cutoff).ceil() as i64;
        let end = (center + half_width / cutoff).floor() as i64;
        let mut acc = 0f64;
        let mut wsum = 0f64;
        for m in start..=end {
            if m < 0 || m as usize >= input.len() {
                continue;
            }
            let x = (center - m as f64) * cutoff;
            let sinc = if x.abs() < 1e-9 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
            let w = kaiser(x / half_width, beta);
            let coef = sinc * w * cutoff;
            acc += input[m as usize] as f64 * coef;
            wsum += coef;
        }
        out[n] = if wsum.abs() > 1e-12 { (acc / wsum) as f32 } else { 0.0 };
    }
    out
}
