//! Tensor ops on Vec<f32> with Candle matmul/conv kernels (CPU here, CUDA on PC build).
use candle_core::{DType, Device, Tensor};

#[derive(Clone, Debug)]
pub struct T {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl T {
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Self {
        Self { shape, data }
    }
    pub fn zeros(shape: Vec<usize>) -> Self {
        let n: usize = shape.iter().product();
        Self { shape, data: vec![0.0; n] }
    }
    pub fn numel(&self) -> usize {
        self.data.len()
    }
    pub fn reshape(&self, shape: Vec<usize>) -> Self {
        Self { shape, data: self.data.clone() }
    }
}

fn candle_matmul(a: &[f32], m: usize, k: usize, b: &[f32], n: usize) -> Vec<f32> {
    // a: [m,k], b: [k,n] -> [m,n]
    let dev = Device::Cpu;
    let ta = Tensor::new(a.to_vec(), &dev).unwrap().reshape((m, k)).unwrap();
    let tb = Tensor::new(b.to_vec(), &dev).unwrap().reshape((k, n)).unwrap();
    let tc = ta.matmul(&tb).unwrap();
    tc.flatten_all().unwrap().to_vec1::<f32>().unwrap()
}

/// x [M,K] @ W^T where W [N,K]; optional bias [N].
pub fn linear(x: &T, w: &T, bias: Option<&[f32]>) -> T {
    let (m, k) = (x.shape[0], x.shape[1]);
    let n = w.shape[0];
    let dev = Device::Cpu;
    let ta = Tensor::new(x.data.clone(), &dev).unwrap().reshape((m, k)).unwrap();
    let tw = Tensor::new(w.data.clone(), &dev).unwrap().reshape((n, k)).unwrap();
    let tc = ta.matmul(&tw.t().unwrap()).unwrap();
    let mut out = tc.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    if let Some(b) = bias {
        for i in 0..m {
            for j in 0..n {
                out[i * n + j] += b[j];
            }
        }
    }
    T::new(vec![m, n], out)
}

pub fn rms_norm(x: &T, weight: &[f32], eps: f32) -> T {
    let d = *x.shape.last().unwrap();
    let rows = x.numel() / d;
    let mut out = vec![0f32; x.numel()];
    for r in 0..rows {
        let row = &x.data[r * d..(r + 1) * d];
        // f64 accumulation: sequential f32 summation drifts from pairwise/BLAS
        // reference sums over long rows (shadow fingerprint dit_velocity).
        let ms: f64 = row.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / d as f64;
        let inv = (1.0 / (ms + eps as f64).sqrt()) as f32;
        for j in 0..d {
            out[r * d + j] = row[j] * inv * weight[j];
        }
    }
    T::new(x.shape.clone(), out)
}

pub fn silu(x: &T) -> T {
    let data: Vec<f32> = x.data.iter().map(|v| v / (1.0 + (-v).exp())).collect();
    T::new(x.shape.clone(), data)
}

pub fn add(a: &T, b: &T) -> T {
    let data: Vec<f32> = a.data.iter().zip(&b.data).map(|(x, y)| x + y).collect();
    T::new(a.shape.clone(), data)
}

/// RoPE (Qwen3 style): x [S, H, D], positions 0..S-1, theta.
pub fn apply_rope(x: &mut [f32], seq: usize, heads: usize, dim: usize, theta: f64) {
    let half = dim / 2;
    let mut cos = vec![0f64; seq * half];
    let mut sin = vec![0f64; seq * half];
    for p in 0..seq {
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f64 / dim as f64);
            let ang = p as f64 * freq;
            cos[p * half + i] = ang.cos();
            sin[p * half + i] = ang.sin();
        }
    }
    for s in 0..seq {
        for h in 0..heads {
            let base = (s * heads + h) * dim;
            let orig: Vec<f32> = x[base..base + dim].to_vec();
            for i in 0..dim {
                let c = cos[s * half + (i % half)] as f32;
                let sn = sin[s * half + (i % half)] as f32;
                let rot = if i < half { -orig[i + half] } else { orig[i - half] };
                x[base + i] = orig[i] * c + rot * sn;
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum MaskKind {
    Causal,
    Bidirectional,
    SlidingBidirectional(usize),
}

/// Attention: q [Sq,H,D], k [Sk,Hkv,D], v [Sk,Hkv,D] -> [Sq,H,D]. GQA repeat.
pub fn attention(q: &T, k: &T, v: &T, mask: MaskKind) -> T {
    let (sq, h, d) = (q.shape[0], q.shape[1], q.shape[2]);
    let (sk, hkv) = (k.shape[0], k.shape[1]);
    let groups = h / hkv;
    let scale = 1.0 / (d as f32).sqrt();
    let mut out = vec![0f32; sq * h * d];
    for head in 0..h {
        let kvh = head / groups;
        for i in 0..sq {
            let mut scores = vec![f32::NEG_INFINITY; sk];
            let mut mx = f32::NEG_INFINITY;
            for j in 0..sk {
                let allowed = match mask {
                    MaskKind::Causal => j <= i,
                    MaskKind::Bidirectional => true,
                    MaskKind::SlidingBidirectional(w) => (i as i64 - j as i64).abs() <= w as i64,
                };
                if allowed {
                    let mut s = 0f64;
                    for t in 0..d {
                        s += q.data[(i * h + head) * d + t] as f64 * k.data[(j * hkv + kvh) * d + t] as f64;
                    }
                    scores[j] = (s * scale as f64) as f32;
                    if scores[j] > mx {
                        mx = scores[j];
                    }
                }
            }
            let mut sum = 0f64;
            for j in 0..sk {
                if scores[j] > f32::NEG_INFINITY / 2.0 {
                    scores[j] = ((scores[j] - mx) as f64).exp() as f32;
                    sum += scores[j] as f64;
                } else {
                    scores[j] = 0.0;
                }
            }
            for t in 0..d {
                let mut acc = 0f64;
                for j in 0..sk {
                    acc += scores[j] as f64 / sum * v.data[(j * hkv + kvh) * d + t] as f64;
                }
                out[(i * h + head) * d + t] = acc as f32;
            }
        }
    }
    T::new(vec![sq, h, d], out)
}

/// Conv1d via candle: x [Cin,T], w [Cout,Cin,K] -> [Cout,Tout]
pub fn conv1d(x: &T, w: &T, bias: Option<&[f32]>, stride: usize, padding: usize, dilation: usize) -> T {
    let dev = Device::Cpu;
    let (cin, t) = (x.shape[0], x.shape[1]);
    let (cout, _, kk) = (w.shape[0], w.shape[1], w.shape[2]);
    let tx = Tensor::new(x.data.clone(), &dev).unwrap().reshape((1, cin, t)).unwrap();
    let tw = Tensor::new(w.data.clone(), &dev).unwrap().reshape((cout, cin, kk)).unwrap();
    let mut y = tx.conv1d(&tw, padding, stride, dilation, 1).unwrap();
    if let Some(b) = bias {
        let tb = Tensor::new(b.to_vec(), &dev).unwrap().reshape((1, cout, 1)).unwrap();
        y = y.broadcast_add(&tb).unwrap();
    }
    let tout = y.dims()[2];
    let data = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let _ = DType::F32;
    T::new(vec![cout, tout], data)
}

/// ConvTranspose1d via candle: x [Cin,T], w [Cin,Cout,K] -> [Cout,Tout]
pub fn conv_transpose1d(x: &T, w: &T, bias: Option<&[f32]>, stride: usize, padding: usize) -> T {
    let dev = Device::Cpu;
    let (cin, t) = (x.shape[0], x.shape[1]);
    let (cout, kk) = (w.shape[1], w.shape[2]);
    let tx = Tensor::new(x.data.clone(), &dev).unwrap().reshape((1, cin, t)).unwrap();
    let tw = Tensor::new(w.data.clone(), &dev).unwrap().reshape((cin, cout, kk)).unwrap();
    let mut y = tx.conv_transpose1d(&tw, padding, 0, stride, 1, 1).unwrap();
    if let Some(b) = bias {
        let tb = Tensor::new(b.to_vec(), &dev).unwrap().reshape((1, cout, 1)).unwrap();
        y = y.broadcast_add(&tb).unwrap();
    }
    let tout = y.dims()[2];
    let data = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    T::new(vec![cout, tout], data)
}

/// SnakeBeta: x + (1/beta) * sin^2(alpha * x), alpha/beta per channel [C]
pub fn snake_beta(x: &T, alpha: &[f32], beta: &[f32]) -> T {
    let (c, t) = (x.shape[0], x.shape[1]);
    let mut out = x.data.clone();
    for ch in 0..c {
        // diffusers SnakeBeta logscale: effective alpha/beta = exp(stored)
        let a = alpha[ch].exp();
        let b = beta[ch].exp();
        for i in 0..t {
            let v = x.data[ch * t + i];
            let s = (a * v).sin();
            out[ch * t + i] = v + (1.0 / b) * s * s;
        }
    }
    T::new(x.shape.clone(), out)
}

/// Weight-normed conv weight: w = g * v / ||v||_per_out_channel. v [Cout,...], g [Cout]
pub fn weight_norm(v: &T, g: &[f32]) -> T {
    let cout = v.shape[0];
    let per = v.numel() / cout;
    let mut out = vec![0f32; v.numel()];
    for c in 0..cout {
        let slice = &v.data[c * per..(c + 1) * per];
        let norm: f32 = slice.iter().map(|x| x * x).sum::<f32>().sqrt();
        let s = g[c] / norm;
        for i in 0..per {
            out[c * per + i] = slice[i] * s;
        }
    }
    T::new(v.shape.clone(), out)
}
