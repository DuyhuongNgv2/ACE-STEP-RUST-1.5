//! Regression tests for the shadow fingerprint `dit_velocity:<=1e-1`
//! (vi_song, first divergent sampler step 5): long f32 summations in
//! rms_norm / attention drifted from pairwise/BLAS reference sums.
//! Fix: f64 accumulation in those reductions. These tests lock the
//! accumulation accuracy against an f64 reference computed in-test.
use acestep_rust_native::ops::{attention, rms_norm, MaskKind, T};

#[test]
fn rms_norm_matches_f64_reference_on_wide_dynamic_range() {
    // Row with wide dynamic range: sequential f32 summation loses the
    // small terms; f64 accumulation must track the exact mean square.
    let d = 2048;
    let mut row = vec![0f32; d];
    row[0] = 64.0;
    for v in row.iter_mut().skip(1) {
        *v = 0.03125;
    }
    let x = T::new(vec![1, d], row.clone());
    let w = vec![1f32; d];
    let out = rms_norm(&x, &w, 1e-6);
    let ms: f64 = row.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / d as f64;
    let inv = 1.0 / (ms + 1e-6f64).sqrt();
    for j in 0..d {
        let want = (row[j] as f64 * inv) as f32;
        let rel = ((out.data[j] - want) as f64).abs() / (want as f64).abs().max(1e-12);
        assert!(rel < 1e-6, "rms_norm drift at {j}: got {} want {}", out.data[j], want);
    }
}

#[test]
fn attention_scores_match_f64_reference() {
    // Single head, one query against keys with wide dynamic range dots.
    let (sq, sk, h, d) = (1usize, 3usize, 1usize, 128usize);
    let mut q = vec![0f32; sq * h * d];
    q[0] = 32.0;
    for v in q.iter_mut().skip(1) {
        *v = 0.015625;
    }
    let mut k = vec![0f32; sk * h * d];
    let mut v = vec![0f32; sk * h * d];
    for j in 0..sk {
        k[j * d] = (j + 1) as f32;
        for t in 1..d {
            k[j * d + t] = 0.015625;
        }
        v[j * d] = (j + 1) as f32;
    }
    let out = attention(&T::new(vec![sq, h, d], q.clone()), &T::new(vec![sk, h, d], k.clone()), &T::new(vec![sk, h, d], v.clone()), MaskKind::Bidirectional);
    // f64 reference
    let scale = 1.0f64 / (d as f64).sqrt();
    let mut scores = vec![0f64; sk];
    for j in 0..sk {
        let mut s = 0f64;
        for t in 0..d {
            s += q[t] as f64 * k[j * d + t] as f64;
        }
        scores[j] = s * scale;
    }
    let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
    let sum: f64 = exps.iter().sum();
    let want0: f64 = (0..sk).map(|j| exps[j] / sum * v[j * d] as f64).sum();
    let rel = ((out.data[0] as f64) - want0).abs() / want0.abs();
    assert!(rel < 1e-6, "attention drift: got {} want {}", out.data[0], want0);
}
