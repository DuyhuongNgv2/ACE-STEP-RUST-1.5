//! Shadow harness (Anthropic-style): run Rust stages per case, compare against
//! Python-oracle fixtures stage by stage, report first divergent stage and
//! fingerprint (stage + magnitude bucket) for each case.
use acestep_rust_native::condition::{condition_encode, fsq_quantize, AceCfg};
use acestep_rust_native::dit::dit_forward;
use acestep_rust_native::ops::T;
use acestep_rust_native::qwen3::{forward as qwen_forward, Qwen3Config};
use acestep_rust_native::safetensors::SafeTensors;
use acestep_rust_native::sampler::{euler_sample, Dcw, SHIFT3_SCHEDULE};
use acestep_rust_native::tokenizer::BpeTokenizer;
use acestep_rust_native::vae;
use std::cell::RefCell;
use std::path::PathBuf;

fn load_fixture(dir: &PathBuf, name: &str, manifest: &serde_json::Value) -> T {
    let shape: Vec<usize> = manifest[name].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    let raw = std::fs::read(dir.join(format!("{name}.bin"))).unwrap();
    let mut data = Vec::new();
    for i in 0..raw.len() / 4 {
        data.push(f32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]));
    }
    T::new(shape, data)
}

struct StageResult {
    stage: String,
    max_abs: f32,
    corr: f64,
    threshold: f32,
    pass: bool,
    note: String,
}

fn compare(stage: &str, got: &T, want: &T, threshold: f32) -> StageResult {
    if got.shape != want.shape {
        return StageResult { stage: stage.into(), max_abs: f32::INFINITY, corr: 0.0, threshold, pass: false, note: format!("shape {:?} vs {:?}", got.shape, want.shape) };
    }
    let mut max_abs = 0f32;
    let n = got.numel() as f64;
    let (mut sg, mut sw, mut sgg, mut sww, mut sgw) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for i in 0..got.numel() {
        let d = (got.data[i] - want.data[i]).abs();
        if d > max_abs { max_abs = d; }
        let (g, w) = (got.data[i] as f64, want.data[i] as f64);
        sg += g; sw += w; sgg += g * g; sww += w * w; sgw += g * w;
    }
    let cov = sgw / n - (sg / n) * (sw / n);
    let vg = sgg / n - (sg / n).powi(2);
    let vw = sww / n - (sw / n).powi(2);
    let corr = if vg > 0.0 && vw > 0.0 { cov / (vg.sqrt() * vw.sqrt()) } else { 1.0 };
    StageResult { stage: stage.into(), max_abs, corr, threshold, pass: max_abs <= threshold, note: String::new() }
}

fn bucket(max_abs: f32) -> &'static str {
    if max_abs == 0.0 { "exact" } else if max_abs <= 1e-3 { "<=1e-3" } else if max_abs <= 1e-2 { "<=1e-2" } else if max_abs <= 1e-1 { "<=1e-1" } else { ">1e-1" }
}

fn main() {
    let ckpt = PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| "checkpoint".into()));
    let fix_root = PathBuf::from(std::env::args().nth(2).unwrap_or_else(|| "shadow_fixtures".into()));
    let cases: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fix_root.join("cases.json")).unwrap()).unwrap();
    let ace = AceCfg::turbo();
    let qcfg = Qwen3Config { hidden: 1024, layers: 28, heads: 16, kv_heads: 8, head_dim: 128, intermediate: 3072, eps: 1e-6, theta: 1_000_000.0, vocab: 151669 };
    let tok = BpeTokenizer::load(&ckpt.join("Qwen3-Embedding-0.6B/tokenizer.json")).unwrap();

    let mut report = Vec::new();
    let mut total_cases = 0usize;
    let mut matched_cases = 0usize;

    let only = std::env::var("SHADOW_ONLY").unwrap_or_default();
    for case in cases.as_array().unwrap() {
        let name = case["name"].as_str().unwrap().to_string();
        if !only.is_empty() && !only.split(',').any(|n| n == name) {
            continue;
        }
        let caption = case["caption"].as_str().unwrap().to_string();
        let lyrics = case["lyrics"].as_str().unwrap().to_string();
        let t_frames = case["T"].as_u64().unwrap() as usize;
        let dir = fix_root.join(&name);
        let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
        let mut stages: Vec<StageResult> = Vec::new();
        total_cases += 1;

        // stage: token ids (exact)
        let want_cap: Vec<u32> = load_fixture(&dir, "cap_ids", &manifest).data.iter().map(|v| *v as u32).collect();
        let want_lyr: Vec<u32> = load_fixture(&dir, "lyr_ids", &manifest).data.iter().map(|v| *v as u32).collect();
        let got_cap = tok.encode(&caption);
        let got_lyr = tok.encode(&lyrics);
        let tok_ok = got_cap == want_cap && got_lyr == want_lyr;
        stages.push(StageResult {
            stage: "token_ids".into(),
            max_abs: if tok_ok { 0.0 } else { f32::INFINITY },
            corr: if tok_ok { 1.0 } else { 0.0 },
            threshold: 0.0,
            pass: tok_ok,
            note: if tok_ok { String::new() } else { format!("cap got {:?} want {:?}; lyr got {:?} want {:?}", got_cap, want_cap, got_lyr, want_lyr) },
        });
        // continue with oracle ids so downstream stages stay comparable (checkpointing)
        let cap_ids = want_cap.clone();
        let lyr_ids = want_lyr.clone();

        // stage: text hidden / lyric emb
        let mut qst = SafeTensors::open(&ckpt.join("Qwen3-Embedding-0.6B/model.safetensors")).unwrap();
        let text_h = qwen_forward(&mut qst, &qcfg, &cap_ids, "").unwrap();
        stages.push(compare("text_hidden", &text_h, &load_fixture(&dir, "text_hidden", &manifest), 2e-3));
        let lyric_emb = qwen_forward(&mut qst, &qcfg, &lyr_ids, "").unwrap();
        stages.push(compare("lyric_emb", &lyric_emb, &load_fixture(&dir, "lyric_emb", &manifest), 2e-3));
        drop(qst);

        // stage: condition (timbre zeros [8,64], same as oracle)
        let mut dst = SafeTensors::open(&ckpt.join("acestep-v15-turbo/model.safetensors")).unwrap();
        let timbre = T::zeros(vec![8, 64]);
        let cond = condition_encode(&mut dst, &ace, &text_h, &lyric_emb, &timbre).unwrap();
        stages.push(compare("condition", &cond, &load_fixture(&dir, "condition_out", &manifest), 2e-3));

        // stage: FSQ indices exact + quantized
        let fsq_in = load_fixture(&dir, "fsq_input", &manifest);
        let (quant, idx) = fsq_quantize(&mut dst, &fsq_in).unwrap();
        let want_idx = load_fixture(&dir, "fsq_indices", &manifest);
        let idx_ok = idx.iter().zip(&want_idx.data).all(|(a, b)| *a as f32 == *b);
        stages.push(StageResult { stage: "fsq_indices".into(), max_abs: if idx_ok { 0.0 } else { f32::INFINITY }, corr: if idx_ok { 1.0 } else { 0.0 }, threshold: 0.0, pass: idx_ok, note: if idx_ok { String::new() } else { format!("got {:?} want {:?}", idx, want_idx.data) } });
        stages.push(compare("fsq_quantized", &quant, &load_fixture(&dir, "fsq_quantized", &manifest), 2e-3));

        // stage: DiT velocity per step + latent (record velocities inside sampler)
        let noise = load_fixture(&dir, "e2e_noise", &manifest);
        let mut ctx = T::zeros(vec![t_frames, 128]);
        for i in 0..t_frames {
            for c in 0..64 {
                ctx.data[i * 128 + 64 + c] = 1.0;
            }
        }
        let vels: RefCell<Vec<T>> = RefCell::new(Vec::new());
        let dcw = Dcw { enabled: true, mode: "double".into(), scaler: 0.05, high_scaler: 0.02 };
        let latent = euler_sample(noise, &SHIFT3_SCHEDULE, &dcw, |x, t| {
            let v = dit_forward(&mut dst, &ace, x, &ctx, &cond, t)?;
            vels.borrow_mut().push(v.clone());
            Ok(v)
        }).unwrap();
        let want_vel = load_fixture(&dir, "vel_all", &manifest);
        let vels = vels.into_inner();
        let mut vel_stage = StageResult { stage: "dit_velocity".into(), max_abs: 0.0, corr: 1.0, threshold: 1e-2, pass: true, note: String::new() };
        for (si, v) in vels.iter().enumerate() {
            let want = T::new(vec![t_frames, 64], want_vel.data[si * t_frames * 64..(si + 1) * t_frames * 64].to_vec());
            let r = compare("dit_velocity", v, &want, 1e-2);
            if r.max_abs > vel_stage.max_abs {
                vel_stage.max_abs = r.max_abs;
                vel_stage.note = format!("worst step {si}");
            }
            if !r.pass && vel_stage.pass {
                vel_stage.pass = false;
                vel_stage.note = format!("first divergent step {si} max_abs={:.3e}", r.max_abs);
            }
        }
        stages.push(vel_stage);
        stages.push(compare("latent", &latent, &load_fixture(&dir, "e2e_latent", &manifest), 1e-2));
        drop(dst);

        // stage: audio
        let mut vst = SafeTensors::open(&ckpt.join("vae/diffusion_pytorch_model.safetensors")).unwrap();
        let mut lat_ct = T::zeros(vec![64, t_frames]);
        for i in 0..t_frames {
            for c in 0..64 {
                lat_ct.data[c * t_frames + i] = latent.data[i * 64 + c];
            }
        }
        let audio = vae::decode(&mut vst, &lat_ct).unwrap();
        stages.push(compare("audio", &audio, &load_fixture(&dir, "e2e_audio", &manifest), 1e-2));
        drop(vst);

        let first_div = stages.iter().find(|s| !s.pass);
        let case_pass = first_div.is_none();
        if case_pass { matched_cases += 1; }
        let fingerprint = match first_div {
            Some(s) => format!("{}:{}", s.stage, bucket(s.max_abs)),
            None => "match".to_string(),
        };
        println!("CASE {name}: {} fingerprint={fingerprint}", if case_pass { "MATCH" } else { "DIVERGE" });
        for s in &stages {
            println!("  {} max_abs={:.3e} corr={:.6} thr={:.0e} {} {}", s.stage, s.max_abs, s.corr, s.threshold, if s.pass { "PASS" } else { "FAIL" }, s.note);
        }
        report.push(serde_json::json!({
            "case": name,
            "pass": case_pass,
            "fingerprint": fingerprint,
            "first_divergent_stage": first_div.map(|s| s.stage.clone()),
            "stages": stages.iter().map(|s| serde_json::json!({"stage": s.stage, "max_abs": s.max_abs, "corr": s.corr, "threshold": s.threshold, "pass": s.pass, "note": s.note})).collect::<Vec<_>>(),
        }));
    }

    let summary = serde_json::json!({
        "total_cases": total_cases,
        "matched_cases": matched_cases,
        "match_rate": matched_cases as f64 / total_cases as f64,
        "cases": report,
    });
    std::fs::write(fix_root.join("shadow_report.json"), serde_json::to_string_pretty(&summary).unwrap()).unwrap();
    println!("SHADOW SUMMARY: {matched_cases}/{total_cases} cases matched");
}
