use acestep_rust_native::pipeline::{generate, PipelineConfig};
use acestep_rust_native::sampler::Dcw;
use acestep_rust_native::wav::write_wav_stereo;
use std::path::PathBuf;

fn arg(name: &str, default: &str) -> String {
    let args: Vec<String> = std::env::args().collect();
    for i in 0..args.len() {
        if args[i] == name && i + 1 < args.len() {
            return args[i + 1].clone();
        }
    }
    default.to_string()
}

fn main() {
    let cfg = PipelineConfig {
        ckpt: PathBuf::from(arg("--ckpt", "checkpoint")),
        caption: arg("--caption", "a calm piano melody"),
        lyrics: arg("--lyrics", "la la la"),
        duration_sec: arg("--duration", "2").parse().unwrap_or(2.0),
        seed: arg("--seed", "42").parse().unwrap_or(42),
        use_lm: !std::env::args().any(|a| a == "--no-lm"),
        dcw: Dcw { enabled: true, mode: "double".into(), scaler: 0.05, high_scaler: 0.02 },
    };
    let out = arg("--out", "output.wav");
    let t0 = std::time::Instant::now();
    match generate(&cfg) {
        Ok(audio) => {
            write_wav_stereo(&PathBuf::from(&out), &audio.data, 48000).unwrap();
            let rms = (audio.data.iter().map(|v| v * v).sum::<f32>() / audio.data.len() as f32).sqrt();
            let peak = audio.data.iter().fold(0f32, |a, v| a.max(v.abs()));
            println!("OK {out} samples={} rms={rms:.5} peak={peak:.4} elapsed={:.1}s", audio.shape[0], t0.elapsed().as_secs_f32());
        }
        Err(e) => {
            eprintln!("ERROR: {e}");
            std::process::exit(1);
        }
    }
}
