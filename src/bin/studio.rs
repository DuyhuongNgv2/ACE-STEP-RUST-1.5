//! ACE-Step Rust Native Studio binary: Local Web UI + CLI generation/training.
use acestep_rust_native::sampler::{Dcw, GuidanceMode, SamplerConfig};
use acestep_rust_native::studio_ui;
use acestep_rust_native::tasks::{run_task, Task, TaskConfig};
use acestep_rust_native::wav::write_wav_stereo;
use std::path::PathBuf;

fn arg(args: &[String], key: &str, def: &str) -> String {
    args.windows(2).find(|w| w[0] == key).map(|w| w[1].clone()).unwrap_or_else(|| def.into())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("serve");
    let model_dir = PathBuf::from(arg(&args, "--model-dir", "checkpoint"));
    let output_dir = PathBuf::from(arg(&args, "--output-dir", "output"));
    match cmd {
        "serve" => {
            let addr = arg(&args, "--addr", "127.0.0.1:7860");
            println!("ACE-Step Rust Native Studio: http://{addr}");
            let handler: studio_ui::GenerateHandler = std::sync::Arc::new(|req, cfg, job_id, reporter| {
                let dit_model = if req.model == "XL" { "acestep-v15-xl-turbo" } else { "acestep-v15-turbo" }.to_string();
                let (lm_model, use_lm) = if req.lm == "none" {
                    ("acestep-5Hz-lm-0.6B".to_string(), false)
                } else {
                    (format!("acestep-5Hz-lm-{}", req.lm), true)
                };
                let task = Task::parse(&req.task.to_lowercase().replace(' ', "-"))
                    .unwrap_or(Task::Text2Music);
                let guidance = match req.guidance.as_str() {
                    "CFG" => GuidanceMode::Cfg, "APG" => GuidanceMode::Apg, "ADG" => GuidanceMode::Adg,
                    _ => GuidanceMode::None,
                };
                let tcfg = TaskConfig {
                    model_dir: cfg.model_dir.clone(),
                    dit_model, lm_model, task,
                    caption: req.caption.clone(),
                    lyrics: req.lyrics.clone(),
                    track_name: "vocals".into(),
                    source_audio: if req.source_audio.is_empty() { None } else { Some(PathBuf::from(&req.source_audio)) },
                    duration_sec: req.duration_sec,
                    repaint_start: req.repaint_start_sec.unwrap_or(0.0),
                    repaint_end: req.repaint_end_sec.unwrap_or(5.0),
                    cover_strength: 0.8,
                    retake_variance: 0.5,
                    sampler: SamplerConfig {
                        method: req.sampler.to_lowercase(),
                        steps: req.steps as usize,
                        shift: 3.0,
                        custom_timesteps: Vec::new(),
                        guidance,
                        guidance_scale: req.guidance_scale,
                        cfg_interval: (0.0, 1.0),
                        dcw: Dcw { enabled: req.dcw_enabled, mode: req.dcw_mode.clone(),
                            scaler: req.dcw_scaler, high_scaler: req.dcw_high_scaler },
                        seed: req.seed,
                    },
                    use_lm,
                };
                if !req.lora_path.is_empty() {
                    let ad = acestep_rust_native::lora::load_adapter(std::path::Path::new(&req.lora_path), 1.0)?;
                    acestep_rust_native::lora::set_active(Some(ad));
                }
                let out_dir = cfg.output_dir.clone();
                let job_id = job_id.to_string();
                let reporter = reporter.clone();
                let out_name = format!("{job_id}.wav");
                let thread_out_name = out_name.clone();
                std::thread::spawn(move || {
                    let out_name = thread_out_name;
                    match run_task(&tcfg) {
                        Ok(audio) => {
                            let out = out_dir.join(&out_name);
                            match write_wav_stereo(&out, &audio.data, 48000) {
                                Ok(()) => reporter.succeed(&job_id, &out_name),
                                Err(e) => reporter.fail(&job_id, &format!("ghi WAV thất bại: {e}")),
                            }
                        }
                        Err(e) => {
                            eprintln!("generate failed: {e}");
                            reporter.fail(&job_id, &e);
                        }
                    }
                    acestep_rust_native::lora::set_active(None);
                });
                Ok(serde_json::json!({"status": "running", "output": out_name}))
            });
            studio_ui::serve_with_handler(
                studio_ui::StudioConfig::new(&addr, model_dir, output_dir),
                Some(handler),
            ).expect("serve");
        }
        "generate" => {
            let task = Task::parse(&arg(&args, "--task", "text2music")).expect("task");
            let guidance = match arg(&args, "--guidance", "none").as_str() {
                "cfg" => GuidanceMode::Cfg, "apg" => GuidanceMode::Apg, "adg" => GuidanceMode::Adg,
                _ => GuidanceMode::None,
            };
            let cfg = TaskConfig {
                model_dir,
                dit_model: arg(&args, "--model", "acestep-v15-turbo"),
                lm_model: arg(&args, "--lm", "acestep-5Hz-lm-0.6B"),
                task,
                caption: arg(&args, "--caption", "a calm piano melody"),
                lyrics: arg(&args, "--lyrics", "la la la"),
                track_name: arg(&args, "--track", "vocals"),
                source_audio: args.windows(2).find(|w| w[0] == "--source").map(|w| PathBuf::from(&w[1])),
                duration_sec: arg(&args, "--duration", "10").parse().unwrap_or(10.0),
                repaint_start: arg(&args, "--repaint-start", "0").parse().unwrap_or(0.0),
                repaint_end: arg(&args, "--repaint-end", "5").parse().unwrap_or(5.0),
                cover_strength: arg(&args, "--cover-strength", "0.8").parse().unwrap_or(0.8),
                retake_variance: arg(&args, "--retake-variance", "0.5").parse().unwrap_or(0.5),
                sampler: SamplerConfig {
                    method: arg(&args, "--method", "ode"),
                    steps: arg(&args, "--steps", "8").parse().unwrap_or(8),
                    shift: arg(&args, "--shift", "3").parse().unwrap_or(3.0),
                    custom_timesteps: Vec::new(),
                    guidance,
                    guidance_scale: arg(&args, "--guidance-scale", "1").parse().unwrap_or(1.0),
                    cfg_interval: (0.0, 1.0),
                    dcw: Dcw { enabled: arg(&args, "--dcw", "double") != "off",
                        mode: arg(&args, "--dcw", "double"), scaler: 0.05, high_scaler: 0.02 },
                    seed: arg(&args, "--seed", "42").parse().unwrap_or(42),
                },
                use_lm: arg(&args, "--use-lm", "1") == "1",
            };
            let audio = run_task(&cfg).expect("generate");
            std::fs::create_dir_all(&output_dir).ok();
            let out = output_dir.join("output.wav");
            write_wav_stereo(&out, &audio.data, 48000).expect("wav");
            println!("wrote {}", out.display());
        }
        "setup" => {
            // Plan + local status only (no network): scripts/setup.* do the
            // downloading, then call this to confirm the locked checkpoint.
            let plan = acestep_rust_native::setup::plan();
            let mut missing = 0;
            for e in &plan {
                let st = acestep_rust_native::setup::file_status(&model_dir, e);
                let label = match &st {
                    acestep_rust_native::setup::FileStatus::Ok => "OK (reuse)".to_string(),
                    acestep_rust_native::setup::FileStatus::Missing => {
                        if e.required { missing += 1; }
                        format!("MISSING -> {}", e.url)
                    }
                    acestep_rust_native::setup::FileStatus::Mismatch(m) => {
                        if e.required { missing += 1; }
                        format!("MISMATCH ({m}) -> {}", e.url)
                    }
                };
                println!("{} {}", e.local_rel, label);
            }
            if missing == 0 {
                println!("setup: checkpoint locked revision {} ready in {}", acestep_rust_native::setup::REV_MAIN, model_dir.display());
            } else {
                println!("setup: {missing} required file(s) missing/mismatched; run scripts/setup.sh or scripts/setup.ps1");
                std::process::exit(1);
            }
        }
        "verify" => {
            let lines = acestep_rust_native::registry::verify(&model_dir, &[]).expect("verify");
            for l in lines { println!("{} {}", l.rel, l.status); }
        }
        "train-lora" => {
            let wav_dir = PathBuf::from(arg(&args, "--dataset", "dataset"));
            let out = PathBuf::from(arg(&args, "--out", "adapter.safetensors"));
            let (xs, ys) = acestep_rust_native::lora::dataset_from_wavs(&model_dir, &wav_dir).expect("dataset");
            let w = acestep_rust_native::ops::T::zeros(vec![64, 64]);
            let cfg = acestep_rust_native::lora::TrainConfig {
                rank: arg(&args, "--rank", "8").parse().unwrap_or(8),
                lr: arg(&args, "--lr", "0.01").parse().unwrap_or(0.01),
                epochs: arg(&args, "--epochs", "20").parse().unwrap_or(20),
                seed: 42, mixed_precision: true,
            };
            let res = acestep_rust_native::lora::train_lora_linear(&w, &xs, &ys, &cfg, &out, None).expect("train");
            println!("loss first={:.6} last={:.6} adapter={}", res.losses.first().unwrap_or(&0.0), res.losses.last().unwrap_or(&0.0), res.adapter_path);
        }
        _ => eprintln!("usage: studio <serve|generate|setup|verify|train-lora> [--model-dir DIR] [--output-dir DIR]"),
    }
}
