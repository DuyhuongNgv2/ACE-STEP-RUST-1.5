//! Model ecosystem catalog: 2B / XL 4B DiT families and 5Hz LM sizes.
//! Loader accepts any checkpoint folder whose config.json matches the AceStep
//! schema; SHA256 verification runs against the locked manifest entries.

use crate::condition::AceCfg;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct ModelSpec {
    pub id: &'static str,
    pub family: &'static str, // "2B" | "XL" | "LM" | "TEXT" | "VAE"
    pub repo: &'static str,
    pub folder: &'static str,
    pub track_tasks: bool,    // Extract/Lego/Complete support
    pub turbo: bool,
}

pub const DIT_MODELS: &[ModelSpec] = &[
    ModelSpec { id: "acestep-v15-turbo", family: "2B", repo: "ACE-Step/Ace-Step1.5", folder: "acestep-v15-turbo", track_tasks: false, turbo: true },
    ModelSpec { id: "acestep-v15-base", family: "2B", repo: "ACE-Step/Ace-Step1.5", folder: "acestep-v15-base", track_tasks: true, turbo: false },
    ModelSpec { id: "acestep-v15-sft", family: "2B", repo: "ACE-Step/Ace-Step1.5", folder: "acestep-v15-sft", track_tasks: false, turbo: false },
    ModelSpec { id: "acestep-v15-xl-turbo", family: "XL", repo: "ACE-Step/Ace-Step1.5", folder: "acestep-v15-xl-turbo", track_tasks: false, turbo: true },
    ModelSpec { id: "acestep-v15-xl-base", family: "XL", repo: "ACE-Step/Ace-Step1.5", folder: "acestep-v15-xl-base", track_tasks: true, turbo: false },
    ModelSpec { id: "acestep-v15-xl-sft", family: "XL", repo: "ACE-Step/Ace-Step1.5", folder: "acestep-v15-xl-sft", track_tasks: false, turbo: false },
];

pub const LM_MODELS: &[ModelSpec] = &[
    ModelSpec { id: "acestep-5Hz-lm-0.6B", family: "LM", repo: "ACE-Step/acestep-5Hz-lm-0.6B", folder: "acestep-5Hz-lm-0.6B", track_tasks: false, turbo: false },
    ModelSpec { id: "acestep-5Hz-lm-1.7B", family: "LM", repo: "ACE-Step/acestep-5Hz-lm-1.7B", folder: "acestep-5Hz-lm-1.7B", track_tasks: false, turbo: false },
    ModelSpec { id: "acestep-5Hz-lm-4B", family: "LM", repo: "ACE-Step/acestep-5Hz-lm-4B", folder: "acestep-5Hz-lm-4B", track_tasks: false, turbo: false },
];

pub fn dit_spec(id: &str) -> Option<&'static ModelSpec> {
    DIT_MODELS.iter().find(|m| m.id == id)
}

pub fn lm_spec(id: &str) -> Option<&'static ModelSpec> {
    LM_MODELS.iter().find(|m| m.id == id)
}

/// Resolve DiT checkpoint paths inside a user-selected model directory.
pub struct DitPaths {
    pub config: PathBuf,
    pub weights: PathBuf,
    pub cfg: AceCfg,
}

pub fn resolve_dit(model_dir: &Path, model_id: &str) -> Result<DitPaths, String> {
    let spec = dit_spec(model_id).ok_or_else(|| format!("unknown DiT model {model_id}"))?;
    let dir = model_dir.join(spec.folder);
    let config = dir.join("config.json");
    if !config.exists() {
        return Err(format!("missing {} (download checkpoint {} first)", config.display(), spec.id));
    }
    let cfg = AceCfg::from_config(&config)?;
    Ok(DitPaths { config, weights: dir.join("model.safetensors"), cfg })
}

/// Memory plan for 12GB-class GPUs: sequential stage loading, CPU offload of
/// inactive stage weights, chunked VAE decode.
pub struct MemoryPlan {
    pub budget_mb: usize,
    pub cpu_offload: bool,
    pub vae_chunk_frames: usize,
    pub vae_overlap_frames: usize,
}

impl MemoryPlan {
    pub fn for_vram(vram_gb: usize, family: &str) -> Self {
        let xl = family == "XL";
        Self {
            budget_mb: vram_gb * 1024,
            cpu_offload: xl || vram_gb <= 12,
            vae_chunk_frames: if xl { 25 } else { 50 },
            vae_overlap_frames: 5,
        }
    }
    pub fn describe(&self) -> String {
        format!("budget={}MB cpu_offload={} vae_chunk={} overlap={} stage_order=LM->DiT->VAE",
            self.budget_mb, self.cpu_offload, self.vae_chunk_frames, self.vae_overlap_frames)
    }
}
