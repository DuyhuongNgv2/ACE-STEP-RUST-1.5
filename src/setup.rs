//! Setup plan: locked checkpoint download plan + local status (no network here).
//! Downloading is done by scripts/setup.sh / scripts/setup.ps1; this module
//! only knows the locked URLs and verifies what is already on disk so an
//! existing checkpoint is reused instead of downloaded again.
use crate::registry::{sha256_file, ENTRIES};
use std::path::Path;

pub const REV_MAIN: &str = "19671f406d603126926c1b7e2adc169acbcade22";
pub const REV_LM: &str = "148d8ea0225bdab342ee1ae3a354275ccd60ca80";
pub const REPO_MAIN: &str = "ACE-Step/Ace-Step1.5";
pub const REPO_LM: &str = "ACE-Step/acestep-5Hz-lm-0.6B";

pub struct PlanEntry {
    pub local_rel: &'static str,
    pub url: String,
    pub bytes: u64,
    pub sha256: &'static str,
    pub required: bool,
}

pub fn plan() -> Vec<PlanEntry> {
    ENTRIES
        .iter()
        .map(|e| {
            let url = if let Some(rest) = e.rel.strip_prefix("acestep-5Hz-lm-0.6B/") {
                format!("https://huggingface.co/{REPO_LM}/resolve/{REV_LM}/{rest}")
            } else {
                format!("https://huggingface.co/{REPO_MAIN}/resolve/{REV_MAIN}/{}", e.rel)
            };
            PlanEntry { local_rel: e.rel, url, bytes: e.bytes, sha256: e.sha256, required: e.required }
        })
        .collect()
}

#[derive(Debug, PartialEq)]
pub enum FileStatus {
    Ok,
    Missing,
    Mismatch(String),
}

pub fn file_status(root: &Path, e: &PlanEntry) -> FileStatus {
    let p = root.join(e.local_rel);
    if !p.exists() {
        return FileStatus::Missing;
    }
    match std::fs::metadata(&p) {
        Ok(m) if m.len() != e.bytes => {
            return FileStatus::Mismatch(format!("size {} != {}", m.len(), e.bytes));
        }
        Ok(_) => {}
        Err(err) => return FileStatus::Mismatch(err.to_string()),
    }
    match sha256_file(&p) {
        Ok(h) if h == e.sha256 => FileStatus::Ok,
        Ok(h) => FileStatus::Mismatch(format!("sha256 {h} != {}", e.sha256)),
        Err(err) => FileStatus::Mismatch(err),
    }
}

pub fn status(root: &Path) -> Vec<(String, FileStatus)> {
    plan().iter().map(|e| (e.local_rel.to_string(), file_status(root, e))).collect()
}

pub fn all_required_ok(root: &Path) -> bool {
    plan().iter().filter(|e| e.required).all(|e| file_status(root, e) == FileStatus::Ok)
}
