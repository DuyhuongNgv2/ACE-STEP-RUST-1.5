//! Smoke tests that run without checkpoints.
use acestep_rust_native::models::{DIT_MODELS, LM_MODELS};
use acestep_rust_native::sampler::{build_schedule, SamplerConfig};
use acestep_rust_native::tasks::Task;

#[test]
fn catalog_complete() {
    assert_eq!(DIT_MODELS.len(), 6);
    assert_eq!(LM_MODELS.len(), 3);
}

#[test]
fn schedule_monotonic() {
    let s = build_schedule(&SamplerConfig::default());
    assert!(s.windows(2).all(|w| w[0] > w[1]));
}

#[test]
fn track_tasks_need_base() {
    assert!(Task::Extract.needs_track_checkpoint());
    assert!(!Task::Text2Music.needs_track_checkpoint());
}
