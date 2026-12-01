//! Setup plan tests: locked revision URLs, registry agreement, script hygiene.
use acestep_rust_native::registry::ENTRIES;
use acestep_rust_native::setup::{file_status, plan, FileStatus, REV_LM, REV_MAIN};
use std::path::PathBuf;

fn repo_file(rel: &str) -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

#[test]
fn plan_matches_registry() {
    let plan = plan();
    assert_eq!(plan.len(), ENTRIES.len());
    for (p, e) in plan.iter().zip(ENTRIES.iter()) {
        assert_eq!(p.local_rel, e.rel);
        assert_eq!(p.bytes, e.bytes);
        assert_eq!(p.sha256, e.sha256);
        assert!(p.url.starts_with("https://huggingface.co/"), "{}", p.url);
    }
}

#[test]
fn plan_uses_locked_revisions() {
    for p in plan() {
        if p.local_rel.starts_with("acestep-5Hz-lm-0.6B/") {
            assert!(p.url.contains(REV_LM), "{}", p.url);
            assert!(!p.url.contains("acestep-5Hz-lm-0.6B/acestep-5Hz-lm-0.6B"), "{}", p.url);
        } else {
            assert!(p.url.contains(REV_MAIN), "{}", p.url);
        }
    }
}

#[test]
fn empty_dir_reports_missing() {
    let dir = std::env::temp_dir().join("ace_setup_empty_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for e in plan() {
        assert_eq!(file_status(&dir, &e), FileStatus::Missing, "{}", e.local_rel);
    }
}

#[test]
fn scripts_carry_lock_and_no_hardcoded_drive() {
    for rel in ["scripts/setup.sh", "scripts/setup.ps1", "start.bat", "setup.bat", "start.sh"] {
        let s = repo_file(rel);
        assert!(!s.contains("C:\\"), "{rel} hardcodes C drive");
        assert!(!s.contains("E:\\"), "{rel} hardcodes E drive");
    }
    for rel in ["scripts/setup.sh", "scripts/setup.ps1"] {
        let s = repo_file(rel);
        assert!(s.contains(REV_MAIN), "{rel} missing main revision");
        assert!(s.contains(REV_LM), "{rel} missing LM revision");
        for e in ENTRIES {
            assert!(s.contains(e.sha256), "{rel} missing sha for {}", e.rel);
        }
    }
}
