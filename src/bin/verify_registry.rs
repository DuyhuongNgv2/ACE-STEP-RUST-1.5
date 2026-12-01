use acestep_rust_native::registry;
use std::path::PathBuf;

fn main() {
    let root = std::env::args().nth(1).unwrap_or_else(|| "checkpoint".into());
    match registry::verify(&PathBuf::from(root), &[]) {
        Ok(lines) => {
            for l in lines {
                println!("{} {}", l.status, l.rel);
            }
        }
        Err(e) => {
            eprintln!("VERIFY FAILED: {e}");
            std::process::exit(1);
        }
    }
}
