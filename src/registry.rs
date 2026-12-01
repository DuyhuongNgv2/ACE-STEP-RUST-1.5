//! Model Registry: locked checkpoint manifest + SHA256 verification.
//! Revision Turbo/Qwen/VAE: 19671f406d603126926c1b7e2adc169acbcade22 (ACE-Step/Ace-Step1.5)
//! Revision LM 0.6B: 148d8ea0225bdab342ee1ae3a354275ccd60ca80 (ACE-Step/acestep-5Hz-lm-0.6B)
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

pub struct Entry {
    pub rel: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
    pub required: bool,
}

pub const ENTRIES: &[Entry] = &[
    Entry { rel: "acestep-v15-turbo/config.json", bytes: 1968, sha256: "74745ff704ea49164c3d2d1c99fc0670f3fc635a869f0aec2d1311e6a52d400a", required: true },
    Entry { rel: "acestep-v15-turbo/model.safetensors", bytes: 4787825604, sha256: "3f6e0797fad420a39bd33979eb6e840e30989e34a3794e843d23b60ec6e422d7", required: true },
    Entry { rel: "acestep-v15-turbo/silence_latent.pt", bytes: 3841215, sha256: "a778e9dd942f5e8b2c09c55370782d318834432b03dabbcdf70e6ed49ad6358b", required: false },
    Entry { rel: "vae/config.json", bytes: 425, sha256: "14e019904df567f26df750317a70e2bd08f9f8f3c40ff4a24c97d1cd3f20ccd2", required: true },
    Entry { rel: "vae/diffusion_pytorch_model.safetensors", bytes: 337431388, sha256: "da17edb604c40deaf09e9b24974e590d1ca83a374070e5d0884cfa4bed9a99b0", required: true },
    Entry { rel: "Qwen3-Embedding-0.6B/config.json", bytes: 1359, sha256: "bb23c1607cfe059a58d8f0196cf1cebb52082b1056b8e358a579da80a5759420", required: true },
    Entry { rel: "Qwen3-Embedding-0.6B/model.safetensors", bytes: 1191586416, sha256: "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd", required: true },
    Entry { rel: "Qwen3-Embedding-0.6B/tokenizer.json", bytes: 11423705, sha256: "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a", required: false },
    Entry { rel: "Qwen3-Embedding-0.6B/tokenizer_config.json", bytes: 5404, sha256: "443bfa629eb16387a12edbf92a76f6a6f10b2af3b53d87ba1550adfcf45f7fa0", required: false },
    // LM 0.6B repo ACE-Step/acestep-5Hz-lm-0.6B revision 148d8ea0225bdab342ee1ae3a354275ccd60ca80, license MIT
    Entry { rel: "acestep-5Hz-lm-0.6B/config.json", bytes: 1386, sha256: "873ca63808b74e1e008ab950114765553b898b489b9e077e80db83348a118384", required: true },
    Entry { rel: "acestep-5Hz-lm-0.6B/model.safetensors", bytes: 1325804024, sha256: "5d92a60806e2e88c04de58ddc6dde93f2bc8f1336162b3ad5853886c9bcc6b82", required: true },
    Entry { rel: "acestep-5Hz-lm-0.6B/tokenizer.json", bytes: 24321939, sha256: "35af56c3f5cb3ea2cc578aa28a8937770981d504f183ac5c8c38baf4bbd4af4d", required: false },
    Entry { rel: "acestep-5Hz-lm-0.6B/tokenizer_config.json", bytes: 14072925, sha256: "6cd70cdd89425971794f5235562edcc608b0629a6c4686ae51a8b8c8b8ba5e95", required: false },
];

pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

pub struct VerifyLine {
    pub rel: String,
    pub status: String,
}

pub fn verify(root: &Path, extra: &[Entry]) -> Result<Vec<VerifyLine>, String> {
    let mut lines = Vec::new();
    let mut all: Vec<&Entry> = ENTRIES.iter().collect();
    all.extend(extra.iter());
    for e in all {
        let p: PathBuf = root.join(e.rel);
        if !p.exists() {
            if e.required {
                return Err(format!("missing required file {}", e.rel));
            }
            lines.push(VerifyLine { rel: e.rel.into(), status: "missing (optional)".into() });
            continue;
        }
        let meta = std::fs::metadata(&p).map_err(|err| err.to_string())?;
        if meta.len() != e.bytes {
            return Err(format!("size mismatch {}: {} != {}", e.rel, meta.len(), e.bytes));
        }
        let h = sha256_file(&p)?;
        if h != e.sha256 {
            return Err(format!("sha256 mismatch {}: {h} != {}", e.rel, e.sha256));
        }
        lines.push(VerifyLine { rel: e.rel.into(), status: "OK".into() });
    }
    Ok(lines)
}
