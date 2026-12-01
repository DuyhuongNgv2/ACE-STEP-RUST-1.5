//! 16-bit PCM WAV writer (48 kHz stereo).
use std::fs::File;
use std::io::Write;
use std::path::Path;

pub fn write_wav_stereo(path: &Path, interleaved: &[f32], sample_rate: u32) -> Result<(), String> {
    let n = interleaved.len() as u32;
    let data_bytes = n * 2;
    let mut f = File::create(path).map_err(|e| e.to_string())?;
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"RIFF");
    hdr.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    hdr.extend_from_slice(b"WAVEfmt ");
    hdr.extend_from_slice(&16u32.to_le_bytes());
    hdr.extend_from_slice(&1u16.to_le_bytes()); // PCM
    hdr.extend_from_slice(&2u16.to_le_bytes()); // stereo
    hdr.extend_from_slice(&sample_rate.to_le_bytes());
    hdr.extend_from_slice(&(sample_rate * 4).to_le_bytes());
    hdr.extend_from_slice(&4u16.to_le_bytes());
    hdr.extend_from_slice(&16u16.to_le_bytes());
    hdr.extend_from_slice(b"data");
    hdr.extend_from_slice(&data_bytes.to_le_bytes());
    f.write_all(&hdr).map_err(|e| e.to_string())?;
    let mut buf = Vec::with_capacity(interleaved.len() * 2);
    for &s in interleaved {
        let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        buf.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&buf).map_err(|e| e.to_string())?;
    Ok(())
}
