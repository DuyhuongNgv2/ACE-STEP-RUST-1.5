//! Minimal safetensors reader: header parse + tensor load (BF16/F16/F32 -> f32).
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: u64,
    pub end: u64,
}

pub struct SafeTensors {
    file: File,
    data_start: u64,
    pub tensors: HashMap<String, TensorInfo>,
    cache: HashMap<String, (Vec<usize>, Vec<f32>)>,
    cache_order: VecDeque<String>,
    cache_bytes: usize,
}

// Keep the decoded-tensor cache deliberately small: several model stages may
// be opened during parity, and full f32 copies of every checkpoint do not fit
// safely in the 6 GiB execution budget. Large tensors are streamed per load.
const CACHE_CAP_BYTES: usize = 384 * 1024 * 1024;
const CACHE_MAX_TENSOR_BYTES: usize = 64 * 1024 * 1024;

impl SafeTensors {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
        let header_len = u64::from_le_bytes(len_buf);
        let mut header = vec![0u8; header_len as usize];
        file.read_exact(&mut header).map_err(|e| e.to_string())?;
        let json: serde_json::Value =
            serde_json::from_slice(&header).map_err(|e| format!("header json: {e}"))?;
        let mut tensors = HashMap::new();
        for (name, v) in json.as_object().ok_or("header not object")? {
            if name == "__metadata__" {
                continue;
            }
            let dtype = v["dtype"].as_str().unwrap_or("").to_string();
            let shape: Vec<usize> = v["shape"]
                .as_array()
                .ok_or("shape")?
                .iter()
                .map(|x| x.as_u64().unwrap_or(0) as usize)
                .collect();
            let offs = v["data_offsets"].as_array().ok_or("offsets")?;
            let start = offs[0].as_u64().ok_or("off0")?;
            let end = offs[1].as_u64().ok_or("off1")?;
            tensors.insert(name.clone(), TensorInfo { dtype, shape, start, end });
        }
        Ok(Self {
            file,
            data_start: 8 + header_len,
            tensors,
            cache: HashMap::new(),
            cache_order: VecDeque::new(),
            cache_bytes: 0,
        })
    }

    pub fn keys(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }

    pub fn find_key(&self, candidates: &[String]) -> Option<String> {
        candidates.iter().find(|c| self.tensors.contains_key(*c)).cloned()
    }

    pub fn load(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        if let Some(hit) = self.cache.get(name) {
            return Ok(hit.clone());
        }
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor not found: {name}"))?
            .clone();
        let nbytes = (info.end - info.start) as usize;
        let mut buf = vec![0u8; nbytes];
        self.file
            .seek(SeekFrom::Start(self.data_start + info.start))
            .map_err(|e| e.to_string())?;
        self.file.read_exact(&mut buf).map_err(|e| e.to_string())?;
        let count: usize = info.shape.iter().product::<usize>().max(1);
        let mut out = Vec::with_capacity(count);
        match info.dtype.as_str() {
            "BF16" => {
                for i in 0..count {
                    let bits = u16::from_le_bytes([buf[2 * i], buf[2 * i + 1]]);
                    out.push(half::bf16::from_bits(bits).to_f32());
                }
            }
            "F16" => {
                for i in 0..count {
                    let bits = u16::from_le_bytes([buf[2 * i], buf[2 * i + 1]]);
                    out.push(half::f16::from_bits(bits).to_f32());
                }
            }
            "F32" => {
                for i in 0..count {
                    out.push(f32::from_le_bytes([
                        buf[4 * i],
                        buf[4 * i + 1],
                        buf[4 * i + 2],
                        buf[4 * i + 3],
                    ]));
                }
            }
            other => return Err(format!("unsupported dtype {other} for {name}")),
        }
        let bytes = out.len() * 4;
        if bytes <= CACHE_MAX_TENSOR_BYTES {
            while self.cache_bytes + bytes > CACHE_CAP_BYTES {
                let Some(oldest) = self.cache_order.pop_front() else {
                    break;
                };
                if let Some((_, evicted)) = self.cache.remove(&oldest) {
                    self.cache_bytes -= evicted.len() * 4;
                }
            }
            self.cache_bytes += bytes;
            self.cache_order.push_back(name.to_string());
            self.cache.insert(name.to_string(), (info.shape.clone(), out.clone()));
        }
        Ok((info.shape, out))
    }

    pub fn load_candidates(
        &mut self,
        candidates: &[String],
    ) -> Result<(Vec<usize>, Vec<f32>), String> {
        let key = self
            .find_key(candidates)
            .ok_or_else(|| format!("none of {candidates:?} found"))?;
        self.load(&key)
    }
}
