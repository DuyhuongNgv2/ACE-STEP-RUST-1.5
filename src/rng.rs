//! Philox4x32-10 counter-based RNG, compatible with PyTorch CUDA Philox core.
//! PyTorch CUDA uses Philox with seed + offset; each subsequence advances the
//! counter. Here: key = seed (64-bit split), counter = (offset block, subsequence).
//! Uniforms from 32-bit outputs; normals via Box-Muller pairs (as CUDA curand
//! normal generation). Note: torch CPU generator is MT19937, a different
//! algorithm — seed parity claims must name the generator source (CUDA Philox).

const PHILOX_M0: u32 = 0xD2511F53;
const PHILOX_M1: u32 = 0xCD9E8D57;
const PHILOX_W0: u32 = 0x9E3779B9;
const PHILOX_W1: u32 = 0xBB67AE85;

fn philox_round(ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let hi0 = ((PHILOX_M0 as u64 * ctr[0] as u64) >> 32) as u32;
    let lo0 = (PHILOX_M0 as u64 * ctr[0] as u64) as u32;
    let hi1 = ((PHILOX_M1 as u64 * ctr[2] as u64) >> 32) as u32;
    let lo1 = (PHILOX_M1 as u64 * ctr[2] as u64) as u32;
    [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0]
}

pub fn philox4x32(counter: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let mut ctr = counter;
    let mut k = key;
    for _ in 0..10 {
        ctr = philox_round(ctr, k);
        k[0] = k[0].wrapping_add(PHILOX_W0);
        k[1] = k[1].wrapping_add(PHILOX_W1);
    }
    ctr
}

pub struct PhiloxRng {
    key: [u32; 2],
    pub subsequence: u64,
    pub offset: u64, // element offset within subsequence stream
    block: u64,
    buffer: [u32; 4],
    buf_pos: usize,
}

impl PhiloxRng {
    pub fn new(seed: u64, subsequence: u64, offset: u64) -> Self {
        let mut rng = Self {
            key: [seed as u32, (seed >> 32) as u32],
            subsequence,
            offset,
            block: offset / 4,
            buffer: [0; 4],
            buf_pos: 4,
        };
        rng.refill();
        rng.buf_pos = (offset % 4) as usize;
        rng
    }
    fn refill(&mut self) {
        let ctr = [
            self.block as u32,
            (self.block >> 32) as u32,
            self.subsequence as u32,
            (self.subsequence >> 32) as u32,
        ];
        self.buffer = philox4x32(ctr, self.key);
        self.buf_pos = 0;
    }
    pub fn next_u32(&mut self) -> u32 {
        if self.buf_pos >= 4 {
            self.block += 1;
            self.refill();
        }
        let v = self.buffer[self.buf_pos];
        self.buf_pos += 1;
        self.offset += 1;
        v
    }
    pub fn next_uniform(&mut self) -> f32 {
        // (x >> 8) * 2^-24 in (0,1]
        let v = (self.next_u32() >> 8) as f32 * (1.0 / 16777216.0);
        1.0 - v
    }
    pub fn normals(&mut self, n: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let u1 = self.next_uniform();
            let u2 = self.next_uniform();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f32::consts::PI * u2;
            out.push(r * theta.cos());
            if out.len() < n {
                out.push(r * theta.sin());
            }
        }
        out
    }
}
