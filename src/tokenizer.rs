//! Byte-level BPE tokenizer compatible with HF tokenizer.json (Qwen3).
use std::collections::HashMap;
use std::path::Path;

pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    ranks: HashMap<(String, String), usize>,
    added: Vec<(String, u32)>, // sorted by length desc
    suffix_ids: Vec<u32>,      // post_processor template suffix (e.g. EOS)
}

fn byte_encoder() -> HashMap<u8, char> {
    let mut bs: Vec<u8> = Vec::new();
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1..=0xAC);
    bs.extend(0xAE..=0xFF);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    bs.iter().zip(cs.iter()).map(|(&b, &c)| (b, char::from_u32(c).unwrap())).collect()
}

fn split_gpt4(text: &str) -> Vec<String> {
    // GPT-4 style pre-tokenization approximation:
    // contractions | letters | digits(1-3) | punctuation | whitespace runs
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        // contractions
        if c == '\'' && i + 1 < chars.len() {
            let rest: String = chars[i + 1..].iter().take(2).collect::<String>().to_lowercase();
            let one: String = chars[i + 1..].iter().take(1).collect::<String>().to_lowercase();
            if ["re", "ve", "ll"].contains(&rest.as_str()) {
                out.push(chars[i..i + 3].iter().collect());
                i += 3;
                continue;
            }
            if ["s", "t", "m", "d"].contains(&one.as_str()) {
                out.push(chars[i..i + 2].iter().collect());
                i += 2;
                continue;
            }
        }
        if c.is_whitespace() {
            // GPT4: " ?" prefix attaches one space to the following piece.
            let start = i;
            while i < chars.len() && chars[i].is_whitespace() {
                i += 1;
            }
            if i < chars.len() {
                // all but last whitespace form their own piece; last space prefixes next piece
                if i - start > 1 {
                    out.push(chars[start..i - 1].iter().collect());
                }
                let pstart = i - 1;
                let nc = chars[i];
                if nc.is_alphabetic() {
                    while i < chars.len() && chars[i].is_alphabetic() {
                        i += 1;
                    }
                } else if nc.is_numeric() {
                    let dstart = i;
                    while i < chars.len() && chars[i].is_numeric() && i - dstart < 3 {
                        i += 1;
                    }
                } else {
                    while i < chars.len() && !chars[i].is_alphanumeric() && !chars[i].is_whitespace() {
                        i += 1;
                    }
                }
                out.push(chars[pstart..i].iter().collect());
            } else {
                out.push(chars[start..i].iter().collect());
            }
        } else if c.is_alphabetic() {
            let start = i;
            while i < chars.len() && chars[i].is_alphabetic() {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
        } else if c.is_numeric() {
            let start = i;
            while i < chars.len() && chars[i].is_numeric() && i - start < 3 {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
        } else {
            let start = i;
            while i < chars.len() && !chars[i].is_alphanumeric() && !chars[i].is_whitespace() {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
        }
    }
    out
}

impl BpeTokenizer {
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let json: serde_json::Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        let model = &json["model"];
        let mut vocab = HashMap::new();
        for (k, v) in model["vocab"].as_object().ok_or("vocab")? {
            vocab.insert(k.clone(), v.as_u64().unwrap_or(0) as u32);
        }
        let mut ranks = HashMap::new();
        if let Some(merges) = model["merges"].as_array() {
            for (i, m) in merges.iter().enumerate() {
                let pair: Vec<String> = match m {
                    serde_json::Value::String(s) => s.split(' ').map(|x| x.to_string()).collect(),
                    serde_json::Value::Array(a) => a.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect(),
                    _ => continue,
                };
                if pair.len() == 2 {
                    ranks.insert((pair[0].clone(), pair[1].clone()), i);
                }
            }
        }
        let mut added = Vec::new();
        if let Some(arr) = json["added_tokens"].as_array() {
            for a in arr {
                if let (Some(content), Some(id)) = (a["content"].as_str(), a["id"].as_u64()) {
                    added.push((content.to_string(), id as u32));
                }
            }
        }
        added.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        // post_processor TemplateProcessing: special tokens after Sequence A in "single"
        let mut suffix_ids = Vec::new();
        let processors: Vec<&serde_json::Value> = match &json["post_processor"] {
            serde_json::Value::Object(o) if o.get("type").and_then(|t| t.as_str()) == Some("Sequence") => {
                o["processors"].as_array().map(|a| a.iter().collect()).unwrap_or_default()
            }
            other => vec![other],
        };
        for p in processors {
            if p["type"].as_str() == Some("TemplateProcessing") {
                if let Some(single) = p["single"].as_array() {
                    let mut seen_a = false;
                    for item in single {
                        if item.get("Sequence").is_some() {
                            seen_a = true;
                        } else if seen_a {
                            if let Some(tok) = item["SpecialToken"]["id"].as_str() {
                                if let Some(ids) = p["special_tokens"][tok]["ids"].as_array() {
                                    for id in ids {
                                        suffix_ids.push(id.as_u64().unwrap_or(0) as u32);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(Self { vocab, ranks, added, suffix_ids })
    }

    fn bpe(&self, piece: &str, enc: &HashMap<u8, char>) -> Vec<u32> {
        let mut word: Vec<String> = piece.bytes().map(|b| enc[&b].to_string()).collect();
        if word.is_empty() {
            return vec![];
        }
        loop {
            if word.len() < 2 {
                break;
            }
            let mut best: Option<(usize, usize)> = None;
            for i in 0..word.len() - 1 {
                if let Some(&r) = self.ranks.get(&(word[i].clone(), word[i + 1].clone())) {
                    if best.map(|(br, _)| r < br).unwrap_or(true) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, bi)) = best else { break };
            let merged = format!("{}{}", word[bi], word[bi + 1]);
            let mut new_word = Vec::new();
            let mut i = 0;
            while i < word.len() {
                if i == bi {
                    new_word.push(merged.clone());
                    i += 2;
                } else {
                    new_word.push(word[i].clone());
                    i += 1;
                }
            }
            word = new_word;
        }
        word.iter().filter_map(|w| self.vocab.get(w).copied()).collect()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let enc = byte_encoder();
        // split on added tokens first
        let mut segments: Vec<(String, Option<u32>)> = vec![(text.to_string(), None)];
        for (tok, id) in &self.added {
            let mut next = Vec::new();
            for (seg, special) in segments {
                if special.is_some() {
                    next.push((seg, special));
                    continue;
                }
                let mut rest = seg.as_str();
                loop {
                    if let Some(pos) = rest.find(tok.as_str()) {
                        if pos > 0 {
                            next.push((rest[..pos].to_string(), None));
                        }
                        next.push((tok.clone(), Some(*id)));
                        rest = &rest[pos + tok.len()..];
                    } else {
                        if !rest.is_empty() {
                            next.push((rest.to_string(), None));
                        }
                        break;
                    }
                }
            }
            segments = next;
        }
        let mut ids = Vec::new();
        for (seg, special) in segments {
            if let Some(id) = special {
                ids.push(id);
            } else {
                for piece in split_gpt4(&seg) {
                    ids.extend(self.bpe(&piece, &enc));
                }
            }
        }
        ids.extend(self.suffix_ids.iter().copied());
        ids
    }
}

impl BpeTokenizer {
    /// Decode token ids back to text (byte-level inverse + added tokens literal).
    pub fn decode(&self, ids: &[u32]) -> String {
        let enc = byte_encoder();
        let mut inv: HashMap<char, u8> = HashMap::new();
        for (b, c) in &enc { inv.insert(*c, *b); }
        let mut rev: HashMap<u32, String> = HashMap::new();
        for (s, id) in &self.vocab { rev.insert(*id, s.clone()); }
        let mut added_map: HashMap<u32, String> = HashMap::new();
        for (s, id) in &self.added { added_map.insert(*id, s.clone()); }
        let mut bytes: Vec<u8> = Vec::new();
        let mut out = String::new();
        for id in ids {
            if let Some(s) = added_map.get(id) {
                if !bytes.is_empty() { out.push_str(&String::from_utf8_lossy(&bytes)); bytes.clear(); }
                out.push_str(s);
                continue;
            }
            if let Some(tok) = rev.get(id) {
                for ch in tok.chars() {
                    if let Some(b) = inv.get(&ch) { bytes.push(*b); }
                }
            }
        }
        if !bytes.is_empty() { out.push_str(&String::from_utf8_lossy(&bytes)); }
        out
    }
}
