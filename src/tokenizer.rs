//! Zero-Python Pure-Rust Tiktoken BPE Tokenizer for Qwen4-35B-A3B.
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub struct Qwen4Tokenizer {
    encoder: HashMap<Vec<u8>, i32>,
    decoder: Vec<Vec<u8>>,
    special_enc: HashMap<String, i32>,
    special_dec: HashMap<i32, String>,
    pub eos_id: i32,
    pub im_end_id: i32,
}

fn b64_decode(s: &str) -> Vec<u8> {
    const TABLE: &[u8; 128] = &{
        let mut t = [255u8; 128];
        let mut i = 0u8;
        while i < 26 { t[(b'A' + i) as usize] = i; i += 1; }
        let mut i = 0u8;
        while i < 26 { t[(b'a' + i) as usize] = 26 + i; i += 1; }
        let mut i = 0u8;
        while i < 10 { t[(b'0' + i) as usize] = 52 + i; i += 1; }
        t[b'+' as usize] = 62;
        t[b'/' as usize] = 63;
        t
    };
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in s.bytes() {
        if b == b'=' || b >= 128 { continue; }
        let v = TABLE[b as usize];
        if v == 255 { continue; }
        buf = (buf << 6) | (v as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    out
}

impl Qwen4Tokenizer {
    pub fn load(model_dir: &Path) -> Self {
        let tik_path = model_dir.join("tiktoken.model");
        let content = fs::read_to_string(&tik_path).expect("Failed to read tiktoken.model");
        let mut encoder = HashMap::with_capacity(260_000);
        let mut decoder: Vec<Vec<u8>> = Vec::with_capacity(260_000);

        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() { continue; }
            if let Some((b64, rank_str)) = line.split_once(' ') {
                let bytes = b64_decode(b64);
                let rank: i32 = rank_str.parse().unwrap();
                let idx = rank as usize;
                if idx >= decoder.len() {
                    decoder.resize(idx + 1, Vec::new());
                }
                decoder[idx] = bytes.clone();
                encoder.insert(bytes, rank);
            }
        }

        let mut special_enc = HashMap::new();
        let mut special_dec = HashMap::new();
        let cfg_path = model_dir.join("tokenizer_config.json");
        if let Ok(cfg_str) = fs::read_to_string(&cfg_path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&cfg_str) {
                if let Some(map) = val.get("added_tokens_decoder").and_then(|v| v.as_object()) {
                    for (id_str, obj) in map {
                        if let (Ok(id), Some(txt)) = (id_str.parse::<i32>(), obj.get("content").and_then(|c| c.as_str())) {
                            special_enc.insert(txt.to_string(), id);
                            special_dec.insert(id, txt.to_string());
                        }
                    }
                }
            }
        }

        let eos_id = *special_enc.get("<|endoftext|>").unwrap_or(&248044);
        let im_end_id = *special_enc.get("<|im_end|>").unwrap_or(&248046);
        Self { encoder, decoder, special_enc, special_dec, eos_id, im_end_id }
    }

    fn bpe_encode_chunk(&self, bytes: &[u8]) -> Vec<i32> {
        if bytes.is_empty() { return Vec::new(); }
        if let Some(&id) = self.encoder.get(bytes) {
            return vec![id];
        }
        // Standard byte-pair merge algorithm (lowest rank pair merged first!)
        let mut parts: Vec<Vec<u8>> = bytes.iter().map(|&b| vec![b]).collect();
        loop {
            if parts.len() < 2 { break; }
            let mut best_rank = i32::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..parts.len() - 1 {
                let mut merged = Vec::with_capacity(parts[i].len() + parts[i + 1].len());
                merged.extend_from_slice(&parts[i]);
                merged.extend_from_slice(&parts[i + 1]);
                if let Some(&r) = self.encoder.get(&merged) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX { break; }
            let right = parts.remove(best_idx + 1);
            parts[best_idx].extend_from_slice(&right);
        }
        parts.into_iter().filter_map(|p| self.encoder.get(&p).copied()).collect()
    }

    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut ids = Vec::new();
        // Split around special tokens like <|im_start|>, <|im_end|>, <think>, </think>
        let mut specials: Vec<(&String, &i32)> = self.special_enc.iter().collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, &str, i32)> = None;
            for &(sp, &id) in &specials {
                if let Some(pos) = rest.find(sp.as_str()) {
                    if earliest.is_none() || pos < earliest.unwrap().0 {
                        earliest = Some((pos, sp.as_str(), id));
                    }
                }
            }
            match earliest {
                Some((pos, sp, id)) => {
                    if pos > 0 {
                        self.encode_plain(&rest[..pos], &mut ids);
                    }
                    ids.push(id);
                    rest = &rest[pos + sp.len()..];
                }
                None => {
                    self.encode_plain(rest, &mut ids);
                    break;
                }
            }
        }
        ids
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<i32>) {
        // EXACT Qwen4 Tiktoken pat_str (bit-identical to tokenization_qwen4.py!):
        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        // |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        // |\p{N}
        // | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        // |\s*[\r\n]+
        // |\s+(?!\S)
        // |\s+
        #[inline]
        fn is_mark(c: char) -> bool {
            let u = c as u32;
            (0x0300..=0x036F).contains(&u)
                || (0x0483..=0x0489).contains(&u)
                || (0x0591..=0x05BD).contains(&u)
                || (0x0610..=0x061A).contains(&u)
                || (0x064B..=0x065F).contains(&u)
                || u == 0x0670
                || (0x06D6..=0x06ED).contains(&u)
                || (0xFE20..=0xFE2F).contains(&u)
        }
        #[inline]
        fn is_lm(c: char) -> bool {
            c.is_alphabetic() || is_mark(c)
        }

        let chars: Vec<(usize, char)> = text.char_indices().collect();
        let n = chars.len();
        let mut idx = 0usize;
        let bytes = text.as_bytes();

        while idx < n {
            let start_b = chars[idx].0;
            let c0 = chars[idx].1;

            // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if c0 == '\'' && idx + 1 < n {
                let c1 = chars[idx + 1].1.to_ascii_lowercase();
                if matches!(c1, 's' | 't' | 'm' | 'd') {
                    let end_b = if idx + 2 < n { chars[idx + 2].0 } else { text.len() };
                    out.extend(self.bpe_encode_chunk(&bytes[start_b..end_b]));
                    idx += 2;
                    continue;
                }
                if idx + 2 < n {
                    let c2 = chars[idx + 2].1.to_ascii_lowercase();
                    if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
                        let end_b = if idx + 3 < n { chars[idx + 3].0 } else { text.len() };
                        out.extend(self.bpe_encode_chunk(&bytes[start_b..end_b]));
                        idx += 3;
                        continue;
                    }
                }
            }

            // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if is_lm(c0) {
                let mut j = idx + 1;
                while j < n && is_lm(chars[j].1) { j += 1; }
                let end_b = if j < n { chars[j].0 } else { text.len() };
                out.extend(self.bpe_encode_chunk(&bytes[start_b..end_b]));
                idx = j;
                continue;
            }
            if c0 != '\r' && c0 != '\n' && !c0.is_alphabetic() && !c0.is_numeric() && idx + 1 < n && is_lm(chars[idx + 1].1) {
                let mut j = idx + 2;
                while j < n && is_lm(chars[j].1) { j += 1; }
                let end_b = if j < n { chars[j].0 } else { text.len() };
                out.extend(self.bpe_encode_chunk(&bytes[start_b..end_b]));
                idx = j;
                continue;
            }

            // Branch 3: \p{N}
            if c0.is_numeric() {
                let end_b = if idx + 1 < n { chars[idx + 1].0 } else { text.len() };
                out.extend(self.bpe_encode_chunk(&bytes[start_b..end_b]));
                idx += 1;
                continue;
            }

            // Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            let is_sym = |c: char| !c.is_whitespace() && !is_lm(c) && !c.is_numeric();
            if is_sym(c0) || (c0 == ' ' && idx + 1 < n && is_sym(chars[idx + 1].1)) {
                let mut j = if c0 == ' ' { idx + 2 } else { idx + 1 };
                while j < n && is_sym(chars[j].1) { j += 1; }
                while j < n && (chars[j].1 == '\r' || chars[j].1 == '\n') { j += 1; }
                let end_b = if j < n { chars[j].0 } else { text.len() };
                out.extend(self.bpe_encode_chunk(&bytes[start_b..end_b]));
                idx = j;
                continue;
            }

            // Branch 5, 6, 7: whitespace (\s*[\r\n]+ | \s+(?!\S) | \s+)
            if c0.is_whitespace() {
                let mut j = idx;
                let mut last_nl: Option<usize> = None;
                while j < n && chars[j].1.is_whitespace() {
                    if chars[j].1 == '\r' || chars[j].1 == '\n' {
                        last_nl = Some(j + 1);
                    }
                    j += 1;
                }
                let next_idx = if let Some(nl_end) = last_nl {
                    // \s*[\r\n]+
                    nl_end
                } else if j == n {
                    // trailing \s+ at EOF
                    j
                } else if j - idx > 1 {
                    // \s+(?!\S): leave the last space for the next token!
                    j - 1
                } else {
                    // single space before non-whitespace that wasn't absorbed by branch 2/4
                    j
                };
                let end_b = if next_idx < n { chars[next_idx].0 } else { text.len() };
                out.extend(self.bpe_encode_chunk(&bytes[start_b..end_b]));
                idx = next_idx;
                continue;
            }

            // Fallback single char
            let end_b = if idx + 1 < n { chars[idx + 1].0 } else { text.len() };
            out.extend(self.bpe_encode_chunk(&bytes[start_b..end_b]));
            idx += 1;
        }
    }

    pub fn decode_token_bytes(&self, id: i32) -> &[u8] {
        if let Some(sp) = self.special_dec.get(&id) {
            return sp.as_bytes();
        }
        let idx = id as usize;
        if idx < self.decoder.len() {
            &self.decoder[idx]
        } else {
            &[]
        }
    }

    pub fn decode_token(&self, id: i32) -> String {
        if let Some(sp) = self.special_dec.get(&id) {
            return sp.clone();
        }
        let idx = id as usize;
        if idx < self.decoder.len() {
            String::from_utf8_lossy(&self.decoder[idx]).into_owned()
        } else {
            String::new()
        }
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        let mut raw = Vec::new();
        for &id in ids {
            if self.special_dec.contains_key(&id) { continue; }
            let idx = id as usize;
            if idx < self.decoder.len() {
                raw.extend_from_slice(&self.decoder[idx]);
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}

/// Streaming UTF-8 decoder: buffers partial multi-byte UTF-8 sequences across BPE tokens
/// so emojis (`😊`, `🔥`) and Arabic characters NEVER render as ``!
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn new() -> Self {
        Self { pending: Vec::with_capacity(16) }
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        out.push_str(unsafe { std::str::from_utf8_unchecked(&self.pending[..valid_up_to]) });
                        self.pending.drain(..valid_up_to);
                    }
                    if let Some(err_len) = e.error_len() {
                        // Truly invalid byte sequence (not an incomplete multi-byte char) -> skip it
                        out.push('\u{FFFD}');
                        self.pending.drain(..err_len);
                    } else {
                        // Incomplete multi-byte UTF-8 sequence at end -> wait for next token!
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() { return String::new(); }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}
