use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub struct UnigramTokenizer {
    scores: Vec<f64>,
    piece_to_id: HashMap<Vec<u8>, usize>,
    byte_id: [usize; 256],
    max_piece_len: usize,
}

impl UnigramTokenizer {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let s = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("UnigramTokenizer: cannot open {:?}: {}", path.as_ref(), e))?;
        let b = s.as_bytes();
        let mut pos = s
            .find("\"vocab\"")
            .ok_or_else(|| "tokenizer.json: missing vocab".to_string())?;
        pos += s[pos..]
            .find('[')
            .ok_or_else(|| "tokenizer.json: bad vocab".to_string())?
            + 1;

        let mut scores = Vec::new();
        let mut piece_to_id = HashMap::new();
        let mut byte_id = [0usize; 256];
        let mut max_piece_len = 0usize;
        let mut id = 0usize;

        while pos < b.len() {
            skip_ws(b, &mut pos);
            if b[pos] == b']' {
                break;
            }
            if b[pos] != b'[' {
                return Err("tokenizer.json: expected '['".into());
            }
            pos += 1;
            let piece = parse_json_str(b, &mut pos)?;
            skip_ws(b, &mut pos);
            if pos < b.len() && b[pos] == b',' {
                pos += 1;
            }
            let score = parse_json_f64(b, &mut pos)?;
            skip_ws(b, &mut pos);
            if pos < b.len() && b[pos] == b']' {
                pos += 1;
            }
            skip_ws(b, &mut pos);
            if pos < b.len() && b[pos] == b',' {
                pos += 1;
            }

            scores.push(score);
            if id >= 4 {
                let pb = piece.as_bytes().to_vec();
                if pb.len() > max_piece_len {
                    max_piece_len = pb.len();
                }
                piece_to_id.insert(pb, id);
            }
            if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
                if let Ok(byte_val) = usize::from_str_radix(&piece[3..5], 16) {
                    if byte_val < 256 {
                        byte_id[byte_val] = id;
                    }
                }
            }
            id += 1;
        }
        Ok(Self {
            scores,
            piece_to_id,
            byte_id,
            max_piece_len,
        })
    }

    pub fn encode(&self, raw_text: &str) -> Vec<i32> {
        let text = preprocess_english(raw_text);
        let mut out = Vec::new();
        for word in text.split_ascii_whitespace() {
            let mut chunk = Vec::with_capacity(3 + word.len());
            chunk.extend_from_slice("\u{2581}".as_bytes());
            chunk.extend_from_slice(word.as_bytes());
            self.viterbi_encode(&chunk, &mut out);
        }
        out
    }

    fn viterbi_encode(&self, s: &[u8], out: &mut Vec<i32>) {
        let n = s.len();
        let neg_inf = -1e30f64;
        let mut best = vec![neg_inf; n + 1];
        let mut prev_pos = vec![-1isize; n + 1];
        let mut best_id = vec![-1isize; n + 1];
        best[0] = 0.0;

        for i in 0..n {
            if best[i] <= neg_inf * 0.5 {
                continue;
            }
            let mut matched = false;
            let max_len = self.max_piece_len.min(n - i);
            for len in 1..=max_len {
                if let Some(&tid) = self.piece_to_id.get(&s[i..i + len]) {
                    let cand = best[i] + self.scores[tid];
                    if cand > best[i + len] {
                        best[i + len] = cand;
                        prev_pos[i + len] = i as isize;
                        best_id[i + len] = tid as isize;
                    }
                    matched = true;
                }
            }
            if !matched {
                let cand = best[i] - 100.0;
                if cand > best[i + 1] {
                    best[i + 1] = cand;
                    prev_pos[i + 1] = i as isize;
                    best_id[i + 1] = self.byte_id[s[i] as usize] as isize;
                }
            }
        }
        let mut rev = Vec::new();
        let mut cur = n as isize;
        while cur > 0 {
            let tid = best_id[cur as usize];
            if tid < 0 {
                break;
            }
            rev.push(tid as i32);
            cur = prev_pos[cur as usize];
        }
        rev.reverse();
        out.extend(rev);
    }
}

fn preprocess_english(raw: &str) -> String {
    let mut s = raw.trim().replace('\u{2019}', "'").replace('\u{2018}', "'");
    if s.is_empty() {
        return s;
    }
    let bytes = unsafe { s.as_bytes_mut() };
    if bytes[0].is_ascii_lowercase() {
        bytes[0] = bytes[0].to_ascii_uppercase();
    }
    if bytes.last().map(|c| c.is_ascii_alphanumeric()).unwrap_or(false) {
        s.push('.');
    }
    s
}

fn skip_ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') {
        *i += 1;
    }
}

fn parse_json_str(b: &[u8], i: &mut usize) -> Result<String, String> {
    skip_ws(b, i);
    if *i >= b.len() || b[*i] != b'"' {
        return Err("tokenizer JSON: expected '\"'".into());
    }
    *i += 1;
    let mut out = String::new();
    while *i < b.len() && b[*i] != b'"' {
        if b[*i] == b'\\' && *i + 1 < b.len() {
            *i += 1;
            match b[*i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' if *i + 4 < b.len() => {
                    let hex = std::str::from_utf8(&b[*i + 1..*i + 5]).unwrap();
                    let cp = u32::from_str_radix(hex, 16).unwrap_or(0);
                    if let Some(ch) = char::from_u32(cp) {
                        out.push(ch);
                    }
                    *i += 4;
                }
                c => out.push(c as char),
            }
        } else {
            // Preserve UTF-8 multi-byte sequences verbatim
            let start = *i;
            while *i < b.len() && b[*i] != b'"' && b[*i] != b'\\' {
                *i += 1;
            }
            out.push_str(std::str::from_utf8(&b[start..*i]).unwrap_or(""));
            continue;
        }
        *i += 1;
    }
    if *i < b.len() && b[*i] == b'"' {
        *i += 1;
    }
    Ok(out)
}

fn parse_json_f64(b: &[u8], i: &mut usize) -> Result<f64, String> {
    skip_ws(b, i);
    let start = *i;
    while *i < b.len()
        && (b[*i].is_ascii_digit() || matches!(b[*i], b'-' | b'+' | b'.' | b'e' | b'E'))
    {
        *i += 1;
    }
    std::str::from_utf8(&b[start..*i])
        .unwrap()
        .parse::<f64>()
        .map_err(|e| format!("tokenizer f64: {}", e))
}
