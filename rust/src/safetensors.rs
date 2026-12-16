use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    BF16,
    F16,
    I64,
    I32,
    U8,
    Unknown,
}

#[derive(Clone, Debug)]
pub struct TensorMeta {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data_offset: usize,
    pub nbytes: usize,
}

impl TensorMeta {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

pub struct SafeTensors {
    bytes: Vec<u8>,
    data_start: usize,
    tensors: HashMap<String, TensorMeta>,
}

impl SafeTensors {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let bytes = fs::read(path.as_ref())
            .map_err(|e| format!("SafeTensors: cannot read {:?}: {}", path.as_ref(), e))?;
        if bytes.len() < 8 {
            return Err("SafeTensors: file too small".into());
        }
        let hdr_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        if 8 + hdr_len > bytes.len() {
            return Err("SafeTensors: corrupt header length".into());
        }
        let hdr = std::str::from_utf8(&bytes[8..8 + hdr_len])
            .map_err(|e| format!("SafeTensors: invalid UTF-8 header: {}", e))?;
        let tensors = parse_header(hdr)?;
        Ok(Self {
            bytes,
            data_start: 8 + hdr_len,
            tensors,
        })
    }

    pub fn meta(&self, name: &str) -> Result<&TensorMeta, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("SafeTensors: missing tensor {}", name))
    }

    pub fn raw_slice(&self, name: &str) -> Result<&[u8], String> {
        let m = self.meta(name)?;
        let a = self.data_start + m.data_offset;
        let b = a + m.nbytes;
        Ok(&self.bytes[a..b])
    }

    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let m = self.meta(name)?;
        let raw = self.raw_slice(name)?;
        let n = m.numel();
        let mut out = vec![0.0f32; n];
        match m.dtype {
            DType::F32 => {
                for (i, ch) in raw.chunks_exact(4).enumerate() {
                    out[i] = f32::from_le_bytes(ch.try_into().unwrap());
                }
            }
            DType::BF16 => {
                for (i, ch) in raw.chunks_exact(2).enumerate() {
                    let bits = u16::from_le_bytes(ch.try_into().unwrap());
                    out[i] = f32::from_bits((bits as u32) << 16);
                }
            }
            _ => return Err(format!("SafeTensors: unsupported dtype for f32 on {}", name)),
        }
        Ok(out)
    }

    pub fn read_bf16(&self, name: &str) -> Result<Vec<u16>, String> {
        let m = self.meta(name)?;
        let raw = self.raw_slice(name)?;
        let n = m.numel();
        let mut out = vec![0u16; n];
        match m.dtype {
            DType::BF16 => {
                for (i, ch) in raw.chunks_exact(2).enumerate() {
                    out[i] = u16::from_le_bytes(ch.try_into().unwrap());
                }
            }
            DType::F32 => {
                for (i, ch) in raw.chunks_exact(4).enumerate() {
                    let u = u32::from_le_bytes(ch.try_into().unwrap());
                    let r = u.wrapping_add(0x7FFF_u32 + ((u >> 16) & 1));
                    out[i] = (r >> 16) as u16;
                }
            }
            _ => return Err(format!("SafeTensors: unsupported dtype for bf16 on {}", name)),
        }
        Ok(out)
    }

    pub fn read_i64_scalar(&self, name: &str) -> Result<i64, String> {
        let m = self.meta(name)?;
        if m.dtype != DType::I64 || m.numel() < 1 {
            return Err(format!("SafeTensors: expected I64 scalar for {}", name));
        }
        let raw = self.raw_slice(name)?;
        Ok(i64::from_le_bytes(raw[0..8].try_into().unwrap()))
    }
}

fn skip_ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') {
        *i += 1;
    }
}

fn parse_str(b: &[u8], i: &mut usize) -> Result<String, String> {
    skip_ws(b, i);
    if *i >= b.len() || b[*i] != b'"' {
        return Err("JSON: expected '\"'".into());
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
                b't' => out.push('\t'),
                c => out.push(c as char),
            }
        } else {
            out.push(b[*i] as char);
        }
        *i += 1;
    }
    if *i >= b.len() || b[*i] != b'"' {
        return Err("JSON: unterminated string".into());
    }
    *i += 1;
    Ok(out)
}

fn parse_usize(b: &[u8], i: &mut usize) -> Result<usize, String> {
    skip_ws(b, i);
    let start = *i;
    while *i < b.len() && b[*i].is_ascii_digit() {
        *i += 1;
    }
    std::str::from_utf8(&b[start..*i])
        .unwrap()
        .parse::<usize>()
        .map_err(|e| format!("JSON int parse: {}", e))
}

fn skip_val(b: &[u8], i: &mut usize) -> Result<(), String> {
    skip_ws(b, i);
    if *i >= b.len() {
        return Ok(());
    }
    match b[*i] {
        b'"' => {
            let _ = parse_str(b, i)?;
        }
        b'{' | b'[' => {
            let open = b[*i];
            let close = if open == b'{' { b'}' } else { b']' };
            let mut depth = 1usize;
            *i += 1;
            while *i < b.len() && depth > 0 {
                if b[*i] == b'"' {
                    let _ = parse_str(b, i)?;
                } else {
                    if b[*i] == open {
                        depth += 1;
                    } else if b[*i] == close {
                        depth -= 1;
                    }
                    *i += 1;
                }
            }
        }
        _ => {
            while *i < b.len() && !matches!(b[*i], b',' | b'}' | b']') {
                *i += 1;
            }
        }
    }
    Ok(())
}

fn parse_header(s: &str) -> Result<HashMap<String, TensorMeta>, String> {
    let b = s.as_bytes();
    let mut i = 0;
    skip_ws(b, &mut i);
    if i >= b.len() || b[i] != b'{' {
        return Err("SafeTensors: bad JSON root".into());
    }
    i += 1;
    let mut map = HashMap::new();
    while i < b.len() {
        skip_ws(b, &mut i);
        if b[i] == b'}' {
            break;
        }
        let key = parse_str(b, &mut i)?;
        skip_ws(b, &mut i);
        if b[i] != b':' {
            return Err("SafeTensors: expected ':'".into());
        }
        i += 1;
        if key == "__metadata__" {
            skip_val(b, &mut i)?;
        } else {
            skip_ws(b, &mut i);
            if b[i] != b'{' {
                return Err("SafeTensors: expected object".into());
            }
            i += 1;
            let mut meta = TensorMeta {
                dtype: DType::Unknown,
                shape: Vec::new(),
                data_offset: 0,
                nbytes: 0,
            };
            while i < b.len() {
                skip_ws(b, &mut i);
                if b[i] == b'}' {
                    i += 1;
                    break;
                }
                let fk = parse_str(b, &mut i)?;
                skip_ws(b, &mut i);
                i += 1; // ':'
                match fk.as_str() {
                    "dtype" => {
                        let d = parse_str(b, &mut i)?;
                        meta.dtype = match d.as_str() {
                            "F32" => DType::F32,
                            "BF16" => DType::BF16,
                            "F16" => DType::F16,
                            "I64" => DType::I64,
                            "I32" => DType::I32,
                            "U8" => DType::U8,
                            _ => DType::Unknown,
                        };
                    }
                    "shape" => {
                        skip_ws(b, &mut i);
                        i += 1; // '['
                        while i < b.len() {
                            skip_ws(b, &mut i);
                            if b[i] == b']' {
                                i += 1;
                                break;
                            }
                            meta.shape.push(parse_usize(b, &mut i)?);
                            skip_ws(b, &mut i);
                            if i < b.len() && b[i] == b',' {
                                i += 1;
                            }
                        }
                    }
                    "data_offsets" => {
                        skip_ws(b, &mut i);
                        i += 1; // '['
                        let a = parse_usize(b, &mut i)?;
                        skip_ws(b, &mut i);
                        if i < b.len() && b[i] == b',' {
                            i += 1;
                        }
                        let end = parse_usize(b, &mut i)?;
                        skip_ws(b, &mut i);
                        if i < b.len() && b[i] == b']' {
                            i += 1;
                        }
                        meta.data_offset = a;
                        meta.nbytes = end - a;
                    }
                    _ => skip_val(b, &mut i)?,
                }
                skip_ws(b, &mut i);
                if i < b.len() && b[i] == b',' {
                    i += 1;
                }
            }
            map.insert(key, meta);
        }
        skip_ws(b, &mut i);
        if i < b.len() && b[i] == b',' {
            i += 1;
        }
    }
    Ok(map)
}
