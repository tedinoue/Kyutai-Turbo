use crate::engine::{encode_wav_pcm16, PocketTTSRustEngine};
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::time::Instant;

pub fn serve(
    eng: &mut PocketTTSRustEngine,
    voices_dir: &str,
    host: &str,
    port: u16,
    default_voice: &str,
) -> Result<(), String> {
    let addr = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {}: {}", addr, e))?;
    println!(
        "kyutai-turbo-rs HTTP server listening on http://{} (default_voice={})",
        addr, default_voice
    );
    for stream in listener.incoming() {
        if let Ok(mut s) = stream {
            let _ = handle_client(&mut s, eng, voices_dir, default_voice);
        }
    }
    Ok(())
}

fn sync_new_voices(eng: &mut PocketTTSRustEngine, voices_dir: &str) {
    if let Ok(rd) = fs::read_dir(voices_dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                    if !eng.has_voice(stem) && eng.load_voice(stem, &p).is_ok() {
                        println!("Dynamically loaded voice: {}", stem);
                    }
                }
            }
        }
    }
}

fn send_resp(s: &mut TcpStream, code: u16, status: &str, ctype: &str, body: &[u8], extra: &str) {
    let hdr = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\n{}Connection: close\r\n\r\n",
        code, status, ctype, body.len(), extra
    );
    let _ = s.write_all(hdr.as_bytes());
    let _ = s.write_all(body);
}

fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn extract_multipart_field(body: &str, boundary: &str, name: &str) -> String {
    let needle = format!("name=\"{}\"", name);
    let Some(pos) = body.find(&needle) else { return String::new() };
    let Some(vs) = body[pos..].find("\r\n\r\n") else { return String::new() };
    let start = pos + vs + 4;
    let delim = format!("\r\n--{}", boundary);
    let end = body[start..].find(&delim).map(|e| start + e).unwrap_or(body.len());
    body[start..end].to_string()
}

fn extract_json_str(body: &str, key: &str) -> String {
    let needle = format!("\"{}\"", key);
    let Some(p) = body.find(&needle) else { return String::new() };
    let rest = &body[p + needle.len()..];
    let Some(c) = rest.find(':') else { return String::new() };
    let rest = &rest[c + 1..];
    let Some(q) = rest.find('"') else { return String::new() };
    let bytes = rest[q + 1..].as_bytes();
    let mut out = String::new();
    let mut i = 0;
    while i < bytes.len() && bytes[i] != b'"' {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 1;
            out.push(bytes[i] as char);
        } else {
            out.push(bytes[i] as char);
        }
        i += 1;
    }
    out
}

fn handle_client(
    s: &mut TcpStream,
    eng: &mut PocketTTSRustEngine,
    voices_dir: &str,
    default_voice: &str,
) -> Result<(), String> {
    let mut req = Vec::with_capacity(4096);
    let mut buf = [0u8; 4096];
    let mut hdr_end: Option<usize> = None;
    let mut content_len = 0usize;

    loop {
        let n = s.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 { break; }
        req.extend_from_slice(&buf[..n]);
        if hdr_end.is_none() {
            if let Some(p) = find_subslice(&req, b"\r\n\r\n") {
                hdr_end = Some(p);
                let hlow = String::from_utf8_lossy(&req[..p]).to_ascii_lowercase();
                if let Some(cl) = hlow.find("content-length:") {
                    let line_end = hlow[cl..].find("\r\n").map(|e| cl + e).unwrap_or(hlow.len());
                    content_len = hlow[cl + 15..line_end].trim().parse().unwrap_or(0);
                }
                if hlow.contains("expect: 100-continue") && req.len() < p + 4 + content_len {
                    let _ = s.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
                }
            }
        }
        if let Some(p) = hdr_end {
            if req.len() >= p + 4 + content_len { break; }
        }
    }

    let Some(p) = hdr_end else { return Ok(()) };
    let header = String::from_utf8_lossy(&req[..p]).to_string();
    let body = String::from_utf8_lossy(&req[p + 4..(p + 4 + content_len).min(req.len())]).to_string();
    let mut first = header.lines().next().unwrap_or("").split_ascii_whitespace();
    let method = first.next().unwrap_or("");
    let path = first.next().unwrap_or("");

    if method == "GET" && path == "/health" {
        let j = b"{\"status\":\"healthy\",\"engine\":\"kyutai-turbo-rs\",\"cuda_graphs\":false}";
        send_resp(s, 200, "OK", "application/json", j, "");
        return Ok(());
    }
    if method == "GET" && path == "/voices" {
        sync_new_voices(eng, voices_dir);
        let vs: Vec<String> = eng.list_voices().into_iter().map(|v| format!("\"{}\"", v)).collect();
        let j = format!("{{\"local\":[{}],\"default\":\"{}\"}}", vs.join(","), default_voice);
        send_resp(s, 200, "OK", "application/json", j.as_bytes(), "");
        return Ok(());
    }
    if method == "POST" && (path == "/tts" || path == "/v1/audio/speech") {
        let (text, mut voice) = if let Some(bpos) = header.find("boundary=") {
            let rest = &header[bpos + 9..];
            let bend = rest.find(|c| c == '\r' || c == '\n' || c == ';').unwrap_or(rest.len());
            let boundary = rest[..bend].trim_matches('"');
            let t = extract_multipart_field(&body, boundary, "text");
            let mut v = extract_multipart_field(&body, boundary, "voice_url");
            if v.is_empty() { v = extract_multipart_field(&body, boundary, "voice"); }
            (t, v)
        } else {
            let mut t = extract_json_str(&body, "text");
            if t.is_empty() { t = extract_json_str(&body, "input"); }
            let mut v = extract_json_str(&body, "voice_url");
            if v.is_empty() { v = extract_json_str(&body, "voice"); }
            (t, v)
        };
        if voice.is_empty() { voice = default_voice.to_string(); }
        if text.is_empty() {
            send_resp(s, 400, "Bad Request", "application/json", b"{\"error\":\"text is required\"}", "");
            return Ok(());
        }
        if !eng.has_voice(&voice) { sync_new_voices(eng, voices_dir); }
        if !eng.has_voice(&voice) {
            let e = format!("{{\"error\":\"unknown voice: {}\"}}", voice);
            send_resp(s, 400, "Bad Request", "application/json", e.as_bytes(), "");
            return Ok(());
        }
        let t0 = Instant::now();
        let pcm = eng.synthesize(&voice, &text, 0.3, -4.0, 350, true, 0)?;
        let wav = encode_wav_pcm16(&pcm, PocketTTSRustEngine::SAMPLE_RATE as u32);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let dur = pcm.len() as f64 / 24000.0;
        println!("[POST {}] voice={} dur={:.2}s gen={:.1}ms ({:.1}x RT)", path, voice, dur, ms, dur * 1000.0 / ms);
        send_resp(s, 200, "OK", "audio/wav", &wav, "Content-Disposition: attachment; filename=generated_speech.wav\r\n");
        return Ok(());
    }
    let _ = Path::new(voices_dir);
    send_resp(s, 404, "Not Found", "application/json", b"{\"error\":\"not found\"}", "");
    Ok(())
}
