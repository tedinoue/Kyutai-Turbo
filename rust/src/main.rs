mod engine;
mod safetensors;
mod server;
mod tokenizer;

use engine::{write_wav_pcm16, PocketTTSRustEngine};
use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

fn read_bin_f32(p: &str) -> Vec<f32> {
    let b = fs::read(p).expect("cannot read f32 bin");
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn read_bin_i32(p: &str) -> Vec<i32> {
    let b = fs::read(p).expect("cannot read i32 bin");
    b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 5 {
        eprintln!(
            "Usage:\n  kyutai_turbo_rs --parity <model.safetensors> <tokenizer.json> <voice.safetensors> <ref_dir>\n  kyutai_turbo_rs --synth  <model.safetensors> <tokenizer.json> <voice.safetensors> <text> <out.wav>\n  kyutai_turbo_rs --serve  <model.safetensors> <tokenizer.json> <voices_dir> [host] [port] [default_voice]"
        );
        std::process::exit(2);
    }
    let mode = &args[1];
    let model_path = &args[2];
    let tok_path = &args[3];
    let voice_path = &args[4];

    let t0 = Instant::now();
    let mut eng = PocketTTSRustEngine::load(model_path, tok_path).expect("load failed");

    if mode == "--serve" {
        for entry in fs::read_dir(voice_path).expect("cannot read voices_dir").flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                let name = p.file_stem().unwrap().to_str().unwrap().to_string();
                eng.load_voice(&name, &p).expect("load_voice failed");
                println!("Loaded voice: {}", name);
            }
        }
        println!("Rust CPU engine ready in {:.1} ms", t0.elapsed().as_secs_f64() * 1000.0);
        let host = args.get(5).map(|s| s.as_str()).unwrap_or("0.0.0.0");
        let port: u16 = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(8000);
        let def_v = args.get(7).cloned().unwrap_or_else(|| eng.list_voices().first().cloned().unwrap_or_default());
        server::serve(&mut eng, voice_path, host, port, &def_v).expect("serve failed");
        return;
    }

    eng.load_voice("v", Path::new(voice_path)).expect("load_voice failed");
    println!("Loaded model + voice (Rust CPU) in {:.2} ms", t0.elapsed().as_secs_f64() * 1000.0);

    if mode == "--parity" {
        let ref_dir = &args[5];
        let tokens = read_bin_i32(&format!("{}/tokens.bin", ref_dir));
        let noises = read_bin_f32(&format!("{}/noises.bin", ref_dir));
        let ref_lat = read_bin_f32(&format!("{}/latents.bin", ref_dir));
        let ref_wav = read_bin_f32(&format!("{}/wav.bin", ref_dir));
        let n_steps = noises.len() / 32;

        let p0 = Instant::now();
        let (got_lat, got_wav) = eng.run_parity("v", &tokens, &noises, n_steps).expect("parity failed");
        let ms = p0.elapsed().as_secs_f64() * 1000.0;

        let mut max_lat = 0.0f64;
        let mut sum_lat = 0.0f64;
        for (a, b) in got_lat.iter().zip(ref_lat.iter()) {
            let d = (*a - *b).abs() as f64;
            if d > max_lat { max_lat = d; }
            sum_lat += d;
        }
        let mut max_wav = 0.0f64;
        let mut sum_wav = 0.0f64;
        for (a, b) in got_wav.iter().zip(ref_wav.iter()) {
            let d = (*a - *b).abs() as f64;
            if d > max_wav { max_wav = d; }
            sum_wav += d;
        }
        println!(
            "Rust Parity ({} frames = {:.2}s audio) in {:.2} ms ({:.2}x real-time)",
            n_steps, n_steps as f64 * 0.08, ms, n_steps as f64 * 80.0 / ms
        );
        println!("  latents: max_abs_err={:.6}  mean_abs_err={:.6}", max_lat, sum_lat / ref_lat.len() as f64);
        println!("  wav:     max_abs_err={:.6}  mean_abs_err={:.6}", max_wav, sum_wav / ref_wav.len() as f64);
        return;
    }

    if mode == "--synth" {
        let text = &args[5];
        let out_wav = &args[6];
        let s0 = Instant::now();
        let wav = eng.synthesize("v", text, 0.3, -4.0, 350, true, 42).expect("synth failed");
        let ms = s0.elapsed().as_secs_f64() * 1000.0;
        let dur_s = wav.len() as f64 / 24000.0;
        write_wav_pcm16(out_wav, &wav, 24000).expect("write_wav failed");
        println!(
            "Rust Synthesized {:.2}s audio in {:.2} ms ({:.2}x real-time, RTF={:.2}) -> {}",
            dur_s, ms, dur_s * 1000.0 / ms, ms / (dur_s * 1000.0), out_wav
        );
    }
}
