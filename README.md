# Kyutai-Turbo

> **Attribution:** Kyutai-Turbo is an independent, community-built native inference runtime for **[Kyutai Pocket TTS](https://github.com/kyutai-labs/pocket-tts)** by **[Kyutai Labs](https://kyutai.org/)**. The model architecture, pretrained weights ([`kyutai/pocket-tts`](https://huggingface.co/kyutai/pocket-tts)), tokenizer, and original reference implementation are entirely the work of Kyutai Labs. This repository provides zero-Python C++20 (CUDA & CPU) and Rust inference engines that load Kyutai's official weights directly — no model weights are redistributed here.

![Kyutai-Turbo Four-Way Engine Comparison](assets/kyutai_turbo_comparison.png)

Standalone, zero-Python **C++20** (**CUDA + CUDA Graphs** and **CPU SIMD + OpenMP**) and **zero-dependency Rust** (**CPU SIMD + lock-free thread pool**) inference engines and HTTP servers for **[Kyutai Pocket TTS](https://github.com/kyutai-labs/pocket-tts)** (109.5M parameters, zero-shot voice cloning).

Built for near-zero-latency local audio generation with native BF16 `safetensors` loading, built-in loudness normalization, and a drop-in HTTP API — pick whichever binary fits your machine:
- **`kyutai_turbo`** (`1.4 MB`, C++20/CUDA + CUDA Graphs) — **27–28x real-time**, `485 MiB` VRAM
- **`kyutai_turbo_cpu`** (`213 KB`, C++20 + AVX2/NEON + OpenMP) — **4.0x real-time** on x86 laptop CPU, `442 MiB` RAM
- **`kyutai_turbo_rs`** (`581 KB`, pure Rust stdlib + AVX2/NEON, **zero external crates**) — matches C++20 speed (`1.65x` vs `1.64x` RT head-to-head on ARM64 NEON), `409 MiB` RAM, memory-safe HTTP/safetensors parser, builds everywhere with `cargo build --release`

## Benchmarks & Footprint

### 1. All Four Engines at a Glance

| Engine | Runtime / Deps | Binary Size | GPU VRAM | Host RAM (RSS) | Cold Load | Speed (RTF) | PyTorch Latent Parity |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python `pocket-tts`** (CPU baseline) | Python + PyTorch (~3 GB venv) | ~3 GB env | `0 MiB` | `860 – 1,966 MiB` | `~5,000 ms` | `2.7x` RT (`0.37`) *(x86_64)* | baseline |
| **`kyutai_turbo_cpu`** (C++20 SIMD + OpenMP) | `g++` + OpenMP | **`213 KB`** *(x86)* / `222 KB` *(ARM64)* | **`0 MiB`** | **`442 MiB`** | **`152 – 168 ms`** | **`4.0x` RT** (`0.25`) *(x86_64)* · **`1.64x` RT** (`0.61`) *(ARM64)* | `mean_abs_err = 0.000004` |
| **`kyutai_turbo_rs`** (Pure Rust SIMD) | **Zero external crates** (`std` only) | **`581 KB`** *(stripped)* | **`0 MiB`** | **`409 MiB`** | **`217 ms`** | **`1.65x` RT** (`0.61`) *(ARM64 head-to-head)* | `mean_abs_err = 0.000005` |
| **`kyutai_turbo`** (C++20/CUDA + CUDA Graphs) | CUDA + cuBLAS | **`1.4 MB`** | **`485 MiB`** *(model + 4 voices + graphs)* | **`332 MiB`** | **`230 ms`** | **`27.1 – 28.0x` RT** (`0.036`) *(RTX 3060)* | `frame 0 max = 0.000221` |

### 2. Per-Clip Timing on x86_64 Laptop + RTX 3060 (6 GB, `sm_86`)

| Clip | Python `pocket-tts` (CPU) | **`kyutai_turbo_cpu` (C++20 AVX2 + OpenMP)** | **`kyutai_turbo` (RTX 3060 + CUDA Graphs)** |
|---|---:|---:|---:|
| **5.12 s clip** | `1,726 ms` (`2.7x` RT) | **`1,291 ms`** (**`4.0x` RT**) | **`188.7 ms`** (**`27.1x` RT**) |
| **6.32 s clip** | `2,259 ms` (`2.7x` RT) | **`1,559 ms`** (**`4.1x` RT**) | **`225.6 ms`** (**`28.0x` RT**) |
| **8.72 s clip** | `3,234 ms` (`2.7x` RT) | **`2,192 ms`** (**`4.0x` RT**) | **`313.1 ms`** (**`27.9x` RT**) |
| **Per-frame (`80 ms` chunk)** | `~29 ms` | **`~20 ms`** | **`~2.9 ms`** |

### 3. Head-to-Head C++20 vs. Pure Rust on ARM64 NEON

| Metric | **`kyutai_turbo_cpu` (C++20 + OpenMP + NEON)** | **`kyutai_turbo_rs` (Pure Rust + NEON, 0 crates)** |
|---|---:|---:|
| **Compile time** | `~2 s` | **`4.09 s`** *(offline, zero downloads)* |
| **Binary size** | `222 KB` | `581 KB` *(stripped)* |
| **Host RAM (RSS)** | `441 MiB` | **`409 MiB`** |
| **Cold load** | `160 ms` | `217 ms` |
| **Speed (ARM64 NEON)** | `1.64x` RT (`RTF 0.61`) | **`1.65x` RT** (`RTF 0.61`) |
| **PyTorch latent parity** | `mean_abs_err = 0.000004` (`max 0.000065`) | `mean_abs_err = 0.000005` (`max 0.000072`) |

## Key Features

- **Two optimized native binaries from one repo:**
  - `make cuda` -> **`kyutai_turbo`** (`1.4 MB`, NVIDIA GPU + CUDA Graphs + warp-reduced BF16 GEMV + cuBLAS)
  - `make cpu` -> **`kyutai_turbo_cpu`** (`213 KB`, pure C++20 + OpenMP + AVX2/FMA on x86_64 & NEON on ARM64; runs on Linux, Intel macOS, and Apple Silicon with zero GPU and zero Python)
- **Zero runtime dependencies:** no Python, PyTorch, ONNX Runtime, or external JSON/HTTP libraries.
- **Direct `.safetensors` mmap loading:** reads Kyutai's native BF16 `model.safetensors` (`219 MB`) and pre-exported voice states (`*.safetensors` from `pocket-tts export-voice`) directly with no weight conversion.
- **Dynamic voice loading:** preloads all `*.safetensors` in a voices directory and discovers newly added voices on demand without restarting the server.
- **Clean audio output:** writes standard 44-byte RIFF/WAV headers (24 kHz 16-bit mono PCM) and applies built-in loudness normalization (`-18 dBFS` RMS target with `-1.5 dBFS` peak ceiling).
- **Per-request presentation controls:** supports `temperature` (`[0.0, 1.5]`, default `0.3`) for FlowLM expressiveness and `speed` (`[0.5, 2.0]`, default `1.0`) via a built-in pure-C++ 20 ms Hann-windowed WSOLA pitch-preserving time-stretch (bypassed at `1.0` for raw Mimi output).
- **Drop-in HTTP server:** exposes `GET /health`, `GET /voices`, `POST /tts` (`multipart/form-data` or JSON), and `POST /v1/audio/speech` (OpenAI-compatible JSON), with automatic JSON `\uXXXX` escape decoding and typographic Unicode punctuation normalization (em/en dashes, curly quotes, ellipses, emojis).

## Building

### Pure Rust CPU-only (zero external crates — Linux, macOS Intel/Apple Silicon, Windows)

```bash
make rust
# Binary at: rust/target/release/kyutai_turbo_rs (~581 KB stripped)
```

Head-to-head on ARM64 NEON (same model, voice, and prompt): `kyutai_turbo_rs` (`1.65x` RT, `409 MiB` RSS, `217 ms` load, `latent mean_abs_err = 0.000005` vs PyTorch) matches `kyutai_turbo_cpu` (`1.64x` RT, `441 MiB` RSS).

### CPU-only C++20 (Linux, Intel macOS, Apple Silicon — no CUDA needed)

Requires any C++20 compiler (`g++` or `clang++` with OpenMP):

```bash
make cpu
```

*(On macOS with Homebrew LLVM: `make cpu CXX=clang++ CXXFLAGS="-O3 -std=c++20 -mcpu=native -Xpreprocessor -fopenmp -lomp -pthread"`.)*

### NVIDIA GPU (CUDA + CUDA Graphs)

Requires CUDA Toolkit (`nvcc` + `libcublas`) and `g++`:

```bash
# RTX 30xx (Ampere)
make cuda ARCH=sm_86

# RTX 40xx (Ada Lovelace)
make cuda ARCH=sm_89

# H100 (Hopper)
make cuda ARCH=sm_90

# RTX 50xx / Blackwell
make cuda ARCH=sm_120

# NVIDIA DGX Spark (GB10)
make cuda ARCH=sm_121a

# Build both GPU and CPU binaries
make all ARCH=sm_86
```

## Model Weights & Voices

Kyutai-Turbo reads the official [Kyutai Pocket TTS](https://huggingface.co/kyutai/pocket-tts) weights directly:
- `model.safetensors` (`languages/english/model.safetensors`)
- `tokenizer.json` (`languages/english/tokenizer.json`)
- One or more voice state `.safetensors` files (either from Kyutai's built-in voice embeddings or exported from any clean 10–20s speech clip via `pocket-tts export-voice ref.wav my_voice.safetensors`).

*(Note: Kyutai's voice-cloning weights on Hugging Face require accepting the model terms at https://huggingface.co/kyutai/pocket-tts.)*

## Usage

Both `kyutai_turbo` (GPU) and `kyutai_turbo_cpu` (CPU) accept the **exact same CLI and HTTP API**:

### Single-shot CLI synthesis

```bash
./kyutai_turbo --synth \
  /path/to/model.safetensors \
  /path/to/tokenizer.json \
  /path/to/voice.safetensors \
  "Hello from Kyutai-Turbo." \
  out.wav
```

### Persistent HTTP Server

```bash
./kyutai_turbo --serve \
  /path/to/model.safetensors \
  /path/to/tokenizer.json \
  /path/to/voices_dir \
  0.0.0.0 8000 my_voice
```

*(Swap `./kyutai_turbo` for `./kyutai_turbo_cpu` for CPU-only serving.)*

Endpoints:

```bash
# Health check
curl -s http://localhost:8000/health

# List loaded named voices
curl -s http://localhost:8000/voices

# Synthesize via multipart/form-data (pocket-tts compatible)
curl -sf -X POST http://localhost:8000/tts \
  -F "text=Wait. That cannot be right." \
  -F "voice_url=my_voice" \
  -o out.wav

# Synthesize via OpenAI-compatible JSON (with optional temperature & speed)
curl -sf -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Hello world!","voice":"my_voice","temperature":0.7,"speed":1.0}' \
  -o out.wav
```

## Controlling Presentation & Expressiveness

Kyutai Pocket TTS uses a plain SentencePiece text tokenizer and does **not** support inline control tags (e.g., `[whisper]`, `[angry]`, or SSML — bracketed tags will be read literally). Instead, combine four levers for wide expressive range:

1. **`temperature` (`0.0 – 1.5`, default `0.3`):** Controls FlowLM sampling expressiveness (also accepted as `temp` in JSON or multipart form fields).
   - `0.3`: calm, steady, consistent delivery.
   - `0.6 – 0.7`: natural conversational warmth and inflection.
   - `0.85 – 0.95`: energetic, animated, expressive delivery (note: higher temperature also slightly quickens the model's natural pacing).
2. **`speed` (`0.5 – 2.0`, default `1.0`):** Pure-C++ 20 ms Hann-windowed WSOLA pitch-preserving time-stretch.
   - At `1.0`, WSOLA is bypassed completely for zero-artifact raw Mimi output.
   - Small nudges (`0.95 – 1.10`) work cleanly for pacing tweaks; larger shifts can introduce subtle time-stretch artifacts on sustained vowels.
3. **Punctuation & phrasing:** Pocket TTS responds well to sentence length, pauses (`...`, `,`), and question marks.
4. **Mood-specific exemplars:** Because the server hot-loads `*.safetensors` voices and switches voices per request with zero overhead, registering 2–3 exemplars of the same speaker in different emotional registers (e.g. `narrator`, `narrator_hushed`, `narrator_urgent`) gives dramatic shifts while preserving speaker identity.

## Architecture

| File | Role |
|---|---|
| `safetensors.hpp` | Zero-copy `mmap` `.safetensors` parser (BF16/F32/I64) |
| `tokenizer.hpp` | Zero-dependency Unigram Viterbi tokenizer for `tokenizer.json` |
| `kernels.cuh` | CUDA warp-reduced BF16 GEMV, cuBLAS GEMM, LayerNorm, RoPE, causal SDPA, AdaLN, streaming Conv1d / ConvTranspose1d |
| `engine.cuh` | GPU FlowLM + 1-step LSD FlowNet + Mimi decoder + CUDA Graph capture |
| `engine_cpu.hpp` | Pure C++20 CPU FlowLM + FlowNet + Mimi decoder with AVX2/FMA & NEON SIMD + OpenMP |
| `server.hpp` | Shared C++ POSIX HTTP server (`/health`, `/voices`, `/tts`, `/v1/audio/speech`) |
| `main.cu` / `main_cpu.cpp` | GPU and CPU C++ CLI/server entry points (`--synth`, `--serve`, `--parity`) |
| `rust/` | Zero-dependency pure-Rust crate (`safetensors.rs`, `tokenizer.rs`, `engine.rs`, `server.rs`, `main.rs`) |

## Credits & License

- Model architecture and weights by [Kyutai Labs](https://github.com/kyutai-labs/pocket-tts).
- This C++20/CUDA & CPU engine is released under the [MIT License](LICENSE).
