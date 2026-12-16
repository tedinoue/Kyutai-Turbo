# Kyutai-Turbo

Standalone, zero-Python **C++20** (**CUDA + CUDA Graphs** and **CPU SIMD + OpenMP**) and **zero-dependency Rust** (**CPU SIMD + lock-free thread pool**) inference engines and HTTP servers for **[Kyutai Pocket TTS](https://github.com/kyutai-labs/pocket-tts)** (109.5M parameters, zero-shot voice cloning).

Built for near-zero-latency local audio generation with native BF16 `safetensors` loading, built-in loudness normalization, and a drop-in HTTP API — pick whichever binary fits your machine:
- **`kyutai_turbo`** (`1.4 MB`, C++20/CUDA + CUDA Graphs) — **27–28x real-time**, `485 MiB` VRAM
- **`kyutai_turbo_cpu`** (`213 KB`, C++20 + AVX2/NEON + OpenMP) — **4.0x real-time** on x86 laptop CPU, `442 MiB` RAM
- **`kyutai_turbo_rs`** (`581 KB`, pure Rust stdlib + AVX2/NEON, **zero external crates**) — matches C++20 speed (`1.65x` vs `1.64x` RT head-to-head on ARM64 NEON), `409 MiB` RAM, memory-safe HTTP/safetensors parser, builds everywhere with `cargo build --release`

## Benchmarks & Footprint

Measured on a laptop (**Intel/x86_64 CPU + NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB VRAM, `sm_86`**) against the official Python `pocket-tts` CPU runtime on identical cloned voices and prompts:

| Metric | Python `pocket-tts` (CPU) | **`kyutai_turbo_cpu` (C++20 AVX2 + OpenMP)** | **`kyutai_turbo` (RTX 3060 + CUDA Graphs)** |
|---|---:|---:|---:|
| **Binary / Runtime** | Python + PyTorch (~3 GB venv) | **`213 KB` single binary** (zero Python/GPU) | **`1.4 MB` single binary** (zero Python) |
| **GPU VRAM (total resident)** | `0 MiB` | **`0 MiB`** | **`485 MiB`** *(model + 4 voices + graphs)* |
| **Host RAM (RSS)** | `860 – 1,966 MiB` | **`442 MiB`** | **`332 MiB`** |
| **Cold load (model + voice)** | `~5,000 ms` | **`152 – 168 ms`** | **`230 ms`** *(server ready w/ 4 voices: `1.26 s`)* |
| **5.12 s clip** | `1,726 ms` (`2.7x` RT) | **`1,291 ms`** (**`4.0x` RT**, `RTF 0.25`) | **`188.7 ms`** (**`27.1x` RT**, `RTF 0.037`) |
| **6.32 s clip** | `2,259 ms` (`2.7x` RT) | **`1,559 ms`** (**`4.1x` RT**, `RTF 0.25`) | **`225.6 ms`** (**`28.0x` RT**, `RTF 0.036`) |
| **8.72 s clip** | `3,234 ms` (`2.7x` RT) | **`2,192 ms`** (**`4.0x` RT**, `RTF 0.25`) | **`313.1 ms`** (**`27.9x` RT**, `RTF 0.036`) |
| **Per-frame time (`80 ms` chunk)** | `~29 ms` | **`~20 ms`** | **`~2.9 ms`** |

Numerical parity verified layer-by-layer against PyTorch (`kyutai_turbo_cpu`: `latent mean_abs_err = 0.000004`, `max_abs_err = 0.000065`; `kyutai_turbo` CUDA: `frame 0 latent max_abs_err = 0.000221`, `waveform max_abs_err = 0.000024`).

## Key Features

- **Two optimized native binaries from one repo:**
  - `make cuda` -> **`kyutai_turbo`** (`1.4 MB`, NVIDIA GPU + CUDA Graphs + warp-reduced BF16 GEMV + cuBLAS)
  - `make cpu` -> **`kyutai_turbo_cpu`** (`213 KB`, pure C++20 + OpenMP + AVX2/FMA on x86_64 & NEON on ARM64; runs on Linux, Intel macOS, and Apple Silicon with zero GPU and zero Python)
- **Zero runtime dependencies:** no Python, PyTorch, ONNX Runtime, or external JSON/HTTP libraries.
- **Direct `.safetensors` mmap loading:** reads Kyutai's native BF16 `model.safetensors` (`219 MB`) and pre-exported voice states (`*.safetensors` from `pocket-tts export-voice`) directly with no weight conversion.
- **Dynamic voice loading:** preloads all `*.safetensors` in a voices directory and discovers newly added voices on demand without restarting the server.
- **Clean audio output:** writes standard 44-byte RIFF/WAV headers (24 kHz 16-bit mono PCM) and applies built-in loudness normalization (`-18 dBFS` RMS target with `-1.5 dBFS` peak ceiling).
- **Drop-in HTTP server:** exposes `GET /health`, `GET /voices`, `POST /tts` (`multipart/form-data` or JSON), and `POST /v1/audio/speech` (OpenAI-compatible JSON).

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

# Synthesize via OpenAI-compatible JSON
curl -sf -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Hello world.","voice":"my_voice"}' \
  -o out.wav
```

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
