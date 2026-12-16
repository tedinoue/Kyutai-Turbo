# Kyutai-Turbo

A standalone, zero-Python **C++20 + CUDA** inference engine and HTTP server for **[Kyutai Pocket TTS](https://github.com/kyutai-labs/pocket-tts)** (109.5M parameters, zero-shot voice cloning).

Built for near-zero-latency local audio generation with **CUDA Graphs**, native BF16 `safetensors` memory-mapping, warp-reduced BF16 GEMV kernels, built-in loudness normalization, and a drop-in HTTP API — compiled into a single **~1.4 MB** binary.

## Benchmarks & Footprint

Measured on an **NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM, `sm_86`)** against the official Python `pocket-tts` CPU runtime on identical cloned voices and prompts:

| Metric | Python `pocket-tts` (CPU) | **Kyutai-Turbo (RTX 3060 + CUDA Graphs)** |
|---|---:|---:|
| **Binary / Runtime** | Python + PyTorch (~3 GB venv) | **`1.4 MB` single binary** (zero Python) |
| **GPU VRAM (total resident)** | `0 MiB` | **`485 MiB`** *(model + 4 voices + CUDA Graphs + workspace)* |
| **Host RAM (RSS)** | `860 – 1,966 MiB` | **`332 MiB`** |
| **Server cold start** | `~5.0 s` | **`1.26 s`** *(loads model + 4 voices + graph warmup)* |
| **5.12 s clip** | `1,726 ms` (`2.7x` RT) | **`188.7 ms`** (**`27.1x` RT**, `RTF 0.037`) |
| **6.32 s clip** | `2,259 ms` (`2.7x` RT) | **`225.6 ms`** (**`28.0x` RT**, `RTF 0.036`) |
| **8.72 s clip** | `3,234 ms` (`2.7x` RT) | **`313.1 ms`** (**`27.9x` RT**, `RTF 0.036`) |
| **Per-frame time (`80 ms` chunk)** | `~29 ms` | **`~2.9 ms`** |

Numerical parity verified layer-by-layer against PyTorch (`frame 0: latent max_abs_err = 0.000221`, `waveform max_abs_err = 0.000024`).

## Key Features

- **Zero runtime dependencies beyond CUDA & cuBLAS:** no Python, PyTorch, ONNX Runtime, or external JSON/HTTP libraries.
- **Direct `.safetensors` mmap loading:** reads Kyutai's native BF16 `model.safetensors` (`219 MB`) and pre-exported voice states (`*.safetensors` from `pocket-tts export-voice`) directly with no weight conversion.
- **CUDA Graphs decode loop:** captures the full per-frame FlowLM (6 layers) + 1-step LSD FlowNet (6 ResBlocks) + Mimi decoder (upsample + 2-layer causal transformer + SEANetDecoder) into two alternating CUDA Graphs (`1` graph launch per `80 ms` audio frame).
- **Dynamic voice loading:** preloads all `*.safetensors` in a voices directory into GPU memory and discovers newly added voices on demand without restarting the server.
- **Clean audio output:** writes standard 44-byte RIFF/WAV headers (24 kHz 16-bit mono PCM) and applies built-in loudness normalization (`-18 dBFS` RMS target with `-1.5 dBFS` peak ceiling).
- **Drop-in HTTP server:** exposes `GET /health`, `GET /voices`, `POST /tts` (`multipart/form-data` or JSON), and `POST /v1/audio/speech` (OpenAI-compatible JSON).

## Building

Requires CUDA Toolkit (`nvcc` + `libcublas`) and a C++20 compiler (`g++`).

```bash
# RTX 30xx (Ampere)
make ARCH=sm_86

# RTX 40xx (Ada Lovelace)
make ARCH=sm_89

# H100 (Hopper)
make ARCH=sm_90

# RTX 50xx / Blackwell
make ARCH=sm_120

# NVIDIA DGX Spark (GB10)
make ARCH=sm_121a
```

## Model Weights & Voices

Kyutai-Turbo reads the official [Kyutai Pocket TTS](https://huggingface.co/kyutai/pocket-tts) weights directly:
- `model.safetensors` (`languages/english/model.safetensors`)
- `tokenizer.json` (`languages/english/tokenizer.json`)
- One or more voice state `.safetensors` files (either from Kyutai's built-in voice embeddings or exported from any clean 10–20s speech clip via `pocket-tts export-voice ref.wav my_voice.safetensors`).

*(Note: Kyutai's voice-cloning weights on Hugging Face require accepting the model terms at https://huggingface.co/kyutai/pocket-tts.)*

## Usage

### Single-shot CLI synthesis

```bash
./kyutai_turbo --synth \
  /path/to/model.safetensors \
  /path/to/tokenizer.json \
  /path/to/voice.safetensors \
  "Hello from Kyutai-Turbo running on CUDA Graphs." \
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
| `kernels.cuh` | Warp-reduced BF16 GEMV, cuBLAS GEMM, LayerNorm, interleaved RoPE, causal SDPA, AdaLN, streaming Conv1d / ConvTranspose1d |
| `engine.cuh` | FlowLM + 1-step LSD FlowNet + Mimi decoder + CUDA Graph capture |
| `server.hpp` | POSIX HTTP server (`/health`, `/voices`, `/tts`, `/v1/audio/speech`) |
| `main.cu` | CLI entry point (`--synth`, `--serve`, `--parity`) |

## Credits & License

- Model architecture and weights by [Kyutai Labs](https://github.com/kyutai-labs/pocket-tts).
- This C++20/CUDA engine is released under the [MIT License](LICENSE).
