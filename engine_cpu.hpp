#pragma once
#include "safetensors.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ptts {

// ============================================================================
// Fast SIMD BF16 -> FP32 dot product & helpers
// ============================================================================
static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static inline float dot_bf16_f32(const uint16_t* __restrict__ w, const float* __restrict__ x, int K) {
    int i = 0;
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 15 < K; i += 16) {
        __m128i w0_16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
        __m128i w1_16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 8));
        __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w0_16), 16));
        __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w1_16), 16));
        __m256 x0 = _mm256_loadu_ps(x + i);
        __m256 x1 = _mm256_loadu_ps(x + i + 8);
        acc0 = _mm256_fmadd_ps(w0, x0, acc0);
        acc1 = _mm256_fmadd_ps(w1, x1, acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 7 < K; i += 8) {
        __m128i w0_16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
        __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w0_16), 16));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), acc0);
    }
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float acc = _mm_cvtss_f32(s);
#elif defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 7 < K; i += 8) {
        uint16x4_t w0_16 = vld1_u16(w + i);
        uint16x4_t w1_16 = vld1_u16(w + i + 4);
        float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(w0_16, 16));
        float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(w1_16, 16));
        acc0 = vfmaq_f32(acc0, w0, vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, w1, vld1q_f32(x + i + 4));
    }
    float acc = vaddvq_f32(vaddq_f32(acc0, acc1));
#else
    float acc = 0.0f;
#endif
    for (; i < K; ++i) acc += bf16_to_f32(w[i]) * x[i];
    return acc;
}

static inline void linear_bf16_cpu(
    const float* x, const uint16_t* W, const float* bias,
    float* y, int T, int N, int K
) {
    if (T == 1) {
        #pragma omp parallel for schedule(static) if(N >= 64)
        for (int n = 0; n < N; ++n) {
            float v = dot_bf16_f32(W + static_cast<size_t>(n) * K, x, K);
            if (bias) v += bias[n];
            y[n] = v;
        }
    } else {
        #pragma omp parallel for schedule(static) collapse(2) if(T * N >= 128)
        for (int t = 0; t < T; ++t) {
            for (int n = 0; n < N; ++n) {
                float v = dot_bf16_f32(W + static_cast<size_t>(n) * K, x + static_cast<size_t>(t) * K, K);
                if (bias) v += bias[n];
                y[static_cast<size_t>(t) * N + n] = v;
            }
        }
    }
}

static inline void layernorm_cpu(
    const float* x, const float* w, const float* b,
    float* y, int T, int D, float eps
) {
    for (int t = 0; t < T; ++t) {
        const float* xr = x + static_cast<size_t>(t) * D;
        float* yr = y + static_cast<size_t>(t) * D;
        double mean = 0.0;
        for (int i = 0; i < D; ++i) mean += xr[i];
        mean /= D;
        double var = 0.0;
        for (int i = 0; i < D; ++i) { double d = xr[i] - mean; var += d * d; }
        float inv = 1.0f / std::sqrt(static_cast<float>(var / D) + eps);
        for (int i = 0; i < D; ++i) {
            float v = (xr[i] - static_cast<float>(mean)) * inv;
            if (w) v *= w[i];
            if (b) v += b[i];
            yr[i] = v;
        }
    }
}

struct TransformerLayerCPU {
    std::vector<float> norm1_w, norm1_b, norm2_w, norm2_b, ls1, ls2;
    std::vector<uint16_t> in_proj_w, out_proj_w, linear1_w, linear2_w;
};

struct ResBlockCPU {
    std::vector<float> in_ln_w, in_ln_b, mlp0_b, mlp2_b, adaln_b;
    std::vector<uint16_t> mlp0_w, mlp2_w, adaln_w;
};

struct Conv1dCPU {
    std::vector<float> w, b; // [C_out, C_in, K] FP32 (tiny ~4M params total!)
    int C_in = 0, C_out = 0, K = 0;
};

struct ConvTr1dCPU {
    std::vector<float> w, b; // [C_in, C_out/groups, K] FP32
    int C_in = 0, C_out = 0, K = 0, S = 0, groups = 1;
};

struct VoicePromptCPU {
    int prompt_len = 0;
    std::vector<float> k[6];
    std::vector<float> v[6];
};

class PocketTTSCPUEngine {
public:
    static constexpr int FLM_LAYERS = 6;
    static constexpr int FLM_DIM = 1024;
    static constexpr int FLM_HEADS = 16;
    static constexpr int FLM_HEAD_DIM = 64;
    static constexpr int FLM_FFN = 4096;
    static constexpr int FLM_LDIM = 32;
    static constexpr int FLM_MAX_SEQ = 1024;

    static constexpr int FLOW_DIM = 512;
    static constexpr int FLOW_DEPTH = 6;

    static constexpr int MIMI_LAYERS = 2;
    static constexpr int MIMI_DIM = 512;
    static constexpr int MIMI_HEADS = 8;
    static constexpr int MIMI_HEAD_DIM = 64;
    static constexpr int MIMI_FFN = 2048;
    static constexpr int MIMI_CONTEXT = 250;
    static constexpr int MIMI_MAX_SEQ = 256;
    static constexpr int SAMPLE_RATE = 24000;
    static constexpr int SAMPLES_PER_FRAME = 1920;

    void load(const std::string& model_path, const std::string& tok_path) {
        tok_.load(tok_path);
        SafeTensors st;
        st.open(model_path);

        auto load_bf16 = [&](const std::string& name) -> std::vector<uint16_t> {
            const auto& m = st.meta(name);
            if (m.dtype == DType::BF16) {
                std::vector<uint16_t> out(m.numel());
                std::memcpy(out.data(), st.raw_ptr(name), m.nbytes);
                return out;
            }
            auto f = st.read_f32(name);
            std::vector<uint16_t> out(f.size());
            for (size_t i = 0; i < f.size(); ++i) out[i] = f32_to_bf16(f[i]);
            return out;
        };
        auto load_f32 = [&](const std::string& name) { return st.read_f32(name); };

        cond_embed_table_ = load_bf16("flow_lm.conditioner.embed.weight");
        bos_emb_ = load_f32("flow_lm.bos_emb");
        input_linear_w_ = load_bf16("flow_lm.input_linear.weight");
        out_norm_w_ = load_f32("flow_lm.out_norm.weight");
        out_norm_b_ = load_f32("flow_lm.out_norm.bias");
        out_eos_w_ = load_bf16("flow_lm.out_eos.weight");
        out_eos_b_ = load_f32("flow_lm.out_eos.bias");
        emb_std_ = load_f32("flow_lm.emb_std");
        emb_mean_ = load_f32("flow_lm.emb_mean");

        for (int l = 0; l < FLM_LAYERS; ++l) {
            std::string p = "flow_lm.transformer.layers." + std::to_string(l) + ".";
            flm_layers_[l].norm1_w = load_f32(p + "norm1.weight");
            flm_layers_[l].norm1_b = load_f32(p + "norm1.bias");
            flm_layers_[l].in_proj_w = load_bf16(p + "self_attn.in_proj.weight");
            flm_layers_[l].out_proj_w = load_bf16(p + "self_attn.out_proj.weight");
            flm_layers_[l].norm2_w = load_f32(p + "norm2.weight");
            flm_layers_[l].norm2_b = load_f32(p + "norm2.bias");
            flm_layers_[l].linear1_w = load_bf16(p + "linear1.weight");
            flm_layers_[l].linear2_w = load_bf16(p + "linear2.weight");
        }

        flow_cond_w_ = load_bf16("flow_lm.flow_net.cond_embed.weight");
        flow_cond_b_ = load_f32("flow_lm.flow_net.cond_embed.bias");
        flow_in_w_ = load_bf16("flow_lm.flow_net.input_proj.weight");
        flow_in_b_ = load_f32("flow_lm.flow_net.input_proj.bias");
        for (int b = 0; b < FLOW_DEPTH; ++b) {
            std::string p = "flow_lm.flow_net.res_blocks." + std::to_string(b) + ".";
            res_blocks_[b].in_ln_w = load_f32(p + "in_ln.weight");
            res_blocks_[b].in_ln_b = load_f32(p + "in_ln.bias");
            res_blocks_[b].mlp0_w = load_bf16(p + "mlp.0.weight");
            res_blocks_[b].mlp0_b = load_f32(p + "mlp.0.bias");
            res_blocks_[b].mlp2_w = load_bf16(p + "mlp.2.weight");
            res_blocks_[b].mlp2_b = load_f32(p + "mlp.2.bias");
            res_blocks_[b].adaln_w = load_bf16(p + "adaLN_modulation.1.weight");
            res_blocks_[b].adaln_b = load_f32(p + "adaLN_modulation.1.bias");
        }
        flow_final_adaln_w_ = load_bf16("flow_lm.flow_net.final_layer.adaLN_modulation.1.weight");
        flow_final_adaln_b_ = load_f32("flow_lm.flow_net.final_layer.adaLN_modulation.1.bias");
        flow_final_lin_w_ = load_bf16("flow_lm.flow_net.final_layer.linear.weight");
        flow_final_lin_b_ = load_f32("flow_lm.flow_net.final_layer.linear.bias");
        precompute_time_embed_01(st);

        mimi_qproj_w_ = load_bf16("mimi.quantizer.output_proj.weight");
        mimi_upsample_.w = load_f32("mimi.upsample.convtr.convtr.weight");
        mimi_upsample_.C_in = 512; mimi_upsample_.C_out = 512;
        mimi_upsample_.K = 32; mimi_upsample_.S = 16; mimi_upsample_.groups = 512;

        for (int l = 0; l < MIMI_LAYERS; ++l) {
            std::string p = "mimi.decoder_transformer.transformer.layers." + std::to_string(l) + ".";
            mimi_layers_[l].norm1_w = load_f32(p + "norm1.weight");
            mimi_layers_[l].norm1_b = load_f32(p + "norm1.bias");
            mimi_layers_[l].in_proj_w = load_bf16(p + "self_attn.in_proj.weight");
            mimi_layers_[l].out_proj_w = load_bf16(p + "self_attn.out_proj.weight");
            mimi_layers_[l].norm2_w = load_f32(p + "norm2.weight");
            mimi_layers_[l].norm2_b = load_f32(p + "norm2.bias");
            mimi_layers_[l].linear1_w = load_bf16(p + "linear1.weight");
            mimi_layers_[l].linear2_w = load_bf16(p + "linear2.weight");
            mimi_layers_[l].ls1 = load_f32(p + "layer_scale_1.scale");
            mimi_layers_[l].ls2 = load_f32(p + "layer_scale_2.scale");
        }

        auto load_conv = [&](const std::string& p, int ci, int co, int k) {
            Conv1dCPU c; c.C_in = ci; c.C_out = co; c.K = k;
            c.w = load_f32(p + ".conv.weight");
            c.b = load_f32(p + ".conv.bias");
            return c;
        };
        auto load_convtr = [&](const std::string& p, int ci, int co, int k, int s) {
            ConvTr1dCPU c; c.C_in = ci; c.C_out = co; c.K = k; c.S = s; c.groups = 1;
            c.w = load_f32(p + ".convtr.weight");
            c.b = load_f32(p + ".convtr.bias");
            return c;
        };
        dec_c0_ = load_conv("mimi.decoder.model.0", 512, 512, 7);
        dec_up0_ = load_convtr("mimi.decoder.model.2", 512, 256, 12, 6);
        dec_r0a_ = load_conv("mimi.decoder.model.3.block.1", 256, 128, 3);
        dec_r0b_ = load_conv("mimi.decoder.model.3.block.3", 128, 256, 1);
        dec_up1_ = load_convtr("mimi.decoder.model.5", 256, 128, 10, 5);
        dec_r1a_ = load_conv("mimi.decoder.model.6.block.1", 128, 64, 3);
        dec_r1b_ = load_conv("mimi.decoder.model.6.block.3", 64, 128, 1);
        dec_up2_ = load_convtr("mimi.decoder.model.8", 128, 64, 8, 4);
        dec_r2a_ = load_conv("mimi.decoder.model.9.block.1", 64, 32, 3);
        dec_r2b_ = load_conv("mimi.decoder.model.9.block.3", 32, 64, 1);
        dec_out_ = load_conv("mimi.decoder.model.11", 64, 1, 3);

        // Precompute RoPE frequencies (D=64 -> 32 pairs)
        for (int p = 0; p < 32; ++p) {
            rope_freqs_[p] = std::exp(static_cast<float>(p) * (-std::log(10000.0f) * 2.0f / 64.0f));
        }

        // Allocate workspace
        for (int l = 0; l < FLM_LAYERS; ++l) {
            flm_k_[l].resize(static_cast<size_t>(FLM_MAX_SEQ) * FLM_HEADS * FLM_HEAD_DIM);
            flm_v_[l].resize(static_cast<size_t>(FLM_MAX_SEQ) * FLM_HEADS * FLM_HEAD_DIM);
        }
        for (int l = 0; l < MIMI_LAYERS; ++l) {
            mimi_k_[l].resize(static_cast<size_t>(MIMI_MAX_SEQ) * MIMI_HEADS * MIMI_HEAD_DIM);
            mimi_v_[l].resize(static_cast<size_t>(MIMI_MAX_SEQ) * MIMI_HEADS * MIMI_HEAD_DIM);
        }
    }

    void load_voice(const std::string& name, const std::string& path) {
        SafeTensors vst;
        vst.open(path);
        VoicePromptCPU vp;
        vp.prompt_len = static_cast<int>(vst.read_i64_scalar("transformer.layers.0.self_attn/offset"));
        for (int l = 0; l < FLM_LAYERS; ++l) {
            std::string key = "transformer.layers." + std::to_string(l) + ".self_attn/cache";
            auto data = vst.read_f32(key);
            size_t half = data.size() / 2;
            vp.k[l].assign(data.begin(), data.begin() + half);
            vp.v[l].assign(data.begin() + half, data.end());
        }
        voices_[name] = std::move(vp);
    }

    std::vector<std::string> list_voices() const {
        std::vector<std::string> out;
        for (const auto& kv : voices_) out.push_back(kv.first);
        std::sort(out.begin(), out.end());
        return out;
    }
    bool has_voice(const std::string& name) const { return voices_.count(name) > 0; }

    void run_parity(
        const std::string& voice_name,
        const std::vector<int32_t>& tokens,
        const std::vector<float>& noises,
        int n_steps,
        std::vector<float>& out_latents,
        std::vector<float>& out_wav
    ) {
        reset_states(voice_name);
        prefill_text(tokens);
        out_latents.resize(n_steps * FLM_LDIM);
        out_wav.resize(n_steps * SAMPLES_PER_FRAME);

        std::vector<float> cur_lat = bos_emb_;
        for (int step = 0; step < n_steps; ++step) {
            float eos_logit = 0.0f;
            step_flow_lm(cur_lat.data(), noises.data() + step * FLM_LDIM, cur_lat.data(), &eos_logit);
            std::memcpy(out_latents.data() + step * FLM_LDIM, cur_lat.data(), FLM_LDIM * sizeof(float));
            step_mimi_decode(cur_lat.data(), out_wav.data() + step * SAMPLES_PER_FRAME);
        }
    }

    std::vector<float> synthesize(
        const std::string& voice_name,
        const std::string& text,
        float temp = 0.3f,
        float eos_threshold = -4.0f,
        int max_frames = 350,
        bool normalize_loudness = true,
        uint64_t seed = 0
    ) {
        auto tokens = tok_.encode(text);
        if (tokens.empty()) return {};
        reset_states(voice_name);
        prefill_text(tokens);

        std::mt19937_64 rng(seed ? seed : std::random_device{}());
        std::normal_distribution<float> dist(0.0f, std::sqrt(temp));
        std::vector<float> noise(FLM_LDIM), cur_lat = bos_emb_;

        int frames_after_eos = (tokens.size() <= 12) ? 3 : 2;
        int eos_step = -1;
        std::vector<float> wav;
        wav.reserve(100 * SAMPLES_PER_FRAME);
        std::vector<float> pcm(SAMPLES_PER_FRAME);

        for (int step = 0; step < max_frames; ++step) {
            for (int i = 0; i < FLM_LDIM; ++i) noise[i] = dist(rng);
            float eos_logit = 0.0f;
            step_flow_lm(cur_lat.data(), noise.data(), cur_lat.data(), &eos_logit);
            if (eos_logit > eos_threshold && eos_step < 0 && step >= 2) eos_step = step;
            if (eos_step >= 0 && step >= eos_step + frames_after_eos) break;
            step_mimi_decode(cur_lat.data(), pcm.data());
            wav.insert(wav.end(), pcm.begin(), pcm.end());
        }

        if (normalize_loudness && !wav.empty()) {
            double sq = 0.0;
            float peak = 0.0f;
            for (float s : wav) { sq += double(s) * double(s); peak = std::max(peak, std::fabs(s)); }
            double rms = std::sqrt(sq / wav.size());
            if (rms > 1e-6) {
                double target_rms = std::pow(10.0, -18.0 / 20.0);
                double gain = target_rms / rms;
                if (peak * gain > 0.841) gain = 0.841 / peak;
                float g = static_cast<float>(gain);
                for (float& s : wav) s *= g;
            }
        }
        return wav;
    }

private:
    UnigramTokenizer tok_;
    std::unordered_map<std::string, VoicePromptCPU> voices_;
    float rope_freqs_[32] = {};

    std::vector<uint16_t> cond_embed_table_, input_linear_w_, out_eos_w_;
    std::vector<float> bos_emb_, out_norm_w_, out_norm_b_, out_eos_b_, emb_std_, emb_mean_;
    TransformerLayerCPU flm_layers_[FLM_LAYERS];

    std::vector<uint16_t> flow_cond_w_, flow_in_w_, flow_final_adaln_w_, flow_final_lin_w_;
    std::vector<float> flow_cond_b_, flow_in_b_, flow_final_adaln_b_, flow_final_lin_b_, time_emb_01_;
    ResBlockCPU res_blocks_[FLOW_DEPTH];

    std::vector<uint16_t> mimi_qproj_w_;
    ConvTr1dCPU mimi_upsample_;
    TransformerLayerCPU mimi_layers_[MIMI_LAYERS];
    Conv1dCPU dec_c0_, dec_r0a_, dec_r0b_, dec_r1a_, dec_r1b_, dec_r2a_, dec_r2b_, dec_out_;
    ConvTr1dCPU dec_up0_, dec_up1_, dec_up2_;

    int flm_offset_ = 0, mimi_offset_ = 0;
    std::vector<float> flm_k_[FLM_LAYERS], flm_v_[FLM_LAYERS];
    std::vector<float> mimi_k_[MIMI_LAYERS], mimi_v_[MIMI_LAYERS];

    std::vector<float> st_upsample_p_, st_c0_prev_, st_up0_p_, st_r0a_prev_, st_up1_p_, st_r1a_prev_, st_up2_p_, st_r2a_prev_, st_out_prev_;

    void precompute_time_embed_01(const SafeTensors& st) {
        auto run_te = [&](int idx, float t_val) {
            std::string p = "flow_lm.flow_net.time_embed." + std::to_string(idx) + ".";
            auto freqs = st.read_f32(p + "freqs");
            auto w0 = st.read_f32(p + "mlp.0.weight");
            auto b0 = st.read_f32(p + "mlp.0.bias");
            auto w2 = st.read_f32(p + "mlp.2.weight");
            auto b2 = st.read_f32(p + "mlp.2.bias");
            auto alpha = st.read_f32(p + "mlp.3.alpha");
            std::vector<float> emb(256), h1(512), h2(512);
            for (int i = 0; i < 128; ++i) { emb[i] = std::cos(t_val * freqs[i]); emb[128 + i] = std::sin(t_val * freqs[i]); }
            for (int r = 0; r < 512; ++r) {
                float acc = b0[r];
                for (int c = 0; c < 256; ++c) acc += w0[r * 256 + c] * emb[c];
                h1[r] = acc / (1.0f + std::exp(-acc));
            }
            double mean = 0.0;
            for (int r = 0; r < 512; ++r) {
                float acc = b2[r];
                for (int c = 0; c < 512; ++c) acc += w2[r * 512 + c] * h1[c];
                h2[r] = acc; mean += acc;
            }
            mean /= 512.0;
            double var = 0.0;
            for (int r = 0; r < 512; ++r) { double d = h2[r] - mean; var += d * d; }
            float inv = 1.0f / std::sqrt(static_cast<float>(var / 511.0) + 1e-5f);
            for (int r = 0; r < 512; ++r) h2[r] = h2[r] * inv * alpha[r];
            return h2;
        };
        auto e0 = run_te(0, 0.0f), e1 = run_te(1, 1.0f);
        time_emb_01_.resize(512);
        for (int i = 0; i < 512; ++i) time_emb_01_[i] = 0.5f * (e0[i] + e1[i]);
    }

    void reset_states(const std::string& voice_name) {
        auto it = voices_.find(voice_name);
        if (it == voices_.end()) throw std::runtime_error("Unknown voice: " + voice_name);
        const auto& vp = it->second;
        flm_offset_ = vp.prompt_len;
        for (int l = 0; l < FLM_LAYERS; ++l) {
            std::memcpy(flm_k_[l].data(), vp.k[l].data(), vp.k[l].size() * sizeof(float));
            std::memcpy(flm_v_[l].data(), vp.v[l].data(), vp.v[l].size() * sizeof(float));
        }
        mimi_offset_ = 0;
        st_upsample_p_.assign(512 * 16, 0.0f);
        st_c0_prev_.assign(512 * 6, 0.0f);
        st_up0_p_.assign(256 * 6, 0.0f);
        st_r0a_prev_.assign(256 * 2, 0.0f);
        st_up1_p_.assign(128 * 5, 0.0f);
        st_r1a_prev_.assign(128 * 2, 0.0f);
        st_up2_p_.assign(64 * 4, 0.0f);
        st_r2a_prev_.assign(64 * 2, 0.0f);
        st_out_prev_.assign(64 * 2, 0.0f);
    }

    void run_transformer(
        const TransformerLayerCPU* layers, int n_layers,
        std::vector<float>* k_cache, std::vector<float>* v_cache,
        float* x, int T, int D, int H, int FFN,
        int offset, int max_seq, int context
    ) {
        std::vector<float> ln(T * D), qkv(T * 3 * D), q(T * D), attn(T * D), ffn(T * FFN), upd(T * D);
        constexpr int HD = 64;
        for (int l = 0; l < n_layers; ++l) {
            layernorm_cpu(x, layers[l].norm1_w.data(), layers[l].norm1_b.data(), ln.data(), T, D, 1e-5f);
            linear_bf16_cpu(ln.data(), layers[l].in_proj_w.data(), nullptr, qkv.data(), T, 3 * D, D);

            // RoPE + KV write
            for (int t = 0; t < T; ++t) {
                const float* row = qkv.data() + t * 3 * D;
                int pos = (offset + t) % max_seq;
                for (int h = 0; h < H; ++h) {
                    const float* qr = row + h * HD;
                    const float* kr = row + D + h * HD;
                    const float* vr = row + 2 * D + h * HD;
                    float* qo = q.data() + (t * H + h) * HD;
                    float* kc = k_cache[l].data() + (pos * H + h) * HD;
                    float* vc = v_cache[l].data() + (pos * H + h) * HD;
                    for (int p = 0; p < 32; ++p) {
                        float ang = static_cast<float>(offset + t) * rope_freqs_[p];
                        float c = std::cos(ang), s = std::sin(ang);
                        int d0 = 2 * p, d1 = d0 + 1;
                        qo[d0] = qr[d0] * c - qr[d1] * s;
                        qo[d1] = qr[d0] * s + qr[d1] * c;
                        kc[d0] = kr[d0] * c - kr[d1] * s;
                        kc[d1] = kr[d0] * s + kr[d1] * c;
                        vc[d0] = vr[d0];
                        vc[d1] = vr[d1];
                    }
                }
            }

            // Causal SDPA (parallel over t * H)
            #pragma omp parallel for schedule(static) collapse(2)
            for (int t = 0; t < T; ++t) {
                for (int h = 0; h < H; ++h) {
                    const float* qv = q.data() + (t * H + h) * HD;
                    float* out = attn.data() + (t * H + h) * HD;
                    int q_pos = offset + t;
                    int k_start = (context > 0 && q_pos - context + 1 > 0) ? (q_pos - context + 1) : 0;
                    int len = q_pos - k_start + 1;
                    float scores[1024];
                    float max_s = -1e30f;
                    for (int i = 0; i < len; ++i) {
                        int slot = (k_start + i) % max_seq;
                        const float* kv = k_cache[l].data() + (slot * H + h) * HD;
                        float dot = 0.0f;
                        for (int d = 0; d < HD; ++d) dot += qv[d] * kv[d];
                        float sc = dot * 0.125f;
                        scores[i] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    float sum_e = 0.0f;
                    for (int i = 0; i < len; ++i) { scores[i] = std::exp(scores[i] - max_s); sum_e += scores[i]; }
                    float inv_e = 1.0f / sum_e;
                    std::memset(out, 0, HD * sizeof(float));
                    for (int i = 0; i < len; ++i) {
                        float w = scores[i] * inv_e;
                        int slot = (k_start + i) % max_seq;
                        const float* vv = v_cache[l].data() + (slot * H + h) * HD;
                        for (int d = 0; d < HD; ++d) out[d] += w * vv[d];
                    }
                }
            }

            linear_bf16_cpu(attn.data(), layers[l].out_proj_w.data(), nullptr, upd.data(), T, D, D);
            const float* ls1 = layers[l].ls1.empty() ? nullptr : layers[l].ls1.data();
            for (int i = 0; i < T * D; ++i) x[i] += (ls1 ? ls1[i % D] : 1.0f) * upd[i];

            layernorm_cpu(x, layers[l].norm2_w.data(), layers[l].norm2_b.data(), ln.data(), T, D, 1e-5f);
            linear_bf16_cpu(ln.data(), layers[l].linear1_w.data(), nullptr, ffn.data(), T, FFN, D);
            for (int i = 0; i < T * FFN; ++i) {
                float v = ffn[i];
                ffn[i] = 0.5f * v * (1.0f + std::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
            }
            linear_bf16_cpu(ffn.data(), layers[l].linear2_w.data(), nullptr, upd.data(), T, D, FFN);
            const float* ls2 = layers[l].ls2.empty() ? nullptr : layers[l].ls2.data();
            for (int i = 0; i < T * D; ++i) x[i] += (ls2 ? ls2[i % D] : 1.0f) * upd[i];
        }
    }

    void prefill_text(const std::vector<int32_t>& tokens) {
        int T = static_cast<int>(tokens.size());
        std::vector<float> x(T * FLM_DIM);
        for (int t = 0; t < T; ++t) {
            const uint16_t* row = cond_embed_table_.data() + static_cast<size_t>(tokens[t]) * FLM_DIM;
            for (int d = 0; d < FLM_DIM; ++d) x[t * FLM_DIM + d] = bf16_to_f32(row[d]);
        }
        run_transformer(flm_layers_, FLM_LAYERS, flm_k_, flm_v_, x.data(), T, FLM_DIM, FLM_HEADS, FLM_FFN, flm_offset_, FLM_MAX_SEQ, 0);
        flm_offset_ += T;
    }

    void step_flow_lm(const float* in_lat, const float* noise, float* out_lat, float* eos_logit) {
        float x[FLM_DIM], ln[FLM_DIM];
        linear_bf16_cpu(in_lat, input_linear_w_.data(), nullptr, x, 1, FLM_DIM, FLM_LDIM);
        run_transformer(flm_layers_, FLM_LAYERS, flm_k_, flm_v_, x, 1, FLM_DIM, FLM_HEADS, FLM_FFN, flm_offset_, FLM_MAX_SEQ, 0);
        flm_offset_ += 1;

        layernorm_cpu(x, out_norm_w_.data(), out_norm_b_.data(), ln, 1, FLM_DIM, 1e-5f);
        if (eos_logit) {
            linear_bf16_cpu(ln, out_eos_w_.data(), out_eos_b_.data(), eos_logit, 1, 1, FLM_DIM);
        }

        float fx[FLOW_DIM], fy[FLOW_DIM], fys[FLOW_DIM], mod[3 * FLOW_DIM], fln[FLOW_DIM], fh[FLOW_DIM], fh2[FLOW_DIM];
        linear_bf16_cpu(noise, flow_in_w_.data(), flow_in_b_.data(), fx, 1, FLOW_DIM, FLM_LDIM);
        linear_bf16_cpu(ln, flow_cond_w_.data(), flow_cond_b_.data(), fy, 1, FLOW_DIM, FLM_DIM);
        for (int i = 0; i < FLOW_DIM; ++i) {
            float v = fy[i] + time_emb_01_[i];
            fys[i] = v / (1.0f + std::exp(-v));
        }

        for (int b = 0; b < FLOW_DEPTH; ++b) {
            linear_bf16_cpu(fys, res_blocks_[b].adaln_w.data(), res_blocks_[b].adaln_b.data(), mod, 1, 3 * FLOW_DIM, FLOW_DIM);
            layernorm_cpu(fx, res_blocks_[b].in_ln_w.data(), res_blocks_[b].in_ln_b.data(), fln, 1, FLOW_DIM, 1e-6f);
            for (int i = 0; i < FLOW_DIM; ++i) fh[i] = fln[i] * (1.0f + mod[FLOW_DIM + i]) + mod[i];
            linear_bf16_cpu(fh, res_blocks_[b].mlp0_w.data(), res_blocks_[b].mlp0_b.data(), fh2, 1, FLOW_DIM, FLOW_DIM);
            for (int i = 0; i < FLOW_DIM; ++i) fh[i] = fh2[i] / (1.0f + std::exp(-fh2[i]));
            linear_bf16_cpu(fh, res_blocks_[b].mlp2_w.data(), res_blocks_[b].mlp2_b.data(), fh2, 1, FLOW_DIM, FLOW_DIM);
            for (int i = 0; i < FLOW_DIM; ++i) fx[i] += mod[2 * FLOW_DIM + i] * fh2[i];
        }

        linear_bf16_cpu(fys, flow_final_adaln_w_.data(), flow_final_adaln_b_.data(), mod, 1, 2 * FLOW_DIM, FLOW_DIM);
        layernorm_cpu(fx, nullptr, nullptr, fln, 1, FLOW_DIM, 1e-6f);
        for (int i = 0; i < FLOW_DIM; ++i) fh[i] = fln[i] * (1.0f + mod[FLOW_DIM + i]) + mod[i];
        float flow_dir[FLM_LDIM];
        linear_bf16_cpu(fh, flow_final_lin_w_.data(), flow_final_lin_b_.data(), flow_dir, 1, FLM_LDIM, FLOW_DIM);
        for (int i = 0; i < FLM_LDIM; ++i) out_lat[i] = noise[i] + flow_dir[i];
    }

    static void run_conv1d_cpu(const Conv1dCPU& c, const float* x, std::vector<float>* prev, float* y, int T) {
        int TP = c.K - 1;
        #pragma omp parallel for schedule(static) if(c.C_out >= 16)
        for (int co = 0; co < c.C_out; ++co) {
            float* yco = y + static_cast<size_t>(co) * T;
            float bv = c.b.empty() ? 0.0f : c.b[co];
            for (int t = 0; t < T; ++t) yco[t] = bv;
            for (int ci = 0; ci < c.C_in; ++ci) {
                const float* xci = x + static_cast<size_t>(ci) * T;
                const float* pci = prev ? (prev->data() + static_cast<size_t>(ci) * TP) : nullptr;
                const float* wci = c.w.data() + (static_cast<size_t>(co) * c.C_in + ci) * c.K;
                for (int k = 0; k < c.K; ++k) {
                    float wk = wci[k];
                    for (int t = 0; t < T; ++t) {
                        int pos = t + k - TP;
                        float xv = (pos < 0) ? pci[pos + TP] : xci[pos];
                        yco[t] += xv * wk;
                    }
                }
            }
        }
        if (prev && TP > 0) {
            for (int ci = 0; ci < c.C_in; ++ci) {
                const float* xci = x + static_cast<size_t>(ci) * T;
                float* pci = prev->data() + static_cast<size_t>(ci) * TP;
                if (T >= TP) {
                    std::memcpy(pci, xci + (T - TP), TP * sizeof(float));
                } else {
                    std::memmove(pci, pci + T, (TP - T) * sizeof(float));
                    std::memcpy(pci + (TP - T), xci, T * sizeof(float));
                }
            }
        }
    }

    static void run_convtr1d_cpu(const ConvTr1dCPU& c, const float* x, std::vector<float>& partial, float* y_out, int T) {
        int PT = c.K - c.S;
        int Y_len = T * c.S + PT;
        #pragma omp parallel for schedule(static) if(c.C_out >= 16)
        for (int co = 0; co < c.C_out; ++co) {
            std::vector<float> tmp(Y_len, c.b.empty() ? 0.0f : c.b[co]);
            float bv = c.b.empty() ? 0.0f : c.b[co];
            if (c.groups == c.C_in) {
                const float* xci = x + static_cast<size_t>(co) * T;
                const float* wci = c.w.data() + static_cast<size_t>(co) * c.K;
                for (int tx = 0; tx < T; ++tx) {
                    float xv = xci[tx];
                    for (int k = 0; k < c.K; ++k) tmp[tx * c.S + k] += xv * wci[k];
                }
            } else {
                for (int ci = 0; ci < c.C_in; ++ci) {
                    const float* xci = x + static_cast<size_t>(ci) * T;
                    const float* wci = c.w.data() + (static_cast<size_t>(ci) * c.C_out + co) * c.K;
                    for (int tx = 0; tx < T; ++tx) {
                        float xv = xci[tx];
                        for (int k = 0; k < c.K; ++k) tmp[tx * c.S + k] += xv * wci[k];
                    }
                }
            }
            float* pco = partial.data() + static_cast<size_t>(co) * PT;
            for (int i = 0; i < PT; ++i) tmp[i] += pco[i];
            std::memcpy(y_out + static_cast<size_t>(co) * (T * c.S), tmp.data(), (T * c.S) * sizeof(float));
            for (int i = 0; i < PT; ++i) pco[i] = tmp[T * c.S + i] - bv;
        }
    }

    static void elu_inplace(float* x, int n) {
        for (int i = 0; i < n; ++i) if (x[i] < 0.0f) x[i] = std::exp(x[i]) - 1.0f;
    }

    void step_mimi_decode(const float* lat, float* pcm_out) {
        float lat_u[FLM_LDIM], qproj[512];
        for (int i = 0; i < FLM_LDIM; ++i) lat_u[i] = lat[i] * emb_std_[i] + emb_mean_[i];
        linear_bf16_cpu(lat_u, mimi_qproj_w_.data(), nullptr, qproj, 1, 512, FLM_LDIM);

        std::vector<float> a(512 * 16), b(512 * 16), tr(16 * 512);
        run_convtr1d_cpu(mimi_upsample_, qproj, st_upsample_p_, b.data(), 1);
        for (int c = 0; c < 512; ++c) for (int t = 0; t < 16; ++t) tr[t * 512 + c] = b[c * 16 + t];
        run_transformer(mimi_layers_, MIMI_LAYERS, mimi_k_, mimi_v_, tr.data(), 16, MIMI_DIM, MIMI_HEADS, MIMI_FFN, mimi_offset_, MIMI_MAX_SEQ, MIMI_CONTEXT);
        mimi_offset_ += 16;
        for (int t = 0; t < 16; ++t) for (int c = 0; c < 512; ++c) a[c * 16 + t] = tr[t * 512 + c];

        run_conv1d_cpu(dec_c0_, a.data(), &st_c0_prev_, b.data(), 16);
        elu_inplace(b.data(), 512 * 16);

        std::vector<float> u0(256 * 96), r0(256 * 96), r0a(128 * 96), r0b(256 * 96);
        run_convtr1d_cpu(dec_up0_, b.data(), st_up0_p_, u0.data(), 16);
        r0 = u0; elu_inplace(r0.data(), 256 * 96);
        run_conv1d_cpu(dec_r0a_, r0.data(), &st_r0a_prev_, r0a.data(), 96);
        elu_inplace(r0a.data(), 128 * 96);
        run_conv1d_cpu(dec_r0b_, r0a.data(), nullptr, r0b.data(), 96);
        for (size_t i = 0; i < u0.size(); ++i) u0[i] += r0b[i];

        elu_inplace(u0.data(), 256 * 96);
        std::vector<float> u1(128 * 480), r1(128 * 480), r1a(64 * 480), r1b(128 * 480);
        run_convtr1d_cpu(dec_up1_, u0.data(), st_up1_p_, u1.data(), 96);
        r1 = u1; elu_inplace(r1.data(), 128 * 480);
        run_conv1d_cpu(dec_r1a_, r1.data(), &st_r1a_prev_, r1a.data(), 480);
        elu_inplace(r1a.data(), 64 * 480);
        run_conv1d_cpu(dec_r1b_, r1a.data(), nullptr, r1b.data(), 480);
        for (size_t i = 0; i < u1.size(); ++i) u1[i] += r1b[i];

        elu_inplace(u1.data(), 128 * 480);
        std::vector<float> u2(64 * 1920), r2(64 * 1920), r2a(32 * 1920), r2b(64 * 1920);
        run_convtr1d_cpu(dec_up2_, u1.data(), st_up2_p_, u2.data(), 480);
        r2 = u2; elu_inplace(r2.data(), 64 * 1920);
        run_conv1d_cpu(dec_r2a_, r2.data(), &st_r2a_prev_, r2a.data(), 1920);
        elu_inplace(r2a.data(), 32 * 1920);
        run_conv1d_cpu(dec_r2b_, r2a.data(), nullptr, r2b.data(), 1920);
        for (size_t i = 0; i < u2.size(); ++i) u2[i] += r2b[i];

        elu_inplace(u2.data(), 64 * 1920);
        run_conv1d_cpu(dec_out_, u2.data(), &st_out_prev_, pcm_out, 1920);
    }
};

inline void write_wav_pcm16_cpu(const std::string& path, const std::vector<float>& samples, int sr = 24000) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot write WAV: " + path);
    uint32_t data_bytes = static_cast<uint32_t>(samples.size() * 2);
    uint32_t riff_size = 36 + data_bytes;
    uint16_t audio_fmt = 1, channels = 1, bits = 16, block_align = 2;
    uint32_t fmt_size = 16, sample_rate = sr, byte_rate = sr * 2;
    f.write("RIFF", 4); f.write(reinterpret_cast<const char*>(&riff_size), 4);
    f.write("WAVEfmt ", 8); f.write(reinterpret_cast<const char*>(&fmt_size), 4);
    f.write(reinterpret_cast<const char*>(&audio_fmt), 2);
    f.write(reinterpret_cast<const char*>(&channels), 2);
    f.write(reinterpret_cast<const char*>(&sample_rate), 4);
    f.write(reinterpret_cast<const char*>(&byte_rate), 4);
    f.write(reinterpret_cast<const char*>(&block_align), 2);
    f.write(reinterpret_cast<const char*>(&bits), 2);
    f.write("data", 4); f.write(reinterpret_cast<const char*>(&data_bytes), 4);
    std::vector<int16_t> pcm(samples.size());
    for (size_t i = 0; i < samples.size(); ++i) {
        float s = std::max(-1.0f, std::min(1.0f, samples[i]));
        pcm[i] = static_cast<int16_t>(std::lrintf(s * 32767.0f));
    }
    f.write(reinterpret_cast<const char*>(pcm.data()), data_bytes);
}

} // namespace ptts
