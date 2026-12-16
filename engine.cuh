#pragma once
#include "kernels.cuh"
#include "safetensors.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace ptts {

struct GpuBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    GpuBuf() = default;
    ~GpuBuf() { free(); }
    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;
    GpuBuf(GpuBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
    GpuBuf& operator=(GpuBuf&& o) noexcept {
        if (this != &o) { free(); ptr = o.ptr; bytes = o.bytes; o.ptr = nullptr; o.bytes = 0; }
        return *this;
    }

    void alloc(size_t nbytes) {
        free();
        bytes = nbytes;
        if (nbytes > 0) CUDA_CHECK(cudaMalloc(&ptr, nbytes));
    }
    void zero(cudaStream_t s = 0) {
        if (ptr && bytes > 0) CUDA_CHECK(cudaMemsetAsync(ptr, 0, bytes, s));
    }
    void free() {
        if (ptr) { cudaFree(ptr); ptr = nullptr; bytes = 0; }
    }
    template <typename T> T* as() { return static_cast<T*>(ptr); }
    template <typename T> const T* as() const { return static_cast<const T*>(ptr); }
};

struct TransformerLayerW {
    GpuBuf norm1_w, norm1_b;
    GpuBuf in_proj_w, out_proj_w;
    GpuBuf norm2_w, norm2_b;
    GpuBuf linear1_w, linear2_w;
    GpuBuf ls1, ls2; // optional LayerScale (Mimi only)
};

struct ResBlockW {
    GpuBuf in_ln_w, in_ln_b;
    GpuBuf mlp0_w, mlp0_b;
    GpuBuf mlp2_w, mlp2_b;
    GpuBuf adaln_w, adaln_b;
};

struct Conv1dW {
    GpuBuf w, b;
    int C_in = 0, C_out = 0, K = 0;
};

struct ConvTr1dW {
    GpuBuf w, b;
    int C_in = 0, C_out = 0, K = 0, S = 0, groups = 1;
};

struct VoicePromptGPU {
    int prompt_len = 0;
    GpuBuf k[6]; // [prompt_len, 16, 64] FP32
    GpuBuf v[6]; // [prompt_len, 16, 64] FP32
};

class PocketTTSEngine {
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
    static constexpr int MIMI_MAX_SEQ = 256; // ring buffer >= 250 + 16
    static constexpr int SAMPLE_RATE = 24000;
    static constexpr int SAMPLES_PER_FRAME = 1920;

    PocketTTSEngine() {
        CUDA_CHECK(cudaStreamCreate(&stream_));
        CUBLAS_CHECK(cublasCreate(&cublas_));
        CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
    }
    ~PocketTTSEngine() {
        for (int i = 0; i < 2; ++i) {
            if (step_graph_exec_[i]) cudaGraphExecDestroy(step_graph_exec_[i]);
        }
        if (h_eos_pinned_) cudaFreeHost(h_eos_pinned_);
        if (h_pcm_pinned_) cudaFreeHost(h_pcm_pinned_);
        if (cublas_) cublasDestroy(cublas_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    void load(const std::string& model_safetensors_path, const std::string& tokenizer_json_path) {
        tok_.load(tokenizer_json_path);
        SafeTensors st;
        st.open(model_safetensors_path);

        auto up_bf16 = [&](const std::string& name) -> GpuBuf {
            const auto& m = st.meta(name);
            GpuBuf b;
            if (m.dtype == DType::BF16) {
                b.alloc(m.nbytes);
                CUDA_CHECK(cudaMemcpy(b.ptr, st.raw_ptr(name), m.nbytes, cudaMemcpyHostToDevice));
            } else {
                auto f = st.read_f32(name);
                std::vector<__nv_bfloat16> bf(f.size());
                for (size_t i = 0; i < f.size(); ++i) bf[i] = __float2bfloat16(f[i]);
                b.alloc(bf.size() * sizeof(__nv_bfloat16));
                CUDA_CHECK(cudaMemcpy(b.ptr, bf.data(), b.bytes, cudaMemcpyHostToDevice));
            }
            return b;
        };

        // FlowLM core
        cond_embed_table_ = up_bf16("flow_lm.conditioner.embed.weight");
        bos_emb_ = up_bf16("flow_lm.bos_emb");
        input_linear_w_ = up_bf16("flow_lm.input_linear.weight");
        out_norm_w_ = up_bf16("flow_lm.out_norm.weight");
        out_norm_b_ = up_bf16("flow_lm.out_norm.bias");
        out_eos_w_ = up_bf16("flow_lm.out_eos.weight");
        out_eos_b_ = up_bf16("flow_lm.out_eos.bias");
        emb_std_ = up_bf16("flow_lm.emb_std");
        emb_mean_ = up_bf16("flow_lm.emb_mean");

        for (int l = 0; l < FLM_LAYERS; ++l) {
            std::string p = "flow_lm.transformer.layers." + std::to_string(l) + ".";
            flm_layers_[l].norm1_w = up_bf16(p + "norm1.weight");
            flm_layers_[l].norm1_b = up_bf16(p + "norm1.bias");
            flm_layers_[l].in_proj_w = up_bf16(p + "self_attn.in_proj.weight");
            flm_layers_[l].out_proj_w = up_bf16(p + "self_attn.out_proj.weight");
            flm_layers_[l].norm2_w = up_bf16(p + "norm2.weight");
            flm_layers_[l].norm2_b = up_bf16(p + "norm2.bias");
            flm_layers_[l].linear1_w = up_bf16(p + "linear1.weight");
            flm_layers_[l].linear2_w = up_bf16(p + "linear2.weight");
        }

        // FlowNet (SimpleMLPAdaLN)
        flow_cond_w_ = up_bf16("flow_lm.flow_net.cond_embed.weight");
        flow_cond_b_ = up_bf16("flow_lm.flow_net.cond_embed.bias");
        flow_in_w_ = up_bf16("flow_lm.flow_net.input_proj.weight");
        flow_in_b_ = up_bf16("flow_lm.flow_net.input_proj.bias");
        for (int b = 0; b < FLOW_DEPTH; ++b) {
            std::string p = "flow_lm.flow_net.res_blocks." + std::to_string(b) + ".";
            res_blocks_[b].in_ln_w = up_bf16(p + "in_ln.weight");
            res_blocks_[b].in_ln_b = up_bf16(p + "in_ln.bias");
            res_blocks_[b].mlp0_w = up_bf16(p + "mlp.0.weight");
            res_blocks_[b].mlp0_b = up_bf16(p + "mlp.0.bias");
            res_blocks_[b].mlp2_w = up_bf16(p + "mlp.2.weight");
            res_blocks_[b].mlp2_b = up_bf16(p + "mlp.2.bias");
            res_blocks_[b].adaln_w = up_bf16(p + "adaLN_modulation.1.weight");
            res_blocks_[b].adaln_b = up_bf16(p + "adaLN_modulation.1.bias");
        }
        flow_final_adaln_w_ = up_bf16("flow_lm.flow_net.final_layer.adaLN_modulation.1.weight");
        flow_final_adaln_b_ = up_bf16("flow_lm.flow_net.final_layer.adaLN_modulation.1.bias");
        flow_final_lin_w_ = up_bf16("flow_lm.flow_net.final_layer.linear.weight");
        flow_final_lin_b_ = up_bf16("flow_lm.flow_net.final_layer.linear.bias");

        // Precompute (time_embed[0](0.0) + time_embed[1](1.0)) / 2.0 on host for 1-step LSD!
        precompute_time_embed_01(st);

        // Mimi decoder
        mimi_qproj_w_ = up_bf16("mimi.quantizer.output_proj.weight"); // [512, 32, 1]
        mimi_upsample_.w = up_bf16("mimi.upsample.convtr.convtr.weight");
        mimi_upsample_.C_in = 512; mimi_upsample_.C_out = 512;
        mimi_upsample_.K = 32; mimi_upsample_.S = 16; mimi_upsample_.groups = 512;

        for (int l = 0; l < MIMI_LAYERS; ++l) {
            std::string p = "mimi.decoder_transformer.transformer.layers." + std::to_string(l) + ".";
            mimi_layers_[l].norm1_w = up_bf16(p + "norm1.weight");
            mimi_layers_[l].norm1_b = up_bf16(p + "norm1.bias");
            mimi_layers_[l].in_proj_w = up_bf16(p + "self_attn.in_proj.weight");
            mimi_layers_[l].out_proj_w = up_bf16(p + "self_attn.out_proj.weight");
            mimi_layers_[l].norm2_w = up_bf16(p + "norm2.weight");
            mimi_layers_[l].norm2_b = up_bf16(p + "norm2.bias");
            mimi_layers_[l].linear1_w = up_bf16(p + "linear1.weight");
            mimi_layers_[l].linear2_w = up_bf16(p + "linear2.weight");
            mimi_layers_[l].ls1 = up_bf16(p + "layer_scale_1.scale");
            mimi_layers_[l].ls2 = up_bf16(p + "layer_scale_2.scale");
        }

        auto load_conv = [&](const std::string& p, int ci, int co, int k) {
            Conv1dW c; c.C_in = ci; c.C_out = co; c.K = k;
            c.w = up_bf16(p + ".conv.weight");
            c.b = up_bf16(p + ".conv.bias");
            return c;
        };
        auto load_convtr = [&](const std::string& p, int ci, int co, int k, int s) {
            ConvTr1dW c; c.C_in = ci; c.C_out = co; c.K = k; c.S = s; c.groups = 1;
            c.w = up_bf16(p + ".convtr.weight");
            c.b = up_bf16(p + ".convtr.bias");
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

        alloc_workspace();
    }

    void load_voice(const std::string& name, const std::string& safetensors_path) {
        SafeTensors vst;
        vst.open(safetensors_path);
        VoicePromptGPU vp;
        vp.prompt_len = static_cast<int>(vst.read_i64_scalar("transformer.layers.0.self_attn/offset"));
        for (int l = 0; l < FLM_LAYERS; ++l) {
            std::string key = "transformer.layers." + std::to_string(l) + ".self_attn/cache";
            auto data = vst.read_f32(key); // [2, 1, L, 16, 64]
            const auto& m = vst.meta(key);
            int L = static_cast<int>(m.shape[2]);
            size_t half_elems = static_cast<size_t>(L) * FLM_HEADS * FLM_HEAD_DIM;
            vp.k[l].alloc(half_elems * sizeof(float));
            vp.v[l].alloc(half_elems * sizeof(float));
            CUDA_CHECK(cudaMemcpy(vp.k[l].ptr, data.data(), half_elems * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(vp.v[l].ptr, data.data() + half_elems, half_elems * sizeof(float), cudaMemcpyHostToDevice));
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

    // Deterministic parity runner: takes fixed tokens + fixed noises [n_steps, 32],
    // returns latents [n_steps, 32] and wav [n_steps * 1920].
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

        // Step 0 uses bos_emb (equivalent to NaN input)
        bool is_bos = true;
        for (int step = 0; step < n_steps; ++step) {
            CUDA_CHECK(cudaMemcpyAsync(d_noise_.ptr, noises.data() + step * FLM_LDIM,
                                       FLM_LDIM * sizeof(float), cudaMemcpyHostToDevice, stream_));
            float eos_logit = 0.0f;
            step_flow_lm(is_bos, &eos_logit);
            is_bos = false;

            CUDA_CHECK(cudaMemcpyAsync(out_latents.data() + step * FLM_LDIM, d_next_latent_.ptr,
                                       FLM_LDIM * sizeof(float), cudaMemcpyDeviceToHost, stream_));

            step_mimi_decode();
            CUDA_CHECK(cudaMemcpyAsync(out_wav.data() + step * SAMPLES_PER_FRAME, d_mimi_pcm_.ptr,
                                       SAMPLES_PER_FRAME * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    // Full TTS synthesis: returns 24 kHz mono float32 audio (optionally loudness-normalized).
    std::vector<float> synthesize(
        const std::string& voice_name,
        const std::string& text,
        float temp = 0.3f,
        float eos_threshold = -4.0f,
        int max_frames = 350,
        bool normalize_loudness = true,
        uint64_t seed = 0
    ) {
        // Full TTS synthesis using CUDA Graphs (1 graph launch per 80ms audio frame!)
        auto tokens = tok_.encode(text);
        if (tokens.empty()) return {};

        reset_states(voice_name);
        prefill_text(tokens);
        ensure_step_graphs();

        std::mt19937_64 rng(seed ? seed : std::random_device{}());
        std::normal_distribution<float> dist(0.0f, std::sqrt(temp));
        std::vector<float> h_noise(FLM_LDIM);

        int frames_after_eos = (tokens.size() <= 12) ? 3 : 2;
        int eos_step = -1;
        std::vector<float> wav;
        wav.reserve(100 * SAMPLES_PER_FRAME);

        // Initialize d_next_latent_ with bos_emb for step 0!
        bf16_to_f32_kernel<<<1, 32, 0, stream_>>>(bos_emb_.as<__nv_bfloat16>(), d_next_latent_.as<float>(), FLM_LDIM);

        for (int step = 0; step < max_frames; ++step) {
            for (int i = 0; i < FLM_LDIM; ++i) h_noise[i] = dist(rng);
            CUDA_CHECK(cudaMemcpyAsync(d_noise_.ptr, h_noise.data(),
                                       FLM_LDIM * sizeof(float), cudaMemcpyHostToDevice, stream_));

            // Launch the single fused CUDA Graph for FlowLM + FlowNet + MimiDecoder!
            CUDA_CHECK(cudaGraphLaunch(step_graph_exec_[convtr_flip_], stream_));
            convtr_flip_ = 1 - convtr_flip_;

            CUDA_CHECK(cudaMemcpyAsync(h_eos_pinned_, d_eos_out_.ptr, sizeof(float), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaMemcpyAsync(h_pcm_pinned_, d_mimi_pcm_.ptr, SAMPLES_PER_FRAME * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));

            float eos_logit = *h_eos_pinned_;
            if (eos_logit > eos_threshold && eos_step < 0 && step >= 2) {
                eos_step = step;
            }
            if (eos_step >= 0 && step >= eos_step + frames_after_eos) {
                break;
            }
            wav.insert(wav.end(), h_pcm_pinned_, h_pcm_pinned_ + SAMPLES_PER_FRAME);
        }

        if (normalize_loudness && !wav.empty()) {
            // Target -18 dBFS RMS (approx -16 LUFS for speech), soft peak cap at -1.5 dBFS (0.841)
            double sq = 0.0;
            float peak = 0.0f;
            for (float s : wav) { sq += double(s) * double(s); peak = std::max(peak, std::fabs(s)); }
            double rms = std::sqrt(sq / wav.size());
            if (rms > 1e-6) {
                double target_rms = std::pow(10.0, -18.0 / 20.0); // ~0.1259
                double gain = target_rms / rms;
                if (peak * gain > 0.841) gain = 0.841 / peak;
                float g = static_cast<float>(gain);
                for (float& s : wav) s *= g;
            }
        }
        return wav;
    }

private:
    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    UnigramTokenizer tok_;
    std::unordered_map<std::string, VoicePromptGPU> voices_;

    // FlowLM weights
    GpuBuf cond_embed_table_, bos_emb_, input_linear_w_;
    GpuBuf out_norm_w_, out_norm_b_, out_eos_w_, out_eos_b_;
    GpuBuf emb_std_, emb_mean_;
    TransformerLayerW flm_layers_[FLM_LAYERS];

    // FlowNet weights
    GpuBuf flow_cond_w_, flow_cond_b_, flow_in_w_, flow_in_b_;
    ResBlockW res_blocks_[FLOW_DEPTH];
    GpuBuf flow_final_adaln_w_, flow_final_adaln_b_, flow_final_lin_w_, flow_final_lin_b_;
    GpuBuf d_time_emb_01_; // precomputed [512] FP32

    // Mimi weights
    GpuBuf mimi_qproj_w_;
    ConvTr1dW mimi_upsample_;
    TransformerLayerW mimi_layers_[MIMI_LAYERS];
    Conv1dW dec_c0_, dec_r0a_, dec_r0b_, dec_r1a_, dec_r1b_, dec_r2a_, dec_r2b_, dec_out_;
    ConvTr1dW dec_up0_, dec_up1_, dec_up2_;

    // Active runtime states & scratch buffers
    int flm_offset_ = 0;
    int mimi_offset_ = 0;
    GpuBuf d_flm_offset_, d_mimi_offset_;
    cudaGraphExec_t step_graph_exec_[2] = {nullptr, nullptr};
    float* h_eos_pinned_ = nullptr;
    float* h_pcm_pinned_ = nullptr;
    GpuBuf flm_k_[FLM_LAYERS], flm_v_[FLM_LAYERS];
    GpuBuf mimi_k_[MIMI_LAYERS], mimi_v_[MIMI_LAYERS];

    // Streaming conv states (double-buffered partial for ConvTr1d)
    GpuBuf st_upsample_p_[2];
    GpuBuf st_c0_prev_, st_up0_p_[2], st_r0a_prev_, st_up1_p_[2], st_r1a_prev_, st_up2_p_[2], st_r2a_prev_, st_out_prev_;
    int convtr_flip_ = 0;

    // Scratch buffers
    static constexpr int MAX_PREFILL = 256;
    GpuBuf d_tok_ids_;
    GpuBuf d_x_, d_ln_, d_qkv_, d_q_, d_attn_, d_ffn_, d_upd_;
    GpuBuf d_scratch_bf16_;
    GpuBuf d_flow_x_, d_flow_y_, d_flow_y_silu_, d_flow_mod_, d_flow_ln_, d_flow_h_, d_flow_h2_;
    GpuBuf d_noise_, d_next_latent_, d_eos_out_, d_lat_unnorm_;
    GpuBuf d_mimi_a_, d_mimi_b_, d_mimi_c_, d_mimi_res_, d_mimi_pcm_;

    void precompute_time_embed_01(const SafeTensors& st) {
        auto run_te = [&](int idx, float t_val) {
            std::string p = "flow_lm.flow_net.time_embed." + std::to_string(idx) + ".";
            auto freqs = st.read_f32(p + "freqs"); // [128]
            auto w0 = st.read_f32(p + "mlp.0.weight"); // [512, 256]
            auto b0 = st.read_f32(p + "mlp.0.bias");
            auto w2 = st.read_f32(p + "mlp.2.weight"); // [512, 512]
            auto b2 = st.read_f32(p + "mlp.2.bias");
            auto alpha = st.read_f32(p + "mlp.3.alpha"); // [512]

            std::vector<float> emb(256);
            for (int i = 0; i < 128; ++i) {
                emb[i] = std::cos(t_val * freqs[i]);
                emb[128 + i] = std::sin(t_val * freqs[i]);
            }
            std::vector<float> h1(512);
            for (int r = 0; r < 512; ++r) {
                float acc = b0[r];
                for (int c = 0; c < 256; ++c) acc += w0[r * 256 + c] * emb[c];
                h1[r] = acc / (1.0f + std::exp(-acc)); // SiLU
            }
            std::vector<float> h2(512);
            // Pocket TTS _rms_norm uses Bessel-corrected variance: eps + x.var(dim=-1)
            double mean = 0.0;
            for (int r = 0; r < 512; ++r) {
                float acc = b2[r];
                for (int c = 0; c < 512; ++c) acc += w2[r * 512 + c] * h1[c];
                h2[r] = acc;
                mean += double(acc);
            }
            mean /= 512.0;
            double var = 0.0;
            for (int r = 0; r < 512; ++r) { double d = double(h2[r]) - mean; var += d * d; }
            var /= 511.0;
            float inv = 1.0f / std::sqrt(static_cast<float>(var) + 1e-5f);
            for (int r = 0; r < 512; ++r) h2[r] = h2[r] * inv * alpha[r];
            return h2;
        };
        auto e0 = run_te(0, 0.0f);
        auto e1 = run_te(1, 1.0f);
        std::vector<float> avg(512);
        for (int i = 0; i < 512; ++i) avg[i] = 0.5f * (e0[i] + e1[i]);
        d_time_emb_01_.alloc(512 * sizeof(float));
        CUDA_CHECK(cudaMemcpy(d_time_emb_01_.ptr, avg.data(), 512 * sizeof(float), cudaMemcpyHostToDevice));
    }

    void alloc_workspace() {
        for (int l = 0; l < FLM_LAYERS; ++l) {
            size_t sz = static_cast<size_t>(FLM_MAX_SEQ) * FLM_HEADS * FLM_HEAD_DIM * sizeof(float);
            flm_k_[l].alloc(sz);
            flm_v_[l].alloc(sz);
        }
        for (int l = 0; l < MIMI_LAYERS; ++l) {
            size_t sz = static_cast<size_t>(MIMI_MAX_SEQ) * MIMI_HEADS * MIMI_HEAD_DIM * sizeof(float);
            mimi_k_[l].alloc(sz);
            mimi_v_[l].alloc(sz);
        }
        // Conv states
        for (int i = 0; i < 2; ++i) {
            st_upsample_p_[i].alloc(512 * 16 * sizeof(float));
            st_up0_p_[i].alloc(256 * 6 * sizeof(float));
            st_up1_p_[i].alloc(128 * 5 * sizeof(float));
            st_up2_p_[i].alloc(64 * 4 * sizeof(float));
        }
        st_c0_prev_.alloc(512 * 6 * sizeof(float));
        st_r0a_prev_.alloc(256 * 2 * sizeof(float));
        st_r1a_prev_.alloc(128 * 2 * sizeof(float));
        st_r2a_prev_.alloc(64 * 2 * sizeof(float));
        st_out_prev_.alloc(64 * 2 * sizeof(float));

        // Transformer scratch (sized for MAX_PREFILL tokens at FLM_DIM=1024)
        d_tok_ids_.alloc(MAX_PREFILL * sizeof(int32_t));
        d_x_.alloc(MAX_PREFILL * FLM_DIM * sizeof(float));
        d_ln_.alloc(MAX_PREFILL * FLM_DIM * sizeof(float));
        d_qkv_.alloc(MAX_PREFILL * 3 * FLM_DIM * sizeof(float));
        d_q_.alloc(MAX_PREFILL * FLM_DIM * sizeof(float));
        d_attn_.alloc(MAX_PREFILL * FLM_DIM * sizeof(float));
        d_ffn_.alloc(MAX_PREFILL * FLM_FFN * sizeof(float));
        d_upd_.alloc(MAX_PREFILL * FLM_DIM * sizeof(float));
        d_scratch_bf16_.alloc(MAX_PREFILL * FLM_FFN * sizeof(__nv_bfloat16));

        // FlowNet scratch
        d_flow_x_.alloc(FLOW_DIM * sizeof(float));
        d_flow_y_.alloc(FLOW_DIM * sizeof(float));
        d_flow_y_silu_.alloc(FLOW_DIM * sizeof(float));
        d_flow_mod_.alloc(3 * FLOW_DIM * sizeof(float));
        d_flow_ln_.alloc(FLOW_DIM * sizeof(float));
        d_flow_h_.alloc(FLOW_DIM * sizeof(float));
        d_flow_h2_.alloc(FLOW_DIM * sizeof(float));
        d_noise_.alloc(FLM_LDIM * sizeof(float));
        d_next_latent_.alloc(FLM_LDIM * sizeof(float));
        d_eos_out_.alloc(sizeof(float));
        d_lat_unnorm_.alloc(FLM_LDIM * sizeof(float));

        // Mimi scratch (max activation is 64 * 1920 = 122,880 floats = 491 KB!)
        constexpr size_t MIMI_BUF = 128 * 1920 * sizeof(float);
        d_mimi_a_.alloc(MIMI_BUF);
        d_mimi_b_.alloc(MIMI_BUF);
        d_mimi_c_.alloc(MIMI_BUF);
        d_mimi_res_.alloc(MIMI_BUF);
        d_mimi_pcm_.alloc(SAMPLES_PER_FRAME * sizeof(float));

        d_flm_offset_.alloc(sizeof(int));
        d_mimi_offset_.alloc(sizeof(int));
        CUDA_CHECK(cudaMallocHost(&h_eos_pinned_, sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_pcm_pinned_, SAMPLES_PER_FRAME * sizeof(float)));
    }

    void reset_states(const std::string& voice_name) {
        auto it = voices_.find(voice_name);
        if (it == voices_.end()) throw std::runtime_error("Unknown voice: " + voice_name);
        const auto& vp = it->second;
        flm_offset_ = vp.prompt_len;
        for (int l = 0; l < FLM_LAYERS; ++l) {
            CUDA_CHECK(cudaMemcpyAsync(flm_k_[l].ptr, vp.k[l].ptr, vp.k[l].bytes, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(flm_v_[l].ptr, vp.v[l].ptr, vp.v[l].bytes, cudaMemcpyDeviceToDevice, stream_));
        }
        mimi_offset_ = 0;
        convtr_flip_ = 0;
        CUDA_CHECK(cudaMemcpyAsync(d_flm_offset_.ptr, &flm_offset_, sizeof(int), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_mimi_offset_.ptr, &mimi_offset_, sizeof(int), cudaMemcpyHostToDevice, stream_));
        for (int i = 0; i < 2; ++i) {
            st_upsample_p_[i].zero(stream_);
            st_up0_p_[i].zero(stream_);
            st_up1_p_[i].zero(stream_);
            st_up2_p_[i].zero(stream_);
        }
        st_c0_prev_.zero(stream_);
        st_r0a_prev_.zero(stream_);
        st_r1a_prev_.zero(stream_);
        st_r2a_prev_.zero(stream_);
        st_out_prev_.zero(stream_);
    }

    void run_transformer(
        TransformerLayerW* layers, int n_layers,
        GpuBuf* k_cache, GpuBuf* v_cache,
        float* x, int T, int D, int H, int FFN,
        int offset, int max_seq, int context
    ) {
        for (int l = 0; l < n_layers; ++l) {
            // 1. Self-Attention block
            layernorm_f32_kernel<<<T, 256, 0, stream_>>>(
                x, layers[l].norm1_w.as<__nv_bfloat16>(), layers[l].norm1_b.as<__nv_bfloat16>(),
                d_ln_.as<float>(), D, 1e-5f);
            linear_bf16(cublas_, stream_, d_ln_.as<float>(),
                        layers[l].in_proj_w.as<__nv_bfloat16>(), nullptr,
                        d_qkv_.as<float>(), d_scratch_bf16_.as<__nv_bfloat16>(), T, 3 * D, D);
            int half_tot = T * H * 32;
            rope_kv_write_kernel<<<(half_tot + 255) / 256, 256, 0, stream_>>>(
                d_qkv_.as<float>(), d_q_.as<float>(),
                k_cache[l].as<float>(), v_cache[l].as<float>(),
                T, H, 64, offset, max_seq, 10000.0f);
            causal_sdpa_d64_kernel<<<T * H, 64, 0, stream_>>>(
                d_q_.as<float>(), k_cache[l].as<float>(), v_cache[l].as<float>(),
                d_attn_.as<float>(), T, H, offset, max_seq, context);
            linear_bf16(cublas_, stream_, d_attn_.as<float>(),
                        layers[l].out_proj_w.as<__nv_bfloat16>(), nullptr,
                        d_upd_.as<float>(), d_scratch_bf16_.as<__nv_bfloat16>(), T, D, D);
            add_residual_scale_kernel<<<(T * D + 255) / 256, 256, 0, stream_>>>(
                x, d_upd_.as<float>(), layers[l].ls1.as<__nv_bfloat16>(), T, D);

            // 2. Feed-Forward block (GELU tanh)
            layernorm_f32_kernel<<<T, 256, 0, stream_>>>(
                x, layers[l].norm2_w.as<__nv_bfloat16>(), layers[l].norm2_b.as<__nv_bfloat16>(),
                d_ln_.as<float>(), D, 1e-5f);
            linear_bf16(cublas_, stream_, d_ln_.as<float>(),
                        layers[l].linear1_w.as<__nv_bfloat16>(), nullptr,
                        d_ffn_.as<float>(), d_scratch_bf16_.as<__nv_bfloat16>(), T, FFN, D);
            gelu_tanh_f32_kernel<<<(T * FFN + 255) / 256, 256, 0, stream_>>>(d_ffn_.as<float>(), T * FFN);
            linear_bf16(cublas_, stream_, d_ffn_.as<float>(),
                        layers[l].linear2_w.as<__nv_bfloat16>(), nullptr,
                        d_upd_.as<float>(), d_scratch_bf16_.as<__nv_bfloat16>(), T, D, FFN);
            add_residual_scale_kernel<<<(T * D + 255) / 256, 256, 0, stream_>>>(
                x, d_upd_.as<float>(), layers[l].ls2.as<__nv_bfloat16>(), T, D);
        }
    }

    void prefill_text(const std::vector<int32_t>& tokens) {
        int T = static_cast<int>(tokens.size());
        if (T <= 0 || T > MAX_PREFILL) throw std::runtime_error("Token length out of range");
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_.ptr, tokens.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        embed_lookup_bf16_kernel<<<(T * FLM_DIM + 255) / 256, 256, 0, stream_>>>(
            cond_embed_table_.as<__nv_bfloat16>(), d_tok_ids_.as<int32_t>(), d_x_.as<float>(), T, FLM_DIM);
        run_transformer(flm_layers_, FLM_LAYERS, flm_k_, flm_v_,
                        d_x_.as<float>(), T, FLM_DIM, FLM_HEADS, FLM_FFN,
                        flm_offset_, FLM_MAX_SEQ, 0);
        flm_offset_ += T;
        CUDA_CHECK(cudaMemcpyAsync(d_flm_offset_.ptr, &flm_offset_, sizeof(int), cudaMemcpyHostToDevice, stream_));
    }

    // Graph-capturable transformer step (reads offset from GPU memory d_offset!)
    void run_transformer_devoff(
        TransformerLayerW* layers, int n_layers,
        GpuBuf* k_cache, GpuBuf* v_cache,
        float* x, int T, int D, int H, int FFN,
        const int* d_offset, int max_seq, int context
    ) {
        for (int l = 0; l < n_layers; ++l) {
            layernorm_f32_kernel<<<T, 256, 0, stream_>>>(
                x, layers[l].norm1_w.as<__nv_bfloat16>(), layers[l].norm1_b.as<__nv_bfloat16>(),
                d_ln_.as<float>(), D, 1e-5f);
            linear_bf16(cublas_, stream_, d_ln_.as<float>(),
                        layers[l].in_proj_w.as<__nv_bfloat16>(), nullptr,
                        d_qkv_.as<float>(), d_scratch_bf16_.as<__nv_bfloat16>(), T, 3 * D, D);
            int half_tot = T * H * 32;
            rope_kv_write_devoff_kernel<<<(half_tot + 255) / 256, 256, 0, stream_>>>(
                d_qkv_.as<float>(), d_q_.as<float>(),
                k_cache[l].as<float>(), v_cache[l].as<float>(),
                T, H, 64, d_offset, max_seq, 10000.0f);
            causal_sdpa_d64_devoff_kernel<<<T * H, 64, 0, stream_>>>(
                d_q_.as<float>(), k_cache[l].as<float>(), v_cache[l].as<float>(),
                d_attn_.as<float>(), T, H, d_offset, max_seq, context);
            linear_bf16(cublas_, stream_, d_attn_.as<float>(),
                        layers[l].out_proj_w.as<__nv_bfloat16>(), nullptr,
                        d_upd_.as<float>(), d_scratch_bf16_.as<__nv_bfloat16>(), T, D, D);
            add_residual_scale_kernel<<<(T * D + 255) / 256, 256, 0, stream_>>>(
                x, d_upd_.as<float>(), layers[l].ls1.as<__nv_bfloat16>(), T, D);

            layernorm_f32_kernel<<<T, 256, 0, stream_>>>(
                x, layers[l].norm2_w.as<__nv_bfloat16>(), layers[l].norm2_b.as<__nv_bfloat16>(),
                d_ln_.as<float>(), D, 1e-5f);
            linear_bf16(cublas_, stream_, d_ln_.as<float>(),
                        layers[l].linear1_w.as<__nv_bfloat16>(), nullptr,
                        d_ffn_.as<float>(), d_scratch_bf16_.as<__nv_bfloat16>(), T, FFN, D);
            gelu_tanh_f32_kernel<<<(T * FFN + 255) / 256, 256, 0, stream_>>>(d_ffn_.as<float>(), T * FFN);
            linear_bf16(cublas_, stream_, d_ffn_.as<float>(),
                        layers[l].linear2_w.as<__nv_bfloat16>(), nullptr,
                        d_upd_.as<float>(), d_scratch_bf16_.as<__nv_bfloat16>(), T, D, FFN);
            add_residual_scale_kernel<<<(T * D + 255) / 256, 256, 0, stream_>>>(
                x, d_upd_.as<float>(), layers[l].ls2.as<__nv_bfloat16>(), T, D);
        }
    }

    void record_one_frame_step(int flip_val) {
        // 1. FlowLM input_linear + 6-layer transformer (T=1, devoff)
        linear_bf16(cublas_, stream_, d_next_latent_.as<float>(),
                    input_linear_w_.as<__nv_bfloat16>(), nullptr,
                    d_x_.as<float>(), nullptr, 1, FLM_DIM, FLM_LDIM);
        run_transformer_devoff(flm_layers_, FLM_LAYERS, flm_k_, flm_v_,
                               d_x_.as<float>(), 1, FLM_DIM, FLM_HEADS, FLM_FFN,
                               d_flm_offset_.as<int>(), FLM_MAX_SEQ, 0);
        add_int_scalar_kernel<<<1, 1, 0, stream_>>>(d_flm_offset_.as<int>(), 1);

        // 2. out_norm + out_eos
        layernorm_f32_kernel<<<1, 256, 0, stream_>>>(
            d_x_.as<float>(), out_norm_w_.as<__nv_bfloat16>(), out_norm_b_.as<__nv_bfloat16>(),
            d_ln_.as<float>(), FLM_DIM, 1e-5f);
        linear_bf16(cublas_, stream_, d_ln_.as<float>(),
                    out_eos_w_.as<__nv_bfloat16>(), out_eos_b_.as<__nv_bfloat16>(),
                    d_eos_out_.as<float>(), nullptr, 1, 1, FLM_DIM);

        // 3. FlowNet (SimpleMLPAdaLN, 1-step LSD)
        linear_bf16(cublas_, stream_, d_noise_.as<float>(),
                    flow_in_w_.as<__nv_bfloat16>(), flow_in_b_.as<__nv_bfloat16>(),
                    d_flow_x_.as<float>(), nullptr, 1, FLOW_DIM, FLM_LDIM);
        linear_bf16(cublas_, stream_, d_ln_.as<float>(),
                    flow_cond_w_.as<__nv_bfloat16>(), flow_cond_b_.as<__nv_bfloat16>(),
                    d_flow_y_.as<float>(), nullptr, 1, FLOW_DIM, FLM_DIM);
        add_vec_f32_kernel<<<2, 256, 0, stream_>>>(d_flow_y_.as<float>(), d_time_emb_01_.as<float>(), FLOW_DIM);
        silu_f32_kernel<<<2, 256, 0, stream_>>>(d_flow_y_.as<float>(), d_flow_y_silu_.as<float>(), FLOW_DIM);

        for (int b = 0; b < FLOW_DEPTH; ++b) {
            linear_bf16(cublas_, stream_, d_flow_y_silu_.as<float>(),
                        res_blocks_[b].adaln_w.as<__nv_bfloat16>(), res_blocks_[b].adaln_b.as<__nv_bfloat16>(),
                        d_flow_mod_.as<float>(), nullptr, 1, 3 * FLOW_DIM, FLOW_DIM);
            layernorm_f32_kernel<<<1, 256, 0, stream_>>>(
                d_flow_x_.as<float>(), res_blocks_[b].in_ln_w.as<__nv_bfloat16>(), res_blocks_[b].in_ln_b.as<__nv_bfloat16>(),
                d_flow_ln_.as<float>(), FLOW_DIM, 1e-6f);
            adaln_modulate_kernel<<<2, 256, 0, stream_>>>(d_flow_ln_.as<float>(), d_flow_mod_.as<float>(), d_flow_h_.as<float>(), FLOW_DIM);
            linear_bf16(cublas_, stream_, d_flow_h_.as<float>(),
                        res_blocks_[b].mlp0_w.as<__nv_bfloat16>(), res_blocks_[b].mlp0_b.as<__nv_bfloat16>(),
                        d_flow_h2_.as<float>(), nullptr, 1, FLOW_DIM, FLOW_DIM);
            silu_f32_kernel<<<2, 256, 0, stream_>>>(d_flow_h2_.as<float>(), d_flow_h_.as<float>(), FLOW_DIM);
            linear_bf16(cublas_, stream_, d_flow_h_.as<float>(),
                        res_blocks_[b].mlp2_w.as<__nv_bfloat16>(), res_blocks_[b].mlp2_b.as<__nv_bfloat16>(),
                        d_flow_h2_.as<float>(), nullptr, 1, FLOW_DIM, FLOW_DIM);
            adaln_gate_residual_kernel<<<2, 256, 0, stream_>>>(d_flow_x_.as<float>(), d_flow_h2_.as<float>(), d_flow_mod_.as<float>(), FLOW_DIM);
        }

        linear_bf16(cublas_, stream_, d_flow_y_silu_.as<float>(),
                    flow_final_adaln_w_.as<__nv_bfloat16>(), flow_final_adaln_b_.as<__nv_bfloat16>(),
                    d_flow_mod_.as<float>(), nullptr, 1, 2 * FLOW_DIM, FLOW_DIM);
        layernorm_f32_kernel<<<1, 256, 0, stream_>>>(
            d_flow_x_.as<float>(), nullptr, nullptr, d_flow_ln_.as<float>(), FLOW_DIM, 1e-6f);
        adaln_modulate_kernel<<<2, 256, 0, stream_>>>(d_flow_ln_.as<float>(), d_flow_mod_.as<float>(), d_flow_h_.as<float>(), FLOW_DIM);
        linear_bf16(cublas_, stream_, d_flow_h_.as<float>(),
                    flow_final_lin_w_.as<__nv_bfloat16>(), flow_final_lin_b_.as<__nv_bfloat16>(),
                    d_next_latent_.as<float>(), nullptr, 1, FLM_LDIM, FLOW_DIM);
        add_vec_f32_kernel<<<1, 32, 0, stream_>>>(d_next_latent_.as<float>(), d_noise_.as<float>(), FLM_LDIM);

        // 4. Mimi decode (1 frame -> 1920 PCM samples)
        int saved_flip = convtr_flip_;
        convtr_flip_ = flip_val;
        unnorm_latent_kernel<<<1, 32, 0, stream_>>>(
            d_next_latent_.as<float>(), emb_std_.as<__nv_bfloat16>(), emb_mean_.as<__nv_bfloat16>(),
            d_lat_unnorm_.as<float>(), FLM_LDIM);
        linear_bf16(cublas_, stream_, d_lat_unnorm_.as<float>(),
                    mimi_qproj_w_.as<__nv_bfloat16>(), nullptr,
                    d_mimi_a_.as<float>(), nullptr, 1, 512, 32);
        run_convtr1d(mimi_upsample_, d_mimi_a_.as<float>(), st_upsample_p_, d_mimi_b_.as<float>(), 1);
        transpose_2d_kernel<<<(512 * 16 + 255) / 256, 256, 0, stream_>>>(d_mimi_b_.as<float>(), d_x_.as<float>(), 512, 16);
        run_transformer_devoff(mimi_layers_, MIMI_LAYERS, mimi_k_, mimi_v_,
                               d_x_.as<float>(), 16, MIMI_DIM, MIMI_HEADS, MIMI_FFN,
                               d_mimi_offset_.as<int>(), MIMI_MAX_SEQ, MIMI_CONTEXT);
        add_int_scalar_kernel<<<1, 1, 0, stream_>>>(d_mimi_offset_.as<int>(), 16);
        transpose_2d_kernel<<<(512 * 16 + 255) / 256, 256, 0, stream_>>>(d_x_.as<float>(), d_mimi_a_.as<float>(), 16, 512);

        run_conv1d(dec_c0_, d_mimi_a_.as<float>(), &st_c0_prev_, d_mimi_b_.as<float>(), 16);
        elu_f32_kernel<<<(512 * 16 + 255) / 256, 256, 0, stream_>>>(d_mimi_b_.as<float>(), 512 * 16);
        run_convtr1d(dec_up0_, d_mimi_b_.as<float>(), st_up0_p_, d_mimi_a_.as<float>(), 16);
        CUDA_CHECK(cudaMemcpyAsync(d_mimi_res_.ptr, d_mimi_a_.ptr, 256 * 96 * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        elu_f32_kernel<<<(256 * 96 + 255) / 256, 256, 0, stream_>>>(d_mimi_res_.as<float>(), 256 * 96);
        run_conv1d(dec_r0a_, d_mimi_res_.as<float>(), &st_r0a_prev_, d_mimi_b_.as<float>(), 96);
        elu_f32_kernel<<<(128 * 96 + 255) / 256, 256, 0, stream_>>>(d_mimi_b_.as<float>(), 128 * 96);
        run_conv1d(dec_r0b_, d_mimi_b_.as<float>(), nullptr, d_mimi_c_.as<float>(), 96);
        add_vec_f32_kernel<<<(256 * 96 + 255) / 256, 256, 0, stream_>>>(d_mimi_a_.as<float>(), d_mimi_c_.as<float>(), 256 * 96);

        elu_f32_kernel<<<(256 * 96 + 255) / 256, 256, 0, stream_>>>(d_mimi_a_.as<float>(), 256 * 96);
        run_convtr1d(dec_up1_, d_mimi_a_.as<float>(), st_up1_p_, d_mimi_b_.as<float>(), 96);
        CUDA_CHECK(cudaMemcpyAsync(d_mimi_res_.ptr, d_mimi_b_.ptr, 128 * 480 * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        elu_f32_kernel<<<(128 * 480 + 255) / 256, 256, 0, stream_>>>(d_mimi_res_.as<float>(), 128 * 480);
        run_conv1d(dec_r1a_, d_mimi_res_.as<float>(), &st_r1a_prev_, d_mimi_a_.as<float>(), 480);
        elu_f32_kernel<<<(64 * 480 + 255) / 256, 256, 0, stream_>>>(d_mimi_a_.as<float>(), 64 * 480);
        run_conv1d(dec_r1b_, d_mimi_a_.as<float>(), nullptr, d_mimi_c_.as<float>(), 480);
        add_vec_f32_kernel<<<(128 * 480 + 255) / 256, 256, 0, stream_>>>(d_mimi_b_.as<float>(), d_mimi_c_.as<float>(), 128 * 480);

        elu_f32_kernel<<<(128 * 480 + 255) / 256, 256, 0, stream_>>>(d_mimi_b_.as<float>(), 128 * 480);
        run_convtr1d(dec_up2_, d_mimi_b_.as<float>(), st_up2_p_, d_mimi_a_.as<float>(), 480);
        CUDA_CHECK(cudaMemcpyAsync(d_mimi_res_.ptr, d_mimi_a_.ptr, 64 * 1920 * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        elu_f32_kernel<<<(64 * 1920 + 255) / 256, 256, 0, stream_>>>(d_mimi_res_.as<float>(), 64 * 1920);
        run_conv1d(dec_r2a_, d_mimi_res_.as<float>(), &st_r2a_prev_, d_mimi_b_.as<float>(), 1920);
        elu_f32_kernel<<<(32 * 1920 + 255) / 256, 256, 0, stream_>>>(d_mimi_b_.as<float>(), 32 * 1920);
        run_conv1d(dec_r2b_, d_mimi_b_.as<float>(), nullptr, d_mimi_c_.as<float>(), 1920);
        add_vec_f32_kernel<<<(64 * 1920 + 255) / 256, 256, 0, stream_>>>(d_mimi_a_.as<float>(), d_mimi_c_.as<float>(), 64 * 1920);

        elu_f32_kernel<<<(64 * 1920 + 255) / 256, 256, 0, stream_>>>(d_mimi_a_.as<float>(), 64 * 1920);
        run_conv1d(dec_out_, d_mimi_a_.as<float>(), &st_out_prev_, d_mimi_pcm_.as<float>(), 1920);
        convtr_flip_ = saved_flip;
    }

    void ensure_step_graphs() {
        if (step_graph_exec_[0]) return;
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        for (int f = 0; f < 2; ++f) {
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            record_one_frame_step(f);
            CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&step_graph_exec_[f], g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
        }
    }

    void step_flow_lm(bool is_bos, float* host_eos_logit) {
        // 1. Project input latent (or bos_emb) [32] -> [1024]
        if (is_bos) {
            bf16_to_f32_kernel<<<1, 32, 0, stream_>>>(bos_emb_.as<__nv_bfloat16>(), d_next_latent_.as<float>(), FLM_LDIM);
        }
        linear_bf16(cublas_, stream_, d_next_latent_.as<float>(),
                    input_linear_w_.as<__nv_bfloat16>(), nullptr,
                    d_x_.as<float>(), nullptr, 1, FLM_DIM, FLM_LDIM);

        // 2. Run 6-layer FlowLM transformer (T=1)
        run_transformer(flm_layers_, FLM_LAYERS, flm_k_, flm_v_,
                        d_x_.as<float>(), 1, FLM_DIM, FLM_HEADS, FLM_FFN,
                        flm_offset_, FLM_MAX_SEQ, 0);
        flm_offset_ += 1;

        // 3. out_norm + out_eos
        layernorm_f32_kernel<<<1, 256, 0, stream_>>>(
            d_x_.as<float>(), out_norm_w_.as<__nv_bfloat16>(), out_norm_b_.as<__nv_bfloat16>(),
            d_ln_.as<float>(), FLM_DIM, 1e-5f);
        linear_bf16(cublas_, stream_, d_ln_.as<float>(),
                    out_eos_w_.as<__nv_bfloat16>(), out_eos_b_.as<__nv_bfloat16>(),
                    d_eos_out_.as<float>(), nullptr, 1, 1, FLM_DIM);
        if (host_eos_logit) {
            CUDA_CHECK(cudaMemcpyAsync(host_eos_logit, d_eos_out_.ptr, sizeof(float), cudaMemcpyDeviceToHost, stream_));
        }

        // 4. FlowNet (SimpleMLPAdaLN, 1-step LSD: next_latent = noise + flow_dir)
        linear_bf16(cublas_, stream_, d_noise_.as<float>(),
                    flow_in_w_.as<__nv_bfloat16>(), flow_in_b_.as<__nv_bfloat16>(),
                    d_flow_x_.as<float>(), nullptr, 1, FLOW_DIM, FLM_LDIM);
        linear_bf16(cublas_, stream_, d_ln_.as<float>(),
                    flow_cond_w_.as<__nv_bfloat16>(), flow_cond_b_.as<__nv_bfloat16>(),
                    d_flow_y_.as<float>(), nullptr, 1, FLOW_DIM, FLM_DIM);
        add_vec_f32_kernel<<<2, 256, 0, stream_>>>(d_flow_y_.as<float>(), d_time_emb_01_.as<float>(), FLOW_DIM);
        silu_f32_kernel<<<2, 256, 0, stream_>>>(d_flow_y_.as<float>(), d_flow_y_silu_.as<float>(), FLOW_DIM);

        for (int b = 0; b < FLOW_DEPTH; ++b) {
            linear_bf16(cublas_, stream_, d_flow_y_silu_.as<float>(),
                        res_blocks_[b].adaln_w.as<__nv_bfloat16>(), res_blocks_[b].adaln_b.as<__nv_bfloat16>(),
                        d_flow_mod_.as<float>(), nullptr, 1, 3 * FLOW_DIM, FLOW_DIM);
            layernorm_f32_kernel<<<1, 256, 0, stream_>>>(
                d_flow_x_.as<float>(), res_blocks_[b].in_ln_w.as<__nv_bfloat16>(), res_blocks_[b].in_ln_b.as<__nv_bfloat16>(),
                d_flow_ln_.as<float>(), FLOW_DIM, 1e-6f);
            adaln_modulate_kernel<<<2, 256, 0, stream_>>>(d_flow_ln_.as<float>(), d_flow_mod_.as<float>(), d_flow_h_.as<float>(), FLOW_DIM);
            linear_bf16(cublas_, stream_, d_flow_h_.as<float>(),
                        res_blocks_[b].mlp0_w.as<__nv_bfloat16>(), res_blocks_[b].mlp0_b.as<__nv_bfloat16>(),
                        d_flow_h2_.as<float>(), nullptr, 1, FLOW_DIM, FLOW_DIM);
            silu_f32_kernel<<<2, 256, 0, stream_>>>(d_flow_h2_.as<float>(), d_flow_h_.as<float>(), FLOW_DIM);
            linear_bf16(cublas_, stream_, d_flow_h_.as<float>(),
                        res_blocks_[b].mlp2_w.as<__nv_bfloat16>(), res_blocks_[b].mlp2_b.as<__nv_bfloat16>(),
                        d_flow_h2_.as<float>(), nullptr, 1, FLOW_DIM, FLOW_DIM);
            adaln_gate_residual_kernel<<<2, 256, 0, stream_>>>(d_flow_x_.as<float>(), d_flow_h2_.as<float>(), d_flow_mod_.as<float>(), FLOW_DIM);
        }

        // FinalLayer (non-affine LayerNorm eps=1e-6)
        linear_bf16(cublas_, stream_, d_flow_y_silu_.as<float>(),
                    flow_final_adaln_w_.as<__nv_bfloat16>(), flow_final_adaln_b_.as<__nv_bfloat16>(),
                    d_flow_mod_.as<float>(), nullptr, 1, 2 * FLOW_DIM, FLOW_DIM);
        layernorm_f32_kernel<<<1, 256, 0, stream_>>>(
            d_flow_x_.as<float>(), nullptr, nullptr, d_flow_ln_.as<float>(), FLOW_DIM, 1e-6f);
        adaln_modulate_kernel<<<2, 256, 0, stream_>>>(d_flow_ln_.as<float>(), d_flow_mod_.as<float>(), d_flow_h_.as<float>(), FLOW_DIM);
        linear_bf16(cublas_, stream_, d_flow_h_.as<float>(),
                    flow_final_lin_w_.as<__nv_bfloat16>(), flow_final_lin_b_.as<__nv_bfloat16>(),
                    d_next_latent_.as<float>(), nullptr, 1, FLM_LDIM, FLOW_DIM);
        // 1-step LSD: next_latent = noise + flow_dir
        add_vec_f32_kernel<<<1, 32, 0, stream_>>>(d_next_latent_.as<float>(), d_noise_.as<float>(), FLM_LDIM);
    }

    void run_conv1d(const Conv1dW& c, const float* x, GpuBuf* prev, float* y, int T) {
        int tot = c.C_out * T;
        streaming_conv1d_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
            x, prev ? prev->as<float>() : nullptr,
            c.w.as<__nv_bfloat16>(), c.b.as<__nv_bfloat16>(),
            y, c.C_in, c.C_out, T, c.K);
        if (prev && c.K > 1) {
            int p_tot = c.C_in * (c.K - 1);
            update_conv1d_prev_kernel<<<(p_tot + 255) / 256, 256, 0, stream_>>>(
                x, prev->as<float>(), c.C_in, T, c.K - 1);
        }
    }

    void run_convtr1d(const ConvTr1dW& c, const float* x, GpuBuf partials[2], float* y, int T) {
        int cur = convtr_flip_;
        int nxt = 1 - cur;
        int Y_len = T * c.S + (c.K - c.S);
        int tot = c.C_out * Y_len;
        streaming_convtr1d_safe_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
            x, partials[cur].as<float>(), partials[nxt].as<float>(),
            c.w.as<__nv_bfloat16>(), c.b.as<__nv_bfloat16>(),
            y, c.C_in, c.C_out, T, c.K, c.S, c.groups);
    }

    void step_mimi_decode() {
        // 1. Unnormalize latent & quantizer output_proj: [32] -> [512, 1]
        unnorm_latent_kernel<<<1, 32, 0, stream_>>>(
            d_next_latent_.as<float>(), emb_std_.as<__nv_bfloat16>(), emb_mean_.as<__nv_bfloat16>(),
            d_lat_unnorm_.as<float>(), FLM_LDIM);
        linear_bf16(cublas_, stream_, d_lat_unnorm_.as<float>(),
                    mimi_qproj_w_.as<__nv_bfloat16>(), nullptr,
                    d_mimi_a_.as<float>(), nullptr, 1, 512, 32);

        // 2. Depthwise upsample: [512, 1] -> [512, 16]
        run_convtr1d(mimi_upsample_, d_mimi_a_.as<float>(), st_upsample_p_, d_mimi_b_.as<float>(), 1);

        // 3. Mimi decoder_transformer (2 layers, T=16, D=512, H=8, context=250)
        // Transpose [512, 16] -> [16, 512]
        transpose_2d_kernel<<<(512 * 16 + 255) / 256, 256, 0, stream_>>>(d_mimi_b_.as<float>(), d_x_.as<float>(), 512, 16);
        run_transformer(mimi_layers_, MIMI_LAYERS, mimi_k_, mimi_v_,
                        d_x_.as<float>(), 16, MIMI_DIM, MIMI_HEADS, MIMI_FFN,
                        mimi_offset_, MIMI_MAX_SEQ, MIMI_CONTEXT);
        mimi_offset_ += 16;
        // Transpose back [16, 512] -> [512, 16]
        transpose_2d_kernel<<<(512 * 16 + 255) / 256, 256, 0, stream_>>>(d_x_.as<float>(), d_mimi_a_.as<float>(), 16, 512);

        // 4. SEANetDecoder:
        // model.0: Conv1d(512->512, k=7), T=16
        run_conv1d(dec_c0_, d_mimi_a_.as<float>(), &st_c0_prev_, d_mimi_b_.as<float>(), 16);
        // model.1: ELU
        elu_f32_kernel<<<(512 * 16 + 255) / 256, 256, 0, stream_>>>(d_mimi_b_.as<float>(), 512 * 16);
        // model.2: ConvTr1d(512->256, k=12, s=6), T=16 -> 96
        run_convtr1d(dec_up0_, d_mimi_b_.as<float>(), st_up0_p_, d_mimi_a_.as<float>(), 16);
        // model.3: ResBlock(256->128->256), T=96
        CUDA_CHECK(cudaMemcpyAsync(d_mimi_res_.ptr, d_mimi_a_.ptr, 256 * 96 * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        elu_f32_kernel<<<(256 * 96 + 255) / 256, 256, 0, stream_>>>(d_mimi_res_.as<float>(), 256 * 96);
        run_conv1d(dec_r0a_, d_mimi_res_.as<float>(), &st_r0a_prev_, d_mimi_b_.as<float>(), 96);
        elu_f32_kernel<<<(128 * 96 + 255) / 256, 256, 0, stream_>>>(d_mimi_b_.as<float>(), 128 * 96);
        run_conv1d(dec_r0b_, d_mimi_b_.as<float>(), nullptr, d_mimi_c_.as<float>(), 96);
        add_vec_f32_kernel<<<(256 * 96 + 255) / 256, 256, 0, stream_>>>(d_mimi_a_.as<float>(), d_mimi_c_.as<float>(), 256 * 96);

        // model.4: ELU + model.5: ConvTr1d(256->128, k=10, s=5), T=96 -> 480
        elu_f32_kernel<<<(256 * 96 + 255) / 256, 256, 0, stream_>>>(d_mimi_a_.as<float>(), 256 * 96);
        run_convtr1d(dec_up1_, d_mimi_a_.as<float>(), st_up1_p_, d_mimi_b_.as<float>(), 96);
        // model.6: ResBlock(128->64->128), T=480
        CUDA_CHECK(cudaMemcpyAsync(d_mimi_res_.ptr, d_mimi_b_.ptr, 128 * 480 * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        elu_f32_kernel<<<(128 * 480 + 255) / 256, 256, 0, stream_>>>(d_mimi_res_.as<float>(), 128 * 480);
        run_conv1d(dec_r1a_, d_mimi_res_.as<float>(), &st_r1a_prev_, d_mimi_a_.as<float>(), 480);
        elu_f32_kernel<<<(64 * 480 + 255) / 256, 256, 0, stream_>>>(d_mimi_a_.as<float>(), 64 * 480);
        run_conv1d(dec_r1b_, d_mimi_a_.as<float>(), nullptr, d_mimi_c_.as<float>(), 480);
        add_vec_f32_kernel<<<(128 * 480 + 255) / 256, 256, 0, stream_>>>(d_mimi_b_.as<float>(), d_mimi_c_.as<float>(), 128 * 480);

        // model.7: ELU + model.8: ConvTr1d(128->64, k=8, s=4), T=480 -> 1920
        elu_f32_kernel<<<(128 * 480 + 255) / 256, 256, 0, stream_>>>(d_mimi_b_.as<float>(), 128 * 480);
        run_convtr1d(dec_up2_, d_mimi_b_.as<float>(), st_up2_p_, d_mimi_a_.as<float>(), 480);
        // model.9: ResBlock(64->32->64), T=1920
        CUDA_CHECK(cudaMemcpyAsync(d_mimi_res_.ptr, d_mimi_a_.ptr, 64 * 1920 * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        elu_f32_kernel<<<(64 * 1920 + 255) / 256, 256, 0, stream_>>>(d_mimi_res_.as<float>(), 64 * 1920);
        run_conv1d(dec_r2a_, d_mimi_res_.as<float>(), &st_r2a_prev_, d_mimi_b_.as<float>(), 1920);
        elu_f32_kernel<<<(32 * 1920 + 255) / 256, 256, 0, stream_>>>(d_mimi_b_.as<float>(), 32 * 1920);
        run_conv1d(dec_r2b_, d_mimi_b_.as<float>(), nullptr, d_mimi_c_.as<float>(), 1920);
        add_vec_f32_kernel<<<(64 * 1920 + 255) / 256, 256, 0, stream_>>>(d_mimi_a_.as<float>(), d_mimi_c_.as<float>(), 64 * 1920);

        // model.10: ELU + model.11: Conv1d(64->1, k=3), T=1920
        elu_f32_kernel<<<(64 * 1920 + 255) / 256, 256, 0, stream_>>>(d_mimi_a_.as<float>(), 64 * 1920);
        run_conv1d(dec_out_, d_mimi_a_.as<float>(), &st_out_prev_, d_mimi_pcm_.as<float>(), 1920);

        // Flip double-buffered ConvTr1d partial states for next frame
        convtr_flip_ = 1 - convtr_flip_;
    }
};

inline void write_wav_pcm16(const std::string& path, const std::vector<float>& samples, int sr = 24000) {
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
