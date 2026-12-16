#pragma once
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err = (call);                                                        \
        if (err != cudaSuccess) {                                                        \
            throw std::runtime_error(std::string("CUDA error: ") +                       \
                                     cudaGetErrorString(err) + " at " + __FILE__ + ":" + \
                                     std::to_string(__LINE__));                          \
        }                                                                                \
    } while (0)

#define CUBLAS_CHECK(call)                                                               \
    do {                                                                                 \
        cublasStatus_t st = (call);                                                      \
        if (st != CUBLAS_STATUS_SUCCESS) {                                               \
            throw std::runtime_error("cuBLAS error " + std::to_string(int(st)) +         \
                                     " at " + __FILE__ + ":" + std::to_string(__LINE__));\
        }                                                                                \
    } while (0)

namespace ptts {

// ============================================================================
// Conversion helpers
// ============================================================================
__global__ void f32_to_bf16_kernel(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(in[i]);
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __bfloat162float(in[i]);
}

// ============================================================================
// Fast warp-reduced BF16-weight x FP32-input GEMV (T == 1, optional BF16 bias)
// W: [N, K] row-major BF16, x: [K] FP32, y: [N] FP32
// One warp (32 threads) per output row; vectorized __nv_bfloat162 loads when K%2==0.
// ============================================================================
__global__ void gemv_bf16_f32_kernel(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    float* __restrict__ y,
    int N, int K
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= N) return;

    const __nv_bfloat16* wrow = W + static_cast<size_t>(warp_id) * K;
    float acc = 0.0f;
    if ((K & 1) == 0) {
        int K2 = K >> 1;
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(wrow);
        const float2* x2 = reinterpret_cast<const float2*>(x);
        for (int i = lane; i < K2; i += 32) {
            float2 wf = __bfloat1622float2(w2[i]);
            float2 xf = x2[i];
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    } else {
        for (int i = lane; i < K; i += 32) {
            acc = fmaf(__bfloat162float(wrow[i]), x[i], acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, off);
    }
    if (lane == 0) {
        if (bias) acc += __bfloat162float(bias[warp_id]);
        y[warp_id] = acc;
    }
}

__global__ void add_bias_bf16_f32_kernel(float* __restrict__ y, const __nv_bfloat16* __restrict__ bias, int T, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < T * N) {
        y[idx] += __bfloat162float(bias[idx % N]);
    }
}

// Unified linear: y[T, N] = x[T, K] @ W[N, K]^T + bias[N]
// scratch_bf16 must have at least T * K elements when T > 1.
inline void linear_bf16(
    cublasHandle_t cublas, cudaStream_t stream,
    const float* x, const __nv_bfloat16* W, const __nv_bfloat16* bias,
    float* y, __nv_bfloat16* scratch_bf16,
    int T, int N, int K
) {
    if (T == 1) {
        constexpr int WARPS_PER_BLOCK = 8;
        int blocks = (N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        gemv_bf16_f32_kernel<<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(W, x, bias, y, N, K);
    } else {
        int n_in = T * K;
        f32_to_bf16_kernel<<<(n_in + 255) / 256, 256, 0, stream>>>(x, scratch_bf16, n_in);
        // Column-major cuBLAS: Y_col[N, T] = W_col[K, N]^T @ X_col[K, T]
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, T, K,
            &alpha,
            W, CUDA_R_16BF, K,
            scratch_bf16, CUDA_R_16BF, K,
            &beta,
            y, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ));
        if (bias) {
            int tot = T * N;
            add_bias_bf16_f32_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(y, bias, T, N);
        }
    }
}

// ============================================================================
// LayerNorm (1 block per token, 256 threads)
// ============================================================================
__global__ void layernorm_f32_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    float* __restrict__ y,
    int D, float eps
) {
    int t = blockIdx.x;
    const float* xr = x + static_cast<size_t>(t) * D;
    float* yr = y + static_cast<size_t>(t) * D;

    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) sum += xr[i];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) s_sum[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) s_sum[0] = v / D;
    }
    __syncthreads();
    float mean = s_sum[0];

    float sq = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = xr[i] - mean;
        sq += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    if (lane == 0) s_sq[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_sq[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) s_sq[0] = rsqrtf(v / D + eps);
    }
    __syncthreads();
    float inv_std = s_sq[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float val = (xr[i] - mean) * inv_std;
        if (w) val *= __bfloat162float(w[i]);
        if (b) val += __bfloat162float(b[i]);
        yr[i] = val;
    }
}

// ============================================================================
// Interleaved RoPE + KV cache write
// qkv: [T, 3 * H * D]
// q_out: [T, H, D]
// k_cache, v_cache: [max_seq, H, D] (written at ring/linear index (offset + t) % max_seq)
// ============================================================================
__global__ void rope_kv_write_kernel(
    const float* __restrict__ qkv,
    float* __restrict__ q_out,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    int T, int H, int D, int offset, int max_seq, float max_period
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = D >> 1;
    int total = T * H * half;
    if (idx >= total) return;

    int pair = idx % half;
    int tmp = idx / half;
    int h = tmp % H;
    int t = tmp / H;

    int hd = H * D;
    const float* row = qkv + static_cast<size_t>(t) * (3 * hd);
    const float* qr = row + h * D;
    const float* kr = row + hd + h * D;
    const float* vr = row + 2 * hd + h * D;

    float freq = expf(static_cast<float>(pair) * (-logf(max_period) * 2.0f / static_cast<float>(D)));
    float angle = static_cast<float>(offset + t) * freq;
    float c = cosf(angle);
    float s = sinf(angle);

    int d0 = 2 * pair;
    int d1 = d0 + 1;
    float q0 = qr[d0], q1 = qr[d1];
    float k0 = kr[d0], k1 = kr[d1];

    size_t q_idx = (static_cast<size_t>(t) * H + h) * D;
    q_out[q_idx + d0] = q0 * c - q1 * s;
    q_out[q_idx + d1] = q0 * s + q1 * c;

    int pos = (offset + t) % max_seq;
    size_t kv_idx = (static_cast<size_t>(pos) * H + h) * D;
    k_cache[kv_idx + d0] = k0 * c - k1 * s;
    k_cache[kv_idx + d1] = k0 * s + k1 * c;
    v_cache[kv_idx + d0] = vr[d0];
    v_cache[kv_idx + d1] = vr[d1];
}

// ============================================================================
// Causal SDPA (with optional sliding window `context` > 0)
// One block per (t, h), blockDim.x = 64 (one thread per head_dim element D=64!)
// q: [T, H, D], k_cache/v_cache: [max_seq, H, D], out: [T, H, D]
// ============================================================================
__global__ void causal_sdpa_d64_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    int T, int H, int offset, int max_seq, int context
) {
    constexpr int D = 64;
    int bh = blockIdx.x;
    int h = bh % H;
    int t = bh / H;
    int d = threadIdx.x; // 0..63

    float qv = q[(static_cast<size_t>(t) * H + h) * D + d];
    float scale = 0.125f; // 1 / sqrt(64)

    int q_pos = offset + t;
    int k_start = (context > 0 && q_pos - context + 1 > 0) ? (q_pos - context + 1) : 0;
    int k_end = q_pos; // inclusive

    __shared__ float s_dot[2];
    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc = 0.0f;

    int wid = d >> 5;
    int lane = d & 31;

    for (int kp = k_start; kp <= k_end; ++kp) {
        int slot = kp % max_seq;
        size_t kv_idx = (static_cast<size_t>(slot) * H + h) * D + d;
        float prod = qv * k_cache[kv_idx];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xffffffff, prod, off);
        if (lane == 0) s_dot[wid] = prod;
        __syncthreads();
        float score = (s_dot[0] + s_dot[1]) * scale;
        __syncthreads();

        float m_new = fmaxf(m_i, score);
        float exp_old = expf(m_i - m_new);
        float exp_cur = expf(score - m_new);
        acc = acc * exp_old + exp_cur * v_cache[kv_idx];
        l_i = l_i * exp_old + exp_cur;
        m_i = m_new;
    }
    out[(static_cast<size_t>(t) * H + h) * D + d] = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
}

// ============================================================================
// Device-offset versions of RoPE+KV and Causal SDPA for CUDA Graph capture!
// ============================================================================
__global__ void rope_kv_write_devoff_kernel(
    const float* __restrict__ qkv,
    float* __restrict__ q_out,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    int T, int H, int D, const int* __restrict__ d_offset, int max_seq, float max_period
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = D >> 1;
    int total = T * H * half;
    if (idx >= total) return;

    int offset = *d_offset;
    int pair = idx % half;
    int tmp = idx / half;
    int h = tmp % H;
    int t = tmp / H;

    int hd = H * D;
    const float* row = qkv + static_cast<size_t>(t) * (3 * hd);
    const float* qr = row + h * D;
    const float* kr = row + hd + h * D;
    const float* vr = row + 2 * hd + h * D;

    float freq = expf(static_cast<float>(pair) * (-logf(max_period) * 2.0f / static_cast<float>(D)));
    float angle = static_cast<float>(offset + t) * freq;
    float c = cosf(angle);
    float s = sinf(angle);

    int d0 = 2 * pair;
    int d1 = d0 + 1;
    float q0 = qr[d0], q1 = qr[d1];
    float k0 = kr[d0], k1 = kr[d1];

    size_t q_idx = (static_cast<size_t>(t) * H + h) * D;
    q_out[q_idx + d0] = q0 * c - q1 * s;
    q_out[q_idx + d1] = q0 * s + q1 * c;

    int pos = (offset + t) % max_seq;
    size_t kv_idx = (static_cast<size_t>(pos) * H + h) * D;
    k_cache[kv_idx + d0] = k0 * c - k1 * s;
    k_cache[kv_idx + d1] = k0 * s + k1 * c;
    v_cache[kv_idx + d0] = vr[d0];
    v_cache[kv_idx + d1] = vr[d1];
}

__global__ void causal_sdpa_d64_devoff_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    int T, int H, const int* __restrict__ d_offset, int max_seq, int context
) {
    constexpr int D = 64;
    int offset = *d_offset;
    int bh = blockIdx.x;
    int h = bh % H;
    int t = bh / H;
    int d = threadIdx.x;

    float qv = q[(static_cast<size_t>(t) * H + h) * D + d];
    float scale = 0.125f;

    int q_pos = offset + t;
    int k_start = (context > 0 && q_pos - context + 1 > 0) ? (q_pos - context + 1) : 0;
    int k_end = q_pos;

    __shared__ float s_dot[2];
    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc = 0.0f;

    int wid = d >> 5;
    int lane = d & 31;

    for (int kp = k_start; kp <= k_end; ++kp) {
        int slot = kp % max_seq;
        size_t kv_idx = (static_cast<size_t>(slot) * H + h) * D + d;
        float prod = qv * k_cache[kv_idx];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xffffffff, prod, off);
        if (lane == 0) s_dot[wid] = prod;
        __syncthreads();
        float score = (s_dot[0] + s_dot[1]) * scale;
        __syncthreads();

        float m_new = fmaxf(m_i, score);
        float exp_old = expf(m_i - m_new);
        float exp_cur = expf(score - m_new);
        acc = acc * exp_old + exp_cur * v_cache[kv_idx];
        l_i = l_i * exp_old + exp_cur;
        m_i = m_new;
    }
    out[(static_cast<size_t>(t) * H + h) * D + d] = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
}

__global__ void add_int_scalar_kernel(int* __restrict__ ptr, int delta) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *ptr += delta;
}

// ============================================================================
// Elementwise activations & residual / AdaLN ops
// ============================================================================
__global__ void gelu_tanh_f32_kernel(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        x[i] = 0.5f * v * (1.0f + tanhf(c));
    }
}

__global__ void silu_f32_kernel(const float* __restrict__ in, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = in[i];
        out[i] = v / (1.0f + expf(-v));
    }
}

__global__ void elu_f32_kernel(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        if (v < 0.0f) x[i] = expf(v) - 1.0f;
    }
}

__global__ void add_residual_scale_kernel(
    float* __restrict__ x,
    const float* __restrict__ upd,
    const __nv_bfloat16* __restrict__ scale, // optional LayerScale [D]
    int T, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < T * D) {
        float s = scale ? __bfloat162float(scale[idx % D]) : 1.0f;
        x[idx] += s * upd[idx];
    }
}

__global__ void add_vec_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// AdaLN modulate: out[i] = ln_x[i] * (1 + scale[i]) + shift[i]
// mod = [shift(D), scale(D), (optional gate(D))]
__global__ void adaln_modulate_kernel(
    const float* __restrict__ ln_x,
    const float* __restrict__ mod,
    float* __restrict__ out,
    int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        out[i] = ln_x[i] * (1.0f + mod[D + i]) + mod[i];
    }
}

__global__ void adaln_gate_residual_kernel(
    float* __restrict__ x,
    const float* __restrict__ h,
    const float* __restrict__ mod,
    int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        x[i] += mod[2 * D + i] * h[i];
    }
}

// Embedding lookup: out[t, D] = table[ids[t], D]
__global__ void embed_lookup_bf16_kernel(
    const __nv_bfloat16* __restrict__ table,
    const int32_t* __restrict__ ids,
    float* __restrict__ out,
    int T, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < T * D) {
        int t = idx / D;
        int d = idx % D;
        out[idx] = __bfloat162float(table[static_cast<size_t>(ids[t]) * D + d]);
    }
}

// Unnormalize latent: out[i] = x[i] * std[i] + mean[i]
__global__ void unnorm_latent_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ std_w,
    const __nv_bfloat16* __restrict__ mean_w,
    float* __restrict__ out,
    int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        out[i] = x[i] * __bfloat162float(std_w[i]) + __bfloat162float(mean_w[i]);
    }
}

// Transpose [C, T] <-> [T, C]
__global__ void transpose_2d_kernel(const float* __restrict__ in, float* __restrict__ out, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        int r = idx / cols;
        int c = idx % cols;
        out[c * rows + r] = in[idx];
    }
}

// ============================================================================
// Mimi StreamingConv1d (stride=1, dilation=1, pad_mode='constant')
// x: [C_in, T], prev: [C_in, K-1], w: [C_out, C_in, K] BF16, b: [C_out] BF16, y: [C_out, T]
// ============================================================================
__global__ void streaming_conv1d_kernel(
    const float* __restrict__ x,
    const float* __restrict__ prev,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    float* __restrict__ y,
    int C_in, int C_out, int T, int K
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C_out * T) return;
    int t = idx % T;
    int co = idx / T;
    int TP = K - 1;

    float acc = b ? __bfloat162float(b[co]) : 0.0f;
    const __nv_bfloat16* wco = w + static_cast<size_t>(co) * C_in * K;
    for (int ci = 0; ci < C_in; ++ci) {
        const float* xci = x + static_cast<size_t>(ci) * T;
        const float* pci = prev ? (prev + static_cast<size_t>(ci) * TP) : nullptr;
        const __nv_bfloat16* wci = wco + static_cast<size_t>(ci) * K;
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            int pos = t + k - TP; // virtual index into [prev, x] shifted by -TP
            float xv = (pos < 0) ? pci[pos + TP] : xci[pos];
            acc = fmaf(xv, __bfloat162float(wci[k]), acc);
        }
    }
    y[idx] = acc;
}

__global__ void update_conv1d_prev_kernel(
    const float* __restrict__ x,
    float* __restrict__ prev,
    int C_in, int T, int TP
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C_in * TP) return;
    int p = idx % TP;
    int ci = idx / TP;
    // New prev[p] is the (T - TP + p)-th element of [old_prev, x]
    int src_pos = T - TP + p;
    if (src_pos >= 0) {
        prev[idx] = x[static_cast<size_t>(ci) * T + src_pos];
    } else {
        // Shift old prev left by T (only when T < TP)
        prev[idx] = prev[static_cast<size_t>(ci) * TP + (TP + src_pos)];
    }
}

// ============================================================================
// Mimi StreamingConvTranspose1d
// x: [C_in, T], partial: [C_out, PT] (PT = K - S), w: [C_in, C_out/groups, K] BF16, b: [C_out] BF16
// y_out: [C_out, T * S]
// Supports both groups == 1 and depthwise groups == C_in (mimi.upsample).
// ============================================================================
__global__ void streaming_convtr1d_kernel(
    const float* __restrict__ x,
    float* __restrict__ partial,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    float* __restrict__ y_out,
    int C_in, int C_out, int T, int K, int S, int groups
) {
    int PT = K - S;
    int Y_len = T * S + PT;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C_out * Y_len) return;
    int ty = idx % Y_len;
    int co = idx / Y_len;

    float bias_val = b ? __bfloat162float(b[co]) : 0.0f;
    float acc = bias_val;

    // ConvTranspose1d: y[co, ty] = bias[co] + sum_{ci, tx, k : tx*S + k == ty} x[ci, tx] * w[ci, co_local, k]
    int tx_min = (ty - K + 1 + S - 1) / S;
    if (tx_min < 0) tx_min = 0;
    int tx_max = ty / S;
    if (tx_max >= T) tx_max = T - 1;

    if (groups == C_in) {
        // Depthwise: ci == co, w shape [C_in, 1, K]
        const float* xci = x + static_cast<size_t>(co) * T;
        const __nv_bfloat16* wci = w + static_cast<size_t>(co) * K;
        for (int tx = tx_min; tx <= tx_max; ++tx) {
            int k = ty - tx * S;
            acc = fmaf(xci[tx], __bfloat162float(wci[k]), acc);
        }
    } else {
        // Full (groups == 1): w shape [C_in, C_out, K]
        for (int ci = 0; ci < C_in; ++ci) {
            const float* xci = x + static_cast<size_t>(ci) * T;
            const __nv_bfloat16* wci = w + (static_cast<size_t>(ci) * C_out + co) * K;
            for (int tx = tx_min; tx <= tx_max; ++tx) {
                int k = ty - tx * S;
                acc = fmaf(xci[tx], __bfloat162float(wci[k]), acc);
            }
        }
    }

    // Overlap-add from previous chunk's partial[0..PT) into y[0..PT)
    if (ty < PT) {
        acc += partial[static_cast<size_t>(co) * PT + ty];
    }
    if (ty < T * S) {
        y_out[static_cast<size_t>(co) * (T * S) + ty] = acc;
    }
    // Wait: we must NOT overwrite partial[0..PT) before threads with ty < PT read it!
    // Write new partial into a separate buffer or use two-phase kernel when T*S < PT.
    // For all Mimi layers: T*S >= 16 while PT <= 16 (and for upsample T=1, S=16, PT=16, T*S == PT!).
    // So ty >= T*S writes to partial_next safely when we pass partial_next separately or swap!
}

// Two-buffer safe StreamingConvTranspose1d (reads partial_in, writes y_out and partial_out)
__global__ void streaming_convtr1d_safe_kernel(
    const float* __restrict__ x,
    const float* __restrict__ partial_in,
    float* __restrict__ partial_out,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    float* __restrict__ y_out,
    int C_in, int C_out, int T, int K, int S, int groups
) {
    int PT = K - S;
    int Y_len = T * S + PT;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C_out * Y_len) return;
    int ty = idx % Y_len;
    int co = idx / Y_len;

    float bias_val = b ? __bfloat162float(b[co]) : 0.0f;
    float acc = bias_val;

    int tx_min = (ty >= K - 1) ? ((ty - (K - 1) + S - 1) / S) : 0;
    int tx_max = ty / S;
    if (tx_max >= T) tx_max = T - 1;

    if (groups == C_in) {
        const float* xci = x + static_cast<size_t>(co) * T;
        const __nv_bfloat16* wci = w + static_cast<size_t>(co) * K;
        for (int tx = tx_min; tx <= tx_max; ++tx) {
            int k = ty - tx * S;
            acc = fmaf(xci[tx], __bfloat162float(wci[k]), acc);
        }
    } else {
        for (int ci = 0; ci < C_in; ++ci) {
            const float* xci = x + static_cast<size_t>(ci) * T;
            const __nv_bfloat16* wci = w + (static_cast<size_t>(ci) * C_out + co) * K;
            for (int tx = tx_min; tx <= tx_max; ++tx) {
                int k = ty - tx * S;
                acc = fmaf(xci[tx], __bfloat162float(wci[k]), acc);
            }
        }
    }

    if (ty < PT) {
        acc += partial_in[static_cast<size_t>(co) * PT + ty];
    }
    if (ty < T * S) {
        y_out[static_cast<size_t>(co) * (T * S) + ty] = acc;
    } else {
        partial_out[static_cast<size_t>(co) * PT + (ty - T * S)] = acc - bias_val;
    }
}

} // namespace ptts
