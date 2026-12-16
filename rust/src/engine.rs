use crate::safetensors::SafeTensors;
use crate::tokenizer::UnigramTokenizer;
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

// ============================================================================
// Lock-free spin-barrier thread pool (zero external crates, OpenMP-class latency)
// ============================================================================
type TaskFn = Box<dyn Fn(usize, usize) + Send + Sync>;

struct PoolShared {
    gen: AtomicU64,
    total: AtomicUsize,
    done: AtomicUsize,
    func_ptr: AtomicUsize, // raw pointer to Box<TaskFn> valid only while workers run
}

struct ThreadPool {
    n_threads: usize,
    shared: Arc<PoolShared>,
}

impl ThreadPool {
    fn new(n_threads: usize) -> Self {
        let n_threads = n_threads.clamp(1, 16);
        let shared = Arc::new(PoolShared {
            gen: AtomicU64::new(0),
            total: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            func_ptr: AtomicUsize::new(0),
        });
        for tid in 1..n_threads {
            let sh = Arc::clone(&shared);
            std::thread::spawn(move || {
                let mut last_gen = 0u64;
                loop {
                    let mut spins = 0u32;
                    let g = loop {
                        let cur = sh.gen.load(Ordering::Acquire);
                        if cur != last_gen { break cur; }
                        spins += 1;
                        if spins < 2000 { std::hint::spin_loop(); }
                        else { std::thread::yield_now(); }
                    };
                    last_gen = g;
                    let fp = sh.func_ptr.load(Ordering::Acquire);
                    if fp == 0 { break; }
                    let total = sh.total.load(Ordering::Relaxed);
                    let chunk = (total + n_threads - 1) / n_threads;
                    let start = (tid * chunk).min(total);
                    let end = ((tid + 1) * chunk).min(total);
                    if start < end {
                        let f = unsafe { &*(fp as *const TaskFn) };
                        f(start, end);
                    }
                    sh.done.fetch_add(1, Ordering::Release);
                }
            });
        }
        Self { n_threads, shared }
    }

    fn par_for<F>(&self, total: usize, f: F)
    where
        F: Fn(usize, usize) + Send + Sync,
    {
        if self.n_threads <= 1 || total < 64 {
            f(0, total);
            return;
        }
        // SAFETY: workers finish and increment `done` before `boxed` drops.
        let boxed: TaskFn =
            unsafe { std::mem::transmute::<Box<dyn Fn(usize, usize) + Send + Sync + '_>, TaskFn>(Box::new(f)) };
        self.shared.done.store(0, Ordering::Relaxed);
        self.shared.total.store(total, Ordering::Relaxed);
        self.shared.func_ptr.store(&boxed as *const TaskFn as usize, Ordering::Release);
        self.shared.gen.fetch_add(1, Ordering::Release);

        // Main thread executes shard 0 directly!
        let chunk = (total + self.n_threads - 1) / self.n_threads;
        let end0 = chunk.min(total);
        if end0 > 0 { boxed(0, end0); }

        while self.shared.done.load(Ordering::Acquire) < self.n_threads - 1 {
            std::hint::spin_loop();
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.func_ptr.store(0, Ordering::Release);
        self.shared.gen.fetch_add(1, Ordering::Release);
    }
}

#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
impl<T> SendPtr<T> {
    #[inline(always)]
    unsafe fn add(self, off: usize) -> *mut T { self.0.add(off) }
}
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

// ============================================================================
// SIMD BF16 x FP32 dot product (AVX2+FMA on x86_64, NEON on aarch64)
// ============================================================================
#[inline(always)]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_bf16_avx2(w: &[u16], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let k = w.len();
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    while i + 16 <= k {
        let w0_16 = _mm_loadu_si128(wp.add(i) as *const __m128i);
        let w1_16 = _mm_loadu_si128(wp.add(i + 8) as *const __m128i);
        let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w0_16), 16));
        let w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w1_16), 16));
        let x0 = _mm256_loadu_ps(xp.add(i));
        let x1 = _mm256_loadu_ps(xp.add(i + 8));
        acc0 = _mm256_fmadd_ps(w0, x0, acc0);
        acc1 = _mm256_fmadd_ps(w1, x1, acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= k {
        let w0_16 = _mm_loadu_si128(wp.add(i) as *const __m128i);
        let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w0_16), 16));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(i)), acc0);
        i += 8;
    }
    let lo = _mm256_castps256_ps128(acc0);
    let hi = _mm256_extractf128_ps(acc0, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_hadd_ps(s, s);
    let s = _mm_hadd_ps(s, s);
    let mut sum = _mm_cvtss_f32(s);
    while i < k {
        sum += bf16_to_f32(*wp.add(i)) * *xp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_bf16_neon(w: &[u16], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let k = w.len();
    let mut i = 0usize;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    while i + 8 <= k {
        let w0_16 = vld1_u16(wp.add(i));
        let w1_16 = vld1_u16(wp.add(i + 4));
        let w0 = vreinterpretq_f32_u32(vshll_n_u16(w0_16, 16));
        let w1 = vreinterpretq_f32_u32(vshll_n_u16(w1_16, 16));
        acc0 = vfmaq_f32(acc0, w0, vld1q_f32(xp.add(i)));
        acc1 = vfmaq_f32(acc1, w1, vld1q_f32(xp.add(i + 4)));
        i += 8;
    }
    let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    while i < k {
        sum += bf16_to_f32(*wp.add(i)) * *xp.add(i);
        i += 1;
    }
    sum
}

#[inline(always)]
fn dot_bf16_f32(w: &[u16], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return unsafe { dot_bf16_avx2(w, x) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { dot_bf16_neon(w, x) };
    }
    #[allow(unreachable_code)]
    {
        let mut s = 0.0f32;
        for (&wi, &xi) in w.iter().zip(x.iter()) {
            s += bf16_to_f32(wi) * xi;
        }
        s
    }
}

fn layernorm(x: &[f32], w: Option<&[f32]>, b: Option<&[f32]>, y: &mut [f32], t_len: usize, d: usize, eps: f32) {
    for t in 0..t_len {
        let xr = &x[t * d..(t + 1) * d];
        let yr = &mut y[t * d..(t + 1) * d];
        let mean = xr.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
        let var = xr.iter().map(|&v| { let diff = v as f64 - mean; diff * diff }).sum::<f64>() / d as f64;
        let inv = 1.0f32 / (var as f32 + eps).sqrt();
        for i in 0..d {
            let mut v = (xr[i] - mean as f32) * inv;
            if let Some(ww) = w { v *= ww[i]; }
            if let Some(bb) = b { v += bb[i]; }
            yr[i] = v;
        }
    }
}

struct TransformerLayer {
    norm1_w: Vec<f32>, norm1_b: Vec<f32>,
    norm2_w: Vec<f32>, norm2_b: Vec<f32>,
    ls1: Vec<f32>, ls2: Vec<f32>,
    in_proj_w: Vec<u16>, out_proj_w: Vec<u16>,
    linear1_w: Vec<u16>, linear2_w: Vec<u16>,
}

struct ResBlock {
    in_ln_w: Vec<f32>, in_ln_b: Vec<f32>,
    mlp0_w: Vec<u16>, mlp0_b: Vec<f32>,
    mlp2_w: Vec<u16>, mlp2_b: Vec<f32>,
    adaln_w: Vec<u16>, adaln_b: Vec<f32>,
}

struct Conv1d {
    w: Vec<f32>, b: Vec<f32>,
    c_in: usize, c_out: usize, k: usize,
}

struct ConvTr1d {
    w: Vec<f32>, b: Vec<f32>,
    c_in: usize, c_out: usize, k: usize, s: usize, groups: usize,
}

struct VoicePrompt {
    prompt_len: usize,
    k: [Vec<f32>; 6],
    v: [Vec<f32>; 6],
}

// Simple xorshift64* + Box-Muller for zero-dependency Gaussian sampling
struct Rng {
    state: u64,
    spare: Option<f32>,
}

impl Rng {
    fn new(seed: u64) -> Self {
        let s = if seed == 0 {
            let t = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos() as u64;
            t ^ 0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        Self { state: if s == 0 { 1 } else { s }, spare: None }
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 + 0.5) / ((1u64 << 24) as f32)
    }
    fn normal(&mut self, std: f32) -> f32 {
        if let Some(v) = self.spare.take() {
            return v * std;
        }
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos() * std
    }
}

pub struct PocketTTSRustEngine {
    pool: ThreadPool,
    tok: UnigramTokenizer,
    voices: HashMap<String, VoicePrompt>,
    rope_freqs: [f32; 32],

    cond_embed_table: Vec<u16>,
    bos_emb: Vec<f32>,
    input_linear_w: Vec<u16>,
    out_norm_w: Vec<f32>,
    out_norm_b: Vec<f32>,
    out_eos_w: Vec<u16>,
    out_eos_b: Vec<f32>,
    emb_std: Vec<f32>,
    emb_mean: Vec<f32>,
    flm_layers: Vec<TransformerLayer>,

    flow_cond_w: Vec<u16>, flow_cond_b: Vec<f32>,
    flow_in_w: Vec<u16>, flow_in_b: Vec<f32>,
    res_blocks: Vec<ResBlock>,
    flow_final_adaln_w: Vec<u16>, flow_final_adaln_b: Vec<f32>,
    flow_final_lin_w: Vec<u16>, flow_final_lin_b: Vec<f32>,
    time_emb_01: Vec<f32>,

    mimi_qproj_w: Vec<u16>,
    mimi_upsample: ConvTr1d,
    mimi_layers: Vec<TransformerLayer>,
    dec_c0: Conv1d, dec_up0: ConvTr1d, dec_r0a: Conv1d, dec_r0b: Conv1d,
    dec_up1: ConvTr1d, dec_r1a: Conv1d, dec_r1b: Conv1d,
    dec_up2: ConvTr1d, dec_r2a: Conv1d, dec_r2b: Conv1d, dec_out: Conv1d,

    flm_offset: usize,
    mimi_offset: usize,
    flm_k: [Vec<f32>; 6],
    flm_v: [Vec<f32>; 6],
    mimi_k: [Vec<f32>; 2],
    mimi_v: [Vec<f32>; 2],

    st_upsample_p: Vec<f32>, st_c0_prev: Vec<f32>,
    st_up0_p: Vec<f32>, st_r0a_prev: Vec<f32>,
    st_up1_p: Vec<f32>, st_r1a_prev: Vec<f32>,
    st_up2_p: Vec<f32>, st_r2a_prev: Vec<f32>,
    st_out_prev: Vec<f32>,
}

impl PocketTTSRustEngine {
    pub const SAMPLE_RATE: usize = 24000;
    const FLM_DIM: usize = 1024;
    const FLM_HEADS: usize = 16;
    const FLM_FFN: usize = 4096;
    const FLM_LDIM: usize = 32;
    const FLM_MAX_SEQ: usize = 1024;
    const FLOW_DIM: usize = 512;
    const MIMI_DIM: usize = 512;
    const MIMI_HEADS: usize = 8;
    const MIMI_FFN: usize = 2048;
    const MIMI_CONTEXT: usize = 250;
    const MIMI_MAX_SEQ: usize = 256;
    const SAMPLES_PER_FRAME: usize = 1920;

    pub fn load<P: AsRef<Path>>(model_path: P, tok_path: P) -> Result<Self, String> {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let pool = ThreadPool::new(n_threads);
        let tok = UnigramTokenizer::load(tok_path)?;
        let st = SafeTensors::open(model_path)?;

        let mut flm_layers = Vec::with_capacity(6);
        for l in 0..6 {
            let p = format!("flow_lm.transformer.layers.{}.", l);
            flm_layers.push(TransformerLayer {
                norm1_w: st.read_f32(&(p.clone() + "norm1.weight"))?,
                norm1_b: st.read_f32(&(p.clone() + "norm1.bias"))?,
                norm2_w: st.read_f32(&(p.clone() + "norm2.weight"))?,
                norm2_b: st.read_f32(&(p.clone() + "norm2.bias"))?,
                ls1: Vec::new(),
                ls2: Vec::new(),
                in_proj_w: st.read_bf16(&(p.clone() + "self_attn.in_proj.weight"))?,
                out_proj_w: st.read_bf16(&(p.clone() + "self_attn.out_proj.weight"))?,
                linear1_w: st.read_bf16(&(p.clone() + "linear1.weight"))?,
                linear2_w: st.read_bf16(&(p.clone() + "linear2.weight"))?,
            });
        }

        let mut res_blocks = Vec::with_capacity(6);
        for b in 0..6 {
            let p = format!("flow_lm.flow_net.res_blocks.{}.", b);
            res_blocks.push(ResBlock {
                in_ln_w: st.read_f32(&(p.clone() + "in_ln.weight"))?,
                in_ln_b: st.read_f32(&(p.clone() + "in_ln.bias"))?,
                mlp0_w: st.read_bf16(&(p.clone() + "mlp.0.weight"))?,
                mlp0_b: st.read_f32(&(p.clone() + "mlp.0.bias"))?,
                mlp2_w: st.read_bf16(&(p.clone() + "mlp.2.weight"))?,
                mlp2_b: st.read_f32(&(p.clone() + "mlp.2.bias"))?,
                adaln_w: st.read_bf16(&(p.clone() + "adaLN_modulation.1.weight"))?,
                adaln_b: st.read_f32(&(p.clone() + "adaLN_modulation.1.bias"))?,
            });
        }

        let time_emb_01 = Self::precompute_time_embed_01(&st)?;

        let mut mimi_layers = Vec::with_capacity(2);
        for l in 0..2 {
            let p = format!("mimi.decoder_transformer.transformer.layers.{}.", l);
            mimi_layers.push(TransformerLayer {
                norm1_w: st.read_f32(&(p.clone() + "norm1.weight"))?,
                norm1_b: st.read_f32(&(p.clone() + "norm1.bias"))?,
                norm2_w: st.read_f32(&(p.clone() + "norm2.weight"))?,
                norm2_b: st.read_f32(&(p.clone() + "norm2.bias"))?,
                ls1: st.read_f32(&(p.clone() + "layer_scale_1.scale"))?,
                ls2: st.read_f32(&(p.clone() + "layer_scale_2.scale"))?,
                in_proj_w: st.read_bf16(&(p.clone() + "self_attn.in_proj.weight"))?,
                out_proj_w: st.read_bf16(&(p.clone() + "self_attn.out_proj.weight"))?,
                linear1_w: st.read_bf16(&(p.clone() + "linear1.weight"))?,
                linear2_w: st.read_bf16(&(p.clone() + "linear2.weight"))?,
            });
        }

        let load_conv = |p: &str, c_in, c_out, k| -> Result<Conv1d, String> {
            Ok(Conv1d {
                w: st.read_f32(&format!("{}.conv.weight", p))?,
                b: st.read_f32(&format!("{}.conv.bias", p))?,
                c_in, c_out, k,
            })
        };
        let load_convtr = |p: &str, c_in, c_out, k, s| -> Result<ConvTr1d, String> {
            Ok(ConvTr1d {
                w: st.read_f32(&format!("{}.convtr.weight", p))?,
                b: st.read_f32(&format!("{}.convtr.bias", p))?,
                c_in, c_out, k, s, groups: 1,
            })
        };

        let mut rope_freqs = [0.0f32; 32];
        for p in 0..32 {
            rope_freqs[p] = ((p as f32) * (-(10000.0f32.ln()) * 2.0 / 64.0)).exp();
        }

        Ok(Self {
            pool,
            tok,
            voices: HashMap::new(),
            rope_freqs,
            cond_embed_table: st.read_bf16("flow_lm.conditioner.embed.weight")?,
            bos_emb: st.read_f32("flow_lm.bos_emb")?,
            input_linear_w: st.read_bf16("flow_lm.input_linear.weight")?,
            out_norm_w: st.read_f32("flow_lm.out_norm.weight")?,
            out_norm_b: st.read_f32("flow_lm.out_norm.bias")?,
            out_eos_w: st.read_bf16("flow_lm.out_eos.weight")?,
            out_eos_b: st.read_f32("flow_lm.out_eos.bias")?,
            emb_std: st.read_f32("flow_lm.emb_std")?,
            emb_mean: st.read_f32("flow_lm.emb_mean")?,
            flm_layers,
            flow_cond_w: st.read_bf16("flow_lm.flow_net.cond_embed.weight")?,
            flow_cond_b: st.read_f32("flow_lm.flow_net.cond_embed.bias")?,
            flow_in_w: st.read_bf16("flow_lm.flow_net.input_proj.weight")?,
            flow_in_b: st.read_f32("flow_lm.flow_net.input_proj.bias")?,
            res_blocks,
            flow_final_adaln_w: st.read_bf16("flow_lm.flow_net.final_layer.adaLN_modulation.1.weight")?,
            flow_final_adaln_b: st.read_f32("flow_lm.flow_net.final_layer.adaLN_modulation.1.bias")?,
            flow_final_lin_w: st.read_bf16("flow_lm.flow_net.final_layer.linear.weight")?,
            flow_final_lin_b: st.read_f32("flow_lm.flow_net.final_layer.linear.bias")?,
            time_emb_01,
            mimi_qproj_w: st.read_bf16("mimi.quantizer.output_proj.weight")?,
            mimi_upsample: ConvTr1d {
                w: st.read_f32("mimi.upsample.convtr.convtr.weight")?,
                b: Vec::new(),
                c_in: 512, c_out: 512, k: 32, s: 16, groups: 512,
            },
            mimi_layers,
            dec_c0: load_conv("mimi.decoder.model.0", 512, 512, 7)?,
            dec_up0: load_convtr("mimi.decoder.model.2", 512, 256, 12, 6)?,
            dec_r0a: load_conv("mimi.decoder.model.3.block.1", 256, 128, 3)?,
            dec_r0b: load_conv("mimi.decoder.model.3.block.3", 128, 256, 1)?,
            dec_up1: load_convtr("mimi.decoder.model.5", 256, 128, 10, 5)?,
            dec_r1a: load_conv("mimi.decoder.model.6.block.1", 128, 64, 3)?,
            dec_r1b: load_conv("mimi.decoder.model.6.block.3", 64, 128, 1)?,
            dec_up2: load_convtr("mimi.decoder.model.8", 128, 64, 8, 4)?,
            dec_r2a: load_conv("mimi.decoder.model.9.block.1", 64, 32, 3)?,
            dec_r2b: load_conv("mimi.decoder.model.9.block.3", 32, 64, 1)?,
            dec_out: load_conv("mimi.decoder.model.11", 64, 1, 3)?,
            flm_offset: 0,
            mimi_offset: 0,
            flm_k: std::array::from_fn(|_| vec![0.0f32; Self::FLM_MAX_SEQ * Self::FLM_DIM]),
            flm_v: std::array::from_fn(|_| vec![0.0f32; Self::FLM_MAX_SEQ * Self::FLM_DIM]),
            mimi_k: std::array::from_fn(|_| vec![0.0f32; Self::MIMI_MAX_SEQ * Self::MIMI_DIM]),
            mimi_v: std::array::from_fn(|_| vec![0.0f32; Self::MIMI_MAX_SEQ * Self::MIMI_DIM]),
            st_upsample_p: Vec::new(), st_c0_prev: Vec::new(),
            st_up0_p: Vec::new(), st_r0a_prev: Vec::new(),
            st_up1_p: Vec::new(), st_r1a_prev: Vec::new(),
            st_up2_p: Vec::new(), st_r2a_prev: Vec::new(),
            st_out_prev: Vec::new(),
        })
    }

    fn precompute_time_embed_01(st: &SafeTensors) -> Result<Vec<f32>, String> {
        let run_te = |idx: usize, t_val: f32| -> Result<Vec<f32>, String> {
            let p = format!("flow_lm.flow_net.time_embed.{}.", idx);
            let freqs = st.read_f32(&(p.clone() + "freqs"))?;
            let w0 = st.read_f32(&(p.clone() + "mlp.0.weight"))?;
            let b0 = st.read_f32(&(p.clone() + "mlp.0.bias"))?;
            let w2 = st.read_f32(&(p.clone() + "mlp.2.weight"))?;
            let b2 = st.read_f32(&(p.clone() + "mlp.2.bias"))?;
            let alpha = st.read_f32(&(p.clone() + "mlp.3.alpha"))?;
            let mut emb = vec![0.0f32; 256];
            for i in 0..128 {
                emb[i] = (t_val * freqs[i]).cos();
                emb[128 + i] = (t_val * freqs[i]).sin();
            }
            let mut h1 = vec![0.0f32; 512];
            for r in 0..512 {
                let mut acc = b0[r];
                for c in 0..256 { acc += w0[r * 256 + c] * emb[c]; }
                h1[r] = acc / (1.0 + (-acc).exp());
            }
            let mut h2 = vec![0.0f32; 512];
            let mut mean = 0.0f64;
            for r in 0..512 {
                let mut acc = b2[r];
                for c in 0..512 { acc += w2[r * 512 + c] * h1[c]; }
                h2[r] = acc;
                mean += acc as f64;
            }
            mean /= 512.0;
            let var: f64 = h2.iter().map(|&v| { let d = v as f64 - mean; d * d }).sum::<f64>() / 511.0;
            let inv = 1.0f32 / (var as f32 + 1e-5).sqrt();
            for r in 0..512 { h2[r] = h2[r] * inv * alpha[r]; }
            Ok(h2)
        };
        let e0 = run_te(0, 0.0)?;
        let e1 = run_te(1, 1.0)?;
        Ok((0..512).map(|i| 0.5 * (e0[i] + e1[i])).collect())
    }

    pub fn load_voice<P: AsRef<Path>>(&mut self, name: &str, path: P) -> Result<(), String> {
        let vst = SafeTensors::open(path)?;
        let prompt_len = vst.read_i64_scalar("transformer.layers.0.self_attn/offset")? as usize;
        let mut ks = Vec::with_capacity(6);
        let mut vs = Vec::with_capacity(6);
        for l in 0..6 {
            let data = vst.read_f32(&format!("transformer.layers.{}.self_attn/cache", l))?;
            let half = data.len() / 2;
            ks.push(data[..half].to_vec());
            vs.push(data[half..].to_vec());
        }
        self.voices.insert(name.to_string(), VoicePrompt {
            prompt_len,
            k: ks.try_into().unwrap(),
            v: vs.try_into().unwrap(),
        });
        Ok(())
    }

    pub fn list_voices(&self) -> Vec<String> {
        let mut out: Vec<String> = self.voices.keys().cloned().collect();
        out.sort();
        out
    }

    pub fn has_voice(&self, name: &str) -> bool {
        self.voices.contains_key(name)
    }

    fn linear_bf16(&self, x: &[f32], w: &[u16], bias: Option<&[f32]>, y: &mut [f32], t_len: usize, n: usize, k: usize) {
        let yp = SendPtr(y.as_mut_ptr());
        if t_len == 1 {
            self.pool.par_for(n, |start, end| {
                for row in start..end {
                    let mut v = dot_bf16_f32(&w[row * k..(row + 1) * k], x);
                    if let Some(b) = bias { v += b[row]; }
                    unsafe { *yp.add(row) = v; }
                }
            });
        } else {
            self.pool.par_for(t_len * n, |start, end| {
                for idx in start..end {
                    let t = idx / n;
                    let row = idx % n;
                    let mut v = dot_bf16_f32(&w[row * k..(row + 1) * k], &x[t * k..(t + 1) * k]);
                    if let Some(b) = bias { v += b[row]; }
                    unsafe { *yp.add(idx) = v; }
                }
            });
        }
    }

    fn reset_states(&mut self, voice_name: &str) -> Result<(), String> {
        let vp = self.voices.get(voice_name)
            .ok_or_else(|| format!("Unknown voice: {}", voice_name))?;
        self.flm_offset = vp.prompt_len;
        for l in 0..6 {
            let n = vp.k[l].len();
            self.flm_k[l][..n].copy_from_slice(&vp.k[l]);
            self.flm_v[l][..n].copy_from_slice(&vp.v[l]);
        }
        self.mimi_offset = 0;
        self.st_upsample_p.clear(); self.st_upsample_p.resize(512 * 16, 0.0);
        self.st_c0_prev.clear(); self.st_c0_prev.resize(512 * 6, 0.0);
        self.st_up0_p.clear(); self.st_up0_p.resize(256 * 6, 0.0);
        self.st_r0a_prev.clear(); self.st_r0a_prev.resize(256 * 2, 0.0);
        self.st_up1_p.clear(); self.st_up1_p.resize(128 * 5, 0.0);
        self.st_r1a_prev.clear(); self.st_r1a_prev.resize(128 * 2, 0.0);
        self.st_up2_p.clear(); self.st_up2_p.resize(64 * 4, 0.0);
        self.st_r2a_prev.clear(); self.st_r2a_prev.resize(64 * 2, 0.0);
        self.st_out_prev.clear(); self.st_out_prev.resize(64 * 2, 0.0);
        Ok(())
    }

    fn run_transformer(
        &self,
        layers: &[TransformerLayer],
        k_cache: &mut [Vec<f32>],
        v_cache: &mut [Vec<f32>],
        x: &mut [f32],
        t_len: usize, d: usize, h_cnt: usize, ffn_dim: usize,
        offset: usize, max_seq: usize, context: usize,
    ) {
        let mut ln = vec![0.0f32; t_len * d];
        let mut qkv = vec![0.0f32; t_len * 3 * d];
        let mut q = vec![0.0f32; t_len * d];
        let mut attn = vec![0.0f32; t_len * d];
        let mut ffn = vec![0.0f32; t_len * ffn_dim];
        let mut upd = vec![0.0f32; t_len * d];
        const HD: usize = 64;

        for l in 0..layers.len() {
            layernorm(x, Some(&layers[l].norm1_w), Some(&layers[l].norm1_b), &mut ln, t_len, d, 1e-5);
            self.linear_bf16(&ln, &layers[l].in_proj_w, None, &mut qkv, t_len, 3 * d, d);

            for t in 0..t_len {
                let row = &qkv[t * 3 * d..(t + 1) * 3 * d];
                let pos = (offset + t) % max_seq;
                for h in 0..h_cnt {
                    let qr = &row[h * HD..(h + 1) * HD];
                    let kr = &row[d + h * HD..d + (h + 1) * HD];
                    let vr = &row[2 * d + h * HD..2 * d + (h + 1) * HD];
                    let qo = &mut q[(t * h_cnt + h) * HD..(t * h_cnt + h + 1) * HD];
                    let kc = &mut k_cache[l][(pos * h_cnt + h) * HD..(pos * h_cnt + h + 1) * HD];
                    let vc = &mut v_cache[l][(pos * h_cnt + h) * HD..(pos * h_cnt + h + 1) * HD];
                    for p in 0..32 {
                        let ang = (offset + t) as f32 * self.rope_freqs[p];
                        let (s, c) = ang.sin_cos();
                        let (d0, d1) = (2 * p, 2 * p + 1);
                        qo[d0] = qr[d0] * c - qr[d1] * s;
                        qo[d1] = qr[d0] * s + qr[d1] * c;
                        kc[d0] = kr[d0] * c - kr[d1] * s;
                        kc[d1] = kr[d0] * s + kr[d1] * c;
                        vc[d0] = vr[d0];
                        vc[d1] = vr[d1];
                    }
                }
            }

            let kc_ref: &[f32] = &k_cache[l];
            let vc_ref: &[f32] = &v_cache[l];
            let q_ref: &[f32] = &q;
            let attn_p = SendPtr(attn.as_mut_ptr());
            self.pool.par_for(t_len * h_cnt, |start, end| {
                let mut scores = [0.0f32; 1024];
                for bh in start..end {
                    let t = bh / h_cnt;
                    let h = bh % h_cnt;
                    let qv = &q_ref[bh * HD..(bh + 1) * HD];
                    let q_pos = offset + t;
                    let k_start = if context > 0 && q_pos + 1 > context { q_pos + 1 - context } else { 0 };
                    let len = q_pos - k_start + 1;
                    let mut max_s = -1e30f32;
                    for i in 0..len {
                        let slot = (k_start + i) % max_seq;
                        let kv = &kc_ref[(slot * h_cnt + h) * HD..(slot * h_cnt + h + 1) * HD];
                        let mut dot = 0.0f32;
                        for dd in 0..HD { dot += qv[dd] * kv[dd]; }
                        let sc = dot * 0.125;
                        scores[i] = sc;
                        if sc > max_s { max_s = sc; }
                    }
                    let mut sum_e = 0.0f32;
                    for i in 0..len { scores[i] = (scores[i] - max_s).exp(); sum_e += scores[i]; }
                    let inv_e = 1.0 / sum_e;
                    let mut acc = [0.0f32; HD];
                    for i in 0..len {
                        let w = scores[i] * inv_e;
                        let slot = (k_start + i) % max_seq;
                        let vv = &vc_ref[(slot * h_cnt + h) * HD..(slot * h_cnt + h + 1) * HD];
                        for dd in 0..HD { acc[dd] += w * vv[dd]; }
                    }
                    unsafe {
                        std::ptr::copy_nonoverlapping(acc.as_ptr(), attn_p.add(bh * HD), HD);
                    }
                }
            });

            self.linear_bf16(&attn, &layers[l].out_proj_w, None, &mut upd, t_len, d, d);
            let ls1 = if layers[l].ls1.is_empty() { None } else { Some(layers[l].ls1.as_slice()) };
            for i in 0..t_len * d { x[i] += ls1.map(|s| s[i % d]).unwrap_or(1.0) * upd[i]; }

            layernorm(x, Some(&layers[l].norm2_w), Some(&layers[l].norm2_b), &mut ln, t_len, d, 1e-5);
            self.linear_bf16(&ln, &layers[l].linear1_w, None, &mut ffn, t_len, ffn_dim, d);
            for v in ffn.iter_mut() {
                let x0 = *v;
                *v = 0.5 * x0 * (1.0 + (0.79788456f32 * (x0 + 0.044715f32 * x0 * x0 * x0)).tanh());
            }
            self.linear_bf16(&ffn, &layers[l].linear2_w, None, &mut upd, t_len, d, ffn_dim);
            let ls2 = if layers[l].ls2.is_empty() { None } else { Some(layers[l].ls2.as_slice()) };
            for i in 0..t_len * d { x[i] += ls2.map(|s| s[i % d]).unwrap_or(1.0) * upd[i]; }
        }
    }

    fn prefill_text(&mut self, tokens: &[i32]) {
        let t_len = tokens.len();
        let mut x = vec![0.0f32; t_len * Self::FLM_DIM];
        for (t, &tid) in tokens.iter().enumerate() {
            let row = &self.cond_embed_table[tid as usize * Self::FLM_DIM..(tid as usize + 1) * Self::FLM_DIM];
            for d in 0..Self::FLM_DIM { x[t * Self::FLM_DIM + d] = bf16_to_f32(row[d]); }
        }
        let mut flm_k = std::mem::replace(&mut self.flm_k, std::array::from_fn(|_| Vec::new()));
        let mut flm_v = std::mem::replace(&mut self.flm_v, std::array::from_fn(|_| Vec::new()));
        self.run_transformer(&self.flm_layers, &mut flm_k, &mut flm_v, &mut x, t_len, Self::FLM_DIM, Self::FLM_HEADS, Self::FLM_FFN, self.flm_offset, Self::FLM_MAX_SEQ, 0);
        self.flm_k = flm_k;
        self.flm_v = flm_v;
        self.flm_offset += t_len;
    }

    fn step_flow_lm(&mut self, in_lat: &[f32], noise: &[f32], out_lat: &mut [f32]) -> f32 {
        let mut x = vec![0.0f32; Self::FLM_DIM];
        let mut ln = vec![0.0f32; Self::FLM_DIM];
        self.linear_bf16(in_lat, &self.input_linear_w, None, &mut x, 1, Self::FLM_DIM, Self::FLM_LDIM);

        let mut flm_k = std::mem::replace(&mut self.flm_k, std::array::from_fn(|_| Vec::new()));
        let mut flm_v = std::mem::replace(&mut self.flm_v, std::array::from_fn(|_| Vec::new()));
        self.run_transformer(&self.flm_layers, &mut flm_k, &mut flm_v, &mut x, 1, Self::FLM_DIM, Self::FLM_HEADS, Self::FLM_FFN, self.flm_offset, Self::FLM_MAX_SEQ, 0);
        self.flm_k = flm_k;
        self.flm_v = flm_v;
        self.flm_offset += 1;

        layernorm(&x, Some(&self.out_norm_w), Some(&self.out_norm_b), &mut ln, 1, Self::FLM_DIM, 1e-5);
        let mut eos = [0.0f32; 1];
        self.linear_bf16(&ln, &self.out_eos_w, Some(&self.out_eos_b), &mut eos, 1, 1, Self::FLM_DIM);

        let mut fx = vec![0.0f32; Self::FLOW_DIM];
        let mut fy = vec![0.0f32; Self::FLOW_DIM];
        let mut fys = vec![0.0f32; Self::FLOW_DIM];
        let mut rmod = vec![0.0f32; 3 * Self::FLOW_DIM];
        let mut fln = vec![0.0f32; Self::FLOW_DIM];
        let mut fh = vec![0.0f32; Self::FLOW_DIM];
        let mut fh2 = vec![0.0f32; Self::FLOW_DIM];

        self.linear_bf16(noise, &self.flow_in_w, Some(&self.flow_in_b), &mut fx, 1, Self::FLOW_DIM, Self::FLM_LDIM);
        self.linear_bf16(&ln, &self.flow_cond_w, Some(&self.flow_cond_b), &mut fy, 1, Self::FLOW_DIM, Self::FLM_DIM);
        for i in 0..Self::FLOW_DIM {
            let v = fy[i] + self.time_emb_01[i];
            fys[i] = v / (1.0 + (-v).exp());
        }
        for rb in &self.res_blocks {
            self.linear_bf16(&fys, &rb.adaln_w, Some(&rb.adaln_b), &mut rmod, 1, 3 * Self::FLOW_DIM, Self::FLOW_DIM);
            layernorm(&fx, Some(&rb.in_ln_w), Some(&rb.in_ln_b), &mut fln, 1, Self::FLOW_DIM, 1e-6);
            for i in 0..Self::FLOW_DIM { fh[i] = fln[i] * (1.0 + rmod[Self::FLOW_DIM + i]) + rmod[i]; }
            self.linear_bf16(&fh, &rb.mlp0_w, Some(&rb.mlp0_b), &mut fh2, 1, Self::FLOW_DIM, Self::FLOW_DIM);
            for i in 0..Self::FLOW_DIM { fh[i] = fh2[i] / (1.0 + (-fh2[i]).exp()); }
            self.linear_bf16(&fh, &rb.mlp2_w, Some(&rb.mlp2_b), &mut fh2, 1, Self::FLOW_DIM, Self::FLOW_DIM);
            for i in 0..Self::FLOW_DIM { fx[i] += rmod[2 * Self::FLOW_DIM + i] * fh2[i]; }
        }
        self.linear_bf16(&fys, &self.flow_final_adaln_w, Some(&self.flow_final_adaln_b), &mut rmod[..2 * Self::FLOW_DIM], 1, 2 * Self::FLOW_DIM, Self::FLOW_DIM);
        layernorm(&fx, None, None, &mut fln, 1, Self::FLOW_DIM, 1e-6);
        for i in 0..Self::FLOW_DIM { fh[i] = fln[i] * (1.0 + rmod[Self::FLOW_DIM + i]) + rmod[i]; }
        let mut flow_dir = [0.0f32; Self::FLM_LDIM];
        self.linear_bf16(&fh, &self.flow_final_lin_w, Some(&self.flow_final_lin_b), &mut flow_dir, 1, Self::FLM_LDIM, Self::FLOW_DIM);
        for i in 0..Self::FLM_LDIM { out_lat[i] = noise[i] + flow_dir[i]; }
        eos[0]
    }

    fn run_conv1d(&self, c: &Conv1d, x: &[f32], prev: Option<&mut [f32]>, y: &mut [f32], t_len: usize) {
        let tp = c.k - 1;
        let prev_ref: Option<&[f32]> = prev.as_deref();
        let yp = SendPtr(y.as_mut_ptr());
        self.pool.par_for(c.c_out, |start, end| {
            for co in start..end {
                let bv = if c.b.is_empty() { 0.0 } else { c.b[co] };
                let yco = unsafe { std::slice::from_raw_parts_mut(yp.add(co * t_len), t_len) };
                yco.fill(bv);
                for ci in 0..c.c_in {
                    let xci = &x[ci * t_len..(ci + 1) * t_len];
                    let pci = prev_ref.map(|p| &p[ci * tp..(ci + 1) * tp]);
                    let wci = &c.w[(co * c.c_in + ci) * c.k..(co * c.c_in + ci + 1) * c.k];
                    for kk in 0..c.k {
                        let wk = wci[kk];
                        for t in 0..t_len {
                            let pos = t as isize + kk as isize - tp as isize;
                            let xv = if pos < 0 { pci.unwrap()[(pos + tp as isize) as usize] } else { xci[pos as usize] };
                            yco[t] += xv * wk;
                        }
                    }
                }
            }
        });
        if let Some(pr) = prev {
            if tp > 0 {
                for ci in 0..c.c_in {
                    let xci = &x[ci * t_len..(ci + 1) * t_len];
                    let pci = &mut pr[ci * tp..(ci + 1) * tp];
                    if t_len >= tp {
                        pci.copy_from_slice(&xci[t_len - tp..]);
                    } else {
                        pci.copy_within(t_len..tp, 0);
                        pci[tp - t_len..].copy_from_slice(xci);
                    }
                }
            }
        }
    }

    fn run_convtr1d(&self, c: &ConvTr1d, x: &[f32], partial: &mut [f32], y_out: &mut [f32], t_len: usize) {
        let pt = c.k - c.s;
        let y_len = t_len * c.s + pt;
        let yp = SendPtr(y_out.as_mut_ptr());
        let pp = SendPtr(partial.as_mut_ptr());
        self.pool.par_for(c.c_out, |start, end| {
            let mut tmp = vec![0.0f32; y_len];
            for co in start..end {
                let bv = if c.b.is_empty() { 0.0 } else { c.b[co] };
                tmp.fill(bv);
                if c.groups == c.c_in {
                    let xci = &x[co * t_len..(co + 1) * t_len];
                    let wci = &c.w[co * c.k..(co + 1) * c.k];
                    for tx in 0..t_len {
                        let xv = xci[tx];
                        for kk in 0..c.k { tmp[tx * c.s + kk] += xv * wci[kk]; }
                    }
                } else {
                    for ci in 0..c.c_in {
                        let xci = &x[ci * t_len..(ci + 1) * t_len];
                        let wci = &c.w[(ci * c.c_out + co) * c.k..(ci * c.c_out + co + 1) * c.k];
                        for tx in 0..t_len {
                            let xv = xci[tx];
                            for kk in 0..c.k { tmp[tx * c.s + kk] += xv * wci[kk]; }
                        }
                    }
                }
                let pco = unsafe { std::slice::from_raw_parts_mut(pp.add(co * pt), pt) };
                for i in 0..pt { tmp[i] += pco[i]; }
                let yco = unsafe { std::slice::from_raw_parts_mut(yp.add(co * t_len * c.s), t_len * c.s) };
                yco.copy_from_slice(&tmp[..t_len * c.s]);
                for i in 0..pt { pco[i] = tmp[t_len * c.s + i] - bv; }
            }
        });
    }

    fn elu(x: &mut [f32]) {
        for v in x.iter_mut() { if *v < 0.0 { *v = v.exp() - 1.0; } }
    }

    fn step_mimi_decode(&mut self, lat: &[f32], pcm_out: &mut [f32]) {
        let mut lat_u = [0.0f32; Self::FLM_LDIM];
        for i in 0..Self::FLM_LDIM { lat_u[i] = lat[i] * self.emb_std[i] + self.emb_mean[i]; }
        let mut qproj = vec![0.0f32; 512];
        self.linear_bf16(&lat_u, &self.mimi_qproj_w, None, &mut qproj, 1, 512, Self::FLM_LDIM);

        let mut a = vec![0.0f32; 512 * 16];
        let mut b = vec![0.0f32; 512 * 16];
        let mut tr = vec![0.0f32; 16 * 512];
        let mut st_up = std::mem::take(&mut self.st_upsample_p);
        self.run_convtr1d(&self.mimi_upsample, &qproj, &mut st_up, &mut b, 1);
        self.st_upsample_p = st_up;

        for c in 0..512 { for t in 0..16 { tr[t * 512 + c] = b[c * 16 + t]; } }
        let mut mk = std::mem::replace(&mut self.mimi_k, std::array::from_fn(|_| Vec::new()));
        let mut mv = std::mem::replace(&mut self.mimi_v, std::array::from_fn(|_| Vec::new()));
        self.run_transformer(&self.mimi_layers, &mut mk, &mut mv, &mut tr, 16, Self::MIMI_DIM, Self::MIMI_HEADS, Self::MIMI_FFN, self.mimi_offset, Self::MIMI_MAX_SEQ, Self::MIMI_CONTEXT);
        self.mimi_k = mk;
        self.mimi_v = mv;
        self.mimi_offset += 16;
        for t in 0..16 { for c in 0..512 { a[c * 16 + t] = tr[t * 512 + c]; } }

        let mut st_c0 = std::mem::take(&mut self.st_c0_prev);
        self.run_conv1d(&self.dec_c0, &a, Some(&mut st_c0), &mut b, 16);
        self.st_c0_prev = st_c0;
        Self::elu(&mut b);

        let mut u0 = vec![0.0f32; 256 * 96];
        let mut st_up0 = std::mem::take(&mut self.st_up0_p);
        self.run_convtr1d(&self.dec_up0, &b, &mut st_up0, &mut u0, 16);
        self.st_up0_p = st_up0;
        let mut r0 = u0.clone(); Self::elu(&mut r0);
        let mut r0a = vec![0.0f32; 128 * 96];
        let mut st_r0a = std::mem::take(&mut self.st_r0a_prev);
        self.run_conv1d(&self.dec_r0a, &r0, Some(&mut st_r0a), &mut r0a, 96);
        self.st_r0a_prev = st_r0a;
        Self::elu(&mut r0a);
        let mut r0b = vec![0.0f32; 256 * 96];
        self.run_conv1d(&self.dec_r0b, &r0a, None, &mut r0b, 96);
        for i in 0..u0.len() { u0[i] += r0b[i]; }

        Self::elu(&mut u0);
        let mut u1 = vec![0.0f32; 128 * 480];
        let mut st_up1 = std::mem::take(&mut self.st_up1_p);
        self.run_convtr1d(&self.dec_up1, &u0, &mut st_up1, &mut u1, 96);
        self.st_up1_p = st_up1;
        let mut r1 = u1.clone(); Self::elu(&mut r1);
        let mut r1a = vec![0.0f32; 64 * 480];
        let mut st_r1a = std::mem::take(&mut self.st_r1a_prev);
        self.run_conv1d(&self.dec_r1a, &r1, Some(&mut st_r1a), &mut r1a, 480);
        self.st_r1a_prev = st_r1a;
        Self::elu(&mut r1a);
        let mut r1b = vec![0.0f32; 128 * 480];
        self.run_conv1d(&self.dec_r1b, &r1a, None, &mut r1b, 480);
        for i in 0..u1.len() { u1[i] += r1b[i]; }

        Self::elu(&mut u1);
        let mut u2 = vec![0.0f32; 64 * 1920];
        let mut st_up2 = std::mem::take(&mut self.st_up2_p);
        self.run_convtr1d(&self.dec_up2, &u1, &mut st_up2, &mut u2, 480);
        self.st_up2_p = st_up2;
        let mut r2 = u2.clone(); Self::elu(&mut r2);
        let mut r2a = vec![0.0f32; 32 * 1920];
        let mut st_r2a = std::mem::take(&mut self.st_r2a_prev);
        self.run_conv1d(&self.dec_r2a, &r2, Some(&mut st_r2a), &mut r2a, 1920);
        self.st_r2a_prev = st_r2a;
        Self::elu(&mut r2a);
        let mut r2b = vec![0.0f32; 64 * 1920];
        self.run_conv1d(&self.dec_r2b, &r2a, None, &mut r2b, 1920);
        for i in 0..u2.len() { u2[i] += r2b[i]; }

        Self::elu(&mut u2);
        let mut st_out = std::mem::take(&mut self.st_out_prev);
        self.run_conv1d(&self.dec_out, &u2, Some(&mut st_out), pcm_out, 1920);
        self.st_out_prev = st_out;
    }

    pub fn run_parity(&mut self, voice_name: &str, tokens: &[i32], noises: &[f32], n_steps: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
        self.reset_states(voice_name)?;
        self.prefill_text(tokens);
        let mut out_lat = vec![0.0f32; n_steps * Self::FLM_LDIM];
        let mut out_wav = vec![0.0f32; n_steps * Self::SAMPLES_PER_FRAME];
        let mut cur = self.bos_emb.clone();
        let mut nxt = vec![0.0f32; Self::FLM_LDIM];
        for step in 0..n_steps {
            let _ = self.step_flow_lm(&cur, &noises[step * Self::FLM_LDIM..(step + 1) * Self::FLM_LDIM], &mut nxt);
            cur.copy_from_slice(&nxt);
            out_lat[step * Self::FLM_LDIM..(step + 1) * Self::FLM_LDIM].copy_from_slice(&cur);
            self.step_mimi_decode(&cur, &mut out_wav[step * Self::SAMPLES_PER_FRAME..(step + 1) * Self::SAMPLES_PER_FRAME]);
        }
        Ok((out_lat, out_wav))
    }

    pub fn synthesize(&mut self, voice_name: &str, text: &str, temp: f32, eos_threshold: f32, max_frames: usize, normalize: bool, seed: u64) -> Result<Vec<f32>, String> {
        let tokens = self.tok.encode(text);
        if tokens.is_empty() { return Ok(Vec::new()); }
        self.reset_states(voice_name)?;
        self.prefill_text(&tokens);

        let mut rng = Rng::new(seed);
        let std_dev = temp.sqrt();
        let mut noise = [0.0f32; Self::FLM_LDIM];
        let mut cur = self.bos_emb.clone();
        let mut nxt = vec![0.0f32; Self::FLM_LDIM];
        let frames_after_eos = if tokens.len() <= 12 { 3 } else { 2 };
        let mut eos_step: Option<usize> = None;
        let mut wav = Vec::with_capacity(100 * Self::SAMPLES_PER_FRAME);
        let mut pcm = vec![0.0f32; Self::SAMPLES_PER_FRAME];

        for step in 0..max_frames {
            for v in noise.iter_mut() { *v = rng.normal(std_dev); }
            let eos = self.step_flow_lm(&cur, &noise, &mut nxt);
            cur.copy_from_slice(&nxt);
            if eos > eos_threshold && eos_step.is_none() && step >= 2 {
                eos_step = Some(step);
            }
            if let Some(es) = eos_step {
                if step >= es + frames_after_eos { break; }
            }
            self.step_mimi_decode(&cur, &mut pcm);
            wav.extend_from_slice(&pcm);
        }

        if normalize && !wav.is_empty() {
            let sq: f64 = wav.iter().map(|&s| (s as f64) * (s as f64)).sum();
            let peak = wav.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
            let rms = (sq / wav.len() as f64).sqrt();
            if rms > 1e-6 {
                let target_rms = 10.0f64.powf(-18.0 / 20.0);
                let mut gain = target_rms / rms;
                if (peak as f64) * gain > 0.841 { gain = 0.841 / (peak as f64); }
                let g = gain as f32;
                for s in wav.iter_mut() { *s *= g; }
            }
        }
        Ok(wav)
    }
}

pub fn encode_wav_pcm16(samples: &[f32], sr: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&(sr * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let q = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

pub fn write_wav_pcm16<P: AsRef<Path>>(path: P, samples: &[f32], sr: u32) -> Result<(), String> {
    let bytes = encode_wav_pcm16(samples, sr);
    let mut f = File::create(path.as_ref()).map_err(|e| format!("Cannot create WAV: {}", e))?;
    f.write_all(&bytes).map_err(|e| format!("Cannot write WAV: {}", e))
}
