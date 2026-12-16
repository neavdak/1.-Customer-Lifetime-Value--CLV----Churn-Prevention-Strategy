//! Pure Rust + Rayon Mini-GPT Character Transformer.
//!
//! Mirrors `python_engine/scratch_gpt.py` down to the exact layer equations,
//! deterministic xorshift64* PRNG, analytical backpropagation, AdamW update,
//! and JSON checkpoint format.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::time::Instant;

pub struct DeterministicRng {
    pub state: u64,
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        let state = if seed == 0 { 0x9E3779B97F4A7C15 } else { seed };
        Self { state }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }

    pub fn normal(&mut self, std: f32) -> f32 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        (z as f32) * std
    }

    #[inline]
    pub fn randint(&mut self, high: usize) -> usize {
        if high <= 1 {
            0
        } else {
            (self.next_u64() as usize) % high
        }
    }
}

pub fn build_vocab(text: &str) -> (HashMap<char, usize>, Vec<String>) {
    let set: BTreeSet<char> = text.chars().collect();
    let mut stoi = HashMap::with_capacity(set.len());
    let mut vocab = Vec::with_capacity(set.len());
    for (idx, ch) in set.into_iter().enumerate() {
        stoi.insert(ch, idx);
        vocab.push(ch.to_string());
    }
    (stoi, vocab)
}

pub fn encode_text(text: &str, stoi: &HashMap<char, usize>) -> Vec<usize> {
    text.chars().filter_map(|ch| stoi.get(&ch).copied()).collect()
}

pub fn decode_tokens(tokens: &[usize], vocab: &[String]) -> String {
    let mut s = String::with_capacity(tokens.len());
    for &t in tokens {
        if let Some(ch) = vocab.get(t) {
            s.push_str(ch);
        }
    }
    s
}

#[derive(Clone, Serialize, Deserialize)]
pub struct BlockWeights {
    pub ln1_g: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub wq: Vec<Vec<f32>>,
    pub wk: Vec<Vec<f32>>,
    pub wv: Vec<Vec<f32>>,
    pub wo: Vec<Vec<f32>>,
    pub ln2_g: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub w1: Vec<Vec<f32>>,
    pub b1: Vec<f32>,
    pub w2: Vec<Vec<f32>>,
    pub b2: Vec<f32>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct ScratchCheckpoint {
    pub vocab: Vec<String>,
    pub embed_dim: usize,
    pub num_heads: usize,
    pub block_size: usize,
    pub n_layer: usize,
    pub wte: Vec<Vec<f32>>,
    pub wpe: Vec<Vec<f32>>,
    pub blocks: Vec<BlockWeights>,
    pub ln_f_g: Vec<f32>,
    pub ln_f_b: Vec<f32>,
    pub lm_head: Vec<Vec<f32>>,
}

struct BlockGrad {
    ln1_g: Vec<f32>,
    ln1_b: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    ln2_g: Vec<f32>,
    ln2_b: Vec<f32>,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
}

struct ModelGrads {
    wte: Vec<f32>,
    wpe: Vec<f32>,
    blocks: Vec<BlockGrad>,
    ln_f_g: Vec<f32>,
    ln_f_b: Vec<f32>,
    lm_head: Vec<f32>,
}

struct AdamState {
    m_wte: Vec<f32>,
    v_wte: Vec<f32>,
    m_wpe: Vec<f32>,
    v_wpe: Vec<f32>,
    m_blocks: Vec<BlockGrad>,
    v_blocks: Vec<BlockGrad>,
    m_ln_f_g: Vec<f32>,
    v_ln_f_g: Vec<f32>,
    m_ln_f_b: Vec<f32>,
    v_ln_f_b: Vec<f32>,
    m_lm_head: Vec<f32>,
    v_lm_head: Vec<f32>,
}

struct BlockCache {
    ln1_out: Vec<f32>,
    ln1_xhat: Vec<f32>,
    ln1_invstd: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    probs: Vec<f32>, // [num_heads * t_len * t_len]
    attn_out: Vec<f32>,
    ln2_out: Vec<f32>,
    ln2_xhat: Vec<f32>,
    ln2_invstd: Vec<f32>,
    h_pre: Vec<f32>,
    h_act: Vec<f32>,
}

struct ForwardCache {
    idx_seq: Vec<usize>,
    blocks: Vec<BlockCache>,
    ln_f_out: Vec<f32>,
    ln_f_xhat: Vec<f32>,
    ln_f_invstd: Vec<f32>,
}

pub struct ScratchGPT {
    pub vocab: Vec<String>,
    pub stoi: HashMap<char, usize>,
    pub vocab_size: usize,
    pub embed_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub n_layer: usize,
    // Contiguous row-major flat storage for cache locality & SIMD auto-vectorization
    pub wte: Vec<f32>,
    pub wpe: Vec<f32>,
    pub blocks: Vec<BlockWeightsFlat>,
    pub ln_f_g: Vec<f32>,
    pub ln_f_b: Vec<f32>,
    pub lm_head: Vec<f32>,
    adam_step: usize,
    adam: AdamState,
}

pub struct BlockWeightsFlat {
    pub ln1_g: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub ln2_g: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

fn rand_flat(rows: usize, cols: usize, std: f32, rng: &mut DeterministicRng) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * cols);
    for _ in 0..(rows * cols) {
        out.push(rng.normal(std));
    }
    out
}

fn new_block_zero(d: usize) -> BlockGrad {
    let mlp_dim = 4 * d;
    BlockGrad {
        ln1_g: vec![0.0; d],
        ln1_b: vec![0.0; d],
        wq: vec![0.0; d * d],
        wk: vec![0.0; d * d],
        wv: vec![0.0; d * d],
        wo: vec![0.0; d * d],
        ln2_g: vec![0.0; d],
        ln2_b: vec![0.0; d],
        w1: vec![0.0; d * mlp_dim],
        b1: vec![0.0; mlp_dim],
        w2: vec![0.0; mlp_dim * d],
        b2: vec![0.0; d],
    }
}

fn add_into(dst: &mut [f32], src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d += *s;
    }
}

impl BlockGrad {
    fn accumulate(&mut self, other: &BlockGrad) {
        add_into(&mut self.ln1_g, &other.ln1_g);
        add_into(&mut self.ln1_b, &other.ln1_b);
        add_into(&mut self.wq, &other.wq);
        add_into(&mut self.wk, &other.wk);
        add_into(&mut self.wv, &other.wv);
        add_into(&mut self.wo, &other.wo);
        add_into(&mut self.ln2_g, &other.ln2_g);
        add_into(&mut self.ln2_b, &other.ln2_b);
        add_into(&mut self.w1, &other.w1);
        add_into(&mut self.b1, &other.b1);
        add_into(&mut self.w2, &other.w2);
        add_into(&mut self.b2, &other.b2);
    }
}

impl ModelGrads {
    fn new(vocab_size: usize, block_size: usize, d: usize, n_layer: usize) -> Self {
        Self {
            wte: vec![0.0; vocab_size * d],
            wpe: vec![0.0; block_size * d],
            blocks: (0..n_layer).map(|_| new_block_zero(d)).collect(),
            ln_f_g: vec![0.0; d],
            ln_f_b: vec![0.0; d],
            lm_head: vec![0.0; d * vocab_size],
        }
    }

    fn accumulate(&mut self, other: &ModelGrads) {
        add_into(&mut self.wte, &other.wte);
        add_into(&mut self.wpe, &other.wpe);
        for (b, ob) in self.blocks.iter_mut().zip(other.blocks.iter()) {
            b.accumulate(ob);
        }
        add_into(&mut self.ln_f_g, &other.ln_f_g);
        add_into(&mut self.ln_f_b, &other.ln_f_b);
        add_into(&mut self.lm_head, &other.lm_head);
    }
}

#[inline]
fn layernorm_forward_row(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    out: &mut [f32],
    x_hat: &mut [f32],
) -> f32 {
    let d = x.len();
    let inv_d = 1.0 / (d as f32);
    let mut sum = 0.0f32;
    for &v in x {
        sum += v;
    }
    let mean = sum * inv_d;
    let mut var = 0.0f32;
    for &v in x {
        let diff = v - mean;
        var += diff * diff;
    }
    let inv_std = 1.0 / (var * inv_d + 1e-5f32).sqrt();
    for i in 0..d {
        let xh = (x[i] - mean) * inv_std;
        x_hat[i] = xh;
        out[i] = gamma[i] * xh + beta[i];
    }
    inv_std
}

#[inline]
fn layernorm_backward_row(
    dy: &[f32],
    x_hat: &[f32],
    inv_std: f32,
    gamma: &[f32],
    d_gamma: &mut [f32],
    d_beta: &mut [f32],
    dx_out: &mut [f32],
    add_to_dx: bool,
) {
    let d = dy.len();
    let mut sum_dxh = 0.0f32;
    let mut sum_dxh_xh = 0.0f32;
    for i in 0..d {
        d_gamma[i] += dy[i] * x_hat[i];
        d_beta[i] += dy[i];
        let v = dy[i] * gamma[i];
        sum_dxh += v;
        sum_dxh_xh += v * x_hat[i];
    }
    let scale = inv_std / (d as f32);
    for i in 0..d {
        let v = dy[i] * gamma[i];
        let dx = scale * ((d as f32) * v - sum_dxh - x_hat[i] * sum_dxh_xh);
        if add_to_dx {
            dx_out[i] += dx;
        } else {
            dx_out[i] = dx;
        }
    }
}

fn adamw_update(
    param: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    bc1_inv: f32,
    bc2_inv: f32,
    eps: f32,
    wd: f32,
) {
    for i in 0..param.len() {
        let g = grad[i];
        m[i] = beta1 * m[i] + (1.0 - beta1) * g;
        v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
        let m_hat = m[i] * bc1_inv;
        let v_hat = v[i] * bc2_inv;
        param[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + wd * param[i]);
    }
}

impl ScratchGPT {
    pub fn new(
        vocab: Vec<String>,
        embed_dim: usize,
        num_heads: usize,
        block_size: usize,
        n_layer: usize,
        seed: u64,
    ) -> Self {
        let vocab_size = vocab.len();
        let mut stoi = HashMap::with_capacity(vocab_size);
        for (i, s) in vocab.iter().enumerate() {
            if let Some(ch) = s.chars().next() {
                stoi.insert(ch, i);
            }
        }
        let mut rng = DeterministicRng::new(seed);
        let d = embed_dim;
        let mlp_dim = 4 * d;
        let proj_std = 0.02 / ((2.0 * (n_layer as f32)).sqrt());

        let wte = rand_flat(vocab_size, d, 0.02, &mut rng);
        let wpe = rand_flat(block_size, d, 0.02, &mut rng);

        let mut blocks = Vec::with_capacity(n_layer);
        for _ in 0..n_layer {
            blocks.push(BlockWeightsFlat {
                ln1_g: vec![1.0; d],
                ln1_b: vec![0.0; d],
                wq: rand_flat(d, d, 0.02, &mut rng),
                wk: rand_flat(d, d, 0.02, &mut rng),
                wv: rand_flat(d, d, 0.02, &mut rng),
                wo: rand_flat(d, d, proj_std, &mut rng),
                ln2_g: vec![1.0; d],
                ln2_b: vec![0.0; d],
                w1: rand_flat(d, mlp_dim, 0.02, &mut rng),
                b1: vec![0.0; mlp_dim],
                w2: rand_flat(mlp_dim, d, proj_std, &mut rng),
                b2: vec![0.0; d],
            });
        }

        let ln_f_g = vec![1.0; d];
        let ln_f_b = vec![0.0; d];
        let lm_head = rand_flat(d, vocab_size, 0.02, &mut rng);

        let adam = AdamState {
            m_wte: vec![0.0; vocab_size * d],
            v_wte: vec![0.0; vocab_size * d],
            m_wpe: vec![0.0; block_size * d],
            v_wpe: vec![0.0; block_size * d],
            m_blocks: (0..n_layer).map(|_| new_block_zero(d)).collect(),
            v_blocks: (0..n_layer).map(|_| new_block_zero(d)).collect(),
            m_ln_f_g: vec![0.0; d],
            v_ln_f_g: vec![0.0; d],
            m_ln_f_b: vec![0.0; d],
            v_ln_f_b: vec![0.0; d],
            m_lm_head: vec![0.0; d * vocab_size],
            v_lm_head: vec![0.0; d * vocab_size],
        };

        Self {
            vocab,
            stoi,
            vocab_size,
            embed_dim,
            num_heads,
            head_dim: d / num_heads,
            block_size,
            n_layer,
            wte,
            wpe,
            blocks,
            ln_f_g,
            ln_f_b,
            lm_head,
            adam_step: 0,
            adam,
        }
    }

    pub fn param_count(&self) -> usize {
        let d = self.embed_dim;
        let per_blk = 4 * d + 4 * d * d + d * (4 * d) + 4 * d + (4 * d) * d + d;
        self.wte.len() + self.wpe.len() + self.n_layer * per_blk + 2 * d + self.lm_head.len()
    }

    pub fn checksum(&self) -> f64 {
        let s: f64 = self.wte.iter().map(|&v| (v as f64).abs()).sum::<f64>()
            + self.lm_head.iter().map(|&v| (v as f64).abs()).sum::<f64>();
        (s * 1_000_000.0).round() / 1_000_000.0
    }

    fn forward_seq(&self, idx_seq: &[usize], need_cache: bool) -> (Vec<f32>, Option<ForwardCache>) {
        let t_len = idx_seq.len();
        let d = self.embed_dim;
        let h_cnt = self.num_heads;
        let hd = self.head_dim;
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
        let mlp_dim = 4 * d;

        let mut x = vec![0.0f32; t_len * d];
        for (t, &tok) in idx_seq.iter().enumerate() {
            let wte_row = &self.wte[tok * d..(tok + 1) * d];
            let wpe_row = &self.wpe[t * d..(t + 1) * d];
            let x_row = &mut x[t * d..(t + 1) * d];
            for j in 0..d {
                x_row[j] = wte_row[j] + wpe_row[j];
            }
        }

        let mut block_caches = Vec::with_capacity(if need_cache { self.n_layer } else { 0 });

        for blk in &self.blocks {
            let mut ln1_out = vec![0.0f32; t_len * d];
            let mut ln1_xhat = vec![0.0f32; t_len * d];
            let mut ln1_invstd = vec![0.0f32; t_len];
            for t in 0..t_len {
                let s = t * d;
                ln1_invstd[t] = layernorm_forward_row(
                    &x[s..s + d],
                    &blk.ln1_g,
                    &blk.ln1_b,
                    &mut ln1_out[s..s + d],
                    &mut ln1_xhat[s..s + d],
                );
            }

            let mut q = vec![0.0f32; t_len * d];
            let mut k = vec![0.0f32; t_len * d];
            let mut v = vec![0.0f32; t_len * d];
            for t in 0..t_len {
                let inp = &ln1_out[t * d..(t + 1) * d];
                let qt = &mut q[t * d..(t + 1) * d];
                let kt = &mut k[t * d..(t + 1) * d];
                let vt = &mut v[t * d..(t + 1) * d];
                for i in 0..d {
                    let inp_i = inp[i];
                    let r = i * d;
                    let wqi = &blk.wq[r..r + d];
                    let wki = &blk.wk[r..r + d];
                    let wvi = &blk.wv[r..r + d];
                    for j in 0..d {
                        qt[j] += inp_i * wqi[j];
                        kt[j] += inp_i * wki[j];
                        vt[j] += inp_i * wvi[j];
                    }
                }
            }

            let mut attn_out = vec![0.0f32; t_len * d];
            let mut probs = vec![0.0f32; if need_cache { h_cnt * t_len * t_len } else { 0 }];
            let mut scores_buf = vec![0.0f32; t_len];

            for head in 0..h_cnt {
                let off = head * hd;
                for t in 0..t_len {
                    let qt = &q[t * d + off..t * d + off + hd];
                    let mut max_s = f32::NEG_INFINITY;
                    for s in 0..=t {
                        let ks = &k[s * d + off..s * d + off + hd];
                        let mut dot = 0.0f32;
                        for m in 0..hd {
                            dot += qt[m] * ks[m];
                        }
                        let sc = dot * inv_sqrt_hd;
                        scores_buf[s] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for s in 0..=t {
                        let e = (scores_buf[s] - max_s).exp();
                        scores_buf[s] = e;
                        sum_e += e;
                    }
                    let inv_e = 1.0f32 / sum_e;
                    let ao = &mut attn_out[t * d + off..t * d + off + hd];
                    for s in 0..=t {
                        let p = scores_buf[s] * inv_e;
                        if need_cache {
                            probs[(head * t_len + t) * t_len + s] = p;
                        }
                        let vs = &v[s * d + off..s * d + off + hd];
                        for m in 0..hd {
                            ao[m] += p * vs[m];
                        }
                    }
                }
            }

            let mut x_mid = x.clone();
            for t in 0..t_len {
                let ao = &attn_out[t * d..(t + 1) * d];
                let xm = &mut x_mid[t * d..(t + 1) * d];
                for i in 0..d {
                    let aoi = ao[i];
                    let woi = &blk.wo[i * d..(i + 1) * d];
                    for j in 0..d {
                        xm[j] += aoi * woi[j];
                    }
                }
            }

            let mut ln2_out = vec![0.0f32; t_len * d];
            let mut ln2_xhat = vec![0.0f32; t_len * d];
            let mut ln2_invstd = vec![0.0f32; t_len];
            for t in 0..t_len {
                let s = t * d;
                ln2_invstd[t] = layernorm_forward_row(
                    &x_mid[s..s + d],
                    &blk.ln2_g,
                    &blk.ln2_b,
                    &mut ln2_out[s..s + d],
                    &mut ln2_xhat[s..s + d],
                );
            }

            let mut h_pre = vec![0.0f32; t_len * mlp_dim];
            let mut h_act = vec![0.0f32; t_len * mlp_dim];
            let mut x_next = x_mid;
            for t in 0..t_len {
                let inp = &ln2_out[t * d..(t + 1) * d];
                let hp = &mut h_pre[t * mlp_dim..(t + 1) * mlp_dim];
                hp.copy_from_slice(&blk.b1);
                for i in 0..d {
                    let vi = inp[i];
                    let w1i = &blk.w1[i * mlp_dim..(i + 1) * mlp_dim];
                    for j in 0..mlp_dim {
                        hp[j] += vi * w1i[j];
                    }
                }
                let ha = &mut h_act[t * mlp_dim..(t + 1) * mlp_dim];
                for j in 0..mlp_dim {
                    ha[j] = if hp[j] > 0.0 { hp[j] } else { 0.0 };
                }
                let xn = &mut x_next[t * d..(t + 1) * d];
                for j in 0..d {
                    xn[j] += blk.b2[j];
                }
                for i in 0..mlp_dim {
                    let ai = ha[i];
                    if ai > 0.0 {
                        let w2i = &blk.w2[i * d..(i + 1) * d];
                        for j in 0..d {
                            xn[j] += ai * w2i[j];
                        }
                    }
                }
            }

            if need_cache {
                block_caches.push(BlockCache {
                    ln1_out,
                    ln1_xhat,
                    ln1_invstd,
                    q,
                    k,
                    v,
                    probs,
                    attn_out,
                    ln2_out,
                    ln2_xhat,
                    ln2_invstd,
                    h_pre,
                    h_act,
                });
            }
            x = x_next;
        }

        let mut ln_f_out = vec![0.0f32; t_len * d];
        let mut ln_f_xhat = vec![0.0f32; t_len * d];
        let mut ln_f_invstd = vec![0.0f32; t_len];
        for t in 0..t_len {
            let s = t * d;
            ln_f_invstd[t] = layernorm_forward_row(
                &x[s..s + d],
                &self.ln_f_g,
                &self.ln_f_b,
                &mut ln_f_out[s..s + d],
                &mut ln_f_xhat[s..s + d],
            );
        }

        let v_sz = self.vocab_size;
        let mut logits = vec![0.0f32; t_len * v_sz];
        for t in 0..t_len {
            let inp = &ln_f_out[t * d..(t + 1) * d];
            let lt = &mut logits[t * v_sz..(t + 1) * v_sz];
            for i in 0..d {
                let vi = inp[i];
                let lhi = &self.lm_head[i * v_sz..(i + 1) * v_sz];
                for j in 0..v_sz {
                    lt[j] += vi * lhi[j];
                }
            }
        }

        if !need_cache {
            return (logits, None);
        }
        (
            logits,
            Some(ForwardCache {
                idx_seq: idx_seq.to_vec(),
                blocks: block_caches,
                ln_f_out,
                ln_f_xhat,
                ln_f_invstd,
            }),
        )
    }

    fn backward_seq(&self, d_logits: &[f32], cache: &ForwardCache, grads: &mut ModelGrads) {
        let t_len = cache.idx_seq.len();
        let d = self.embed_dim;
        let h_cnt = self.num_heads;
        let hd = self.head_dim;
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
        let v_sz = self.vocab_size;
        let mlp_dim = 4 * d;

        let mut d_ln_f = vec![0.0f32; t_len * d];
        for t in 0..t_len {
            let dl = &d_logits[t * v_sz..(t + 1) * v_sz];
            let inp = &cache.ln_f_out[t * d..(t + 1) * d];
            let dx = &mut d_ln_f[t * d..(t + 1) * d];
            for i in 0..d {
                let vi = inp[i];
                let lhi = &self.lm_head[i * v_sz..(i + 1) * v_sz];
                let gli = &mut grads.lm_head[i * v_sz..(i + 1) * v_sz];
                let mut acc = 0.0f32;
                for j in 0..v_sz {
                    let dlj = dl[j];
                    gli[j] += vi * dlj;
                    acc += lhi[j] * dlj;
                }
                dx[i] = acc;
            }
        }

        let mut d_x = vec![0.0f32; t_len * d];
        for t in 0..t_len {
            let s = t * d;
            layernorm_backward_row(
                &d_ln_f[s..s + d],
                &cache.ln_f_xhat[s..s + d],
                cache.ln_f_invstd[t],
                &self.ln_f_g,
                &mut grads.ln_f_g,
                &mut grads.ln_f_b,
                &mut d_x[s..s + d],
                false,
            );
        }

        for b_idx in (0..self.n_layer).rev() {
            let blk = &self.blocks[b_idx];
            let bc = &cache.blocks[b_idx];
            let bg = &mut grads.blocks[b_idx];

            let mut d_x_mid = d_x.clone();
            let mut d_ln2_out = vec![0.0f32; t_len * d];
            let mut d_hp = vec![0.0f32; mlp_dim];

            for t in 0..t_len {
                let dx_t = &d_x[t * d..(t + 1) * d];
                add_into(&mut bg.b2, dx_t);
                let hp = &bc.h_pre[t * mlp_dim..(t + 1) * mlp_dim];
                let ha = &bc.h_act[t * mlp_dim..(t + 1) * mlp_dim];
                for i in 0..mlp_dim {
                    if hp[i] > 0.0 {
                        let ai = ha[i];
                        let w2i = &blk.w2[i * d..(i + 1) * d];
                        let gw2i = &mut bg.w2[i * d..(i + 1) * d];
                        let mut acc = 0.0f32;
                        for j in 0..d {
                            let dxj = dx_t[j];
                            gw2i[j] += ai * dxj;
                            acc += w2i[j] * dxj;
                        }
                        d_hp[i] = acc;
                    } else {
                        d_hp[i] = 0.0;
                    }
                }
                add_into(&mut bg.b1, &d_hp);
                let inp = &bc.ln2_out[t * d..(t + 1) * d];
                let dl2 = &mut d_ln2_out[t * d..(t + 1) * d];
                for i in 0..d {
                    let vi = inp[i];
                    let w1i = &blk.w1[i * mlp_dim..(i + 1) * mlp_dim];
                    let gw1i = &mut bg.w1[i * mlp_dim..(i + 1) * mlp_dim];
                    let mut acc = 0.0f32;
                    for j in 0..mlp_dim {
                        let dhj = d_hp[j];
                        gw1i[j] += vi * dhj;
                        acc += w1i[j] * dhj;
                    }
                    dl2[i] = acc;
                }
            }

            for t in 0..t_len {
                let s = t * d;
                layernorm_backward_row(
                    &d_ln2_out[s..s + d],
                    &bc.ln2_xhat[s..s + d],
                    bc.ln2_invstd[t],
                    &blk.ln2_g,
                    &mut bg.ln2_g,
                    &mut bg.ln2_b,
                    &mut d_x_mid[s..s + d],
                    true,
                );
            }

            let mut d_attn_out = vec![0.0f32; t_len * d];
            for t in 0..t_len {
                let dxm = &d_x_mid[t * d..(t + 1) * d];
                let ao = &bc.attn_out[t * d..(t + 1) * d];
                let da = &mut d_attn_out[t * d..(t + 1) * d];
                for i in 0..d {
                    let aoi = ao[i];
                    let woi = &blk.wo[i * d..(i + 1) * d];
                    let gwoi = &mut bg.wo[i * d..(i + 1) * d];
                    let mut acc = 0.0f32;
                    for j in 0..d {
                        let dxj = dxm[j];
                        gwoi[j] += aoi * dxj;
                        acc += woi[j] * dxj;
                    }
                    da[i] = acc;
                }
            }

            let mut d_q = vec![0.0f32; t_len * d];
            let mut d_k = vec![0.0f32; t_len * d];
            let mut d_v = vec![0.0f32; t_len * d];
            let mut d_pr = vec![0.0f32; t_len];

            for head in 0..h_cnt {
                let off = head * hd;
                for t in 0..t_len {
                    let da = &d_attn_out[t * d + off..t * d + off + hd];
                    let pr_row = &bc.probs[(head * t_len + t) * t_len..(head * t_len + t) * t_len + t + 1];
                    let mut dot_p = 0.0f32;
                    for s in 0..=t {
                        let p_ts = pr_row[s];
                        let vs = &bc.v[s * d + off..s * d + off + hd];
                        let dvs = &mut d_v[s * d + off..s * d + off + hd];
                        let mut dp = 0.0f32;
                        for m in 0..hd {
                            dp += da[m] * vs[m];
                            dvs[m] += p_ts * da[m];
                        }
                        d_pr[s] = dp;
                        dot_p += p_ts * dp;
                    }
                    let qt = &bc.q[t * d + off..t * d + off + hd];
                    for s in 0..=t {
                        let ds = pr_row[s] * (d_pr[s] - dot_p) * inv_sqrt_hd;
                        let ks = &bc.k[s * d + off..s * d + off + hd];
                        let dqt = &mut d_q[t * d + off..t * d + off + hd];
                        for m in 0..hd {
                            dqt[m] += ds * ks[m];
                        }
                        let dks = &mut d_k[s * d + off..s * d + off + hd];
                        for m in 0..hd {
                            dks[m] += ds * qt[m];
                        }
                    }
                }
            }

            let mut d_ln1_out = vec![0.0f32; t_len * d];
            for t in 0..t_len {
                let inp = &bc.ln1_out[t * d..(t + 1) * d];
                let dqt = &d_q[t * d..(t + 1) * d];
                let dkt = &d_k[t * d..(t + 1) * d];
                let dvt = &d_v[t * d..(t + 1) * d];
                let dl1 = &mut d_ln1_out[t * d..(t + 1) * d];
                for i in 0..d {
                    let vi = inp[i];
                    let r = i * d;
                    let wqi = &blk.wq[r..r + d];
                    let wki = &blk.wk[r..r + d];
                    let wvi = &blk.wv[r..r + d];
                    let gwqi = &mut bg.wq[r..r + d];
                    let gwki = &mut bg.wk[r..r + d];
                    let gwvi = &mut bg.wv[r..r + d];
                    let mut acc = 0.0f32;
                    for j in 0..d {
                        let (dqj, dkj, dvj) = (dqt[j], dkt[j], dvt[j]);
                        gwqi[j] += vi * dqj;
                        gwki[j] += vi * dkj;
                        gwvi[j] += vi * dvj;
                        acc += wqi[j] * dqj + wki[j] * dkj + wvi[j] * dvj;
                    }
                    dl1[i] = acc;
                }
            }

            let mut d_x_prev = d_x_mid;
            for t in 0..t_len {
                let s = t * d;
                layernorm_backward_row(
                    &d_ln1_out[s..s + d],
                    &bc.ln1_xhat[s..s + d],
                    bc.ln1_invstd[t],
                    &blk.ln1_g,
                    &mut bg.ln1_g,
                    &mut bg.ln1_b,
                    &mut d_x_prev[s..s + d],
                    true,
                );
            }
            d_x = d_x_prev;
        }

        for (t, &tok) in cache.idx_seq.iter().enumerate() {
            let dxt = &d_x[t * d..(t + 1) * d];
            add_into(&mut grads.wte[tok * d..(tok + 1) * d], dxt);
            add_into(&mut grads.wpe[t * d..(t + 1) * d], dxt);
        }
    }

    pub fn train_step(
        &mut self,
        data: &[usize],
        batch_size: usize,
        rng: &mut DeterministicRng,
        lr: f32,
    ) -> f32 {
        let t_len = self.block_size;
        let max_start = data.len() - t_len - 1;
        let inv_bt = 1.0f32 / ((batch_size * t_len) as f32);
        let v_sz = self.vocab_size;

        let starts: Vec<usize> = (0..batch_size).map(|_| rng.randint(max_start)).collect();

        // Parallel batch forward+backward via Rayon work-stealing!
        let (total_loss, grads) = starts
            .par_iter()
            .map(|&start| {
                let x_seq = &data[start..start + t_len];
                let y_seq = &data[start + 1..start + 1 + t_len];
                let (logits, cache_opt) = self.forward_seq(x_seq, true);
                let cache = cache_opt.expect("cache requested");
                let mut d_logits = vec![0.0f32; t_len * v_sz];
                let mut seq_loss = 0.0f32;

                for t in 0..t_len {
                    let lt = &logits[t * v_sz..(t + 1) * v_sz];
                    let mut max_l = f32::NEG_INFINITY;
                    for &v in lt {
                        if v > max_l {
                            max_l = v;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    let dl = &mut d_logits[t * v_sz..(t + 1) * v_sz];
                    for j in 0..v_sz {
                        let e = (lt[j] - max_l).exp();
                        dl[j] = e;
                        sum_e += e;
                    }
                    let inv_e = 1.0f32 / sum_e;
                    let tgt = y_seq[t];
                    let prob_tgt = (dl[tgt] * inv_e).max(1e-12);
                    seq_loss += -prob_tgt.ln();
                    let scale = inv_e * inv_bt;
                    for j in 0..v_sz {
                        dl[j] *= scale;
                    }
                    dl[tgt] -= inv_bt;
                }

                let mut local_grads = ModelGrads::new(v_sz, t_len, self.embed_dim, self.n_layer);
                self.backward_seq(&d_logits, &cache, &mut local_grads);
                (seq_loss, local_grads)
            })
            .reduce(
                || (0.0f32, ModelGrads::new(v_sz, t_len, self.embed_dim, self.n_layer)),
                |(l1, mut g1), (l2, g2)| {
                    g1.accumulate(&g2);
                    (l1 + l2, g1)
                },
            );

        self.step_adamw(&grads, lr);
        total_loss * inv_bt
    }

    fn step_adamw(&mut self, grads: &ModelGrads, lr: f32) {
        self.adam_step += 1;
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let wd = 0.01f32;
        let bc1_inv = 1.0 / (1.0 - beta1.powi(self.adam_step as i32));
        let bc2_inv = 1.0 / (1.0 - beta2.powi(self.adam_step as i32));

        adamw_update(&mut self.wte, &grads.wte, &mut self.adam.m_wte, &mut self.adam.v_wte, lr, beta1, beta2, bc1_inv, bc2_inv, eps, wd);
        adamw_update(&mut self.wpe, &grads.wpe, &mut self.adam.m_wpe, &mut self.adam.v_wpe, lr, beta1, beta2, bc1_inv, bc2_inv, eps, wd);

        for (i, blk) in self.blocks.iter_mut().enumerate() {
            let g = &grads.blocks[i];
            let m = &mut self.adam.m_blocks[i];
            let v = &mut self.adam.v_blocks[i];
            adamw_update(&mut blk.ln1_g, &g.ln1_g, &mut m.ln1_g, &mut v.ln1_g, lr, beta1, beta2, bc1_inv, bc2_inv, eps, 0.0);
            adamw_update(&mut blk.ln1_b, &g.ln1_b, &mut m.ln1_b, &mut v.ln1_b, lr, beta1, beta2, bc1_inv, bc2_inv, eps, 0.0);
            adamw_update(&mut blk.wq, &g.wq, &mut m.wq, &mut v.wq, lr, beta1, beta2, bc1_inv, bc2_inv, eps, wd);
            adamw_update(&mut blk.wk, &g.wk, &mut m.wk, &mut v.wk, lr, beta1, beta2, bc1_inv, bc2_inv, eps, wd);
            adamw_update(&mut blk.wv, &g.wv, &mut m.wv, &mut v.wv, lr, beta1, beta2, bc1_inv, bc2_inv, eps, wd);
            adamw_update(&mut blk.wo, &g.wo, &mut m.wo, &mut v.wo, lr, beta1, beta2, bc1_inv, bc2_inv, eps, wd);
            adamw_update(&mut blk.ln2_g, &g.ln2_g, &mut m.ln2_g, &mut v.ln2_g, lr, beta1, beta2, bc1_inv, bc2_inv, eps, 0.0);
            adamw_update(&mut blk.ln2_b, &g.ln2_b, &mut m.ln2_b, &mut v.ln2_b, lr, beta1, beta2, bc1_inv, bc2_inv, eps, 0.0);
            adamw_update(&mut blk.w1, &g.w1, &mut m.w1, &mut v.w1, lr, beta1, beta2, bc1_inv, bc2_inv, eps, wd);
            adamw_update(&mut blk.b1, &g.b1, &mut m.b1, &mut v.b1, lr, beta1, beta2, bc1_inv, bc2_inv, eps, 0.0);
            adamw_update(&mut blk.w2, &g.w2, &mut m.w2, &mut v.w2, lr, beta1, beta2, bc1_inv, bc2_inv, eps, wd);
            adamw_update(&mut blk.b2, &g.b2, &mut m.b2, &mut v.b2, lr, beta1, beta2, bc1_inv, bc2_inv, eps, 0.0);
        }

        adamw_update(&mut self.ln_f_g, &grads.ln_f_g, &mut self.adam.m_ln_f_g, &mut self.adam.v_ln_f_g, lr, beta1, beta2, bc1_inv, bc2_inv, eps, 0.0);
        adamw_update(&mut self.ln_f_b, &grads.ln_f_b, &mut self.adam.m_ln_f_b, &mut self.adam.v_ln_f_b, lr, beta1, beta2, bc1_inv, bc2_inv, eps, 0.0);
        adamw_update(&mut self.lm_head, &grads.lm_head, &mut self.adam.m_lm_head, &mut self.adam.v_lm_head, lr, beta1, beta2, bc1_inv, bc2_inv, eps, wd);
    }

    pub fn generate<F: FnMut(&str)>(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        seed: u64,
        mut on_token: Option<F>,
    ) -> (String, f64) {
        let mut rng = DeterministicRng::new(seed);
        let mut tokens = encode_text(prompt, &self.stoi);
        if tokens.is_empty() {
            tokens.push(0);
        }
        let temp = temperature.max(1e-3);
        let t0 = Instant::now();
        let mut generated = Vec::with_capacity(max_new_tokens);

        for _ in 0..max_new_tokens {
            let start = tokens.len().saturating_sub(self.block_size);
            let ctx = &tokens[start..];
            let (logits, _) = self.forward_seq(ctx, false);
            let last_start = (ctx.len() - 1) * self.vocab_size;
            let last = &logits[last_start..last_start + self.vocab_size];

            let mut indexed: Vec<(usize, f32)> = last
                .iter()
                .enumerate()
                .map(|(i, &v)| (i, v / temp))
                .collect();
            if top_k > 0 && top_k < indexed.len() {
                indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                indexed.truncate(top_k);
            }
            let max_v = indexed
                .iter()
                .map(|x| x.1)
                .fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<(usize, f64)> = indexed
                .into_iter()
                .map(|(i, v)| (i, ((v - max_v) as f64).exp()))
                .collect();
            let total_e: f64 = exps.iter().map(|x| x.1).sum();
            let r = rng.next_f64() * total_e;
            let mut acc = 0.0;
            let mut chosen = exps.last().map(|x| x.0).unwrap_or(0);
            for (idx, e) in exps {
                acc += e;
                if acc >= r {
                    chosen = idx;
                    break;
                }
            }
            tokens.push(chosen);
            generated.push(chosen);
            if let Some(ref mut cb) = on_token {
                if let Some(ch) = self.vocab.get(chosen) {
                    cb(ch);
                }
            }
        }
        let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
        (decode_tokens(&generated, &self.vocab), (max_new_tokens as f64) / elapsed)
    }

    pub fn save_checkpoint(&self, path: &str) -> Result<(), String> {
        let to_2d = |flat: &[f32], cols: usize| -> Vec<Vec<f32>> {
            flat.chunks(cols).map(|c| c.to_vec()).collect()
        };
        let d = self.embed_dim;
        let ckpt = ScratchCheckpoint {
            vocab: self.vocab.clone(),
            embed_dim: d,
            num_heads: self.num_heads,
            block_size: self.block_size,
            n_layer: self.n_layer,
            wte: to_2d(&self.wte, d),
            wpe: to_2d(&self.wpe, d),
            blocks: self
                .blocks
                .iter()
                .map(|b| BlockWeights {
                    ln1_g: b.ln1_g.clone(),
                    ln1_b: b.ln1_b.clone(),
                    wq: to_2d(&b.wq, d),
                    wk: to_2d(&b.wk, d),
                    wv: to_2d(&b.wv, d),
                    wo: to_2d(&b.wo, d),
                    ln2_g: b.ln2_g.clone(),
                    ln2_b: b.ln2_b.clone(),
                    w1: to_2d(&b.w1, 4 * d),
                    b1: b.b1.clone(),
                    w2: to_2d(&b.w2, d),
                    b2: b.b2.clone(),
                })
                .collect(),
            ln_f_g: self.ln_f_g.clone(),
            ln_f_b: self.ln_f_b.clone(),
            lm_head: to_2d(&self.lm_head, self.vocab_size),
        };
        if let Some(parent) = std::path::Path::new(path).parent() {
            let _ = fs::create_dir_all(parent);
        }
        let json = serde_json::to_string(&ckpt).map_err(|e| e.to_string())?;
        fs::write(path, json).map_err(|e| e.to_string())
    }

    pub fn load_checkpoint(path: &str) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
        let ckpt: ScratchCheckpoint = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let mut model = Self::new(
            ckpt.vocab,
            ckpt.embed_dim,
            ckpt.num_heads,
            ckpt.block_size,
            ckpt.n_layer,
            42,
        );
        let flatten = |m: Vec<Vec<f32>>| -> Vec<f32> { m.into_iter().flatten().collect() };
        model.wte = flatten(ckpt.wte);
        model.wpe = flatten(ckpt.wpe);
        model.blocks = ckpt
            .blocks
            .into_iter()
            .map(|b| BlockWeightsFlat {
                ln1_g: b.ln1_g,
                ln1_b: b.ln1_b,
                wq: flatten(b.wq),
                wk: flatten(b.wk),
                wv: flatten(b.wv),
                wo: flatten(b.wo),
                ln2_g: b.ln2_g,
                ln2_b: b.ln2_b,
                w1: flatten(b.w1),
                b1: b.b1,
                w2: flatten(b.w2),
                b2: b.b2,
            })
            .collect();
        model.ln_f_g = ckpt.ln_f_g;
        model.ln_f_b = ckpt.ln_f_b;
        model.lm_head = flatten(ckpt.lm_head);
        Ok(model)
    }
}

pub fn stress_matmul_and_attention(
    matrix_size: usize,
    attn_seq: usize,
    attn_dim: usize,
    iters: usize,
    seed: u64,
) -> serde_json::Value {
    let mut rng = DeterministicRng::new(seed);
    // Cap CPU scratch GEMM cleanly at 1024 if someone selects RTX 4000 4096 preset
    let actual_n = matrix_size.min(1024);
    let extrapolated = actual_n < matrix_size;

    let a: Vec<f32> = (0..actual_n * actual_n)
        .map(|_| (rng.next_f64() - 0.5) as f32)
        .collect();
    let b: Vec<f32> = (0..actual_n * actual_n)
        .map(|_| (rng.next_f64() - 0.5) as f32)
        .collect();

    let t0 = Instant::now();
    let mut c = vec![0.0f32; actual_n * actual_n];
    for _ in 0..iters {
        c.par_chunks_mut(actual_n)
            .enumerate()
            .for_each(|(i, c_row)| {
                c_row.fill(0.0);
                let a_row = &a[i * actual_n..(i + 1) * actual_n];
                for k in 0..actual_n {
                    let aik = a_row[k];
                    let b_row = &b[k * actual_n..(k + 1) * actual_n];
                    for j in 0..actual_n {
                        c_row[j] += aik * b_row[j];
                    }
                }
            });
    }
    let matmul_s = t0.elapsed().as_secs_f64().max(1e-9);
    let c_sum: f64 = c.iter().map(|&v| (v as f64).abs()).sum();
    let flops_actual = 2.0 * (actual_n as f64).powi(3) * (iters as f64);
    let matmul_gflops = (flops_actual / matmul_s) / 1e9;
    let mut matmul_ms = matmul_s * 1000.0;
    if extrapolated {
        matmul_ms *= ((matrix_size as f64) / (actual_n as f64)).powi(3);
    }

    // Causal Attention CPU parallel slice
    let s_len = attn_seq.min(256);
    let d_dim = attn_dim.min(128);
    let q: Vec<f32> = (0..s_len * d_dim).map(|_| (rng.next_f64() - 0.5) as f32).collect();
    let k_mat: Vec<f32> = (0..s_len * d_dim).map(|_| (rng.next_f64() - 0.5) as f32).collect();
    let v_mat: Vec<f32> = (0..s_len * d_dim).map(|_| (rng.next_f64() - 0.5) as f32).collect();
    let inv_sqrt = 1.0f32 / (d_dim as f32).sqrt();

    let t1 = Instant::now();
    let out_rows: Vec<Vec<f32>> = (0..s_len)
        .into_par_iter()
        .map(|t| {
            let qt = &q[t * d_dim..(t + 1) * d_dim];
            let mut scores = Vec::with_capacity(t + 1);
            let mut max_s = f32::NEG_INFINITY;
            for s in 0..=t {
                let ks = &k_mat[s * d_dim..(s + 1) * d_dim];
                let mut dot = 0.0f32;
                for m in 0..d_dim {
                    dot += qt[m] * ks[m];
                }
                let sc = dot * inv_sqrt;
                if sc > max_s {
                    max_s = sc;
                }
                scores.push(sc);
            }
            let mut sum_e = 0.0f32;
            for sc in &mut scores {
                *sc = (*sc - max_s).exp();
                sum_e += *sc;
            }
            let inv_e = 1.0 / sum_e;
            let mut out_row = vec![0.0f32; d_dim];
            for s in 0..=t {
                let p = scores[s] * inv_e;
                let vs = &v_mat[s * d_dim..(s + 1) * d_dim];
                for m in 0..d_dim {
                    out_row[m] += p * vs[m];
                }
            }
            out_row
        })
        .collect();
    let attn_s = t1.elapsed().as_secs_f64().max(1e-9);
    let out_sum: f64 = out_rows.iter().flatten().map(|&v| (v as f64).abs()).sum();
    let attn_flops = 4.0 * (s_len as f64) * (s_len as f64) * (d_dim as f64);
    let attn_gflops = (attn_flops / attn_s) / 1e9;
    let mut attn_ms = attn_s * 1000.0;
    if s_len < attn_seq || d_dim < attn_dim {
        attn_ms *= ((attn_seq as f64 / s_len as f64).powi(2)) * (attn_dim as f64 / d_dim as f64);
    }

    serde_json::json!({
        "device": "cpu",
        "matrix_size": matrix_size,
        "tested_size": actual_n,
        "extrapolated": extrapolated,
        "matmul_ms": (matmul_ms * 1000.0).round() / 1000.0,
        "matmul_gflops": (matmul_gflops * 100.0).round() / 100.0,
        "attn_ms": (attn_ms * 1000.0).round() / 1000.0,
        "attn_gflops": (attn_gflops * 100.0).round() / 100.0,
        "checksum": ((c_sum + out_sum) * 10000.0).round() / 10000.0,
    })
}
