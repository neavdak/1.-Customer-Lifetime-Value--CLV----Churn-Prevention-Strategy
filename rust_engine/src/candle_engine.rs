//! Hugging Face Candle GPU/CPU Engine (CUDA / Apple Metal / CPU).
//!
//! Compiled conditionally when the `candle` feature is enabled. Supports
//! NVIDIA CUDA (`--features cuda`), Apple Silicon Metal (`--features metal`),
//! or CPU fallback (`--features candle`). Always calls `device.synchronize()`
//! before stopping GPU timers.

use crate::scratch_gpt::{build_vocab, decode_tokens, encode_text, DeterministicRng};
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{
    layer_norm, linear, linear_no_bias, loss, ops, AdamW, Embedding, Init, LayerNorm, Linear,
    Module, Optimizer, ParamsAdamW, VarBuilder, VarMap,
};
use serde_json::json;
use std::time::Instant;

pub fn select_candle_device() -> (Device, &'static str) {
    #[cfg(feature = "cuda")]
    {
        if let Ok(Ok(dev)) = std::panic::catch_unwind(|| Device::new_cuda(0)) {
            return (dev, "cuda");
        }
    }
    #[cfg(feature = "metal")]
    {
        if let Ok(Ok(dev)) = std::panic::catch_unwind(|| Device::new_metal(0)) {
            return (dev, "metal");
        }
    }
    (Device::Cpu, "cpu")
}

pub fn candle_backend_status() -> serde_json::Value {
    let (_dev, kind) = select_candle_device();
    json!({
        "compiled": true,
        "cuda_feature": cfg!(feature = "cuda"),
        "metal_feature": cfg!(feature = "metal"),
        "active_device": kind,
    })
}

struct CausalSelfAttention {
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wo: Linear,
    num_heads: usize,
    head_dim: usize,
    causal_bias: Tensor,
}

impl CausalSelfAttention {
    fn new(
        embed_dim: usize,
        num_heads: usize,
        block_size: usize,
        vb: VarBuilder,
        dev: &Device,
    ) -> Result<Self> {
        let head_dim = embed_dim / num_heads;
        let wq = linear_no_bias(embed_dim, embed_dim, vb.pp("wq"))?;
        let wk = linear_no_bias(embed_dim, embed_dim, vb.pp("wk"))?;
        let wv = linear_no_bias(embed_dim, embed_dim, vb.pp("wv"))?;
        let wo = linear_no_bias(embed_dim, embed_dim, vb.pp("wo"))?;

        let mut mask = vec![0.0f32; block_size * block_size];
        for i in 0..block_size {
            for j in (i + 1)..block_size {
                mask[i * block_size + j] = -1e9f32;
            }
        }
        let causal_bias = Tensor::from_vec(mask, (1, 1, block_size, block_size), dev)?;
        Ok(Self {
            wq,
            wk,
            wv,
            wo,
            num_heads,
            head_dim,
            causal_bias,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, d) = x.dims3()?;
        let q = self
            .wq
            .forward(x)?
            .reshape((b, t, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .wk
            .forward(x)?
            .reshape((b, t, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .wv
            .forward(x)?
            .reshape((b, t, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut att = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
        let mask_slice = self.causal_bias.narrow(2, 0, t)?.narrow(3, 0, t)?;
        att = att.broadcast_add(&mask_slice)?;
        let probs = ops::softmax_last_dim(&att)?;
        let y = probs
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t, d))?;
        self.wo.forward(&y)
    }
}

struct TransformerBlock {
    ln1: LayerNorm,
    attn: CausalSelfAttention,
    ln2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

impl TransformerBlock {
    fn new(
        embed_dim: usize,
        num_heads: usize,
        block_size: usize,
        vb: VarBuilder,
        dev: &Device,
    ) -> Result<Self> {
        Ok(Self {
            ln1: layer_norm(embed_dim, 1e-5, vb.pp("ln1"))?,
            attn: CausalSelfAttention::new(embed_dim, num_heads, block_size, vb.pp("attn"), dev)?,
            ln2: layer_norm(embed_dim, 1e-5, vb.pp("ln2"))?,
            fc1: linear(embed_dim, 4 * embed_dim, vb.pp("fc1"))?,
            fc2: linear(4 * embed_dim, embed_dim, vb.pp("fc2"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = (x + self.attn.forward(&self.ln1.forward(x)?)?)?;
        let h = self.fc1.forward(&self.ln2.forward(&x)?)?.relu()?;
        let out = (x + self.fc2.forward(&h)?)?;
        Ok(out)
    }
}

struct CandleMiniGPT {
    wte: Embedding,
    wpe: Embedding,
    blocks: Vec<TransformerBlock>,
    ln_f: LayerNorm,
    lm_head: Linear,
    block_size: usize,
}

impl CandleMiniGPT {
    fn new(
        vocab_size: usize,
        embed_dim: usize,
        num_heads: usize,
        block_size: usize,
        n_layer: usize,
        vb: VarBuilder,
        dev: &Device,
    ) -> Result<Self> {
        let emb_init = Init::Randn { mean: 0.0, stdev: 0.02 };
        let wte_w = vb.pp("wte").get_with_hints((vocab_size, embed_dim), "weight", emb_init)?;
        let wpe_w = vb.pp("wpe").get_with_hints((block_size, embed_dim), "weight", emb_init)?;
        let wte = Embedding::new(wte_w, embed_dim);
        let wpe = Embedding::new(wpe_w, embed_dim);
        let mut blocks = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            blocks.push(TransformerBlock::new(
                embed_dim,
                num_heads,
                block_size,
                vb.pp(format!("b{i}")),
                dev,
            )?);
        }
        let ln_f = layer_norm(embed_dim, 1e-5, vb.pp("ln_f"))?;
        let lm_head = linear_no_bias(embed_dim, vocab_size, vb.pp("lm_head"))?;
        Ok(Self {
            wte,
            wpe,
            blocks,
            ln_f,
            lm_head,
            block_size,
        })
    }

    fn forward(&self, idx: &Tensor) -> Result<Tensor> {
        let (_b, t) = idx.dims2()?;
        let pos = Tensor::arange(0u32, t as u32, idx.device())?.unsqueeze(0)?;
        let tok_emb = self.wte.forward(idx)?;
        let pos_emb = self.wpe.forward(&pos)?;
        let mut x = tok_emb.broadcast_add(&pos_emb)?;
        for blk in &self.blocks {
            x = blk.forward(&x)?;
        }
        let x = self.ln_f.forward(&x)?;
        self.lm_head.forward(&x)
    }
}

fn sample_batch(
    data: &[u32],
    batch_size: usize,
    block_size: usize,
    rng: &mut DeterministicRng,
    dev: &Device,
) -> Result<(Tensor, Tensor)> {
    let max_start = data.len() - block_size - 1;
    let mut xb = Vec::with_capacity(batch_size * block_size);
    let mut yb = Vec::with_capacity(batch_size * block_size);
    for _ in 0..batch_size {
        let s = rng.randint(max_start);
        xb.extend_from_slice(&data[s..s + block_size]);
        yb.extend_from_slice(&data[s + 1..s + 1 + block_size]);
    }
    let x_t = Tensor::from_vec(xb, (batch_size, block_size), dev)?;
    let y_t = Tensor::from_vec(yb, (batch_size * block_size,), dev)?;
    Ok((x_t, y_t))
}

#[allow(clippy::too_many_arguments)]
pub fn train_and_eval_candle_gpt<F: FnMut(usize, f64, f64)>(
    corpus_text: &str,
    embed_dim: usize,
    num_heads: usize,
    block_size: usize,
    n_layer: usize,
    batch_size: usize,
    steps: usize,
    lr: f64,
    seed: u64,
    prompt: &str,
    max_new_tokens: usize,
    mut on_progress: F,
) -> Result<serde_json::Value> {
    let (device, device_kind) = select_candle_device();
    let _ = device.set_seed(seed);

    let (stoi, vocab) = build_vocab(corpus_text);
    let vocab_size = vocab.len();
    let data: Vec<u32> = encode_text(corpus_text, &stoi)
        .into_iter()
        .map(|v| v as u32)
        .collect();

    if data.len() <= block_size + 1 {
        candle_core::bail!("Corpus too short for block_size");
    }

    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = CandleMiniGPT::new(
        vocab_size, embed_dim, num_heads, block_size, n_layer, vb, &device,
    )?;

    let vars = varmap.all_vars();
    let param_count: usize = vars.iter().map(|v| v.elem_count()).sum();

    let mut opt = AdamW::new(
        vars,
        ParamsAdamW {
            lr,
            weight_decay: 0.01,
            ..Default::default()
        },
    )?;

    let mut rng = DeterministicRng::new(seed + 1);

    // Warmup 1 step on GPU so shader/kernel compilation doesn't skew steady throughput
    if device_kind != "cpu" {
        let (xb, yb) = sample_batch(&data, batch_size, block_size, &mut rng, &device)?;
        let logits = model.forward(&xb)?.reshape((batch_size * block_size, vocab_size))?;
        let loss_t = loss::cross_entropy(&logits, &yb)?;
        opt.backward_step(&loss_t)?;
        device.synchronize()?;
    }

    let mut loss_history = Vec::new();
    let report_every = (steps / 10).max(1);
    device.synchronize()?;
    let t_train0 = Instant::now();

    for step in 1..=steps {
        let (xb, yb) = sample_batch(&data, batch_size, block_size, &mut rng, &device)?;
        let logits = model.forward(&xb)?.reshape((batch_size * block_size, vocab_size))?;
        let loss_t = loss::cross_entropy(&logits, &yb)?;
        opt.backward_step(&loss_t)?;

        if step == 1 || step % report_every == 0 || step == steps {
            device.synchronize()?;
            let loss_val = loss_t.to_scalar::<f32>()? as f64;
            let elapsed_ms = t_train0.elapsed().as_secs_f64() * 1000.0;
            let rounded_loss = (loss_val * 10000.0).round() / 10000.0;
            let rounded_ms = (elapsed_ms * 100.0).round() / 100.0;
            loss_history.push(json!({
                "step": step,
                "loss": rounded_loss,
                "elapsed_ms": rounded_ms,
            }));
            on_progress(step, rounded_loss, rounded_ms);
        }
    }

    device.synchronize()?;
    let train_s = t_train0.elapsed().as_secs_f64().max(1e-9);
    let tokens_processed = (steps * batch_size * block_size) as f64;
    let train_tok_s = tokens_processed / train_s;

    // Autoregressive generation
    let mut ctx: Vec<usize> = encode_text(prompt, &stoi);
    if ctx.is_empty() {
        ctx.push(0);
    }
    let mut gen_rng = DeterministicRng::new(seed + 99);
    let mut generated = Vec::with_capacity(max_new_tokens);

    device.synchronize()?;
    let t_gen0 = Instant::now();
    for _ in 0..max_new_tokens {
        let start = ctx.len().saturating_sub(model.block_size);
        let slice_u32: Vec<u32> = ctx[start..].iter().map(|&v| v as u32).collect();
        let t_len = slice_u32.len();
        let idx_t = Tensor::from_vec(slice_u32, (1, t_len), &device)?;
        let logits = model.forward(&idx_t)?;
        let last_logits = logits.narrow(1, t_len - 1, 1)?.squeeze(0)?.squeeze(0)?;
        let logits_vec = last_logits.to_vec1::<f32>()?;

        let temp = 0.8f32;
        let mut indexed: Vec<(usize, f32)> = logits_vec
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v / temp))
            .collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        indexed.truncate(8.min(indexed.len()));

        let max_v = indexed[0].1;
        let exps: Vec<(usize, f64)> = indexed
            .into_iter()
            .map(|(i, v)| (i, ((v - max_v) as f64).exp()))
            .collect();
        let total_e: f64 = exps.iter().map(|x| x.1).sum();
        let r = gen_rng.next_f64() * total_e;
        let mut acc = 0.0;
        let mut chosen = exps.last().map(|x| x.0).unwrap_or(0);
        for (i, e) in exps {
            acc += e;
            if acc >= r {
                chosen = i;
                break;
            }
        }
        ctx.push(chosen);
        generated.push(chosen);
    }
    device.synchronize()?;
    let gen_s = t_gen0.elapsed().as_secs_f64().max(1e-9);
    let infer_tok_s = (max_new_tokens as f64) / gen_s;

    let initial_loss = loss_history
        .first()
        .and_then(|v| v.get("loss"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let final_loss = loss_history
        .last()
        .and_then(|v| v.get("loss"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);

    Ok(json!({
        "device": device_kind,
        "param_count": param_count,
        "train_ms": (train_s * 100000.0).round() / 100.0,
        "train_tok_per_sec": (train_tok_s * 10.0).round() / 10.0,
        "infer_ms": (gen_s * 100000.0).round() / 100.0,
        "infer_tok_per_sec": (infer_tok_s * 10.0).round() / 10.0,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_history": loss_history,
        "generated_text": decode_tokens(&generated, &vocab),
    }))
}

pub fn stress_candle_gpu(
    matrix_size: usize,
    attn_batch: usize,
    attn_heads: usize,
    attn_seq: usize,
    attn_dim: usize,
    iters: usize,
    seed: u64,
) -> Result<serde_json::Value> {
    let (device, device_kind) = select_candle_device();
    let _ = device.set_seed(seed);

    let a = Tensor::randn(0f32, 1f32, (matrix_size, matrix_size), &device)?;
    let b = Tensor::randn(0f32, 1f32, (matrix_size, matrix_size), &device)?;

    // Warmup
    let _ = a.matmul(&b)?;
    device.synchronize()?;

    let t0 = Instant::now();
    let mut c_opt: Option<Tensor> = None;
    for _ in 0..iters {
        c_opt = Some(a.matmul(&b)?);
    }
    device.synchronize()?;
    let matmul_s = t0.elapsed().as_secs_f64().max(1e-9);
    let c = c_opt.expect("iters >= 1");

    let matmul_flops = 2.0 * (matrix_size as f64).powi(3) * (iters as f64);
    let matmul_gflops = (matmul_flops / matmul_s) / 1e9;

    // Batched Multi-Head Scaled Dot-Product Attention
    let q = Tensor::randn(0f32, 1f32, (attn_batch, attn_heads, attn_seq, attn_dim), &device)?;
    let k = Tensor::randn(0f32, 1f32, (attn_batch, attn_heads, attn_seq, attn_dim), &device)?;
    let v = Tensor::randn(0f32, 1f32, (attn_batch, attn_heads, attn_seq, attn_dim), &device)?;
    let scale = 1.0 / (attn_dim as f64).sqrt();

    // Warmup
    let kt = k.transpose(2, 3)?.contiguous()?;
    let _ = ops::softmax_last_dim(&(q.matmul(&kt)? * scale)?)?.matmul(&v)?;
    device.synchronize()?;

    let t1 = Instant::now();
    let mut attn_opt: Option<Tensor> = None;
    for _ in 0..iters {
        let scores = (q.matmul(&kt)? * scale)?;
        let probs = ops::softmax_last_dim(&scores)?;
        attn_opt = Some(probs.matmul(&v)?);
    }
    device.synchronize()?;
    let attn_s = t1.elapsed().as_secs_f64().max(1e-9);
    let attn_out = attn_opt.expect("iters >= 1");

    let attn_flops = 4.0
        * (attn_batch as f64)
        * (attn_heads as f64)
        * (attn_seq as f64).powi(2)
        * (attn_dim as f64)
        * (iters as f64);
    let attn_gflops = (attn_flops / attn_s) / 1e9;

    let c_mean = c.abs()?.mean_all()?.to_scalar::<f32>()? as f64;
    let a_mean = attn_out.abs()?.mean_all()?.to_scalar::<f32>()? as f64;
    let checksum = ((c_mean + a_mean) * 1_000_000.0).round() / 1_000_000.0;

    Ok(json!({
        "device": device_kind,
        "matrix_size": matrix_size,
        "tested_size": matrix_size,
        "extrapolated": false,
        "matmul_ms": (matmul_s * 1000000.0).round() / 1000.0,
        "matmul_gflops": (matmul_gflops * 100.0).round() / 100.0,
        "attn_ms": (attn_s * 1000000.0).round() / 1000.0,
        "attn_gflops": (attn_gflops * 100.0).round() / 100.0,
        "checksum": checksum,
    }))
}
