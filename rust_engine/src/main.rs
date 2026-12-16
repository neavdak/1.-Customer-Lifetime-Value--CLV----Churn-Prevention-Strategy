//! Rust AI Benchmark Worker CLI (NDJSON protocol matching python_engine/cli.py).

mod bpe_rag;
#[cfg(feature = "candle")]
mod candle_engine;
mod clv_engine;
mod scratch_gpt;
mod sft_builder;

use crate::scratch_gpt::{
    build_vocab, encode_text, stress_matmul_and_attention, DeterministicRng, ScratchGPT,
};
use serde_json::json;
use std::env;
use std::fs;
use std::io::{self, Write};
use std::time::Instant;

fn emit(val: serde_json::Value) {
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "{}", val);
    let _ = out.flush();
}

#[cfg(unix)]
fn get_peak_rss_mb() -> f64 {
    #[repr(C)]
    struct Timeval {
        tv_sec: LibcLong,
        tv_usec: LibcSuseconds,
    }
    #[cfg(target_os = "macos")]
    type LibcLong = i64;
    #[cfg(target_os = "macos")]
    type LibcSuseconds = i32;
    #[cfg(not(target_os = "macos"))]
    type LibcLong = isize;
    #[cfg(not(target_os = "macos"))]
    type LibcSuseconds = isize;

    #[repr(C)]
    struct Rusage {
        ru_utime: Timeval,
        ru_stime: Timeval,
        ru_maxrss: i64,
        ru_ixrss: i64,
        ru_idrss: i64,
        ru_isrss: i64,
        ru_minflt: i64,
        ru_majflt: i64,
        ru_nswap: i64,
        ru_inblock: i64,
        ru_oublock: i64,
        ru_msgsnd: i64,
        ru_msgrcv: i64,
        ru_nsignals: i64,
        ru_nvcsw: i64,
        ru_nivcsw: i64,
    }

    extern "C" {
        fn getrusage(who: i32, usage: *mut Rusage) -> i32;
    }

    unsafe {
        let mut ru: Rusage = std::mem::zeroed();
        if getrusage(0, &mut ru) == 0 {
            #[cfg(target_os = "macos")]
            let mb = (ru.ru_maxrss as f64) / (1024.0 * 1024.0);
            #[cfg(not(target_os = "macos"))]
            let mb = (ru.ru_maxrss as f64) / 1024.0;
            return (mb * 1000.0).round() / 1000.0;
        }
    }
    0.0
}

#[cfg(not(unix))]
fn get_peak_rss_mb() -> f64 {
    0.0
}

struct Args {
    cmd: String,
    engine: String,
    corpus: String,
    checkpoint: String,
    save_checkpoint: String,
    embed_dim: usize,
    heads: usize,
    block_size: usize,
    layers: usize,
    batch_size: usize,
    steps: usize,
    quick_steps: usize,
    lr: f64,
    seed: u64,
    prompt: String,
    max_new_tokens: usize,
    matrix_size: usize,
    attn_batch: usize,
    attn_heads: usize,
    attn_seq: usize,
    attn_dim: usize,
    iters: usize,
    merges: usize,
    repeat_encode: usize,
    num_docs: usize,
    vec_dim: usize,
    num_queries: usize,
    top_k: usize,
    csv: String,
    scale: usize,
    epochs: usize,
    discount_rate: f64,
    retention_lift: f64,
    mc_scenarios: usize,
    out_jsonl: String,
    max_examples: usize,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            cmd: String::new(),
            engine: "rust_scratch".to_string(),
            corpus: "data/corpus.txt".to_string(),
            checkpoint: String::new(),
            save_checkpoint: String::new(),
            embed_dim: 24,
            heads: 4,
            block_size: 24,
            layers: 1,
            batch_size: 4,
            steps: 30,
            quick_steps: 15,
            lr: 3e-3,
            seed: 42,
            prompt: "Neural ".to_string(),
            max_new_tokens: 64,
            matrix_size: 256,
            attn_batch: 4,
            attn_heads: 4,
            attn_seq: 128,
            attn_dim: 64,
            iters: 3,
            merges: 120,
            repeat_encode: 8,
            num_docs: 3000,
            vec_dim: 128,
            num_queries: 20,
            top_k: 5,
            csv: "data/raw/Telco-Customer-Churn.csv".to_string(),
            scale: 1,
            epochs: 80,
            discount_rate: 0.15,
            retention_lift: 0.40,
            mc_scenarios: 1500,
            out_jsonl: "data/rust_sft_dataset.jsonl".to_string(),
            max_examples: 4000,
        }
    }
}

fn parse_args() -> Result<Args, String> {
    let raw: Vec<String> = env::args().collect();
    if raw.len() < 2 {
        return Err("Missing subcommand (info | train-gpt | generate | stress-gpu | bpe-rag)".into());
    }
    let mut a = Args::default();
    a.cmd = raw[1].clone();
    let mut i = 2;
    while i < raw.len() {
        let flag = raw[i].as_str();
        let next = |idx: usize| -> Result<String, String> {
            raw.get(idx + 1)
                .cloned()
                .ok_or_else(|| format!("Missing value for {flag}"))
        };
        match flag {
            "--engine" => a.engine = next(i)?,
            "--corpus" => a.corpus = next(i)?,
            "--checkpoint" => a.checkpoint = next(i)?,
            "--save-checkpoint" => a.save_checkpoint = next(i)?,
            "--embed-dim" => a.embed_dim = next(i)?.parse().map_err(|_| "bad --embed-dim")?,
            "--heads" => a.heads = next(i)?.parse().map_err(|_| "bad --heads")?,
            "--block-size" => a.block_size = next(i)?.parse().map_err(|_| "bad --block-size")?,
            "--layers" => a.layers = next(i)?.parse().map_err(|_| "bad --layers")?,
            "--batch-size" => a.batch_size = next(i)?.parse().map_err(|_| "bad --batch-size")?,
            "--steps" => a.steps = next(i)?.parse().map_err(|_| "bad --steps")?,
            "--quick-steps" => a.quick_steps = next(i)?.parse().map_err(|_| "bad --quick-steps")?,
            "--lr" => a.lr = next(i)?.parse().map_err(|_| "bad --lr")?,
            "--seed" => a.seed = next(i)?.parse().map_err(|_| "bad --seed")?,
            "--prompt" => a.prompt = next(i)?,
            "--max-new-tokens" => {
                a.max_new_tokens = next(i)?.parse().map_err(|_| "bad --max-new-tokens")?
            }
            "--matrix-size" => a.matrix_size = next(i)?.parse().map_err(|_| "bad --matrix-size")?,
            "--attn-batch" => a.attn_batch = next(i)?.parse().map_err(|_| "bad --attn-batch")?,
            "--attn-heads" => a.attn_heads = next(i)?.parse().map_err(|_| "bad --attn-heads")?,
            "--attn-seq" => a.attn_seq = next(i)?.parse().map_err(|_| "bad --attn-seq")?,
            "--attn-dim" => a.attn_dim = next(i)?.parse().map_err(|_| "bad --attn-dim")?,
            "--iters" => a.iters = next(i)?.parse().map_err(|_| "bad --iters")?,
            "--merges" => a.merges = next(i)?.parse().map_err(|_| "bad --merges")?,
            "--repeat-encode" => {
                a.repeat_encode = next(i)?.parse().map_err(|_| "bad --repeat-encode")?
            }
            "--num-docs" => a.num_docs = next(i)?.parse().map_err(|_| "bad --num-docs")?,
            "--vec-dim" => a.vec_dim = next(i)?.parse().map_err(|_| "bad --vec-dim")?,
            "--num-queries" => a.num_queries = next(i)?.parse().map_err(|_| "bad --num-queries")?,
            "--top-k" => a.top_k = next(i)?.parse().map_err(|_| "bad --top-k")?,
            "--csv" => a.csv = next(i)?,
            "--scale" => a.scale = next(i)?.parse().map_err(|_| "bad --scale")?,
            "--epochs" => a.epochs = next(i)?.parse().map_err(|_| "bad --epochs")?,
            "--discount-rate" => {
                a.discount_rate = next(i)?.parse().map_err(|_| "bad --discount-rate")?
            }
            "--retention-lift" => {
                a.retention_lift = next(i)?.parse().map_err(|_| "bad --retention-lift")?
            }
            "--mc-scenarios" => {
                a.mc_scenarios = next(i)?.parse().map_err(|_| "bad --mc-scenarios")?
            }
            "--out-jsonl" => a.out_jsonl = next(i)?,
            "--max-examples" => {
                a.max_examples = next(i)?.parse().map_err(|_| "bad --max-examples")?
            }
            "--threads" => {
                let _ = next(i)?;
            }
            other => return Err(format!("Unknown flag: {other}")),
        }
        i += 2;
    }
    Ok(a)
}

fn cmd_info() {
    emit(json!({"type": "ready", "engine": "rust"}));
    #[cfg(feature = "candle")]
    let candle_info = candle_engine::candle_backend_status();
    #[cfg(not(feature = "candle"))]
    let candle_info = json!({
        "compiled": false,
        "cuda_feature": false,
        "metal_feature": false,
        "active_device": "none",
    });

    emit(json!({
        "type": "result",
        "engine": "rust",
        "data": {
            "rayon_threads": rayon::current_num_threads(),
            "candle": candle_info,
            "peak_rss_mb": get_peak_rss_mb(),
        }
    }));
}

fn cmd_train_gpt(a: &Args) -> Result<(), String> {
    emit(json!({"type": "ready", "engine": a.engine}));
    let corpus = fs::read_to_string(&a.corpus).map_err(|e| format!("Failed reading corpus: {e}"))?;

    if a.engine == "rust_candle" {
        #[cfg(feature = "candle")]
        {
            let mut res = candle_engine::train_and_eval_candle_gpt(
                &corpus,
                a.embed_dim,
                a.heads,
                a.block_size,
                a.layers,
                a.batch_size,
                a.steps,
                a.lr,
                a.seed,
                &a.prompt,
                a.max_new_tokens,
                |step, loss, elapsed_ms| {
                    emit(json!({
                        "type": "progress",
                        "engine": "rust_candle",
                        "step": step,
                        "loss": loss,
                        "elapsed_ms": elapsed_ms,
                    }));
                },
            )
            .map_err(|e| format!("Candle error: {e}"))?;
            res["peak_rss_mb"] = json!(get_peak_rss_mb());
            emit(json!({"type": "result", "engine": "rust_candle", "data": res}));
            return Ok(());
        }
        #[cfg(not(feature = "candle"))]
        {
            return Err("rust_engine was compiled without the `candle` feature".into());
        }
    }

    let (stoi, vocab) = build_vocab(&corpus);
    let data = encode_text(&corpus, &stoi);
    if data.len() <= a.block_size + 1 {
        return Err("Corpus too short for block_size".into());
    }

    let mut model = ScratchGPT::new(vocab, a.embed_dim, a.heads, a.block_size, a.layers, a.seed);
    let mut rng = DeterministicRng::new(a.seed + 1);
    let report_every = (a.steps / 10).max(1);
    let mut loss_history = Vec::new();

    let t_train0 = Instant::now();
    for step in 1..=a.steps {
        let loss = model.train_step(&data, a.batch_size, &mut rng, a.lr as f32);
        if step == 1 || step % report_every == 0 || step == a.steps {
            let elapsed_ms = (t_train0.elapsed().as_secs_f64() * 100000.0).round() / 100.0;
            let rounded_loss = ((loss as f64) * 10000.0).round() / 10000.0;
            let entry = json!({"step": step, "loss": rounded_loss, "elapsed_ms": elapsed_ms});
            loss_history.push(entry);
            emit(json!({
                "type": "progress",
                "engine": "rust_scratch",
                "step": step,
                "loss": rounded_loss,
                "elapsed_ms": elapsed_ms,
            }));
        }
    }
    let train_s = t_train0.elapsed().as_secs_f64().max(1e-9);
    let tokens_processed = (a.steps * a.batch_size * a.block_size) as f64;
    let train_tok_s = tokens_processed / train_s;

    if !a.save_checkpoint.is_empty() {
        model.save_checkpoint(&a.save_checkpoint)?;
    }

    let (generated, infer_tok_s) = model.generate::<fn(&str)>(
        &a.prompt,
        a.max_new_tokens,
        0.8,
        8,
        a.seed + 99,
        None,
    );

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

    emit(json!({
        "type": "result",
        "engine": "rust_scratch",
        "data": {
            "device": "cpu",
            "param_count": model.param_count(),
            "train_ms": (train_s * 100000.0).round() / 100.0,
            "train_tok_per_sec": (train_tok_s * 10.0).round() / 10.0,
            "infer_ms": (((a.max_new_tokens as f64) / infer_tok_s.max(1e-9)) * 100000.0).round() / 100.0,
            "infer_tok_per_sec": (infer_tok_s * 10.0).round() / 10.0,
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "loss_history": loss_history,
            "generated_text": generated,
            "checksum": model.checksum(),
            "peak_rss_mb": get_peak_rss_mb(),
        }
    }));
    Ok(())
}

fn cmd_generate(a: &Args) -> Result<(), String> {
    emit(json!({"type": "ready", "engine": "rust_scratch"}));
    let model = if !a.checkpoint.is_empty() && std::path::Path::new(&a.checkpoint).exists() {
        ScratchGPT::load_checkpoint(&a.checkpoint)?
    } else {
        let corpus =
            fs::read_to_string(&a.corpus).map_err(|e| format!("Failed reading corpus: {e}"))?;
        let (stoi, vocab) = build_vocab(&corpus);
        let data = encode_text(&corpus, &stoi);
        let mut m = ScratchGPT::new(vocab, a.embed_dim, a.heads, a.block_size, a.layers, a.seed);
        let mut rng = DeterministicRng::new(a.seed + 1);
        for _ in 0..a.quick_steps {
            m.train_step(&data, a.batch_size, &mut rng, a.lr as f32);
        }
        m
    };

    let (generated, infer_tok_s) = model.generate(
        &a.prompt,
        a.max_new_tokens,
        0.8,
        8,
        a.seed + 77,
        Some(|ch: &str| {
            emit(json!({"type": "token", "engine": "rust_scratch", "token": ch}));
        }),
    );

    emit(json!({
        "type": "result",
        "engine": "rust_scratch",
        "data": {
            "generated_text": generated,
            "infer_tok_per_sec": (infer_tok_s * 10.0).round() / 10.0,
            "peak_rss_mb": get_peak_rss_mb(),
        }
    }));
    Ok(())
}

fn cmd_stress_gpu(a: &Args) -> Result<(), String> {
    emit(json!({"type": "ready", "engine": a.engine}));
    let mut res = if a.engine == "rust_candle" {
        #[cfg(feature = "candle")]
        {
            candle_engine::stress_candle_gpu(
                a.matrix_size,
                a.attn_batch,
                a.attn_heads,
                a.attn_seq,
                a.attn_dim,
                a.iters,
                a.seed,
            )
            .map_err(|e| format!("Candle stress error: {e}"))?
        }
        #[cfg(not(feature = "candle"))]
        {
            return Err("rust_engine compiled without candle feature".into());
        }
    } else {
        stress_matmul_and_attention(a.matrix_size, a.attn_seq, a.attn_dim, 1, a.seed)
    };
    res["peak_rss_mb"] = json!(get_peak_rss_mb());
    emit(json!({"type": "result", "engine": a.engine, "data": res}));
    Ok(())
}

fn cmd_bpe_rag(a: &Args) -> Result<(), String> {
    emit(json!({"type": "ready", "engine": "rust_scratch"}));
    let corpus = fs::read_to_string(&a.corpus).map_err(|e| format!("Failed reading corpus: {e}"))?;
    let bpe = bpe_rag::train_bpe_and_encode(&corpus, a.merges, a.repeat_encode);
    let rag = bpe_rag::benchmark_vector_search(a.num_docs, a.vec_dim, a.num_queries, a.top_k);
    emit(json!({
        "type": "result",
        "engine": "rust_scratch",
        "data": {
            "bpe": bpe,
            "rag": rag,
            "peak_rss_mb": get_peak_rss_mb(),
        }
    }));
    Ok(())
}

fn cmd_clv_bench(a: &Args) -> Result<(), String> {
    emit(json!({"type": "ready", "engine": "rust_scratch"}));
    let mut res = clv_engine::run_clv_benchmark(
        &a.csv,
        a.scale,
        a.epochs,
        a.discount_rate,
        a.retention_lift,
        a.mc_scenarios,
        a.seed,
    )?;
    res["peak_rss_mb"] = json!(get_peak_rss_mb());
    emit(json!({
        "type": "result",
        "engine": "rust_scratch",
        "data": res,
    }));
    Ok(())
}

fn cmd_prepare_sft(a: &Args) -> Result<(), String> {
    emit(json!({"type": "ready", "engine": "rust_scratch"}));
    let res = sft_builder::build_rust_sft_dataset(&a.csv, &a.out_jsonl, a.max_examples)?;
    emit(json!({
        "type": "result",
        "engine": "rust_scratch",
        "data": res,
    }));
    Ok(())
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(msg) => {
            emit(json!({"type": "error", "engine": "rust", "message": msg}));
            std::process::exit(1);
        }
    };

    let res = match args.cmd.as_str() {
        "info" => {
            cmd_info();
            Ok(())
        }
        "train-gpt" => cmd_train_gpt(&args),
        "generate" => cmd_generate(&args),
        "stress-gpu" => cmd_stress_gpu(&args),
        "bpe-rag" => cmd_bpe_rag(&args),
        "clv-bench" => cmd_clv_bench(&args),
        "prepare-sft" => cmd_prepare_sft(&args),
        other => Err(format!("Unknown subcommand: {other}")),
    };

    if let Err(msg) = res {
        emit(json!({"type": "error", "engine": args.engine, "message": msg}));
        std::process::exit(1);
    }
}
