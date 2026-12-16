//! Rust BPE Tokenizer & Parallel Vector Cosine Similarity RAG Benchmark.
//!
//! Mirrors `python_engine/bpe_rag.py` with identical deterministic vectors
//! and compares single-threaded Rust vs Rayon multi-core parallel execution.

use rayon::prelude::*;
use serde_json::json;
use std::collections::HashMap;
use std::time::Instant;

fn deterministic_vec(seed_idx: usize, dim: usize) -> Vec<f32> {
    let mut state = (seed_idx as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15);
    if state == 0 {
        state = 0x2545F4914F6CDD1D;
    }
    let mut vec = Vec::with_capacity(dim);
    let mut norm_sq = 0.0f64;
    for _ in 0..dim {
        let mut x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        let val = x.wrapping_mul(0x2545F4914F6CDD1D) >> 11;
        let f = (val as f64) * (1.0 / 9007199254740992.0) - 0.5;
        vec.push(f as f32);
        norm_sq += f * f;
    }
    let inv_n = (1.0 / if norm_sq > 0.0 { norm_sq.sqrt() } else { 1.0 }) as f32;
    for v in &mut vec {
        *v *= inv_n;
    }
    vec
}

pub fn train_bpe_and_encode(
    corpus_text: &str,
    merges: usize,
    repeat_encode: usize,
) -> serde_json::Value {
    let raw_bytes = corpus_text.as_bytes();
    let train_end = raw_bytes.len().min(24000);
    let mut ids: Vec<u32> = raw_bytes[..train_end].iter().map(|&b| b as u32).collect();
    let mut merge_rules: Vec<(u32, u32, u32)> = Vec::with_capacity(merges);

    let t0 = Instant::now();
    let mut next_id = 256u32;
    let mut counts: HashMap<u64, usize> = HashMap::with_capacity(4096);

    for _ in 0..merges {
        if ids.len() < 2 {
            break;
        }
        counts.clear();
        for w in ids.windows(2) {
            let key = ((w[0] as u64) << 32) | (w[1] as u64);
            *counts.entry(key).or_insert(0) += 1;
        }
        let mut best_key = 0u64;
        let mut best_cnt = 0usize;
        for (&k, &c) in &counts {
            if c > best_cnt || (c == best_cnt && k < best_key) {
                best_cnt = c;
                best_key = k;
            }
        }
        if best_cnt < 2 {
            break;
        }
        let a = (best_key >> 32) as u32;
        let b = (best_key & 0xFFFF_FFFF) as u32;
        let mut new_ids = Vec::with_capacity(ids.len());
        let mut i = 0;
        let n = ids.len();
        while i < n {
            if i + 1 < n && ids[i] == a && ids[i + 1] == b {
                new_ids.push(next_id);
                i += 2;
            } else {
                new_ids.push(ids[i]);
                i += 1;
            }
        }
        ids = new_ids;
        merge_rules.push((a, b, next_id));
        next_id += 1;
    }
    let train_s = t0.elapsed().as_secs_f64().max(1e-9);

    let mut encode_input: Vec<u32> = Vec::with_capacity(raw_bytes.len() * repeat_encode);
    for _ in 0..repeat_encode {
        encode_input.extend(raw_bytes.iter().map(|&b| b as u32));
    }
    let total_bytes = encode_input.len();

    let t1 = Instant::now();
    let mut enc_ids = encode_input;
    let mut scratch = Vec::with_capacity(enc_ids.len());
    for &(a, b, nid) in &merge_rules {
        scratch.clear();
        let mut i = 0;
        let n = enc_ids.len();
        while i < n {
            if i + 1 < n && enc_ids[i] == a && enc_ids[i + 1] == b {
                scratch.push(nid);
                i += 2;
            } else {
                scratch.push(enc_ids[i]);
                i += 1;
            }
        }
        std::mem::swap(&mut enc_ids, &mut scratch);
    }
    let encode_s = t1.elapsed().as_secs_f64().max(1e-9);

    let compression_ratio = (total_bytes as f64) / (enc_ids.len().max(1) as f64);
    let mb_s = ((total_bytes as f64) / (1024.0 * 1024.0)) / encode_s;

    json!({
        "merges_learned": merge_rules.len(),
        "bpe_train_ms": (train_s * 100000.0).round() / 100.0,
        "bpe_encode_ms": (encode_s * 100000.0).round() / 100.0,
        "bpe_encode_mb_s": (mb_s * 1000.0).round() / 1000.0,
        "encoded_token_count": enc_ids.len(),
        "compression_ratio": (compression_ratio * 100.0).round() / 100.0,
    })
}

pub fn benchmark_vector_search(
    num_docs: usize,
    dim: usize,
    num_queries: usize,
    top_k: usize,
) -> serde_json::Value {
    let docs: Vec<Vec<f32>> = (0..num_docs).map(|i| deterministic_vec(i, dim)).collect();
    let queries: Vec<Vec<f32>> = (0..num_queries)
        .map(|q| deterministic_vec(100_000 + q, dim))
        .collect();

    // Single-threaded Rust
    let t0 = Instant::now();
    let mut st_top: Vec<Vec<usize>> = Vec::with_capacity(num_queries);
    for q in &queries {
        let mut scores: Vec<(usize, f32)> = docs
            .iter()
            .enumerate()
            .map(|(idx, doc)| {
                let mut dot = 0.0f32;
                for j in 0..dim {
                    dot += doc[j] * q[j];
                }
                (idx, dot)
            })
            .collect();
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        st_top.push(scores.into_iter().take(top_k).map(|x| x.0).collect());
    }
    let st_s = t0.elapsed().as_secs_f64().max(1e-9);

    // Parallel Rayon across all CPU cores
    let t1 = Instant::now();
    let mt_top: Vec<Vec<usize>> = queries
        .iter()
        .map(|q| {
            let mut scores: Vec<(usize, f32)> = docs
                .par_iter()
                .enumerate()
                .map(|(idx, doc)| {
                    let mut dot = 0.0f32;
                    for j in 0..dim {
                        dot += doc[j] * q[j];
                    }
                    (idx, dot)
                })
                .collect();
            scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            scores.into_iter().take(top_k).map(|x| x.0).collect()
        })
        .collect();
    let mt_s = t1.elapsed().as_secs_f64().max(1e-9);

    let threads = rayon::current_num_threads();
    json!({
        "num_docs": num_docs,
        "dim": dim,
        "num_queries": num_queries,
        "threads": threads,
        "single_ms": (st_s * 100000.0).round() / 100.0,
        "single_qps": ((num_queries as f64 / st_s) * 100.0).round() / 100.0,
        "rayon_ms": (mt_s * 100000.0).round() / 100.0,
        "rayon_qps": ((num_queries as f64 / mt_s) * 100.0).round() / 100.0,
        "rayon_scaling": ((st_s / mt_s) * 100.0).round() / 100.0,
        "top_k_query0": st_top.first().cloned().unwrap_or_default(),
        "internal_match": st_top == mt_top,
    })
}
