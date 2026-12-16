//! Native Rust + Rayon CLV, Churn Risk, Linear SHAP & Monte Carlo ROI Engine.
//!
//! Implements the exact deterministic feature engineering, L2-regularized Logistic Regression,
//! discounted 12-month CLV model, 2x2 prioritization matrix, ROI curve, and xorshift64*
//! Monte Carlo simulation protocol as `python_engine/clv_engine.py`.

use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::time::Instant;

const NUM_FEATURES: usize = 16;
const FEATURE_NAMES: [&str; NUM_FEATURES] = [
    "tenure",
    "monthly_charges",
    "total_charges",
    "avg_monthly_spend",
    "spend_ratio",
    "senior_citizen",
    "has_partner",
    "has_dependents",
    "contract_m2m",
    "contract_two_year",
    "internet_fiber",
    "internet_none",
    "payment_echeck",
    "paperless_billing",
    "security_support_count",
    "streaming_count",
];

#[inline]
fn xorshift64_next(state: u64) -> (u64, f64) {
    let mut x = if state == 0 { 0x9E3779B97F4A7C15 } else { state };
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    let out = x.wrapping_mul(2685821657736338717);
    let u = ((out >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    (x, u)
}

#[inline]
fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

#[inline]
fn round_n(v: f64, digits: i32) -> f64 {
    let p = 10f64.powi(digits);
    (v * p).round() / p
}

fn median(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

fn compute_roc_auc(y_true: &[u8], y_score: &[f64]) -> f64 {
    let mut pairs: Vec<(f64, u8)> = y_score.iter().copied().zip(y_true.iter().copied()).collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let n_pos: usize = y_true.iter().map(|&y| y as usize).sum();
    let n_neg = y_true.len().saturating_sub(n_pos);
    if n_pos == 0 || n_neg == 0 {
        return 0.5;
    }
    let mut tp = 0.0f64;
    let mut fp = 0.0f64;
    let mut prev_tp = 0.0f64;
    let mut prev_fp = 0.0f64;
    let mut auc = 0.0f64;
    for (_, y) in pairs {
        if y == 1 {
            tp += 1.0;
        } else {
            fp += 1.0;
        }
        auc += (fp - prev_fp) * (tp + prev_tp) * 0.5;
        prev_tp = tp;
        prev_fp = fp;
    }
    auc / ((n_pos * n_neg) as f64)
}

fn map_crm_action(top1: &str, top2: &str) -> &'static str {
    let has = |name: &str| top1 == name || top2 == name;
    if has("payment_echeck") || has("paperless_billing") {
        "Payment friction fix: Offer auto-pay switch bonus & retry outreach"
    } else if has("monthly_charges")
        || has("internet_fiber")
        || has("spend_ratio")
        || has("avg_monthly_spend")
    {
        "Price relief: Targeted retention discount on next billing cycle"
    } else if has("contract_m2m") || has("tenure") || has("security_support_count") {
        "Contract upgrade: Annual plan bundle + free security/support add-on"
    } else {
        "Lifecycle check-in: VIP milestone reward or onboarding concierge"
    }
}

struct TelcoData {
    ids: Vec<String>,
    feats: Vec<[f64; NUM_FEATURES]>,
    labels: Vec<u8>,
    meta: Vec<(f64, f64, u8, u8)>,
}

fn load_telco_records(csv_path: &str, scale_factor: usize) -> Result<TelcoData, String> {
    let raw = fs::read_to_string(csv_path)
        .map_err(|e| format!("Failed reading Telco CSV ({csv_path}): {e}"))?;

    let mut base_ids = Vec::new();
    let mut base_feats = Vec::new();
    let mut base_labels = Vec::new();
    let mut base_meta = Vec::new();

    for (line_idx, line) in raw.lines().enumerate() {
        if line_idx == 0 || line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() < 21 {
            continue;
        }
        let cid = cols[0].trim().to_string();
        let senior = if cols[2].trim() == "1" { 1.0 } else { 0.0 };
        let partner = if cols[3].trim() == "Yes" { 1.0 } else { 0.0 };
        let dependents = if cols[4].trim() == "Yes" { 1.0 } else { 0.0 };
        let tenure: f64 = cols[5].trim().parse().unwrap_or(0.0);
        let internet = cols[8].trim();
        let internet_fiber = if internet == "Fiber optic" { 1.0 } else { 0.0 };
        let internet_none = if internet == "No" { 1.0 } else { 0.0 };
        let sec_sup: f64 = [9usize, 10, 11, 12]
            .iter()
            .filter(|&&idx| cols[idx].trim() == "Yes")
            .count() as f64;
        let streaming: f64 = [13usize, 14]
            .iter()
            .filter(|&&idx| cols[idx].trim() == "Yes")
            .count() as f64;
        let contract = cols[15].trim();
        let contract_m2m = if contract == "Month-to-month" { 1.0 } else { 0.0 };
        let contract_two = if contract == "Two year" { 1.0 } else { 0.0 };
        let paperless = if cols[16].trim() == "Yes" { 1.0 } else { 0.0 };
        let payment_echeck = if cols[17].trim() == "Electronic check" { 1.0 } else { 0.0 };
        let monthly: f64 = cols[18].trim().parse().unwrap_or(0.0);
        let total: f64 = cols[19]
            .trim()
            .parse()
            .unwrap_or_else(|_| monthly * tenure.max(1.0));
        let avg_spend = total / tenure.max(1.0);
        let spend_ratio = monthly / avg_spend.max(1.0);
        let churn: u8 = if cols[20].trim() == "Yes" { 1 } else { 0 };

        base_ids.push(cid);
        base_feats.push([
            tenure,
            monthly,
            total,
            avg_spend,
            spend_ratio,
            senior,
            partner,
            dependents,
            contract_m2m,
            contract_two,
            internet_fiber,
            internet_none,
            payment_echeck,
            paperless,
            sec_sup,
            streaming,
        ]);
        base_labels.push(churn);
        base_meta.push((tenure, monthly, contract_m2m as u8, contract_two as u8));
    }

    let scale = scale_factor.max(1);
    if scale == 1 {
        return Ok(TelcoData {
            ids: base_ids,
            feats: base_feats,
            labels: base_labels,
            meta: base_meta,
        });
    }

    let cap = base_ids.len() * scale;
    let mut ids = Vec::with_capacity(cap);
    let mut feats = Vec::with_capacity(cap);
    let mut labels = Vec::with_capacity(cap);
    let mut meta = Vec::with_capacity(cap);

    for rep in 0..scale {
        let m_mult = if rep == 0 {
            1.0
        } else {
            1.0 + (((rep % 7) as i32 - 3) as f64) * 0.015
        };
        let t_delta = if rep == 0 {
            0.0
        } else {
            ((rep % 5) as i32 - 2) as f64
        };
        for i in 0..base_ids.len() {
            let cid = if rep == 0 {
                base_ids[i].clone()
            } else {
                format!("{}-R{}", base_ids[i], rep)
            };
            let mut row = base_feats[i];
            if rep > 0 {
                let ten = (row[0] + t_delta).max(0.0);
                let mon = (row[1] * m_mult).max(5.0);
                let tot = (row[2] * m_mult).max(mon);
                let avg = tot / ten.max(1.0);
                row[0] = ten;
                row[1] = mon;
                row[2] = tot;
                row[3] = avg;
                row[4] = mon / avg.max(1.0);
                meta.push((ten, mon, base_meta[i].2, base_meta[i].3));
            } else {
                meta.push(base_meta[i]);
            }
            ids.push(cid);
            feats.push(row);
            labels.push(base_labels[i]);
        }
    }

    Ok(TelcoData {
        ids,
        feats,
        labels,
        meta,
    })
}

#[inline]
fn simulate_one_scenario(
    probs: &[f64],
    clvs: &[f64],
    discount_rate: f64,
    retention_lift: f64,
    s: usize,
    seed: u64,
) -> f64 {
    let mut st = seed ^ ((s as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15));
    let (st1, u0) = xorshift64_next(st);
    let (st2, u1) = xorshift64_next(st1);
    st = st2;
    let lift_s = retention_lift * (0.70 + 0.60 * u0);
    let shock_s = 0.85 + 0.30 * u1;

    let mut gross = 0.0f64;
    let mut cost = 0.0f64;
    for i in 0..probs.len() {
        let (next_st, u) = xorshift64_next(st);
        st = next_st;
        let p_eff = (probs[i] * shock_s).min(1.0);
        let c_val = clvs[i];
        cost += c_val * discount_rate;
        if u < p_eff {
            gross += c_val * lift_s;
        }
    }
    gross - cost
}

pub fn run_clv_benchmark(
    csv_path: &str,
    scale_factor: usize,
    epochs: usize,
    discount_rate: f64,
    retention_lift: f64,
    mc_scenarios: usize,
    seed: u64,
) -> Result<Value, String> {
    let n_threads = rayon::current_num_threads();

    // Stage 1: CSV ETL & Leak-Free Standardization
    let t_etl0 = Instant::now();
    let data = load_telco_records(csv_path, scale_factor)?;
    let n_total = data.ids.len();

    let mut train_idx = Vec::with_capacity((n_total * 4) / 5 + 1);
    let mut test_idx = Vec::with_capacity(n_total / 5 + 1);
    for i in 0..n_total {
        if i % 5 == 0 {
            test_idx.push(i);
        } else {
            train_idx.push(i);
        }
    }
    let n_train = train_idx.len();
    let n_test = test_idx.len();

    let mut means = [0.0f64; NUM_FEATURES];
    for &idx in &train_idx {
        let row = &data.feats[idx];
        for j in 0..NUM_FEATURES {
            means[j] += row[j];
        }
    }
    for m in &mut means {
        *m /= (n_train.max(1)) as f64;
    }

    let mut stds = [0.0f64; NUM_FEATURES];
    for &idx in &train_idx {
        let row = &data.feats[idx];
        for j in 0..NUM_FEATURES {
            let d = row[j] - means[j];
            stds[j] += d * d;
        }
    }
    for s in &mut stds {
        let v = (*s / (n_train.max(1)) as f64).sqrt();
        *s = if v > 1e-6 { v } else { 1.0 };
    }

    let x_train: Vec<[f64; NUM_FEATURES]> = train_idx
        .par_iter()
        .map(|&idx| {
            let mut out = [0.0f64; NUM_FEATURES];
            let row = &data.feats[idx];
            for j in 0..NUM_FEATURES {
                out[j] = (row[j] - means[j]) / stds[j];
            }
            out
        })
        .collect();
    let y_train: Vec<u8> = train_idx.iter().map(|&idx| data.labels[idx]).collect();

    let x_test: Vec<[f64; NUM_FEATURES]> = test_idx
        .par_iter()
        .map(|&idx| {
            let mut out = [0.0f64; NUM_FEATURES];
            let row = &data.feats[idx];
            for j in 0..NUM_FEATURES {
                out[j] = (row[j] - means[j]) / stds[j];
            }
            out
        })
        .collect();
    let y_test: Vec<u8> = test_idx.iter().map(|&idx| data.labels[idx]).collect();
    let etl_ms = t_etl0.elapsed().as_secs_f64() * 1000.0;

    // Stage 2: L2-Regularized Logistic Regression Training (Rayon parallel gradient reduction)
    let t_train0 = Instant::now();
    let mut weights = [0.0f64; NUM_FEATURES];
    let mut bias = 0.0f64;
    let lr = 0.35f64;
    let l2 = 0.005f64;
    let inv_n = 1.0 / (n_train.max(1)) as f64;

    for _ in 0..epochs {
        let (grad_w, grad_b) = x_train
            .par_iter()
            .zip(y_train.par_iter())
            .fold(
                || ([0.0f64; NUM_FEATURES], 0.0f64),
                |(mut gw, mut gb), (row, &y)| {
                    let mut z = bias;
                    for j in 0..NUM_FEATURES {
                        z += weights[j] * row[j];
                    }
                    let err = sigmoid(z) - (y as f64);
                    gb += err;
                    for j in 0..NUM_FEATURES {
                        gw[j] += err * row[j];
                    }
                    (gw, gb)
                },
            )
            .reduce(
                || ([0.0f64; NUM_FEATURES], 0.0f64),
                |(mut a_w, a_b), (b_w, b_b)| {
                    for j in 0..NUM_FEATURES {
                        a_w[j] += b_w[j];
                    }
                    (a_w, a_b + b_b)
                },
            );

        bias -= lr * (grad_b * inv_n);
        for j in 0..NUM_FEATURES {
            weights[j] -= lr * (grad_w[j] * inv_n + l2 * weights[j]);
        }
    }
    let train_ms = t_train0.elapsed().as_secs_f64() * 1000.0;

    // Stage 3: Churn Scoring, 12-Month CLV, Linear SHAP, 2x2 Matrix & ROI Curve
    let t_score0 = Instant::now();
    let scored: Vec<(f64, f64, f64, f64)> = (0..n_test)
        .into_par_iter()
        .map(|i| {
            let row = &x_test[i];
            let mut z = bias;
            for j in 0..NUM_FEATURES {
                z += weights[j] * row[j];
            }
            let p = sigmoid(z);
            let diff = p - (y_test[i] as f64);
            let brier = diff * diff;

            let (tenure, monthly, is_m2m, is_two) = data.meta[test_idx[i]];
            // Baseline 12-month discounted CLV if retained (independent of next-month churn risk)
            let base_r = 0.90 + 0.08 * (tenure / (tenure + 12.0));
            let c_adj = if is_m2m != 0 {
                -0.02
            } else if is_two != 0 {
                0.03
            } else {
                0.01
            };
            let r = (base_r + c_adj).clamp(0.84, 0.992);
            let mut clv = 0.0f64;
            let mut r_pow = 1.0f64;
            let mut d_pow = 1.0f64;
            for _ in 0..12 {
                r_pow *= r;
                d_pow *= 1.01;
                clv += monthly * (r_pow / d_pow);
            }
            (p, clv, p * clv, brier)
        })
        .collect();

    let test_probs: Vec<f64> = scored.iter().map(|s| s.0).collect();
    let test_clvs: Vec<f64> = scored.iter().map(|s| s.1).collect();
    let test_rar: Vec<f64> = scored.iter().map(|s| s.2).collect();
    let brier_score: f64 = scored.iter().map(|s| s.3).sum::<f64>() / (n_test.max(1) as f64);
    let roc_auc = compute_roc_auc(&y_test, &test_probs);

    let clv_cutoff = median(&test_clvs);
    let risk_cutoff = median(&test_probs);

    let mut q_hh = 0usize;
    let mut q_hl = 0usize;
    let mut q_lh = 0usize;
    let mut q_ll = 0usize;
    for i in 0..n_test {
        match (test_clvs[i] >= clv_cutoff, test_probs[i] >= risk_cutoff) {
            (true, true) => q_hh += 1,
            (true, false) => q_hl += 1,
            (false, true) => q_lh += 1,
            (false, false) => q_ll += 1,
        }
    }

    let mut order_rar: Vec<usize> = (0..n_test).collect();
    order_rar.sort_by(|&a, &b| test_rar[b].total_cmp(&test_rar[a]));

    let mut order_prob: Vec<usize> = (0..n_test).collect();
    order_prob.sort_by(|&a, &b| test_probs[b].total_cmp(&test_probs[a]));

    let n_top10 = ((n_test as f64) * 0.10).ceil().max(1.0) as usize;
    let precision_at_10: f64 = order_prob[..n_top10]
        .iter()
        .map(|&i| y_test[i] as f64)
        .sum::<f64>()
        / (n_top10 as f64);

    let roi_for = |indices: &[usize]| -> (Value, f64) {
        let tot_clv: f64 = indices.iter().map(|&i| test_clvs[i]).sum();
        let rar: f64 = indices.iter().map(|&i| test_rar[i]).sum();
        let cost = tot_clv * discount_rate;
        let gross = rar * retention_lift;
        let net = gross - cost;
        (
            json!({
                "accounts": indices.len(),
                "total_clv_12m": round_n(tot_clv, 2),
                "expected_revenue_at_risk": round_n(rar, 2),
                "retention_discount_cost": round_n(cost, 2),
                "gross_revenue_saved": round_n(gross, 2),
                "net_revenue_saved": round_n(net, 2),
            }),
            round_n(net, 2),
        )
    };

    let mut roi_curve = Vec::new();
    let mut opt_pct = 10.0f64;
    let mut opt_net = f64::NEG_INFINITY;
    for pct in [0.05f64, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50] {
        let k = (((n_test as f64) * pct).ceil().max(1.0) as usize).min(n_test);
        let (mut m, net) = roi_for(&order_rar[..k]);
        let tp = round_n(pct * 100.0, 1);
        m["target_pct"] = json!(tp);
        if net > opt_net {
            opt_net = net;
            opt_pct = tp;
        }
        roi_curve.push(m);
    }

    let (top10_value, _) = roi_for(&order_rar[..n_top10]);
    let (top10_churn, _) = roi_for(&order_prob[..n_top10]);

    let mut playbook_counts: HashMap<&str, usize> = HashMap::new();
    let mut top_targets = Vec::new();
    for (rank, &i) in order_rar[..n_top10].iter().enumerate() {
        let row = &x_test[i];
        let mut contribs: [(f64, usize); NUM_FEATURES] = [(0.0, 0); NUM_FEATURES];
        for j in 0..NUM_FEATURES {
            contribs[j] = (weights[j] * row[j], j);
        }
        contribs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let d1 = FEATURE_NAMES[contribs[0].1];
        let d2 = FEATURE_NAMES[contribs[1].1];
        let action = map_crm_action(d1, d2);
        *playbook_counts.entry(action).or_insert(0) += 1;
        if rank < 12 {
            top_targets.push(json!({
                "customer_id": data.ids[test_idx[i]],
                "churn_prob": round_n(test_probs[i], 4),
                "predicted_clv_12m": round_n(test_clvs[i], 2),
                "revenue_at_risk": round_n(test_rar[i], 2),
                "top_drivers": format!("{d1}, {d2}"),
                "recommended_action": action,
            }));
        }
    }

    let mut global_shap: Vec<(f64, usize)> = (0..NUM_FEATURES)
        .map(|j| {
            let sum: f64 = x_test.iter().map(|r| (weights[j] * r[j]).abs()).sum();
            (sum / (n_test.max(1) as f64), j)
        })
        .collect();
    global_shap.sort_by(|a, b| b.0.total_cmp(&a.0));
    let global_shap_json: Vec<Value> = global_shap
        .iter()
        .take(8)
        .map(|&(mean_abs, j)| {
            json!({
                "feature": FEATURE_NAMES[j],
                "mean_abs_shap": round_n(mean_abs, 4),
                "weight": round_n(weights[j], 4),
            })
        })
        .collect();

    let step = (n_test / 320).max(1);
    let mut scatter_points = Vec::new();
    let mut idx = 0usize;
    while idx < n_test && scatter_points.len() < 320 {
        let q = format!(
            "{}{}",
            if test_clvs[idx] >= clv_cutoff { "H" } else { "L" },
            if test_probs[idx] >= risk_cutoff { "H" } else { "L" }
        );
        scatter_points.push(json!({
            "p": round_n(test_probs[idx], 4),
            "clv": round_n(test_clvs[idx], 2),
            "q": q,
        }));
        idx += step;
    }

    let score_ms = t_score0.elapsed().as_secs_f64() * 1000.0;

    // Stage 4: Monte Carlo Portfolio ROI Stress-Test (1T vs Rayon Multi-Core)
    let mc_probs: Vec<f64> = order_rar[..n_top10].iter().map(|&i| test_probs[i]).collect();
    let mc_clvs: Vec<f64> = order_rar[..n_top10].iter().map(|&i| test_clvs[i]).collect();

    let t_mc1 = Instant::now();
    let mc_vals_1t: Vec<f64> = (0..mc_scenarios)
        .map(|s| simulate_one_scenario(&mc_probs, &mc_clvs, discount_rate, retention_lift, s, seed))
        .collect();
    let mc_single_s = t_mc1.elapsed().as_secs_f64().max(1e-9);

    let t_mc_par = Instant::now();
    let _mc_vals_par: Vec<f64> = (0..mc_scenarios)
        .into_par_iter()
        .map(|s| simulate_one_scenario(&mc_probs, &mc_clvs, discount_rate, retention_lift, s, seed))
        .collect();
    let mc_par_s = t_mc_par.elapsed().as_secs_f64().max(1e-9);

    let mut mc_sorted = mc_vals_1t.clone();
    mc_sorted.sort_by(|a, b| a.total_cmp(b));
    let mc_sum: f64 = mc_vals_1t.iter().sum();
    let mc_mean = mc_sum / (mc_sorted.len().max(1) as f64);
    let p5_idx = ((0.05 * mc_sorted.len() as f64) as usize).min(mc_sorted.len().saturating_sub(1));
    let p95_idx = ((0.95 * mc_sorted.len() as f64) as usize).min(mc_sorted.len().saturating_sub(1));
    let prob_pos =
        (mc_sorted.iter().filter(|&&v| v > 0.0).count() as f64) / (mc_sorted.len().max(1) as f64);

    let single_sps = (mc_scenarios as f64) / mc_single_s;
    let par_sps = (mc_scenarios as f64) / mc_par_s;
    let total_ms = etl_ms + train_ms + score_ms + (mc_par_s * 1000.0);
    let mean_clv = test_clvs.iter().sum::<f64>() / (n_test.max(1) as f64);

    Ok(json!({
        "device": "cpu",
        "accounts_total": n_total,
        "accounts_train": n_train,
        "accounts_test": n_test,
        "scale_factor": scale_factor,
        "epochs": epochs,
        "etl_ms": round_n(etl_ms, 2),
        "train_ms": round_n(train_ms, 2),
        "score_ms": round_n(score_ms, 2),
        "total_ms": round_n(total_ms, 2),
        "roc_auc": round_n(roc_auc, 4),
        "brier_score": round_n(brier_score, 4),
        "precision_at_10pct": round_n(precision_at_10, 4),
        "mean_clv_12m": round_n(mean_clv, 2),
        "clv_median_cutoff": round_n(clv_cutoff, 2),
        "churn_prob_median_cutoff": round_n(risk_cutoff, 4),
        "top_10pct_value_risk": top10_value,
        "top_10pct_churn_only": top10_churn,
        "optimal_targeting_pct": opt_pct,
        "optimal_net_revenue_saved": opt_net,
        "quadrant_counts": {
            "High CLV / High Churn Risk": q_hh,
            "High CLV / Low Churn Risk": q_hl,
            "Low CLV / High Churn Risk": q_lh,
            "Low CLV / Low Churn Risk": q_ll,
        },
        "playbook_counts": playbook_counts,
        "roi_curve": roi_curve,
        "top_targets": top_targets,
        "global_shap": global_shap_json,
        "scatter_points": scatter_points,
        "monte_carlo": {
            "scenarios": mc_scenarios,
            "threads": n_threads,
            "single_ms": round_n(mc_single_s * 1000.0, 2),
            "parallel_ms": round_n(mc_par_s * 1000.0, 2),
            "single_scen_per_sec": round_n(single_sps, 1),
            "parallel_scen_per_sec": round_n(par_sps, 1),
            "scaling": round_n(par_sps / single_sps.max(1e-9), 2),
            "mean_net_saved": round_n(mc_mean, 2),
            "p5_var": round_n(mc_sorted[p5_idx], 2),
            "p95_upside": round_n(mc_sorted[p95_idx], 2),
            "prob_positive_roi": round_n(prob_pos * 100.0, 1),
            "checksum": round_n(mc_sum, 2),
        },
    }))
}
