<div align="center">

# Customer Lifetime Value (CLV) & Churn Prevention Strategy

**End-to-end GPU-accelerated customer retention decision system combining Hybrid Deep Sequence Modeling, Probabilistic CLV Forecasting, Dual-Input SHAP Explainability, and ROI-Optimal CRM Targeting.**

[![Python](https://img.shields.io/badge/Python-3.10%20%E2%80%93%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19%2B%20CUDA-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1%2B-189FDD)](https://xgboost.readthedocs.io/)
[![Polars](https://img.shields.io/badge/Polars-Streaming%20ETL-CD792C)](https://pola.rs/)
[![SHAP](https://img.shields.io/badge/SHAP-Dual--Input%20XAI-7B61FF)](https://shap.readthedocs.io/)
[![GPU](https://img.shields.io/badge/GPU-RTX%20PRO%204000%20Blackwell%2024GB-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)

</div>

---

## Executive Overview

> [!NOTE]
> **Business Problem:** Acquiring a new customer costs **5× more** than retaining an existing one. Offering blanket discounts wastes margin on loyal users and low-value accounts—management needs a calibrated financial decision engine.

| Decision Question | How This System Answers It | Output Artifact |
| :--- | :--- | :--- |
| **Who will churn next month?** | Hybrid `Conv1D + BiGRU + Self-Attention + Tabular ResNet` calibrated via Platt scaling | `models/<dataset>/test_predictions.parquet` |
| **How much revenue is at risk?** | Probabilistic `BG/NBD + Gamma-Gamma` 12-month CLV $\times P(\text{Churn})$ | `outputs/<dataset>/clv_predictions.parquet` |
| **Why are they leaving?** | Dual-input GPU `GradientExplainer` SHAP across tabular features & daily activity sequences | `shap_summary.png`, `shap_temporal_heatmap.png` |
| **Who should marketing target?** | 2×2 CLV-vs-Risk matrix, 5%–50% ROI curve & per-customer CRM playbook | `prioritization_matrix.png`, `top_10pct_targets.csv` |

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Logs & Profiles<br/>(KKBox / Telco)"] --> B["Stage 1: Polars ETL<br/>Tabular + (N, T, C) Sequences + RFM<br/>(Time or Stratified Split)"]
    B --> C["Stage 2: 3-Way Ablation<br/>ResNet vs XGBoost vs Hybrid Seq+Attn<br/>(+ Platt Calibration)"]
    B --> D["Stage 3: 12-Month CLV<br/>BG/NBD + Gamma-Gamma"]
    C --> E["Stage 4: Dual-Input SHAP<br/>Top Triggers + Temporal Heatmap<br/>+ Per-Customer Playbook"]
    D --> F["Stage 5: 2x2 Matrix & ROI<br/>Top 10% Targets + ROI Curve<br/>+ Executive Summary"]
    E --> F
    C -.-> G["Real-Time Monitor<br/>(scripts/live_dashboard.py)"]
    F -.-> G
```

---

## 5-Stage Pipeline Breakdown

| Stage | Module | Core Methods & Engineering | Primary Outputs |
| :---: | :--- | :--- | :--- |
| **1** | [`src/data_prep.py`](src/data_prep.py) | Polars streaming joins, leak-free `StandardScaler` + `OneHotEncoder`, `(N, 60/90, 7)` daily log sequences, chronological `--split-mode time` (KKBox) / stratified fallback (Telco) | `X_*.npy`, `S_*.npy`, `rfm_summary.parquet` |
| **2** | [`src/model_tf.py`](src/model_tf.py) | 3-way ablation (`Tabular ResNet`, `XGBoost`, `Hybrid Conv1D + BiGRU + 8-Head Attention`), Binary Focal Loss, `mixed_bfloat16` + TF32, Platt calibration, Reliability Diagram | `churn_hybrid.keras`, `model_ablation.json`, `model_comparison.png`, `experiment_history.csv` |
| **3** | [`src/clv_model.py`](src/clv_model.py) | `BetaGeoFitter` + `GammaGammaFitter` with progressive penalizers (`0.01 → 2.0`) & empirical fallback for collinear billing schedules | `clv_predictions.parquet` |
| **4** | [`src/explain_shap.py`](src/explain_shap.py) | `shap.GradientExplainer` prioritized on highest revenue-at-risk accounts, global feature ranking, day-by-channel heatmap, rule-mapped CRM actions | `top_churn_triggers.csv`, `shap_summary.png`, `shap_temporal_heatmap.png`, `customer_shap_reasons.parquet` |
| **5** | [`src/prioritization_matrix.py`](src/prioritization_matrix.py) | Median-split 2×2 CLV-vs-Risk segmentation, 5%–50% targeting ROI sensitivity simulation, Top 10% CRM action export | `prioritization_matrix.png`, `roi_sensitivity_curve.png`, `top_10pct_targets.csv`, `executive_summary.json` |

---

## Verified Local Benchmark (IBM Telco — 1,057 Test Accounts)

Executed end-to-end in **24.85s** via [`local_pc_test/`](local_pc_test/README.md) (`epochs=8`, `float32`, 15% stratified holdout):

### 3-Way Model Ablation

| Model | ROC-AUC | PR-AUC | Precision @ Top 10% | F1 (@ 0.5) | Log Loss | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Tabular ResNet | `0.8378` | `0.6265` | `71.7%` | `0.5624` | `0.4247` | `0.1396` |
| XGBoost (CPU) | `0.8425` | `0.6498` | `75.5%` | **`0.5898`** | `0.4222` | `0.1377` |
| **Hybrid Seq+Attn+ResNet** | **`0.8502`** | **`0.6637`** | **`78.3%`** | `0.5608` | **`0.4094`** | **`0.1340`** |

### Financial ROI & Per-Customer CRM Playbook (Default 15% Discount / 40% Save Lift)

* **12-Month CLV (7,043 customers):** Mean = **₹644.33** · Median = **₹700.29**
* **Top 10% Value-at-Risk Targets (106 accounts):**
  * Total 12m CLV = **₹100,002.54** · Expected Revenue at Risk = **₹60,232.77**
  * Discount Cost = **₹15,000.38** · Gross Saved = **₹24,093.11** · **Net Saved = ₹9,092.73** *(vs. ₹6,314.27 if ranking by churn probability alone)*
* **Optimal ROI Depth:** **20.0%** targeting (212 accounts) peaks at **₹12,339.50 net saved**, while 50.0% goes negative (`-₹893.91`).
* **Automated Top 10% Playbook Split (`top_10pct_targets.csv`):**
  * `49` accounts → *Payment friction fix: Offer auto-pay switch bonus & retry outreach*
  * `37` accounts → *Price relief: Targeted 15% retention discount on next billing cycle*
  * `20` accounts → *Lifecycle check-in: VIP milestone reward or onboarding concierge*

---

## Visual Reference Outputs (What Happens When You Run It)

Below are real outputs generated by running the full 5-stage pipeline on the included IBM Telco dataset (`epochs=8`, `1,057` test accounts, `24.85s` total):

### 1. Stage 2 — 3-Way Model Ablation & Probability Calibration

What happens: Stage 2 trains **Baseline Tabular ResNet**, **XGBoost**, and **Hybrid `Conv1D + BiGRU + Self-Attention + Tabular ResNet`**, calibrates raw log-odds on the validation set via Platt scaling, and plots ROC, Precision-Recall, and the **Calibration Reliability Diagram** side by side.

![3-Way Model Comparison and Calibration Curve](docs/images/model_comparison.png)

### 2. Stage 4 — Dual-Input SHAP Explainability (Global + Temporal)

What happens: Stage 4 prioritizes the highest expected-revenue-at-risk test accounts (`churn_prob × predicted_clv_12m`) and runs `shap.GradientExplainer` through both branches—ranking top contract/payment triggers globally while mapping which days (`D-11` to `D-0`) and behavioral channels drive churn risk.

| Global Churn Triggers (`shap_summary.png`) | Temporal Behavioral Attribution (`shap_temporal_heatmap.png`) |
| :---: | :---: |
| ![Global Tabular SHAP Summary](docs/images/shap_summary.png) | ![Temporal Churn Heatmap](docs/images/shap_temporal_heatmap.png) |

### 3. Stage 5 — 2×2 Prioritization Matrix & Retention ROI Curve

What happens: Stage 5 merges calibrated churn probabilities with BG/NBD + Gamma-Gamma 12-month CLV (`₹701.89` median CLV cutoff, `20.87%` median churn risk cutoff), segments accounts into 4 action quadrants, and simulates net savings across 5%–50% targeting depths—showing net savings peak at **20% (₹12,339.50)** and turn negative at **50% (-₹893.91)**.

| 2×2 Prioritization Matrix (`prioritization_matrix.png`) | Retention ROI Sensitivity (`roi_sensitivity_curve.png`) |
| :---: | :---: |
| ![2x2 Prioritization Matrix](docs/images/prioritization_matrix.png) | ![ROI Sensitivity Curve](docs/images/roi_sensitivity_curve.png) |

### 4. Sample CRM Action Output — `top_10pct_targets.csv` (Top 5 Accounts)

What happens: Stage 5 merges each target account's top 2 individual SHAP drivers (`customer_shap_reasons.parquet`) into `top_10pct_targets.csv` so marketing receives an immediately actionable call/offer list:

| Customer ID | Churn Prob | 12m CLV | Rev at Risk | Top 2 SHAP Drivers | Recommended CRM Action |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `3292-PBZEJ` | `73.4%` | `₹1,151.05` | `₹844.97` | `num__tenure`, `num__avg_monthly_spend` | Price relief: Targeted 15% retention discount on next billing cycle |
| `6861-XWTWQ` | `85.6%` | `₹985.39` | `₹843.39` | `num__tenure`, `num__SeniorCitizen` | Lifecycle check-in: VIP milestone reward or onboarding concierge |
| `1400-MMYXY` | `86.0%` | `₹945.42` | `₹813.37` | `num__tenure`, `num__spend_change_ratio` | Price relief: Targeted 15% retention discount on next billing cycle |
| `6023-YEBUP` | `84.1%` | `₹902.06` | `₹758.25` | `num__tenure`, `num__avg_monthly_spend` | Price relief: Targeted 15% retention discount on next billing cycle |
| `0655-RBDUG` | `77.1%` | `₹973.56` | `₹750.97` | `num__tenure`, `num__avg_monthly_spend` | Price relief: Targeted 15% retention discount on next billing cycle |

<details>
<summary><strong>Sample <code>executive_summary.json</code> Output (Click to Expand)</strong></summary>

```json
{
  "dataset": "telco",
  "currency": "₹",
  "total_test_accounts": 1057,
  "clv_median_cutoff": 701.8908914786878,
  "churn_prob_median_cutoff": 0.20866286754608154,
  "assumptions": {
    "top_risk_fraction": 0.1,
    "retention_discount_rate": 0.15,
    "expected_retention_lift": 0.4
  },
  "top_10pct_highest_churn_prob": {
    "accounts": 106,
    "total_clv_12m": 45855.12,
    "expected_revenue_at_risk": 32981.34,
    "retention_discount_cost": 6878.27,
    "gross_revenue_saved": 13192.54,
    "net_revenue_saved": 6314.27
  },
  "top_10pct_highest_revenue_at_risk": {
    "accounts": 106,
    "total_clv_12m": 100002.54,
    "expected_revenue_at_risk": 60232.77,
    "retention_discount_cost": 15000.38,
    "gross_revenue_saved": 24093.11,
    "net_revenue_saved": 9092.73
  },
  "optimal_targeting_pct": 20.0,
  "optimal_net_revenue_saved": 12339.50,
  "quadrant_counts": {
    "High CLV / High Churn Risk": 278,
    "Low CLV / Low Churn Risk": 277,
    "High CLV / Low Churn Risk": 251,
    "Low CLV / High Churn Risk": 251
  },
  "action_playbook_counts": {
    "Payment friction fix: Offer auto-pay switch bonus & retry outreach": 49,
    "Price relief: Targeted 15% retention discount on next billing cycle": 37,
    "Lifecycle check-in: VIP milestone reward or onboarding concierge": 20
  }
}
```

</details>

---

## Hardware Profiles & Blackwell (`sm_120`) Notes

| Environment | Hardware Target | Intended Dataset | Key Settings |
| :--- | :--- | :--- | :--- |
| **College Lab Workstation** | **NVIDIA RTX PRO 4000 Blackwell** (`24 GB GDDR7`, `sm_120`) + **64 GB RAM** | **KKBox** (multi-million-row daily logs) | `seq_len=60/90`, `batch_size=4096–8192`, `mixed_bfloat16` + TF32, `shap_samples=4000–10000` |
| **Local MacBook Smoke Test** | Apple Silicon / CPU (`local_pc_test/`) | **IBM Telco** (`7,043` rows, included) | `seq_len=12`, `batch_size=256`, `float32`, `epochs=6–8`, `shap_samples=200` |

> [!IMPORTANT]
> **Blackwell (`sm_120`) Bare-Metal Requirements:**
> * Requires **NVIDIA Driver 570+** and **Python 3.10–3.12** for `tensorflow[and-cuda]>=2.19.0`.
> * Standard PyPI TensorFlow wheels do not bundle pre-compiled `sm_120` SASS kernels, so the **first GPU run** PTX JIT-compiles CUDA kernels (expect a one-time pause of a few minutes).
> * The Day 1–3 scripts export `CUDA_CACHE_MAXSIZE=2147483648` so compiled kernels cache into `~/.nv/ComputeCache` and reuse instantaneously on every subsequent run.

---

## Quick Start

### 1. College Workstation (RTX PRO 4000 Blackwell — 3-Day Plan)

**Optional — Start Live Web Monitor (supports SSH tunneling to your laptop):**
```bash
python scripts/live_dashboard.py --dataset kkbox --port 8765 &
# On your MacBook: ssh -L 8765:127.0.0.1:8765 <user>@<lab-pc>  -> open http://127.0.0.1:8765
```

**Run the 3-Day Workflow:**
```bash
# Day 1: Create .venv, smoke-test Telco, download KKBox (~/.kaggle/kaggle.json), run 60-day baseline
bash scripts/day1_setup_and_baseline.sh

# Day 2: Wider 60d sweep (batch=8192), 90-day time-split prep, 3-way ablation & 10,000-sample GPU SHAP
bash scripts/day2_dgx_experiments.sh

# Day 3: Recompute CLV/ROI with final business assumptions & package project_deliverables.tar.gz
bash scripts/day3_finalize_and_package.sh
```

**Or customize Day 3 currency/ROI assumptions or individual pipeline stages:**
```bash
CURRENCY="₹" CURRENCY_MULTIPLIER=2.6 DISCOUNT_RATE=0.20 RETENTION_LIFT=0.35 \
  bash scripts/day3_finalize_and_package.sh

python run_pipeline.py --dataset kkbox --step all --split-mode time \
  --seq-len 60 --epochs 40 --batch-size 4096 --precision mixed_bfloat16 \
  --live-state outputs/kkbox/live_state.json
```

### 2. Local MacBook Test (CPU Smoke Test + Live Monitor)

```bash
# Terminal 1: Start local monitor (http://127.0.0.1:8765)
local_pc_test/.venv/bin/python local_pc_test/live_dashboard.py --port 8765 --dataset telco

# Terminal 2: Create local Python 3.12 env, install Mac deps & run full Telco pipeline
bash local_pc_test/run_mac_test.sh --epochs 8
```

---

## Repository Structure

```text
├── data/raw/
│   └── Telco-Customer-Churn.csv       # Ready-to-run dataset for quick verification
├── docs/images/                       # Reference output charts rendered in README
├── scripts/
│   ├── download_kkbox.sh              # Kaggle CLI download + 2-pass (.zip -> .7z) extraction
│   ├── live_dashboard.py              # Real-time localhost web monitor (port 8765)
│   ├── day1_setup_and_baseline.sh     # Day 1: venv, Telco smoke test, KKBox 60d baseline
│   ├── day2_dgx_experiments.sh        # Day 2: 60d sweep, 90d scaling & 10k-sample GPU SHAP
│   └── day3_finalize_and_package.sh   # Day 3: CLV+ROI calibration & tar.gz archive
├── src/
│   ├── config.py                      # Blackwell (24 GB VRAM) & BusinessConfig defaults
│   ├── data_prep.py                   # Polars streaming + time/stratified split + RFM
│   ├── model_tf.py                    # 3-Way Ablation (ResNet + XGBoost + Hybrid) + Reliability Plot
│   ├── clv_model.py                   # BG/NBD + Gamma-Gamma 12-month CLV
│   ├── explain_shap.py                # Dual-input GPU SHAP + temporal heatmap + CRM playbook
│   ├── prioritization_matrix.py       # 2x2 matrix, top 10% playbook CSV & ROI curve
│   └── live_monitor.py                # Atomic live_state.json telemetry & Keras epoch hook
├── local_pc_test/                     # Isolated MacBook (Python 3.12) test runner & monitor
├── requirements.txt                   # College Blackwell bare-metal dependencies
└── run_pipeline.py                    # Unified CLI entry point
```

<details>
<summary><strong>Generated Outputs Reference (<code>outputs/&lt;dataset&gt;/</code>)</strong></summary>

| File | Description |
| :--- | :--- |
| `experiment_history.csv` | Timestamped log of hyperparameters, training time, precision, and metrics across all runs |
| `model_ablation.json` | Final test metrics for `baseline_tabular_resnet`, `xgboost_baseline`, and `hybrid_seq_attn_net` |
| `model_comparison.png` | 3-panel plot: ROC Curve, Precision-Recall Curve, and Calibration Reliability Diagram |
| `clv_predictions.parquet` | 12-month expected renewals and CLV per customer |
| `top_churn_triggers.csv` | Global SHAP feature importance (`mean_abs_shap` and directional `mean_signed_shap`) |
| `shap_summary.png` | SHAP beeswarm plot of top tabular churn drivers |
| `shap_temporal_heatmap.png` | Day-by-channel behavioral SHAP attribution heatmap |
| `customer_shap_reasons.parquet` | Per-customer top 2 churn drivers and mapped CRM action |
| `prioritization_matrix.png` | 2×2 scatter quadrant chart (`Predicted 12m CLV` vs `Calibrated Churn Risk`) |
| `roi_sensitivity_curve.png` / `.csv` | Gross saved, discount cost, and net revenue saved from 5% to 50% targeting depth |
| `top_10pct_targets.csv` | Ranked target accounts with CLV, risk, top 2 SHAP triggers, and recommended action |
| `executive_summary.json` | Cutoffs, quadrant counts, Top 10% ROI totals, optimal depth, and playbook counts |

</details>
