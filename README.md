# Customer Lifetime Value (CLV) & Churn Prevention Strategy

* **Business Problem:** Acquiring a new customer costs 5x more than retaining an existing one. Management needs to know who will churn next month, how much revenue is at risk, and which customers are worth offering a retention discount.

* **What to Run on NVIDIA RTX PRO 4000 Blackwell (24 GB GDDR7 VRAM, `sm_120`) + 64 GB RAM — Hybrid TensorFlow Stack:**
  * **Data & Sequence Ingestion (64 GB RAM):** Load multi-million-row behavioral logs (KKBox `user_logs_v2.csv`, `transactions_v2.csv`, `members_v3.csv`) into 64 GB RAM using **Polars** streaming, extracting both aggregated tabular features and a **60/90-day daily behavioral sequence tensor `(N, T, 7)`** per customer, streamed from memory-mapped `.npy` files via `tf.data.Dataset`.
  * **Hybrid Deep Churn + CLV Modeling (GPU TensorFlow + Lifetimes):**
    * Train a **Hybrid Sequence + Tabular Deep Net** (`Conv1D + Bidirectional GRU + Multi-Head Self-Attention` on daily listening logs fused with a `Tabular ResNet` on contract/payment features), using **Binary Focal Loss**, `mixed_bfloat16` + TF32 Tensor Cores (`batch_size=4096`–`8192`), **Platt probability calibration**, and an automated **Baseline Tabular ResNet vs. Hybrid Sequence Net ablation** (`model_comparison.png`).
    * Fit **BG/NBD + Gamma-Gamma (`lifetimes`)** for predicted 12-month CLV.
  * **Dual-Input Explainability (GPU):** Run **SHAP (`GradientExplainer`)** on the GPU across both inputs (4,000–10,000 samples) to produce ranked tabular churn triggers (`shap_summary.png`) **and** a **Temporal Churn Heatmap** (`shap_temporal_heatmap.png`).

* **Executive Deliverable:** A 2x2 prioritization matrix (High CLV / High Churn Risk) + **ROI Sensitivity Curve** (`5%`–`50%` targeting depth) showing exact ₹/$ revenue saved when targeting the top 10% at-risk accounts.

---

## Project Requirements & Stack

* **Hardware:** Workstation with **NVIDIA RTX PRO 4000 Blackwell (24 GB GDDR7 VRAM, `sm_120`) + 64 GB RAM**
* **Dataset:** KKBox Churn Prediction (recommended for multi-million-row behavioral logs) or Telco / Bank Customer Churn datasets
* **Core Python Libraries:**
  * `tensorflow[and-cuda]>=2.19.0` (bare-metal CUDA/cuDNN support), `keras`
  * `polars` or `pandas`, `numpy`
  * `lifetimes` (BG/NBD & Gamma-Gamma for 12-month CLV)
  * `shap` (`GradientExplainer`)
  * `scikit-learn` (preprocessing, scaling, encoding, train/test split, calibration, metrics)
  * `matplotlib` / `seaborn` (2x2 matrix, ROI curve & SHAP visualizations)
  * `kaggle` + `py7zr` (dataset download & `.7z` extraction)

> [!IMPORTANT]
> **Blackwell (`sm_120`) Bare-Metal Notes:**
> * Requires **NVIDIA Driver 570+** and **Python 3.10–3.12** for `tensorflow[and-cuda]>=2.19.0`.
> * Standard PyPI TensorFlow wheels do not bundle pre-compiled `sm_120` SASS binaries, so the **first GPU run** will PTX JIT-compile CUDA kernels (which may pause for a few minutes).
> * The Day 1–3 scripts export `CUDA_CACHE_MAXSIZE=2147483648` so compiled kernels are cached in `~/.nv/ComputeCache` and reused across all subsequent runs.

---

## College Project To-Do Checklist

1. **Environment Setup**
   * Set up Python 3.10–3.12 venv with `tensorflow[and-cuda]>=2.19.0` and verify GPU detection (`tf.config.list_physical_devices('GPU')`).
   * Install `polars`, `pandas`, `scikit-learn`, `lifetimes`, `shap`, `py7zr`, and plotting libraries.
2. **Dataset Acquisition & Exploration**
   * Download the dataset (e.g., KKBox or Telco/Bank Churn) and inspect schemas, row counts, class balance, and target churn definition.
3. **Data Loading & Feature Engineering (64 GB RAM)**
   * Load logs with Polars/Pandas and engineer features (RFM metrics, login/usage frequency trends, failed payments, tenure, plus 60/90-day daily sequences).
   * Normalize numerical features, encode categoricals, and perform a leak-free train/validation/test split.
   * Build a `tf.data.Dataset` pipeline streaming mini-batches (`batch_size=4096`) into the 24 GB GPU.
4. **Train TensorFlow Churn Model (GPU)**
   * Build and train the Hybrid `Conv1D + BiGRU + Self-Attention + Tabular ResNet` model with focal loss, `mixed_bfloat16` + TF32, and early stopping alongside the Tabular ResNet baseline ablation.
   * Evaluate with ROC-AUC, PR-AUC, Precision@Top10%, F1-score, Brier score, and Platt probability calibration.
5. **Predict 12-Month CLV**
   * Prepare RFM summary (`frequency`, `recency`, `T`, `monetary_value`) and fit **BG/NBD + Gamma-Gamma** (`lifetimes`) to estimate 12-month CLV per customer.
6. **Explain Churn Triggers (GPU)**
   * Run SHAP (`GradientExplainer`) on the TensorFlow model to rank top tabular churn drivers and generate the temporal heatmap.
7. **Build Executive 2x2 Matrix & ROI Summary**
   * Plot **Predicted Churn Probability** vs. **Predicted 12-Month CLV** into a 2x2 prioritization matrix and ROI sensitivity curve.
   * Identify the **High CLV / High Churn Risk** segment (top 10% at-risk accounts) and compute total revenue at risk and expected ₹/$ revenue saved after retention discount costs.

---

## Project Structure & How to Run at College (RTX PRO 4000 Blackwell)

```text
├── data/
│   └── raw/
│       └── Telco-Customer-Churn.csv   # Already downloaded for quick testing
├── scripts/
│   ├── download_kkbox.sh              # Downloads & extracts KKBox (.zip then .7z)
│   ├── day1_setup_and_baseline.sh     # Day 1: venv, Telco smoke test, KKBox 60d baseline
│   ├── day2_dgx_experiments.sh        # Day 2: 90d sequence scaling, tuning & 10k-sample SHAP
│   └── day3_finalize_and_package.sh   # Day 3: CLV+ROI calibration & tar.gz backup
├── src/
│   ├── config.py                      # Blackwell GPU (24 GB VRAM) & business ROI config
│   ├── data_prep.py                   # Polars streaming + 60/90-day sequence tensors + RFM
│   ├── model_tf.py                    # Hybrid Conv1D+BiGRU+Attention+ResNet + experiment log
│   ├── clv_model.py                   # BG/NBD + Gamma-Gamma 12-month CLV
│   ├── explain_shap.py                # Dual-input GPU SHAP + temporal heatmap
│   └── prioritization_matrix.py       # 2x2 matrix, top 10% targets & ROI curve
├── requirements.txt
└── run_pipeline.py                    # Single CLI runner (--seq-len, --precision, --lr, etc.)
```

### 3-Day Blackwell Execution Plan

```bash
# Day 1: Setup env, smoke-test Telco, download KKBox (~/.kaggle/kaggle.json required), run 60-day baseline
bash scripts/day1_setup_and_baseline.sh

# Day 2: Run wider 60d sweep, 90-day sequence scaling & 10,000-sample GPU SHAP
bash scripts/day2_dgx_experiments.sh

# Day 3: Recompute CLV & ROI assumptions & package outputs/models into project_deliverables.tar.gz
bash scripts/day3_finalize_and_package.sh
```

Or run individual stages manually with `run_pipeline.py`:
```bash
python run_pipeline.py --dataset kkbox --step all --seq-len 60 --epochs 40 --batch-size 4096 --precision mixed_bfloat16
```
