"""CLI entry point for the CLV & Churn Prevention pipeline (RTX PRO 4000 Blackwell)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import traceback

from src.config import BusinessConfig, TrainingConfig
from src.live_monitor import LiveTracker, TeeStream, run_train_with_live_epochs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Customer Lifetime Value (CLV) & Churn Prevention Pipeline (Hybrid TensorFlow + Lifetimes)"
    )
    parser.add_argument(
        "--dataset",
        choices=["kkbox", "telco"],
        default="kkbox",
        help="Target dataset ('kkbox' for multi-million-row Blackwell run, 'telco' for quick test).",
    )
    parser.add_argument(
        "--step",
        choices=["all", "prep", "train", "clv", "shap", "matrix"],
        default="all",
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--split-mode",
        choices=["stratified", "time"],
        default="stratified",
        help="Data split strategy ('time' uses chronological split on KKBox; falls back to stratified on Telco).",
    )
    # Data & Model Hyperparameters (Blackwell 24 GB VRAM sweeps)
    parser.add_argument("--seq-len", type=int, default=60, help="Daily sequence window length (e.g., 30, 60, 90).")
    parser.add_argument("--epochs", type=int, default=40, help="TensorFlow training epochs.")
    parser.add_argument("--batch-size", type=int, default=4096, help="Batch size for 24 GB VRAM.")
    parser.add_argument("--lr", type=float, default=1e-3, help="AdamW learning rate.")
    parser.add_argument("--dropout", type=float, default=0.25, help="Dropout rate.")
    parser.add_argument("--conv-filters", type=int, default=128, help="Conv1D filters in sequence branch.")
    parser.add_argument("--gru-units", type=int, default=128, help="BiGRU units per direction.")
    parser.add_argument("--attn-heads", type=int, default=8, help="MultiHeadAttention heads.")
    parser.add_argument(
        "--precision",
        choices=["mixed_bfloat16", "mixed_float16", "float32"],
        default="mixed_bfloat16",
        help="Keras precision policy (default: mixed_bfloat16 for Blackwell Tensor Cores).",
    )
    parser.add_argument("--exp-name", type=str, default="default", help="Label logged to experiment_history.csv.")
    parser.add_argument(
        "--no-ablation",
        action="store_true",
        help="Skip Baseline Tabular ResNet and XGBoost baselines and train only the Hybrid model.",
    )
    # SHAP parameters
    parser.add_argument("--shap-bg", type=int, default=512, help="SHAP background sample count.")
    parser.add_argument("--shap-samples", type=int, default=4000, help="SHAP explanation sample count.")
    # Business / ROI calibration parameters (Day 3)
    parser.add_argument("--currency", type=str, default="₹", help="Currency symbol for executive charts.")
    parser.add_argument("--currency-multiplier", type=float, default=1.0, help="Multiplier for CLV currency conversion.")
    parser.add_argument("--discount-rate", type=float, default=0.15, help="Retention offer discount fraction.")
    parser.add_argument("--retention-lift", type=float, default=0.40, help="Expected fraction of churners saved.")
    # Live monitoring
    parser.add_argument(
        "--live-state",
        type=str,
        default=None,
        help="Optional path to live_state.json for real-time monitoring via scripts/live_dashboard.py.",
    )
    args = parser.parse_args()

    biz_cfg = BusinessConfig(
        retention_discount_rate=args.discount_rate,
        expected_retention_lift=args.retention_lift,
        currency_symbol=args.currency,
        currency_multiplier=args.currency_multiplier,
    )

    tracker = LiveTracker(Path(args.live_state), args.dataset) if args.live_state else None
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    if tracker is not None:
        sys.stdout = TeeStream(orig_stdout, tracker)
        sys.stderr = TeeStream(orig_stderr, tracker)

    active_stage: str | None = None
    try:
        if args.step in ("all", "prep"):
            active_stage = "prep"
            if tracker:
                tracker.start_stage("prep")
            t0 = time.perf_counter()
            from src.data_prep import run_data_prep

            run_data_prep(args.dataset, seq_len=args.seq_len, split_mode=args.split_mode)
            if tracker:
                tracker.finish_stage("prep", time.perf_counter() - t0, f"Prepared splits ({args.split_mode})")

        if args.step in ("all", "train"):
            active_stage = "train"
            if tracker:
                tracker.start_stage("train")
            t0 = time.perf_counter()
            cfg = TrainingConfig(
                seq_len=args.seq_len,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.lr,
                dropout_rate=args.dropout,
                conv_filters=args.conv_filters,
                gru_units=args.gru_units,
                attn_heads=args.attn_heads,
                use_mixed_precision=(args.precision != "float32"),
                mixed_precision_policy=args.precision,
                run_ablation=not args.no_ablation,
            )
            if tracker:
                run_train_with_live_epochs(tracker, args.dataset, cfg, args.exp_name)
                tracker.finish_stage("train", time.perf_counter() - t0, "Trained & calibrated models")
            else:
                from src.model_tf import train_churn_model

                train_churn_model(args.dataset, cfg=cfg, experiment_name=args.exp_name)

        if args.step in ("all", "clv"):
            active_stage = "clv"
            if tracker:
                tracker.start_stage("clv")
            t0 = time.perf_counter()
            from src.clv_model import run_clv_model

            run_clv_model(args.dataset, biz_cfg=biz_cfg)
            if tracker:
                tracker.finish_stage("clv", time.perf_counter() - t0, "Estimated 12-month CLV")

        if args.step in ("all", "shap"):
            active_stage = "shap"
            if tracker:
                tracker.start_stage("shap")
            t0 = time.perf_counter()
            from src.explain_shap import run_shap_explainability

            run_shap_explainability(
                args.dataset,
                background_samples=args.shap_bg,
                explain_samples=args.shap_samples,
            )
            if tracker:
                tracker.finish_stage("shap", time.perf_counter() - t0, "Computed SHAP & CRM drivers")

        if args.step in ("all", "matrix"):
            active_stage = "matrix"
            if tracker:
                tracker.start_stage("matrix")
            t0 = time.perf_counter()
            from src.prioritization_matrix import run_prioritization_matrix

            run_prioritization_matrix(args.dataset, biz_cfg=biz_cfg)
            if tracker:
                tracker.finish_stage("matrix", time.perf_counter() - t0, "Generated 2x2 matrix & playbook")

        if tracker:
            tracker.mark_done()
    except Exception:
        if tracker:
            tracker.fail_stage(active_stage, traceback.format_exc())
        raise
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr


if __name__ == "__main__":
    main()
