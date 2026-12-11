"""Isolated local MacBook (M1 Pro) pipeline runner using shared src.live_monitor telemetry."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
import traceback

LOCAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = LOCAL_DIR.parent

(LOCAL_DIR / ".mplconfig").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(LOCAL_DIR / ".mplconfig"))

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.config as cfg_mod  # noqa: E402

# Redirect processed, model, and output directories into local_pc_test/
# while keeping DATA_RAW_DIR pointing to root data/raw (Telco-Customer-Churn.csv).
cfg_mod.DATA_PROCESSED_DIR = LOCAL_DIR / "data" / "processed"
cfg_mod.MODELS_DIR = LOCAL_DIR / "models"
cfg_mod.OUTPUTS_DIR = LOCAL_DIR / "outputs"

from src.live_monitor import LiveTracker, TeeStream, run_train_with_live_epochs  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local MacBook Test Runner for CLV & Churn Prevention Pipeline"
    )
    parser.add_argument(
        "--dataset",
        choices=["telco", "kkbox"],
        default="telco",
        help="Dataset to test locally (default: telco).",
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
        help="Split strategy (time falls back to stratified on Telco).",
    )
    parser.add_argument("--seq-len", type=int, default=12, help="Sequence window length.")
    parser.add_argument("--epochs", type=int, default=6, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=256, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="AdamW learning rate.")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate.")
    parser.add_argument("--conv-filters", type=int, default=32, help="Conv1D filters.")
    parser.add_argument("--gru-units", type=int, default=32, help="BiGRU units per direction.")
    parser.add_argument("--attn-heads", type=int, default=2, help="MultiHeadAttention heads.")
    parser.add_argument(
        "--no-ablation",
        action="store_true",
        help="Skip Baseline Tabular ResNet and XGBoost baselines and train only the Hybrid model.",
    )
    parser.add_argument("--exp-name", type=str, default="mac_local_test", help="Experiment log name.")
    parser.add_argument("--shap-bg", type=int, default=64, help="SHAP background samples.")
    parser.add_argument("--shap-samples", type=int, default=200, help="SHAP explanation samples.")
    parser.add_argument("--currency", type=str, default="₹", help="Currency symbol for charts.")
    parser.add_argument("--currency-multiplier", type=float, default=1.0, help="CLV currency multiplier.")
    parser.add_argument("--discount-rate", type=float, default=0.15, help="Retention offer discount fraction.")
    parser.add_argument("--retention-lift", type=float, default=0.40, help="Expected retention save rate.")
    parser.add_argument(
        "--live-state",
        type=str,
        default=str(LOCAL_DIR / "live_state.json"),
        help="Path to live JSON telemetry file for dashboard polling.",
    )
    args = parser.parse_args()

    tracker = LiveTracker(Path(args.live_state), args.dataset)
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = TeeStream(orig_stdout, tracker)
    sys.stderr = TeeStream(orig_stderr, tracker)

    biz_cfg = cfg_mod.BusinessConfig(
        retention_discount_rate=args.discount_rate,
        expected_retention_lift=args.retention_lift,
        currency_symbol=args.currency,
        currency_multiplier=args.currency_multiplier,
    )

    active_stage: str | None = None
    try:
        if args.step in ("all", "prep"):
            active_stage = "prep"
            tracker.start_stage("prep")
            t0 = time.perf_counter()
            from src.data_prep import run_data_prep

            run_data_prep(args.dataset, seq_len=args.seq_len, split_mode=args.split_mode)
            tracker.finish_stage("prep", time.perf_counter() - t0, f"Prepared splits ({args.split_mode})")

        if args.step in ("all", "train"):
            active_stage = "train"
            tracker.start_stage("train")
            t0 = time.perf_counter()
            train_cfg = cfg_mod.TrainingConfig(
                batch_size=args.batch_size,
                epochs=args.epochs,
                learning_rate=args.lr,
                seq_len=args.seq_len,
                tab_hidden_units=(128, 64),
                conv_filters=args.conv_filters,
                gru_units=args.gru_units,
                attn_heads=args.attn_heads,
                attn_key_dim=16,
                fusion_units=(64, 32),
                dropout_rate=args.dropout,
                use_mixed_precision=False,
                mixed_precision_policy="float32",
                run_ablation=not args.no_ablation,
            )
            run_train_with_live_epochs(tracker, args.dataset, train_cfg, args.exp_name)
            tracker.finish_stage("train", time.perf_counter() - t0, "Trained & calibrated models")

        if args.step in ("all", "clv"):
            active_stage = "clv"
            tracker.start_stage("clv")
            t0 = time.perf_counter()
            from src.clv_model import run_clv_model

            run_clv_model(args.dataset, biz_cfg=biz_cfg)
            tracker.finish_stage("clv", time.perf_counter() - t0, "Estimated 12-month CLV")

        if args.step in ("all", "shap"):
            active_stage = "shap"
            tracker.start_stage("shap")
            t0 = time.perf_counter()
            from src.explain_shap import run_shap_explainability

            run_shap_explainability(
                args.dataset,
                background_samples=args.shap_bg,
                explain_samples=args.shap_samples,
            )
            tracker.finish_stage("shap", time.perf_counter() - t0, "Computed SHAP & CRM drivers")

        if args.step in ("all", "matrix"):
            active_stage = "matrix"
            tracker.start_stage("matrix")
            t0 = time.perf_counter()
            from src.prioritization_matrix import run_prioritization_matrix

            run_prioritization_matrix(args.dataset, biz_cfg=biz_cfg)
            tracker.finish_stage("matrix", time.perf_counter() - t0, "Generated 2x2 matrix & playbook")

        tracker.mark_done()
    except Exception:
        tracker.fail_stage(active_stage, traceback.format_exc())
        raise
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr


if __name__ == "__main__":
    main()
